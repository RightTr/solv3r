"""Terra3R validation metrics, convergence tracing and ablations."""
import math
import random
from pathlib import Path
from itertools import zip_longest

import torch
import torch.nn.functional as F

from terra3r.network.sah import activate_phi, project_to_satellite
from terra3r.network.cameras import pose_enc_to_extri_intri, canonicalize_geometry
from .terra3r_utils import satellite_inputs
from .visibility import visibility_schedule


def satellite_ablation_inputs(dataset, sample, patch_size, seed):
    """Replace only DOP RGB, retaining the original crop geometry and validity."""
    image = sample['satellite']
    height, width = image.shape[-2:]
    valid = sample['satellite_crop'].valid_mask.to(image.device)
    donors = [path for path in dataset.dataset.paths if path.parent.name != sample['scene']]
    donor = donors[seed % len(donors)]
    info = dataset.dataset.load_dop(donor)
    source = dataset._full_dop(info['dop_path'])
    source_h, source_w = source.shape[-2:]
    left, bottom, right, top = info['dop_bounds'].tolist()
    donor_gsd = ((right - left) / source_w + (top - bottom) / source_h) / 2
    scale = min(float(sample['satellite_gsd']) / donor_gsd, source_h / height, source_w / width)
    crop_h, crop_w = max(1, round(height * scale)), max(1, round(width * scale))
    y, x = (source_h - crop_h) // 2, (source_w - crop_w) // 2
    wrong = F.interpolate(source[None, :, y:y + crop_h, x:x + crop_w], (height, width),
                          mode='bilinear', align_corners=False, antialias=True)[0].to(image.device)
    wrong = torch.where(valid, wrong, image)

    patches = F.pixel_unshuffle(image, patch_size)
    complete = F.pixel_unshuffle(valid[None].float(), patch_size).bool().all(dim=0)
    ids = complete.flatten().nonzero().flatten()
    rng = torch.Generator(device=image.device).manual_seed(seed)
    shuffled = patches.flatten(1).clone()
    shuffled[:, ids] = shuffled[:, ids[torch.randperm(ids.numel(), device=image.device, generator=rng)]]
    shuffle = F.pixel_shuffle(shuffled.reshape_as(patches), patch_size)
    return {'wrong': wrong, 'shuffle': shuffle}


def geometry_metrics(pred, sample):
    depth = pred['depth'].detach().float().squeeze(-1)
    target = sample['depth'].float()
    mask = torch.isfinite(depth) & torch.isfinite(target) & (target > 0)
    error = (depth - target).abs()
    return {'depth_abs_rel': float((error[mask] / target[mask]).mean())} if mask.any() else {}


def first_camera_metrics(sample, prior, prediction):
    """Compare the crop center, position prior and refined first camera in metres."""
    h, w = sample['satellite'].shape[-2:]
    gt = sample['satellite_camera_pixels'][0]
    center = gt.new_tensor(((w - 1) / 2, (h - 1) / 2))
    errors = (torch.stack((center, prior, prediction)) - gt).norm(dim=-1) * sample['satellite_gsd']
    if not torch.isfinite(errors).all():
        return {}
    center_error, prior_error, refined_error = errors.tolist()
    return dict(center_first_camera_xy_error_m=center_error,
                initial_first_camera_xy_error_m=prior_error,
                refined_first_camera_xy_error_m=refined_error,
                first_camera_xy_improvement_m=prior_error - refined_error)


def alignment_metrics(pred, sample, canonical_options=None):
    """Camera and point alignment metrics in satellite pixels."""
    phi = pred['geo_state']['phi'].detach().float()
    canonical = canonicalize_geometry(pred['world_points'].detach(), pred['pose_enc'].detach(), **(canonical_options or {}))
    predicted = project_to_satellite(canonical['cameras'], phi)
    truth = sample['satellite_camera_pixels'].float()
    mask = torch.isfinite(predicted).all(-1) & torch.isfinite(truth).all(-1) & sample['camera_mask'].bool()
    depth_valid = torch.isfinite(sample['depth']) & (sample['depth'] > 0)
    if 'depth_mask' in sample:
        depth_valid &= sample['depth_mask'].bool()
    point_coverage = sample['satellite_point_mask'].bool() & depth_valid
    coverage = {
        'camera_inside_dop_fraction': float(sample['camera_mask'].float().mean()),
        'point_inside_dop_fraction': float(point_coverage.sum() / depth_valid.sum().clamp_min(1)),
        # Per-frame coverage catches windows where the first-frame prior crop
        # no longer contains later UAV observations.
        'camera_inside_dop_fraction_by_frame': sample['camera_mask'].float().tolist(),
        'point_inside_dop_fraction_by_frame': (point_coverage.flatten(1).sum(1) /
                                                depth_valid.flatten(1).sum(1).clamp_min(1)).tolist(),
    }
    initial = pred['geo_state'].get('alignment_init', sample.get('alignment_init'))
    initial_metrics = {}
    if initial is not None:
        initial = activate_phi(torch.as_tensor(initial, device=canonical['cameras'].device, dtype=torch.float32))
        initial_pixels = project_to_satellite(canonical['cameras'], initial)
        initial_mask = mask & torch.isfinite(initial_pixels).all(-1)
        initial_metrics.update(first_camera_metrics(sample, initial_pixels[0], predicted[0]))
        if initial_mask.any():
            initial_delta = initial_pixels[initial_mask] - truth[initial_mask]
            initial_metrics['initial_camera_xy_error_m'] = float(initial_delta.norm(dim=-1).mean() * sample['satellite_gsd'])
    if not mask.any():
        return {**coverage, **initial_metrics}
    pixel_delta = predicted[mask] - truth[mask]
    error = pixel_delta.norm(dim=-1)
    refined_error_m = float(error.mean() * sample['satellite_gsd'])
    result = {**coverage, **initial_metrics, 'camera_xy_error_px': float(error.mean()),
              'refined_camera_xy_error_m': refined_error_m,
              'camera_trajectory_satellite_xy_rmse_m': float(
                  pixel_delta.square().sum(-1).mean().sqrt() * sample['satellite_gsd'])}
    if 'initial_camera_xy_error_m' in initial_metrics:
        improvement = initial_metrics['initial_camera_xy_error_m'] - refined_error_m
        result.update(alignment_improvement_m=improvement,
                      alignment_correction_success=float(improvement > 0),
                      correction_translation_m=float((phi[6:8] - initial[6:8]).norm() * sample['satellite_gsd']))
    ray_centers = pred['rays'].detach().float()[..., 3:].mean(dim=(1, 2))
    ray_centers = (ray_centers - canonical['origin']) / canonical['scale']
    result['camera_ray_center_gap_canonical'] = float(
        (ray_centers - canonical['cameras']).norm(dim=-1).mean())
    result['camera_ray_center_gap_px'] = float(
        (project_to_satellite(ray_centers, phi) - predicted).norm(dim=-1).mean())
    result.update(canonical_scale=float(canonical['scale']),
                  raw_uav_scale=float(canonical['raw_scale']),
                  canonical_scale_valid=bool(canonical['scale_valid']),
                  canonical_valid_points=int(canonical['valid_points']),
                  canonical_sampled_points=canonical['sampled_points'],
                  sah_log_scale=float(phi[5]), sah_scale=float(phi[5].exp()),
                  pixel_scale=float(phi[5].exp() / canonical['scale']))
    mask_points = sample['satellite_point_mask'].bool()
    predicted_points = project_to_satellite(canonical['points'], phi)
    truth_points = sample['satellite_point_pixels'].float()
    h, w = sample['satellite'].shape[-2:]
    mask_points = (mask_points & torch.isfinite(predicted_points).all(-1) & torch.isfinite(truth_points).all(-1)
                   & (truth_points[..., 0] >= -.5) & (truth_points[..., 0] < w - .5)
                   & (truth_points[..., 1] >= -.5) & (truth_points[..., 1] < h - .5))
    if mask_points.any():
        p, t = predicted_points[mask_points], truth_points[mask_points]
        result['point_pixel_error_px'] = float((p - t).norm(dim=-1).mean())
        pred_span = (p.max(0).values - p.min(0).values).norm()
        gt_span = (t.max(0).values - t.min(0).values).norm()
        if gt_span > 1e-8:
            result['pixel_scale_ratio'] = float(pred_span / gt_span)
    return result


def average_metrics(rows):
    """Average scalar metrics and per-frame coverage over contributing windows."""
    result = {}
    for key in set().union(*(row.keys() for row in rows)):
        values = [row[key] for row in rows if key in row]
        if isinstance(values[0], list):
            # Short windows contribute only to frame positions they contain.
            result[key] = []
            for column in zip_longest(*values):
                present = [x for x in column if x is not None]
                result[key].append(sum(present) / len(present))
        else:
            result[key] = sum(values) / len(values)
    return result


def _poses_and_scales(outputs, targets, canonical_options=None):
    encoding = outputs['pose_enc'].float()
    gt = targets['poses'].float()
    n = encoding.shape[0]
    mask = torch.isfinite(encoding[:, :7]).all(-1) & (torch.nan_to_num(encoding[:, 3:7]).norm(dim=-1) > 1e-8)
    mask = mask & torch.isfinite(gt[:, :3, :4]).all(dim=(-1, -2))
    if 'camera_mask' in targets:
        mask = mask & targets['camera_mask'].bool()
    safe_encoding = torch.nan_to_num(encoding)
    safe_encoding = torch.where(mask[:, None], safe_encoding,
                                safe_encoding.new_tensor([0., 0., 0., 0., 0., 0., 1.] + [0.] * (encoding.shape[-1] - 7)))
    pred = pose_enc_to_extri_intri(safe_encoding)[0]
    eye = torch.eye(4, device=gt.device, dtype=gt.dtype)
    gt = torch.where(mask[:, None, None], torch.nan_to_num(gt), eye)
    if n < 2 or not mask[0] or mask.sum() < 2:
        return None
    depth = targets['depth'][0].float()
    intr = targets['K'][0].float()
    valid = torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        valid = valid & targets['depth_mask'][0].bool()
    if not torch.isfinite(intr).all():
        return None
    inverse, info = torch.linalg.inv_ex(intr)
    if info != 0:
        return None
    h, w = depth.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                            torch.arange(w, device=depth.device, dtype=torch.float32), indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
    rays = torch.einsum('ij,hwj->hwi', inverse, pixels)
    points = (rays * torch.where(valid, depth, 0.)[..., None]) @ gt[0, :3, :3].T + gt[0, :3, 3]
    points = torch.where(valid[..., None], points, torch.full_like(points, float('nan')))
    gt_encoding = torch.zeros_like(safe_encoding[:1])
    gt_encoding[:, :3] = gt[:1, :3, 3]
    gt_encoding[:, 6] = 1.
    try:
        pred_scale = canonicalize_geometry(outputs['world_points'].detach(), safe_encoding.detach(), **(canonical_options or {}))['scale']
        gt_scale = canonicalize_geometry(points[None], gt_encoding, **(canonical_options or {}))['scale']
    except ValueError:
        return None
    return pred, gt, mask, pred_scale, gt_scale


def _pairs(pred, gt, mask, pred_scale, gt_scale):
    rotation = pred[:, :3, :3]
    centers = pred[:, :3, 3]
    gt_rotation = gt[:, :3, :3]
    gt_centers = gt[:, :3, 3]
    relative = rotation[:, None].transpose(-1, -2) @ rotation[None, :]
    gt_relative = gt_rotation[:, None].transpose(-1, -2) @ gt_rotation[None, :]
    delta = centers[None, :] - centers[:, None]
    gt_delta = gt_centers[None, :] - gt_centers[:, None]
    trans = (rotation[:, None].transpose(-1, -2) @ delta[..., None]).squeeze(-1) / pred_scale
    gt_trans = (gt_rotation[:, None].transpose(-1, -2) @ gt_delta[..., None]).squeeze(-1) / gt_scale
    error_rotation = relative.transpose(-1, -2) @ gt_relative
    skew = torch.stack((error_rotation[..., 2, 1] - error_rotation[..., 1, 2],
                        error_rotation[..., 0, 2] - error_rotation[..., 2, 0],
                        error_rotation[..., 1, 0] - error_rotation[..., 0, 1]), -1)
    sine = skew.norm(dim=-1) * .5
    cosine = ((error_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.) * .5).clamp(-1., 1.)
    angle = torch.atan2(sine, cosine)
    n = mask.shape[0]
    pairs = mask[:, None] & mask[None, :] & ~torch.eye(n, device=mask.device, dtype=torch.bool)
    return angle, trans - gt_trans, pairs


@torch.no_grad()
@torch.autocast(device_type='cuda', enabled=False)
@torch.autocast(device_type='cpu', enabled=False)
def se3_xy_trajectory_error(outputs, targets):
    """Rigidly align camera centers in 3D, then report horizontal RMSE in meters."""
    predicted = pose_enc_to_extri_intri(outputs['pose_enc'].detach().float())[0][:, :3, 3]
    truth = targets['absolute_poses'].double()[:, :3, 3]
    truth = (truth - truth[0]).float()
    valid = torch.isfinite(predicted).all(-1) & torch.isfinite(truth).all(-1)
    p, q = predicted[valid], truth[valid]
    if len(p) < 3:
        return {}
    p0, q0 = p - p.mean(0), q - q.mean(0)
    u, _, vh = torch.linalg.svd(p0.T @ q0)
    sign = torch.ones(3, device=p.device)
    sign[-1] = torch.det(u @ vh).sign()
    aligned = p0 @ (u @ torch.diag(sign) @ vh) + q.mean(0)
    error = (aligned[:, :2] - q[:, :2]).square().sum(-1).mean().sqrt()
    return {'camera_trajectory_se3_xy_rmse_m': float(error)}


@torch.no_grad()
@torch.autocast(device_type='cuda', enabled=False)
@torch.autocast(device_type='cpu', enabled=False)
def trajectory_metrics(outputs, targets, canonical_options=None):
    """Independent RPE and similarity-aligned camera-center ATE for evaluation."""
    se3_error = se3_xy_trajectory_error(outputs, targets)
    prepared = _poses_and_scales(outputs, targets, canonical_options)
    if prepared is None:
        return se3_error
    pred, gt, valid, _, _ = prepared
    angle, delta, pairs = _pairs(*prepared)
    index = torch.arange(len(valid), device=valid.device)
    adjacent = pairs & ((index[:, None] - index[None, :]).abs() == 1)
    metrics = {**se3_error, 'rpe_rot_deg': float(angle[pairs].mean() * (180. / math.pi)),
               'rpe_trans_normalized': float(delta[pairs].norm(dim=-1).mean())}
    if adjacent.any():
        metrics.update(rpe_rot_adjacent_deg=float(angle[adjacent].mean() * (180. / math.pi)),
                       rpe_trans_adjacent=float(delta[adjacent].norm(dim=-1).mean()))
    # Similarity alignment is evaluation-only; degenerate or too-short tracks
    # have no uniquely defined Sim(3) and do not report ATE.
    p, q = pred[valid, :3, 3], gt[valid, :3, 3]
    if len(p) >= 3:
        p0, q0 = p - p.mean(0), q - q.mean(0)
        variance = p0.square().sum()
        if variance > 1e-12:
            u, singular, vh = torch.linalg.svd(p0.T @ q0)
            sign = torch.ones(3, device=p.device)
            sign[-1] = torch.det(u @ vh).sign()
            rotation = u @ torch.diag(sign) @ vh
            scale = (singular * sign).sum() / variance
            aligned = scale * p0 @ rotation + q.mean(0)
            metrics['camera_trajectory_sim3_ate'] = float((aligned - q).square().sum(-1).mean().sqrt())
    return metrics


def token_rms_delta(current, previous):
    """Mean over tokens of channel-wise RMS changes, in float32."""
    return (current.float() - previous.float()).square().mean(-1).sqrt().mean().item()


DEFAULT_ADAPTIVE = {'min_calls': 4, 'max_calls': 16, 'patience': 2, 'max_camera_error_increase': .05}


def validation_rollout(model, sample, fixed_calls, adaptive, evaluate, uav_inputs, baseline_call=16,
                       stream_seed=None, canonical_options=None):
    """Evaluate fixed calls, with optional extra evaluations for adaptive stopping."""
    x0, pos, h, w = uav_inputs(model, sample)
    encoded, sat_mask = satellite_inputs(model, sample)
    sat0, sat_pos = model.satellite_tokens(encoded)
    sat = sat0
    required = set(fixed_calls) | {baseline_call}
    if adaptive is not None:
        required.update(range(adaptive['min_calls'], adaptive['max_calls'] + 1))
    values, outputs, trace = {}, {}, []
    z = None
    for call in range(1, max(required) + 1):
        previous_z, previous_sat = z, sat
        cross = [] if call in (1, 4, 8, 12, 16) else None
        z, sat = model.solve_iterations(x0, pos, sat, sat_pos, sat_mask, calls=1, initial_z=z, satellite0=sat0,
                                        cross_metrics=cross)
        if adaptive is not None:
            entry = {'solver_call': call}
            if previous_z is not None:
                entry.update(sat_spatial_delta=token_rms_delta(sat[:, 1:], previous_sat[:, 1:]),
                             sat_view_delta=token_rms_delta(sat[:, :1], previous_sat[:, :1]),
                             uav_camera_delta=token_rms_delta(z[:, :1], previous_z[:, :1]),
                             uav_spatial_delta=token_rms_delta(z[:, model.patch_start_idx:],
                                                              previous_z[:, model.patch_start_idx:]))
                entry['adaptive_delta'] = (entry['uav_camera_delta'] + entry['uav_spatial_delta']
                                           + entry['sat_view_delta'])
            if cross:
                entry.update({key: float(value) for key, value in cross[0].items()})
            trace.append(entry)
        if call in required:
            geo = model.satellite_readout(sat, sat_pos, encoded['grid_size'], sat_mask,
                                          alignment_init=sample.get('alignment_init'))
            output = dict(model.decode(z, h, w, pos), geo_state=geo)
            values[call] = evaluate(output)
            if cross:
                values[call].update({key: float(value) for key, value in cross[0].items()})
            if call == baseline_call:
                outputs[call] = output
    if stream_seed is not None and model.satellite_encoder.side and len(x0) >= 4 and baseline_call >= 2:
        # Same input, reference frame and solver budget as the full-visibility baseline.
        _, schedule = visibility_schedule(len(x0), encoded['ids'], baseline_call, 'streaming',
                                          rng=random.Random(stream_seed))
        z, geo = model.solve(x0, pos, encoded, calls=baseline_call, satellite_mask=sat_mask,
                             alignment_init=sample['alignment_init'], schedule=schedule)
        pred = model.decode(z, h, w, pos)
        canonical = canonicalize_geometry(pred['world_points'], pred['pose_enc'], **(canonical_options or {}))
        xy = project_to_satellite(canonical['cameras'], geo['phi'])
        error = (xy - sample['satellite_camera_pixels']).norm(dim=-1) * sample['satellite_gsd']
        values[baseline_call].update(masked_stream_xy_m=float(error.mean()),
                                     masked_stream_tail_xy_m=float(error[schedule[-1].frames[2:]].mean()))
    return values, trace, outputs


def simulate_adaptive(trace, threshold, min_calls=4, max_calls=16, patience=2):
    """Offline stopping based on the sum of camera, UAV spatial and satellite view deltas."""
    streak = 0
    for entry in trace:
        call = entry['solver_call']
        if call < min_calls:
            continue
        if call > max_calls:
            break
        streak = streak + 1 if entry['adaptive_delta'] < threshold else 0
        if streak >= patience:
            return call
    return max_calls


def calibrate_adaptive(windows, options):
    """Scan validation-derived thresholds; selection is in-sample, not a test estimate."""
    min_calls, max_calls = options['min_calls'], options['max_calls']
    patience = options['patience']
    deltas = [entry['adaptive_delta'] for window in windows for entry in window['trace']
              if min_calls <= entry['solver_call'] <= max_calls and math.isfinite(entry['adaptive_delta'])]
    if not deltas:
        return {'status': 'no_finite_deltas', 'candidates': []}
    quantiles = torch.tensor(deltas).quantile(torch.tensor([.1, .25, .5, .75, .9])).unique().tolist()
    comparable = [i for i, window in enumerate(windows) if all(
        'camera_xy_error_px' in window['values'][call]
        and math.isfinite(window['values'][call]['camera_xy_error_px'])
        for call in range(min_calls, max_calls + 1))]
    base_error = (sum(windows[i]['values'][max_calls]['camera_xy_error_px'] for i in comparable) / len(comparable)
                  if comparable else None)
    candidates = []
    for threshold in quantiles:
        stops = [simulate_adaptive(window['trace'], threshold, min_calls, max_calls, patience) for window in windows]
        rows = [window['values'][call] for window, call in zip(windows, stops)]
        metrics = average_metrics(rows)
        error = (sum(windows[i]['values'][stops[i]]['camera_xy_error_px'] for i in comparable) / len(comparable)
                 if comparable else None)
        eligible = error is not None and error <= base_error * (1 + options['max_camera_error_increase'])
        candidates.append({'threshold': threshold, 'mean_solver_calls': sum(stops) / len(stops),
                           'stops': stops, 'within_error_limit': eligible, **metrics})
    eligible = [row for row in candidates if row['within_error_limit']]
    selected = min(eligible, key=lambda row: row['mean_solver_calls']) if eligible else None
    return {'status': 'selected' if selected else 'no_candidate_within_error_limit',
            'baseline_solver_calls': max_calls, 'baseline_camera_xy_error_px': base_error,
            'camera_comparison_windows': len(comparable),
            'selection_note': 'Threshold selected and evaluated on the same validation windows.',
            'selected': selected, 'candidates': candidates}
