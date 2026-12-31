"""Terra3R validation metrics and satellite ablations."""
import json
import math
from statistics import median
from itertools import zip_longest

import torch
import torch.nn.functional as F

from terra3r.loss.decoupled import alignment_diagnostics, target_phi
from terra3r.loss.geometry import _relative_poses, _rotation_error
from terra3r.network.sah import satellite_projection
from terra3r.network.cameras import pose_enc_to_extri_intri, canonicalize_geometry, pixel_grid, valid_depth
from tqdm.auto import tqdm

from .terra3r_utils import move, run_window, window_inputs


def satellite_ablation_inputs(dataset, sample, patch_size, seed):
    """Replace only DOP RGB, retaining the original crop geometry and validity."""
    crop = sample['satellite_crop']
    image = sample['satellite_context']
    height, width = image.shape[-2:]
    valid = crop.context_valid.to(image.device)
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
    def variant(rgb):
        border = (height - crop.hw[0]) // 2
        centre = rgb[:, border:-border, border:-border]
        return {'satellite_context': rgb, 'satellite': centre * crop.valid_mask.to(rgb.device)}

    return {'wrong': variant(wrong), 'shuffle': variant(shuffle)}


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
    projection = alignment_projection(pred, sample, canonical_options)
    return projected_metrics(pred, sample, *projection)


def alignment_projection(pred, sample, canonical_options=None):
    """Use the same SAH projection and in-crop point selection for metrics and exports."""
    canonical = canonicalize_geometry(pred['world_points'].detach(), pred['pose_enc'].detach(), **(canonical_options or {}))
    project = satellite_projection(pred['geo_state']['phi'])
    predicted, predicted_points = project(canonical['cameras']), project(canonical['points'])
    mask_points = sample['satellite_point_mask'].bool()
    truth_points = sample['satellite_point_pixels'].float()
    h, w = sample['satellite'].shape[-2:]
    mask_points = (mask_points & torch.isfinite(predicted_points).all(-1) & torch.isfinite(truth_points).all(-1)
                   & (truth_points[..., 0] >= -.5) & (truth_points[..., 0] < w - .5)
                   & (truth_points[..., 1] >= -.5) & (truth_points[..., 1] < h - .5))
    return canonical, predicted, predicted_points, truth_points, mask_points


def projected_metrics(pred, sample, canonical, predicted, predicted_points, truth_points, mask_points):
    phi = pred['geo_state']['phi'].detach().float()
    truth = sample['satellite_camera_pixels'].float()
    # A valid camera can lie outside its observed ground footprint.
    mask = torch.isfinite(predicted).all(-1) & torch.isfinite(truth).all(-1)
    depth_valid = valid_depth(sample['depth'], sample.get('depth_mask'))
    point_coverage = sample['satellite_point_mask'].bool() & depth_valid
    result = {
        'camera_inside_dop_fraction': float(sample['camera_mask'].float().mean()),
        'point_inside_dop_fraction': float(point_coverage.sum() / depth_valid.sum().clamp_min(1)),
        # Per-frame coverage catches windows where the first-frame prior crop
        # no longer contains later UAV observations.
        'camera_inside_dop_fraction_by_frame': sample['camera_mask'].float().tolist(),
        'point_inside_dop_fraction_by_frame': (point_coverage.flatten(1).sum(1) /
                                                depth_valid.flatten(1).sum(1).clamp_min(1)).tolist(),
    }
    gsd = sample['satellite_gsd']
    if sample.get('alignment_init') is None:
        result['refined_first_camera_xy_error_m'] = float((predicted[0] - truth[0]).norm() * gsd)
    else:
        initial = sample['alignment_init']
        initial_pixels = satellite_projection(initial)(canonical['cameras'])
        initial_mask = mask & torch.isfinite(initial_pixels).all(-1)
        result.update(first_camera_metrics(sample, initial_pixels[0], predicted[0]))
        if initial_mask.any():
            delta = initial_pixels[initial_mask] - truth[initial_mask]
            result['initial_camera_xy_error_m'] = float(delta.norm(dim=-1).mean() * gsd)
    if not mask.any():
        return result
    delta = predicted[mask] - truth[mask]
    error = delta.norm(dim=-1).mean()
    result.update(camera_xy_error_px=float(error), refined_camera_xy_error_m=float(error * gsd),
                  camera_trajectory_satellite_xy_rmse_m=float(delta.square().sum(-1).mean().sqrt() * gsd))
    if 'initial_camera_xy_error_m' in result:
        improvement = result['initial_camera_xy_error_m'] - result['refined_camera_xy_error_m']
        result.update(alignment_improvement_m=improvement,
                      alignment_correction_success=float(improvement > 0),
                      correction_translation_m=float((phi[6:8] - initial[6:8]).norm() * gsd))
    ray_centers = pred['rays'].detach().float()[..., 3:].mean(dim=(1, 2))
    ray_centers = (ray_centers - canonical['origin']) / canonical['scale']
    result['camera_ray_center_gap_canonical'] = float(
        (ray_centers - canonical['cameras']).norm(dim=-1).mean())
    ray_xy = satellite_projection(phi)(ray_centers)
    result['camera_ray_center_gap_px'] = float((ray_xy - predicted).norm(dim=-1).mean())
    result.update(canonical_scale=float(canonical['scale']),
                  raw_uav_scale=float(canonical['raw_scale']),
                  canonical_scale_valid=bool(canonical['scale_valid']),
                  canonical_valid_points=int(canonical['valid_points']),
                  canonical_sampled_points=canonical['sampled_points'],
                  sah_log_scale=float(phi[5]), sah_scale=float(phi[5].exp()),
                  pixel_scale=float(phi[5].exp() / canonical['scale']))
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
        if key in ('scale_ratio_median', 'yaw_err_median_deg'):
            result[key] = median(values)
        elif isinstance(values[0], list):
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
    mask = torch.isfinite(encoding[:, :7]).all(-1) & (encoding[:, 3:7].norm(dim=-1) > 1e-8)
    mask &= torch.isfinite(gt[:, :3, :4]).all(dim=(-1, -2))
    if len(mask) < 2 or not mask[0] or mask.sum() < 2:
        return None
    # Preserve frame indices for adjacent-pair metrics, replacing invalid poses with identity.
    identity = encoding.new_tensor([0., 0., 0., 0., 0., 0., 1.])
    safe_encoding = torch.where(mask[:, None], encoding[:, :7], identity)
    pred = pose_enc_to_extri_intri(safe_encoding)[0]
    gt = torch.where(mask[:, None, None], torch.nan_to_num(gt), torch.eye(4, device=gt.device, dtype=gt.dtype))
    depth = targets['depth'][0].float()
    intr = targets['K'][0].float()
    valid = valid_depth(depth, targets['depth_mask'][0] if 'depth_mask' in targets else None)
    if not torch.isfinite(intr).all():
        return None
    inverse, info = torch.linalg.inv_ex(intr)
    if info != 0:
        return None
    rays = torch.einsum('ij,hwj->hwi', inverse, pixel_grid(depth))
    points = (rays * torch.where(valid, depth, 0.)[..., None]) @ gt[0, :3, :3].T + gt[0, :3, 3]
    points = points.masked_fill(~valid[..., None], float('nan'))
    # Canonical scale only samples the first view.
    options = canonical_options or {}
    try:
        pred_scale = canonicalize_geometry(outputs['world_points'][:1].detach(), safe_encoding[:1].detach(), **options)['scale']
        gt_scale = canonicalize_geometry(points[None], gt[:1, :3, 3], **options)['scale']
    except ValueError:
        return None
    return pred, gt, mask, pred_scale, gt_scale


def _pairs(pred, gt, mask, pred_scale, gt_scale):
    n = len(mask)
    ids = torch.arange(n, device=mask.device)
    source, destination = ids[None, :], ids[:, None]
    rotation, trans = _relative_poses(pred, source, destination)
    gt_rotation, gt_trans = _relative_poses(gt, source, destination)
    angle = _rotation_error(rotation, gt_rotation)
    pairs = mask[:, None] & mask[None, :] & ~torch.eye(n, device=mask.device, dtype=torch.bool)
    return angle, trans / pred_scale - gt_trans / gt_scale, pairs


def _aligned_centers(p, q, *, similarity=False):
    """Fit a proper rotation and optionally a uniform scale to valid camera pairs."""
    p0, q0 = p - p.mean(0), q - q.mean(0)
    variance = p0.square().sum()
    if similarity and not variance > 1e-12:
        return None
    u, singular, vh = torch.linalg.svd(p0.T @ q0)
    sign = torch.ones(3, device=p.device)
    sign[-1] = torch.det(u @ vh).sign()
    rotation = u @ torch.diag(sign) @ vh
    if similarity:
        p0 = ((singular * sign).sum() / variance) * p0
    return p0 @ rotation + q.mean(0)


@torch.no_grad()
@torch.autocast(device_type='cuda', enabled=False)
@torch.autocast(device_type='cpu', enabled=False)
def se3_xy_trajectory_error(outputs, targets):
    """Rigidly align camera centers in 3D, then report horizontal RMSE in meters."""
    predicted = outputs['pose_enc'][:, :3].detach().float()
    truth = targets['absolute_poses'].double()[:, :3, 3]
    truth = (truth - truth[0]).float()
    valid = torch.isfinite(predicted).all(-1) & torch.isfinite(truth).all(-1)
    p, q = predicted[valid], truth[valid]
    if len(p) < 3:
        return {}
    aligned = _aligned_centers(p, q)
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
        aligned = _aligned_centers(p, q, similarity=True)
        if aligned is not None:
            metrics['camera_trajectory_sim3_ate'] = float((aligned - q).square().sum(-1).mean().sqrt())
    return metrics


def xy_probe_positions(sample, radius_m=5.):
    center = sample['satellite_camera_pixels'][0].float()
    offsets = center.new_tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    return center + offsets * (radius_m / sample['satellite_gsd'])


def xy_probe_metrics(pred, sample, positions):
    center, xm, xp, ym, yp = pred['extra_xy'].float()
    step = positions[2, 0] - positions[1, 0]
    response = 1. - torch.stack((xp[0] - xm[0], yp[1] - ym[1])) / step
    prior = sample['alignment_init'].reshape(8)[6:].float()
    correction = pred['geo_state']['phi'][6:8].float() - prior
    # Evaluate both directions of each axis on the same crop and solver state.
    shifted = pred['extra_xy'][1:].float()
    target = positions[0] - positions[1:]
    toward_gt = ((shifted - positions[1:]) * target).sum(-1) > 0
    error = (shifted - positions[0]).norm(dim=-1)
    return dict(xy_prior_response=float(response.mean()),
                xy_probe_direction_accuracy=float(toward_gt.float().mean()),
                xy_probe_both_directions=float(toward_gt.reshape(2, 2).all(-1).float().mean()),
                xy_probe_error_m=float(error.mean() * sample['satellite_gsd']),
                xy_probe_success=float((error < target.norm(dim=-1)).float().mean()),
                xy_prior_response_x=float(response[0]), xy_prior_response_y=float(response[1]),
                xy_perfect_prior_error_m=float((center - positions[0]).norm() * sample['satellite_gsd']),
                xy_correction_direction_accuracy=float((correction @ (positions[0] - prior)) > 0))


def _evaluate_window(model, criterion, sample, calls, canonical, probe_xy=False):
    """Decode once after the configured solver iterations."""
    cross = {}
    inputs = window_inputs(model, sample)
    positions = xy_probe_positions(sample) if probe_xy else None
    pred = run_window(model, sample, inputs, calls, supervised=True, cross_metrics=cross,
                      canonical_options=canonical, extra_xy=positions)[0]
    losses = criterion(pred, sample, canonical=pred['canonical'])
    with torch.autocast(device_type=pred['pose_enc'].device.type, enabled=False):
        phi = pred['geo_state']['phi'].float()
        camera = pose_enc_to_extri_intri(pred['pose_enc'][:1].float())[0]
        up = sample['absolute_poses'][0, 2, :3].float() @ camera[0, :3, :3].T
        if up.norm() > 1e-8:
            losses['chunk_gravity_error_deg'] = torch.rad2deg((phi[:3] @ up).clamp(-1, 1).acos())
        scale = losses.get('geo_gt_scale_m')
        if scale is not None and scale > 0:
            if 'xy_center_err_m' not in losses:
                gt = target_phi(pred, sample, scale)
                losses.update(alignment_diagnostics(phi, gt, pred['canonical']['points_center'],
                                                    sample, pred['pose_enc']))
            losses['chunk_scale_rel_error'] = (phi[5].exp() * sample['satellite_gsd'] / scale - 1).abs()
    return {**{k: float(v) for k, v in losses.items()}, **geometry_metrics(pred, sample),
            **(xy_probe_metrics(pred, sample, positions) if probe_xy else {}),
            **trajectory_metrics(pred, sample, canonical), **alignment_metrics(pred, sample, canonical),
            **{k: float(v) for k, v in cross.items()}}


@torch.no_grad()
def run_validation(model, criterion, loader, args, step, output, write_log):
    records = []
    device = next(model.parameters()).device
    for sample in tqdm(loader, desc='Validation', unit='window', leave=False):
        sample = move(sample, device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            records.append(_evaluate_window(model, criterion, sample, args.solver_calls, args.canonical_options,
                                            probe_xy=bool(getattr(args, 'xy_pair', None)) and not args.model.get('absolute_alignment')))

    report = dict(step=step, results=[])
    if records:
        metrics = dict(solver_calls=args.solver_calls, **average_metrics(records))
        report['results'].append(metrics)
        write_log(dict(split='validation', step=step, **metrics))
        diagnostics = ('xy_center_err_m', 'c0_xy_err_m', 'along_axis_bias_c0_m', 'along_axis_bias_center_m',
                       'scale_ratio_median', 'gravity_pitch_signed_deg', 'yaw_err_mean_deg', 'yaw_err_median_deg')
        extra = ''.join(f' {k}={metrics[k]:.4f}' for k in diagnostics if k in metrics)
        tqdm.write(f"step={step} solver_calls={args.solver_calls} val={metrics['total']:.4f}{extra}")
    (output / 'val').mkdir(exist_ok=True)
    (output / 'val' / f'step_{step:06d}.json').write_text(json.dumps(report, indent=2) + '\n')
    return metrics['total'] if records else None
