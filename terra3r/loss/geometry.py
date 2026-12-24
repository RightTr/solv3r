"""Relative geometry supervision in camera coordinates and across views."""
import math

import torch
import torch.nn.functional as F

from ..network.cameras import camera_ranges, pose_enc_to_extri_intri, canonicalize_geometry


def _mean(values, mask):
    return torch.where(mask, values, 0.).sum() / mask.sum().clamp_min(1)


def _log_norm(points):
    length = points.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return points * (torch.log1p(length) / length)


def _point_error(predicted, target, mask):
    """Log-norm distances, dropping the largest 5% per source view/pair."""
    errors = (_log_norm(predicted) - _log_norm(target)).norm(dim=-1).flatten(1)
    valid = mask.flatten(1)
    # Rank only the largest 5% in one batch. Each row drops floor(valid_count / 20).
    with torch.no_grad():
        k = errors.size(1) // 20
        indices = errors.masked_fill(~valid, -torch.inf).topk(k, dim=1).indices
        drop = torch.arange(k, device=errors.device) < valid.sum(1, keepdim=True) // 20
        outliers = torch.zeros_like(valid).scatter_(1, indices, drop)
    return _mean(errors, valid & ~outliers)


def _relative_poses(poses, source, destination):
    rotation = poses[:, :3, :3]
    centers = poses[:, :3, 3]
    inverse = rotation[destination].transpose(-1, -2)
    return inverse @ rotation[source], (inverse @ (centers[source] - centers[destination])[..., None])[..., 0]


def _rotation_error(predicted, target):
    error = predicted.transpose(-1, -2) @ target
    skew = torch.stack((error[..., 2, 1] - error[..., 1, 2],
                        error[..., 0, 2] - error[..., 2, 0],
                        error[..., 1, 0] - error[..., 0, 1]), -1)
    cosine = ((error.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * .5).clamp(-1, 1)
    # Equivalent to acos on SO(3), with a finite gradient at the identity.
    return torch.atan2(skew.norm(dim=-1) * .5, cosine)


def _corners(x):
    return x[:, :-1, :-1], x[:, :-1, 1:], x[:, 1:, 1:], x[:, 1:, :-1]


def _normals(points):
    corners = _corners(points)
    normals, quality = [], []
    for i, center in enumerate(corners):
        a, b = corners[(i + 1) % 4] - center, corners[i - 1] - center
        cross = torch.cross(a, b, dim=-1)
        normals.append(F.normalize(cross, dim=-1, eps=1e-8))
        with torch.no_grad():
            quality.append(cross.norm(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12))
    return torch.stack(normals), torch.stack(quality).amin(0)


def _normal_loss(predicted, target, mask, depth, depth_threshold):
    """Reject depth edges and the least reliable 10% of cells in each view."""
    valid = torch.stack(_corners(mask)).all(0)
    near, far = torch.aminmax(torch.stack(_corners(depth)), dim=0)
    valid &= far - near <= depth_threshold * near
    pred, pred_quality = _normals(predicted)
    gt, gt_quality = _normals(target)
    quality = torch.minimum(pred_quality, gt_quality)
    valid &= quality > 1e-6
    scores = quality.masked_fill(~valid, torch.nan).flatten(1)
    cutoff = torch.nanquantile(scores, .1, dim=1)
    valid &= quality >= cutoff[:, None, None]
    cosine = (pred * gt).sum(-1)
    angles = cosine.clamp(0., math.cos(math.pi / 180)).acos()
    return _mean(angles, valid.expand_as(angles))


def _canonical_loss(outputs, gt_points, gt_pose, pred_pose, depth, valid, canonical, options):
    """Supervise raw UAV outputs in one first-camera gauge, independently of SAH."""
    if not valid[0].any():
        # A GT first-camera scale cannot be defined without its surface points.
        zero = outputs['world_points'].new_zeros(())
        return {**dict.fromkeys(('geo_canonical', 'geo_canonical_point', 'geo_canonical_camera',
                                'geo_canonical_origin', 'geo_canonical_depth', 'geo_canonical_valid'), zero),
                'geo_depth_scale_ratio': zero + 1, 'geo_gt_scale_m': zero}
    gt_world = torch.einsum('nij,nhwj->nhwi', gt_pose[:, :3, :3], gt_points) + gt_pose[:, None, None, :3, 3]
    gt = canonicalize_geometry(gt_world.masked_fill(~valid[..., None], torch.nan), gt_pose[:, :3, 3], **options)
    pred_rotation, gt_rotation = pred_pose[0, :3, :3], gt_pose[0, :3, :3]
    pred_points = torch.where(valid[..., None], canonical['points'], 0.) @ pred_rotation
    target_points = torch.where(valid[..., None], gt['points'], 0.) @ gt_rotation
    point = _point_error(pred_points, target_points, valid)
    cameras = canonical['cameras'] @ pred_rotation
    gt_cameras = gt['cameras'] @ gt_rotation
    camera = _mean((_log_norm(cameras) - _log_norm(gt_cameras)).norm(dim=-1), valid.flatten(1).any(1))
    origins = ((outputs['rays'][..., 3:].float() - canonical['origin']) / canonical['scale']) @ pred_rotation
    origin = _point_error(origins, gt_cameras[:, None, None].expand_as(origins), valid)
    predicted_depth = outputs['depth'].float().squeeze(-1).clamp_min(1e-6)
    log_ratio = ((predicted_depth.log() - canonical['scale'].log()) -
                 (depth.clamp_min(1e-6).log() - gt['scale'].log()))
    depth_loss = _mean(log_ratio.abs(), valid)
    total = point + camera + origin + depth_loss
    return {'geo_canonical': total, 'geo_canonical_point': point, 'geo_canonical_camera': camera,
            'geo_canonical_origin': origin, 'geo_canonical_depth': depth_loss,
            'geo_depth_scale_ratio': _mean(log_ratio, valid).detach().exp(),
            'geo_canonical_valid': total.new_tensor(1.), 'geo_gt_scale_m': gt['scale']}


def _gravity_scale_loss(outputs, targets, gt_scale_m):
    """Score each frame before averaging so opposing errors cannot cancel."""
    # Each GT camera-to-world rotation expresses map +Z in its third row.
    up = targets['absolute_poses'][:, 2, :3].float()
    valid_up = torch.isfinite(up).all(-1) & (up.norm(dim=-1) > 1e-8)
    up = torch.where(valid_up[:, None], up, 0.)
    chord = (outputs['frame_gravity_camera'].float() - up).norm(dim=-1)
    gravity = F.smooth_l1_loss(chord, torch.zeros_like(chord), beta=.02, reduction='none')
    angle = torch.rad2deg(2 * (chord.detach() * .5).clamp_max(1).asin())

    # Camera units have one metric target per frame. Window units share a scalar.
    log_scale = outputs['frame_log_scale'].float().squeeze(-1)
    gsd = targets['satellite_gsd'].float().reshape(())
    valid_scale = torch.isfinite(gt_scale_m) & (gt_scale_m > 0) & torch.isfinite(gsd) & (gsd > 0)
    log_target = torch.where(valid_scale, gt_scale_m / gsd, 1.).log().expand_as(log_scale)
    scale = F.smooth_l1_loss(log_scale, log_target, beta=.05, reduction='none')
    relative = (log_scale.detach() - log_target).expm1().abs()
    valid_scale = valid_scale.expand_as(log_scale)
    return {'geo_gravity': _mean(gravity, valid_up), 'geo_scale': _mean(scale, valid_scale),
            'gravity_error_deg': _mean(angle, valid_up), 'scale_rel_error': _mean(relative, valid_scale)}


@torch.autocast(device_type='cuda', enabled=False)
@torch.autocast(device_type='cpu', enabled=False)
def relative_geometry_loss(outputs, targets, point_weight=10., relative_weight=10., ray_weight=1.,
                           translation_weight=1., rotation_weight=1., normal_weight=.1,
                           normal_depth_threshold=.05, canonical_weight=1., canonical=None, canonical_options=None,
                           gravity_weight=0., scale_weight=0.):
    """Six relative terms plus direct supervision in the shared canonical UAV gauge.

    World pointmaps are transformed by each predicted C2W pose before local
    supervision. Pose translations share their pointmap's normalization factor.
    The normal edge threshold is relative GT depth spread; it is an explicit
    implementation choice because the public loss description leaves it open.
    """
    world = outputs['world_points'].float()
    encoding = outputs['pose_enc'].float()
    depth = targets['depth'].float()
    views, height, width = depth.shape
    valid = torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        valid &= targets['depth_mask'].bool()
    clean_depth = torch.where(valid, depth, 0.)
    yy, xx = torch.meshgrid(torch.arange(height, device=depth.device, dtype=depth.dtype),
                            torch.arange(width, device=depth.device, dtype=depth.dtype), indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
    gt_rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(targets['K'].float()), pixels)
    gt_points = gt_rays * clean_depth[..., None]
    quat_norm = encoding[:, 3:7].norm(dim=-1)
    pose_input = encoding.clone()
    pose_input[quat_norm <= 1e-8, 3:7] = encoding.new_tensor((0., 0., 0., 1.))
    pose, intrinsics = pose_enc_to_extri_intri(pose_input, (height, width))
    gt_pose = targets['poses'].float()
    options = canonical_options or {}
    if canonical is None:
        canonical = canonicalize_geometry(world, pose_input, **options)
    canonical_metrics = _canonical_loss(outputs, gt_points, gt_pose, pose, clean_depth, valid, canonical, options)
    if 'camera_ranges' in outputs:
        # GT points are metric in each camera basis before relative normalization.
        # Use radial distances, not optical-axis depth, just as in the prediction.
        canonical_metrics['frame_gt_scale_m'] = camera_ranges(
            gt_points.masked_fill(~valid[..., None], torch.nan), gt_points.new_zeros(views, 3), **options)
    local = torch.einsum('nhwi,nij->nhwj', world - pose[:, None, None, :3, 3], pose[:, :3, :3])
    local = torch.where(valid[..., None], local, 0.)
    pred_norm = _mean(local.norm(dim=-1), valid).clamp_min(1e-6)
    gt_norm = _mean(gt_points.norm(dim=-1), valid).clamp_min(1e-6)
    local, gt_points = local / pred_norm, gt_points / gt_norm
    pose = torch.cat((pose[:, :3, :3], pose[:, :3, 3:4] / pred_norm), -1)
    gt_pose = torch.cat((gt_pose[:, :3, :3], gt_pose[:, :3, 3:4] / gt_norm), -1)
    scale_mask = valid & (local[..., 2] > 1e-6)
    ratios = gt_points[..., 2][scale_mask] / local[..., 2].detach()[scale_mask]
    scale = ratios.median() if ratios.numel() else local.new_tensor(1.)
    point = _point_error(scale * local, gt_points, valid)
    predicted_rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(intrinsics), pixels)
    ray = _mean((F.normalize(predicted_rays, dim=-1) - F.normalize(gt_rays, dim=-1)).norm(dim=-1), valid)
    pose_valid = valid.flatten(1).any(1) & (quat_norm >= .5)
    pair_valid = pose_valid[:, None] & pose_valid[None, :] & ~torch.eye(views, device=world.device, dtype=torch.bool)
    pairs = pair_valid.nonzero()
    if len(pairs) > 1024:
        pairs = pairs[torch.randperm(len(pairs), device=world.device)[:1024]]
    relative = translation = rotation = local.new_zeros(())
    if len(pairs):
        source, destination = pairs.unbind(-1)
        pred_r, pred_t = _relative_poses(pose, source, destination)
        gt_r, gt_t = _relative_poses(gt_pose, source, destination)
        translation = (_log_norm(scale * pred_t) - _log_norm(gt_t)).norm(dim=-1).mean()
        rotation = _rotation_error(pred_r, gt_r).mean()
        pair_count = min(views, len(pairs))
        if torch.is_grad_enabled():
            chosen = torch.randperm(len(pairs), device=world.device)[:pair_count]
        else:
            chosen = torch.linspace(0, len(pairs) - 1, pair_count, device=world.device).long()
        i = source[chosen]
        pred_relative = torch.einsum('nij,nhwj->nhwi', pred_r[chosen], local[i]) + pred_t[chosen, None, None]
        gt_relative = torch.einsum('nij,nhwj->nhwi', gt_r[chosen], gt_points[i]) + gt_t[chosen, None, None]
        relative = _point_error(scale * pred_relative, gt_relative, valid[i])
    normal = _normal_loss(local, gt_points, valid, clean_depth, normal_depth_threshold)
    quaternion = .1 * F.relu(1. - quat_norm).square().mean()
    total = (point_weight * point + relative_weight * relative + ray_weight * ray +
             translation_weight * translation + rotation_weight * (rotation + quaternion) + normal_weight * normal +
             canonical_weight * canonical_metrics['geo_canonical'])
    if gravity_weight or scale_weight:
        gt_scale = canonical_metrics.get('frame_gt_scale_m', canonical_metrics['geo_gt_scale_m'])
        direct = _gravity_scale_loss(outputs, targets, gt_scale)
        total = total + gravity_weight * direct['geo_gravity'] + scale_weight * direct['geo_scale']
        canonical_metrics.update(direct)
    return {'geo_total': total, 'geo_point': point, 'geo_relative': relative, 'geo_ray': ray,
            'geo_translation': translation, 'geo_rotation': rotation, 'geo_normal': normal,
            'geo_quaternion': quaternion, 'geo_alignment_scale': scale, **canonical_metrics}
