"""Relative geometry supervision in camera coordinates and across views."""
import math

import torch
import torch.nn.functional as F

from ..network.cameras import pose_enc_to_extri_intri, canonicalize_geometry


def _mean(values, mask):
    return torch.where(mask, values, 0.).sum() / mask.sum().clamp_min(1)


def _log_norm(points):
    length = points.norm(dim=-1, keepdim=True)
    factor = torch.where(length > 1e-8, torch.log1p(length) / length.clamp_min(1e-8), 1.)
    return points * factor


def _point_error(predicted, target, mask):
    """Log-norm distances, dropping the largest 5% per source view/pair."""
    errors = (_log_norm(predicted) - _log_norm(target)).norm(dim=-1)
    total, count = errors.sum() * 0, 0
    for error, valid in zip(errors, mask):
        selected = error[valid]
        keep = math.ceil(.95 * selected.numel())
        if keep:
            total = total + selected.topk(keep, largest=False).values.sum()
            count += keep
    return total / max(count, 1)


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


def _normal_loss(predicted, target, mask, depth, depth_threshold):
    """Four oriented triangles per 2x2 cell; reject edges and degeneracy."""
    pred_corners = (predicted[:, :-1, :-1], predicted[:, :-1, 1:],
                    predicted[:, 1:, 1:], predicted[:, 1:, :-1])
    gt_corners = (target[:, :-1, :-1], target[:, :-1, 1:],
                  target[:, 1:, 1:], target[:, 1:, :-1])
    valid = mask[:, :-1, :-1] & mask[:, :-1, 1:] & mask[:, 1:, 1:] & mask[:, 1:, :-1]
    depths = torch.stack((depth[:, :-1, :-1], depth[:, :-1, 1:],
                          depth[:, 1:, 1:], depth[:, 1:, :-1]))
    valid &= depths.amax(0) - depths.amin(0) <= depth_threshold * depths.amin(0)
    pred_normals, gt_normals, quality = [], [], []
    for i in range(4):
        pred_a = pred_corners[(i + 1) % 4] - pred_corners[i]
        pred_b = pred_corners[(i - 1) % 4] - pred_corners[i]
        gt_a = gt_corners[(i + 1) % 4] - gt_corners[i]
        gt_b = gt_corners[(i - 1) % 4] - gt_corners[i]
        pn, gn = torch.cross(pred_a, pred_b, dim=-1), torch.cross(gt_a, gt_b, dim=-1)
        pred_normals.append(F.normalize(pn, dim=-1, eps=1e-8))
        gt_normals.append(F.normalize(gn, dim=-1, eps=1e-8))
        pred_quality = pn.norm(dim=-1) / (pred_a.norm(dim=-1) * pred_b.norm(dim=-1)).clamp_min(1e-12)
        gt_quality = gn.norm(dim=-1) / (gt_a.norm(dim=-1) * gt_b.norm(dim=-1)).clamp_min(1e-12)
        quality.append(torch.minimum(pred_quality, gt_quality))
    quality = torch.stack(quality).amin(0).detach()
    reliable = torch.zeros_like(valid)
    for i in range(len(valid)):
        usable = valid[i] & (quality[i] > 1e-6)
        if usable.any():
            cutoff = quality[i][usable].quantile(.1)
            reliable[i] = usable & (quality[i] >= cutoff)
    cosine = (torch.stack(pred_normals) * torch.stack(gt_normals)).sum(-1)
    angles = cosine.clamp(0., math.cos(math.pi / 180)).acos()
    return _mean(angles, reliable[None].expand_as(angles))


def _canonical_loss(outputs, gt_points, gt_pose, pred_pose, depth, valid, canonical, options):
    """Supervise raw UAV outputs in one first-camera gauge, independently of SAH."""
    if not valid[0].any():
        # A GT first-camera scale cannot be defined without its surface points.
        zero = outputs['world_points'].sum() * 0
        return {**dict.fromkeys(('geo_canonical', 'geo_canonical_point', 'geo_canonical_camera',
                                'geo_canonical_origin', 'geo_canonical_depth', 'geo_canonical_valid'), zero),
                'geo_depth_scale_ratio': zero + 1}
    gt_world = torch.einsum('nij,nhwj->nhwi', gt_pose[:, :3, :3], gt_points) + gt_pose[:, None, None, :3, 3]
    gt_encoding = torch.zeros_like(outputs['pose_enc'].float())
    gt_encoding[:, :3] = gt_pose[:, :3, 3]
    gt_encoding[:, 6] = 1.
    gt = canonicalize_geometry(torch.where(valid[..., None], gt_world, float('nan')),
                               gt_encoding, **options)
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
            'geo_canonical_valid': total.new_tensor(1.)}


@torch.autocast(device_type='cuda', enabled=False)
@torch.autocast(device_type='cpu', enabled=False)
def relative_geometry_loss(outputs, targets, point_weight=10., relative_weight=10., ray_weight=1.,
                           translation_weight=1., rotation_weight=1., normal_weight=.1,
                           normal_depth_threshold=.05, canonical_weight=1., canonical=None, canonical_options=None):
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
    # Rotation decoding must remain defined even for a temporarily zero quaternion.
    quat_norm = encoding[:, 3:7].norm(dim=-1)
    identity = encoding.new_tensor((0., 0., 0., 1.))
    safe_encoding = torch.cat((encoding[:, :3], torch.where(quat_norm[:, None] > 1e-8,
                                                            encoding[:, 3:7], identity), encoding[:, 7:]), -1)
    pose, intrinsics = pose_enc_to_extri_intri(safe_encoding, (height, width))
    if canonical is None:
        canonical = canonicalize_geometry(world, safe_encoding, **(canonical_options or {}))
    canonical_metrics = _canonical_loss(outputs, gt_points, targets['poses'].float(), pose,
                                         clean_depth, valid, canonical, canonical_options or {})
    local = torch.einsum('nhwi,nij->nhwj', world - pose[:, None, None, :3, 3], pose[:, :3, :3])
    local = torch.where(valid[..., None], local, 0.)
    pred_norm = _mean(local.norm(dim=-1), valid).clamp_min(1e-6)
    gt_norm = _mean(gt_points.norm(dim=-1), valid).clamp_min(1e-6)
    local, gt_points = local / pred_norm, gt_points / gt_norm
    pose = torch.cat((pose[:, :3, :3], pose[:, :3, 3:4] / pred_norm), -1)
    gt_pose = targets['poses'].float()
    gt_pose = torch.cat((gt_pose[:, :3, :3], gt_pose[:, :3, 3:4] / gt_norm), -1)
    scale_mask = valid & (local[..., 2] > 1e-6)
    scale = ((gt_points[..., 2][scale_mask] / local[..., 2][scale_mask]).median().detach()
             if scale_mask.any() else local.new_tensor(1.))
    point = _point_error(scale * local, gt_points, valid)
    predicted_rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(intrinsics), pixels)
    ray = _mean((F.normalize(predicted_rays, dim=-1) - F.normalize(gt_rays, dim=-1)).norm(dim=-1), valid)
    pose_valid = valid.flatten(1).any(1) & (quat_norm >= .5)
    pair_valid = pose_valid[:, None] & pose_valid[None, :] & ~torch.eye(views, device=world.device, dtype=torch.bool)
    pairs = pair_valid.nonzero()
    if len(pairs) > 1024:
        pairs = pairs[torch.randperm(len(pairs), device=world.device)[:1024]]
    zero = local.sum() * 0
    relative, translation, rotation = zero, zero, zero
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
    return {'geo_total': total, 'geo_point': point, 'geo_relative': relative, 'geo_ray': ray,
            'geo_translation': translation, 'geo_rotation': rotation, 'geo_normal': normal,
            'geo_quaternion': quaternion, 'geo_alignment_scale': scale, **canonical_metrics}
