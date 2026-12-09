"""Solv3R-style geometry supervision; scale estimators are an implementation choice."""
import torch
import torch.nn.functional as F

from solv3r.network.cameras import pose_enc_to_extri_intri
from ..network.cameras import canonicalize_geometry


def geometry_targets(targets):
    """Construct first-camera-frame geometry from Z-depth and C2W poses."""
    depth = targets['depth'].float()
    poses = targets['poses'].float()
    K = targets['K'].float()
    _, h, w = depth.shape
    y, x = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype),
                          torch.arange(w, device=depth.device, dtype=depth.dtype), indexing='ij')
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    camera_rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(K), pixels)
    directions = torch.einsum('nij,nhwj->nhwi', poses[:, :3, :3], camera_rays)
    origins = poses[:, None, None, :3, 3].expand_as(directions)
    mask = torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        mask = mask & targets['depth_mask'].bool()
    clean_depth = torch.where(mask, depth, 0.)
    points = origins + directions * clean_depth[..., None]
    return {'depth': clean_depth, 'mask': mask, 'poses': poses,
            'rays': torch.cat((directions, origins), dim=-1), 'points': points}


def _masked_mean(value, mask):
    return torch.where(mask, value, 0.).sum() / mask.sum().clamp_min(1)


def solv3r_loss(outputs, targets, ray_weight=1., camera_weight=1., log_depth_weight=.5,
                depth_gradient_weight=0., view_scale_weight=1.5, geometry_scale_weight=1.5,
                scale_consistency_mode='canonical', canonical=None, canonical_options=None):
    gt = geometry_targets(targets)
    depth = outputs['depth'].float().squeeze(-1)
    rays = outputs['rays'].float()
    pose = pose_enc_to_extri_intri(outputs['pose_enc'].float())[0]
    mask = gt['mask'] & torch.isfinite(depth) & (depth > 0)
    # Positive scale maps predictions to GT; use equal weight per valid view.
    log_error = torch.log(gt['depth'].clamp_min(1e-6)) - torch.log(depth.clamp_min(1e-6))
    count = mask.sum(dim=(-2, -1))
    view_valid = count > 0
    view_offset = torch.where(mask, log_error, 0.).sum(dim=(-2, -1)) / count.clamp_min(1)
    window_offset = _masked_mean(view_offset, view_valid)
    scale = window_offset.exp()
    log_depth = _masked_mean((log_error - view_offset[:, None, None]).abs(), mask)
    direction = _masked_mean((rays[..., :3] - gt['rays'][..., :3]).abs().mean(-1), mask)
    # Express translation differences in scene units so a global rescaling of
    # predictions leaves the objective unchanged.
    scene_scale = _masked_mean(gt['points'].norm(dim=-1), gt['mask']).clamp_min(1e-6)
    ray_origin = _masked_mean((scale * rays[..., 3:] - gt['rays'][..., 3:]).abs().mean(-1), mask) / scene_scale
    relative = pose[:-1, :3, :3].transpose(-1, -2) @ pose[1:, :3, :3]
    gt_relative = gt['poses'][:-1, :3, :3].transpose(-1, -2) @ gt['poses'][1:, :3, :3]
    error = relative.transpose(-1, -2) @ gt_relative
    skew = torch.stack((error[..., 2, 1] - error[..., 1, 2], error[..., 0, 2] - error[..., 2, 0],
                        error[..., 1, 0] - error[..., 0, 1]), -1)
    angle = torch.atan2(skew.norm(dim=-1) * .5,
                        ((error.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * .5).clamp(-1, 1))
    delta = pose[1:, :3, 3] - pose[:-1, :3, 3]
    gt_delta = gt['poses'][1:, :3, 3] - gt['poses'][:-1, :3, 3]
    delta = torch.einsum('nij,nj->ni', pose[:-1, :3, :3].transpose(-1, -2), delta)
    gt_delta = torch.einsum('nij,nj->ni', gt['poses'][:-1, :3, :3].transpose(-1, -2), gt_delta)
    pair_valid = view_valid[:-1] & view_valid[1:]
    motion_valid = pair_valid & (gt_delta.norm(dim=-1) > 1e-6)
    camera = _masked_mean(angle, pair_valid) + _masked_mean(
        (F.normalize(delta, dim=-1, eps=1e-6) - F.normalize(gt_delta, dim=-1, eps=1e-6)).norm(dim=-1), motion_valid)
    if scale_consistency_mode == 'legacy':
        view_scale = _masked_mean((view_offset - window_offset).abs(), view_valid)
        centers = (scale * pose[:, :3, 3] - gt['poses'][:, :3, 3]).abs().mean(-1)
        geometry_scale = _masked_mean(centers, view_valid) / scene_scale + ray_origin
        ray = direction + ray_origin
    elif scale_consistency_mode == 'canonical':
        if canonical is None:
            canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
        gt_pose_enc = torch.zeros_like(outputs['pose_enc'].float())
        gt_pose_enc[:, :3] = gt['poses'][:, :3, 3]
        gt_pose_enc[:, 6] = 1.
        gt_points = torch.where(gt['mask'][..., None], gt['points'], float('nan'))
        gt_canonical = canonicalize_geometry(gt_points, gt_pose_enc, **(canonical_options or {}))
        view_scale = _masked_mean((log_error + canonical['scale'].log() - gt_canonical['scale'].log()).abs(), mask)
        # Rotate row vectors into each reconstruction's first camera frame.
        pred_rotation, gt_rotation = pose[0, :3, :3], gt['poses'][0, :3, :3]
        pred_centers = canonical['cameras'] @ pred_rotation
        gt_centers = gt_canonical['cameras'] @ gt_rotation
        centers = (pred_centers - gt_centers).abs().mean(-1)
        pred_origins = ((rays[..., 3:] - canonical['origin']) / canonical['scale']) @ pred_rotation
        gt_origins = ((gt['rays'][..., 3:] - gt_canonical['origin']) / gt_canonical['scale']) @ gt_rotation
        origins = (pred_origins - gt_origins).abs().mean(-1)
        geometry_scale = _masked_mean(centers, view_valid) + _masked_mean(origins, mask)
        ray = direction
    else:
        raise ValueError(f'Unknown scale consistency mode: {scale_consistency_mode}')
    gradient = depth.sum() * 0.
    if depth_gradient_weight:
        residual = (log_error - view_offset[:, None, None])
        for stride in (1, 2, 4):
            for axis in (-1, -2):
                first = residual.narrow(axis, 0, residual.shape[axis] - stride)
                second = residual.narrow(axis, stride, residual.shape[axis] - stride)
                valid = mask.narrow(axis, 0, mask.shape[axis] - stride) & mask.narrow(axis, stride, mask.shape[axis] - stride)
                gradient = gradient + _masked_mean((first - second).abs(), valid) / 6.
    total = (ray_weight * ray + camera_weight * camera + log_depth_weight * log_depth +
             depth_gradient_weight * gradient + view_scale_weight * view_scale + geometry_scale_weight * geometry_scale)
    return {'geo_total': total, 'geo_ray': ray, 'geo_camera': camera, 'geo_log_depth': log_depth,
            'geo_depth_gradient': gradient, 'geo_view_scale': view_scale, 'geo_geometry_scale': geometry_scale}
