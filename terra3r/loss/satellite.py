"""Satellite pixel correspondence and scale supervision."""
import torch
import torch.nn.functional as F

from ..network.sah import activate_phi, project_to_satellite
from ..network.cameras import canonicalize_geometry

def masked_mean(values, mask):
    mask = mask.bool() & torch.isfinite(values)
    return torch.where(mask, values, torch.zeros_like(values)).sum() / mask.sum().clamp_min(1)


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None):
    """Supervise pixel reprojection and scale from pixel correspondences."""
    weights = {'camera_xy': 1., 'scale': 1., **(weights or {})}
    phi = activate_phi(outputs['geo_state']['phi'])
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
    size = max(targets['satellite'].shape[-2:])
    camera_xy = project_to_satellite(canonical['cameras'], phi)
    gt_camera = targets['satellite_camera_pixels'].float()
    valid_camera = torch.isfinite(gt_camera).all(-1) & torch.isfinite(camera_xy).all(-1)
    if 'camera_mask' in targets:
        valid_camera &= targets['camera_mask'].bool()
    camera_loss = masked_mean(F.smooth_l1_loss(camera_xy / size, torch.nan_to_num(gt_camera) / size,
                                                reduction='none', beta=delta).mean(-1), valid_camera)
    pred_xy = project_to_satellite(torch.nan_to_num(canonical['points']), phi)
    gt_xy = targets['satellite_point_pixels'].float()
    h, w = targets['satellite'].shape[-2:]
    valid = (targets['satellite_point_mask'].bool() & torch.isfinite(gt_xy).all(-1)
             & torch.isfinite(outputs['world_points']).all(-1)
             & (gt_xy[..., 0] >= 0) & (gt_xy[..., 0] < w)
             & (gt_xy[..., 1] >= 0) & (gt_xy[..., 1] < h))
    indices = valid.flatten().nonzero().flatten()
    indices = indices[torch.randperm(indices.numel(), device=indices.device)[:256]]
    predicted = pred_xy.reshape(-1, 2)[indices]
    truth = gt_xy.reshape(-1, 2)[indices]
    offset = max(1, len(indices) // 2)
    pred_distance = (predicted - predicted.roll(offset, 0)).norm(dim=-1)
    gt_distance = (truth - truth.roll(offset, 0)).norm(dim=-1)
    scale_loss = masked_mean((pred_distance.clamp_min(1e-6).log() - gt_distance.clamp_min(1e-6).log()).abs(),
                             gt_distance >= 4.)
    total = weights['camera_xy'] * camera_loss + weights['scale'] * scale_loss
    return {'sat_total': total, 'sat_camera_xy': camera_loss, 'sat_scale': scale_loss}
