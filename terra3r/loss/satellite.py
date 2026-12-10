"""Satellite camera-position supervision."""
import torch
import torch.nn.functional as F

from ..network.sah import activate_phi, project_to_satellite
from ..network.cameras import canonicalize_geometry

def masked_mean(values, mask):
    mask = mask.bool() & torch.isfinite(values)
    return torch.where(mask, values, torch.zeros_like(values)).sum() / mask.sum().clamp_min(1)


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None):
    """Supervise camera positions in satellite pixels."""
    weights = {'camera_xy': 1., **(weights or {})}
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
    return {'sat_total': weights['camera_xy'] * camera_loss, 'sat_camera_xy': camera_loss}
