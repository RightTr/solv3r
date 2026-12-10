"""Satellite camera and point-pixel supervision."""
import torch
import torch.nn.functional as F

from ..network.sah import activate_phi, project_to_satellite
from ..network.cameras import canonicalize_geometry


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None):
    """Align all valid predicted canonical points with satellite pixel labels."""
    weights = {'camera_xy': 0., 'point_xy': 1., **(weights or {})}
    phi = activate_phi(outputs['geo_state']['phi'])
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
    cameras = canonical['cameras']
    gt_camera = targets['satellite_camera_pixels'].float()
    camera_valid = torch.isfinite(cameras).all(-1) & torch.isfinite(gt_camera).all(-1)
    if 'camera_mask' in targets:
        camera_valid &= targets['camera_mask'].bool()
    if camera_valid.any():
        camera_pixels = project_to_satellite(cameras[camera_valid], phi)
        camera_loss = F.smooth_l1_loss(camera_pixels / 512., gt_camera[camera_valid] / 512., beta=delta)
    else:
        camera_loss = phi.sum() * 0
    points = canonical['points']
    gt = targets['satellite_point_pixels'].float()
    h, w = targets['satellite'].shape[-2:]
    valid = (targets['satellite_point_mask'].bool() & torch.isfinite(points).all(-1)
             & torch.isfinite(gt).all(-1) & (gt[..., 0] >= 0) & (gt[..., 0] < w)
             & (gt[..., 1] >= 0) & (gt[..., 1] < h))
    if valid.any():
        predicted = project_to_satellite(points[valid], phi)
        loss = F.smooth_l1_loss(predicted / 512., gt[valid] / 512., beta=delta)
    else:
        loss = phi.sum() * 0
    total = weights['camera_xy'] * camera_loss + weights['point_xy'] * loss
    return {'sat_total': total, 'sat_camera_xy': camera_loss, 'sat_point_xy': loss}
