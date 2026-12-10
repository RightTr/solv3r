"""Satellite camera and point-pixel supervision."""
import torch
import torch.nn.functional as F

from ..network.sah import activate_phi, project_to_satellite, satellite_axes
from ..network.cameras import canonicalize_geometry


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None):
    """Align valid canonical points and cameras in satellite pixel coordinates."""
    weights = {'camera_xy': 0., 'point_xy': 1., 'point_3d': 0., **(weights or {})}
    phi = activate_phi(outputs['geo_state']['phi'])
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
    norm = float(max(targets['satellite'].shape[-2:]))
    cameras = canonical['cameras']
    gt_camera = targets['satellite_camera_pixels'].float()
    camera_valid = torch.isfinite(cameras).all(-1) & torch.isfinite(gt_camera).all(-1)
    if 'camera_mask' in targets:
        camera_valid &= targets['camera_mask'].bool()
    if camera_valid.any():
        camera_pixels = project_to_satellite(cameras[camera_valid], phi)
        camera_loss = F.smooth_l1_loss(camera_pixels / norm, gt_camera[camera_valid] / norm, beta=delta)
    else:
        camera_loss = phi.sum() * 0
    points = canonical['points']
    gt = targets['satellite_point_pixels'].float()
    valid = (targets['satellite_point_mask'].bool() & torch.isfinite(points).all(-1)
             & torch.isfinite(gt).all(-1))
    if weights['point_3d']:
        height = targets['satellite_point_height_px'].float()
        valid &= torch.isfinite(height)
    if valid.any():
        selected_points = points[valid]
        predicted = project_to_satellite(selected_points, phi)
        point_loss = F.smooth_l1_loss(predicted / norm, gt[valid] / norm, beta=delta)
        if weights['point_3d']:
            _, gravity, _, _ = satellite_axes(phi)
            predicted_z = phi[5].exp() * (selected_points * gravity).sum(-1)
            pred_xyz = torch.cat((predicted, predicted_z[:, None]), -1)
            target_xyz = torch.cat((gt[valid], height[valid][:, None]), -1)
            point_3d = F.smooth_l1_loss(pred_xyz / norm, target_xyz / norm, beta=delta)
        else:
            point_3d = phi.sum() * 0
    else:
        point_loss = point_3d = phi.sum() * 0

    total = (weights['camera_xy'] * camera_loss + weights['point_xy'] * point_loss
             + weights['point_3d'] * point_3d)
    return {'sat_total': total, 'sat_camera_xy': camera_loss, 'sat_point_xy': point_loss,
            'sat_point_3d': point_3d}
