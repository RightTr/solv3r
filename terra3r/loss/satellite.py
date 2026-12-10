"""Satellite camera and point-pixel supervision."""
import torch
import torch.nn.functional as F

from ..network.sah import activate_phi, project_to_satellite, satellite_axes
from ..network.cameras import canonicalize_geometry


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None):
    """Align sampled canonical points and cameras in satellite pixel coordinates."""
    weights = {'camera_xy': 0., 'point_xy': 1., 'point_3d': 0., **(weights or {})}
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
    if weights['point_3d']:
        height = targets['satellite_point_height_px'].float()
        valid &= torch.isfinite(height)
    coords = valid.nonzero()
    if coords.numel():
        views, height_px, width_px = valid.shape
        bins = coords[:, 0] * 64 + (coords[:, 1] * 8 // height_px) * 8 + coords[:, 2] * 8 // width_px
        order = torch.randperm(len(coords), device=coords.device)
        first = torch.full((views * 64,), len(order), dtype=torch.long, device=coords.device)
        first.scatter_reduce_(0, bins[order], torch.arange(len(order), device=coords.device),
                              reduce='amin', include_self=True)
        selected = order[first[first < len(order)]]
        if len(selected) > 256:
            selected = selected[torch.randperm(len(selected), device=coords.device)[:256]]
        v, y, x = coords[selected].unbind(-1)
        selected_points = points[v, y, x]
        predicted = project_to_satellite(selected_points, phi)
        point_loss = F.smooth_l1_loss(predicted / 512., gt[v, y, x] / 512., beta=delta)
        if weights['point_3d']:
            _, gravity, _, _ = satellite_axes(phi)
            predicted_z = phi[5].exp() * (selected_points * gravity).sum(-1)
            pred_xyz = torch.cat((predicted, predicted_z[:, None]), -1)
            target_xyz = torch.cat((gt[v, y, x], height[v, y, x, None]), -1)
            point_3d = F.smooth_l1_loss(pred_xyz / 512., target_xyz / 512., beta=delta)
        else:
            point_3d = phi.sum() * 0
    else:
        point_loss = point_3d = phi.sum() * 0

    total = (weights['camera_xy'] * camera_loss + weights['point_xy'] * point_loss
             + weights['point_3d'] * point_3d)
    return {'sat_total': total, 'sat_camera_xy': camera_loss, 'sat_point_xy': point_loss,
            'sat_point_3d': point_3d}
