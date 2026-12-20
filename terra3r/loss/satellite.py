"""Satellite camera, point and height supervision in crop pixels."""
import torch
import torch.nn.functional as F

from ..network.cameras import canonicalize_geometry
from ..network.sah import project_to_satellite, satellite_axes


def _pixel_loss(pred, target, beta):
    """Mean smooth L1 in normalized pixels, including empty selections."""
    return F.smooth_l1_loss(pred / 512., target / 512., beta=beta, reduction='sum') / max(pred.numel(), 1)


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None):
    """Supervise all finite camera XY targets and only covered point labels."""
    weights = {'camera_xy': 0., 'point_xy': 1., 'point_3d': 0., **(weights or {})}
    phi = outputs['geo_state']['phi']
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))

    # An oblique camera can observe the crop while its centre lies outside it.
    camera_gt = targets['satellite_camera_pixels'].float()
    valid_camera = torch.isfinite(camera_gt).all(dim=-1)
    camera_xy = project_to_satellite(canonical['cameras'][valid_camera], phi)
    camera_loss = _pixel_loss(camera_xy, camera_gt[valid_camera], delta)

    mask = targets['satellite_point_mask'].bool()
    points = canonical['points'][mask]
    xy = project_to_satellite(points, phi)
    gt = targets['satellite_point_pixels'][mask].float()
    point_loss = _pixel_loss(xy, gt, delta)
    point_3d = xy.new_zeros(())
    if weights['point_3d']:
        _, gravity, _, _ = satellite_axes(phi)
        z = phi[5].exp() * (points * gravity).sum(-1)
        height = targets['satellite_point_height_px'][mask].float()
        point_3d = _pixel_loss(torch.cat((xy, z[:, None]), -1), torch.cat((gt, height[:, None]), -1), delta)

    total = weights['camera_xy'] * camera_loss + weights['point_xy'] * point_loss + weights['point_3d'] * point_3d
    return {'sat_total': total, 'sat_camera_xy': camera_loss, 'sat_point_xy': point_loss, 'sat_point_3d': point_3d}


def satellite_height_loss(predicted, targets):
    """Remove the shared vertical offset over observed height pixels."""
    mask = targets['satellite_height_mask'].bool()
    pred = predicted[mask].float()
    gt = targets['satellite_height_gt'][mask].float()
    count = max(pred.numel(), 1)
    pred = pred - pred.sum() / count
    gt = gt - gt.sum() / count
    loss = _pixel_loss(pred, gt, beta=1.)
    error_m = (pred - gt).detach() * targets['satellite_gsd']
    return {'sat_height_total': loss, 'sat_height_loss': loss,
            'sat_height_valid_fraction': mask.float().mean(),
            'sat_height_relative_mae_m': error_m.abs().sum() / count,
            'sat_height_relative_rmse_m': (error_m.square().sum() / count).sqrt()}
