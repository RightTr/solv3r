"""Satellite point and height supervision in crop pixels."""
import torch
import torch.nn.functional as F

from ..network.cameras import canonicalize_geometry
from ..network.sah import project_to_satellite, satellite_axes


def _pixel_loss(pred, target, beta):
    """Mean smooth L1 in normalized pixels, including empty selections."""
    return F.smooth_l1_loss(pred / 512., target / 512., beta=beta, reduction='sum') / max(pred.numel(), 1)


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None, gamma=None):
    """Supervise camera XY and point XYZ, optionally across all SAH estimates."""
    weights = {'point_3d': 1., 'camera_xy': 1., **(weights or {})}
    state = outputs['geo_state']
    history = state.get('sah_history') if gamma is not None else None
    estimates = history if history is not None else (state['phi'],)
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
    camera_gt = targets['satellite_camera_pixels'].float()
    valid_camera = torch.isfinite(camera_gt).all(-1)
    cameras, camera_gt = canonical['cameras'][valid_camera], camera_gt[valid_camera]
    mask = targets['satellite_point_mask'].bool()
    points = canonical['points'][mask]
    height = targets['satellite_point_height_px'][mask].float()
    gt = torch.cat((targets['satellite_point_pixels'][mask].float(), height[:, None]), -1)

    # Gravity and scale are shared by all XY/yaw refinements.
    phi = estimates[-1]
    _, gravity, _, _ = satellite_axes(phi)
    z = phi[5].exp() * (points * gravity).sum(-1)
    camera_losses, point_losses = [], []
    for phi in estimates:
        camera_losses.append(_pixel_loss(project_to_satellite(cameras, phi), camera_gt, delta))
        xy = project_to_satellite(points, phi)
        point_losses.append(_pixel_loss(torch.cat((xy, z[:, None]), -1), gt, delta))

    camera_loss, point_loss = camera_losses[-1], point_losses[-1]
    metrics = {}
    if history is not None:
        factors = [gamma ** i for i in reversed(range(len(estimates)))]
        norm = sum(factors)
        camera_loss = sum(w * loss for w, loss in zip(factors, camera_losses)) / norm
        point_loss = sum(w * loss for w, loss in zip(factors, point_losses)) / norm
        for i, (cam, point) in enumerate(zip(camera_losses, point_losses), 1):
            metrics[f'sat_camera_xy_iter{i}'] = cam.detach()
            metrics[f'sat_point_3d_iter{i}'] = point.detach()
    return {'sat_total': weights['point_3d'] * point_loss + weights['camera_xy'] * camera_loss,
            'sat_point_3d': point_loss, 'sat_camera_xy': camera_loss, **metrics}


def satellite_height_loss(predicted, targets):
    """Remove the shared vertical offset over observed height pixels."""
    mask = targets['satellite_height_mask'].bool()
    pred = predicted[mask].float()
    gt = targets['satellite_height_gt'][mask].float()
    count = max(pred.numel(), 1)
    pred = pred - pred.sum() / count
    gt = gt - gt.sum() / count
    loss = _pixel_loss(pred, gt, beta=0.01)
    error_m = (pred - gt).detach() * targets['satellite_gsd']
    return {'sat_height_total': loss, 'sat_height_loss': loss,
            'sat_height_valid_fraction': mask.float().mean(),
            'sat_height_relative_mae_m': error_m.abs().sum() / count,
            'sat_height_relative_rmse_m': (error_m.square().sum() / count).sqrt()}
