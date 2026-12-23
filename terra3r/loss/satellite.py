"""Satellite point and height supervision in crop pixels."""
import torch
import torch
import torch.nn.functional as F

from ..network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from ..network.sah import project_to_satellite, satellite_axes


def _pixel_loss(pred, target, beta):
    """Mean smooth L1 in normalized pixels, including empty selections."""
    return F.smooth_l1_loss(pred / 512., target / 512., beta=beta, reduction='sum') / max(pred.numel(), 1)


@torch.no_grad()
def _yaw_target(outputs, targets):
    """Project the reconstruction horizontal reference into the GT raster."""
    pose, _ = pose_enc_to_extri_intri(outputs['pose_enc'][:1].float())
    with torch.autocast(device_type=pose.device.type, enabled=False):
        rotation = targets['absolute_poses'][0, :3, :3].float() @ pose[0, :3, :3].T
        # Match the X/Y reference switch in satellite_axes at steep tilt.
        reference = torch.where(rotation[2, 0].abs() >= .9, rotation[:2, 1], rotation[:2, 0])
        return F.normalize(targets['satellite_axes_xy'].float() @ reference, dim=0)


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None, gamma=None):
    """Supervise SAH parameters and joint projections at each selected pass."""
    weights = {'point_3d': 1., 'camera_xy': 1., **(weights or {})}
    state = outputs['geo_state']
    history = state.get('sah_history') if gamma is not None else None
    estimates = history if history is not None else (state['phi'],)
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
    camera_gt = targets['satellite_camera_pixels'].float()
    valid_camera = torch.isfinite(camera_gt).all(-1)
    cameras = canonical['cameras'][valid_camera]
    first_gt = camera_gt[0]
    camera_gt = camera_gt[valid_camera]
    mask = targets['satellite_point_mask'].bool()
    points = canonical['points'][mask]
    height = targets['satellite_point_height_px'][mask].float()
    gt = torch.cat((targets['satellite_point_pixels'][mask].float(), height[:, None]), -1)

    # Gravity and scale are shared by all XY/yaw refinements.
    phi = estimates[-1]
    _, gravity, _, _ = satellite_axes(phi)
    z = phi[5].exp() * (points * gravity).sum(-1)
    losses = {'camera_xy': [], 'point_3d': []}
    if weights.get('xy'):
        losses['xy'] = []
    if weights.get('yaw'):
        yaw_gt = _yaw_target(outputs, targets)
        losses['yaw'] = []
    for phi in estimates:
        losses['camera_xy'].append(_pixel_loss(project_to_satellite(cameras, phi), camera_gt, delta))
        xy = project_to_satellite(points, phi)
        losses['point_3d'].append(_pixel_loss(torch.cat((xy, z[:, None]), -1), gt, delta))
        if 'xy' in losses:
            target = torch.where(valid_camera[0], first_gt, phi[6:8].detach())
            losses['xy'].append(_pixel_loss(phi[6:8], target, delta))
        if 'yaw' in losses:
            # Half squared unit chord equals 1 - cos(angle error), including at ±pi.
            losses['yaw'].append(.5 * (phi[3:5] - yaw_gt).square().sum())

    factors = [gamma ** i for i in reversed(range(len(estimates)))] if history is not None else [1.]
    norm = sum(factors)
    metrics = {}
    for name, values in losses.items():
        metrics[f'sat_{name}'] = sum(w * loss for w, loss in zip(factors, values)) / norm
        if history is not None:
            for i, loss in enumerate(values, 1):
                metrics[f'sat_{name}_iter{i}'] = loss.detach()
    metrics['sat_total'] = sum(weights[name] * metrics[f'sat_{name}'] for name in losses)
    return metrics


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
