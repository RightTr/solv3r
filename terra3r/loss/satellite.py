"""Satellite point and height supervision in crop pixels."""
import torch
import torch.nn.functional as F

from ..network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from ..network.sah import frame_axes, project_to_satellite, satellite_axes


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


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None):
    """Supervise SAH parameters and joint projections for one window."""
    weights = {'point_3d': 1., 'camera_xy': 1., **(weights or {})}
    phi = outputs['geo_state']['phi']
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
    camera_gt = targets['satellite_camera_pixels'].float()
    valid_camera = torch.isfinite(camera_gt).all(-1)
    first_gt = camera_gt[0]
    camera_gt = camera_gt[valid_camera]
    mask = targets['satellite_point_mask'].bool()
    height = targets['satellite_point_height_px'][mask].float()
    gt = torch.cat((targets['satellite_point_pixels'][mask].float(), height[:, None]), -1)

    if 'stream' in targets:
        # Preserve frame indices through projection, then apply the sparse supervision masks.
        with torch.autocast(device_type=phi.device.type, enabled=False):
            axes = frame_axes(phi, outputs['frame_gravity'].float())
            transform = axes * outputs['frame_scale'].float()[:, :, None]
            camera_xy = (transform[:, :2] @ canonical['cameras'][:, :, None]).squeeze(-1) + phi[6:8]
            camera_xy = camera_xy[valid_camera]
            projected = canonical['points'].flatten(1, 2) @ transform.mT
            xyz = projected.reshape_as(canonical['points'])[mask] + F.pad(phi[6:8], (0, 1))
    else:
        cameras = canonical['cameras'][valid_camera]
        points = canonical['points'][mask]
        _, gravity, _, _ = satellite_axes(phi)
        z = phi[5].exp() * (points * gravity).sum(-1)
        xyz = torch.cat((project_to_satellite(points, phi), z[:, None]), -1)
        camera_xy = project_to_satellite(cameras, phi)
    losses = {
        'camera_xy': _pixel_loss(camera_xy, camera_gt, delta),
        'point_3d': _pixel_loss(xyz, gt, delta),
    }
    if weights.get('xy'):
        target = torch.where(valid_camera[0], first_gt, phi[6:8].detach())
        losses['xy'] = _pixel_loss(phi[6:8], target, delta)
    if weights.get('yaw'):
        # Half squared unit chord equals 1 - cos(angle error), including at ±pi.
        losses['yaw'] = .5 * (phi[3:5] - _yaw_target(outputs, targets)).square().sum()
    metrics = {f'sat_{name}': loss for name, loss in losses.items()}
    metrics['sat_total'] = sum(weights[name] * loss for name, loss in losses.items())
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
