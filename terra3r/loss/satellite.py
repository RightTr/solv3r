"""Satellite point and height supervision in crop pixels."""
import torch
import torch.nn.functional as F

from ..network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from ..network.sah import camera_heading, frame_projection, project_to_satellite, satellite_axes


def _pixel_loss(pred, target, beta):
    """Mean smooth L1 in normalized pixels, including empty selections."""
    return F.smooth_l1_loss(pred / 512., target / 512., beta=beta, reduction='sum') / max(pred.numel(), 1)


@torch.no_grad()
def _yaw_target(outputs, targets):
    """Project the reconstruction horizontal reference into the GT raster."""
    rotation = targets['absolute_poses'][:, :3, :3].float()
    with torch.autocast(device_type=rotation.device.type, enabled=False):
        if 'frame_phi' not in outputs['geo_state']:
            # Chunk heading is relative to the reconstruction, camera heading to the camera itself.
            pose, _ = pose_enc_to_extri_intri(outputs['pose_enc'][:1].float())
            rotation = rotation[:1] @ pose[:, :3, :3].mT
        axes = torch.cat((targets['satellite_axes_xy'].float() @ rotation[:, :2], rotation[:, 2:]), 1)
        return camera_heading(axes)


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

    state = outputs['geo_state']
    frames = state.get('frame_phi')
    if frames is not None:
        with torch.autocast(device_type=phi.device.type, enabled=False):
            camera_xy = frames[valid_camera, 6:8]
            xyz = frame_projection(state, canonical['cameras'], canonical['points'])[mask]
    else:
        # Both training stages project the entire chunk with its shared Sim(3).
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
        losses['xy'] = losses['camera_xy'] if frames is not None else _pixel_loss(phi[6:8], target, delta)
    if weights.get('yaw'):
        yaw = state.get('frame_phi', phi[None])[:, 3:5]
        losses['yaw'] = .5 * (yaw - _yaw_target(outputs, targets)).square().sum(-1).mean()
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
