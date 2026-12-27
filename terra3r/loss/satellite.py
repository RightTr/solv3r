"""First-camera localization, relative XY and map-plane heights in crop pixels."""
import torch
import torch.nn.functional as F

from ..network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from ..network.sah import SAH_XY_UNIT, activate_phi, chunk_axes, horizontal_reference


def _pixel_loss(pred, target, beta):
    """Mean smooth L1 in normalized pixels, including empty selections."""
    return F.smooth_l1_loss(pred / 512., target / 512., beta=beta, reduction='sum') / max(pred.numel(), 1)


@torch.no_grad()
def _first_yaw(outputs, targets):
    """Express the first GT camera heading in the reconstruction and crop bases."""
    rotation = targets['absolute_poses'][0, :3, :3].float()
    with torch.autocast(device_type=rotation.device.type, enabled=False):
        pose, _ = pose_enc_to_extri_intri(outputs['pose_enc'][:1].float())
        to_world = rotation @ pose[0, :3, :3].T
        ref = horizontal_reference(to_world[2])
        return F.normalize(targets['satellite_axes_xy'].float() @ (to_world[:2] @ ref), dim=0)


def _first_pose_loss(phi, xy, yaw, delta):
    # RMS projection error of the two endpoints xy ± SAH_XY_UNIT * yaw.
    # Symmetry prevents a heading error from shifting the camera centre.
    residual = torch.cat((phi[6:8] - xy, SAH_XY_UNIT * (phi[3:5] - yaw)))
    error = residual.norm()
    return _pixel_loss(error, torch.zeros_like(error), delta)


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None):
    """Only the first camera supervises the shared XY and yaw."""
    weights = weights or {}
    phi = activate_phi(outputs['geo_state']['phi'])
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
    camera_gt = targets['satellite_camera_pixels'].float()
    origin = camera_gt[0]
    yaw = _first_yaw(outputs, targets)
    gsd = targets['satellite_gsd'].float()
    agl_px = outputs['geo_state']['agl_px']
    gt_agl_px = targets['agl_gt_px']

    # Keep horizontal offsets in the GT heading frame, independent of SAH XY/yaw.
    axes = chunk_axes(torch.cat((phi[:3], yaw)))
    scale = phi[5].exp()
    relative_gt = camera_gt[1:] - origin
    valid = torch.isfinite(relative_gt).all(-1)
    mask = targets['satellite_point_mask'].bool()
    # Both point clouds start at camera 0. Lift each Z by its own camera height.
    height = targets['satellite_point_height_px'][mask].float() + gt_agl_px
    xy = targets['satellite_point_pixels'][mask].float() - origin
    point_gt = torch.cat((xy, height[:, None]), -1)
    with torch.autocast(device_type=phi.device.type, enabled=False):
        cameras = scale * (canonical['cameras'][1:][valid].float() @ axes[:2].T)
        points = scale * (canonical['points'][mask].float() @ axes.T)
        points[:, 2] += agl_px
    losses = {
        'first_agl': F.smooth_l1_loss(agl_px.log(), gt_agl_px.log(), beta=.1),
        'first_xy_yaw': _first_pose_loss(phi, origin, yaw, delta),
        'relative_camera_xy': _pixel_loss(cameras, relative_gt[valid], delta),
        'point_3d': _pixel_loss(points, point_gt, delta),
    }
    metrics = {f'sat_{name}': loss for name, loss in losses.items()}
    error_px = (agl_px.detach() - gt_agl_px).abs()
    metrics['initial_agl_error_m'] = (targets['agl_px'] - gt_agl_px).abs() * gsd
    metrics['refined_agl_error_m'] = error_px * gsd
    metrics['agl_rel_error'] = error_px / gt_agl_px
    metrics['point_height_mae_m'] = (points[:, 2].detach() - height).abs().sum() * gsd / max(height.numel(), 1)
    metrics['sat_total'] = sum(weights.get(name, 1.) * loss for name, loss in losses.items())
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
