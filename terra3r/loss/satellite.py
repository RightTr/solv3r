"""First-camera localization and joint camera/point projection in crop pixels."""
import torch
import torch.nn.functional as F

from ..network.cameras import pose_enc_to_extri_intri
from ..network.sah import SAH_XY_PX, activate_phi, horizontal_reference, satellite_projection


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


@torch.no_grad()
def projection_metrics(outputs, targets, canonical, delta=0.01):
    """Report joint projection errors without coupling the four alignment losses."""
    raw_phi = outputs['geo_state']['phi']
    phi = activate_phi(raw_phi)
    camera_gt = targets['satellite_camera_pixels'].float()
    valid = torch.isfinite(camera_gt).all(-1)
    gsd = targets['satellite_gsd'].float()
    relative = 'relative_z_m' in outputs['geo_state']
    agl_px = phi.new_zeros(()) if relative else outputs['geo_state']['agl_px']
    gt_agl_px = phi.new_zeros(()) if relative else targets['agl_gt_px']

    # Use the same predicted map projection as validation, including the first camera.
    project = satellite_projection(raw_phi)
    mask = targets['satellite_point_mask'].bool()
    # Heights share the map reference plane. XY is absolute in the crop.
    height = targets['satellite_point_height_px'][mask].float() + gt_agl_px
    point_gt = torch.cat((targets['satellite_point_pixels'][mask].float(), height[:, None]), -1)
    cameras = project(canonical['cameras'][valid])
    local = canonical['points'][mask].float()
    z = phi[5].exp() * (local * phi[:3]).sum(-1) + agl_px
    points = torch.cat((project(local), z[:, None]), -1)
    xy_factor = 1. / SAH_XY_PX
    losses = {
        'first_xy': F.smooth_l1_loss(phi[6:8] * xy_factor, camera_gt[0] * xy_factor, beta=delta),
        'first_yaw': (phi[3:5] - _first_yaw(outputs, targets)).norm(),
        'camera_xy': _pixel_loss(cameras, camera_gt[valid], delta),
        'point_3d': _pixel_loss(points, point_gt, delta),
    }
    metrics = {f'sat_{name}': loss for name, loss in losses.items()}
    if not relative:
        metrics['sat_first_agl'] = F.smooth_l1_loss(agl_px.log(), gt_agl_px.log(), beta=.1)
        error_px = (agl_px.detach() - gt_agl_px).abs()
        if targets.get('agl_px') is not None:
            metrics['initial_agl_error_m'] = (targets['agl_px'] - gt_agl_px).abs() * gsd
        metrics['refined_agl_error_m'] = error_px * gsd
        metrics['agl_rel_error'] = error_px / gt_agl_px
    metrics['point_height_mae_m'] = (z.detach() - height).abs().sum() * gsd / max(height.numel(), 1)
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
