"""First-camera localization and joint camera/point projection in crop pixels."""
import torch
import torch.nn.functional as F

from ..network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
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


def xy_response_loss(first, second, shift):
    """Final-position disagreement equals the residual difference plus the injected shift."""
    distance = shift.float().norm().clamp_min(1e-6)
    gap = (second.float() - first.float()) / distance
    return F.smooth_l1_loss(gap, torch.zeros_like(gap), beta=.01)


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None,
                   projection_weight=1.):
    """Supervise the first pose directly and the whole window in map coordinates."""
    weights = weights or {}
    raw_phi = outputs['geo_state']['phi']
    phi = activate_phi(raw_phi)
    if canonical is None:
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(canonical_options or {}))
    camera_gt = targets['satellite_camera_pixels'].float()
    valid = torch.isfinite(camera_gt).all(-1)
    gsd = targets['satellite_gsd'].float()
    agl_px = outputs['geo_state']['agl_px']
    gt_agl_px = targets['agl_gt_px']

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
        'first_agl': F.smooth_l1_loss(agl_px.log(), gt_agl_px.log(), beta=.1),
        'first_xy': F.smooth_l1_loss(phi[6:8] * xy_factor, camera_gt[0] * xy_factor, beta=delta),
        'first_yaw': (phi[3:5] - _first_yaw(outputs, targets)).norm(),
        'camera_xy': _pixel_loss(cameras, camera_gt[valid], delta),
        'point_3d': _pixel_loss(points, point_gt, delta),
    }
    if 'xy_pair_shift' in outputs:
        other = outputs['extra_xy'][0].float()
        other_loss = F.smooth_l1_loss(other * xy_factor, camera_gt[0] * xy_factor, beta=delta)
        losses['first_xy'] = (losses['first_xy'] + other_loss) * .5
    metrics = {f'sat_{name}': loss for name, loss in losses.items()}
    error_px = (agl_px.detach() - gt_agl_px).abs()
    if targets.get('agl_px') is not None:
        metrics['initial_agl_error_m'] = (targets['agl_px'] - gt_agl_px).abs() * gsd
    metrics['refined_agl_error_m'] = error_px * gsd
    metrics['agl_rel_error'] = error_px / gt_agl_px
    metrics['point_height_mae_m'] = (z.detach() - height).abs().sum() * gsd / max(height.numel(), 1)
    direct = sum(weights.get(k, 1.) * losses[k] for k in ('first_xy', 'first_yaw', 'first_agl'))
    projected = sum(weights.get(k, 1.) * losses[k] for k in ('camera_xy', 'point_3d'))
    metrics['sat_total'] = direct + projection_weight * projected
    if 'xy_pair_shift' in outputs:
        shift = outputs['xy_pair_shift']
        response = xy_response_loss(phi[6:8], other, shift)
        metrics['sat_xy_response_loss'] = response
        metrics['xy_pair_shift_m'] = shift.norm() * gsd
        metrics['xy_pair_gap_m'] = (other - phi[6:8]).norm() * gsd
        metrics['sat_total'] = metrics['sat_total'] + outputs['xy_response_weight'] * response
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
