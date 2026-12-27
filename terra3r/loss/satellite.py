"""First-camera localization, relative XY and map-plane heights in crop pixels."""
import math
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


def gsd_consistency(outputs, paired, targets):
    """Compare physical scale, camera-frame gravity and map XY across two pixel grids."""
    a, b = targets['satellite_crop'], targets['paired_crop']
    phi, other = outputs['geo_state']['phi'], paired['geo_state']['phi']
    scale = (phi[5] - other[5] - math.log(b.gsd / a.gsd)).abs()
    gravity = (outputs['frame_gravity_camera'] - paired['frame_gravity_camera']).norm(dim=-1).mean()

    def map_xy(crop, xy):
        transform = crop.pixel_to_global.to(xy.device)
        return transform[:2, :2] @ xy.double() + transform[:2, 2]

    delta = (map_xy(a, phi[6:8]) - map_xy(b, other[6:8])).float()
    unit_m = SAH_XY_UNIT * math.sqrt(a.gsd * b.gsd)
    xy = F.smooth_l1_loss(delta / unit_m, torch.zeros_like(delta), beta=.01)
    return scale, gravity, xy


def satellite_loss(outputs, targets, weights=None, delta=0.01, canonical_options=None, canonical=None,
                   projection_weight=1., paired=None):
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
        local = canonical['points'][mask].float()
        points = scale * (local @ axes.T)
        points[:, 2] += agl_px
    losses = {
        'first_agl': F.smooth_l1_loss(agl_px.log(), gt_agl_px.log(), beta=.1),
        'first_xy': F.smooth_l1_loss(phi[6:8] / SAH_XY_UNIT, origin / SAH_XY_UNIT, beta=delta),
        'first_yaw': (phi[3:5] - yaw).norm(),
        'relative_camera_xy': _pixel_loss(cameras, relative_gt[valid], delta),
        'point_3d': _pixel_loss(points, point_gt, delta),
    }
    metrics = {f'sat_{name}': loss for name, loss in losses.items()}
    error_px = (agl_px.detach() - gt_agl_px).abs()
    metrics['initial_agl_error_m'] = (targets['agl_px'] - gt_agl_px).abs() * gsd
    metrics['refined_agl_error_m'] = error_px * gsd
    metrics['agl_rel_error'] = error_px / gt_agl_px
    metrics['point_height_mae_m'] = (points[:, 2].detach() - height).abs().sum() * gsd / max(height.numel(), 1)
    direct = sum(weights.get(k, 1.) * losses[k] for k in ('first_xy', 'first_yaw', 'first_agl'))
    projected = sum(weights.get(k, 1.) * losses[k] for k in ('relative_camera_xy', 'point_3d'))
    total = direct + projection_weight * projected
    if paired is not None:
        scale_gap, gravity_gap, xy_gap = gsd_consistency(outputs, paired, targets)
        metrics.update(gsd_scale=scale_gap, gsd_gravity=gravity_gap, gsd_xy=xy_gap)
        total = total + weights.get('gsd_consistency', .1) * (scale_gap + gravity_gap + xy_gap)
    metrics['sat_total'] = total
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
