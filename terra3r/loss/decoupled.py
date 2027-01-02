"""Single-variable alignment supervision in the shared first-camera gauge."""

import torch
from torch.nn import functional as F

from ..network.cameras import pose_enc_to_extri_intri
from ..network.sah import chunk_axes, recover_origin_xy, satellite_projection
from .satellite import _first_yaw


@torch.no_grad()
def target_phi(outputs, targets, scale_m):
    pose = pose_enc_to_extri_intri(outputs['pose_enc'][:1].float())[0][0, :3, :3]
    up = targets['absolute_poses'][0, 2, :3].float() @ pose.T
    log_s = (scale_m / targets['satellite_gsd']).log().reshape(1)
    return torch.cat((F.normalize(up, dim=0), _first_yaw(outputs, targets), log_s,
                      targets['satellite_camera_pixels'][0].float()))


def _up_loss(pred, targets, patch_size):
    # Image derivative of the projection along world up at each patch centre.
    h, w = targets['depth'].shape[-2:]
    k = targets['K'].float()
    up = targets['absolute_poses'][:, 2, :3].float()
    y, x = torch.meshgrid(torch.arange(h // patch_size, device=k.device),
                          torch.arange(w // patch_size, device=k.device), indexing='ij')
    pixels = (torch.stack((x, y), -1).reshape(-1, 2) + .5) * patch_size - .5
    v = (k @ up[..., None]).squeeze(-1)
    delta = v[:, None, :2] - pixels * v[:, None, 2:]
    valid = delta.norm(dim=-1) >= 1e-3
    err = 1 - (pred * F.normalize(delta, dim=-1)).sum(-1)
    return err[valid].sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def alignment_diagnostics(phi, gt, center, targets, pose_enc):
    gsd = targets['satellite_gsd']
    axis = targets['absolute_poses'][0, :2, 2].float()
    forward = targets['satellite_axes_xy'].float() @ F.normalize(axis, dim=0)
    c0 = (phi[6:8] - gt[6:8]) * gsd
    cloud = (satellite_projection(phi)(center) - satellite_projection(gt)(center)) * gsd
    yaw = torch.rad2deg(torch.atan2(phi[3]*gt[4] - phi[4]*gt[3], phi[3:5] @ gt[3:5])).abs()
    metrics = dict(c0_xy_err_m=c0.norm(), xy_center_err_m=cloud.norm(),
                   scale_ratio_median=(phi[5] - gt[5]).exp(),
                   yaw_err_mean_deg=yaw, yaw_err_median_deg=yaw)
    if axis.norm() > 1e-6:
        metrics.update(along_axis_bias_c0_m=c0 @ forward, along_axis_bias_center_m=cloud @ forward)
    pose = pose_enc_to_extri_intri(pose_enc[:1].float())[0][0, :3, 2]
    # Elevation of the optical axis, positive for a prediction looking too high.
    metrics['gravity_pitch_signed_deg'] = torch.rad2deg(
        (phi[:3] @ pose).clamp(-1, 1).asin() - (gt[:3] @ pose).clamp(-1, 1).asin())
    return metrics


@torch.autocast(device_type='cuda', enabled=False)
@torch.autocast(device_type='cpu', enabled=False)
def decoupled_stepwise_loss(outputs, targets, canonical, scale_m, patch_size, *,
                            c0_weight=0., agl_weight=1., agl_beta=1., relative_z_weight=1., relative_z_beta_m=1.):
    geo = outputs['geo_state']
    d = geo['decoupled']
    up, yaw, log_s = d['up'], d['yaw'], d['log_scale'].reshape(())
    center = d['points_center'].detach()
    gsd = targets['satellite_gsd'].float()
    # Without reference depth the metric centre is undefined. Keep only
    # directional and AGL supervision, as in the original geometry loss.
    valid = torch.isfinite(scale_m) & (scale_m > 0)
    gt = target_phi(outputs, targets, torch.where(valid, scale_m, torch.ones_like(scale_m)))
    gt_center = satellite_projection(gt)(center)
    points = canonical['points'].detach()
    mask = targets['satellite_point_mask'].bool() & torch.isfinite(points).all(-1)
    local = points[mask] - center
    axes = chunk_axes(gt)
    distance = gt[5].exp() * gsd
    target = distance * (local @ axes.T)

    def metric(x, y):
        return F.smooth_l1_loss(x, y, reduction='sum') / max(x.numel(), 1)

    gravity = distance * (local @ chunk_axes(torch.cat((up, gt[3:5]))).T)
    g_dir = (1 - up @ gt[:3]).clamp_min(0.)
    g_geo = metric(gravity[:, :2], target[:, :2]) + metric(gravity[:, 2], target[:, 2])
    relative = 'relative_z_m' in geo
    scale_dir = valid * F.smooth_l1_loss(log_s, gt[5])
    s_dir = scale_dir
    if not relative:
        agl_dir = F.smooth_l1_loss(d['agl_px'].log(), targets['agl_gt_px'].reshape(()).log(), beta=agl_beta)
        s_dir = scale_dir + agl_weight * agl_dir
    s_geo = metric(log_s.exp() * gsd * (local @ axes[:2].T), target[:, :2])
    y_dir = (1 - yaw @ gt[3:5]).clamp_min(0.)
    y_axes = chunk_axes(torch.cat((gt[:3], yaw)))
    y_geo = metric(distance * (local @ y_axes[:2].T), target[:, :2])
    # Under fixed GT axes and scale, centre and origin translation errors coincide.
    shift = d['xy_c0'] - gt[6:] if 'xy_c0' in d else d['xy_center'] - gt_center
    xy = metric(shift * gsd, torch.zeros_like(gt_center))
    aux = _up_loss(d['up_aux'], targets, patch_size) if d.get('up_aux') is not None else up.new_zeros(())
    losses = dict(sat_gravity=g_dir + valid * g_geo + .1 * aux, sat_scale=s_dir + valid * s_geo,
                  sat_yaw=y_dir + valid * y_geo, sat_xy_center=xy if 'xy_c0' in d else valid * xy)
    if relative:
        z_loss, z_mae, z_rmse = relative_z_loss(geo['relative_z_m'], targets['absolute_poses'], relative_z_beta_m)
        losses['sat_relative_z'] = relative_z_weight * z_loss
    losses['sat_total'] = sum(losses.values())
    if c0_weight:
        # Hold the true cloud centre fixed. Each term measures one parameter's
        # contribution to the first-camera error.
        def camera_loss(g, y, s):
            c0 = recover_origin_xy(g, y, s, gt_center, center)
            return valid * metric((c0 - gt[6:8]) * gsd, torch.zeros_like(gt_center))

        camera = dict(sat_c0_gravity=camera_loss(up, gt[3:5], gt[5]),
                      sat_c0_scale=camera_loss(gt[:3], gt[3:5], log_s),
                      sat_c0_yaw=camera_loss(gt[:3], yaw, gt[5]))
        losses.update(camera)
        losses['sat_c0_weighted'] = c0_weight * sum(camera.values())
        losses['sat_total'] = losses['sat_total'] + losses['sat_c0_weighted']
    losses.update(sat_up_aux=aux, sat_gravity_dir=g_dir, sat_scale_dir=s_dir, sat_yaw_dir=y_dir)
    losses.update(sat_scale_log=scale_dir, sat_scale_geometry=valid * s_geo)
    if relative:
        losses.update(relative_z_mae_m=z_mae, relative_z_rmse_m=z_rmse, relative_z_loss=z_loss)
    else:
        losses.update(sat_agl_log=agl_dir, sat_agl_weighted=agl_weight * agl_dir,
                      agl_scale_ratio=d['agl_px'].detach() / log_s.detach().exp())
    if valid:
        losses.update(alignment_diagnostics(geo['phi'], gt, center, targets, outputs['pose_enc']))
    return losses


def relative_z_loss(prediction, poses, beta_m=1.):
    """Camera height changes in metres. Exclude the trivial reference frame."""
    z = poses[:, 2, 3]
    target = (z[1:] - z[0]).float()
    valid = torch.isfinite(target)
    err = (prediction[1:] - target)[valid]
    loss = F.smooth_l1_loss(err, torch.zeros_like(err), beta=beta_m, reduction='sum')
    count = max(err.numel(), 1)
    return loss / count, err.detach().abs().sum() / count, (err.detach().square().sum() / count).sqrt()
