"""Single-variable alignment supervision in the shared first-camera gauge."""

import torch
from torch.nn import functional as F

from ..network.cameras import pose_enc_to_extri_intri
from ..network.sah import chunk_axes, satellite_projection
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
def decoupled_stepwise_loss(outputs, targets, canonical, scale_m, patch_size, detached_base_prob=0.):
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
    use_base = detached_base_prob > 0 and torch.is_grad_enabled() and torch.rand(()) < detached_base_prob
    base_up = up.detach() if use_base else gt[:3]
    base_dist = log_s.detach().exp() * gsd if use_base else distance
    scale_axes = chunk_axes(torch.cat((base_up, gt[3:5]))) if use_base else axes
    s_dir = valid * F.smooth_l1_loss(log_s, gt[5]) + F.smooth_l1_loss(
        d['agl_px'].log(), targets['agl_gt_px'].reshape(()).log())
    s_geo = metric(log_s.exp() * gsd * (local @ scale_axes[:2].T), target[:, :2])
    y_dir = (1 - yaw @ gt[3:5]).clamp_min(0.)
    y_axes = chunk_axes(torch.cat((base_up, yaw)))
    y_geo = metric(base_dist * (local @ y_axes[:2].T), target[:, :2])
    xy = metric((d['xy_center'] - gt_center) * gsd, torch.zeros_like(gt_center))
    aux = _up_loss(d['up_aux'], targets, patch_size) if d.get('up_aux') is not None else up.new_zeros(())
    losses = dict(sat_gravity=g_dir + valid * g_geo + .1 * aux, sat_scale=s_dir + valid * s_geo,
                  sat_yaw=y_dir + valid * y_geo, sat_xy_center=valid * xy)
    losses['sat_total'] = sum(losses.values())
    losses.update(sat_up_aux=aux, sat_gravity_dir=g_dir, sat_scale_dir=s_dir, sat_yaw_dir=y_dir)
    if valid:
        losses.update(alignment_diagnostics(geo['phi'], gt, center, targets, outputs['pose_enc']))
    return losses
