"""Satellite square-normalized coordinate supervision, without an additional fitted alignment.

Inputs are one scene: local ``world_points`` [N,H,W,3], camera-to-world
``poses`` or ``pose_enc``, and ``geo_state`` from SAH. Targets can provide
``world_points`` and ``absolute_poses`` in a projected metre coordinate frame,
or training-format z-depth, K and absolute_poses to construct the GT points.
``satellite_bounds`` is the input crop's (xmin,ymin,xmax,ymax), in metres.
Heights use first-camera relative Z; no absolute Z translation is predicted.
"""
import torch
import torch.nn.functional as F

from ..network.sah import activate_phi, project_to_satellite, satellite_xy_to_uv
from ..network.cameras import pose_enc_to_extri_intri
from .geometry import masked_mean, zero


def target_points(targets):
    if 'world_points' in targets:
        points = targets['world_points'].float()
        valid = torch.isfinite(points).all(-1)
        if 'point_mask' in targets:
            valid = valid & targets['point_mask'].bool()
        return points, valid
    depth, intr, pose = targets['depth'].float(), targets['K'].float(), targets['absolute_poses'].float()
    _, h, w = depth.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                            torch.arange(w, device=depth.device, dtype=torch.float32), indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
    rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(intr), pixels)
    valid = torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        valid = valid & targets['depth_mask'].bool()
    local = rays * torch.where(valid, depth, torch.zeros_like(depth))[..., None]
    points = torch.einsum('nij,nhwj->nhwi', pose[:, :3, :3], local) + pose[:, None, None, :3, 3]
    return points, valid & torch.isfinite(points).all(-1)


def satellite_loss(outputs, targets, weights=None, delta=0.01):
    weights = {'sah': 1., 'camera_xy': 1., 'point_xy': 1., 'point_3d': 1., **(weights or {})}
    z = zero(outputs)
    sah_loss = camera_loss = point_xy = point_3d = z
    geo = outputs['geo_state']
    phi = activate_phi(geo['phi'])
    if weights['sah'] and 'phi' in targets:
        gt = activate_phi(targets['phi'].to(phi.device))
        steps = geo['phi_steps'].float()
        direction = (1 - (steps[:, :3] * gt[:3]).sum(-1) +
                     1 - (steps[:, 3:5] * gt[3:5]).sum(-1))
        scale = (steps[:, 5] - gt[5]).abs()
        translation = (steps[:, 6:8] - gt[6:8]).abs().sum(-1)
        decay = steps.new_tensor(.6) ** torch.arange(
            len(steps) - 1, -1, -1, device=steps.device)
        sah_loss = (decay * (direction + scale + translation)).mean()
    points_gt, valid_points = target_points(targets)
    pred_pose = pose_enc_to_extri_intri(outputs['pose_enc'].float())[0]
    gt_pose = targets['absolute_poses'].float()
    bounds = targets['satellite_bounds'].to(device=phi.device, dtype=torch.float32)
    camera = pred_pose[:, :3, 3]
    gt_camera = gt_pose[:, :3, 3]
    valid_camera = targets.get('camera_mask', torch.ones(camera.shape[0], device=camera.device, dtype=torch.bool)).bool()
    valid_camera = valid_camera & torch.isfinite(camera).all(-1) & torch.isfinite(gt_camera).all(-1)
    camera_xy = project_to_satellite(camera, phi)
    gt_camera_xy = satellite_xy_to_uv(torch.nan_to_num(gt_camera[:, :2]), bounds)
    camera_loss = masked_mean(F.smooth_l1_loss(camera_xy, gt_camera_xy, reduction='none', beta=delta).mean(-1), valid_camera)
    pred = outputs['world_points'].float()
    valid_points = valid_points & torch.isfinite(pred).all(-1)
    pred_safe = torch.nan_to_num(pred)
    gt_safe = torch.nan_to_num(points_gt)
    pred_xy = project_to_satellite(pred_safe, phi)
    gt_xy = satellite_xy_to_uv(gt_safe[..., :2], bounds)
    point_xy = masked_mean(F.smooth_l1_loss(pred_xy, gt_xy, reduction='none', beta=delta).mean(-1), valid_points)
    if weights['point_3d']:
        span = (bounds[2:] - bounds[:2]).max()
        pred_height = ((pred_safe - camera[0]) * phi[:3]).sum(-1) * phi[5].exp()
        gt_height = (gt_safe[..., 2] - gt_pose[0, 2, 3]) / span
        pred_3d = torch.cat((pred_xy, pred_height[..., None]), -1)
        gt_3d = torch.cat((gt_xy, gt_height[..., None]), -1)
        height_valid = valid_points & torch.isfinite(pred_pose[0]).all() & torch.isfinite(gt_pose[0]).all()
        height_valid = height_valid & valid_camera[0]
        point_3d = masked_mean(F.smooth_l1_loss(pred_3d, gt_3d, reduction='none', beta=delta).mean(-1), height_valid)
    total = (weights['sah'] * sah_loss + weights['camera_xy'] * camera_loss +
             weights['point_xy'] * point_xy + weights['point_3d'] * point_3d)
    return {'sat_total': total, 'sat_sah': sah_loss, 'sat_camera_xy': camera_loss,
            'sat_point_xy': point_xy, 'sat_point_3d': point_3d}
