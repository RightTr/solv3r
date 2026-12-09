"""DéjàView geometry loss and helpers shared by Terra3R losses."""
import torch

# DéjàView supplies the individual losses and their reductions.
def geometry_loss(outputs, targets):
    """Run the official DVLT stage-1 geometry loss on one Terra3R scene.

    targets contains z-depth [N,H,W], intrinsics K [N,3,3] and relative
    camera-to-world poses [N,4,4]. ``is_synthetic`` enables depth gradients.
    Predictions are the unbatched dictionary returned by Terra3R.decode().
    """
    from dvlt.common.constants import DataField
    from dvlt.common.rays import compute_world_rays
    from dvlt.model_components.loss import MultiTaskLoss, PointLoss, DepthLoss, RayLoss, CameraLoss
    from dvlt.model_components.loss.util import compute_normalization_scale

    criterion = MultiTaskLoss(losses={
        'pmap': {'loss_class': PointLoss, 'weight': 1., 'kwargs': {'grad_loss': None, 'disable_conf': True}},
        'depth': {'loss_class': DepthLoss, 'weight': 1., 'kwargs': {'grad_loss': 'edge', 'disable_conf': True}},
        'ray': {'loss_class': RayLoss, 'weight': 1., 'kwargs': {}},
        'cam': {'loss_class': CameraLoss, 'weight': 1., 'kwargs': {}},
    }, normalize=False, skip_missing=False)
    depth = targets['depth'].float()
    n, h, w = depth.shape
    poses = targets['poses'].float()
    intrinsics = targets['K'].float().clone()
    # MovingDrone intrinsics use integer pixel centers; DVLT samples x+.5, y+.5.
    intrinsics[:, 0, 2] += .5
    intrinsics[:, 1, 2] += .5
    mask = torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        mask = mask & targets['depth_mask'].bool()
    depth = torch.where(mask, depth, torch.zeros_like(depth))
    rays = compute_world_rays(poses.unsqueeze(0), intrinsics.unsqueeze(0), h, w)
    points = rays[..., 3:] + rays[..., :3] * depth[None, ..., None]
    gt_scale = compute_normalization_scale(points, mask[None]).reshape(())
    pred_points = outputs['world_points'].float().unsqueeze(0)
    pred_scale = compute_normalization_scale(pred_points, mask[None]).reshape(())
    normalized_poses = poses.clone()
    normalized_poses[:, :3, 3] /= gt_scale
    normalized_rays = torch.cat((rays[..., :3], rays[..., 3:] / gt_scale), dim=-1)
    pred_rays = outputs['rays'].float().unsqueeze(0)
    pred_pose = outputs['pose_enc'].float().unsqueeze(0)
    synthetic = torch.as_tensor(targets.get('is_synthetic', False), device=depth.device, dtype=torch.bool)
    synthetic = synthetic.expand(1, n)
    batch = {
        DataField.IMAGES: depth.new_zeros((1, n, 3, h, w)),
        DataField.DEPTHS: depth.unsqueeze(0) / gt_scale,
        DataField.EXTRINSICS_C2W: normalized_poses.unsqueeze(0),
        DataField.INTRINSICS: intrinsics.unsqueeze(0),
        DataField.WORLD_POINTS: points / gt_scale,
        DataField.WORLD_RAYS: normalized_rays,
        DataField.POINT_MASKS: mask.unsqueeze(0),
        DataField.IS_SYNTHETIC: synthetic,
    }
    predictions = {key: outputs[key].unsqueeze(0) for key in
                   ('world_points', 'world_points_conf', 'depth', 'depth_conf', 'rays', 'pose_enc')}
    predictions['world_points'] = pred_points / pred_scale
    predictions['depth'] = predictions['depth'].float() / pred_scale
    predictions['rays'] = torch.cat((pred_rays[..., :3], pred_rays[..., 3:] / pred_scale), dim=-1)
    predictions['pose_enc'] = torch.cat((pred_pose[..., :3] / pred_scale, pred_pose[..., 3:]), dim=-1)
    total, metrics, _ = criterion(predictions, batch)
    return {'geo_total': total, 'geo_point': metrics['loss_pmap'],
            'geo_depth': metrics['loss_depth'], 'geo_ray': metrics['loss_ray'],
            'geo_camera': metrics['loss_cam']}
