"""DéjàView geometry loss and helpers shared by Terra3R losses."""
import torch

def zero(outputs):
    return next(v for v in outputs.values() if torch.is_tensor(v)).float().sum() * 0


def masked_mean(values, mask):
    mask = mask.bool() & torch.isfinite(values)
    return torch.where(mask, values, torch.zeros_like(values)).sum() / mask.sum().clamp_min(1)


# Stage-1 DéjàView recipe: the upstream implementation supplies all reductions,
# normalization, ray handling and the synthetic-only multiscale edge loss.
def geometry_loss(outputs, targets):
    """Run the official DVLT stage-1 geometry loss on one Terra3R scene.

    targets contains z-depth [N,H,W], intrinsics K [N,3,3] and relative
    camera-to-world poses [N,4,4]. ``is_synthetic`` enables depth gradients.
    Predictions are the unbatched dictionary returned by Terra3R.decode().
    """
    from dvlt.common.constants import DataField
    from dvlt.common.rays import compute_world_rays
    from dvlt.model_components.loss import MultiTaskLoss, PointLoss, DepthLoss, RayLoss, CameraLoss

    criterion = MultiTaskLoss(losses={
        'pmap': {'loss_class': PointLoss, 'weight': 1., 'kwargs': {'grad_loss': None, 'disable_conf': True}},
        'depth': {'loss_class': DepthLoss, 'weight': 1., 'kwargs': {'grad_loss': 'edge', 'disable_conf': True}},
        'ray': {'loss_class': RayLoss, 'weight': 1., 'kwargs': {}},
        'cam': {'loss_class': CameraLoss, 'weight': 1., 'kwargs': {}},
    }, normalize=True, skip_missing=False)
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
    synthetic = torch.as_tensor(targets.get('is_synthetic', False), device=depth.device, dtype=torch.bool)
    synthetic = synthetic.expand(1, n)
    batch = {
        DataField.IMAGES: depth.new_zeros((1, n, 3, h, w)),
        DataField.DEPTHS: depth.unsqueeze(0),
        DataField.EXTRINSICS_C2W: poses.unsqueeze(0),
        DataField.INTRINSICS: intrinsics.unsqueeze(0),
        DataField.WORLD_POINTS: points,
        DataField.WORLD_RAYS: rays,
        DataField.POINT_MASKS: mask.unsqueeze(0),
        DataField.IS_SYNTHETIC: synthetic,
    }
    predictions = {key: outputs[key].unsqueeze(0) for key in
                   ('world_points', 'world_points_conf', 'depth', 'depth_conf', 'rays', 'pose_enc')}
    total, metrics, _ = criterion(predictions, batch)
    return {'geo_total': total, 'geo_point': metrics['loss_pmap'],
            'geo_depth': metrics['loss_depth'], 'geo_ray': metrics['loss_ray'],
            'geo_camera': metrics['loss_cam']}
