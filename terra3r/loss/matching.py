"""Supervise the solver's GeoRead attention, without a separate matcher."""
import torch
import torch.nn.functional as F


def matching_loss(attention, depth, intrinsics, poses, satellite_xy, bounds,
                  patch_size=14, query_grid=(8, 8), sigma_m=4., min_valid=.5,
                  max_relative_depth_std=.1, visibility_mask=None, logits=None, certainty=None):
    """Return soft correspondence loss and recall for pooled UAV queries.

    Depth is camera Z. Query labels are pooled first to the UAV patch grid,
    then with the same adaptive pooling as the solver. Visibility masks can
    exclude surfaces known to be invisible in the satellite image.
    """
    n, h, w = depth.shape
    y, x = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                          torch.arange(w, device=depth.device, dtype=torch.float32), indexing='ij')
    pixels = torch.stack((x, y, torch.ones_like(x)), -1)
    rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(intrinsics.float()), pixels)
    valid = torch.isfinite(depth) & (depth > 0)
    if visibility_mask is not None:
        valid = valid & visibility_mask.bool()
    d = torch.where(valid, depth.float(), torch.zeros_like(depth, dtype=torch.float32))
    world = torch.einsum('nij,nhwj->nhwi', poses[:, :3, :3].float(), rays * d[..., None])
    world = world + poses[:, None, None, :3, 3].float()
    valid = valid & torch.isfinite(world).all(-1)
    world = torch.where(valid[..., None], world, torch.zeros_like(world))
    d = torch.where(valid, d, torch.zeros_like(d))
    values = torch.cat((world[..., :2], d[..., None], d.square()[..., None], valid.float()[..., None]), -1)
    values = values.permute(0, 3, 1, 2)
    patches = F.avg_pool2d(values, kernel_size=patch_size, stride=patch_size)
    pooled = F.adaptive_avg_pool2d(patches, query_grid).permute(0, 2, 3, 1).reshape(-1, 5)
    fraction = pooled[:, 4]
    denom = fraction.clamp_min(1e-8)
    xy = pooled[:, :2] / denom[:, None]
    mean = pooled[:, 2] / denom
    variance = (pooled[:, 3] / denom - mean.square()).clamp_min(0)
    bounds = torch.as_tensor(bounds, device=depth.device, dtype=torch.float32).reshape(4)
    inside = ((xy[:, 0] >= bounds[0]) & (xy[:, 0] <= bounds[2]) &
              (xy[:, 1] >= bounds[1]) & (xy[:, 1] <= bounds[3]))
    query_mask = (fraction >= min_valid) & (variance.sqrt() <= max_relative_depth_std * mean) & inside
    sat_xy = torch.stack((bounds[0] + satellite_xy[:, 0] * (bounds[2] - bounds[0]),
                          bounds[3] - satellite_xy[:, 1] * (bounds[3] - bounds[1])), -1)
    distance = torch.cdist(xy.float(), sat_xy.float())
    labels = (-distance.square() / (2 * sigma_m ** 2)).softmax(-1)
    if logits is None:
        probability = attention.float().mean(0)
        log_probability = probability.clamp_min(1e-12).log()
    else:
        log_probability = logits.float().log_softmax(-1)
        probability = log_probability.exp()
    per_query = -(labels * log_probability).sum(-1)
    loss = (per_query * query_mask).sum() / query_mask.sum().clamp_min(1)
    if certainty is not None:
        loss = loss + F.binary_cross_entropy_with_logits(certainty.float(), query_mask.float())
    nearest = distance.argmin(-1)
    top = probability.topk(3, dim=-1).indices
    recall1 = ((top[:, 0] == nearest) & query_mask).sum() / query_mask.sum().clamp_min(1)
    recall3 = ((top == nearest[:, None]).any(-1) & query_mask).sum() / query_mask.sum().clamp_min(1)
    return {'matching': loss, 'recall_1': recall1.detach(), 'recall_3': recall3.detach(),
            'valid_queries': query_mask.sum().detach()}
