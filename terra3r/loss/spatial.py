"""Training-only spatial supervision for the satellite-read attention."""
import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .satellite import target_points


def spatial_loss(read, query, satellite, satellite_xy, targets, patch_size=14, sigma_px=4.,
                 chunk_size=128, min_valid=.5):
    points, valid = target_points(targets)
    if 'visibility_mask' in targets:
        valid = valid & targets['visibility_mask'].bool()
    xy = torch.where(valid[..., None], points[..., :2], torch.zeros_like(points[..., :2]))
    values = torch.cat((xy, valid.float()[..., None]), dim=-1).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(values, patch_size, patch_size).permute(0, 2, 3, 1).reshape(-1, 3)
    fraction = pooled[:, 2]
    xy = pooled[:, :2] / fraction[:, None].clamp_min(1e-8)
    bounds = torch.as_tensor(targets['satellite_bounds'], device=xy.device, dtype=torch.float32).reshape(4)
    valid = ((fraction >= min_valid) & (xy[:, 0] >= bounds[0]) & (xy[:, 0] <= bounds[2]) &
             (xy[:, 1] >= bounds[1]) & (xy[:, 1] <= bounds[3]))
    height, width = targets['satellite'].shape[-2:]
    size = xy.new_tensor((width - 1, height - 1))
    xy = torch.stack(((xy[:, 0] - bounds[0]) / (bounds[2] - bounds[0]),
                      (bounds[3] - xy[:, 1]) / (bounds[3] - bounds[1])), dim=-1) * size
    sat_xy = satellite_xy * size

    # MultiheadAttention uses separate projection weights when K/V have a different width.
    bias_q, bias_k, _ = read.in_proj_bias.chunk(3)
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = F.linear(query.float(), read.q_proj_weight.float(), bias_q.float()).reshape(-1, read.num_heads, read.head_dim)
        k = F.linear(satellite.float(), read.k_proj_weight.float(), bias_k.float()).reshape(-1, read.num_heads, read.head_dim)
        q, k = q.transpose(0, 1), k.transpose(0, 1)
        xy, q = xy[valid], q[:, valid]
        if not xy.shape[0]:
            return query.sum() * 0

        def chunk_loss(q_chunk, k, xy_chunk, sat_xy):
            distance = torch.cdist(xy_chunk, sat_xy)
            labels = (-distance.square() / (2 * sigma_px ** 2)).softmax(-1)
            logits = (q_chunk @ k.transpose(-1, -2)) / math.sqrt(read.head_dim)
            log_prob = logits.log_softmax(-1).logsumexp(0) - math.log(read.num_heads)
            return -(labels * log_prob).sum()

        total = q.new_zeros(())
        for start in range(0, xy.shape[0], chunk_size):
            arguments = (q[:, start:start + chunk_size], k, xy[start:start + chunk_size], sat_xy.float())
            total = total + (checkpoint(chunk_loss, *arguments, use_reentrant=False)
                             if torch.is_grad_enabled() else chunk_loss(*arguments))
        return total / xy.shape[0]
