"""GT satellite-to-UAV patch correspondence and multi-positive attention loss."""
import math

import torch
import torch.nn.functional as F

from .satellite import target_points


def matching_labels(targets, patch_size, satellite_grid, patch_start, max_queries=128,
                    min_valid_fraction=.5, max_depth_cv=.25):
    """Construct spatial-token indices and multi-positive GT labels for one scene."""
    depth = targets['depth'].float()
    points, valid = target_points(targets)
    views, h, w = depth.shape
    ph, pw = h // patch_size, w // patch_size
    valid = valid & torch.isfinite(depth) & (depth > 0)
    mask = F.unfold(valid[:, None].float(), patch_size, stride=patch_size)
    depths = F.unfold(torch.where(valid, depth, 0)[:, None], patch_size, stride=patch_size)
    count = mask.sum(1).clamp_min(1)
    mean = depths.sum(1) / count
    variance = ((depths.square().sum(1) / count) - mean.square()).clamp_min(0)
    valid_patch = (mask.sum(1) >= min_valid_fraction * patch_size ** 2) & (variance.sqrt() <= max_depth_cv * mean)
    safe_points = torch.where(valid[..., None], points, 0).permute(0, 3, 1, 2)
    coordinates = F.avg_pool2d(safe_points, patch_size, stride=patch_size) * (patch_size ** 2)
    coordinates = coordinates.flatten(2).transpose(1, 2) / count[..., None]
    bounds = torch.as_tensor(targets['satellite_bounds'], device=depth.device, dtype=depth.dtype)
    uv = (coordinates[..., :2] - bounds[:2]) / (bounds[2:] - bounds[:2])
    uv[..., 1] = 1 - uv[..., 1]
    valid_patch &= torch.isfinite(uv).all(-1) & ((uv >= 0) & (uv < 1)).all(-1)
    flat = valid_patch.flatten().nonzero().flatten()
    if not flat.numel():
        return None
    uv = uv.reshape(-1, 2)[flat]
    sh, sw = satellite_grid
    cell = (uv * uv.new_tensor((sw, sh))).long()
    sat_id = cell[:, 1] * sw + cell[:, 0]
    queries = torch.unique(sat_id)
    if queries.numel() > max_queries:
        queries = queries[torch.randperm(queries.numel(), device=queries.device)[:max_queries]]
    # Flattened UAV sequence has camera/register tokens before spatial patches in each view.
    uav_indices = (flat // (ph * pw)) * (patch_start + ph * pw) + patch_start + flat % (ph * pw)
    return {'sat_indices': queries, 'uav_indices': uav_indices,
            'positive': queries[:, None] == sat_id[None, :],
            'sat_grid': (sh, sw), 'uav_sat_id': sat_id}


def matching_loss(matching, phi, temperature=1.0):
    """Multi-positive InfoNCE, independently for each selected attention head."""
    zero = phi.sum() * 0
    metrics = {'match_loss': zero, 'match_recall1': zero.detach(), 'match_recall3': zero.detach(),
               'match_queries': zero.detach(), 'match_su_mass': zero.detach(), 'match_error_cells': zero.detach()}
    if matching is None or 'q_sat' not in matching:
        return metrics
    q, k = matching['q_sat'].float(), matching['k_uav'].float()
    logits = q @ k.transpose(-1, -2) / (math.sqrt(q.shape[-1]) * temperature)
    positive = matching['positive']
    log_pos = torch.logsumexp(logits.masked_fill(~positive[None], -torch.inf), dim=-1)
    loss = (torch.logsumexp(logits, dim=-1) - log_pos).mean()
    ranking = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
    expanded = positive.unsqueeze(0).expand(logits.shape[0], -1, -1)
    hits = expanded.gather(-1, ranking)
    metrics.update(match_loss=loss, match_recall1=hits[..., :1].any(-1).float().mean().detach(),
                   match_recall3=hits.any(-1).float().mean().detach(),
                   match_queries=loss.new_tensor(positive.shape[0]).detach(),
                   match_su_mass=matching['su_mass'].detach())
    width = matching['sat_grid'][1]
    target = matching['sat_indices'][None, :]
    selected = matching['uav_sat_id'][ranking[..., 0]]
    error = ((selected % width - target % width).float().square() +
             (selected // width - target // width).float().square()).sqrt().mean()
    metrics['match_error_cells'] = error.detach()
    return metrics
