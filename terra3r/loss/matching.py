"""GT-projected patch pairs and final Matching Head supervision."""
import torch
import torch.nn.functional as F

from .satellite import target_points


def matching_labels(targets, patch_size, satellite_grid, patch_start, max_queries=128,
                    min_valid_fraction=.5, max_depth_cv=.25, overlap_threshold=.1,
                    negative_margin_patches=3):
    """Build multi-positive UAV-to-satellite labels from projected patch pixels."""
    depth = targets['depth'].float()
    points, valid = target_points(targets)
    views, height, width = depth.shape
    ph, pw = height // patch_size, width // patch_size
    valid = valid & torch.isfinite(depth) & (depth > 0)
    pixels_per_patch = patch_size ** 2
    mask = F.unfold(valid[:, None].float(), patch_size, stride=patch_size)
    depths = F.unfold(torch.where(valid, depth, 0)[:, None], patch_size, stride=patch_size)
    count = mask.sum(1).clamp_min(1)
    mean = depths.sum(1) / count
    variance = (depths.square().sum(1) / count - mean.square()).clamp_min(0)
    eligible = (mask.sum(1) >= min_valid_fraction * pixels_per_patch) & (variance.sqrt() <= max_depth_cv * mean)
    bounds = torch.as_tensor(targets['satellite_bounds'], device=depth.device, dtype=depth.dtype)
    uv = (points[..., :2] - bounds[:2]) / (bounds[2:] - bounds[:2])
    uv = torch.stack((uv[..., 0], 1 - uv[..., 1]), dim=-1)
    inside = valid & torch.isfinite(uv).all(-1) & ((uv >= 0) & (uv < 1)).all(-1)
    coords = F.unfold(torch.nan_to_num(uv).permute(0, 3, 1, 2), patch_size, stride=patch_size)
    coords = coords.reshape(views, 2, pixels_per_patch, ph * pw).permute(0, 3, 2, 1).reshape(-1, pixels_per_patch, 2)
    inside = F.unfold(inside[:, None].float(), patch_size, stride=patch_size).transpose(1, 2).reshape(-1, pixels_per_patch).bool()
    eligible &= inside.reshape(views, ph * pw, pixels_per_patch).any(-1)
    queries = eligible.flatten().nonzero().flatten()
    if queries.numel() > max_queries:
        queries = queries[torch.randperm(queries.numel(), device=queries.device)[:max_queries]]
    if queries.numel() == 0:
        return None
    sh, sw = satellite_grid
    cells = (coords[queries] * coords.new_tensor((sw, sh))).long()
    cell_ids = cells[..., 1] * sw + cells[..., 0]
    in_crop = inside[queries]
    cell_ids = torch.where(in_crop, cell_ids, 0)
    overlaps = depth.new_zeros((len(queries), sh * sw))
    overlaps.scatter_add_(1, cell_ids, in_crop.to(depth.dtype))
    positive = overlaps / count.flatten()[queries, None] > overlap_threshold
    occupied = overlaps.reshape(-1, 1, sh, sw) > 0
    margin = int(negative_margin_patches)
    excluded = F.max_pool2d(occupied.float(), 2 * margin + 1, stride=1, padding=margin).bool().flatten(1)
    negative = ~excluded
    keep = positive.any(1) & negative.any(1)
    if not keep.any():
        return None
    queries, positive, negative = queries[keep], positive[keep], negative[keep]
    sat_indices = positive.any(0).nonzero().flatten()
    uav_indices = (queries // (ph * pw)) * (patch_start + ph * pw) + patch_start + queries % (ph * pw)
    return {'uav_indices': uav_indices, 'uav_spatial_indices': queries, 'sat_indices': sat_indices,
            'positive': positive[:, sat_indices].T, 'negative': negative, 'sat_grid': (sh, sw)}

def matching_loss(matching, phi):
    """Multi-positive InfoNCE on Matching Head scores, excluding ambiguous pairs."""
    zero = phi.sum() * 0
    metrics = {'match_loss': zero, 'match_output_loss': zero.detach(),
               'match_output_recall1': zero.detach(), 'match_output_recall3': zero.detach(),
               'match_output_queries': zero.detach()}
    if matching['labels'] is None:
        return metrics
    labels = matching['labels']
    positive = labels['positive'][:128]
    valid = positive | labels['negative'][:, labels['sat_indices'][:128]].T
    logits = matching['output_logits'].float().masked_fill(~valid, -torch.inf)
    loss = (torch.logsumexp(logits, -1) -
            torch.logsumexp(logits.masked_fill(~positive, -torch.inf), -1)).mean()
    ranking = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
    hits = positive.gather(1, ranking)
    metrics.update(match_loss=loss, match_output_loss=loss.detach(),
                   match_output_recall1=hits[:, :1].any(1).float().mean().detach(),
                   match_output_recall3=hits.any(1).float().mean().detach(),
                   match_output_queries=zero.new_tensor(len(positive)).detach())
    return metrics
