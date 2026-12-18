"""UAV-to-satellite patch supervision from projected UAV geometry."""
import torch
import torch.nn.functional as F


def direct_matching_labels(targets, patch_size, satellite_grid, max_queries=128,
                    min_valid_fraction=.5, max_depth_cv=.25, overlap_threshold=.1,
                    negative_margin_patches=3, generator=None):
    """Build multi-positive UAV-to-satellite labels from projected patch pixels."""
    depth = targets['depth'].float()
    valid = targets['satellite_point_mask'].bool()
    if 'depth_mask' in targets:
        valid = valid & targets['depth_mask'].bool()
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
    h, w = targets['satellite'].shape[-2:]
    uv = targets['satellite_point_pixels'].float()
    uv = uv / uv.new_tensor((w, h))
    inside = valid & torch.isfinite(uv).all(-1) & ((uv >= 0) & (uv < 1)).all(-1)
    inside_patches = inside.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
    eligible &= inside_patches.any(dim=(-2, -1)).reshape(views, ph * pw)
    queries = eligible.flatten().nonzero().flatten()
    if queries.numel() > max_queries:
        queries = queries[torch.randperm(queries.numel(), device=queries.device, generator=generator)[:max_queries]]
    if queries.numel() == 0:
        return None
    sh, sw = satellite_grid
    view_ids, patch_ids = queries // (ph * pw), queries % (ph * pw)
    patch_y, patch_x = patch_ids // pw, patch_ids % pw
    coords = uv.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
    coords = coords[view_ids, patch_y, patch_x].flatten(2).transpose(1, 2)
    in_crop = inside_patches[view_ids, patch_y, patch_x].flatten(1)
    coords = torch.where(in_crop[..., None], coords, 0.)
    cells = (coords * coords.new_tensor((sw, sh))).long()
    cell_ids = cells[..., 1] * sw + cells[..., 0]
    overlaps = depth.new_zeros((len(queries), sh * sw))
    overlaps.scatter_add_(1, cell_ids, in_crop.to(depth.dtype))
    patch_valid = targets['satellite_patch_mask'].bool().flatten()
    positive = (overlaps / count.flatten()[queries, None] > overlap_threshold) & patch_valid
    occupied = overlaps.reshape(-1, 1, sh, sw) > 0
    margin = int(negative_margin_patches)
    excluded = F.max_pool2d(occupied.float(), 2 * margin + 1, stride=1, padding=margin).bool().flatten(1)
    negative = ~excluded & patch_valid
    keep = positive.any(1) & negative.any(1)
    if not keep.any():
        return None
    return {'uav_spatial_indices': queries[keep],
            'positive': positive[keep], 'negative': negative[keep]}


def uav_to_satellite_loss(matching, phi):
    """Multi-positive InfoNCE over the valid satellite candidates."""
    zero = phi.sum() * 0
    labels = matching['labels']
    if labels is None:
        return {'match_loss': zero, 'match_u2s_loss': zero.detach(),
                'match_u2s_recall1_full': zero.detach(), 'match_u2s_recall3_full': zero.detach(),
                'match_u2s_queries': zero.detach()}

    positive, negative = labels['positive'], labels['negative']
    logits = matching['output_logits_u2s'].float().masked_fill(~(positive | negative), -torch.inf)
    loss = (torch.logsumexp(logits, dim=-1) -
            torch.logsumexp(logits.masked_fill(~positive, -torch.inf), dim=-1)).mean()
    with torch.no_grad():
        ranking = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
        hits = positive.gather(1, ranking)
        recall1 = hits[:, :1].any(1).float().mean()
        recall3 = hits.any(1).float().mean()
    return {'match_loss': loss, 'match_u2s_loss': loss.detach(),
            'match_u2s_recall1_full': recall1, 'match_u2s_recall3_full': recall3,
            'match_u2s_queries': loss.new_tensor(logits.shape[0])}
