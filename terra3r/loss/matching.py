"""Balanced UAV-to-satellite token-pair matching supervision."""
import math
import torch
import torch.nn.functional as F


def matching_labels(targets, patch_size, satellite_grid, max_queries=128,
                    min_valid_fraction=.5, max_depth_cv=.25, overlap_threshold=.1, negative_radius_m=10.):
    """Project valid UAV pixels into the full satellite patch grid.

    Pairs above the overlap threshold are positive. Occupied cells and nearby
    cells within the metric exclusion radius are ignored as negative candidates.
    Depth filtering is heuristic; it cannot establish visibility without a DSM.
    """
    depth = targets['depth'].float()
    views, height, width = depth.shape
    ph, pw = height // patch_size, width // patch_size
    sh, sw = satellite_grid
    sat_h, sat_w = targets['satellite'].shape[-2:]
    uv = targets['satellite_point_pixels'].float()
    valid = (targets['satellite_point_mask'].bool() & torch.isfinite(depth) & (depth > 0)
             & torch.isfinite(uv).all(-1) & (uv[..., 0] >= 0) & (uv[..., 0] < sat_w)
             & (uv[..., 1] >= 0) & (uv[..., 1] < sat_h))
    if 'matching_point_mask' in targets:
        valid &= targets['matching_point_mask'].bool()
    n = patch_size ** 2
    mask = F.unfold(valid[:, None].float(), patch_size, stride=patch_size)
    depths = F.unfold(torch.where(valid, depth, 0)[:, None], patch_size, stride=patch_size)
    count = mask.sum(1).clamp_min(1)
    mean = depths.sum(1) / count
    variance = (depths.square().sum(1) / count - mean.square()).clamp_min(0)
    eligible = (mask.sum(1) >= min_valid_fraction * n) & (variance.sqrt() <= max_depth_cv * mean)
    queries = eligible.flatten().nonzero().flatten()
    if queries.numel() > max_queries:
        queries = queries[torch.randperm(queries.numel(), device=queries.device)[:max_queries]]
    if not queries.numel():
        return None
    coords = F.unfold(torch.nan_to_num(uv).permute(0, 3, 1, 2), patch_size, stride=patch_size)
    coords = coords.reshape(views, 2, n, ph * pw).permute(0, 3, 2, 1).reshape(-1, n, 2)[queries]
    inside = mask.transpose(1, 2).reshape(-1, n)[queries].bool()
    cells = (coords / coords.new_tensor((sat_w / sw, sat_h / sh))).floor().long()
    cell_ids = torch.where(inside, cells[..., 1] * sw + cells[..., 0], 0)
    overlaps = depth.new_zeros((len(queries), sh * sw))
    overlaps.scatter_add_(1, cell_ids, inside.to(depth.dtype))
    positive = overlaps / overlaps.sum(-1, keepdim=True).clamp_min(1) > overlap_threshold
    keep = positive.any(-1)
    queries, overlaps, positive = queries[keep], overlaps[keep], positive[keep]
    if not len(queries):
        return None
    occupied = (overlaps > 0).reshape(-1, 1, sh, sw)
    # Chebyshev dilation is conservative: even diagonal nearby patches are ignored.
    patch_m = float(targets['satellite_gsd']) * patch_size
    margin = max(1, math.ceil(negative_radius_m / patch_m))
    excluded = F.max_pool2d(occupied.float(), 2 * margin + 1, stride=1, padding=margin).bool().flatten(1)
    pos_pairs = positive.nonzero()
    neg_pairs = (~excluded).nonzero()
    pair_count = min(len(pos_pairs), len(neg_pairs))
    if pair_count == 0:
        return None
    pos_pairs = pos_pairs[torch.randperm(len(pos_pairs), device=depth.device)[:pair_count]]
    neg_pairs = neg_pairs[torch.randperm(len(neg_pairs), device=depth.device)[:pair_count]]
    return {'uav_spatial_indices': queries, 'positive': positive,
            'positive_pairs': pos_pairs, 'negative_pairs': neg_pairs}


def matching_loss(matching, phi):
    """Balanced BCE on cosine similarity of final, unprojected spatial tokens."""
    zero = phi.sum() * 0
    metrics = {'match_loss': zero, 'match_output_loss': zero.detach(),
               'match_output_recall1': zero.detach(), 'match_output_recall3': zero.detach(),
               'match_output_queries': zero.detach()}
    labels = matching['labels']
    if labels is None:
        return metrics
    uav = matching['uav_tokens'].reshape(-1, matching['uav_tokens'].shape[-1])
    uav = F.normalize(uav[labels['uav_spatial_indices']].float(), dim=-1)
    satellite = F.normalize(matching['satellite_tokens'].reshape(-1, uav.shape[-1]).float(), dim=-1)
    pos, neg = labels['positive_pairs'], labels['negative_pairs']
    pos_logits = (uav[pos[:, 0]] * satellite[pos[:, 1]]).sum(-1)
    neg_logits = (uav[neg[:, 0]] * satellite[neg[:, 1]]).sum(-1)
    loss = F.softplus(-pos_logits).mean() + F.softplus(neg_logits).mean()
    with torch.no_grad():
        # Recall uses the complete crop, but only for queries with positive labels.
        positive = labels['positive']
        valid_queries = positive.any(-1)
        ranking = (uav[valid_queries] @ satellite.T).topk(min(3, len(satellite)), dim=-1).indices
        hits = positive[valid_queries].gather(1, ranking)
        recall1 = hits[:, :1].any(1).float().mean()
        recall3 = hits.any(1).float().mean()
    metrics.update(match_loss=loss, match_output_loss=loss.detach(),
                   match_output_recall1=recall1, match_output_recall3=recall3,
                   match_output_queries=valid_queries.sum().detach().float())
    return metrics


def direct_matching_labels(targets, patch_size, satellite_grid, patch_start, max_queries=128,
                    min_valid_fraction=.5, max_depth_cv=.25, overlap_threshold=.1,
                    negative_margin_patches=3):
    """Build multi-positive UAV-to-satellite labels from projected patch pixels."""
    depth = targets['depth'].float()
    valid = targets['satellite_point_mask'].bool()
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
            'positive': positive[:, sat_indices].T, 'negative': negative,
            'positive_full': positive, 'negative_full': negative, 'sat_grid': (sh, sw)}

def _multi_positive_loss(logits, positive, negative, require_negative=True):
    """Exclude ambiguous pairs; preserve zero-loss S→U rows without negatives."""
    keep = positive.any(-1)
    if require_negative:
        keep = keep & negative.any(-1)
    logits, positive, negative = logits[keep].float(), positive[keep], negative[keep]
    if logits.shape[0] == 0:
        zero = logits.sum() * 0
        return zero, zero.detach(), zero.detach(), keep.sum().detach()
    logits = logits.masked_fill(~(positive | negative), -torch.inf)
    loss = (torch.logsumexp(logits, -1) -
            torch.logsumexp(logits.masked_fill(~positive, -torch.inf), -1)).mean()
    ranking = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
    hits = positive.gather(1, ranking)
    return loss, hits[:, :1].any(1).float().mean().detach(), hits.any(1).float().mean().detach(), keep.sum().detach()


def direct_matching_loss(matching, phi, s2u_weight=.5, u2s_weight=.5):
    """Weighted S→U and full-crop U→S multi-positive InfoNCE."""
    zero = phi.sum() * 0
    metrics = {key: zero.detach() for key in (
        'match_output_loss', 'match_output_recall1', 'match_output_recall3', 'match_output_queries',
        'match_s2u_loss', 'match_s2u_recall1', 'match_s2u_recall3',
        'match_u2s_loss', 'match_u2s_recall1_full', 'match_u2s_recall3_full', 'match_u2s_queries')}
    metrics['match_loss'] = zero
    if matching['labels'] is None:
        return metrics
    labels = matching['labels']
    positive = labels['positive'][:128]
    negative = labels['negative'][:, labels['sat_indices'][:128]].T
    s2u, s1, s3, sq = _multi_positive_loss(matching['output_logits'], positive, negative, require_negative=False)
    u2s, u1, u3, uq = _multi_positive_loss(matching['output_logits_u2s'],
                                          labels['positive_full'], labels['negative_full'])
    metrics.update(match_loss=s2u_weight * s2u + u2s_weight * u2s, match_output_loss=s2u.detach(),
                   match_output_recall1=s1, match_output_recall3=s3, match_output_queries=sq,
                   match_s2u_loss=s2u.detach(), match_s2u_recall1=s1, match_s2u_recall3=s3,
                   match_u2s_loss=u2s.detach(), match_u2s_recall1_full=u1,
                   match_u2s_recall3_full=u3, match_u2s_queries=uq)
    return metrics
