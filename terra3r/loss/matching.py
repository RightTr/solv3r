"""GT-projected satellite/UAV patch pairs and final-token cosine matching."""
import math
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
    """Balance positive and negative cosine-BCE pairs from the final solver state."""
    zero = phi.sum() * 0
    metrics = {key: zero.detach() for key in ('match_recall1', 'match_recall3', 'match_queries',
                                               'match_sat2uav_recall1', 'match_sat2uav_recall3', 'match_sat2uav_queries',
                                               'match_positive_cosine', 'match_negative_cosine',
                                               'match_positive_loss', 'match_negative_loss', 'match_pairs')}
    metrics['match_loss'] = zero
    if matching is None or matching['labels'] is None:
        return metrics
    labels = matching['labels']
    uav = F.normalize(matching['uav_tokens'].reshape(-1, matching['uav_tokens'].shape[-1])[labels['uav_spatial_indices']].float(), dim=-1)
    satellite = F.normalize(matching['satellite_tokens'].reshape(-1, matching['satellite_tokens'].shape[-1]).float(), dim=-1)
    similarity = uav @ satellite.T
    negative = labels['negative']
    positive = torch.zeros_like(negative)
    positive[:, labels['sat_indices']] = labels['positive'].T
    positive_rows, positive_cols = positive.nonzero(as_tuple=True)
    # Draw one valid negative for each positive pair, with replacement if necessary.
    draws = torch.multinomial(negative.float(), int(positive.sum(1).max()), replacement=True)
    offsets = torch.cat((positive_rows.new_zeros(1), positive.sum(1).cumsum(0)[:-1]))
    negative_cols = draws[positive_rows, torch.arange(len(positive_rows), device=positive_rows.device) - offsets[positive_rows]]
    pos_sim = similarity[positive_rows, positive_cols]
    neg_sim = similarity[positive_rows, negative_cols]
    pos_loss = F.softplus(-pos_sim).mean()
    neg_loss = F.softplus(neg_sim).mean()
    ranking = similarity.topk(min(3, similarity.shape[1]), dim=1).indices
    hits = positive.gather(1, ranking)
    sat_positive = labels['positive'][:128]
    sat_similarity = similarity[:, labels['sat_indices'][:128]].T
    sat_ranking = sat_similarity.topk(min(3, sat_similarity.shape[1]), dim=1).indices
    sat_hits = sat_positive.gather(1, sat_ranking)
    metrics.update(match_loss=pos_loss + neg_loss,
                   match_positive_loss=pos_loss.detach(), match_negative_loss=neg_loss.detach(),
                   match_positive_cosine=pos_sim.mean().detach(), match_negative_cosine=neg_sim.mean().detach(),
                   match_recall1=hits[:, :1].any(1).float().mean().detach(),
                   match_recall3=hits.any(1).float().mean().detach(),
                   match_sat2uav_recall1=sat_hits[:, :1].any(1).float().mean().detach(),
                   match_sat2uav_recall3=sat_hits.any(1).float().mean().detach(),
                   match_sat2uav_queries=zero.new_tensor(len(sat_positive)).detach(),
                   match_queries=zero.new_tensor(len(labels['uav_spatial_indices'])).detach(),
                   match_pairs=zero.new_tensor(len(positive_rows)).detach())
    return metrics


def qk_matching_loss(matching, phi):
    """Multi-positive InfoNCE on the final call's actual satellite Q and UAV K."""
    with torch.no_grad():
        metrics = matching_loss(matching, phi)
    zero = phi.sum() * 0
    metrics.update(match_qk_loss=zero.detach(), match_qk_recall1=zero.detach(),
                   match_qk_recall3=zero.detach(), match_qk_queries=zero.detach())
    if matching is None or matching['labels'] is None:
        metrics['match_loss'] = zero
        return metrics
    positive = matching['labels']['positive'][:128]
    keep = positive.any(dim=1)
    if not keep.any():
        metrics['match_loss'] = zero
        return metrics
    q = matching['q_sat'][:, keep]
    k = matching['k_uav']
    positive = positive[keep]
    with torch.autocast(device_type=q.device.type, enabled=False):
        logits = q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1])
        loss = (torch.logsumexp(logits, -1) -
                torch.logsumexp(logits.masked_fill(~positive[None], -torch.inf), -1)).mean()
        ranking = logits.mean(0).topk(min(3, logits.shape[-1]), dim=-1).indices
        hits = positive.gather(1, ranking)
    metrics.update(match_loss=loss, match_qk_loss=loss.detach(),
                   match_qk_recall1=hits[:, :1].any(1).float().mean().detach(),
                   match_qk_recall3=hits.any(1).float().mean().detach(),
                   match_qk_queries=zero.new_tensor(len(positive)).detach())
    return metrics


def output_matching_loss(matching, phi):
    """Multi-positive output matching with ambiguous pairs excluded."""
    with torch.no_grad():
        metrics = matching_loss(matching, phi)
    zero = phi.sum() * 0
    metrics.update(match_output_loss=zero.detach(), match_output_recall1=zero.detach(),
                   match_output_recall3=zero.detach(), match_output_queries=zero.detach())
    if matching is None or matching['labels'] is None:
        metrics['match_loss'] = zero
        return metrics
    labels = matching['labels']
    positive = labels['positive'][:128]
    valid = positive | labels['negative'][:, labels['sat_indices'][:128]].T
    keep = positive.any(dim=1)
    if not keep.any():
        metrics['match_loss'] = zero
        return metrics
    positive, valid = positive[keep], valid[keep]
    logits = matching['output_logits'][keep].float().masked_fill(~valid, -torch.inf)
    loss = (torch.logsumexp(logits, -1) -
            torch.logsumexp(logits.masked_fill(~positive, -torch.inf), -1)).mean()
    ranking = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
    hits = positive.gather(1, ranking)
    metrics.update(match_loss=loss, match_output_loss=loss.detach(),
                   match_output_recall1=hits[:, :1].any(1).float().mean().detach(),
                   match_output_recall3=hits.any(1).float().mean().detach(),
                   match_output_queries=zero.new_tensor(len(positive)).detach())
    return metrics
