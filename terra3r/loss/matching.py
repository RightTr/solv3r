<<<<<<< HEAD
"""GT-projected patch correspondences for UAV/satellite descriptor supervision."""
=======
"""UAV-to-satellite patch supervision from projected UAV geometry."""
>>>>>>> 62535ba061fb7cfdf13696f3241c3dffd76f9975
import torch
import torch.nn.functional as F


<<<<<<< HEAD
@torch.no_grad()
def matching_labels(targets, patch_size):
    """Assign valid UAV patch centres to satellite cells; reject depth edges.

    GT projection is a correspondence proxy, not a satellite visibility test.
    Callers can supply satellite_point_mask/depth_mask to exclude occlusions.
    """
    depth = targets['depth'].float()
    uv = targets['satellite_point_pixels'].float()
    valid = targets['satellite_point_mask'].bool() & torch.isfinite(uv).all(-1)
    valid &= torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        valid &= targets['depth_mask'].bool()
    mask = F.unfold(valid[:, None].float(), patch_size, stride=patch_size)
    values = F.unfold(torch.where(valid, depth, 0.)[:, None], patch_size, stride=patch_size)
    count = mask.sum(1).clamp_min(1)
    mean = values.sum(1) / count
    variance = (values.square().sum(1) / count - mean.square()).clamp_min(0)
    eligible = (mask.sum(1) >= .5 * patch_size ** 2) & (variance.sqrt() <= .25 * mean)
    # Even-sized patches are centred between four pixels (6.5 for p=14).
    # Bilinear sampling uses exactly those centres, matching output keypoints.
    grid = (depth.shape[-2] // patch_size, depth.shape[-1] // patch_size)
    uv = F.interpolate(torch.where(valid[..., None], uv, 0.).movedim(-1, 1),
                       size=grid, mode='bilinear', align_corners=False).flatten(2).transpose(1, 2)
    centre_valid = F.interpolate(valid[:, None].float(), size=grid,
                                 mode='bilinear', align_corners=False)[:, 0].flatten(1)
    eligible &= centre_valid > .999
    height, width = targets['satellite'].shape[-2:]
    eligible &= ((uv >= -.5) & (uv < uv.new_tensor((width, height)) - .5)).all(-1)
    uv = torch.where(eligible[..., None], uv, 0.)
    cells = ((uv + .5) / patch_size).floor().long()
    target = cells[..., 1] * (width // patch_size) + cells[..., 0]
    satellite_mask = targets['satellite_patch_mask'].bool().flatten()
    eligible &= satellite_mask[target]
    return target, eligible, satellite_mask


def matching_loss(descriptors, targets, patch_size=14, max_queries=128):
    """Bidirectional NLL, allowing many UAV patches to match one satellite cell.

    At most max_queries valid patches per frame are spread across the image.
    Reverse probabilities are normalized over these supervised UAV queries.
    """
    uav, satellite = descriptors['uav'], descriptors['satellite']
    labels, valid, satellite_mask = matching_labels(targets, patch_size)
    losses, recalls = [], []
    queries = 0
    with torch.autocast(device_type=uav.device.type, enabled=False):
        for features, target, mask in zip(uav, labels, valid):
            ids = mask.nonzero().flatten()
            if ids.numel() > max_queries:
                ids = ids[torch.linspace(0, len(ids) - 1, max_queries, device=ids.device).long()]
            if not ids.numel():
                continue
            target = target[ids]
            logits = features[ids].float() @ satellite.float().T / descriptors['temperature']
            logits = logits.masked_fill(~satellite_mask[None], -torch.inf)
            forward = F.cross_entropy(logits, target)
            # Group all positive UAV queries for each observed satellite cell.
            cells = target.unique()
            reverse_logits = logits[:, cells].T
            positive = cells[:, None] == target[None, :]
            reverse = (reverse_logits.logsumexp(-1) -
                       reverse_logits.masked_fill(~positive, -torch.inf).logsumexp(-1)).mean()
            losses.append(.5 * (forward + reverse))
            recalls.append((logits.argmax(-1) == target).float().mean().detach())
            queries += len(ids)
    zero = (uav.sum() + satellite.sum()) * 0.
    return {'match_loss': torch.stack(losses).mean() if losses else zero,
            'match_recall1': torch.stack(recalls).mean() if recalls else zero.detach(),
            'match_queries': zero.detach() + queries}
=======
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
>>>>>>> 62535ba061fb7cfdf13696f3241c3dffd76f9975
