"""GT-projected patch correspondences for UAV/satellite descriptor supervision."""
import torch
import torch.nn.functional as F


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
    # Map dense mosaic cell IDs to the actual solver token order, skipping missing tiles.
    width = targets['satellite'].shape[-1] // patch_size
    x, y = descriptors['xy'].unbind(-1)
    cells = y * width + x
    # Edge tiles may be padded beyond the actual mosaic.
    inside = (x < width) & (cells < satellite_mask.numel())
    lookup = torch.full_like(satellite_mask, -1, dtype=torch.long)
    lookup[cells[inside]] = inside.nonzero().flatten()
    labels = lookup[labels]
    valid &= labels >= 0
    satellite_mask = inside & satellite_mask[cells.clamp_max(satellite_mask.numel() - 1)]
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
