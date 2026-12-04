"""Spatial supervision for the independent correspondence readout."""

import torch
import torch.nn.functional as F

from .satellite import target_points


def correspondence_targets(satellite_xy, targets, patch_size, min_valid):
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

    return xy, sat_xy, valid


@torch.no_grad()
def matching_recall(read, query, satellite, satellite_xy, targets, patch_size=14, chunk_size=1024):
    xy, sat_xy, valid = correspondence_targets(satellite_xy, targets, patch_size, .5)
    with torch.autocast(device_type=query.device.type, enabled=False):
        q, k, xy = read.query(query.float())[valid], read.key(satellite.float()), xy[valid]
        if not xy.shape[0]:
            return {}
        hits1 = hits3 = q.new_zeros(())
        for start in range(0, len(xy), chunk_size):
            truth = torch.cdist(xy[start:start + chunk_size], sat_xy.float()).argmin(-1)
            ranked = (q[start:start + chunk_size] @ k.T).topk(min(3, len(k)), dim=-1).indices
            hits1 = hits1 + (ranked[:, 0] == truth).sum()
            hits3 = hits3 + (ranked == truth[:, None]).any(-1).sum()
        return {'matching_recall_1': float(hits1 / len(xy)),
                'matching_recall_3': float(hits3 / len(xy))}


def spatial_loss(read, query, satellite, satellite_xy, targets, patch_size=14, sigma_px=4.,
                 chunk_size=128, min_valid=.5):
    xy, sat_xy, valid = correspondence_targets(satellite_xy, targets, patch_size, min_valid)

    with torch.autocast(device_type=query.device.type, enabled=False):
        q = read.query(query.float())[valid]
        k = read.key(satellite.float())
        xy = xy[valid]
        if not xy.shape[0]:
            return query.sum() * 0

        def chunk_loss(q_chunk, keys, xy_chunk, sat_xy):
            distance = torch.cdist(xy_chunk, sat_xy)
            labels = (-distance.square() / (2 * sigma_px ** 2)).softmax(-1)
            logits = q_chunk @ keys.transpose(-1, -2) / read.scale
            return -(labels * logits.log_softmax(-1)).sum()

        total = q.new_zeros(())
        for start in range(0, xy.shape[0], chunk_size):
            arguments = (q[start:start + chunk_size], k, xy[start:start + chunk_size], sat_xy.float())
            total = total + chunk_loss(*arguments)
        return total / xy.shape[0]
