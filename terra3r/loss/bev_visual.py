"""Final-call geometry-guided BEV visual triplet loss."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from ..network.sah import project_to_satellite, satellite_xy_to_uv
from .satellite import target_points


def center_visual_features(uav, satellite):
    """Center all UAV views jointly and the current satellite crop independently."""
    uav, satellite = uav.float(), satellite.float()
    return uav - uav.mean(dim=(0, 1), keepdim=True), satellite - satellite.mean(dim=0, keepdim=True)


def crop_uv(square_uv, bounds):
    span = bounds[2:] - bounds[:2]
    return (square_uv - .5) * span.max() / span + .5


def sample_map(image, uv):
    grid = (uv * 2 - 1).view(1, -1, 1, 2)
    return F.grid_sample(image, grid, mode='bilinear', padding_mode='zeros',
                         align_corners=False)[0, :, :, 0].transpose(0, 1)


def transform_crop_uv(uv, center, span, yaw_degrees=0., scale=1.):
    """Apply a shared rotation and scale in metres, not crop-normalized UV."""
    angle = math.radians(yaw_degrees)
    rotation = uv.new_tensor(((math.cos(angle), -math.sin(angle)),
                              (math.sin(angle), math.cos(angle))))
    relative_m = (uv - center) * span
    return center + (relative_m @ rotation.T) * scale / span


def soft_splat(features, uv, height, width, sigma=1.5, radius=3):
    """Gaussian local splat, with gradients through weights and coordinates."""
    xy = uv * uv.new_tensor((width, height)) - .5
    base = torch.floor(xy).long()
    offsets = torch.arange(-radius, radius + 1, device=uv.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
    offsets = torch.stack((dx, dy), -1).reshape(1, -1, 2)
    indices = base[:, None] + offsets
    delta = xy[:, None] - indices.to(xy.dtype)
    weights = torch.exp(-delta.square().sum(-1) / (2 * sigma * sigma))
    valid = ((indices[..., 0] >= 0) & (indices[..., 0] < width) &
             (indices[..., 1] >= 0) & (indices[..., 1] < height))
    point_indices = torch.arange(len(features), device=uv.device)[:, None].expand_as(weights)[valid]
    indices, weights = indices[valid], weights[valid]
    flat = indices[:, 1] * width + indices[:, 0]
    coverage = weights.new_zeros(height * width).index_add(0, flat, weights)
    assignment = torch.sparse_coo_tensor(torch.stack((flat, point_indices)), weights,
                                         (height * width, len(features))).coalesce()
    with torch.autocast(device_type=features.device.type, enabled=False):
        values = torch.sparse.mm(assignment, features)
    bev = values / coverage[:, None].clamp_min(1e-6)
    return bev.T.reshape(1, -1, height, width), coverage.reshape(1, 1, height, width)


class BEVVisualTripletLoss(nn.Module):
    """Three-scale spatial triplet loss on frozen DINO features."""
    def __init__(self, sigma=1.5, radius=3, max_queries=128, max_points=1024,
                 margin=0.1, temperature=0.1, min_coverage=0.01):
        super().__init__()
        self.sigma, self.radius = sigma, radius
        self.max_queries, self.max_points = max_queries, max_points
        self.margin, self.temperature, self.min_coverage = margin, temperature, min_coverage

    def forward(self, outputs, targets, step=0):
        uav_raw = outputs['visual_uav_features'].detach()
        sat_raw = outputs['visual_satellite_features'].detach()
        uav_raw, sat_raw = center_visual_features(uav_raw, sat_raw)
        uh, uw = outputs['visual_uav_grid']
        sh, sw = outputs['visual_satellite_grid']
        uav = F.normalize(uav_raw.float(), dim=-1).reshape(-1, uav_raw.shape[-1])
        satellite = sat_raw.float().reshape(1, sh, sw, -1).permute(0, 3, 1, 2)
        pred = outputs['world_points'].detach().float().permute(0, 3, 1, 2)
        gt, gt_valid = target_points(targets)
        gt = gt.detach().float().permute(0, 3, 1, 2)
        pred_valid = torch.isfinite(pred).all(1, keepdim=True)
        gt_valid = gt_valid[:, None] & torch.isfinite(gt).all(1, keepdim=True)
        pred = F.interpolate(torch.nan_to_num(pred), size=(uh, uw), mode='bilinear', align_corners=False).permute(0, 2, 3, 1).reshape(-1, 3)
        gt = F.interpolate(torch.nan_to_num(gt), size=(uh, uw), mode='bilinear', align_corners=False).permute(0, 2, 3, 1).reshape(-1, 3)
        valid = F.interpolate((pred_valid & gt_valid).float(), size=(uh, uw), mode='bilinear', align_corners=False)
        bounds = torch.as_tensor(targets['satellite_bounds'], device=pred.device, dtype=torch.float32)
        phi = outputs['geo_state']['phi']
        zero = phi.sum() * 0
        metrics = {'visual_alignment_error_m': zero.detach()}
        for name in ('coarse', 'medium', 'fine'):
            metrics.update({f'visual_{name}': zero.detach(), f'visual_{name}_coverage': zero.detach(),
                            f'visual_{name}_queries': zero.detach(), f'visual_{name}_shifts': zero.detach(),
                            f'visual_{name}_pos': zero.detach(), f'visual_{name}_neg': zero.detach(),
                            f'visual_{name}_gap': zero.detach(), f'visual_{name}_gap_std': zero.detach()})
            for kind in ('xy', 'yaw', 'scale'):
                metrics[f'visual_{name}_{kind}_gap'] = zero.detach()
                metrics[f'visual_{name}_{kind}_pairs'] = zero.detach()
        gt_square = satellite_xy_to_uv(gt[:, :2], bounds)
        gt_uv = crop_uv(gt_square, bounds)
        mask = (valid.reshape(-1) > .999) & ((gt_uv >= 0) & (gt_uv <= 1)).all(-1)
        if not mask.any():
            return zero, metrics
        pred, uav, gt_uv, gt_square = pred[mask], uav[mask], gt_uv[mask], gt_square[mask]
        predicted_square = project_to_satellite(pred, phi)
        error_m = ((predicted_square.detach() - gt_square).norm(dim=-1) *
                   (bounds[2:] - bounds[:2]).max()).median()
        metrics['visual_alignment_error_m'] = error_m
        if not torch.isfinite(error_m):
            return zero, metrics
        splat_uv = crop_uv(predicted_square, bounds)
        visible_center = gt_uv.mean(dim=0)
        if len(uav) > self.max_points:
            keep = torch.linspace(0, len(uav) - 1, self.max_points, device=uav.device).long()
            uav, splat_uv = uav[keep], splat_uv[keep]
        if len(gt_uv) > self.max_queries:
            keep = torch.linspace(0, len(gt_uv) - 1, self.max_queries, device=gt_uv.device).long()
            gt_uv = gt_uv[keep]
        directions = F.normalize(gt_uv.new_tensor(((1,0),(-1,0),(0,1),(0,-1),
                                                    (1,1),(1,-1),(-1,1),(-1,-1))), dim=-1)
        total = zero
        for name, factor, weight in (('coarse', 4, .5), ('medium', 2, .3), ('fine', 1, .2)):
            h, w = (sh + factor - 1) // factor, (sw + factor - 1) // factor
            sat_level = satellite if factor == 1 else F.interpolate(satellite, size=(h, w), mode='area')
            sat_level = F.normalize(sat_level, dim=1)
            bev, coverage = soft_splat(uav, splat_uv, h, w, self.sigma, self.radius)
            covered = sample_map(coverage, gt_uv)[:, 0].detach() >= self.min_coverage
            metrics[f'visual_{name}_coverage'] = covered.float().mean().detach()
            metrics[f'visual_{name}_queries'] = covered.sum().detach().float()
            if not covered.any():
                continue
            uv = gt_uv[covered]
            b = F.normalize(sample_map(bev, uv), dim=-1)
            positive = F.normalize(sample_map(sat_level, uv), dim=-1)
            # The same cell offset corresponds to larger physical distances at coarser levels.
            span = bounds[2:] - bounds[:2]
            cell_m = torch.maximum(span[0] / w, span[1] / h)
            hypotheses = []
            for magnitude in (2, 4, 8, 16):
                direction = directions[torch.randint(len(directions), (), device=uv.device)]
                hypotheses.append(('xy', uv + magnitude * cell_m * direction / span))
            angles = (-30., -20., -10., 10., 20., 30.)
            scales = (.8, .9, 1.1, 1.25)
            for index in torch.randperm(len(angles), device=uv.device)[:2].tolist():
                hypotheses.append(('yaw', transform_crop_uv(uv, visible_center, span, yaw_degrees=angles[index])))
            for index in torch.randperm(len(scales), device=uv.device)[:2].tolist():
                hypotheses.append(('scale', transform_crop_uv(uv, visible_center, span, scale=scales[index])))
            losses, positives, negatives = [], [], []
            kind_gaps = {'xy': [], 'yaw': [], 'scale': []}
            for kind, shifted in hypotheses:
                shared = ((shifted >= 0) & (shifted <= 1)).all(-1)
                if shared.any():
                    negative = F.normalize(sample_map(sat_level, shifted[shared]), dim=-1)
                    c_pos = (b[shared] * positive[shared]).sum(-1)
                    c_neg = (b[shared] * negative).sum(-1)
                    losses.append(F.softplus((c_neg - c_pos + self.margin) / self.temperature))
                    positives.append(c_pos.detach())
                    negatives.append(c_neg.detach())
                    kind_gaps[kind].append((c_pos - c_neg).detach())
            for kind, gaps in kind_gaps.items():
                if gaps:
                    pairs = torch.cat(gaps)
                    metrics[f'visual_{name}_{kind}_gap'] = pairs.mean()
                    metrics[f'visual_{name}_{kind}_pairs'] = zero.detach() + len(pairs)
            if losses:
                level_loss = torch.cat(losses).mean()
                positive_scores, negative_scores = torch.cat(positives), torch.cat(negatives)
                gap = positive_scores - negative_scores
                metrics[f'visual_{name}_pos'] = positive_scores.mean()
                metrics[f'visual_{name}_neg'] = negative_scores.mean()
                metrics[f'visual_{name}_gap'] = gap.mean()
                metrics[f'visual_{name}_gap_std'] = gap.std(unbiased=False)
                metrics[f'visual_{name}'] = level_loss.detach()
                metrics[f'visual_{name}_shifts'] = zero.detach() + len(losses)
                total = total + weight * level_loss
        return total, metrics
