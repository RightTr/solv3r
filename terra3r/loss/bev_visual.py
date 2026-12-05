"""Final-call geometry-guided BEV visual triplet loss."""
import torch
import torch.nn.functional as F
from torch import nn

from ..network.sah import project_to_satellite, satellite_xy_to_uv
from ..network.visual_projection import VisualProjection
from .satellite import target_points


def crop_uv(square_uv, bounds):
    span = bounds[2:] - bounds[:2]
    return (square_uv - .5) * span.max() / span + .5


def sample_map(image, uv):
    grid = (uv * 2 - 1).view(1, -1, 1, 2)
    return F.grid_sample(image, grid, mode='bilinear', padding_mode='zeros',
                         align_corners=False)[0, :, :, 0].transpose(0, 1)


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
    indices, weights = indices[valid], weights[valid]
    source = features[:, None, :].expand(-1, offsets.shape[1], -1)[valid]
    flat = indices[:, 1] * width + indices[:, 0]
    coverage = weights.new_zeros(height * width).index_add(0, flat, weights)
    values = features.new_zeros(height * width, features.shape[-1]).index_add(
        0, flat, source * weights[:, None])
    bev = values / coverage[:, None].clamp_min(1e-6)
    return bev.T.reshape(1, -1, height, width), coverage.reshape(1, 1, height, width)


class BEVVisualTripletLoss(nn.Module):
    """GT feature warmup followed by error-gated predicted-alignment training."""
    def __init__(self, input_dim=768, descriptor_dim=256, grid_max_side=32,
                 sigma=1.5, radius=3, max_queries=128, margin=0.1,
                 temperature=0.1, min_coverage=0.01, warmup_steps=500,
                 gate_start_m=10., gate_end_m=30., gate_expand_steps=5000):
        super().__init__()
        self.projection = VisualProjection(input_dim, descriptor_dim)
        self.grid_max_side, self.sigma, self.radius = grid_max_side, sigma, radius
        self.max_queries = max_queries
        self.margin, self.temperature, self.min_coverage = margin, temperature, min_coverage
        self.warmup_steps = warmup_steps
        self.gate_start_m, self.gate_end_m = gate_start_m, gate_end_m
        self.gate_expand_steps = gate_expand_steps

    def forward(self, outputs, targets, step=0):
        uav_raw = outputs['visual_uav_features'].detach()
        sat_raw = outputs['visual_satellite_features'].detach()
        uh, uw = outputs['visual_uav_grid']
        sh, sw = outputs['visual_satellite_grid']
        scale = min(1., self.grid_max_side / max(sh, sw))
        bh, bw = max(1, round(sh * scale)), max(1, round(sw * scale))
        uav, satellite = self.projection(uav_raw, sat_raw)
        uav = F.normalize(uav.float(), dim=-1).reshape(-1, uav.shape[-1])
        satellite = satellite.reshape(1, sh, sw, -1).permute(0, 3, 1, 2).float()
        satellite = F.normalize(satellite, dim=1)
        pred = outputs['world_points'].detach().float().permute(0, 3, 1, 2)
        gt, gt_valid = target_points(targets)
        gt = gt.detach().float().permute(0, 3, 1, 2)
        pred_valid = torch.isfinite(pred).all(1, keepdim=True)
        gt_valid = gt_valid[:, None] & torch.isfinite(gt).all(1, keepdim=True)
        pred = F.interpolate(torch.nan_to_num(pred), size=(uh, uw), mode='bilinear', align_corners=False).permute(0, 2, 3, 1).reshape(-1, 3)
        gt = F.interpolate(torch.nan_to_num(gt), size=(uh, uw), mode='bilinear', align_corners=False).permute(0, 2, 3, 1).reshape(-1, 3)
        valid_pixels = F.interpolate((pred_valid & gt_valid).float(), size=(uh, uw), mode='bilinear', align_corners=False)
        mask = valid_pixels.reshape(-1) > .999
        bounds = torch.as_tensor(targets['satellite_bounds'], device=pred.device, dtype=torch.float32)
        phi = outputs['geo_state']['phi']
        zero = (phi.sum() + uav.sum() + satellite.sum()) * 0
        warmup = step < self.warmup_steps
        metrics = {'visual_queries': zero.detach(), 'visual_shifts': zero.detach(),
                   'visual_warmup': zero.detach() + float(warmup),
                   'visual_gate_error_m': zero.detach(), 'visual_gate_pass': zero.detach()}
        gt_square = satellite_xy_to_uv(gt[:, :2], bounds)
        gt_uv = crop_uv(gt_square, bounds)
        mask = mask & ((gt_uv >= 0) & (gt_uv <= 1)).all(-1)
        if not mask.any():
            return zero, metrics
        pred, uav, gt_uv, gt_square = pred[mask], uav[mask], gt_uv[mask], gt_square[mask]
        if warmup:
            splat_uv = gt_uv
            metrics['visual_gate_pass'] = zero.detach() + 1
        else:
            predicted_square = project_to_satellite(pred, phi)
            error_m = ((predicted_square.detach() - gt_square).norm(dim=-1) *
                       (bounds[2:] - bounds[:2]).max()).median()
            metrics['visual_gate_error_m'] = error_m
            progress = min(max(step - self.warmup_steps, 0) / max(self.gate_expand_steps, 1), 1.)
            threshold = self.gate_start_m + progress * (self.gate_end_m - self.gate_start_m)
            if not torch.isfinite(error_m) or error_m > threshold:
                return zero, metrics
            metrics['visual_gate_pass'] = zero.detach() + 1
            splat_uv = crop_uv(predicted_square, bounds)
        bev, coverage = soft_splat(uav, splat_uv, bh, bw, self.sigma, self.radius)
        if len(gt_uv) > self.max_queries:
            keep = torch.linspace(0, len(gt_uv) - 1, self.max_queries, device=gt_uv.device).long()
            gt_uv = gt_uv[keep]
        valid = sample_map(coverage, gt_uv)[:, 0].detach() >= self.min_coverage
        if not valid.any():
            return zero, metrics
        gt_uv = gt_uv[valid]
        b = F.normalize(sample_map(bev, gt_uv), dim=-1)
        positive = F.normalize(sample_map(satellite, gt_uv), dim=-1)
        directions = gt_uv.new_tensor(((1,0),(-1,0),(0,1),(0,-1),
                                       (1,1),(1,-1),(-1,1),(-1,-1)))
        losses = []
        for magnitude in (2, 4, 8, 16):
            choices = torch.randperm(len(directions), device=gt_uv.device)[:2]
            for direction in directions[choices]:
                shifted_uv = gt_uv + magnitude * direction / gt_uv.new_tensor((sw, sh))
                # Compare positive and negative on exactly the same covered points.
                shared = ((shifted_uv >= 0) & (shifted_uv <= 1)).all(-1)
                if shared.any():
                    negative = F.normalize(sample_map(satellite, shifted_uv[shared]), dim=-1)
                    c_pos = (b[shared] * positive[shared]).sum(-1).mean()
                    c_neg = (b[shared] * negative).sum(-1).mean()
                    losses.append(F.softplus((c_neg - c_pos + self.margin) / self.temperature))
        if not losses:
            return zero, metrics
        metrics['visual_queries'] = zero.detach() + len(gt_uv)
        metrics['visual_shifts'] = zero.detach() + len(losses)
        return torch.stack(losses).mean() + zero, metrics
