"""Combine geometry and satellite-alignment losses."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .satellite import satellite_loss
from .matching import uav_to_satellite_loss
from .solv3r_loss import solv3r_loss
from .geometry import relative_geometry_loss
from ..network.cameras import canonicalize_geometry


def satellite_height_loss(geo, targets, weights=None):
    """Metric orthographic height, surface-normal and confidence supervision."""
    weights = {'height': 1., 'normal': 1., 'confidence': .05,
               'confidence_threshold_m': 1., **(weights or {})}
    pred = geo['satellite_dsm'].float()
    logits = geo['satellite_dsm_conf_logits'].float()
    target = targets['satellite_dsm_gt'].float()
    mask = targets['satellite_dsm_mask'].bool() & torch.isfinite(target)
    zero = (pred.sum() + logits.sum()) * 0.
    height = normal = confidence = mae = rmse = zero
    if mask.any():
        valid_target = target[mask]
        residual = (pred[mask] - valid_target).abs()
        # Orthographic camera depth gives a positive weighting distance.
        depth = valid_target.max() + 150. - valid_target
        depth_weight = depth.reciprocal()
        height = (residual * depth_weight).sum() / depth_weight.sum()
        label = (residual.detach() < weights['confidence_threshold_m']).float()
        confidence = F.binary_cross_entropy_with_logits(logits[mask], label)
        mae = residual.detach().mean()
        rmse = residual.detach().square().mean().sqrt()
        cells = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1]
        if cells.any():
            gsd = targets['satellite_gsd'].float()
            def surface_normal(z):
                dx = (z[:-1, 1:] - z[:-1, :-1])[cells] / gsd
                dy = (z[1:, :-1] - z[:-1, :-1])[cells] / gsd
                return F.normalize(torch.stack((-dx, -dy, torch.ones_like(dx)), dim=-1), dim=-1)
            normal = (1. - (surface_normal(pred) * surface_normal(target)).sum(dim=-1)).clamp_min(0).mean()
    return {'sat_height_total': weights['height'] * height + weights['normal'] * normal
                                + weights['confidence'] * confidence,
            'sat_height_loss': height, 'sat_height_normal_loss': normal,
            'sat_height_confidence_loss': confidence,
            'sat_height_valid_fraction': mask.float().mean(),
            'sat_height_mae_m': mae.detach(), 'sat_height_rmse_m': rmse.detach()}


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_alignment=.2, lambda_height=.2, lambda_geometry=1., alignment_weights=None,
                 canonical_options=None, monitor_geometry=False,
                 geometry_weights=None, geometry_loss_mode="solv3r", height_weights=None,
                 lambda_matching=0., matching_queries=128):
        super().__init__()
        self.lambda_alignment = lambda_alignment
        self.lambda_geometry = lambda_geometry
        self.lambda_height = lambda_height
        self.lambda_matching = lambda_matching
        self.matching_queries = matching_queries
        self.monitor_geometry = monitor_geometry
        self.geometry_weights = geometry_weights or {}
        self.geometry_loss_mode = geometry_loss_mode
        self.geometry_loss = {"solv3r": solv3r_loss, "relative": relative_geometry_loss}[geometry_loss_mode]
        self.alignment_weights = alignment_weights
        self.height_weights = height_weights
        self.canonical_options = canonical_options

    def forward(self, outputs, targets):
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(self.canonical_options or {}))
        alignment = satellite_loss(outputs, targets, self.alignment_weights,
                                   canonical_options=self.canonical_options, canonical=canonical)
        with torch.no_grad() if self.monitor_geometry else nullcontext():
            geometry = self.geometry_loss(outputs, targets, canonical=canonical,
                                          canonical_options=self.canonical_options, **self.geometry_weights)
        total = self.lambda_geometry * geometry['geo_total'] + self.lambda_alignment * alignment['sat_total']
        height = satellite_height_loss(outputs['geo_state'], targets, self.height_weights)
        total = total + self.lambda_height * height['sat_height_total']
        matching = {}
        if self.lambda_matching:
            geo = outputs['geo_state']
            matching = uav_to_satellite_loss(geo['matching'], geo['phi'])
            total = total + self.lambda_matching * matching['match_loss']
        return {'total': total, **geometry, **alignment, **height, **matching}
