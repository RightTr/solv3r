"""Combine geometry and satellite-alignment losses."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .satellite import satellite_loss
from .matching import uav_to_satellite_loss
from .solv3r_loss import solv3r_loss
from .geometry import relative_geometry_loss
from .matching import matching_loss
from ..network.cameras import canonicalize_geometry


def satellite_height_loss(predicted, targets):
    """Translation-invariant sparse relative-height supervision in crop pixels."""
    target = targets['satellite_height_gt'].float()
    mask = targets['satellite_height_mask'].bool() & torch.isfinite(target) & torch.isfinite(predicted)
    zero = predicted.sum() * 0
    if not mask.any():
        return {'sat_height_total': zero, 'sat_height_loss': zero,
                'sat_height_valid_fraction': zero.detach(), 'sat_height_relative_mae_m': zero.detach(),
                'sat_height_relative_rmse_m': zero.detach()}
    pred = predicted.float()
    pred_centered = pred[mask] - pred[mask].mean()
    target_centered = target[mask] - target[mask].mean()
    centered = torch.nn.functional.smooth_l1_loss(pred_centered / 512., target_centered / 512.)
    error_m = (pred_centered - target_centered).abs() * targets['satellite_gsd'].float()
    return {'sat_height_total': centered, 'sat_height_loss': centered,
            'sat_height_valid_fraction': mask.float().mean().detach(),
            'sat_height_relative_mae_m': error_m.mean().detach(),
            'sat_height_relative_rmse_m': error_m.square().mean().sqrt().detach()}


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_alignment=1., lambda_height=1., lambda_geometry=1., alignment_weights=None,
                 canonical_options=None, monitor_geometry=False,
                 geometry_weights=None, geometry_loss_mode="solv3r",
                 lambda_matching=0., matching_queries=128, matching_patch_size=14):
        super().__init__()
        self.lambda_alignment = lambda_alignment
        self.lambda_geometry = lambda_geometry
        self.lambda_height = lambda_height
        self.lambda_matching = lambda_matching
        self.matching_queries = matching_queries
        self.matching_patch_size = matching_patch_size
        self.monitor_geometry = monitor_geometry
        self.geometry_weights = geometry_weights or {}
        self.geometry_loss_mode = geometry_loss_mode
        self.geometry_loss = {"solv3r": solv3r_loss, "relative": relative_geometry_loss}[geometry_loss_mode]
        self.alignment_weights = alignment_weights
        self.canonical_options = canonical_options

    def forward(self, outputs, targets):
        canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **(self.canonical_options or {}))
        alignment = satellite_loss(outputs, targets, self.alignment_weights,
                                   canonical_options=self.canonical_options, canonical=canonical)
        with torch.no_grad() if self.monitor_geometry else nullcontext():
            geometry = self.geometry_loss(outputs, targets, canonical=canonical,
                                          canonical_options=self.canonical_options, **self.geometry_weights)
        total = self.lambda_geometry * geometry['geo_total'] + self.lambda_alignment * alignment['sat_total']
        height = satellite_height_loss(outputs['geo_state']['satellite_height'], targets)
        total = total + self.lambda_height * height['sat_height_total']
        matching = {}
        if self.lambda_matching:
            matching = matching_loss(outputs['geo_state']['matching'], targets,
                                     self.matching_patch_size, self.matching_queries)
            total = total + self.lambda_matching * matching['match_loss']
        return {'total': total, **geometry, **alignment, **height, **matching}
