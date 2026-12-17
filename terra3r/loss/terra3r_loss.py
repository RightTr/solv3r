"""Combine geometry and satellite-alignment losses."""
from contextlib import nullcontext

import torch
from torch import nn

from .satellite import satellite_loss
from .solv3r_loss import solv3r_loss
from .geometry import relative_geometry_loss
from ..network.cameras import canonicalize_geometry


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_alignment=.2, lambda_geometry=1., alignment_weights=None,
                 canonical_options=None, monitor_geometry=False,
                 geometry_weights=None, geometry_loss_mode="solv3r"):
        super().__init__()
        self.lambda_alignment = lambda_alignment
        self.lambda_geometry = lambda_geometry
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
        return {'total': total, **geometry, **alignment}
