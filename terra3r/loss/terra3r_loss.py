"""Combine geometry, satellite alignment and matching losses."""
from contextlib import nullcontext

import torch
from torch import nn

from .satellite import satellite_loss
from .matching import matching_loss, direct_matching_loss
from .solv3r_loss import solv3r_loss
from .geometry import relative_geometry_loss
from ..network.cameras import canonicalize_geometry


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_alignment=.2, lambda_matching=.1, lambda_geometry=1.,
                 matching_queries=128, matching_overlap_threshold=.1, matching_min_valid_fraction=.5,
                 matching_negative_radius_m=10., matching_mode="bce", matching_negative_margin_patches=3,
                 matching_s2u_weight=.5, matching_u2s_weight=.5, alignment_weights=None,
                 canonical_options=None, monitor_geometry=False,
                 geometry_weights=None, geometry_loss_mode="solv3r"):
        super().__init__()
        self.lambda_alignment = lambda_alignment
        self.lambda_geometry = lambda_geometry
        self.monitor_geometry = monitor_geometry
        self.geometry_weights = geometry_weights or {}
        self.geometry_loss_mode = geometry_loss_mode
        self.geometry_loss = {"solv3r": solv3r_loss, "relative": relative_geometry_loss}[geometry_loss_mode]
        self.lambda_matching = lambda_matching
        self.matching_mode = matching_mode
        self.matching_s2u_weight = matching_s2u_weight
        self.matching_u2s_weight = matching_u2s_weight
        self.matching_loss = {'bce': matching_loss, 'direct': direct_matching_loss}[matching_mode]
        self.matching_negative_margin_patches = matching_negative_margin_patches
        self.matching_negative_radius_m = matching_negative_radius_m
        self.matching_queries = matching_queries
        self.matching_overlap_threshold = matching_overlap_threshold
        self.matching_min_valid_fraction = matching_min_valid_fraction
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
        matching = outputs['geo_state'].get('matching')
        metrics = {}
        if matching is not None:
            if self.matching_mode == 'direct':
                metrics = self.matching_loss(matching, outputs['geo_state']['phi'],
                                             self.matching_s2u_weight, self.matching_u2s_weight)
            else:
                metrics = self.matching_loss(matching, outputs['geo_state']['phi'])
            total = total + self.lambda_matching * metrics['match_loss']
        return {'total': total, **geometry, **alignment, **metrics}
