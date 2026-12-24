"""Combine geometry and satellite-alignment losses."""
from torch import nn

from .satellite import satellite_height_loss, satellite_loss
from .geometry import relative_geometry_loss
from .matching import matching_loss
from ..network.cameras import canonicalize_geometry


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_alignment=1., lambda_height=1., lambda_geometry=1., alignment_weights=None,
                 canonical_options=None, geometry_weights=None, lambda_matching=0.,
                 matching_queries=128, patch_size=14):
        super().__init__()
        self.lambda_alignment = lambda_alignment
        self.lambda_geometry = lambda_geometry
        self.lambda_height = lambda_height
        self.lambda_matching = lambda_matching
        self.matching_queries = matching_queries
        self.patch_size = patch_size
        self.geometry_weights = geometry_weights or {}
        self.alignment_weights = alignment_weights
        self.canonical_options = canonical_options or {}

    def forward(self, outputs, targets, *, canonical=None, return_scale_target=False):
        if canonical is None:
            canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **self.canonical_options)
        alignment = satellite_loss(outputs, targets, self.alignment_weights, canonical=canonical)
        height = satellite_height_loss(outputs['geo_state']['satellite_height'], targets)
        geometry = relative_geometry_loss(outputs, targets, canonical=canonical,
                                          canonical_options=self.canonical_options, **self.geometry_weights)
        total = (self.lambda_geometry * geometry['geo_total'] + self.lambda_alignment * alignment['sat_total']
                 + self.lambda_height * height['sat_height_total'])
        auxiliary = {}
        if self.lambda_matching:
            auxiliary = matching_loss(outputs['geo_state']['matching'], targets, self.patch_size, self.matching_queries)
            total = total + self.lambda_matching * auxiliary['match_loss']
        # Keep the public metric dictionary scalar even when supervision is per camera.
        target = geometry.pop('frame_gt_scale_m', geometry['geo_gt_scale_m'])
        losses = {'total': total, **geometry, **alignment, **height, **auxiliary}
        return (losses, target) if return_scale_target else losses
