"""Satellite alignment and correspondence losses."""
from torch import nn

from .satellite import satellite_loss
from .matching import matching_loss
from .geometry import geometry_loss


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_alignment=.2, lambda_matching=.05, lambda_geometry=1.,
                 matching_queries=128, matching_overlap_threshold=.1, matching_min_valid_fraction=.5,
                 matching_negative_margin_patches=3, alignment_weights=None,
                 canonical_options=None):
        super().__init__()
        self.lambda_alignment = lambda_alignment
        self.lambda_geometry = lambda_geometry
        self.lambda_matching = lambda_matching
        self.matching_queries = matching_queries
        self.matching_overlap_threshold = matching_overlap_threshold
        self.matching_min_valid_fraction = matching_min_valid_fraction
        self.matching_negative_margin_patches = matching_negative_margin_patches
        self.alignment_weights = alignment_weights
        self.canonical_options = canonical_options

    def forward(self, outputs, targets):
        alignment = satellite_loss(outputs, targets, self.alignment_weights,
                                   canonical_options=self.canonical_options)
        geometry = geometry_loss(outputs, targets)
        total = self.lambda_geometry * geometry['geo_total'] + self.lambda_alignment * alignment['sat_total']
        matching = outputs['geo_state'].get('matching')
        if matching is not None:
            metrics = matching_loss(matching, outputs['geo_state']['phi'])
            total = total + self.lambda_matching * metrics['match_loss']
            return {'total': total, **geometry, **alignment, **metrics}
        return {'total': total, **geometry, **alignment}
