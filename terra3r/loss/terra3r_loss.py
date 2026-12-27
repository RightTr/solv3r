"""Combine geometry and satellite-alignment losses."""
from torch import nn

from .satellite import satellite_height_loss, satellite_loss
from .geometry import relative_geometry_loss
from .matching import matching_loss
from ..network.cameras import canonicalize_geometry


class Terra3RLoss(nn.Module):
    def __init__(self, alignment_weights, geometry_weights, canonical_options, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.geometry_weights = geometry_weights
        self.alignment_weights = alignment_weights
        self.canonical_options = canonical_options

    def forward(self, outputs, targets, *, canonical=None, projection_weight=1., paired=None):
        if canonical is None:
            canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **self.canonical_options)
        alignment = satellite_loss(outputs, targets, self.alignment_weights, canonical=canonical,
                                   projection_weight=projection_weight, paired=paired)
        height = satellite_height_loss(outputs['geo_state']['satellite_height'], targets)
        geometry = relative_geometry_loss(outputs, targets, canonical=canonical,
                                          canonical_options=self.canonical_options, **self.geometry_weights)
        auxiliary = matching_loss(outputs['geo_state']['matching'], targets, self.patch_size)
        total = (geometry['geo_total'] + alignment['sat_total'] + height['sat_height_total']
                 + 0.1 * auxiliary['match_loss'])
        return {'total': total, **geometry, **alignment, **height, **auxiliary}
