"""Combine geometry and satellite-alignment losses."""
from torch import nn

from .decoupled import decoupled_stepwise_loss as stepwise_loss

from .satellite import satellite_height_loss, projection_metrics
from .geometry import relative_geometry_loss
from .matching import matching_loss
from ..network.cameras import canonicalize_geometry


class Terra3RLoss(nn.Module):
    def __init__(self, canonical_options, patch_size, c0_weight=.5, agl_weight=10., agl_beta=.1, relative_z_weight=1., relative_z_beta_m=1.):
        super().__init__()
        if relative_z_weight < 0 or relative_z_beta_m <= 0 or c0_weight < 0 or agl_weight < 0 or agl_beta <= 0:
            raise ValueError('Invalid C0 or AGL loss parameters')
        self.alignment_options = dict(c0_weight=c0_weight, agl_weight=agl_weight, agl_beta=agl_beta,
                                      relative_z_weight=relative_z_weight, relative_z_beta_m=relative_z_beta_m)
        self.patch_size = patch_size
        self.canonical_options = canonical_options

    def forward(self, outputs, targets, *, canonical=None):
        if canonical is None:
            canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **self.canonical_options)
        height = satellite_height_loss(outputs['geo_state']['satellite_height'], targets)
        geometry = relative_geometry_loss(outputs, targets, canonical=canonical,
                                          canonical_options=self.canonical_options)
        alignment = stepwise_loss(outputs, targets, canonical, geometry['geo_gt_scale_m'],
                                  self.patch_size, **self.alignment_options)
        alignment.update(projection_metrics(outputs, targets, canonical))
        auxiliary = matching_loss(outputs['geo_state']['matching'], targets, self.patch_size)
        total = (geometry['geo_total'] + alignment['sat_total'] + height['sat_height_total']
                 + 0.1 * auxiliary['match_loss'])
        return {'total': total, **geometry, **alignment, **height, **auxiliary}
