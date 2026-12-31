"""Combine geometry and satellite-alignment losses."""
import torch
from torch import nn

from .decoupled import decoupled_stepwise_loss as stepwise_loss

from .satellite import satellite_height_loss, satellite_loss
from .geometry import relative_geometry_loss
from .matching import matching_loss
from ..network.cameras import canonicalize_geometry


class Terra3RLoss(nn.Module):
    def __init__(self, alignment_weights, geometry_weights, canonical_options, patch_size,
                 decoupled_stepwise_loss=False, joint_geo_weight=0., detached_base_prob=0.):
        super().__init__()
        if not 0 <= detached_base_prob <= 1 or joint_geo_weight < 0:
            raise ValueError('Invalid detached_base_prob or joint_geo_weight')
        self.stepwise = decoupled_stepwise_loss
        self.joint_geo_weight = joint_geo_weight
        self.detached_base_prob = detached_base_prob
        self.patch_size = patch_size
        self.geometry_weights = geometry_weights
        self.alignment_weights = alignment_weights
        self.canonical_options = canonical_options

    def forward(self, outputs, targets, *, canonical=None, projection_weight=1.):
        if canonical is None:
            canonical = canonicalize_geometry(outputs['world_points'], outputs['pose_enc'], **self.canonical_options)
        height = satellite_height_loss(outputs['geo_state']['satellite_height'], targets)
        geometry = relative_geometry_loss(outputs, targets, canonical=canonical,
                                          canonical_options=self.canonical_options, **self.geometry_weights)
        if self.stepwise:
            alignment = stepwise_loss(outputs, targets, canonical, geometry['geo_gt_scale_m'],
                                      self.patch_size, self.detached_base_prob)
            # Keep legacy diagnostics but never backpropagate through C0 by default.
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.joint_geo_weight > 0):
                joint = satellite_loss(outputs, targets, self.alignment_weights, canonical=canonical,
                                       projection_weight=projection_weight)
            alignment.update({k: v.detach() for k, v in joint.items() if k != 'sat_total'})
            if self.joint_geo_weight:
                alignment['sat_total'] = alignment['sat_total'] + self.joint_geo_weight * joint['sat_total']
        else:
            alignment = satellite_loss(outputs, targets, self.alignment_weights, canonical=canonical,
                                       projection_weight=projection_weight)
        auxiliary = matching_loss(outputs['geo_state']['matching'], targets, self.patch_size)
        total = (geometry['geo_total'] + alignment['sat_total'] + height['sat_height_total']
                 + 0.1 * auxiliary['match_loss'])
        return {'total': total, **geometry, **alignment, **height, **auxiliary}
