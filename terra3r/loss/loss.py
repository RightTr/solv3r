"""Geometry and satellite alignment losses."""
import torch
from torch import nn

from .geometry import geometry_loss
from .satellite import satellite_loss
from .matching import matching_loss
from .relative_pose import relative_pose_loss


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_geo=0., lambda_alignment=.2, lambda_matching=.05,
                 matching_queries=128, matching_heads=4, alignment_weights=None,
                 canonical_options=None, monitor_geometry=False, lambda_relative=.1, relative_translation_weight=1.):
        super().__init__()
        self.lambda_geo = lambda_geo
        self.lambda_alignment = lambda_alignment
        self.lambda_matching = lambda_matching
        self.matching_queries = matching_queries
        self.matching_heads = matching_heads
        self.alignment_weights = alignment_weights
        self.canonical_options = canonical_options
        self.monitor_geometry = monitor_geometry
        self.lambda_relative = lambda_relative
        self.relative_translation_weight = relative_translation_weight

    def forward(self, outputs, targets, replay=False, compute_relative=True):
        if self.monitor_geometry:
            with torch.no_grad():
                geo = geometry_loss(outputs, targets)
        else:
            geo = geometry_loss(outputs, targets)
        relative = {}
        if self.lambda_relative and (replay or compute_relative):
            relative = relative_pose_loss(outputs, targets, self.canonical_options, self.relative_translation_weight)
        relative_total = self.lambda_relative * relative['rel_total'] if relative else 0.
        if replay:
            return {'total': geo['geo_total'] + relative_total, **geo, **relative}
        aligned = {**outputs, 'world_points': outputs['world_points'].detach(),
                   'pose_enc': outputs['pose_enc'].detach()}
        alignment = satellite_loss(aligned, targets, self.alignment_weights,
                                   canonical_options=self.canonical_options)
        total = self.lambda_geo * geo['geo_total'] + self.lambda_alignment * alignment['sat_total'] + relative_total
        matching = outputs['geo_state'].get('matching')
        if matching is not None:
            with torch.no_grad():
                calls = [matching_loss(call, outputs['geo_state']['phi']) for call in matching[:-1]]
            final = matching_loss(matching[-1], outputs['geo_state']['phi'])
            calls.append(final)
            metrics = dict(final)
            for index, call in enumerate(calls, 1):
                for name in ('match_loss', 'match_recall1', 'match_recall3', 'match_su_mass', 'match_queries'):
                    metrics[f'{name}_call_{index}'] = call[name].detach()
            total = total + self.lambda_matching * metrics['match_loss']
            return {'total': total, **geo, **alignment, **relative, **metrics}
        return {'total': total, **geo, **alignment, **relative}
