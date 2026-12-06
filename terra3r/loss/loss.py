"""Geometry and satellite alignment losses."""
import torch
import torch.nn.functional as F
from torch import nn

from .geometry import geometry_loss
from .satellite import satellite_loss
from .matching import matching_loss
from ..network.canonical import canonicalize_geometry
from ..network.sah import canonical_teacher_phi


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_geo=0., lambda_alignment=.2, lambda_matching=.05,
                 matching_queries=128, matching_heads=4, alignment_weights=None, alignment_mode='raw'):
        super().__init__()
        self.lambda_geo = lambda_geo
        self.lambda_alignment = lambda_alignment
        self.lambda_matching = lambda_matching
        self.matching_queries = matching_queries
        self.matching_heads = matching_heads
        self.alignment_weights = alignment_weights
        self.alignment_mode = alignment_mode
        self.teacher = None

    def forward(self, outputs, targets, replay=False):
        geo = geometry_loss(outputs, targets)
        if replay:
            return {'total': geo['geo_total'], **geo}
        aligned = {**outputs, 'world_points': outputs['world_points'].detach(),
                   'pose_enc': outputs['pose_enc'].detach()}
        alignment = satellite_loss(aligned, targets, self.alignment_weights, alignment_mode=self.alignment_mode)
        total = self.lambda_geo * geo['geo_total'] + self.lambda_alignment * alignment['sat_total']
        if self.teacher is not None:
            with torch.no_grad():
                canonical = canonicalize_geometry(aligned['world_points'], aligned['pose_enc'])
                teacher_phi = self.teacher(outputs['geo_state']['satellite_view'].detach())
                target = canonical_teacher_phi(teacher_phi, canonical['origin'], canonical['scale'])
            distill = F.smooth_l1_loss(outputs['geo_state']['phi'].float(), target)
            total = total + distill
            alignment['sah_distill'] = distill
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
            return {'total': total, **geo, **alignment, **metrics}
        return {'total': total, **geo, **alignment}
