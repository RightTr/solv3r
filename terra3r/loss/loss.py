"""Geometry and satellite alignment losses."""
from torch import nn

from .geometry import geometry_loss
from .satellite import satellite_loss
from .bev_visual import BEVVisualTripletLoss


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_geo=1., lambda_alignment=.05, lambda_visual=.05, alignment_weights=None, visual_options=None):
        super().__init__()
        self.lambda_geo = lambda_geo
        self.lambda_alignment = lambda_alignment
        self.alignment_weights = alignment_weights
        self.lambda_visual = lambda_visual
        self.visual = BEVVisualTripletLoss(**(visual_options or {}))

    def forward(self, outputs, targets, include_visual=True, step=0):
        geo = geometry_loss(outputs, targets)
        alignment = satellite_loss(outputs, targets, self.alignment_weights)
        total = self.lambda_geo * geo['geo_total'] + self.lambda_alignment * alignment['sat_total']
        if include_visual:
            visual, visual_metrics = self.visual(outputs, targets, step=step)
            total = total + self.lambda_visual * visual
            return {'total': total, **geo, **alignment, 'visual_triplet': visual, **visual_metrics}
        return {'total': total, **geo, **alignment}
