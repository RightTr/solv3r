"""Geometry and satellite alignment losses."""
from torch import nn

from .geometry import geometry_loss
from .satellite import satellite_loss


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_geo=1., lambda_alignment=.05, alignment_weights=None):
        super().__init__()
        self.lambda_geo = lambda_geo
        self.lambda_alignment = lambda_alignment
        self.alignment_weights = alignment_weights

    def forward(self, outputs, targets):
        geo = geometry_loss(outputs, targets)
        alignment = satellite_loss(outputs, targets, self.alignment_weights)
        total = self.lambda_geo * geo['geo_total'] + self.lambda_alignment * alignment['sat_total']
        return {'total': total, **geo, **alignment}
