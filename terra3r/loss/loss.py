"""Geometry and optional Solv3R distillation."""
from torch import nn

from .distill import distill_loss
from .geometry import geometry_loss
from .satellite import satellite_loss


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_distill=0., lambda_geo=1., lambda_alignment=.05, alignment_weights=None):
        super().__init__()
        self.lambda_distill = lambda_distill
        self.lambda_geo = lambda_geo
        self.lambda_alignment = lambda_alignment
        self.alignment_weights = alignment_weights

    def forward(self, student_outputs, teacher_outputs, targets):
        zero = student_outputs['depth'].sum() * 0
        distill = distill_loss(student_outputs, teacher_outputs) if self.lambda_distill else zero
        geo = geometry_loss(student_outputs, targets) if self.lambda_geo else {'geo_total': zero}
        alignment = satellite_loss(student_outputs, targets, self.alignment_weights)
        total = (self.lambda_distill * distill + self.lambda_geo * geo['geo_total']
                 + self.lambda_alignment * alignment['sat_total'])
        return {'total': total, 'distill': distill, **geo, **alignment}
