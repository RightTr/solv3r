"""Combine satellite, geometry and hidden distillation losses."""
from torch import nn
import torch.nn.functional as F

from .distill import distill_loss
from .geometry import geometry_loss
from .satellite import satellite_loss


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_distill=.5, lambda_geo=1., lambda_sat=1.,
                 satellite_weights=None, lambda_hidden=0., lambda_spatial=0.):
        super().__init__()
        self.lambda_distill, self.lambda_geo = lambda_distill, lambda_geo
        self.lambda_sat, self.lambda_hidden = lambda_sat, lambda_hidden
        self.lambda_spatial = lambda_spatial
        self.satellite_weights = satellite_weights

    def forward(self, student_outputs, teacher_outputs, targets, sat_state, hidden_target=None, spatial=None):
        zero = student_outputs['depth'].sum() * 0
        distill = distill_loss(student_outputs, teacher_outputs) if self.lambda_distill else zero
        geo = geometry_loss(student_outputs, targets) if self.lambda_geo else {'geo_total': zero}
        sat = satellite_loss(student_outputs, targets, self.satellite_weights)
        if self.lambda_hidden:
            mask = sat_state['hidden_mask']
            student = F.layer_norm(sat_state['distill_hidden'][mask].float(), (hidden_target.shape[-1],))
            teacher = F.layer_norm(hidden_target[mask].detach().float(), (hidden_target.shape[-1],))
            hidden = F.mse_loss(student, teacher)
        else:
            hidden = zero
        spatial = spatial if self.lambda_spatial else zero
        total = (self.lambda_distill * distill + self.lambda_geo * geo['geo_total'] +
                 self.lambda_sat * sat['sat_total'] + self.lambda_hidden * hidden + self.lambda_spatial * spatial)
        return {'total': total, 'distill': distill, 'hidden_distill': hidden, 'spatial': spatial, **geo, **sat}
