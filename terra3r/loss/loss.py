"""Combine matching, satellite, geometry and distillation losses."""
from torch import nn
import torch
import torch.nn.functional as F

from .distill import distill_loss
from .geometry import geometry_loss
from .matching import matching_loss
from .satellite import satellite_loss


class Terra3RLoss(nn.Module):
    def __init__(self, lambda_distill=.5, lambda_geo=1., lambda_sat=1., lambda_match=1.,
                 satellite_weights=None, patch_size=14, query_grid=(8, 8), sigma_m=4., lambda_hidden=0.):
        super().__init__()
        self.lambda_distill, self.lambda_geo = lambda_distill, lambda_geo
        self.lambda_sat, self.lambda_match = lambda_sat, lambda_match
        self.lambda_hidden = lambda_hidden
        self.satellite_weights = satellite_weights
        self.patch_size, self.query_grid, self.sigma_m = patch_size, query_grid, sigma_m

    def forward(self, student_outputs, teacher_outputs, targets, sat_state, hidden_target=None):
        zero = student_outputs['depth'].sum() * 0
        distill = distill_loss(student_outputs, teacher_outputs) if self.lambda_distill else zero
        geo = geometry_loss(student_outputs, targets) if self.lambda_geo else {'geo_total': zero}
        sat = satellite_loss(student_outputs, targets, self.satellite_weights)
        logits = sat_state.get('match_logits')
        xy = sat_state['xy']
        if logits is not None:
            h, w = sat_state['coarse_grid']
            y, x = torch.meshgrid((torch.arange(h, device=xy.device) + .5) / h,
                                  (torch.arange(w, device=xy.device) + .5) / w, indexing='ij')
            xy = torch.stack((x, y), -1).reshape(-1, 2)
        match = matching_loss(sat_state['attention'], targets['depth'], targets['K'],
                              targets['absolute_poses'], xy, targets['satellite_bounds'],
                              patch_size=self.patch_size, query_grid=self.query_grid, sigma_m=self.sigma_m,
                              visibility_mask=targets.get('visibility_mask'), logits=logits,
                              certainty=sat_state.get('match_certainty'))
        if self.lambda_hidden:
            student_hidden = F.layer_norm(sat_state['distill_hidden'].float(), (hidden_target.shape[-1],))
            teacher_hidden = F.layer_norm(hidden_target.detach().float(), (hidden_target.shape[-1],))
            hidden = F.mse_loss(student_hidden, teacher_hidden)
        else:
            hidden = zero
        total = (self.lambda_distill * distill + self.lambda_geo * geo['geo_total'] +
                 self.lambda_sat * sat['sat_total'] + self.lambda_match * match['matching'] +
                 self.lambda_hidden * hidden)
        return {'total': total, 'distill': distill, 'hidden_distill': hidden, **geo, **sat, **match}
