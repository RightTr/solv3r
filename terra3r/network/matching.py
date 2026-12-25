"""DINO-anchored cross-view patch descriptors."""
import math

import torch
import torch.nn.functional as F
from torch import nn


class SatelliteMatchingHead(nn.Module):
    """Refine frozen DINO descriptors using the final cross-modal solver tokens."""

    def __init__(self, dim, temperature=.1):
        super().__init__()
        self.temperature = temperature
        self.residual_scale = .5 / math.sqrt(dim)
        self.uav = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.satellite = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        for branch in (self.uav, self.satellite):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def forward(self, uav, satellite, uav_anchor, satellite_anchor):
        # Bound the whole residual's L2 norm by 0.5, not each component by 0.5.
        with torch.autocast(device_type=uav.device.type, enabled=False):
            uav_delta = self.uav(uav.float()).tanh() * self.residual_scale
            sat_delta = self.satellite(satellite.float()).tanh() * self.residual_scale
            uav = F.normalize(F.normalize(uav_anchor.detach().float(), dim=-1) + uav_delta, dim=-1)
            satellite = F.normalize(F.normalize(satellite_anchor.detach().float(), dim=-1) + sat_delta, dim=-1)
        return {'uav': uav, 'satellite': satellite, 'temperature': self.temperature}
