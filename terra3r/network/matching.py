"""Cross-view patch descriptors from the final solver states."""
import torch
import torch.nn.functional as F
from torch import nn


class SatelliteMatchingHead(nn.Module):
    """Project UAV and satellite tokens into a shared matching space."""

    def __init__(self, dim, temperature=.1):
        super().__init__()
        self.temperature = temperature
        self.uav = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.satellite = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, uav, satellite):
        with torch.autocast(device_type=uav.device.type, enabled=False):
            uav = F.normalize(self.uav(uav.float()), dim=-1)
            satellite = F.normalize(self.satellite(satellite.float()), dim=-1)
        return {'uav': uav, 'satellite': satellite, 'temperature': self.temperature}
