"""Project final spatial tokens into a shared matching space."""
import torch
import torch.nn.functional as F
from torch import nn


class SatelliteMatchingHead(nn.Module):
    def __init__(self, dim, matching_dim=256, temperature=.1):
        super().__init__()
        self.uav_projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, matching_dim))
        self.satellite_projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, matching_dim))
        self.temperature = temperature

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if not any(key.startswith(prefix) for key in state_dict):
            for key, value in self.state_dict().items():
                state_dict[prefix + key] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, uav_tokens, satellite_tokens, labels=None):
        uav = uav_tokens.reshape(-1, uav_tokens.shape[-1])
        satellite = satellite_tokens.reshape(-1, satellite_tokens.shape[-1])
        if labels is not None:
            uav = uav[labels['uav_spatial_indices']]
            satellite = satellite[labels['sat_indices'][:128]]
        with torch.autocast(device_type=uav.device.type, enabled=False):
            uav = F.normalize(self.uav_projection(uav.float()), dim=-1)
            satellite = F.normalize(self.satellite_projection(satellite.float()), dim=-1)
            return satellite @ uav.T / self.temperature
