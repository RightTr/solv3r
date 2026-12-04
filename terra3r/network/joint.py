"""Shared residual joint attention and an independent correspondence readout."""
import math

import torch
from torch import nn

from .layers import Block


class SatelliteJointOperator(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_ratio=4.0):
        super().__init__()
        self.s0_norm = nn.LayerNorm(dim)
        self.s0_inj = nn.Linear(dim, dim)
        self.z_norm = nn.LayerNorm(dim)
        self.s_norm = nn.LayerNorm(dim)
        self.modality_z = nn.Parameter(torch.zeros(1, 1, dim))
        self.modality_s = nn.Parameter(torch.zeros(1, 1, dim))
        self.joint = Block(dim, num_heads, mlp_ratio=mlp_ratio, qk_norm=True)
        self.gate_z = nn.Parameter(torch.tensor(.01))
        self.gate_s = nn.Parameter(torch.tensor(.01))

    def forward(self, z, s, s0, align_token):
        shape = z.shape
        uav = self.z_norm(z.reshape(1, -1, shape[-1])) + self.modality_z
        sat = self.s_norm(s + self.s0_inj(self.s0_norm(s0))).unsqueeze(0) + self.modality_s
        align = self.s_norm(align_token).unsqueeze(0) + self.modality_s
        tokens = torch.cat((uav, sat, align), dim=1)
        delta = self.joint(tokens) - tokens
        dz, ds, da = delta.split((uav.shape[1], sat.shape[1], 1), dim=1)
        return (z + self.gate_z * dz.reshape(shape), s + self.gate_s * ds.squeeze(0),
                align_token + self.gate_s * da.squeeze(0))


class CorrespondenceHead(nn.Module):
    def __init__(self, dim=768, hidden_dim=256):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim))
        self.key = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim))
        self.scale = math.sqrt(hidden_dim)

    def forward(self, uav, satellite):
        return self.query(uav).float() @ self.key(satellite).float().transpose(-1, -2) / self.scale
