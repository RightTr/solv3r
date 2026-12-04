"""Spatial UAV-to-satellite matching and zero-initialized residual fusion."""
import math

import torch
import torch.nn.functional as F
from torch import nn


class SatelliteMatcher(nn.Module):
    def __init__(self, dim=768, hidden_dim=256):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim))
        self.key = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim))
        self.value = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim))
        self.context_projection = nn.Linear(hidden_dim, dim)
        self.fusion = nn.Linear(2 * dim, dim)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)
        self.scale = math.sqrt(hidden_dim)

    def forward(self, z, satellite):
        shape = z.shape
        q = self.query(z.reshape(-1, shape[-1]))
        k, v = self.key(satellite), self.value(satellite)
        context = F.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None])
        context = self.context_projection(context.reshape(*shape[:-1], -1))
        return z + self.fusion(torch.cat((z, context), dim=-1))
