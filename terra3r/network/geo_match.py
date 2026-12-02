"""Shared recurrent coarse matcher, initialized with a GP posterior."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Attention, Mlp


class MatchingBlock(nn.Module):
    # Same parameter layout as one RoMa coarse Transformer block.
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, qkv_bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, 4 * dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GeoMatch(nn.Module):
    def __init__(self, dim, hidden_dim=1024, num_heads=8, coarse_grid=(64, 64),
                 memory_update=True, geometry_feedback=True, feedback_gate_init=0.):
        super().__init__()
        self.coarse_grid = tuple(coarse_grid)
        self.memory_update = memory_update
        self.geometry_feedback = geometry_feedback
        self.feedback_gate_init = feedback_gate_init
        half = hidden_dim // 2
        self.uav_projection = nn.Linear(dim, half)
        self.satellite_projection = nn.Linear(dim, half)
        self.pos_conv = nn.Conv2d(2, half, 1)
        self.adapter = nn.Linear(2 * dim, hidden_dim)
        self.hidden_adapter = nn.Linear(hidden_dim, 1024)
        self.block = MatchingBlock(hidden_dim, num_heads)
        self.head = nn.Linear(hidden_dim, math.prod(self.coarse_grid) + 1)

    def initialize(self, uav, satellite, xy):
        # RoMa cosine kernel GP posterior; one solve per scene, in FP32.
        with torch.autocast(device_type=uav.device.type, enabled=False):
            features = self.uav_projection(uav.float())
            x = F.normalize(features, dim=-1)
            y = F.normalize(self.satellite_projection(satellite.float()), dim=-1)
            kxy = ((x @ y.T - 1) / .2).exp()
            kyy = ((y @ y.T - 1) / .2).exp()
            eye = torch.eye(y.shape[0], device=y.device)
            pos = self.pos_conv((2 * xy.float() - 1).T[None, :, :, None])
            basis = torch.cos(8 * math.pi * pos).squeeze(0).squeeze(-1).T
            gp = kxy @ torch.linalg.solve(kyy + .1 * eye, basis)
            return torch.cat((gp, features), dim=-1)

    def forward(self, match, uav, memory, previous_attention):
        context = previous_attention @ memory.float()
        match = match + self.adapter(torch.cat((uav, context.to(uav.dtype)), dim=-1))
        match = self.block(match.unsqueeze(0)).squeeze(0)
        output = self.head(match)
        return match, output[:, :-1], output[:, -1]

    def load_roma(self, path, block_index=0):
        if str(path).endswith('.safetensors'):
            from safetensors.torch import load_file
            state = load_file(str(path), device='cpu')
        else:
            state = torch.load(path, map_location='cpu', weights_only=True)
        state = state.get('state_dict', state)
        prefix = f'matcher.model.decoder.embedding_decoder.blocks.{block_index}.'
        if not any(key.startswith(prefix) for key in state):
            prefix = f'decoder.embedding_decoder.blocks.{block_index}.'
        weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        self.block.load_state_dict(weights, strict=True)
