"""Shared recurrent coarse matcher, initialized with a GP posterior."""
import math

import torch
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
        delta = self.attn(self.norm1(x))
        delta = delta + self.mlp(self.norm2(x + delta))
        return delta


class GeoMatch(nn.Module):
    def __init__(self, dim, hidden_dim=1024, num_heads=8, coarse_grid=(64, 64),
                 memory_update=True, geometry_feedback=True, feedback_gate_init=0.):
        super().__init__()
        self.coarse_grid = tuple(coarse_grid)
        self.memory_update = memory_update
        self.geometry_feedback = geometry_feedback
        self.feedback_gate_init = feedback_gate_init
        self.adapter = nn.Linear(2 * dim, hidden_dim)
        self.hidden_adapter = nn.Linear(hidden_dim, 1024)
        self.block = MatchingBlock(hidden_dim, num_heads)
        self.head = nn.Linear(hidden_dim, math.prod(self.coarse_grid) + 1)
        self.refinement_gate = nn.Parameter(torch.zeros(()))

    def forward(self, match, uav, memory, previous_attention):
        context = previous_attention @ memory.float()
        refinement = self.block(match.unsqueeze(0)).squeeze(0)
        refinement = refinement + self.adapter(torch.cat((uav, context.to(uav.dtype)), dim=-1))
        match = match + self.refinement_gate * refinement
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
        head_prefix = 'matcher.model.decoder.embedding_decoder.to_out.'
        if not any(key.startswith(head_prefix) for key in state):
            head_prefix = 'decoder.embedding_decoder.to_out.'
        head = {k[len(head_prefix):]: v for k, v in state.items() if k.startswith(head_prefix)}
        self.head.load_state_dict(head, strict=True)
