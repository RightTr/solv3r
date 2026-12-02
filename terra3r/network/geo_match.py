"""Shared implicit cross-view matching block."""
import torch
from torch import nn

from .layers import Attention, Mlp


class MatchingBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, qkv_bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, 4 * dim)

    def forward(self, x):
        delta = self.attn(self.norm1(x))
        return delta + self.mlp(self.norm2(x + delta))


class GeoMatch(nn.Module):
    def __init__(self, dim, hidden_dim=1024, num_heads=8,
                 memory_update=True, geometry_feedback=True, feedback_gate_init=0.):
        super().__init__()
        self.memory_update = memory_update
        self.geometry_feedback = geometry_feedback
        self.feedback_gate_init = feedback_gate_init
        self.geometry_attention = nn.MultiheadAttention(hidden_dim, num_heads, kdim=dim, vdim=dim,
                                                        batch_first=True)
        self.geometry_gate = nn.Parameter(torch.tensor(.01))
        self.block = MatchingBlock(hidden_dim, num_heads)
        self.refinement_gate = nn.Parameter(torch.tensor(.01))
        self.match_norm = nn.LayerNorm(hidden_dim)
        self.satellite_norm = nn.LayerNorm(dim)
        self.read = nn.MultiheadAttention(hidden_dim, num_heads, kdim=dim, vdim=dim, batch_first=True)
        self.read_gate = nn.Parameter(torch.tensor(.01))
        self.memory_query = nn.Linear(dim, hidden_dim)
        self.write = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.memory_projection = nn.Linear(hidden_dim, dim)
        self.memory_gate = nn.Parameter(torch.tensor(.01))
        self.feedback = nn.Linear(hidden_dim, dim)
        self.hidden_adapter = nn.Linear(hidden_dim, 1024)

    def forward(self, match, uav, satellite, memory, capture_spatial=False):
        geometry, _ = self.geometry_attention(self.match_norm(match), uav, uav, need_weights=False)
        conditioned = match + self.geometry_gate * geometry
        refined = conditioned + self.refinement_gate * self.block(conditioned)
        sat = self.satellite_norm(satellite + memory)
        sat_per_view = sat.unsqueeze(0).expand(match.shape[0], -1, -1)
        read_query = self.match_norm(refined)
        context, _ = self.read(read_query, sat_per_view, sat_per_view, need_weights=False)
        match = refined + self.read_gate * context
        if self.memory_update:
            query = self.memory_query(sat).unsqueeze(0)
            tokens = self.match_norm(match).reshape(1, -1, match.shape[-1])
            update, _ = self.write(query, tokens, tokens, need_weights=False)
            memory = memory + self.memory_gate * self.memory_projection(update.squeeze(0))
        if capture_spatial:
            return match, memory, read_query, sat
        return match, memory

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
