# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: constant gates, input injection, and one state scale per call.
"""The Solv3R block: one call of the solver on the states of all views."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .layers import Attention, LayerScale, Mlp


class AlignmentPriorEncoder(nn.Module):
    def __init__(self, dim, hidden=256):
        super().__init__()
        self.prior_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, previous_view):
        return self.modulation(self.prior_proj(previous_view.float())).chunk(2, dim=-1)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if not any(key.startswith(prefix) for key in state_dict):
            for key, value in self.state_dict().items():
                state_dict[prefix + key] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class GatedAttentionBlock(nn.Module):
    """Pre-norm attention + MLP with constant gates (3, C): attention residual, MLP residual, output carry."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, init_values=0.01, rope=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qk_norm=True, rope=rope)
        self.ls1 = LayerScale(dim, init_values)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim, init_values)

    def forward(self, x, gates, pos=None, mask=None, attn_fn=None):
        norm = self.norm1(x)
        h = self.ls1(self.attn(norm, pos=pos, mask=mask) if attn_fn is None else attn_fn(norm))
        x = x + gates[0] * h
        x = x + gates[1] * self.ls2(self.mlp(self.norm2(x)))
        return gates[2] * x


def _attn_kv(projection, k_norm, x, heads):
    batch, count, dim = x.shape
    qkv = projection(x).reshape(batch, count, 3, heads, dim // heads).permute(2, 0, 3, 1, 4)
    return k_norm(qkv[1]).to(qkv[2].dtype), qkv[2]


def _attn_with_cache(attn, x, k_cache, v_cache):
    batch, count, dim = x.shape
    qkv = attn.qkv(x).reshape(batch, count, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    keys = torch.cat((k_cache, attn.k_norm(k).to(v.dtype)), dim=2)
    values = torch.cat((v_cache, v), dim=2)
    out = F.scaled_dot_product_attention(attn.q_norm(q).to(v.dtype), keys, values)
    return attn.proj(out.transpose(1, 2).reshape(batch, count, dim))


class UAVSatelliteInjection(nn.Module):
    """Gated spatial UAV update from the current satellite spatial tokens."""
    def __init__(self, dim, heads=12):
        super().__init__()
        hidden = dim
        self.heads = heads
        self.query_norm = nn.LayerNorm(dim)
        self.satellite_norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, hidden)
        self.key_value = nn.Linear(dim, 2 * hidden)
        self.projection = nn.Linear(hidden, dim)
        self.output_norm = nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.zeros(()))

    def initial_state(self, global_state):
        """Initialize from Global QKV without sharing parameters."""
        state = self.state_dict()
        dim, hidden = self.query.in_features, self.query.out_features
        for field in ('weight', 'bias'):
            norm = global_state[f'norm1.{field}']
            state[f'query_norm.{field}'] = norm
            state[f'satellite_norm.{field}'] = norm
            qkv = global_state[f'attn.qkv.{field}']
            state[f'query.{field}'] = qkv[:hidden]
            state[f'key_value.{field}'] = torch.cat((qkv[dim:dim + hidden], qkv[2 * dim:2 * dim + hidden]))
        state['projection.weight'] = global_state['attn.proj.weight'][:, :hidden]
        state['projection.bias'] = global_state['attn.proj.bias']
        return state

    def initialize_from(self, global_block):
        self.load_state_dict(self.initial_state(global_block.state_dict()))

    def forward(self, z, satellite, patch_start, satellite_mask=None):
        batch, views, patches, dim = z.shape
        spatial = z[:, :, patch_start:]
        q = self.query(self.query_norm(spatial)).reshape(batch, -1, self.heads, self.query.out_features // self.heads)
        kv = self.key_value(self.satellite_norm(satellite[:, 1:]))
        kv = kv.reshape(batch, -1, 2, self.heads, self.query.out_features // self.heads)
        q = q.transpose(1, 2)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        mask = satellite_mask[:, None, None, 1:] if satellite_mask is not None else None
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.)
        h = h.transpose(1, 2).reshape(batch, views, patches - patch_start, -1)
        delta = self.output_norm(self.projection(h))
        updated = spatial + self.gate.tanh().to(spatial.dtype) * delta
        return torch.cat((z[:, :, :patch_start], updated), dim=2)

class SolverBlock(nn.Module):
    """z (S, P, C) states, x0 (S, P, C) encodings, pos (S, P, 2) RoPE positions -> the states after one call.

    The encodings are injected at every call, frame attention runs within each view (with RoPE) and global attention
    across all views, and the result is rescaled to a fixed RMS. There is no step index.
    """

    def __init__(self, dim=768, num_heads=12, mlp_ratio=4.0, rope=None):
        super().__init__()
        self.frame_attn = GatedAttentionBlock(dim, num_heads, mlp_ratio, rope=rope)
        self.global_attn = GatedAttentionBlock(dim, num_heads, mlp_ratio)
        self.g_frame = nn.Parameter(torch.zeros(3, dim))
        self.g_global = nn.Parameter(torch.zeros(3, dim))
        self.inj_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.inj = nn.Linear(dim, dim)
        self.register_buffer("target_rms", torch.ones(4))
        self.requires_grad_(False)

    def _frame(self, z, x0, pos):
        return self.frame_attn(z + self.inj(self.inj_norm(x0)), self.g_frame, pos)

    def _rescale(self, y):
        rms = y.float().pow(2).mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        return self._rescale_with_rms(y, rms)

    def _rescale_with_rms(self, y, rms):
        return y * (self.target_rms[3] / rms).to(y.dtype)

    def cache(self, z, x0, pos):
        views, patches, dim = z.shape
        frame = self._frame(z, x0, pos).reshape(1, views * patches, dim)
        attention = self.global_attn.attn
        k, v = _attn_kv(attention.qkv, attention.k_norm, self.global_attn.norm1(frame), attention.num_heads)
        sum_sq = self.global_attn(frame, self.g_global).float().square().sum()
        return {'k': k, 'v': v, 'sum_sq': sum_sq, 'numel': z.numel(), 'frame': frame.reshape(views, patches, dim)}

    def forward_cached(self, z, x0, pos, cache):
        views, patches, dim = z.shape
        frame = self._frame(z, x0, pos)
        attention = self.global_attn.attn
        y = self.global_attn(frame.reshape(1, views * patches, dim), self.g_global,
                             attn_fn=lambda x: _attn_with_cache(attention, x, cache['k'], cache['v']))
        y = y.reshape(views, patches, dim)
        rms = ((cache['sum_sq'] + y.float().square().sum()) / (cache['numel'] + y.numel())).clamp_min(1e-12).sqrt()
        return self._rescale_with_rms(y, rms), frame


class SatelliteMatchingBlock(nn.Module):
    """Update the satellite state by reading the current UAV state."""
    def __init__(self, block):
        super().__init__()
        self.satellite_inj = deepcopy(block.inj).requires_grad_(True)
        self.satellite_gates = nn.Parameter(block.g_frame.detach().clone())
        self.satellite_frame = deepcopy(block.frame_attn).requires_grad_(True)
        self.qkv = deepcopy(block.global_attn.attn.qkv)
        self.cross_projection = deepcopy(block.global_attn.attn.proj)
        self.cross_mlp = deepcopy(block.global_attn.mlp)
        self.cross_gates = nn.Parameter(block.g_global.detach().clone())
        self.prior_encoder = AlignmentPriorEncoder(block.inj.in_features)

    def initialize_from(self, block):
        self.satellite_inj.load_state_dict(block.inj.state_dict())
        self.satellite_frame.load_state_dict(block.frame_attn.state_dict())
        self.qkv.load_state_dict(block.global_attn.attn.qkv.state_dict())
        self.cross_projection.load_state_dict(block.global_attn.attn.proj.state_dict())
        self.cross_mlp.load_state_dict(block.global_attn.mlp.state_dict())
        with torch.no_grad():
            self.satellite_gates.copy_(block.g_frame)
            self.cross_gates.copy_(block.g_global)

    def cache(self, block, frame):
        dim = frame.shape[-1]
        norm = block.global_attn.norm1(frame.reshape(1, -1, dim))
        attn = block.global_attn.attn
        k, v = _attn_kv(self.qkv, attn.k_norm, norm, attn.num_heads)
        return {'k': k, 'v': v}

    def forward(self, block, z, satellite, satellite0, satellite_pos, satellite_mask=None, modulation=None,
                matching=None, held_kv=None):
        dim = z.shape[-1]
        batch = satellite.shape[0]
        uav = z.reshape(batch, -1, dim)
        attention_mask = satellite_mask[:, None, None, :] if satellite_mask is not None else None
        sat_input = satellite + self.satellite_inj(block.inj_norm(satellite0))
        if modulation is not None:
            scale, shift = modulation
            view = sat_input[:, :1] * (1 + scale[:, None].to(sat_input.dtype)) + shift[:, None].to(sat_input.dtype)
            sat_input = torch.cat((view, sat_input[:, 1:]), dim=1)
        sat = self.satellite_frame(sat_input, self.satellite_gates, satellite_pos, attention_mask)
        global_block = block.global_attn
        attn = global_block.attn
        heads, head_dim = attn.num_heads, attn.head_dim
        sat_norm = global_block.norm1(sat)
        uav_norm = global_block.norm1(uav)
        sat_qkv = self.qkv(sat_norm).reshape(batch, -1, 3, heads, head_dim)
        sat_q = sat_qkv[:, :, 0]
        uav_kv = self.qkv(uav_norm).reshape(batch, -1, 3, heads, head_dim)[:, :, 1:]
        q = attn.q_norm(sat_q.transpose(1, 2))
        k = attn.k_norm(uav_kv[:, :, 0].transpose(1, 2))
        v = uav_kv[:, :, 1].transpose(1, 2)
        if held_kv is not None:
            k = torch.cat((held_kv['k'], k.to(v.dtype)), dim=2)
            v = torch.cat((held_kv['v'], v), dim=2)
        if matching is not None:
            for i, item in enumerate(matching):
                labels = item['labels']
                if labels is None:
                    continue
                count = item['heads']
                if not 1 <= count <= heads:
                    raise ValueError(f'matching_heads must be between 1 and {heads}')
                indices = labels['sat_indices'][:128]
                item['q_sat'] = q[i, :count][:, indices + 1]
                item['k_uav'] = k[i, :count][:, labels['uav_indices']]
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
        h = self.cross_projection(h.transpose(1, 2).reshape(batch, -1, dim))
        sat = sat + self.cross_gates[0] * global_block.ls1(h)
        sat = sat + self.cross_gates[1] * global_block.ls2(self.cross_mlp(global_block.norm2(sat)))
        sat = self.cross_gates[2] * sat
        if satellite_mask is None:
            return block._rescale(sat)
        rms = (sat.float().square() * satellite_mask[..., None]).sum((1, 2), keepdim=True)
        rms = (rms / (satellite_mask.sum(1)[:, None, None] * dim)).clamp_min(1e-12).sqrt()
        return sat * (block.target_rms[3] / rms).to(sat.dtype)
