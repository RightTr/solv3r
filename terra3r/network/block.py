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


class QKVDelta(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim, bias=False)
        self.key_value = nn.Linear(dim, 2 * dim, bias=False)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.key_value.weight)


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

    def forward(self, x, gates, pos=None, mask=None):
        h = self.ls1(self.attn(self.norm1(x), pos=pos, mask=mask))
        x = x + gates[0] * h
        x = x + gates[1] * self.ls2(self.mlp(self.norm2(x)))
        return gates[2] * x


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
        return y * (self.target_rms[3] / rms).to(y.dtype)


class SatelliteMatchingBlock(nn.Module):
    """Update the satellite state by reading the current UAV state."""
    def __init__(self, block, qkv_mode='direct', include_satellite_kv=True):
        super().__init__()
        self.satellite_inj = deepcopy(block.inj).requires_grad_(True)
        self.satellite_gates = nn.Parameter(block.g_frame.detach().clone())
        self.satellite_frame = deepcopy(block.frame_attn).requires_grad_(True)
        self.qkv_mode = qkv_mode
        self.include_satellite_kv = include_satellite_kv
        if qkv_mode == 'direct':
            self.qkv = deepcopy(block.global_attn.attn.qkv)
        elif qkv_mode == 'delta':
            self.qkv_delta = QKVDelta(block.inj.in_features)
        else:
            raise ValueError(f'Unknown satellite QKV mode: {qkv_mode}')
        self.prior_encoder = AlignmentPriorEncoder(block.inj.in_features)

    def initialize_from(self, block):
        self.satellite_inj.load_state_dict(block.inj.state_dict())
        self.satellite_frame.load_state_dict(block.frame_attn.state_dict())
        if self.qkv_mode == 'direct':
            self.qkv.load_state_dict(block.global_attn.attn.qkv.state_dict())
        with torch.no_grad():
            self.satellite_gates.copy_(block.g_frame)

    def forward(self, block, z, satellite, satellite0, satellite_pos, satellite_mask=None, modulation=None, attention_stats=None,
                matching=None):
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
        qkv = self.qkv if self.qkv_mode == 'direct' else attn.qkv
        sat_qkv = qkv(sat_norm).reshape(batch, -1, 3, heads, head_dim)
        sat_q = sat_qkv[:, :, 0]
        uav_kv = qkv(uav_norm).reshape(batch, -1, 3, heads, head_dim)[:, :, 1:]
        if self.qkv_mode == 'delta':
            sat_q = sat_q + self.qkv_delta.query(sat_norm).reshape(batch, -1, heads, head_dim)
            uav_kv = uav_kv + self.qkv_delta.key_value(uav_norm).reshape(batch, -1, 2, heads, head_dim)
        kv = torch.cat((uav_kv, sat_qkv[:, :, 1:]), dim=1) if self.include_satellite_kv else uav_kv
        q = attn.q_norm(sat_q.transpose(1, 2))
        k = attn.k_norm(kv[:, :, 0].transpose(1, 2))
        v = kv[:, :, 1].transpose(1, 2)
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
        kv_mask = None
        if self.include_satellite_kv and satellite_mask is not None:
            valid_uav = torch.ones(batch, uav.shape[1], device=sat.device, dtype=torch.bool)
            kv_mask = torch.cat((valid_uav, satellite_mask), dim=1)[:, None, None, :]
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=kv_mask, dropout_p=0.)
        if attention_stats is not None:
            with torch.no_grad():
                if self.include_satellite_kv:
                    indicator = torch.zeros_like(v)
                    indicator[:, :, :uav.shape[1]] = 1
                    mass = F.scaled_dot_product_attention(q.detach(), k.detach(), indicator,
                                                          attn_mask=kv_mask, dropout_p=0.)[..., 0].float()
                else:
                    mass = torch.ones_like(q[..., 0], dtype=torch.float32)
                spatial_mask = (torch.ones_like(mass[:, 0, 1:], dtype=torch.bool)
                                if satellite_mask is None else satellite_mask[:, 1:])
                spatial = mass[:, :, 1:] * spatial_mask[:, None, :]
                attention_stats.append({'view': mass[:, :, 0].mean(),
                                        'spatial': spatial.sum() / (spatial_mask.sum() * heads).clamp_min(1)})
        h = attn.proj(h.transpose(1, 2).reshape(batch, -1, dim))
        sat = sat + block.g_global[0] * global_block.ls1(h)
        sat = sat + block.g_global[1] * global_block.ls2(global_block.mlp(global_block.norm2(sat)))
        sat = block.g_global[2] * sat
        if satellite_mask is None:
            return block._rescale(sat)
        rms = (sat.float().square() * satellite_mask[..., None]).sum((1, 2), keepdim=True)
        rms = (rms / (satellite_mask.sum(1)[:, None, None] * dim)).clamp_min(1e-12).sqrt()
        return sat * (block.target_rms[3] / rms).to(sat.dtype)
