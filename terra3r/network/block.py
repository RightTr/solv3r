# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: constant gates, input injection, and one state scale per call.
"""The Solv3R block: one call of the solver on the states of all views."""
from __future__ import annotations

import torch
from torch import nn
from copy import deepcopy

from .layers import Attention, LayerScale, Mlp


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

    def forward(self, x, gates, pos=None):
        h = self.ls1(self.attn(self.norm1(x), pos=pos))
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

    def _rescale(self, y, rms):
        return y * (self.target_rms[3] / rms).to(y.dtype)

    def forward(self, z, x0, pos):
        S, P, C = z.shape
        y = self._frame(z, x0, pos)
        y = self.global_attn(y.reshape(1, S * P, C), self.g_global)
        rms = y.float().pow(2).mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        z = self._rescale(y, rms).reshape(S, P, C)
        return z

class JointSolverBlock(nn.Module):
    """Independent frame attention, UAV global attention, then joint global attention."""

    def __init__(self, block):
        super().__init__()
        self.satellite_frame = deepcopy(block.frame_attn).requires_grad_(True)
        self.satellite_inj = deepcopy(block.inj).requires_grad_(True)
        self.satellite_gates = nn.Parameter(block.g_frame.detach().clone())
        self.joint_global = deepcopy(block.global_attn).requires_grad_(True)
        self.joint_gates = nn.Parameter(block.g_global.detach().clone())
        self.joint_scale = nn.Parameter(torch.tensor(0.01))

    def initialize_from(self, block):
        self.satellite_frame.load_state_dict(block.frame_attn.state_dict())
        self.satellite_inj.load_state_dict(block.inj.state_dict())
        self.joint_global.load_state_dict(block.global_attn.state_dict())
        with torch.no_grad():
            self.satellite_gates.copy_(block.g_frame)
            self.joint_gates.copy_(block.g_global)

    def forward(self, block, z, x0, pos, satellite, satellite0, satellite_pos):
        views, patches, dim = z.shape
        uav = block._frame(z, x0, pos).reshape(1, views * patches, dim)
        sat = self.satellite_frame(satellite + self.satellite_inj(block.inj_norm(satellite0)),
                                   self.satellite_gates, satellite_pos)
        uav = block.global_attn(uav, block.g_global)
        base = torch.cat((uav, sat), dim=1)
        joint = self.joint_global(base, self.joint_gates)
        y = base + self.joint_scale * (joint - base)
        rms = y.float().pow(2).mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        uav, sat = block._rescale(y, rms).split((views * patches, sat.shape[1]), dim=1)
        return uav.reshape(views, patches, dim), sat
