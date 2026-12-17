# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: constant gates, input injection, and one state scale per call.
"""The Solv3R block: one call of the solver on the states of all views."""
from __future__ import annotations

import torch
import torch.nn.functional as F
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

    def forward(self, x, gates, pos=None, mask=None, context=None, query=None):
        norm = self.norm1(x)
        if context is None:
            attention = self.attn(norm, pos=pos, mask=mask)
        else:
            query = norm if query is None else self.norm1(query)
            attention = self.attn(query, context=self.norm1(context), mask=mask)
        h = self.ls1(attention)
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
        return self._rescale_with_rms(y, rms)

    def _rescale_with_rms(self, y, rms):
        return y * (self.target_rms[3] / rms).to(y.dtype)

class SatelliteMatchingBlock(nn.Module):
    """Read UAV frame features with a dynamic view query and fixed spatial queries."""
    def __init__(self, block):
        super().__init__()
        self.satellite_inj = deepcopy(block.inj).requires_grad_(True)
        self.satellite_gates = nn.Parameter(block.g_frame.detach().clone())
        self.satellite_frame = deepcopy(block.frame_attn).requires_grad_(True)
        self.satellite_cross = deepcopy(block.global_attn).requires_grad_(True)
        self.uav_cross = deepcopy(block.global_attn).requires_grad_(True)
        self.satellite_cross_gates = nn.Parameter(block.g_global.detach().clone())
        self.uav_cross_gates = nn.Parameter(block.g_global.detach().clone())
        self.satellite_cross_gate = nn.Parameter(torch.tensor(0.1))
        self.uav_cross_gate = nn.Parameter(torch.zeros(()))

    def initialize_from(self, block):
        self.satellite_inj.load_state_dict(block.inj.state_dict())
        self.satellite_frame.load_state_dict(block.frame_attn.state_dict())
        self.satellite_cross.load_state_dict(block.global_attn.state_dict())
        self.uav_cross.load_state_dict(block.global_attn.state_dict())
        with torch.no_grad():
            self.satellite_gates.copy_(block.g_frame)
            self.satellite_cross_gates.copy_(block.g_global)
            self.uav_cross_gates.copy_(block.g_global)

    def forward(self, block, uav_frame, satellite0, satellite_pos, satellite_state=None,
                satellite_mask=None, metrics=None):
        """Update the recurrent satellite state after frame attention."""
        dim = uav_frame.shape[-1]
        batch = satellite0.shape[0]
        uav = uav_frame.reshape(batch, -1, dim)
        attention_mask = satellite_mask[:, None, None, :] if satellite_mask is not None else None
        previous = satellite0 if satellite_state is None else satellite_state
        sat_input = previous + self.satellite_inj(block.inj_norm(satellite0))
        sat = self.satellite_frame(sat_input, self.satellite_gates, satellite_pos, attention_mask)
        # Only the view query follows the current state. DOP queries stay anchored to S0.
        query = torch.cat((sat[:, :1], satellite0[:, 1:]), dim=1)
        crossed = self.satellite_cross(sat, self.satellite_cross_gates, context=uav, query=query)
        update = self.satellite_cross_gate.tanh().to(sat.dtype) * (crossed - sat)
        if metrics is not None:
            valid = satellite_mask[..., None] if satellite_mask is not None else 1
            metrics['sat_cross_update_ratio'] = ((update.float() * valid).norm() /
                                                  (sat.float() * valid).norm().clamp_min(1e-8)).detach()
        sat = sat + update
        if satellite_mask is None:
            sat = block._rescale(sat)
        else:
            rms = (sat.float().square() * satellite_mask[..., None]).sum((1, 2), keepdim=True)
            rms = (rms / (satellite_mask.sum(1)[:, None, None] * dim)).clamp_min(1e-12).sqrt()
            sat = sat * (block.target_rms[3] / rms).to(sat.dtype)
        uav_crossed = self.uav_cross(uav, self.uav_cross_gates, context=sat, mask=attention_mask)
        uav_update = self.uav_cross_gate.tanh().to(uav.dtype) * (uav_crossed - uav)
        if metrics is not None:
            metrics['uav_cross_update_ratio'] = (uav_update.float().norm() / uav.float().norm().clamp_min(1e-8)).detach()
        return sat, (uav + uav_update).reshape_as(uav_frame)
