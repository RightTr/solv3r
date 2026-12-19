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

    def forward(self, x, gates=None, pos=None, mask=None, context=None, query=None):
        """Apply the native gated block, or a direct LayerScale residual for cross-modal use."""
        norm = self.norm1(x)
        if context is None:
            attention = self.attn(norm, pos=pos, mask=mask)
        else:
            query = norm if query is None else self.norm1(query)
            attention = self.attn(query, context=self.norm1(context), mask=mask)
        h = self.ls1(attention)
        if gates is None:
            # Cross-View Splatter uses ordinary residual updates, moderated by
            # the block's channel-wise LayerScale, rather than an external gate.
            x = x + h
            return x + self.ls2(self.mlp(self.norm2(x)))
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

    def _rescale(self, y):
        rms = y.float().pow(2).mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        return self._rescale_with_rms(y, rms)

    def _rescale_with_rms(self, y, rms):
        return y * (self.target_rms[3] / rms).to(y.dtype)

class SatelliteCrossBlock(nn.Module):
    """Update satellite from UAV features, then write satellite context to UAV."""
    def __init__(self, block, tile_side=0):
        super().__init__()
        self.tile_length = tile_side ** 2 + 1 if tile_side else 0
        if tile_side:
            self.satellite_global = deepcopy(block.global_attn).requires_grad_(True)
            self.satellite_global.attn.rope = deepcopy(block.frame_attn.attn.rope)
            self.satellite_global.attn.rope.sparse = True
            self.global_gates = nn.Parameter(block.g_global.detach().clone())
        self.satellite_inj = deepcopy(block.inj).requires_grad_(True)
        self.satellite_gates = nn.Parameter(block.g_frame.detach().clone())
        self.satellite_frame = deepcopy(block.frame_attn).requires_grad_(True)
        self.satellite_cross = deepcopy(block.global_attn).requires_grad_(True)
        self.uav_cross = deepcopy(block.global_attn).requires_grad_(True)
        self.uav_proj = nn.Linear(block.inj.out_features, block.inj.out_features)
        nn.init.zeros_(self.uav_proj.weight)
        nn.init.zeros_(self.uav_proj.bias)

    def initialize_from(self, block):
        self.satellite_inj.load_state_dict(block.inj.state_dict())
        self.satellite_frame.load_state_dict(block.frame_attn.state_dict())
        self.satellite_cross.load_state_dict(block.global_attn.state_dict())
        self.uav_cross.load_state_dict(block.global_attn.state_dict())
        with torch.no_grad():
            self.satellite_gates.copy_(block.g_frame)
            if self.tile_length:
                self.satellite_global.load_state_dict(block.global_attn.state_dict())
                self.global_gates.copy_(block.g_global)

    def forward(self, block, uav_frame, sat_input, satellite_pos, satellite_mask=None, metrics=None):
        """Update the recurrent satellite state after frame attention."""
        dim = uav_frame.shape[-1]
        batch = sat_input.shape[0]
        uav = uav_frame.reshape(batch, -1, dim)
        attention_mask = satellite_mask[:, None, None, :] if satellite_mask is not None else None
        if self.tile_length:
            local = sat_input.reshape(-1, self.tile_length, dim)
            pos = satellite_pos.reshape(-1, self.tile_length, 2)
            mask = satellite_mask.reshape(-1, 1, 1, self.tile_length)
            # Restore the tile-local RoPE origin for the independent frame calls.
            sat = self.satellite_frame(local, self.satellite_gates, pos - pos[:, :1], mask).reshape_as(sat_input)
        else:
            sat = self.satellite_frame(sat_input, self.satellite_gates, satellite_pos, attention_mask)
        # As in Cross-View Splatter, the complete current satellite state is
        # the cross-attention query; there is no fixed/dynamic hybrid query.
        crossed = self.satellite_cross(sat, context=uav)
        if metrics is not None:
            update = crossed - sat
            valid = satellite_mask[..., None] if satellite_mask is not None else 1
            metrics['sat_cross_update_ratio'] = ((update.float() * valid).norm() /
                                                  (sat.float() * valid).norm().clamp_min(1e-8)).detach()
        sat = crossed
        # Write the satellite state updated from UAV features back into UAV.
        uav_crossed = self.uav_cross(uav, context=sat, mask=attention_mask)
        # Start with no map feedback into the frozen geometry solver.
        uav_update = self.uav_proj(uav_crossed - uav)
        if metrics is not None:
            metrics['uav_cross_update_ratio'] = (uav_update.float().norm() / uav.float().norm().clamp_min(1e-8)).detach()
        uav = uav + uav_update
        if self.tile_length:
            sat = self.satellite_global(sat, self.global_gates, satellite_pos, attention_mask)
        if satellite_mask is None:
            sat = block._rescale(sat)
        else:
            rms = (sat.float().square() * satellite_mask[..., None]).sum((1, 2), keepdim=True)
            rms = (rms / (satellite_mask.sum(1)[:, None, None] * dim)).clamp_min(1e-12).sqrt()
            sat = sat * (block.target_rms[3] / rms).to(sat.dtype)
        return sat, uav.reshape_as(uav_frame)
