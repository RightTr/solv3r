# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: constant gates, input injection, and one state scale per call.
"""The Solv3R block: one call of the solver on the states of all views."""
from __future__ import annotations

import torch
from torch import nn
from copy import deepcopy

from .layers import Attention, LayerScale, Mlp
from .cross_attention import CrossAttentionBlock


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

    def _rescale(self, y):
        rms = y.float().pow(2).mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        return y * (self.target_rms[3] / rms).to(y.dtype)


class BiCrossSolverBlock(nn.Module):
    """Parallel UAV/satellite reads and a separate alignment evidence path."""

    def __init__(self, block, dim, num_heads, bounded_update=0.02, train_uav_scale=True):
        super().__init__()
        if bounded_update is not None and bounded_update <= 0:
            raise ValueError("bounded_update must be positive or None")
        self.bounded_update = bounded_update
        self.satellite_frame = deepcopy(block.frame_attn).requires_grad_(True)
        self.satellite_inj = deepcopy(block.inj).requires_grad_(True)
        self.satellite_gates = nn.Parameter(block.g_frame.detach().clone())
        self.uav_from_satellite = CrossAttentionBlock(dim, num_heads)
        self.phi_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.phi_modulation = nn.Sequential(nn.Linear(8, dim), nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.phi_modulation[-1].weight)
        nn.init.zeros_(self.phi_modulation[-1].bias)
        self.satellite_from_uav = CrossAttentionBlock(dim, num_heads)
        self.alignment_from_scene = CrossAttentionBlock(dim, num_heads)
        self.uav_scale = nn.Parameter(torch.tensor(0.001), requires_grad=train_uav_scale)
        self.satellite_scale = nn.Parameter(torch.tensor(0.01))
        self.alignment_scale = nn.Parameter(torch.tensor(1.0))
        self.beta_uav = nn.Parameter(torch.tensor(0.1))

    def initialize_from(self, block):
        self.satellite_frame.load_state_dict(block.frame_attn.state_dict())
        self.satellite_inj.load_state_dict(block.inj.state_dict())
        with torch.no_grad():
            self.satellite_gates.copy_(block.g_frame)

    def bound_feedback(self, state, feedback):
        if self.bounded_update is None:
            return feedback
        state_rms = state.float().square().mean((1, 2), keepdim=True).clamp_min(1e-24).sqrt()
        update_rms = feedback.float().square().mean((1, 2), keepdim=True).clamp_min(1e-24).sqrt()
        factor = (self.bounded_update * state_rms / update_rms).clamp(max=1)
        return feedback * factor.to(feedback.dtype)

    def forward(self, block, z, x0, pos, satellite, satellite0, satellite_pos, alignment,
                feedback_weight=1.0, return_feedback=False, phi=None):
        views, patches, dim = z.shape
        uav = block._frame(z, x0, pos).reshape(1, views * patches, dim)
        uav = block.global_attn(uav, block.g_global)
        sat = self.satellite_frame(satellite + self.satellite_inj(block.inj_norm(satellite0)),
                                   self.satellite_gates, satellite_pos)
        # Both directions see the same pre-feedback states.
        if phi is None:
            raise ValueError("phi is required for the conditioned UAV query")
        gamma, beta = self.phi_modulation(phi.to(dtype=self.phi_modulation[0].weight.dtype)).chunk(2, dim=-1)
        conditioned_uav = uav + gamma * self.phi_norm(uav) + beta
        uav_update = self.uav_from_satellite(conditioned_uav, sat)
        sat_update = self.satellite_from_uav(sat, uav)
        evidence = uav + self.beta_uav * uav_update
        alignment = alignment + self.alignment_scale * self.alignment_from_scene(alignment, evidence)
        uav_feedback = self.bound_feedback(uav, feedback_weight * self.uav_scale * uav_update)
        sat_feedback = self.bound_feedback(sat, feedback_weight * self.satellite_scale * sat_update)
        if return_feedback:
            def strengths(state, feedback):
                state_rms = state.detach().float().square().mean().sqrt()
                feedback_rms = feedback.detach().float().square().mean().sqrt()
                return feedback_rms, feedback_rms / state_rms.clamp_min(1e-12)
            uav_rms, uav_ratio = strengths(uav, uav_feedback)
            sat_rms, sat_ratio = strengths(sat, sat_feedback)
            diagnostics = {'uav_rms': uav_rms, 'uav_ratio': uav_ratio,
                           'satellite_rms': sat_rms, 'satellite_ratio': sat_ratio}
        uav = block._rescale(uav + uav_feedback)
        sat = block._rescale(sat + sat_feedback)
        result = (uav.reshape(views, patches, dim), sat, alignment)
        return (*result, diagnostics) if return_feedback else result
