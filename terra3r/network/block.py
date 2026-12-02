# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: the step-conditioned depth scaling of DVLT's looped block is replaced by constant gates, an input
# injection and one state scale per call; adds the key / value cache of held views.
"""The Solv3R block: one call of the solver on the states of all views."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Attention, LayerScale, Mlp
from .geo_match import GeoMatch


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

    def forward(self, x, gates, pos=None, attn_fn=None):
        h = self.ls1(attn_fn(self.norm1(x)) if attn_fn is not None else self.attn(self.norm1(x), pos=pos))
        x = x + gates[0] * h
        x = x + gates[1] * self.ls2(self.mlp(self.norm2(x)))
        return gates[2] * x


def _attn_kv(attn, x):
    """Keys and values (1, heads, N, D) of the global attention for tokens x (1, N, C)."""
    B, N, C = x.shape
    qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
    _, k, v = qkv.unbind(0)
    return attn.k_norm(k).to(v.dtype), v


def _attn_with_cache(attn, x, k_cache, v_cache):
    """Global attention of tokens x (1, n, C) over cached keys / values plus their own."""
    B, n, C = x.shape
    qkv = attn.qkv(x).reshape(B, n, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    keys = torch.cat([k_cache, k.to(v.dtype)], 2)
    values = torch.cat([v_cache, v], 2)
    o = F.scaled_dot_product_attention(q.to(v.dtype), keys, values)
    return attn.proj(o.transpose(1, 2).reshape(B, n, C))


class SolverBlock(nn.Module):
    """z (S, P, C) states, x0 (S, P, C) encodings, pos (S, P, 2) RoPE positions -> the states after one call.

    The encodings are injected at every call, frame attention runs within each view (with RoPE) and global attention
    across all views, and the result is rescaled to a fixed RMS. There is no step index.
    """

    def __init__(self, dim=768, num_heads=12, mlp_ratio=4.0, rope=None,
                 uav_grid=(8, 8), enable_grm=False, grm=None):
        super().__init__()
        self.frame_attn = GatedAttentionBlock(dim, num_heads, mlp_ratio, rope=rope)
        self.global_attn = GatedAttentionBlock(dim, num_heads, mlp_ratio)
        self.g_frame = nn.Parameter(torch.zeros(3, dim))
        self.g_global = nn.Parameter(torch.zeros(3, dim))
        self.inj_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.inj = nn.Linear(dim, dim)
        self.register_buffer("target_rms", torch.ones(4))
        self.requires_grad_(False)
        self.geo_heads = num_heads
        self.geo_head_dim = dim // num_heads
        self.geo_uav_grid = tuple(uav_grid)
        self.geo_uav_norm = nn.LayerNorm(dim)
        self.geo_satellite_norm = nn.LayerNorm(dim)
        self.geo_query = nn.Linear(dim, dim)
        self.geo_key = nn.Linear(dim, dim)
        self.geo_value = nn.Linear(dim, dim)
        self.geo_write_value = nn.Linear(dim, dim)
        self.geo_memory_gate = nn.Linear(2 * dim, dim)
        nn.init.constant_(self.geo_memory_gate.bias, -4.)
        self.geo_feedback = nn.Linear(dim, dim)
        self.geo_feedback_gate = nn.Parameter(torch.tensor(1e-3))
        self.enable_grm = enable_grm
        if enable_grm:
            self.grm = GeoMatch(dim, **(grm or {}))
            nn.init.constant_(self.geo_feedback_gate, self.grm.feedback_gate_init)

    def _frame(self, z, x0, pos):
        return self.frame_attn(z + self.inj(self.inj_norm(x0)), self.g_frame, pos)

    def _rescale(self, y, rms):
        return y * (self.target_rms[3] / rms).to(y.dtype)

    def forward(self, z, x0, pos, sat_state, patch_grid, patch_start_idx):
        S, P, C = z.shape
        y = self._frame(z, x0, pos)
        y = self.global_attn(y.reshape(1, S * P, C), self.g_global)
        rms = y.float().pow(2).mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
        z = self._rescale(y, rms).reshape(S, P, C)
        if self.enable_grm:
            return self.grm_step(z, sat_state, patch_grid, patch_start_idx)
        return self.satellite_step(z, sat_state, patch_grid, patch_start_idx)

    def pool_uav(self, z, patch_grid, patch_start_idx):
        views, _, channels = z.shape
        patches = z[:, patch_start_idx:].transpose(1, 2).reshape(views, channels, *patch_grid)
        return F.adaptive_avg_pool2d(patches, self.geo_uav_grid).flatten(2).transpose(1, 2).reshape(-1, channels)

    def initialize_match(self, z, sat_state, patch_grid, patch_start_idx):
        uav = self.pool_uav(z, patch_grid, patch_start_idx)
        match = self.grm.initialize(uav, sat_state['static'], sat_state['xy'])
        attention = match.new_full((1, match.shape[0], sat_state['memory'].shape[0]),
                                   1 / sat_state['memory'].shape[0])
        return {**sat_state, 'match_hidden': match, 'attention': attention,
                'coarse_grid': self.grm.coarse_grid}

    def grm_step(self, z, sat_state, patch_grid, patch_start_idx):
        views, _, channels = z.shape
        uav = self.geo_uav_norm(self.pool_uav(z, patch_grid, patch_start_idx))
        memory = sat_state['memory']
        previous = sat_state.get('attention')
        if previous is None:
            previous = uav.new_full((uav.shape[0], memory.shape[0]), 1 / memory.shape[0])
        else:
            previous = previous.mean(0)
        match, logits, certainty = self.grm(sat_state['match_hidden'], uav, memory, previous)
        # Resize a probability density from the classifier grid onto satellite tokens.
        sat_grid = sat_state['grid_size']
        scores = logits.reshape(-1, 1, *self.grm.coarse_grid)
        scores = F.interpolate(scores, size=sat_grid, mode='bilinear', align_corners=False).flatten(1)
        weights = scores.float().softmax(-1)
        confidence = certainty.float().sigmoid()
        write_weights = weights * confidence[:, None]
        values = self.geo_write_value(uav)
        update = (write_weights.T @ values.float()) / write_weights.sum(0)[:, None].clamp_min(1e-6)
        update = update.to(memory.dtype)
        gate = torch.sigmoid(self.geo_memory_gate(torch.cat((memory, update), dim=-1)))
        if self.grm.memory_update:
            memory = memory + gate * update
        satellite = self.geo_satellite_norm(sat_state['static'] + memory)
        evidence = weights.to(satellite.dtype) @ self.geo_value(satellite)
        feedback = self.geo_feedback(evidence).reshape(views, *self.geo_uav_grid, channels).permute(0, 3, 1, 2)
        feedback = F.interpolate(feedback, size=patch_grid, mode='bilinear', align_corners=False)
        feedback = feedback.flatten(2).transpose(1, 2)
        if self.grm.geometry_feedback:
            z = torch.cat((z[:, :patch_start_idx], z[:, patch_start_idx:] + self.geo_feedback_gate * feedback), 1)
        return z, {**sat_state, 'memory': memory, 'attention': weights.unsqueeze(0),
                   'match_hidden': match, 'match_logits': logits, 'match_certainty': certainty}

    def cache(self, z, x0, pos):
        """Global-attention keys / values of held views and their contribution to the state scale."""
        S, P, C = z.shape
        y = self._frame(z, x0, pos).reshape(1, S * P, C)
        k, v = _attn_kv(self.global_attn.attn, self.global_attn.norm1(y))
        sum_sq = self.global_attn(y, self.g_global).float().pow(2).sum()
        return dict(k=k, v=v, sum_sq=sum_sq, numel=z.numel())

    def forward_cached(self, z, x0, pos, cache):
        """One call for the views z, attending to themselves and to the cached held views."""
        S, P, C = z.shape
        y = self._frame(z, x0, pos).reshape(1, S * P, C)
        attn = self.global_attn.attn
        y = self.global_attn(y, self.g_global,
                             attn_fn=lambda x: _attn_with_cache(attn, x, cache["k"], cache["v"])).reshape(S, P, C)
        sum_sq = cache["sum_sq"] + y.float().pow(2).sum()
        return self._rescale(y, (sum_sq / (cache["numel"] + y.numel())).clamp_min(1e-12).sqrt())


    def satellite_step(self, z, sat_state, patch_grid, patch_start_idx):
        views, _, channels = z.shape
        height, width = patch_grid
        patches = z[:, patch_start_idx:].transpose(1, 2).reshape(views, channels, height, width)
        pooled = F.adaptive_avg_pool2d(patches, self.geo_uav_grid)
        pooled = pooled.flatten(2).transpose(1, 2).reshape(-1, channels)
        uav = self.geo_uav_norm(pooled)
        memory = sat_state["memory"]
        satellite = self.geo_satellite_norm(sat_state["static"] + memory)
        q = self.geo_query(uav).reshape(-1, self.geo_heads, self.geo_head_dim).transpose(0, 1)
        k = self.geo_key(satellite).reshape(-1, self.geo_heads, self.geo_head_dim).transpose(0, 1)
        v = self.geo_value(satellite).reshape(-1, self.geo_heads, self.geo_head_dim).transpose(0, 1)
        attention = (q.float() @ k.float().transpose(-1, -2) / self.geo_head_dim ** .5).softmax(dim=-1)
        evidence = (attention.to(v.dtype) @ v).transpose(0, 1).reshape(-1, self.geo_heads * self.geo_head_dim)
        weights = attention.mean(dim=0)
        uav_values = self.geo_write_value(uav)
        update = (weights.transpose(0, 1) @ uav_values.float()) / weights.sum(dim=0)[:, None].clamp_min(1e-6)
        update = update.to(memory.dtype)
        gate = torch.sigmoid(self.geo_memory_gate(torch.cat((memory, update), dim=-1)))
        next_memory = memory + gate * update
        feedback = self.geo_feedback(evidence).reshape(views, *self.geo_uav_grid, channels).permute(0, 3, 1, 2)
        feedback = F.interpolate(feedback, size=(height, width), mode="bilinear", align_corners=False)
        feedback = feedback.flatten(2).transpose(1, 2)
        z = torch.cat((z[:, :patch_start_idx], z[:, patch_start_idx:] + self.geo_feedback_gate * feedback), dim=1)
        next_state = {**sat_state, "memory": next_memory, "attention": attention}
        return z, next_state
