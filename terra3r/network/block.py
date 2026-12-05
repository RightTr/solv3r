# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: constant gates, input injection, and one state scale per call.
"""The Solv3R block: one call of the solver on the states of all views."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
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

    def forward(self, x, gates, pos=None, uav_tokens=None, mask_sat_view=False, matching=None, uav_sat_bias=None, attention_stats=None):
        h = self.ls1(self.attn(self.norm1(x), pos=pos, uav_tokens=uav_tokens,
                              mask_sat_view=mask_sat_view, matching=matching,
                              uav_sat_bias=uav_sat_bias, attention_stats=attention_stats))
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


class JointSolverBlock(nn.Module):
    """Satellite frame followed by the original shared global attention."""
    def __init__(self, block):
        super().__init__()
        self.satellite_frame = deepcopy(block.frame_attn).requires_grad_(True)
        self.satellite_inj = deepcopy(block.inj).requires_grad_(True)
        self.satellite_gates = nn.Parameter(block.g_frame.detach().clone())

    def initialize_from(self, block):
        self.satellite_frame.load_state_dict(block.frame_attn.state_dict())
        self.satellite_inj.load_state_dict(block.inj.state_dict())
        with torch.no_grad():
            self.satellite_gates.copy_(block.g_frame)

    def forward(self, block, z, x0, pos, satellite, satellite0, satellite_pos,
                allow_uav_to_sat=False, return_attention=False, mask_sat_view=True, matching=None, uav_sat_bias=-2., attention_stats=None):
        views, patches, dim = z.shape
        uav = block._frame(z, x0, pos).reshape(1, views * patches, dim)
        sat = self.satellite_frame(satellite + self.satellite_inj(block.inj_norm(satellite0)),
                                   self.satellite_gates, satellite_pos)
        # Camera/view tokens from the final frame and global attention feed SAH.
        frame_tokens = torch.cat((uav.reshape(views, patches, dim)[:, 0], sat[0, :1]), dim=0)
        joint = torch.cat((uav, sat), dim=1)
        if return_attention:
            if mask_sat_view:
                uav_fraction = joint.new_zeros(())
            else:
                # Read only the satellite view query; avoid an NxN attention map.
                with torch.no_grad():
                    attn = block.global_attn.attn
                    normalized = block.global_attn.norm1(joint)
                    n = views * patches
                    query = F.linear(normalized[:, n:n + 1], attn.qkv.weight[:dim],
                                     attn.qkv.bias[:dim] if attn.qkv.bias is not None else None)
                    keys = F.linear(normalized, attn.qkv.weight[dim:2 * dim],
                                    attn.qkv.bias[dim:2 * dim] if attn.qkv.bias is not None else None)
                    query = attn.q_norm(query.reshape(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2))
                    keys = attn.k_norm(keys.reshape(1, -1, attn.num_heads, attn.head_dim).transpose(1, 2))
                    weights = (query.float() @ keys.float().transpose(-2, -1) / attn.head_dim ** .5).softmax(-1)
                    uav_fraction = weights[..., :n].sum(-1).mean()
        if matching is not None:
            matching['uav_count'] = views * patches
        joint = block.global_attn(joint, block.g_global,
                                  uav_tokens=views * patches, mask_sat_view=mask_sat_view, matching=matching,
                                  uav_sat_bias=uav_sat_bias if allow_uav_to_sat else None,
                                  attention_stats=attention_stats)
        uav, sat = joint.split((views * patches, sat.shape[1]), dim=1)
        global_tokens = torch.cat((uav.reshape(views, patches, dim)[:, 0], sat[0, :1]), dim=0)
        head_tokens = torch.cat((frame_tokens, global_tokens), dim=-1)
        result = (block._rescale(uav).reshape(views, patches, dim), block._rescale(sat), head_tokens)
        return (*result, uav_fraction) if return_attention else result
