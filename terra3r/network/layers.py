# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Originally from DINOv2 (https://github.com/facebookresearch/dinov2), Copyright (c) Meta Platforms, Inc. and affiliates,
# Apache-2.0. Modified for Solv3R: inference-only (no dropout, drop path, nested tensors or alternative attention backends).
"""Transformer primitives: attention, LayerScale, MLP, pre-norm block, patch embedding."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Attention(nn.Module):
    """Multi-head self-attention with optional QK normalization and 2D RoPE."""

    def __init__(self, dim, num_heads=8, qkv_bias=True, proj_bias=True, qk_norm=False, rope=None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.rope = rope

    def forward(self, x: Tensor, pos=None, uav_tokens=None, mask_sat_view=False, matching=None, uav_sat_bias=None, attention_stats=None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None and pos is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
        if matching is not None and matching.get('sat_indices') is not None:
            heads = min(matching['heads'], self.num_heads)
            n_uav = matching['uav_count']
            sat_indices = n_uav + 1 + matching['sat_indices']
            with torch.set_grad_enabled(torch.is_grad_enabled() and matching.get('supervise', True)):
                q_sat = q[0, :heads, sat_indices]
                k_uav = k[0, :heads, matching['uav_indices']]
            matching.update(q_sat=q_sat, k_uav=k_uav)
            with torch.no_grad():
                scores = q_sat.float() @ k[0, :heads].float().transpose(-1, -2) / self.head_dim ** .5
                matching['su_mass'] = (torch.logsumexp(scores[..., :n_uav], -1) -
                                       torch.logsumexp(scores, -1)).exp().mean()
        if uav_tokens is None:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        else:
            if uav_sat_bias is None:
                uav = F.scaled_dot_product_attention(q[:, :, :uav_tokens], k[:, :, :uav_tokens],
                                                     v[:, :, :uav_tokens], dropout_p=0.0)
            else:
                bias = q.new_zeros(1, 1, 1, N)
                bias[..., uav_tokens:] = uav_sat_bias
                uav = F.scaled_dot_product_attention(q[:, :, :uav_tokens], k, v,
                                                     attn_mask=bias, dropout_p=0.0)
                if attention_stats is not None:
                    with torch.no_grad():
                        indices = torch.linspace(0, uav_tokens - 1, min(uav_tokens, 128), device=x.device).long()
                        scores = q[:, :, indices].float() @ k.float().transpose(-1, -2) / self.head_dim ** .5
                        scores[..., uav_tokens:] += uav_sat_bias
                        attention_stats['uav_sat_mass'] = scores.softmax(-1)[..., uav_tokens:].sum(-1).mean()
            if mask_sat_view:
                view = F.scaled_dot_product_attention(q[:, :, uav_tokens:uav_tokens + 1],
                                                       k[:, :, uav_tokens:], v[:, :, uav_tokens:], dropout_p=0.0)
                spatial = F.scaled_dot_product_attention(q[:, :, uav_tokens + 1:], k, v, dropout_p=0.0)
                x = torch.cat((uav, view, spatial), dim=2)
            else:
                satellite = F.scaled_dot_product_attention(q[:, :, uav_tokens:], k, v, dropout_p=0.0)
                x = torch.cat((uav, satellite), dim=2)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Pre-norm attention + MLP block; LayerScale only when init_values is set."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, init_values=None, norm_eps=1e-5, qk_norm=False, rope=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = Attention(dim, num_heads=num_heads, qk_norm=qk_norm, rope=rope)
        self.ls1 = LayerScale(dim, init_values) if init_values else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim, init_values) if init_values else nn.Identity()

    def forward(self, x: Tensor, pos=None) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), pos=pos))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    """(B, 3, H, W) image -> (B, H/p * W/p, C) patch tokens."""

    def __init__(self, patch_size=14, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        _, _, H, W = x.shape
        return self.proj(x).flatten(2).transpose(1, 2)
