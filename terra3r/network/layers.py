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

    def forward(self, x: Tensor, pos=None, uav_tokens=None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None and pos is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        if uav_tokens is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        else:
            uav = F.scaled_dot_product_attention(q[:, :, :uav_tokens], k[:, :, :uav_tokens], v[:, :, :uav_tokens], dropout_p=0.0)
            view = F.scaled_dot_product_attention(q[:, :, uav_tokens:uav_tokens + 1], k[:, :, uav_tokens:], v[:, :, uav_tokens:], dropout_p=0.0)
            spatial = F.scaled_dot_product_attention(q[:, :, uav_tokens + 1:], k, v, dropout_p=0.0)
            out = torch.cat((uav, view, spatial), dim=2)
        return self.proj(out.transpose(1, 2).reshape(B, N, C))

    def cross_modal(self, x, uav_tokens, matching=None):
        """Satellite spatial queries read UAV keys; no UAV or satellite-view update."""
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if matching is not None and matching.get('sat_indices') is not None:
            heads = min(matching['heads'], self.num_heads)
            with torch.set_grad_enabled(torch.is_grad_enabled() and matching.get('supervise', True)):
                matching['q_sat'] = q[0, :heads, uav_tokens + 1 + matching['sat_indices']]
                matching['k_uav'] = k[0, :heads, matching['uav_indices']]
            # All keys in this cross-modal branch belong to the UAV.
            matching['su_mass'] = q.new_ones((), dtype=torch.float32)
        out = F.scaled_dot_product_attention(q[:, :, uav_tokens + 1:], k[:, :, :uav_tokens],
                                             v[:, :, :uav_tokens], dropout_p=0.0)
        return self.proj(out.transpose(1, 2).reshape(B, N - uav_tokens - 1, C))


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
