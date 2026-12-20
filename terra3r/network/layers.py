# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Originally from DINOv2 (https://github.com/facebookresearch/dinov2), Copyright (c) Meta Platforms, Inc. and affiliates,
# Apache-2.0. Modified for Solv3R: inference-only (no dropout, drop path, nested tensors or alternative attention backends).
"""Transformer primitives: attention, LayerScale, MLP, pre-norm block, patch embedding."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts


_FUSED_ATTENTION = {
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
}


def _attention_policy(ctx, op, *args, **kwargs):
    # Cache fused global/cross attention outputs only. Never retain a dense score matrix.
    if op in _FUSED_ATTENTION and args[0].size(-2) >= 2048:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _attention_contexts():
    return create_selective_checkpoint_contexts(_attention_policy)


def recompute(enabled, fn, *args, cache_attention=False, **kwargs):
    """The solver and dense heads are deterministic and have no dropout."""
    if enabled and torch.is_grad_enabled():
        if cache_attention:
            kwargs['context_fn'] = _attention_contexts
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
    return fn(*args, **kwargs)


class ActivationCache:
    """Per-window budget for solver and depth activations during tile training."""

    def __init__(self, device, tokens, gib, target_gib=None):
        self.device = device
        self.cached = 0
        self.attention = device.type == 'cuda' and 8192 <= tokens <= 12288
        self.limit = 0
        if device.type == 'cuda' and gib > 0 and tokens <= 12288:
            capacity = torch.cuda.get_device_properties(device).total_memory
            self.target = min(capacity, int(target_gib * 2**30)) if target_gib else capacity
            self.used = torch.cuda.memory_allocated(device)
            self.limit = min(self.used + int(gib * 2**30), capacity * 2 // 3, self.target - 4 * 2**30)

    def checkpoint(self):
        if not self.limit:
            return True
        used = torch.cuda.memory_allocated(self.device)
        # Estimate the next call from the previous call's retained activations.
        if used >= self.limit or used + max(0, used - self.used) > self.limit:
            self.limit = 0
            return True
        self.used = used
        self.cached += 1
        return False

    def keep_depth(self, pixels):
        return (self.cached > 0 and pixels <= 8 * 252 * 448
                and torch.cuda.memory_allocated(self.device) + 6 * 2**30 <= self.target)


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

    def forward(self, x: Tensor, pos=None, mask=None, context=None, value_bias=None, view_readouts=None) -> Tensor:
        """Self attention, or cross attention when ``context`` provides K/V."""
        B, _, C = x.shape
        if context is None:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        else:
            # Keep packed checkpoint weights, but only project Q from x and K/V from context.
            wq, wkv = self.qkv.weight.split((C, 2 * C))
            bias = self.qkv.bias
            bq, bkv = (None, None) if bias is None else bias.split((C, 2 * C))
            q = F.linear(x, wq, bq)
            k, v = F.linear(context, wkv, bkv).chunk(2, dim=-1)

        def heads(t):
            return t.reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        def values(bias):
            return heads(v if bias is None else v + bias.to(v.dtype))

        q, k = heads(q), heads(k)
        q, k = self.q_norm(q), self.k_norm(k)
        if view_readouts is not None:
            # The view query stays at (0, 0). Reuse QKV and rotate keys per readout.
            out = torch.cat([F.scaled_dot_product_attention(q, self.rope(k, coords), values(bias), attn_mask=mask)
                             for coords, bias in view_readouts], dim=2)
        else:
            if self.rope is not None and pos is not None:
                q, k = self.rope(q, pos, k)
            out = F.scaled_dot_product_attention(q, k, values(value_bias), attn_mask=mask, dropout_p=0.0)
        return self.proj(out.transpose(1, 2).reshape(B, -1, C))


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
