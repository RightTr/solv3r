# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Originally from DINOv2 (https://github.com/facebookresearch/dinov2), Copyright (c) Meta Platforms, Inc. and affiliates,
# Apache-2.0. Modified for Solv3R: inference-only (no dropout, drop path, nested tensors or alternative attention backends).
"""Transformer primitives: attention, LayerScale, MLP, pre-norm block, patch embedding."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from .matching import MapReadout, merge_heads, read_frame, write_frame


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
    """Choose how much of each differentiable solver call to retain on this GPU."""

    def __init__(self, device, state_bytes, calls, target_gib):
        self.device = device
        self.cached = self.attention_calls = 0
        self.budget = 0
        if device.type != 'cuda':
            return

        # Driver-free memory excludes reusable blocks in PyTorch's allocator.
        free, _ = torch.cuda.mem_get_info(device)
        available = free + torch.cuda.memory_reserved(device) - 2**30
        target = min(available, int(target_gib * 2**30)) if target_gib is not None else available
        self.start = torch.cuda.memory_allocated(device)
        # Estimate the first call in units of one FP32 joint state. Leave space for
        # decoder/loss work, a backward recomputation and all checkpoint inputs.
        self.call_bytes = 48 * state_bytes
        self.min_call_bytes = self.call_bytes // 2
        self.attention_bytes = 3 * state_bytes
        self.reserve = 4 * 2**30 + self.call_bytes
        budget = target - self.start - self.reserve - calls * state_bytes
        self.budget = max(0, budget)
        self.before_call = None

    def policy(self):
        """Return (checkpoint, save fused attention) for the next solver call."""
        if not self.budget:
            return True, False
        used = torch.cuda.memory_allocated(self.device)
        if self.before_call is not None:
            # Only full calls measure retained activations. Include 10% slack.
            growth = used - self.before_call
            self.call_bytes = max(self.min_call_bytes, growth + growth // 10)
            self.before_call = None
        remaining = self.start + self.budget - used
        if remaining >= self.call_bytes:
            self.before_call = used
            self.cached += 1
            return False, False
        if remaining >= self.attention_bytes:
            self.attention_calls += 1
            return True, True
        return True, False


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

    def _read_map(self, q, k, v, pos, mask, matching_values):
        # Both paths share the linear projections. Only the prior path uses RoPE.
        query_pos, key_pos = pos
        map_pe, uav = matching_values
        qv, kv = merge_heads(q), merge_heads(k)
        qp = merge_heads(self.rope(q.float(), query_pos))
        kp = merge_heads(self.rope(k.float(), key_pos))
        values = torch.cat((v, map_pe), dim=-1)
        valid = mask.squeeze(1) if mask is not None and mask.ndim == 4 else mask

        # Write one frame at a time, then read the other frames' evidence.
        # Recompute scores in backward to avoid storing dense attention maps.
        frames, patches = uav.shape[:2]
        visual_q = qv.unflatten(1, (frames, patches))
        prior_q = qp.unflatten(1, (frames, patches))
        writes = [recompute(self.training, write_frame, visual_q[:, i], kv, uav[i:i+1], valid)
                  for i in range(frames)]
        total = sum(writes)
        reads = [recompute(self.training, read_frame, visual_q[:, i], kv, prior_q[:, i], kp,
                           values, total, write, valid) for i, write in enumerate(writes)]
        visual, difference = zip(*reads)
        sat, pe, other = torch.cat(visual, dim=1).split((v.size(-1), map_pe.size(-1), uav.size(-1)), dim=-1)
        return self.proj(sat.to(v)), MapReadout(qv, kv, pe, other, torch.cat(difference, dim=1))

    def forward(self, x: Tensor, pos=None, mask=None, context=None, matching_values=None):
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

        q, k = self.q_norm(heads(q)), self.k_norm(heads(k))
        if matching_values is not None:
            return self._read_map(q, k, v, pos, mask, matching_values)
        v = heads(v)
        if context is None and self.rope is not None and pos is not None and self.rope.sparse:
            # View reads all tokens. Spatial tokens only read one another.
            view = F.scaled_dot_product_attention(q[:, :, :1], k, v, attn_mask=mask)
            q, k = self.rope(q[:, :, 1:], pos[:, 1:], k[:, :, 1:])
            valid = mask[..., 1:] if mask is not None else None
            patches = F.scaled_dot_product_attention(q, k, v[:, :, 1:], attn_mask=valid)
            out = torch.cat((view, patches), dim=2)
        else:
            if self.rope is not None and pos is not None:
                q, k = self.rope(q, pos, k)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = self.proj(out.transpose(1, 2).reshape(B, -1, C))
        return out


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
    """(B, in_chans, H, W) image or ray map -> (B, H/p * W/p, C) patch tokens."""

    def __init__(self, patch_size=14, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)
