# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# ResidualConvBlock, the conv output stage of DecoderHead and uv_grid are adapted from MoGe
# (https://github.com/microsoft/MoGe), Copyright (c) Microsoft Corporation, MIT License (below).
# Modified for Solv3R: inference only.
#
# MIT License
#
# Copyright (c) Microsoft Corporation.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Output heads: the dense ray and depth heads and the camera head."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import Block, recompute


def uv_grid(width, height, aspect_ratio, dtype=None, device=None):
    """Normalized view-plane UV grid (width, height, 2), MoGe's normalized_view_plane_uv convention."""
    span_x = aspect_ratio / (1 + aspect_ratio**2) ** 0.5
    span_y = 1 / (1 + aspect_ratio**2) ** 0.5
    u = torch.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=dtype, device=device)
    v = torch.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=dtype, device=device)
    u, v = torch.meshgrid(u, v, indexing="xy")
    return torch.stack([u, v], dim=-1)


def _concat_uv(x: Tensor, aspect_ratio: float) -> Tensor:
    h, w = x.shape[-2:]
    uv = uv_grid(w, h, aspect_ratio=aspect_ratio, dtype=x.dtype, device=x.device)
    uv = uv.permute(2, 0, 1).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
    return torch.cat([x, uv], dim=1)


def _tile_uv(x, origins, grid_hw, scale, margin):
    """Sample the full mosaic's UV grid at tile pixel centres, including the halo."""
    h, w = (n * scale for n in grid_hw)
    offsets = torch.arange(x.size(-1), device=x.device) - margin
    y, col = (origins[..., None] * scale + offsets).unbind(1)
    diagonal = (h * h + w * w) ** .5
    u = (2 * col + 1 - w) / diagonal
    v = (2 * y + 1 - h) / diagonal
    uv = torch.stack(torch.broadcast_tensors(u[:, None, :], v[:, :, None]), 1)
    return torch.cat((x, uv.to(x.dtype)), 1)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, hidden_channels, 3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(max(1, hidden_channels // 32), hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 3, padding=1, padding_mode="replicate"),
        )

    def forward(self, x):
        return x + self.layers(x)


class DecoderHead(nn.Module):
    """Per-view transformer (proj_in -> blocks -> LayerNorm) followed by a dense output stage:
    "linear" (per-patch linear + pixel shuffle) or "conv" (progressive upsampling with UV inputs, after MoGe)."""

    def __init__(self, in_dim, out_dim, embed_dim=384, depth=2, num_heads=6, patch_size=14, mlp_ratio=4.0, rope=None,
                 head_type="linear", dim_upsample=(256, 128, 64), num_res_blocks=2, hidden_dim_multiplier=2,
                 last_conv_channels=32):
        super().__init__()
        self.patch_size = patch_size
        self.head_type = head_type
        self.proj_in = nn.Linear(in_dim, embed_dim)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qk_norm=True, rope=rope) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-5)
        if head_type == "conv":
            in_channels = [embed_dim] + list(dim_upsample[:-1])
            self.upsample_blocks = nn.ModuleList()
            for in_ch, out_ch in zip(in_channels, dim_upsample):
                block = nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(in_ch + 2, out_ch, kernel_size=2, stride=2),
                                                     nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="replicate"))])
                block.extend(ResidualConvBlock(out_ch, hidden_dim_multiplier * out_ch) for _ in range(num_res_blocks))
                self.upsample_blocks.append(block)
            self.output_block = nn.Sequential(
                nn.Conv2d(dim_upsample[-1] + 2, last_conv_channels, 3, padding=1, padding_mode="replicate"),
                nn.ReLU(inplace=True),
                nn.Conv2d(last_conv_channels, out_dim, 1),
            )
        else:
            self.head = nn.Linear(embed_dim, out_dim * patch_size * patch_size)

    def tokens(self, x, pos=None, *, return_mid=False):
        """Read the midpoint and final layer in the same transformer pass."""
        x = self.proj_in(x)
        for i, blk in enumerate(self.blocks):
            if return_mid and i == len(self.blocks) // 2:
                mid = x
            x = blk(x, pos=pos)
        if return_mid and not self.blocks:
            mid = x
        return (mid, x) if return_mid else x

    def forward(self, x, H, W, patch_start_idx=0, pos=None, *, return_geometry=False):
        """Decode dense outputs and optionally pool per-frame geometry for alignment."""
        B = x.shape[0]
        ph, pw = H // self.patch_size, W // self.patch_size
        if return_geometry:
            mid, features = self.tokens(x, pos, return_mid=True)
            # Keep the camera token separate from spatial pooling. Skip all registers.
            geometry = torch.cat((mid[:, 0], mid[:, patch_start_idx:].mean(1),
                                  features[:, 0], features[:, patch_start_idx:].mean(1)), dim=-1)
        else:
            features = self.tokens(x, pos)
        x = self.norm(features)[:, patch_start_idx:]
        if self.head_type == "conv":
            x = x.permute(0, 2, 1).reshape(B, -1, ph, pw)
            x = self._conv(x, (H, W))
        else:
            with torch.amp.autocast("cuda", enabled=False):
                x = self.head(x.float())
                x = x.transpose(-1, -2).view(B, -1, ph, pw)
                x = F.pixel_shuffle(x, self.patch_size)
        if return_geometry:
            return x, features[:, 0], geometry
        return x, features

    def _conv(self, x, output_hw, origins=None, margin=0):
        h, w = output_hw
        grid_hw = h // self.patch_size, w // self.patch_size
        scale = 1
        for block in self.upsample_blocks:
            x = (_concat_uv(x, w / h) if origins is None else
                 _tile_uv(x, origins, grid_hw, scale, margin))
            for layer in block:
                x = layer(x)
            scale *= 2
            if margin:
                # Each stage doubles the halo then consumes five pixels in 3x3 convolutions.
                x = x[..., margin:-margin, margin:-margin]
        if origins is None:
            x = F.interpolate(x, output_hw, mode="bilinear", align_corners=False)
            x = _concat_uv(x, w / h)
        else:
            # Keep half a patch per edge so interpolation has the same 14/8 ratio as the full image.
            trim = margin - scale // 2
            x = x[..., trim:-trim, trim:-trim]
            size = x.size(-1) * self.patch_size // scale
            x = F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
            x = _tile_uv(x, origins, grid_hw, self.patch_size, self.patch_size // 2)
        with torch.amp.autocast("cuda", enabled=False):
            return self.output_block(x.float())

    def _tile_batch(self, features, lookup, origins, side):
        margin = 5
        offsets = torch.arange(-margin, side + margin, device=features.device)
        rows, cols = (origins[..., None] + offsets).unbind(1)
        ids = lookup[rows.clamp(0, lookup.size(0) - 1)[:, :, None],
                     cols.clamp(0, lookup.size(1) - 1)[:, None, :]]
        x = features[ids].permute(0, 3, 1, 2)
        return self._conv(x, tuple(n * self.patch_size for n in lookup.shape), origins, margin)

    def tiled_height(self, patches, pos, mask, grid_hw, side, chunk_size):
        """Attend jointly, decode overlapping tile batches and blend single-channel heights."""
        ph, pw = grid_hw
        p = self.patch_size
        origins = pos[0, ::side ** 2] - 1
        if mask is not None:
            valid = mask.nonzero().flatten()
            if not valid.numel():
                return patches.new_zeros((1, ph * p, pw * p), dtype=torch.float32)
            patches, pos = patches[:, valid], pos[:, valid]
            origins = origins[mask.view(-1, side ** 2).any(1)]
        features = self.norm(recompute(self.training, self.tokens, patches, pos))[0]
        # Store only integer indices over the bounding rectangle. Index 0 denotes a missing patch.
        lookup = pos.new_zeros((ph, pw))
        y, x = (pos[0] - 1).unbind(-1)
        lookup[y, x] = torch.arange(1, len(x) + 1, device=pos.device)
        features = F.pad(features, (0, 0, 1, 0))
        tiles = torch.cat([recompute(self.training, self._tile_batch, features, lookup, batch, side)
                           for batch in origins.split(chunk_size)])
        return self._blend_tiles(tiles, origins, lookup, side)

    def _blend_tiles(self, tiles, origins, lookup, side):
        # Taper the half-patch overlap and normalize only where a neighbour contributed.
        ph, pw = lookup.shape
        p = self.patch_size
        n = side * p
        k = tiles.size(-1)
        distance = torch.arange(k, device=tiles.device, dtype=tiles.dtype)
        weight = torch.minimum(distance, distance.flip(0)).clamp(max=p)
        weight = torch.outer(weight, weight)[None, None]
        weighted = torch.cat((tiles * weight, weight.expand_as(tiles)), 1)
        rows, cols = ((s + side - 1) // side for s in lookup.shape)
        slots = origins[:, 0] // side * cols + origins[:, 1] // side
        blocks = tiles.new_zeros((rows * cols, 2 * k * k)).index_copy_(0, slots, weighted.flatten(1))
        values, weights = F.fold(blocks.T[None], (rows * n + p, cols * n + p), k, stride=n)[0]
        start = p // 2
        height = (values / weights.clamp_min(1))[start:start + ph * p, start:start + pw * p]
        height = height.view(ph, p, pw, p).masked_fill((lookup == 0)[:, None, :, None], 0.)
        return height.reshape(1, ph * p, pw * p)


class CameraHead(nn.Module):
    """Camera token (N, C) -> pose encoding (N, 9): translation, quaternion (xyzw), vertical / horizontal field of view."""

    def __init__(self, in_dim, hidden_dim=256, pose_dim=9):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.fc_pose = nn.Linear(hidden_dim, pose_dim)

    def forward(self, cls_token):
        x = self.mlp(cls_token)
        with torch.amp.autocast("cuda", enabled=False):
            pose = self.fc_pose(x.float())
            pose[:, 7:] = F.relu(pose[:, 7:])
        return pose


def alignment_mlp(width, outputs, *, bias=None):
    head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(), nn.Linear(256, outputs))
    if bias is None:
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
    else:
        nn.init.normal_(head[-1].weight, std=1e-4)
        with torch.no_grad():
            head[-1].bias.copy_(head[-1].bias.new_tensor(bias))
    return head
