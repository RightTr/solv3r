"""Dense signed relative-height readout for satellite spatial tokens."""
from __future__ import annotations

from torch import nn

from .heads import DecoderHead


class SatelliteHeightHead(nn.Module):
    """Decode one signed height value per satellite-crop pixel."""

    def __init__(self, in_dim, embed_dim, depth, num_heads, patch_size, rope):
        super().__init__()
        self.decoder = DecoderHead(in_dim=in_dim, out_dim=1, embed_dim=embed_dim,
                                   depth=depth, num_heads=num_heads, patch_size=patch_size,
                                   rope=rope, head_type='conv')

    def forward(self, spatial_tokens, height, width, spatial_pos):
        """Tokens exclude the view token; output is signed [B, H, W]."""
        height_map, _ = self.decoder(spatial_tokens, height, width, patch_start_idx=0, pos=spatial_pos)
        return height_map[:, 0]
