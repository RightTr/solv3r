"""DINOv2 satellite patch features without extra crop-relative encoding."""

import torch
from torch import nn

from .dinov2 import DinoV2Encoder


class SatelliteEnc(nn.Module):
    def __init__(self, patch_size=14, embed_dim=768, num_register_tokens=4):
        super().__init__()
        self.patch_size = patch_size
        self.backbone = DinoV2Encoder(patch_size=patch_size, embed_dim=embed_dim,
                                      num_register_tokens=num_register_tokens)
        self.backbone.requires_grad_(False)
        self.output_projection = nn.Linear(embed_dim, embed_dim)
        nn.init.eye_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.view_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, images, features=None):
        """Encode satellite patches; DINO and local Satellite RoPE provide position."""
        _, _, height, width = images.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        if features is None:
            with torch.no_grad():
                features = self.backbone((images - self._mean) / self._std)
        static = self.output_projection(features[0])
        return {"features": static, "anchor_features": features[0], "grid_size": (grid_h, grid_w)}

