"""DINOv2 satellite patch features with full-image Fourier positions."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .dinov2 import DinoV2Encoder


class SatelliteEnc(nn.Module):
    def __init__(self, patch_size=14, embed_dim=768, num_register_tokens=4,
                 grid_size=(16, 16)):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.grid_size = tuple(grid_size)
        self.backbone = DinoV2Encoder(patch_size=patch_size, embed_dim=embed_dim,
                                      num_register_tokens=num_register_tokens)
        self.backbone.requires_grad_(False)
        self.position_projection = nn.Linear(32, embed_dim)
        self.output_projection = nn.Linear(embed_dim, embed_dim)
        self.register_buffer("frequencies", 2.0 ** torch.arange(8), persistent=False)
        self.register_buffer("_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, images):
        """Encode satellite patches using normalized input-image positions."""
        _, _, height, width = images.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        device = images.device
        y = (torch.arange(grid_h, device=device, dtype=torch.float32) + .5) / grid_h
        x = (torch.arange(grid_w, device=device, dtype=torch.float32) + .5) / grid_w
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        crop_xy = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
        angles = 2 * math.pi * crop_xy[..., None] * self.frequencies.float()
        x_angles, y_angles = angles.unbind(dim=-2)
        fourier = torch.cat((x_angles.sin(), x_angles.cos(), y_angles.sin(), y_angles.cos()), dim=-1)
        position = self.position_projection(fourier.to(self.position_projection.weight.dtype))
        with torch.no_grad():
            features = self.backbone((images - self._mean) / self._std)
        features = features + position.to(features.dtype)
        features = features.transpose(1, 2).reshape(1, self.embed_dim, grid_h, grid_w)
        features = F.adaptive_avg_pool2d(features, self.grid_size).flatten(2).transpose(1, 2)[0]
        static = self.output_projection(features)
        xy = crop_xy.transpose(1, 2).reshape(1, 2, grid_h, grid_w)
        xy = F.adaptive_avg_pool2d(xy, self.grid_size).flatten(2).transpose(1, 2)[0]
        return {"static": static, "memory": torch.zeros_like(static), "xy": xy, "grid_size": self.grid_size}

