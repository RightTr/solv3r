"""DINOv2 satellite patch features with crop-relative Fourier positions."""

import math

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
        self.position_projection = nn.Linear(32, embed_dim)
        self.output_projection = nn.Linear(embed_dim, embed_dim)
        self.align_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.gsd_projection = nn.Linear(2, embed_dim, bias=False)
        self.register_buffer("frequencies", 2.0 ** torch.arange(8), persistent=False)
        self.register_buffer("_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, images, gsd=None, features=None):
        """Encode satellite patches using normalized input-image positions."""
        _, _, height, width = images.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        device = images.device
        y = (torch.arange(grid_h, device=device, dtype=torch.float32) * self.patch_size + (self.patch_size - 1) / 2) / (height - 1)
        x = (torch.arange(grid_w, device=device, dtype=torch.float32) * self.patch_size + (self.patch_size - 1) / 2) / (width - 1)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        crop_xy = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
        angles = 2 * math.pi * crop_xy[..., None] * self.frequencies.float()
        x_angles, y_angles = angles.unbind(dim=-2)
        fourier = torch.cat((x_angles.sin(), x_angles.cos(), y_angles.sin(), y_angles.cos()), dim=-1)
        position = self.position_projection(fourier.to(self.position_projection.weight.dtype))
        if features is None:
            with torch.no_grad():
                features = self.backbone((images - self._mean) / self._std)
        features = features + position.to(features.dtype)
        static = self.output_projection(features[0])
        if gsd is not None:
            scale = torch.as_tensor(gsd, device=static.device, dtype=torch.float32).reshape(2)
            static = static + self.gsd_projection(scale.log().to(self.gsd_projection.weight.dtype))
        return {"static": static, "state": static.clone(), "align_token": self.align_token, "xy": crop_xy[0],
                "grid_size": (grid_h, grid_w), "image_size": (height, width)}

