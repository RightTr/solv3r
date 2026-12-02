"""Satellite DINOv2 patch tokens with full-image positional encoding."""

import math

import torch
from torch import nn

from .dinov2 import DinoV2Encoder


class SatelliteEncoder(nn.Module):
    """Encode unresized DOP crops without pooling or modifying UAV features.

    The DINOv2 backbone has its own weights. Initialize it from a pretrained
    encoder after loading that encoder's checkpoint, or load its weights
    separately. The additional Fourier projection is learned from scratch.
    """

    def __init__(self, patch_size=14, embed_dim=768, num_register_tokens=4, fourier_bands=8):
        super().__init__()
        self.patch_size = patch_size
        self.backbone = DinoV2Encoder(patch_size=patch_size, embed_dim=embed_dim,
                                      num_register_tokens=num_register_tokens)
        self.register_buffer("frequencies", 2.0 ** torch.arange(fourier_bands), persistent=False)
        self.position_projection = nn.Linear(4 * fourier_bands, embed_dim)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, images, crop_boxes, image_sizes):
        """Return [B, P, C] patch tokens and [B, P, 2] normalized DOP coordinates.

        Images are unresized RGB crops in [0, 1], with dimensions divisible
        by patch_size. crop_boxes [B, 4] are (left, top, right, bottom) in
        original pixels; image_sizes [B, 2] are original (height, width).
        """
        batch, _, height, width = images.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        boxes = torch.as_tensor(crop_boxes, device=images.device, dtype=torch.float32).reshape(batch, 4)
        sizes = torch.as_tensor(image_sizes, device=images.device, dtype=torch.float32).reshape(batch, 2)
        if not torch.all((boxes[:, 2] - boxes[:, 0] == width) &
                         (boxes[:, 3] - boxes[:, 1] == height)):
            raise ValueError("Satellite images must match the unresized crop boxes")
        y = (torch.arange(grid_h, device=images.device, dtype=torch.float32) + .5) * self.patch_size
        x = (torch.arange(grid_w, device=images.device, dtype=torch.float32) + .5) * self.patch_size
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        x = (xx.reshape(1, -1) + boxes[:, 0:1]) / sizes[:, 1:2]
        y = (yy.reshape(1, -1) + boxes[:, 1:2]) / sizes[:, 0:1]
        coords = torch.stack((x, y), dim=-1)
        angles = 2 * math.pi * coords[..., None] * self.frequencies.float()
        x_angles, y_angles = angles.unbind(dim=-2)
        fourier = torch.cat((x_angles.sin(), x_angles.cos(), y_angles.sin(), y_angles.cos()), dim=-1)
        position = self.position_projection(fourier.to(self.position_projection.weight.dtype))
        features = self.backbone((images - self.mean) / self.std)
        return {"features": features + position.to(features.dtype), "coords": coords,
                "grid_size": (grid_h, grid_w)}
