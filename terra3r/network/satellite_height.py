"""DPT readout from the final satellite spatial state."""
import torch.nn.functional as F
from torch import nn


class SatelliteHeightHead(nn.Module):
    """Reassemble one patch grid at four scales and fuse coarse to fine."""

    def __init__(self, in_dim, patch_size, channels=64):
        super().__init__()
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(in_dim)
        self.project = nn.ModuleList(nn.Conv2d(in_dim, channels, 1) for _ in range(4))
        self.reassemble = nn.ModuleList([
            nn.ConvTranspose2d(channels, channels, 4, stride=4),
            nn.ConvTranspose2d(channels, channels, 2, stride=2),
            nn.Identity(),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1),
        ])
        self.fuse = nn.ModuleList(nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        ) for _ in range(4))
        self.output = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(32, 2, 1))

    def forward(self, spatial_tokens, height, width):
        grid = self.norm(spatial_tokens).transpose(1, 2).reshape(
            spatial_tokens.shape[0], -1, height // self.patch_size, width // self.patch_size)
        fused = None
        for project, reassemble, fuse in reversed(list(zip(self.project, self.reassemble, self.fuse))):
            level = reassemble(project(grid))
            if fused is not None:
                level = level + F.interpolate(fused, level.shape[-2:], mode='bilinear', align_corners=False)
            fused = level + fuse(level)
        output = F.interpolate(self.output(fused).float(), (height, width), mode='bilinear', align_corners=False)
        return output[:, 0], output[:, 1]
