"""Dense satellite height prediction from a single spatial token grid."""
import torch
from torch import nn
import torch.nn.functional as F


class _Refine(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return F.relu(x + self.block(x))


class SatelliteDSMHead(nn.Module):
    """Predict height and uncalibrated log variance on the satellite image grid.

    Height uses the datum and units of the training targets; no datum conversion is
    performed here. The variance channel needs explicit uncertainty supervision.
    """
    def __init__(self, embed_dim=768, channels=128, patch_size=14):
        super().__init__()
        self.patch_size = patch_size
        self.projection = nn.Conv2d(embed_dim, channels, 1)
        self.coarse = _Refine(channels)
        self.fine = _Refine(channels)
        self.prediction = nn.Sequential(nn.Conv2d(channels, channels // 2, 3, padding=1), nn.ReLU(),
                                        nn.Conv2d(channels // 2, 2, 1))

    def forward(self, satellite_spatial, grid_hw):
        b, n, c = satellite_spatial.shape
        h, w = grid_hw
        if n != h * w:
            raise ValueError(f"Expected {h * w} satellite tokens, got {n}")
        x = self.projection(satellite_spatial.transpose(1, 2).reshape(b, c, h, w))
        coarse = self.coarse(F.avg_pool2d(x, 2, ceil_mode=True))
        x = self.fine(x + F.interpolate(coarse, size=(h, w), mode='bilinear', align_corners=False))
        x = F.interpolate(x, size=(h * self.patch_size, w * self.patch_size),
                          mode='bilinear', align_corners=False)
        output = self.prediction(x)
        return output[:, :1], output[:, 1:2]
