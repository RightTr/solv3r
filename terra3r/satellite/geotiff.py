"""Windowed GeoTIFF access for rotated metric DOP crops."""
import math

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torch.nn.functional as F

from .crop_manager import SatelliteCropManager, SatelliteCrop, _transform


class GeoTIFFCropManager(SatelliteCropManager):
    """Read only the source rectangle needed by each crop; keep the DOP on CPU."""

    def __init__(self, path, **kwargs):
        self.source = rasterio.open(path)
        try:
            if self.source.count < 3 or any(t != 'uint8' for t in self.source.dtypes[:3]):
                raise ValueError('DOP must contain at least three uint8 RGB bands')
            if self.source.crs is None or not self.source.crs.is_projected:
                raise ValueError('DOP requires a projected CRS in metres')
            if not math.isclose(self.source.crs.linear_units_factor[1], 1.):
                raise ValueError('DOP projected coordinate units must be metres')
            affine = self.source.transform * rasterio.Affine.translation(.5, .5)
            matrix = torch.tensor([[affine.a, affine.b, affine.c],
                                   [affine.d, affine.e, affine.f], [0., 0., 1.]], dtype=torch.float64)
            super().__init__(torch.zeros(3, 1, 1), matrix, **kwargs)
        except Exception:
            self.source.close()
            raise

    def close(self):
        self.source.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def crop(self, center_xy, heading_rad, size_m, *, gsd=None, crop_id=None):
        # Patch rounding can extend the requested footprint by one patch.
        spacing = self.output_gsd if gsd is None else float(gsd)
        spacing = max(spacing, max(size_m) / self.max_side if self.max_side else spacing)
        half = torch.tensor(size_m, dtype=torch.float64) / 2 + 2 * self.patch_size * spacing
        corners = half * torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        world = corners @ self._rotation(heading_rad, device=half.device, dtype=half.dtype).T
        world += torch.as_tensor(center_xy, dtype=torch.float64)
        pixels = _transform(world, self.global_to_pixel)
        low = pixels.amin(0).floor().long() - 2
        high = pixels.amax(0).ceil().long() + 3
        x0, y0 = max(0, int(low[0])), max(0, int(low[1]))
        x1, y1 = min(self.source.width, int(high[0])), min(self.source.height, int(high[1]))
        if x1 <= x0 or y1 <= y0:
            # An off-map crop remains invalid, allowing the controller to fall back.
            image, support = torch.zeros(3, 1, 1), torch.zeros(1, 1, dtype=torch.bool)
            matrix = self.pixel_to_global
        else:
            window = Window(x0, y0, x1 - x0, y1 - y0)
            image = torch.from_numpy(self.source.read((1, 2, 3), window=window).copy()).float() / 255.
            support = torch.from_numpy((self.source.read_masks((1, 2, 3), window=window) > 0).all(0).copy())
            shift = torch.eye(3, dtype=torch.float64)
            shift[:2, 2] = torch.tensor([x0, y0], dtype=torch.float64)
            matrix = self.pixel_to_global @ shift
        manager = SatelliteCropManager(image, matrix, patch_size=self.patch_size,
                                       output_gsd=self.output_gsd, max_side=self.max_side)
        identifier = self._next_crop_id if crop_id is None else int(crop_id)
        self._next_crop_id = max(self._next_crop_id, identifier + 1)
        crop = manager.crop(center_xy, heading_rad, size_m, gsd=gsd, crop_id=identifier)
        h, w = crop.hw
        yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing='ij')
        source_pixels = _transform(crop.pixels_to_global(torch.stack((xx, yy), -1)), manager.global_to_pixel)
        sh, sw = support.shape
        grid = torch.stack((2 * source_pixels[..., 0] / max(sw - 1, 1) - 1,
                            2 * source_pixels[..., 1] / max(sh - 1, 1) - 1), -1).float()
        valid = F.grid_sample(support[None, None].float(), grid[None], align_corners=True)[0, 0] >= 1 - 1e-6
        return SatelliteCrop(crop.image, crop.valid_mask & valid, crop.center_xy, crop.heading_rad,
                             crop.size_m, crop.gsd, crop.pixel_to_global, crop.global_to_pixel, crop.crop_id)
