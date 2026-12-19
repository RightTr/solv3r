"""Read only the source rectangle needed by each rotated GeoTIFF crop."""
import rasterio
from rasterio.windows import Window
import torch
from .crop_manager import SatelliteCropManager, _transform


class GeoTIFFCropManager(SatelliteCropManager):
    def __init__(self, path, **kwargs):
        self.source = rasterio.open(path)
        a = self.source.transform * rasterio.Affine.translation(.5, .5)
        super().__init__(torch.zeros(3, 1, 1), [[a.a, a.b, a.c], [a.d, a.e, a.f], [0., 0., 1.]], **kwargs)

    def close(self): self.source.close()
    def __enter__(self): return self
    def __exit__(self, *args): self.close()

    def _source(self, center, heading, size, gsd):
        spacing = max(gsd, max(size) / self.max_side if self.max_side else gsd)
        half = torch.tensor(size, dtype=torch.float64) / 2 + 2 * self.patch_size * spacing
        corners = half * torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        world = corners @ self._rotation(heading, device=half.device, dtype=half.dtype).T + torch.as_tensor(center, dtype=torch.float64)
        pixels = _transform(world, self.global_to_pixel)
        low, high = pixels.amin(0).floor().long() - 2, pixels.amax(0).ceil().long() + 3
        x0, y0 = max(0, int(low[0])), max(0, int(low[1]))
        x1, y1 = min(self.source.width, int(high[0])), min(self.source.height, int(high[1]))
        if x1 <= x0 or y1 <= y0:
            return torch.zeros(3, 1, 1), torch.zeros(1, 1, dtype=torch.bool), self.global_to_pixel
        window = Window(x0, y0, x1 - x0, y1 - y0)
        image = torch.from_numpy(self.source.read((1, 2, 3), window=window).copy()).float() / 255.
        support = torch.from_numpy((self.source.read_masks((1, 2, 3), window=window) > 0).all(0).copy())
        shift = torch.eye(3, dtype=torch.float64)
        shift[:2, 2] = torch.tensor([x0, y0], dtype=torch.float64)
        return image, support, torch.linalg.inv(self.pixel_to_global @ shift)
