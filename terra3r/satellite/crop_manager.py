"""Rotated metric satellite crops and their pixel/global transforms."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


def _as_matrix(value, *, device, dtype):
    value = torch.as_tensor(value, device=device, dtype=dtype)
    if value.shape != (3, 3):
        raise ValueError('pixel/global transforms must be 3x3 homogeneous matrices')
    return value


def _transform(points, matrix):
    points = torch.as_tensor(points, device=matrix.device, dtype=matrix.dtype)
    flat = points.reshape(-1, 2)
    homo = torch.cat((flat, torch.ones_like(flat[:, :1])), dim=-1)
    mapped = homo @ matrix.T
    return (mapped[:, :2] / mapped[:, 2:].clamp_min(torch.finfo(mapped.dtype).eps)).reshape_as(points)


@dataclass(frozen=True)
class SatelliteCrop:
    """One padded, rotated DOP observation with explicit coordinate maps.

    Pixel coordinates refer to pixel centres: ``(0, 0)`` is the centre of the
    top-left output pixel.  Global XY uses the DOP's projected metric frame.
    """
    image: torch.Tensor
    valid_mask: torch.Tensor
    center_xy: torch.Tensor
    heading_rad: float
    size_m: tuple[float, float]
    gsd: float
    pixel_to_global: torch.Tensor
    global_to_pixel: torch.Tensor
    crop_id: int

    def pixels_to_global(self, pixels):
        return _transform(pixels, self.pixel_to_global)

    def global_to_pixels(self, xy):
        return _transform(xy, self.global_to_pixel)

    @property
    def hw(self):
        return tuple(self.image.shape[-2:])

    def contains_global(self, xy):
        return self.valid_pixels(self.global_to_pixels(xy))

    def valid_pixels(self, pixels):
        """Pixel-centre coordinates within the crop and its source-DOP support."""
        height, width = self.hw
        finite = torch.isfinite(pixels).all(-1)
        inside = finite & ((pixels >= -.5) & (pixels < pixels.new_tensor((width, height)) - .5)).all(-1)
        indices = (torch.where(finite[..., None], pixels, 0.) + .5).floor().long()
        x, y = indices[..., 0].clamp(0, width - 1), indices[..., 1].clamp(0, height - 1)
        return inside & self.valid_mask[y, x]


class SatelliteCropManager:
    """Sample rotated crops once from a global DOP, without repeated resampling."""
    def __init__(self, dop_image, pixel_to_global, *, patch_size=14,
                 output_gsd=None, expansion_ratio=1.3, padding_m=10.,
                 use_valid_mask=True, max_side=None):
        image = torch.as_tensor(dop_image)
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError('dop_image must be [3, H, W] RGB')
        self.image = image.float()
        self.patch_size = int(patch_size)
        if self.patch_size < 1:
            raise ValueError('patch_size must be positive')
        self.pixel_to_global = _as_matrix(pixel_to_global, device=image.device, dtype=torch.float64)
        self.global_to_pixel = torch.linalg.inv(self.pixel_to_global)
        self.expansion_ratio, self.padding_m = float(expansion_ratio), float(padding_m)
        if self.expansion_ratio <= 0 or self.padding_m < 0:
            raise ValueError('expansion_ratio must be positive and padding_m non-negative')
        basis = self.pixel_to_global[:2, :2]
        native_gsd = torch.linalg.det(basis).abs().sqrt().item()
        if not math.isfinite(native_gsd) or native_gsd <= 0:
            raise ValueError('pixel_to_global must have a finite non-zero metric scale')
        self.output_gsd = float(native_gsd if output_gsd is None else output_gsd)
        if self.output_gsd <= 0:
            raise ValueError('output_gsd must be positive')
        self.use_valid_mask = bool(use_valid_mask)
        self.max_side = None if max_side is None else (int(max_side) // self.patch_size) * self.patch_size
        if self.max_side is not None and self.max_side < self.patch_size:
            raise ValueError('max_side must fit at least one patch')
        self._next_crop_id = 0

    @staticmethod
    def _rotation(heading, *, device, dtype):
        c, s = torch.cos(torch.as_tensor(heading, device=device, dtype=dtype)), torch.sin(torch.as_tensor(heading, device=device, dtype=dtype))
        return torch.stack((torch.stack((c, -s)), torch.stack((s, c))))

    def _pixel_to_global(self, center_xy, heading, gsd, height, width):
        """Map crop pixel centres to global XY; output image Y points downward."""
        center = torch.as_tensor(center_xy, device=self.image.device, dtype=torch.float64)
        rotation = self._rotation(heading, device=center.device, dtype=center.dtype)
        # global = center + R @ [gsd*(u-cx), -gsd*(v-cy)]
        metric = rotation @ torch.diag(center.new_tensor((gsd, -gsd)))
        midpoint = center.new_tensor(((width - 1) * .5, (height - 1) * .5))
        translation = center - metric @ midpoint
        return torch.cat((torch.cat((metric, translation[:, None]), dim=1),
                          center.new_tensor([[0., 0., 1.]])), dim=0)

    def crop(self, center_xy, heading_rad, size_m, *, gsd=None, crop_id=None):
        """Extract a heading-aligned crop with patch-aligned output dimensions."""
        size_x, size_y = (float(value) for value in size_m)
        if size_x <= 0 or size_y <= 0:
            raise ValueError('size_m must be positive')
        gsd = self.output_gsd if gsd is None else float(gsd)
        if gsd <= 0:
            raise ValueError('gsd must be positive')
        width = max(self.patch_size, math.ceil(size_x / gsd / self.patch_size) * self.patch_size)
        height = max(self.patch_size, math.ceil(size_y / gsd / self.patch_size) * self.patch_size)
        if self.max_side is not None and max(width, height) > self.max_side:
            # Preserve the full noisy-prior footprint; lower its output
            # resolution instead of clipping geometry with a GT-safe box.
            gsd *= max(width, height) / self.max_side
            width = max(self.patch_size, math.ceil(size_x / gsd / self.patch_size) * self.patch_size)
            height = max(self.patch_size, math.ceil(size_y / gsd / self.patch_size) * self.patch_size)
        p2g = self._pixel_to_global(center_xy, heading_rad, gsd, height, width)
        g2p = torch.linalg.inv(p2g)
        yy, xx = torch.meshgrid(torch.arange(height, device=self.image.device, dtype=torch.float64),
                                torch.arange(width, device=self.image.device, dtype=torch.float64), indexing='ij')
        pixels = torch.stack((xx, yy), dim=-1)
        global_xy = _transform(pixels, p2g)
        dop_pixels = _transform(global_xy, self.global_to_pixel)
        source_h, source_w = self.image.shape[-2:]
        grid = torch.stack((2 * dop_pixels[..., 0] / max(source_w - 1, 1) - 1,
                            2 * dop_pixels[..., 1] / max(source_h - 1, 1) - 1), dim=-1)
        # Only normalized, source-local sampling coordinates can safely be fp32.
        image = F.grid_sample(self.image[None], grid[None].float(), mode='bilinear',
                              padding_mode='zeros', align_corners=True)[0]
        valid = ((dop_pixels[..., 0] >= 0) & (dop_pixels[..., 0] <= source_w - 1) &
                 (dop_pixels[..., 1] >= 0) & (dop_pixels[..., 1] <= source_h - 1))
        if not self.use_valid_mask:
            valid = torch.ones_like(valid)
        identifier = self._next_crop_id if crop_id is None else int(crop_id)
        self._next_crop_id = max(self._next_crop_id, identifier + 1)
        center = torch.as_tensor(center_xy, device=self.image.device, dtype=torch.float64).clone()
        return SatelliteCrop(image, valid, center, float(heading_rad),
                             (width * gsd, height * gsd), gsd, p2g, g2p, identifier)

    def crop_from_footprint(self, footprint_xy, heading_rad, *, gsd=None, extra_padding_m=0.):
        """Expand a metric footprint by the configured ratio and side padding."""
        footprint = torch.as_tensor(footprint_xy, device=self.image.device, dtype=torch.float64).reshape(-1, 2)
        footprint = footprint[torch.isfinite(footprint).all(-1)]
        if len(footprint) == 0:
            raise ValueError('footprint must contain finite XY points')
        rotation = self._rotation(heading_rad, device=footprint.device, dtype=footprint.dtype)
        local = footprint @ rotation
        low, high = local.amin(0), local.amax(0)
        center = ((low + high) * .5) @ rotation.T
        if extra_padding_m < 0:
            raise ValueError('extra_padding_m must be non-negative')
        extent = (high - low) * self.expansion_ratio + 2 * (self.padding_m + extra_padding_m)
        return self.crop(center, heading_rad, tuple(extent.tolist()), gsd=gsd)

    def crop_from_pose(self, c2w, intrinsics, image_hw, ground_z=0., *, heading_rad=None, gsd=None,
                       extra_padding_m=0.):
        """Project image-corner rays onto a horizontal plane for initialisation."""
        pose = torch.as_tensor(c2w, device=self.image.device, dtype=torch.float64)
        intrinsics = torch.as_tensor(intrinsics, device=self.image.device, dtype=torch.float64)
        if pose.shape != (4, 4) or intrinsics.shape != (3, 3):
            raise ValueError('c2w and intrinsics must be 4x4 and 3x3')
        height, width = (int(value) for value in image_hw)
        corners = pose.new_tensor(((0., 0., 1.), (width - 1., 0., 1.),
                                   (width - 1., height - 1., 1.), (0., height - 1., 1.)))
        rays = torch.linalg.solve(intrinsics, corners.T).T @ pose[:3, :3].T
        camera = pose[:3, 3]
        denominator = rays[:, 2]
        distance = (float(ground_z) - camera[2]) / denominator
        valid = torch.isfinite(distance) & (distance > 0) & torch.isfinite(rays).all(-1)
        if valid.sum() < 3:
            raise ValueError('camera rays do not intersect the requested ground plane in front of the camera')
        footprint = camera[:2] + distance[valid, None] * rays[valid, :2]
        if heading_rad is None:
            heading_rad = float(torch.atan2(pose[1, 0], pose[0, 0]))
        return self.crop_from_footprint(footprint, heading_rad, gsd=gsd, extra_padding_m=extra_padding_m)

    def crop_from_points(self, points_xy, heading_rad, *, gsd=None, quantile=.02):
        """Use robust dense-point bounds to propose the next causal crop."""
        points = torch.as_tensor(points_xy, device=self.image.device, dtype=torch.float64).reshape(-1, 2)
        points = points[torch.isfinite(points).all(-1)]
        if len(points) == 0:
            raise ValueError('no finite global point predictions available for crop update')
        if not 0 <= quantile < .5:
            raise ValueError('quantile must be in [0, .5)')
        rotation = self._rotation(heading_rad, device=points.device, dtype=points.dtype)
        local = points @ rotation
        low, high = torch.quantile(local, quantile, dim=0), torch.quantile(local, 1 - quantile, dim=0)
        corners = torch.stack((low, high)) @ rotation.T
        return self.crop_from_footprint(corners, heading_rad, gsd=gsd)
