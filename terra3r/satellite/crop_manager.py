"""Rotated metric crops; integer pixel coordinates identify pixel centres."""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


def _transform(points, matrix):
    points = torch.as_tensor(points, device=matrix.device, dtype=matrix.dtype)
    flat = points.reshape(-1, 2)
    mapped = torch.cat((flat, torch.ones_like(flat[:, :1])), -1) @ matrix.T
    return (mapped[:, :2] / mapped[:, 2:].clamp_min(torch.finfo(mapped.dtype).eps)).reshape_as(points)


def _pixels(hw, device):
    h, w = hw
    return torch.stack(torch.meshgrid(torch.arange(w, device=device, dtype=torch.float64),
                       torch.arange(h, device=device, dtype=torch.float64), indexing='xy'), -1)


def _sample(image, pixels):
    h, w = image.shape[-2:]
    grid = 2 * pixels / pixels.new_tensor((max(w - 1, 1), max(h - 1, 1))) - 1
    return F.grid_sample(image[None].float(), grid[None].float(), align_corners=True)[0]


@dataclass(frozen=True)
class SatelliteCrop:
    image: torch.Tensor
    valid_mask: torch.Tensor
    center_xy: torch.Tensor
    heading_rad: float
    size_m: tuple[float, float]
    gsd: float
    pixel_to_global: torch.Tensor
    global_to_pixel: torch.Tensor
    crop_id: int

    def pixels_to_global(self, pixels): return _transform(pixels, self.pixel_to_global)
    def global_to_pixels(self, xy): return _transform(xy, self.global_to_pixel)
    @property
    def hw(self): return tuple(self.image.shape[-2:])
    def contains_global(self, xy): return self.valid_pixels(self.global_to_pixels(xy))

    def valid_pixels(self, pixels):
        h, w = self.hw
        finite = torch.isfinite(pixels).all(-1)
        inside = finite & ((pixels >= -.5) & (pixels < pixels.new_tensor((w, h)) - .5)).all(-1)
        xy = (torch.where(finite[..., None], pixels, 0.) + .5).floor().long()
        return inside & self.valid_mask[xy[..., 1].clamp(0, h - 1), xy[..., 0].clamp(0, w - 1)]


class SatelliteCropManager:
    def __init__(self, dop_image, pixel_to_global, *, patch_size=14, output_gsd=None,
                 expansion_ratio=1.3, padding_m=10., use_valid_mask=True, max_side=None):
        self.image = torch.as_tensor(dop_image).float()
        self.patch_size = int(patch_size)
        self.pixel_to_global = torch.as_tensor(pixel_to_global, device=self.image.device, dtype=torch.float64)
        self.global_to_pixel = torch.linalg.inv(self.pixel_to_global)
        self.expansion_ratio, self.padding_m = float(expansion_ratio), float(padding_m)
        native = torch.linalg.det(self.pixel_to_global[:2, :2]).abs().sqrt().item()
        if not math.isfinite(native) or native <= 0:
            raise ValueError('pixel_to_global must have a finite non-zero metric scale')
        self.output_gsd = float(native if output_gsd is None else output_gsd)
        self.use_valid_mask = bool(use_valid_mask)
        self.max_side = None if max_side is None else int(max_side) // self.patch_size * self.patch_size
        self._next_crop_id = 0

    @staticmethod
    def _rotation(heading, *, device, dtype):
        heading = torch.as_tensor(heading, device=device, dtype=dtype)
        c, s = heading.cos(), heading.sin()
        return torch.stack((torch.stack((c, -s)), torch.stack((s, c))))

    def _pixel_to_global(self, center_xy, heading, gsd, height, width):
        center = torch.as_tensor(center_xy, device=self.image.device, dtype=torch.float64)
        basis = self._rotation(heading, device=center.device, dtype=center.dtype) @ torch.diag(center.new_tensor((gsd, -gsd)))
        offset = center - basis @ center.new_tensor(((width - 1) * .5, (height - 1) * .5))
        return torch.cat((torch.cat((basis, offset[:, None]), 1), center.new_tensor([[0., 0., 1.]])), 0)

    def _source(self, center, heading, size, gsd):
        return self.image, None, self.global_to_pixel

    def crop(self, center_xy, heading_rad, size_m, *, gsd=None, crop_id=None):
        size_x, size_y = map(float, size_m)
        size = size_x, size_y
        gsd = self.output_gsd if gsd is None else float(gsd)
        def dimensions(gsd):
            return tuple(max(self.patch_size, math.ceil(x / gsd / self.patch_size) * self.patch_size) for x in size)
        w, h = dimensions(gsd)
        source = self._source(center_xy, heading_rad, size_m, gsd)
        if self.max_side is not None and max(w, h) > self.max_side:
            gsd *= max(w, h) / self.max_side
            w, h = dimensions(gsd)
        p2g = self._pixel_to_global(center_xy, heading_rad, gsd, h, w)
        image, support, g2p = source
        pixels = _transform(_transform(_pixels((h, w), self.image.device), p2g), g2p)
        sh, sw = image.shape[-2:]
        valid = ((pixels >= 0) & (pixels <= pixels.new_tensor((sw - 1, sh - 1)))).all(-1)
        if not self.use_valid_mask and support is None: valid = torch.ones_like(valid)
        if support is not None: valid &= _sample(support[None], pixels)[0] >= 1 - 1e-6
        identifier = self._next_crop_id if crop_id is None else int(crop_id)
        self._next_crop_id = max(self._next_crop_id, identifier + 1)
        center = torch.as_tensor(center_xy, device=self.image.device, dtype=torch.float64).clone()
        return SatelliteCrop(_sample(image, pixels), valid, center, float(heading_rad),
                             (w * gsd, h * gsd), gsd, p2g, torch.linalg.inv(p2g), identifier)

    def _points(self, points, message):
        points = torch.as_tensor(points, device=self.image.device, dtype=torch.float64).reshape(-1, 2)
        points = points[torch.isfinite(points).all(-1)]
        if len(points) == 0:
            raise ValueError(message)
        return points

    def crop_from_footprint(self, footprint_xy, heading_rad, *, gsd=None, extra_padding_m=0.):
        points = self._points(footprint_xy, 'footprint must contain finite XY points')
        rotation = self._rotation(heading_rad, device=points.device, dtype=points.dtype)
        local = points @ rotation
        low, high = local.amin(0), local.amax(0)
        extent = (high - low) * self.expansion_ratio + 2 * (self.padding_m + extra_padding_m)
        return self.crop(((low + high) * .5) @ rotation.T, heading_rad, extent.tolist(), gsd=gsd)

    def crop_from_pose(self, c2w, intrinsics, image_hw, ground_z=0., *, heading_rad=None, gsd=None, extra_padding_m=0.):
        pose, intrinsics = (torch.as_tensor(x, device=self.image.device, dtype=torch.float64) for x in (c2w, intrinsics))
        h, w = map(int, image_hw)
        corners = pose.new_tensor(((0., 0., 1.), (w - 1., 0., 1.), (w - 1., h - 1., 1.), (0., h - 1., 1.)))
        rays = torch.linalg.solve(intrinsics, corners.T).T @ pose[:3, :3].T
        camera = pose[:3, 3]
        distance = (float(ground_z) - camera[2]) / rays[:, 2]
        valid = torch.isfinite(distance) & (distance > 0) & torch.isfinite(rays).all(-1)
        if valid.sum() < 3:
            raise ValueError('camera rays do not intersect the requested ground plane in front of the camera')
        heading = float(torch.atan2(pose[1, 0], pose[0, 0])) if heading_rad is None else heading_rad
        return self.crop_from_footprint(camera[:2] + distance[valid, None] * rays[valid, :2], heading,
                                        gsd=gsd, extra_padding_m=extra_padding_m)

    def crop_from_points(self, points_xy, heading_rad, *, center_xy=None, gsd=None, quantile=.02):
        """Size the crop from robust point bounds, optionally centered on the overlap camera."""
        points = self._points(points_xy, 'no finite global point predictions available for crop update')
        rotation = self._rotation(heading_rad, device=points.device, dtype=points.dtype)
        if center_xy is not None:
            center_xy = torch.as_tensor(center_xy, device=points.device, dtype=points.dtype)
            points = points - center_xy
        bounds = torch.quantile(points @ rotation, points.new_tensor([quantile, 1 - quantile]), dim=0)
        if center_xy is None:
            return self.crop_from_footprint(bounds @ rotation.T, heading_rad, gsd=gsd)
        # Cover both sides even when the ground footprint is off the camera axis.
        extent = 2 * (bounds.abs().amax(0) * self.expansion_ratio + self.padding_m)
        return self.crop(center_xy, heading_rad, extent.tolist(), gsd=gsd)
