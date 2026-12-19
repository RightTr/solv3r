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
    tile_ids: tuple = ()  # (row, column) in this DOP's fixed grid, in mosaic order
    tile_slots: tuple = ()  # linear indices of active tiles in the local rectangle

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
                 expansion_ratio=1.3, padding_m=10., use_valid_mask=True, max_side=None,
                 tile_size=0, tile_gsd=.2, tile_angle_deg=0.):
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
        self.tile_size = tile_size
        self.tile_extension = (0, 0)
        if tile_size:
            if tile_size < 0 or tile_size % patch_size or not math.isfinite(tile_gsd) or tile_gsd <= 0:
                raise ValueError('Tile size must be a positive patch multiple and GSD must be positive')
            self.output_gsd = tile_gsd
            self.tile_angle = math.radians(tile_angle_deg)
            self.tile_origin = _transform(self.image.new_tensor([-.5, -.5]), self.pixel_to_global)
            self.tile_axes = self._rotation(self.tile_angle, device=self.image.device, dtype=torch.float64)
            self.tile_axes[:, 1] *= -1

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
        if self.tile_size:
            return self._tile_crop(center_xy, heading_rad, size_m, crop_id)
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
        rgb, valid = self._sample_rect(source, p2g, h, w)
        return self._make_crop(rgb, valid, center_xy, heading_rad, gsd, p2g, crop_id)

    def _sample_rect(self, source, p2g, h, w):
        image, support, g2p = source
        pixels = _transform(_transform(_pixels((h, w), self.image.device), p2g), g2p)
        sh, sw = image.shape[-2:]
        valid = ((pixels >= 0) & (pixels <= pixels.new_tensor((sw - 1, sh - 1)))).all(-1)
        if not self.use_valid_mask and support is None: valid = torch.ones_like(valid)
        if support is not None: valid &= _sample(support[None], pixels)[0] >= 1 - 1e-6
        return _sample(image, pixels), valid

    def _make_crop(self, rgb, valid, center_xy, heading_rad, gsd, p2g, crop_id, ids=(), slots=()):
        h, w = valid.shape
        identifier = self._next_crop_id if crop_id is None else int(crop_id)
        self._next_crop_id = max(self._next_crop_id, identifier + 1)
        center = torch.as_tensor(center_xy, device=self.image.device, dtype=torch.float64).clone()
        return SatelliteCrop(rgb, valid, center, float(heading_rad), (w * gsd, h * gsd), gsd,
                             p2g, torch.linalg.inv(p2g), identifier, ids, slots)

    def _tile_crop(self, center_xy, heading_rad, size_m, crop_id):
        """Enclose all four rotated corners. Only the footprint rotates between windows."""
        origin, axes = self.tile_origin, self.tile_axes
        n, gsd, angle = self.tile_size, self.output_gsd, self.tile_angle
        side = n * gsd
        rotation = self._rotation(heading_rad, device=origin.device, dtype=origin.dtype)
        center = torch.as_tensor(center_xy, device=origin.device, dtype=origin.dtype)
        signs = origin.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        corners = center + (signs * origin.new_tensor(size_m) * .5) @ rotation.T
        grid = (corners - origin) @ axes / side
        # Avoid adding an adjacent tile for roundoff at a shared grid edge.
        low, high = (grid.amin(0) + 1e-10).floor().long(), (grid.amax(0) - 1e-10).ceil().long()
        # Training may add a single strip on one side of the fixed grid.
        left, top = low.tolist()
        right, bottom = high.tolist()
        dx, dy = self.tile_extension
        x0, y0 = left + min(dx, 0), top + min(dy, 0)
        cols, rows = right - left + abs(dx), bottom - top + abs(dy)
        # Separating axes: low/high already cover the grid axes. Test the two
        # footprint axes too, so an oblique swath doesn't activate its empty corners.
        reach = .5 * (origin.new_tensor(size_m) + side * (axes.T @ rotation).abs().sum(0))
        rgb = self.image.new_zeros((3, rows * n, cols * n))
        valid = torch.zeros((rows * n, cols * n), device=origin.device, dtype=torch.bool)
        ids, extended = [], False
        for r in range(y0, y0 + rows):
            for c in range(x0, x0 + cols):
                tile_center = origin + (origin.new_tensor([c + .5, r + .5]) * side) @ axes.T
                inside = left <= c < right and top <= r < bottom
                if inside and (((tile_center - center) @ rotation).abs() >= reach).any():
                    continue
                p2g = self._pixel_to_global(tile_center, angle, gsd, n, n)
                source = self._source(tile_center, angle, (side, side), gsd)
                image, mask = self._sample_rect(source, p2g, n, n)
                if not mask.any():
                    continue
                i, j = r - y0, c - x0
                rgb[:, i*n:(i+1)*n, j*n:(j+1)*n] = image
                valid[i*n:(i+1)*n, j*n:(j+1)*n] = mask
                ids.append((r, c))
                extended |= not inside
        if not ids:
            raise ValueError('No valid DOP tiles intersect the predicted footprint')
        if (dx or dy) and not extended:
            # A strip entirely outside the DOP must not move the crop centre.
            ys, xs = slice((top-y0)*n, (bottom-y0)*n), slice((left-x0)*n, (right-x0)*n)
            rgb, valid = rgb[:, ys, xs], valid[ys, xs]
            x0, y0, cols, rows = left, top, right - left, bottom - top
        slots = tuple((r - y0) * cols + c - x0 for r, c in ids)
        center = origin + (origin.new_tensor([x0 + cols / 2, y0 + rows / 2]) * side) @ axes.T
        p2g = self._pixel_to_global(center, angle, gsd, rows * n, cols * n)
        return self._make_crop(rgb, valid, center, angle, gsd, p2g, crop_id, tuple(ids), slots)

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

    @staticmethod
    def ground_corners(pose, intrinsics, image_hw, ground_z):
        """Intersect the four image corners with the ground for one or more cameras."""
        h, w = map(int, image_hw)
        corners = pose.new_tensor(((0., 0., 1.), (w - 1., 0., 1.), (w - 1., h - 1., 1.), (0., h - 1., 1.)))
        rays = (pose[..., :3, :3] @ torch.linalg.solve(intrinsics, corners.T)).transpose(-1, -2)
        camera = pose[..., None, :3, 3]
        distance = (float(ground_z) - camera[..., 2]) / rays[..., 2]
        valid = torch.isfinite(distance) & (distance > 0) & torch.isfinite(rays).all(-1)
        return camera[..., :2] + distance[..., None] * rays[..., :2], valid

    def crop_from_pose(self, c2w, intrinsics, image_hw, ground_z=0., *, heading_rad=None, gsd=None, extra_padding_m=0.):
        pose, intrinsics = (torch.as_tensor(x, device=self.image.device, dtype=torch.float64) for x in (c2w, intrinsics))
        corners, valid = self.ground_corners(pose, intrinsics, image_hw, ground_z)
        if valid.sum() < (4 if self.tile_size else 3):
            raise ValueError('camera rays do not intersect the requested ground plane in front of the camera')
        heading = float(torch.atan2(pose[1, 0], pose[0, 0])) if heading_rad is None else heading_rad
        return self.crop_from_footprint(corners[valid], heading,
                                        gsd=gsd, extra_padding_m=extra_padding_m)

    def crop_from_points(self, points_xy, heading_rad, *, center_xy=None, gsd=None, quantile=.02):
        """Size the crop from robust point bounds, optionally centered on the overlap camera."""
        points = self._points(points_xy, 'no finite global point predictions available for crop update')
        if self.tile_size:
            if center_xy is not None:
                points = torch.cat((points, torch.as_tensor(center_xy).to(points).reshape(1, 2)))
            return self.crop_from_footprint(points, heading_rad, gsd=gsd)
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
