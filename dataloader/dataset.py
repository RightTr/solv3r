"""MovingDrone windows with noisy-prior local DOP crops."""
from collections import OrderedDict
from pathlib import Path
from random import Random
from zlib import crc32
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .map_noise import sequence_offsets
from .movingdrone import MovingDroneDataset
from terra3r.satellite import SatelliteCropManager
from terra3r.satellite.initializer import InitialPosePrior, PriorAssistedInitializer, crop_sample, roll_pitch_from_up


def target_points(targets):
    if 'world_points' in targets:
        points = targets['world_points'].double()
        valid = torch.isfinite(points).all(-1)
        if 'point_mask' in targets:
            valid = valid & targets['point_mask'].bool()
        return points, valid
    depth, intr, pose = targets['depth'].double(), targets['K'].double(), targets['absolute_poses'].double()
    _, h, w = depth.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float64),
                            torch.arange(w, device=depth.device, dtype=torch.float64), indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
    rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(intr), pixels)
    valid = torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        valid = valid & targets['depth_mask'].bool()
    local = rays * torch.where(valid, depth, torch.zeros_like(depth))[..., None]
    points = torch.einsum('nij,nhwj->nhwi', pose[:, :3, :3], local) + pose[:, None, None, :3, 3]
    return points, valid & torch.isfinite(points).all(-1)


def rasterize_relative_height(points, valid, crop, reference_z, *, pixels=None):
    """Max-pool valid heights, reusing the XY projection when available."""
    if pixels is None:
        pixels = crop.global_to_pixels(points[..., :2])
    heights = (points[..., 2] - reference_z) / crop.gsd
    keep = valid & crop.valid_pixels(pixels) & torch.isfinite(points).all(-1)
    return _height_raster(crop, pixels, heights, keep)


def _height_raster(crop, pixels, heights, valid):
    h, w = crop.hw
    keep = valid & torch.isfinite(heights)
    x, y = (pixels[keep] + .5).floor().long().unbind(-1)
    raster = heights.new_full((h * w,), -torch.inf)
    indices = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
    raster.scatter_reduce_(0, indices, heights[keep], reduce='amax')
    raster = raster.view(h, w)
    mask = torch.isfinite(raster) & crop.valid_mask.bool()
    return raster.masked_fill(~mask, 0.), mask


def _visible_tiles(crop, tile_size, corners):
    """Indices in the active token list intersected by any projected camera footprint."""
    # Work in tile units with integer coordinates at tile boundaries.
    polygons = (crop.global_to_pixels(corners) + .5) / tile_size
    cols = crop.hw[1] // tile_size
    centers = polygons.new_tensor([(s % cols + .5, s // cols + .5) for s in crop.tile_slots])
    # Separating axes of the tile square and the four edges of each camera footprint.
    edges = polygons.roll(-1, 1) - polygons
    normals = torch.stack((-edges[..., 1], edges[..., 0]), -1)
    axes = torch.cat((torch.eye(2, dtype=polygons.dtype).expand(len(polygons), -1, -1), normals), 1)
    bounds = polygons @ axes.transpose(1, 2)
    middle = centers @ axes.transpose(1, 2)
    radius = .5 * axes.abs().sum(-1)[:, None]
    hit = (middle + radius > bounds.amin(1, keepdim=True)) & (middle - radius < bounds.amax(1, keepdim=True))
    return hit.all(-1).any(0).nonzero().flatten().tolist()


class TerraDataset(Dataset):
    def __init__(self, paths, frames=8, stride=8, frame_step=1,
                 image_size=(252, 448), crop_max_side=1036, crop_jitter_patches=0,
                 satellite_resize_range=(1., 1.), frame_sampling=None,
                 full_dop_cache_size=2, xy_noise_std_m=20., heading_noise_std_deg=20.,
                 agl_relative_noise_std=.2, crop_expansion_ratio=1.3, crop_padding_m=10.,
                 crop_seed=None, ground_z=0., tilt_noise_std_deg=10., xy_noise_mode=None,
                 ou_sigma_m=5., ou_tau_s=5., tile_size=0, tile_gsd=.2, tile_angle_deg=0., tile_expand_prob=0.,
                 initial_padding_m=None, tile_min_coverage=.5):
        self.dataset = MovingDroneDataset(paths, output='training', mode='window',
                                          window_size=frames, stride=stride, frame_step=frame_step,
                                          image_size=image_size, satellite_crop_max_side=crop_max_side,
                                          satellite_crop_jitter_patches=crop_jitter_patches,
                                          frame_sampling=frame_sampling)
        self.satellite_resize_range = satellite_resize_range
        self.tile_options = dict(tile_size=tile_size, tile_gsd=tile_gsd, tile_angle_deg=tile_angle_deg,
                                 tile_min_coverage=tile_min_coverage)
        self.tile_expand_prob = tile_expand_prob
        self.crop_max_side = int(crop_max_side)
        self.crop_expansion_ratio, self.crop_padding_m = float(crop_expansion_ratio), float(crop_padding_m)
        self.initial_padding_m = initial_padding_m
        self.full_dop_cache_size = int(full_dop_cache_size)
        self.crop_seed = None if crop_seed is None else int(crop_seed)
        self._noise_seed = torch.initial_seed() if crop_seed is None else self.crop_seed
        self.xy_noise_mode, self.xy_noise_std_m = xy_noise_mode, float(xy_noise_std_m)
        self.ou_sigma_m, self.ou_tau_s = ou_sigma_m, ou_tau_s
        self.heading_noise_std_deg = float(heading_noise_std_deg)
        self.agl_relative_noise_std = float(agl_relative_noise_std)
        self.ground_z = float(ground_z)
        self.tilt_noise_std_deg = float(tilt_noise_std_deg)
        self._offsets, self._dop_cache = {}, OrderedDict()

    def __len__(self):
        return len(self.dataset)

    def _full_dop(self, path):
        """Read a full RGB DOP once per worker; never pre-crop from GT geometry."""
        cached = self._dop_cache.pop(path, None)
        if cached is None:
            with Image.open(path) as image:
                cached = torch.from_numpy(np.array(image.convert('RGB'), copy=True)).permute(2, 0, 1).float() / 255
        self._dop_cache[path] = cached
        while len(self._dop_cache) > self.full_dop_cache_size:
            self._dop_cache.popitem(last=False)
        return cached

    def __getitem__(self, index):
        return self.window_with_prior(index)[0]

    def _map_offset(self, sequence, frame, epoch):
        # Explicit legacy modes sample independent offsets in the initializer.
        if self.xy_noise_mode is not None:
            return None
        cached_epoch, offsets = self._offsets.get(sequence, (None, None))
        if cached_epoch != epoch:
            video = Path(sequence)
            identity = crc32(f'{video.parent.name}/{video.name}'.encode())
            offsets = sequence_offsets(
                self.dataset.sequence_frame_ids[video][-1] + 1, self.dataset.sequence_fps[video],
                seed=[self._noise_seed, identity, epoch], base_std_m=self.xy_noise_std_m,
                sigma_m=self.ou_sigma_m, tau_s=self.ou_tau_s)
            self._offsets[sequence] = epoch, offsets
        return offsets[frame]

    def window_with_prior(self, index, *, full_map=False):
        """Expose the exact initial crop and noisy prior for recursive evaluation."""
        epoch = 0
        if isinstance(index, tuple) and len(index) == 3:
            index, epoch = index[:2], index[2]
        sample = self.dataset[index]
        xmin, ymin, xmax, ymax = sample['satellite_dop_bounds'].tolist()
        h, w = sample['satellite_dop_size_hw'].tolist()
        # DOP bounds describe pixel edges; integer coordinates are centres.
        dx, dy = (xmax - xmin) / w, (ymax - ymin) / h
        low, high = self.satellite_resize_range
        factor = low + (high - low) * torch.rand(()).item() if low != high else low
        gsd = ((dx + dy) / 2) / factor
        source = self._full_dop(sample['satellite_dop_path'])
        pixel_to_global = torch.tensor(((dx, 0., xmin + .5 * dx),
                                        (0., -dy, ymax - .5 * dy),
                                        (0., 0., 1.)), dtype=torch.float64)
        manager = SatelliteCropManager(source, pixel_to_global, patch_size=14, output_gsd=gsd,
                                       expansion_ratio=self.crop_expansion_ratio, padding_m=self.crop_padding_m,
                                       max_side=self.crop_max_side, **self.tile_options)
        pose = sample['absolute_poses'][0]
        heading = float(torch.atan2(pose[1, 0], pose[0, 0]))
        roll, pitch = roll_pitch_from_up(pose[2, :3])
        prior = InitialPosePrior(pose[:2, 3], heading, roll, pitch,
                                 max(float(pose[2, 3]) - self.ground_z, 1e-3), sample['K'][0])
        sample_index = index[0] if isinstance(index, tuple) else index
        sample_seed = (int(torch.randint(0, 2**31 - 1, ())) if self.crop_seed is None
                       else self.crop_seed + epoch * len(self) + int(sample_index))
        # Sample independently of pose noise and the joint mask, reproducibly per window.
        if self.tile_expand_prob:
            rng = Random(sample_seed)
            if rng.random() < self.tile_expand_prob:
                manager.tile_extension = rng.choice(((-1, 0), (1, 0), (0, -1), (0, 1)))
        offset = self._map_offset(sample['sequence'], int(sample['frame_ids'][0]), epoch)
        initializer = PriorAssistedInitializer(
            manager, seed=sample_seed, xy_noise_std_m=self.xy_noise_std_m, xy_noise_mode=self.xy_noise_mode,
            heading_noise_std_deg=self.heading_noise_std_deg, tilt_noise_std_deg=self.tilt_noise_std_deg,
            agl_relative_noise_std=self.agl_relative_noise_std, ground_z=self.ground_z,
            initial_padding_m=self.initial_padding_m)
        initialization = initializer.initialize(prior, self.dataset.image_size, xy_offset_m=offset)
        crop = initialization.crop
        if crop is None:
            raise RuntimeError('Noisy-prior crop initialization failed')
        sample.update(crop_sample(sample['rgb'], crop, initialization.noisy_prior, manager.patch_size))
        if manager.tile_size:
            # Anchor relative motion to the noisy prior. Never select tiles from absolute GT positions.
            prefix = len(sample['rgb']) // 2
            poses = initialization.pose @ sample['poses'][:prefix].double()
            corners, valid = manager.ground_corners(poses, sample['K'][:prefix].double(),
                                                    self.dataset.image_size, self.ground_z)
            sample['prefix_tiles'] = _visible_tiles(crop, manager.tile_size, corners[valid.all(-1)])
        sample['satellite_gsd'] = torch.tensor(crop.gsd, dtype=torch.float32)
        sample['satellite_origin_xy'] = crop.pixels_to_global(torch.zeros(2))

        points, valid = target_points(sample)
        point_pixels = crop.global_to_pixels(points[..., :2])
        camera_pixels = crop.global_to_pixels(sample['absolute_poses'][:, :2, 3])
        sample['satellite_point_pixels'] = point_pixels.float()
        sample['satellite_camera_pixels'] = camera_pixels.float()
        point_mask = valid & crop.valid_pixels(point_pixels)
        heights = (points[..., 2] - pose[2, 3]) / crop.gsd
        sample['satellite_point_height_px'] = heights.float()
        height, mask = _height_raster(crop, point_pixels, heights, point_mask)
        sample.update(satellite_height_gt=height.float(), satellite_height_mask=mask)
        if full_map:
            # Shared evaluation support for trajectories that leave the first crop.
            def inside(xy):
                x, y = xy.unbind(-1)
                return (x >= xmin) & (x < xmax) & (y > ymin) & (y <= ymax)
            sample['camera_mask'] = inside(sample['absolute_poses'][:, :2, 3])
            sample['satellite_point_mask'] = valid & inside(points[..., :2])
        else:
            sample['camera_mask'] = crop.valid_pixels(camera_pixels)
            sample['satellite_point_mask'] = point_mask
        return sample, manager, initialization.noisy_prior


class AdjacentWindows(Dataset):
    """Consecutive indexed windows belonging to the same sequence."""
    def __init__(self, dataset, stride):
        self.dataset = dataset
        entries = dataset.dataset.index
        self.pairs = [(i - 1, i) for i in range(1, len(entries))
                      if entries[i - 1][0] == entries[i][0]
                      and entries[i][1][0] - entries[i - 1][1][0] == stride]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        previous, current = self.pairs[index]
        return self.dataset[previous], self.dataset[current]
