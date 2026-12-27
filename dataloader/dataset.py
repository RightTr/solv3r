"""MovingDrone windows with noisy-prior local DOP crops."""
from collections import OrderedDict
from random import Random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from terra3r.network.cameras import pixel_grid, unproject_depth, valid_depth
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
    pose = targets['absolute_poses'].double()
    depth = targets['depth'].double()
    valid = valid_depth(depth, targets.get('depth_mask'))
    local, _, _ = unproject_depth(depth, targets['K'].double(), valid, pixel_grid(depth))
    points = torch.einsum('nij,nhwj->nhwi', pose[:, :3, :3], local) + pose[:, None, None, :3, 3]
    return points, valid & torch.isfinite(points).all(-1)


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


class TerraDataset(Dataset):
    def __init__(self, paths, frames=8, stride=8, frame_step=1,
                 image_size=(252, 448), crop_max_side=1036,
                 full_dop_cache_size=2, xy_noise_max_m=20., heading_noise_max_deg=20.,
                 agl_relative_noise_max=.2, crop_expansion_ratio=1.3, crop_padding_m=10.,
                 crop_seed=None, ground_z=0., tilt_noise_max_deg=10.,
                 tile_size=252, tile_gsd=.2, tile_angle_deg=0.,
                 initial_padding_m=None, tile_min_coverage=0., tile_gsd_range=None, dual_gsd_probability=0.):
        self.dataset = MovingDroneDataset(paths, output='training', mode='window',
                                          window_size=frames, stride=stride, frame_step=frame_step,
                                          image_size=image_size)
        self.tile_gsd, self.tile_gsd_range = tile_gsd, tile_gsd_range
        self.tile_options = dict(tile_size=tile_size, tile_angle_deg=tile_angle_deg, tile_min_coverage=tile_min_coverage,
                                 expansion_ratio=float(crop_expansion_ratio), padding_m=float(crop_padding_m),
                                 max_side=int(crop_max_side))
        self.dual_gsd_probability = dual_gsd_probability
        self.training_noise_weights = None
        self.prior_options = dict(xy_noise_max_m=float(xy_noise_max_m), heading_noise_max_deg=float(heading_noise_max_deg),
                                  tilt_noise_max_deg=float(tilt_noise_max_deg), initial_padding_m=initial_padding_m,
                                  agl_relative_noise_max=float(agl_relative_noise_max))
        self.full_dop_cache_size = int(full_dop_cache_size)
        self.crop_seed = None if crop_seed is None else int(crop_seed)
        self.ground_z = float(ground_z)
        self._dop_cache = OrderedDict()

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
        result = self.window_with_prior(index)
        if result is not None:
            return result[0]

        # Only training can skip an empty crop. Never draw the same window twice.
        original, frames, seed, max_step = index
        rng = Random(seed)
        for other in rng.sample(range(len(self) - 1), min(4, len(self) - 1)):
            replacement = other + int(other >= original)
            result = self.window_with_prior((replacement, frames, seed - original + replacement, max_step))
            if result is not None:
                return result[0]
        raise ValueError(f'No usable training window for index={original}, seed={seed}')

    def window_with_prior(self, index, *, full_map=False):
        """Expose the exact initial crop and noisy prior for recursive evaluation."""
        sample = self.dataset[index]
        training = isinstance(index, tuple) and len(index) == 4
        if training:
            sample_seed = index[2]
        elif self.crop_seed is None:
            sample_seed = int(torch.randint(0, 2**31 - 1, ()))
        else:
            sample_seed = self.crop_seed + (index[0] if isinstance(index, tuple) else index)
        manager, crop, noisy_prior = self.initial_crop(sample, sample_seed, training=training)
        if crop is None:
            if training:
                return None
            raise RuntimeError('Noisy-prior crop initialization failed')
        self.supervise_crop(sample, manager, crop, noisy_prior, full_map=full_map,
                            pair_seed=sample_seed if training else None)
        return sample, manager, noisy_prior

    def initial_crop(self, sample, sample_seed, *, training=False):
        initializer = self.crop_initializer(sample, sample_seed)
        pose = sample['absolute_poses'][0]
        heading = float(torch.atan2(pose[1, 0], pose[0, 0]))
        roll, pitch = roll_pitch_from_up(pose[2, :3])
        prior = InitialPosePrior(pose[:2, 3], heading, roll, pitch,
                                 max(float(pose[2, 3]) - self.ground_z, 1e-3), sample['K'][0])
        mode = 'all'
        if training and self.training_noise_weights:
            modes = ('xy', 'yaw', 'agl', 'tilt', 'all', 'clean')
            mode = Random(f'noise:{sample_seed}').choices(modes, self.training_noise_weights)[0]
        crop, prior = initializer.initialize(prior, sample['rgb'].shape[-2:], validation=not training, mode=mode)
        return initializer.manager, crop, prior

    def crop_initializer(self, sample, sample_seed):
        """Share one map and one seeded noise generator across a clip."""
        xmin, ymin, xmax, ymax = sample['satellite_dop_bounds'].tolist()
        h, w = sample['satellite_dop_size_hw'].tolist()
        # DOP bounds describe pixel edges; integer coordinates are centres.
        dx, dy = (xmax - xmin) / w, (ymax - ymin) / h
        source = self._full_dop(sample['satellite_dop_path'])
        pixel_to_global = torch.tensor(((dx, 0., xmin + .5 * dx),
                                        (0., -dy, ymax - .5 * dy),
                                        (0., 0., 1.)), dtype=torch.float64)
        # Resample the original DOP directly onto one fixed grid per clip, including DINO context.
        gsd = self.tile_gsd
        if self.tile_gsd_range is not None:
            gsd = Random(f'gsd:{sample_seed}').uniform(*self.tile_gsd_range)
        manager = SatelliteCropManager(source, pixel_to_global, tile_gsd=gsd, **self.tile_options)
        return PriorAssistedInitializer(manager, seed=sample_seed, ground_z=self.ground_z, **self.prior_options)

    def supervise_crop(self, sample, manager, crop, noisy_prior, *, full_map=False, pair_seed=None):
        pose = sample['absolute_poses'][0]
        sample.update(crop_sample(sample['rgb'], crop, noisy_prior, manager.patch_size))
        sample['agl_gt_px'] = (pose[2, 3] - self.ground_z).float().clamp_min(1e-3) / crop.gsd
        sample['satellite_gsd'] = torch.tensor(crop.gsd, dtype=torch.float32)
        sample['satellite_axes_xy'] = (crop.global_to_pixel[:2, :2] * crop.gsd).float()
        sample['satellite_origin_xy'] = crop.pixels_to_global(torch.zeros(2))

        # Resample the same requested footprint from the source DOP, never from the first mosaic.
        if (pair_seed is not None and self.tile_gsd_range and
                Random(f'pair:{pair_seed}').random() < self.dual_gsd_probability):
            low, high = self.tile_gsd_range
            # A half-range shift preserves the uniform marginal and separates the two scales.
            other_gsd = crop.gsd + (high - low) * (.5 if crop.gsd < (low + high) / 2 else -.5)
            other = SatelliteCropManager(manager.image, manager.pixel_to_global, tile_gsd=other_gsd, **self.tile_options)
            paired = other.crop(*crop.request)
            if paired is not None and other_gsd != crop.gsd:
                sample['paired_crop'] = paired
                sample['paired_prior'] = noisy_prior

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
            xmin, ymin, xmax, ymax = sample['satellite_dop_bounds'].tolist()
            def inside(xy):
                x, y = xy.unbind(-1)
                return (x >= xmin) & (x < xmax) & (y > ymin) & (y <= ymax)
            sample['camera_mask'] = inside(sample['absolute_poses'][:, :2, 3])
            sample['satellite_point_mask'] = valid & inside(points[..., :2])
        else:
            sample['camera_mask'] = crop.valid_pixels(camera_pixels)
            sample['satellite_point_mask'] = point_mask
