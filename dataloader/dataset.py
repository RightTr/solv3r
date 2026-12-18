"""Independent MovingDrone windows with noisy-prior local DOP crops."""
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .movingdrone import MovingDroneDataset
from terra3r.satellite import SatelliteCropManager, PriorAssistedInitializer, InitialPosePrior


def target_points(targets):
    if 'world_points' in targets:
        points = targets['world_points'].float()
        valid = torch.isfinite(points).all(-1)
        if 'point_mask' in targets:
            valid = valid & targets['point_mask'].bool()
        return points, valid
    depth, intr, pose = targets['depth'].float(), targets['K'].float(), targets['absolute_poses'].float()
    _, h, w = depth.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                            torch.arange(w, device=depth.device, dtype=torch.float32), indexing='ij')
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
    rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(intr), pixels)
    valid = torch.isfinite(depth) & (depth > 0)
    if 'depth_mask' in targets:
        valid = valid & targets['depth_mask'].bool()
    local = rays * torch.where(valid, depth, torch.zeros_like(depth))[..., None]
    points = torch.einsum('nij,nhwj->nhwi', pose[:, :3, :3], local) + pose[:, None, None, :3, 3]
    return points, valid & torch.isfinite(points).all(-1)


def rasterize_relative_height(points, valid, crop, reference_z):
    """Rasterize observed world-Z values into a rotated crop with max pooling."""
    height, width = crop.hw
    pixels = crop.global_to_pixels(points[..., :2])
    inside = valid & torch.isfinite(points).all(-1) & crop.valid_pixels(pixels)
    xy = pixels.reshape(-1, 2)
    values = ((points[..., 2] - reference_z) / crop.gsd).reshape(-1)
    inside = inside.reshape(-1)
    xy = torch.where(torch.isfinite(xy), xy, 0.)
    x = (xy[:, 0] + .5).floor().long().clamp(0, width - 1)
    y = (xy[:, 1] + .5).floor().long().clamp(0, height - 1)
    keep = inside & torch.isfinite(values)
    raster = values.new_full((height * width,), -torch.inf)
    if keep.any():
        raster.scatter_reduce_(0, y[keep] * width + x[keep], values[keep], reduce='amax', include_self=True)
    mask = torch.isfinite(raster).reshape(height, width) & crop.valid_mask.bool()
    return torch.where(mask, raster.reshape(height, width), torch.zeros_like(raster).reshape(height, width)), mask

class TerraDataset(Dataset):
    def __init__(self, paths, frames=8, stride=8, frame_step=1,
                 image_size=(252, 448), crop_max_side=1036, crop_jitter_patches=0,
                 satellite_resize_range=(1., 1.), frame_sampling=None,
                 full_dop_cache_size=2, xy_noise_std_m=10., heading_noise_std_deg=10.,
                 agl_relative_noise_std=.2, crop_expansion_ratio=1.3, crop_padding_m=10.,
                 crop_seed=None, ground_z=0., reference_tilt_deg=(0., 0.)):
        self.dataset = MovingDroneDataset(paths, output='training', mode='window',
                                          window_size=frames, stride=stride, frame_step=frame_step,
                                          image_size=image_size, satellite_crop_max_side=crop_max_side,
                                          satellite_crop_jitter_patches=crop_jitter_patches,
                                          frame_sampling=frame_sampling)
        self.satellite_resize_range = satellite_resize_range
        self.crop_max_side = int(crop_max_side)
        self.full_dop_cache_size = int(full_dop_cache_size)
        self.xy_noise_std_m = float(xy_noise_std_m)
        self.heading_noise_std_deg = float(heading_noise_std_deg)
        self.agl_relative_noise_std = float(agl_relative_noise_std)
        self.crop_expansion_ratio = float(crop_expansion_ratio)
        self.crop_padding_m = float(crop_padding_m)
        self.crop_seed = None if crop_seed is None else int(crop_seed)
        self.ground_z = float(ground_z)
        self.reference_tilt = tuple(float(value) * torch.pi / 180 for value in reference_tilt_deg)
        if len(self.reference_tilt) != 2:
            raise ValueError('reference_tilt_deg must contain roll and pitch')
        self._dop_cache = OrderedDict()
        self._dsm_cache = OrderedDict()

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

    def _crop_dsm(self, sample, crop):
        sequence = Path(sample['sequence'])
        path = sequence / 'dsm_dop_view.npz'
        if not path.is_file():
            path = sequence / 'dsm.npz'
        key = path.resolve()
        cached = self._dsm_cache.pop(key, None)
        if cached is None:
            with np.load(path) as raster:
                height = torch.from_numpy(raster['height'].astype(np.float32, copy=False))
                bounds = raster['bounds'].tolist()
            valid = torch.isfinite(height) & (height > -9000)
            cached = torch.stack((torch.where(valid, height, 0.), valid.float())), bounds
        self._dsm_cache[key] = cached
        while len(self._dsm_cache) > self.full_dop_cache_size:
            self._dsm_cache.popitem(last=False)
        values, (left, bottom, right, top) = cached
        rows, cols = torch.meshgrid(torch.arange(crop.hw[0], dtype=torch.float32),
                                    torch.arange(crop.hw[1], dtype=torch.float32), indexing='ij')
        xy = crop.pixels_to_global(torch.stack((cols, rows), dim=-1))
        x = (xy[..., 0] - left) / (right - left)
        y = (top - xy[..., 1]) / (top - bottom)
        grid = (2 * torch.stack((x, y), dim=-1) - 1)[None]
        # The aligned export shares the RGB grid, including its endpoint convention.
        aligned = path.name == 'dsm_dop_view.npz'
        dsm, support = F.grid_sample(values[None], grid, align_corners=aligned, padding_mode='border')[0]
        mask = crop.valid_mask & (support > .9999) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
        return dsm, mask

    def __getitem__(self, index):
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
                                        (0., 0., 1.)), dtype=torch.float32)
        manager = SatelliteCropManager(source, pixel_to_global, patch_size=14, output_gsd=gsd,
                                       expansion_ratio=self.crop_expansion_ratio, padding_m=self.crop_padding_m,
                                       max_side=self.crop_max_side)
        pose = sample['absolute_poses'][0]
        heading = float(torch.atan2(pose[1, 0], pose[0, 0]))
        prior = InitialPosePrior(pose[:2, 3], heading, 0., 0.,
                                 max(float(pose[2, 3]) - self.ground_z, 1e-3), sample['K'][0])
        sample_index = index[0] if isinstance(index, tuple) else index
        sample_seed = int(torch.randint(0, 2**31 - 1, ())) if self.crop_seed is None else self.crop_seed + int(sample_index)
        initializer = PriorAssistedInitializer(
            manager, seed=sample_seed, xy_noise_std_m=self.xy_noise_std_m,
            heading_noise_std_deg=self.heading_noise_std_deg,
            agl_relative_noise_std=self.agl_relative_noise_std, ground_z=self.ground_z,
            reference_tilt=self.reference_tilt)
        initialization = initializer.initialize(prior, self.dataset.image_size)
        crop = initialization.crop
        if crop is None:
            raise RuntimeError('Noisy-prior crop initialization failed')
        sample['satellite_gsd'] = torch.tensor(crop.gsd, dtype=torch.float32)
        sample['satellite'] = crop.image
        sample['satellite_crop'] = crop
        sample['satellite_origin_xy'] = crop.pixels_to_global(torch.zeros(2))
        # Only the noisy position is an initial alignment prior.  All other
        # terms stay deliberately uninformative and are solved by SAH.
        translation = crop.global_to_pixels(initialization.noisy_prior.xy)
        sample['alignment_init'] = crop.image.new_tensor(
            (0., 0., 1., 1., 0., float(torch.log(torch.tensor(256.))), translation[0], translation[1]))
        patch_mask = F.max_pool2d(crop.valid_mask.float()[None, None], kernel_size=14, stride=14)[0, 0] > 0
        sample['satellite_patch_mask'] = patch_mask.reshape(-1)
        points, valid = target_points(sample)
        point_pixels = crop.global_to_pixels(points[..., :2])
        sample['satellite_point_pixels'] = point_pixels
        sample['satellite_point_height_px'] = (points[..., 2] - sample['absolute_poses'][0, 2, 3]) / crop.gsd
        sample['satellite_point_mask'] = valid & crop.valid_pixels(point_pixels)
        height_gt, height_mask = rasterize_relative_height(
            points, valid, crop, sample['absolute_poses'][0, 2, 3])
        sample['satellite_height_gt'] = height_gt
        sample['satellite_height_mask'] = height_mask
        sample['satellite_camera_pixels'] = crop.global_to_pixels(sample['absolute_poses'][:, :2, 3])
        camera_pixels = sample['satellite_camera_pixels']
        sample['camera_mask'] = crop.valid_pixels(camera_pixels)
        return sample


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
