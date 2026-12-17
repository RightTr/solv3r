"""MovingDrone windows and their satellite crops for Terra3R."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .movingdrone import MovingDroneDataset
from terra3r.satellite import SatelliteCropManager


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

class TerraDataset(Dataset):
    def __init__(self, paths, frames=8, stride=8, frame_step=1,
                 image_size=(252, 448), crop_max_side=1036, crop_jitter_patches=0,
                 satellite_resize_range=(1., 1.), frame_sampling=None):
        self.dataset = MovingDroneDataset(paths, output='training', mode='window',
                                          window_size=frames, stride=stride, frame_step=frame_step,
                                          image_size=image_size, satellite_crop_max_side=crop_max_side,
                                          satellite_crop_jitter_patches=crop_jitter_patches,
                                          frame_sampling=frame_sampling)
        self.satellite_resize_range = satellite_resize_range

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        left, top, right, bottom = sample['satellite_crop_box'].tolist()
        with Image.open(sample['satellite_dop_path']) as image:
            crop_image = image.crop((left, top, right, bottom)).convert('RGB')
            source_h, source_w = crop_image.height, crop_image.width
            source = torch.from_numpy(np.array(crop_image, copy=True)).permute(2, 0, 1).float() / 255
        xmin, ymin, xmax, ymax = sample['satellite_dop_bounds'].tolist()
        h, w = sample['satellite_dop_size_hw'].tolist()
        dx, dy = (xmax - xmin) / (w - 1), (ymax - ymin) / (h - 1)
        low, high = self.satellite_resize_range
        factor = low + (high - low) * torch.rand(()).item() if low != high else low
        gsd = ((dx + dy) / 2) / factor
        sample['satellite_gsd'] = torch.tensor(gsd, dtype=torch.float32)
        max_pixels = self.dataset.satellite_crop_max_side // 14 * 14
        # The local source is deliberately bounded by the GT-safe crop box;
        # rotated output corners outside it become invalid satellite patches.
        pixel_to_global = torch.tensor(((dx, 0., xmin + left * dx),
                                        (0., -dy, ymax - top * dy),
                                        (0., 0., 1.)), dtype=torch.float32)
        manager = SatelliteCropManager(source, pixel_to_global, patch_size=14, output_gsd=gsd)
        center_pixels = torch.tensor(((source_w - 1) / 2, (source_h - 1) / 2))
        center_xy = manager.pixel_to_global @ torch.tensor((center_pixels[0], center_pixels[1], 1.))
        # Align the crop to the first camera's horizontal heading.  Its metric
        # dimensions are capped before sampling, so every emitted side remains
        # patch-aligned and no larger than the configured satellite maximum.
        heading = torch.atan2(sample['absolute_poses'][0, 1, 0], sample['absolute_poses'][0, 0, 0])
        size_m = (min(source_w * dx, max_pixels * gsd), min(source_h * dy, max_pixels * gsd))
        crop = manager.crop(center_xy[:2], heading, size_m, gsd=gsd)
        sample['satellite'] = crop.image
        sample['satellite_crop'] = crop
        sample['satellite_origin_xy'] = crop.pixels_to_global(torch.zeros(2))
        sat_h, sat_w = crop.hw
        patch_mask = F.max_pool2d(crop.valid_mask.float()[None, None], kernel_size=14, stride=14)[0, 0] > 0
        sample['satellite_patch_mask'] = patch_mask.reshape(-1)
        points, valid = target_points(sample)
        point_pixels = crop.global_to_pixels(points[..., :2])
        sample['satellite_point_pixels'] = point_pixels
        sample['satellite_point_height_px'] = (points[..., 2] - sample['absolute_poses'][0, 2, 3]) / gsd
        sample['satellite_point_mask'] = (valid & torch.isfinite(point_pixels).all(-1)
                                          & (point_pixels[..., 0] >= 0) & (point_pixels[..., 0] < sat_w)
                                          & (point_pixels[..., 1] >= 0) & (point_pixels[..., 1] < sat_h))
        sample['satellite_camera_pixels'] = crop.global_to_pixels(sample['absolute_poses'][:, :2, 3])
        camera_pixels = sample['satellite_camera_pixels']
        sample['camera_mask'] = (torch.isfinite(camera_pixels).all(-1)
                                 & (camera_pixels[:, 0] >= 0) & (camera_pixels[:, 0] < sat_w)
                                 & (camera_pixels[:, 1] >= 0) & (camera_pixels[:, 1] < sat_h))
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
