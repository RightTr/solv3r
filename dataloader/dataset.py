"""MovingDrone windows and their satellite crops for Terra3R."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .movingdrone import MovingDroneDataset
from terra3r.network.sah import resize_gsd, world_xy_to_pixels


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
                 satellite_resize_range=(1., 1.)):
        self.dataset = MovingDroneDataset(paths, output='training', mode='window',
                                          window_size=frames, stride=stride, frame_step=frame_step,
                                          image_size=image_size, satellite_crop_max_side=crop_max_side,
                                          satellite_crop_jitter_patches=crop_jitter_patches)
        self.satellite_resize_range = satellite_resize_range

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        left, top, right, bottom = sample['satellite_crop_box'].tolist()
        with Image.open(sample['satellite_dop_path']) as image:
            crop_image = image.crop((left, top, right, bottom)).convert('RGB')
            source_hw = (crop_image.height, crop_image.width)
            low, high = self.satellite_resize_range
            if low != 1. or high != 1.:
                factor = low + (high - low) * torch.rand(()).item()
                width = max(14, round(crop_image.width * factor / 14) * 14)
                height = max(14, round(crop_image.height * factor / 14) * 14)
                crop_image = crop_image.resize((width, height), Image.Resampling.BILINEAR)
            crop = np.array(crop_image, copy=True)
        sample['satellite'] = torch.from_numpy(crop).permute(2, 0, 1).float() / 255
        xmin, ymin, xmax, ymax = sample['satellite_dop_bounds']
        h, w = sample['satellite_dop_size_hw']
        dx, dy = (xmax - xmin) / (w - 1), (ymax - ymin) / (h - 1)
        gsd = resize_gsd(torch.stack((dx, dy)).float(), source_hw, sample['satellite'].shape[-2:])
        origin = torch.stack((xmin + (left - .5) * dx, ymax - (top - .5) * dy))
        points, valid = target_points(sample)
        sample['satellite_point_pixels'] = world_xy_to_pixels(
            points[..., :2], origin, gsd)
        sample['satellite_point_height_px'] = (points[..., 2] - sample['absolute_poses'][0, 2, 3]) / gsd.mean()
        sample['satellite_point_mask'] = valid
        sample['satellite_camera_pixels'] = world_xy_to_pixels(
            sample['absolute_poses'][:, :2, 3], origin, gsd)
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
