"""MovingDrone windows and their satellite crops for Terra3R."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .movingdrone import MovingDroneDataset
from .dsm_targets import surface_samples
from terra3r.network.sah import world_xy_to_pixels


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
                 satellite_resize_range=(1., 1.), dsm=None, frame_sampling=None):
        self.dataset = MovingDroneDataset(paths, output='training', mode='window',
                                          window_size=frames, stride=stride, frame_step=frame_step,
                                          image_size=image_size, satellite_crop_max_side=crop_max_side,
                                          satellite_crop_jitter_patches=crop_jitter_patches,
                                          frame_sampling=frame_sampling)
        self.satellite_resize_range = satellite_resize_range
        self.dsm = dsm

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
        sample['satellite_resize_factor'] = torch.tensor(factor, dtype=torch.float64)
        gsd = ((dx + dy) / 2) / factor
        sample['satellite_gsd'] = torch.tensor(gsd, dtype=torch.float32)
        max_pixels = self.dataset.satellite_crop_max_side // 14 * 14
        sat_w = min(max_pixels, max(14, int(source_w * dx / gsd) // 14 * 14))
        sat_h = min(max_pixels, max(14, int(source_h * dy / gsd) // 14 * 14))
        offset_x = (source_w - sat_w * gsd / dx) / 2
        offset_y = (source_h - sat_h * gsd / dy) / 2
        xs = 2 * (offset_x + (torch.arange(sat_w) + .5) * gsd / dx) / source_w - 1
        ys = 2 * (offset_y + (torch.arange(sat_h) + .5) * gsd / dy) / source_h - 1
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        sample['satellite'] = F.grid_sample(source[None], torch.stack((xx, yy), -1)[None],
                                             mode='bilinear', align_corners=False)[0]
        # Pixel (0, 0) is the first output pixel's center, not the crop edge.
        origin = torch.tensor((xmin + (left - .5 + offset_x) * dx + .5 * gsd,
                               ymax - (top - .5 + offset_y) * dy - .5 * gsd), dtype=torch.float32)
        sample['satellite_origin_xy'] = origin
        points, valid = target_points(sample)
        point_pixels = world_xy_to_pixels(points[..., :2], origin, gsd)
        if self.dsm is not None:
            uv, z = surface_samples(point_pixels, points[..., 2], valid, (sat_h, sat_w), **self.dsm)
            sample['dsm_sample_pixels'] = uv
            sample['dsm_sample_height_m'] = z
            sample['dsm_sample_mask'] = torch.ones_like(z, dtype=torch.bool)
        sample['satellite_point_pixels'] = point_pixels
        sample['satellite_point_height_px'] = (points[..., 2] - sample['absolute_poses'][0, 2, 3]) / gsd
        sample['satellite_point_mask'] = (valid & torch.isfinite(point_pixels).all(-1)
                                          & (point_pixels[..., 0] >= 0) & (point_pixels[..., 0] < sat_w)
                                          & (point_pixels[..., 1] >= 0) & (point_pixels[..., 1] < sat_h))
        sample['satellite_camera_pixels'] = world_xy_to_pixels(
            sample['absolute_poses'][:, :2, 3], origin, gsd)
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
