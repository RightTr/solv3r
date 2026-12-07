"""MovingDrone windows and their satellite crops for Terra3R."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .movingdrone import MovingDroneDataset


class TerraDataset(Dataset):
    def __init__(self, paths, frames=8, stride=8, frame_step=1,
                 image_size=(252, 448), crop_max_side=1036, crop_jitter_patches=0):
        self.dataset = MovingDroneDataset(paths, output='training', mode='window',
                                          window_size=frames, stride=stride, frame_step=frame_step,
                                          image_size=image_size, satellite_crop_max_side=crop_max_side,
                                          satellite_crop_jitter_patches=crop_jitter_patches)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        left, top, right, bottom = sample['satellite_crop_box'].tolist()
        with Image.open(sample['satellite_dop_path']) as image:
            crop = np.array(image.crop((left, top, right, bottom)).convert('RGB'), copy=True)
        sample['satellite'] = torch.from_numpy(crop).permute(2, 0, 1).float() / 255
        xmin, ymin, xmax, ymax = sample['satellite_dop_bounds']
        h, w = sample['satellite_dop_size_hw']
        dx, dy = (xmax - xmin) / (w - 1), (ymax - ymin) / (h - 1)
        sample['satellite_bounds'] = torch.stack((xmin + left * dx, ymax - (bottom - 1) * dy,
                                                   xmin + (right - 1) * dx, ymax - top * dy))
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
