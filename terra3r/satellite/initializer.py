"""Pose priors for satellite cropping, with optional training noise."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from .crop_manager import SatelliteCrop, SatelliteCropManager

@dataclass(frozen=True)
class InitialPosePrior:
    xy: torch.Tensor
    heading: float
    roll: float
    pitch: float
    agl: float
    intrinsics: torch.Tensor

@dataclass(frozen=True)
class InitializationResult:
    success: bool
    crop: SatelliteCrop | None
    source: str
    confidence: float | None = None
    noisy_prior: InitialPosePrior | None = None

class PriorAssistedInitializer:
    """Choose a satellite crop from a prior; noise is opt-in for training."""
    def __init__(self, manager: SatelliteCropManager, *, seed=42, xy_noise_std_m=0.,
                 heading_noise_std_deg=0., agl_relative_noise_std=0.,
                 reference_tilt=(0., 0.), ground_z=0., initial_padding_m=None, xy_noise_mode="gaussian"):
        self.manager, self.ground_z = manager, float(ground_z)
        self.generator = torch.Generator(device='cpu').manual_seed(int(seed))
        self.xy_noise_mode = xy_noise_mode
        self.xy_noise_std_m, self.heading_noise_std = float(xy_noise_std_m), math.radians(float(heading_noise_std_deg))
        self.agl_relative_noise_std = float(agl_relative_noise_std)
        self.reference_tilt = tuple(float(x) for x in reference_tilt)
        self.initial_padding_m = 2 * self.xy_noise_std_m if initial_padding_m is None else float(initial_padding_m)

    def _normal(self, shape=()): return torch.randn(shape, generator=self.generator).item()

    @staticmethod
    def _rotation(heading, roll, pitch, *, device, dtype):
        def axis(angle, axis):
            c, s = math.cos(angle), math.sin(angle)
            if axis == 'z': return torch.tensor(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)), device=device, dtype=dtype)
            if axis == 'y': return torch.tensor(((c, 0., s), (0., 1., 0.), (-s, 0., c)), device=device, dtype=dtype)
            return torch.tensor(((1., 0., 0.), (0., c, -s), (0., s, c)), device=device, dtype=dtype)
        down_camera = torch.diag(torch.tensor((1., -1., -1.), device=device, dtype=dtype))
        return axis(heading, 'z') @ axis(pitch, 'y') @ axis(roll, 'x') @ down_camera

    def initialize(self, prior: InitialPosePrior, image_hw):
        xy = torch.as_tensor(prior.xy, device=self.manager.image.device, dtype=torch.float64)
        # One XY offset is shared by every UAV frame using this map crop.
        if self.xy_noise_mode == 'uniform':
            offset = (2 * torch.rand(2, generator=self.generator, dtype=torch.float64) - 1) * math.sqrt(3)
        else:
            offset = xy.new_tensor((self._normal(), self._normal()))
        xy = xy + offset.to(xy) * self.xy_noise_std_m
        heading = float(prior.heading) + self._normal() * self.heading_noise_std
        agl = max(1e-3, float(prior.agl) * (1 + self._normal() * self.agl_relative_noise_std))
        roll, pitch = self.reference_tilt
        pose = torch.eye(4, device=xy.device, dtype=xy.dtype)
        pose[:3, :3] = self._rotation(heading, roll, pitch, device=xy.device, dtype=xy.dtype)
        pose[:2, 3], pose[2, 3] = xy, self.ground_z + agl
        crop = self.manager.crop_from_pose(pose, prior.intrinsics, image_hw, self.ground_z,
                                           heading_rad=heading, extra_padding_m=self.initial_padding_m)
        noisy = InitialPosePrior(xy, heading, roll, pitch, agl, prior.intrinsics)
        return InitializationResult(True, crop, 'prior_assisted', None, noisy)
