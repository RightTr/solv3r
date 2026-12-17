"""Causal first-crop initializers; retrieval is deliberately external."""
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
    alignment_prior: torch.Tensor | None = None
    noisy_prior: InitialPosePrior | None = None


class PriorAssistedInitializer:
    """OrthoSLAM-style noisy prior used only to choose the first satellite crop."""
    def __init__(self, manager: SatelliteCropManager, *, seed=42, xy_noise_std_m=10.,
                 heading_noise_std_deg=10., agl_relative_noise_std=.2,
                 reference_tilt=(0., 0.), ground_z=0., initial_padding_m=None):
        self.manager = manager
        self.generator = torch.Generator(device='cpu').manual_seed(int(seed))
        self.xy_noise_std_m = float(xy_noise_std_m)
        self.heading_noise_std = math.radians(float(heading_noise_std_deg))
        self.agl_relative_noise_std = float(agl_relative_noise_std)
        self.reference_tilt = tuple(float(x) for x in reference_tilt)
        self.ground_z = float(ground_z)
        self.initial_padding_m = (2 * self.xy_noise_std_m if initial_padding_m is None
                                  else float(initial_padding_m))

    def _normal(self, shape=()):
        return torch.randn(shape, generator=self.generator).item()

    @staticmethod
    def _rotation(heading, roll, pitch, *, device, dtype):
        def axis(angle, axis):
            c, s = math.cos(angle), math.sin(angle)
            if axis == 'z': return torch.tensor(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)), device=device, dtype=dtype)
            if axis == 'y': return torch.tensor(((c, 0., s), (0., 1., 0.), (-s, 0., c)), device=device, dtype=dtype)
            return torch.tensor(((1., 0., 0.), (0., c, -s), (0., s, c)), device=device, dtype=dtype)
        # Camera +Z looks down at zero tilt; roll/pitch use the reference tilt.
        down_camera = torch.diag(torch.tensor((1., -1., -1.), device=device, dtype=dtype))
        return axis(heading, 'z') @ axis(pitch, 'y') @ axis(roll, 'x') @ down_camera

    def initialize(self, prior: InitialPosePrior, image_hw):
        xy = torch.as_tensor(prior.xy, device=self.manager.image.device, dtype=torch.float32)
        xy = xy + xy.new_tensor((self._normal(), self._normal())) * self.xy_noise_std_m
        heading = float(prior.heading) + self._normal() * self.heading_noise_std
        agl = max(1e-3, float(prior.agl) * (1 + self._normal() * self.agl_relative_noise_std))
        roll, pitch = self.reference_tilt
        pose = torch.eye(4, device=xy.device, dtype=xy.dtype)
        pose[:3, :3] = self._rotation(heading, roll, pitch, device=xy.device, dtype=xy.dtype)
        pose[:3, 3] = torch.stack((xy[0], xy[1], xy.new_tensor(self.ground_z + agl)))
        crop = self.manager.crop_from_pose(pose, prior.intrinsics, image_hw, self.ground_z, heading_rad=heading,
                                           extra_padding_m=self.initial_padding_m)
        # The first canonical camera centre is the vertical origin.  It maps to
        # the noisy global prior in the local crop, while scale remains the
        # conservative learned/default SAH scale.
        translation = crop.global_to_pixels(xy)
        alignment_prior = xy.new_tensor((0., 0., 1., 1., 0., math.log(256.), translation[0], translation[1]))
        noisy = InitialPosePrior(xy, heading, roll, pitch, agl, prior.intrinsics)
        return InitializationResult(True, crop, 'prior_assisted', None, alignment_prior, noisy)
