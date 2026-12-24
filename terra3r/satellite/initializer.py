"""Pose priors for satellite cropping, with optional training noise."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from .crop_manager import SatelliteCrop, SatelliteCropManager


@dataclass(frozen=True)
class InitialPosePrior:
    xy: torch.Tensor
    heading: float
    roll: float
    pitch: float
    agl: float
    intrinsics: torch.Tensor

    @property
    def up(self):
        """World +Z in camera coordinates for Rz(heading) Ry(pitch) Rx(roll) diag(1,-1,-1)."""
        cp = math.cos(self.pitch)
        return -math.sin(self.pitch), -cp * math.sin(self.roll), -cp * math.cos(self.roll)


def roll_pitch_from_up(up):
    x, y, z = up.tolist()
    return math.atan2(-y, -z), math.atan2(-x, math.hypot(y, z))


def crop_sample(images, crop, prior, patch_size):
    device = images.device
    translation = crop.global_to_pixels(prior.xy).tolist()
    yaw = crop.heading_rad - prior.heading
    up = prior.up
    if abs(up[0]) >= .9:
        # satellite_axes uses camera Y as the horizontal reference at steep pitch.
        yaw -= math.atan2(-math.cos(prior.roll), -math.sin(prior.pitch) * math.sin(prior.roll))
    initial = images.new_tensor((*up, math.cos(yaw), math.sin(yaw), math.log(256.), *translation))
    mask = F.max_pool2d(crop.valid_mask[None, None].float(), patch_size, patch_size)[0, 0] > 0
    return {'rgb': images, 'satellite': crop.image.to(device), 'satellite_crop': crop,
            'satellite_context': crop.context.to(device),
            'tile_ids': crop.tile_ids, 'tile_slots': crop.tile_slots,
            'satellite_gsd': crop.gsd,
            'satellite_patch_mask': mask.flatten().to(device), 'alignment_init': initial}


class PriorAssistedInitializer:
    """Choose a satellite crop from a prior; noise is opt-in for training."""
    def __init__(self, manager: SatelliteCropManager, *, seed=42, xy_noise_max_m=0.,
                 heading_noise_max_deg=0., agl_relative_noise_max=0.,
                 tilt_noise_max_deg=0., ground_z=0., initial_padding_m=None):
        self.manager, self.ground_z = manager, ground_z
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.xy_noise_max_m = xy_noise_max_m
        self.heading_noise_max = math.radians(heading_noise_max_deg)
        self.agl_relative_noise_max = agl_relative_noise_max
        self.tilt_noise_max = math.radians(tilt_noise_max_deg)
        limits = (self.xy_noise_max_m, self.heading_noise_max, self.tilt_noise_max, self.agl_relative_noise_max)
        if any(not math.isfinite(value) or value < 0 for value in limits):
            raise ValueError('Prior noise limits must be finite and non-negative')
        self.initial_padding_m = self.xy_noise_max_m if initial_padding_m is None else initial_padding_m

    def initialize(self, prior: InitialPosePrior, image_hw, *, relative_poses=None, intrinsics=None) -> tuple[SatelliteCrop | None, InitialPosePrior]:
        xy = torch.as_tensor(prior.xy, device=self.manager.image.device, dtype=torch.float64)
        # Uniform area density within a disk around the first camera.
        u, v, yaw_noise, roll_noise, pitch_noise, height_noise = torch.rand(
            6, generator=self.generator, dtype=torch.float64).tolist()
        radius = self.xy_noise_max_m * math.sqrt(u)
        angle = math.tau * v
        xy = xy + radius * xy.new_tensor((math.cos(angle), math.sin(angle)))
        heading = prior.heading + (2 * yaw_noise - 1) * self.heading_noise_max
        roll = prior.roll + (2 * roll_noise - 1) * self.tilt_noise_max
        pitch = prior.pitch + (2 * pitch_noise - 1) * self.tilt_noise_max
        agl = max(1e-3, prior.agl * (1 + (2 * height_noise - 1) * self.agl_relative_noise_max))
        pose = torch.eye(4, device=xy.device, dtype=xy.dtype)
        # Rz(heading) Ry(pitch) Rx(roll) diag(1, -1, -1), with camera Z pointing down.
        ch, sh = math.cos(heading), math.sin(heading)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        pose[:3, :3] = xy.new_tensor((
            (ch * cp, sh * cr - ch * sp * sr, -ch * sp * cr - sh * sr),
            (sh * cp, -ch * cr - sh * sp * sr, ch * sr - sh * sp * cr),
            (-sp, -cp * sr, -cp * cr),
        ))
        pose[:2, 3], pose[2, 3] = xy, self.ground_z + agl
        if relative_poses is None:
            crop = self.manager.crop_from_pose(pose, prior.intrinsics, image_hw, self.ground_z,
                                               heading_rad=heading, extra_padding_m=self.initial_padding_m)
        else:
            # Apply one noisy reference pose to the sampled trajectory. Only tile selection
            # sees these relative poses, never the alignment decoder or recursive rollout.
            cameras = pose @ relative_poses.to(pose)
            corners, valid = self.manager.ground_corners(cameras, intrinsics.to(pose), image_hw, self.ground_z)
            footprint = torch.cat((cameras[:, :2, 3], corners[valid]))
            crop = self.manager.crop_from_footprint(footprint, heading, extra_padding_m=self.initial_padding_m)
        return crop, InitialPosePrior(xy, heading, roll, pitch, agl, prior.intrinsics)
