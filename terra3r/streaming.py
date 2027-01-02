"""Window indexing, frozen feature reuse and pose propagation shared by training and inference."""
from dataclasses import dataclass, replace
import math

import torch
from torch.nn import functional as F

from .network.cameras import pose_enc_to_extri_intri
from .network.sah import chunk_axes
from .satellite.initializer import roll_pitch_from_up


@dataclass(frozen=True)
class WindowConfig:
    window_size: int
    overlap: int
    window_step: int

    def __post_init__(self):
        if any(type(v) is not int for v in (self.window_size, self.overlap, self.window_step)):
            raise ValueError('window_size, overlap and window_step must be integers')
        if not 1 <= self.overlap < self.window_size:
            raise ValueError('Expected 1 <= overlap < window_size')
        if self.window_step != self.window_size - self.overlap:
            raise ValueError('window_step must equal window_size - overlap')

    def frame_count(self, windows):
        return self.window_size + self.window_step * (windows - 1)

    def chunk_indices(self, count):
        """Yield complete windows, skipping any incomplete tail."""
        for start in range(0, count - self.window_size + 1, self.window_step):
            yield list(range(start, start + self.window_size))


@torch.no_grad()
def window_features(model, images, tail=None):
    """Encode only incoming frames when an overlapping prefix is available."""
    if tail is None:
        return model.encode_images(images)
    return torch.cat((tail, model.encode_images(images[len(tail):])))


@dataclass
class Window:
    """One shared Sim(3) for all cameras in a chunk."""
    translation: torch.Tensor
    rotation: torch.Tensor
    log_scale: torch.Tensor
    centers: torch.Tensor
    orientations: torch.Tensor
    agl_m: torch.Tensor | None

    def with_z(self, z):
        return replace(self, translation=torch.cat((self.translation[:, :2], z.reshape(1, 1)), -1))

    def transform(self, points, frames=None):
        """Apply the chunk transform to any subset of camera centers or points."""
        rotated = points.to(self.rotation) @ self.rotation[0].T
        return self.translation[0] + self.log_scale[0].exp() * rotated

    @property
    def xyz(self):
        return self.transform(self.centers)

    @property
    def rotations(self):
        return self.rotation @ self.orientations


def observe(output, crop, canonical):
    phi = output['geo_state']['phi']
    affine = crop.pixel_to_global[:2].to(device=phi.device, dtype=torch.double)
    rotation = chunk_rotation(phi, affine[:, :2] / crop.gsd)
    log_scale = phi[5:6].double() + math.log(crop.gsd)
    cameras = canonical['cameras']
    orientations = pose_enc_to_extri_intri(output['pose_enc'].float())[0][:, :3, :3]
    xy = affine[:, :2] @ phi[6:8].double() + affine[:, 2]
    agl = output['geo_state'].get('agl_px')
    return Window(F.pad(xy, (0, 1)).reshape(-1, 3), rotation, log_scale,
                  cameras.double(), orientations.double(), None if agl is None else agl * crop.gsd)


def chunk_rotation(phi, raster_to_map):
    """Map the chunk's reconstruction basis into the physical map basis."""
    axes = chunk_axes(phi.to(raster_to_map))
    return torch.cat((raster_to_map @ axes[:2], axes[2:]))[None]


@torch.no_grad()
def next_window_state(node, canonical, prior, step):
    """Use the first shared camera and the shared footprint for the next window."""
    positions = node.xyz
    xyz = positions.cpu()
    if not torch.isfinite(xyz).all():
        raise ValueError('non-finite predicted camera locations; recursive localization stopped')
    rotation = node.rotations[step].cpu()
    roll, pitch = roll_pitch_from_up(rotation[2])
    right = rotation[:2, 0]
    heading = float(torch.atan2(right[1], right[0])) if right.norm() > 1e-8 else prior.heading
    points = node.transform(canonical['points'][step:], frames=slice(step, None))
    # Keep the same DOP plane as the first camera, even over roofs and trees.
    base_height = prior.agl if node.agl_m is None else float(node.agl_m)
    agl = max(1e-3, base_height + float(xyz[step, 2] - xyz[0, 2]))
    updated = replace(prior, xy=xyz[step, :2].clone(), heading=heading,
                      roll=roll, pitch=pitch, agl=agl)
    return updated, points[..., :2].cpu()
