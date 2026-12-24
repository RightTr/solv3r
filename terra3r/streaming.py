"""Window indexing, frozen feature reuse and pose propagation shared by training and inference."""
from dataclasses import replace

import torch

from .satellite.initializer import roll_pitch_from_up


WINDOW_SIZE = 8


def window_step(frame_alignment):
    return 1 if frame_alignment else 6


@torch.no_grad()
def window_features(model, images, tail=None):
    """Encode only incoming frames when a seven-frame prefix is available."""
    if tail is None:
        return model.encode_images(images)
    return torch.cat((tail, model.encode_images(images[len(tail):])))


def chunk_indices(count, step=6):
    """Yield complete eight-frame windows."""
    for start in range(0, count - WINDOW_SIZE + 1, step):
        yield list(range(start, start + WINDOW_SIZE))


@torch.no_grad()
def next_window_state(node, canonical, prior, step=6):
    """Frame at step starts the next window. Estimate local clearance from the surface."""
    positions = node.xyz
    xyz = positions.cpu()
    if not torch.isfinite(xyz).all():
        raise ValueError('non-finite predicted camera locations; recursive localization stopped')
    rotation = node.rotations[step].cpu()
    roll, pitch = roll_pitch_from_up(rotation[2])
    right = rotation[:2, 0]
    heading = float(torch.atan2(right[1], right[0])) if right.norm() > 1e-8 else prior.heading
    points = node.transform(canonical['points'][step:], slice(step, None))
    height = positions[step, 2] - points[0, ..., 2]
    valid = torch.isfinite(height) & (height > 1e-3)
    agl = float(height[valid].median()) if valid.any() else prior.agl
    updated = replace(prior, xy=xyz[step, :2].clone(), heading=heading,
                      roll=roll, pitch=pitch, agl=agl)
    return updated, points[..., :2].cpu()


@torch.no_grad()
def frame_history(node, views, crop):
    """Express the seven retained physical cameras in the next raster."""
    affine = crop.global_to_pixel[:2].to(node.rotation)
    xy = node.xyz[1:, :2] @ affine[:, :2].T + affine[:, 2]
    rotation = node.rotations[1:]
    axes = torch.cat(((affine[:, :2] * crop.gsd) @ rotation[:, :2], rotation[:, 2:]), 1)
    return dict(xy=xy, axes=axes, views=views.detach())
