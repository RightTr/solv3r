"""Terra3R scene normalization and shared Solv3R camera conversions."""

import torch
from solv3r.network.cameras import (pose_enc_to_extri_intri, quat_to_mat, rays_to_pose, to4x4)


def canonicalize_geometry(world_points, pose_enc, grid_size=64, min_scale=1e-4):
    """Normalize scene geometry around the first camera using its median point distance."""
    points = world_points.float()
    cameras = pose_enc_to_extri_intri(pose_enc.float())[0][..., :3, 3]
    origin = cameras[0]
    height, width = points.shape[1:3]
    rows = torch.linspace(0, height - 1, min(height, grid_size), device=points.device).long()
    cols = torch.linspace(0, width - 1, min(width, grid_size), device=points.device).long()
    distances = (points[0].index_select(0, rows).index_select(1, cols) - origin).norm(dim=-1)
    valid = torch.isfinite(distances)
    if not valid.any():
        raise ValueError('Canonical scale requires finite first-view points and camera origin')
    raw_scale = distances[valid].median()
    scale = raw_scale.clamp_min(min_scale)
    return {'points': (points - origin) / scale, 'cameras': (cameras - origin) / scale,
            'origin': origin, 'scale': scale, 'raw_scale': raw_scale,
            'scale_valid': raw_scale >= min_scale, 'valid_points': valid.sum(),
            'sampled_points': distances.numel()}
