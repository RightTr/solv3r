"""Ground-truth-free, first-view canonicalization of a single scene."""
import torch

from .cameras import pose_enc_to_extri_intri


def canonicalize_geometry(world_points, pose_enc, grid_size=64, eps=1e-6):
    points = world_points.float()
    cameras = pose_enc_to_extri_intri(pose_enc.float())[0][..., :3, 3]
    origin = cameras[0]
    if not torch.isfinite(origin).all():
        raise ValueError('Canonicalization requires a finite first camera center')
    height, width = points.shape[1:3]
    rows = torch.linspace(0, height - 1, min(height, grid_size), device=points.device).long()
    cols = torch.linspace(0, width - 1, min(width, grid_size), device=points.device).long()
    sample = points[0].index_select(0, rows).index_select(1, cols) - origin
    distances = sample.norm(dim=-1)
    valid = torch.isfinite(sample).all(dim=-1) & torch.isfinite(distances) & (distances > eps)
    if not valid.any():
        raise ValueError('Canonicalization found no valid first-frame predicted points')
    scale = distances[valid].median().clamp_min(eps)
    return {'points': (points - origin) / scale, 'cameras': (cameras - origin) / scale,
            'origin': origin, 'scale': scale}
