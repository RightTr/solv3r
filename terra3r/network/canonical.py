"""Ground-truth-free, first-view canonicalization of a single scene."""
import torch

from .cameras import pose_enc_to_extri_intri


def canonicalize_geometry(world_points, pose_enc, grid_size=64, min_scale=1e-4,
                          reference_frame=0, scale_method='median_camera_point_distance'):
    if reference_frame != 0 or scale_method != 'median_camera_point_distance':
        raise ValueError('Only first-frame median camera-point distance is supported')
    if grid_size < 1 or min_scale <= 0:
        raise ValueError('grid_size and min_scale must be positive')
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
    valid = torch.isfinite(sample).all(dim=-1) & torch.isfinite(distances)
    if not valid.any():
        raise ValueError('Canonicalization found no valid first-frame predicted points')
    scale = distances[valid].median().clamp_min(min_scale)
    return {'points': (points - origin) / scale, 'cameras': (cameras - origin) / scale,
            'origin': origin, 'scale': scale}


def geometry_representations(world_points, pose_enc, phi, **canonical_options):
    """Return raw, canonical and DOP-normalized XY/relative-height geometry."""
    from .sah import activate_phi, project_canonical_to_satellite

    canonical = canonicalize_geometry(world_points, pose_enc, **canonical_options)
    phi = activate_phi(phi)
    def dop(points):
        xy = project_canonical_to_satellite(points, phi)
        height = (points * phi[:3]).sum(-1, keepdim=True) * phi[5].exp()
        return torch.cat((xy, height), dim=-1)
    cameras = pose_enc_to_extri_intri(pose_enc.float())[0][..., :3, 3]
    return {'raw': {'points': world_points, 'cameras': cameras}, 'canonical': canonical,
            'dop': {'points': dop(canonical['points']), 'cameras': dop(canonical['cameras'])}}
