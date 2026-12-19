"""Project decoded UAV geometry into satellite pixels and metric coordinates."""
import torch
from terra3r.network.cameras import pose_enc_to_extri_intri
from terra3r.network.sah import project_to_satellite, pixels_to_world_xy, satellite_axes


def global_alignment(output, origin, scale, phi, gsd=None, satellite_origin=None, crop=None):
    """Project canonical geometry through either a legacy north-up or rotated crop.

    ``crop`` owns the exact pixel/global maps, so no caller should manually
    apply crop-left/top offsets after a dynamic crop switch.
    """
    pose = pose_enc_to_extri_intri(output['pose_enc'].float())[0].clone()
    pose[..., :3, 3] = (pose[..., :3, 3] - origin) / scale
    points = (output['world_points'].float() - origin) / scale
    camera_pixels = project_to_satellite(pose[..., :3, 3], phi)
    points_pixels = project_to_satellite(points, phi)
    if crop is None:
        if gsd is None or satellite_origin is None:
            raise ValueError('legacy alignment requires gsd and satellite_origin')
        gsd = torch.as_tensor(gsd, device=phi.device, dtype=phi.dtype)
        camera_xy, points_xy = (pixels_to_world_xy(camera_pixels, satellite_origin, gsd),
                                pixels_to_world_xy(points_pixels, satellite_origin, gsd))
        metric_scale = phi[5].exp() * gsd / scale
    else:
        camera_xy, points_xy = crop.pixels_to_global(camera_pixels), crop.pixels_to_global(points_pixels)
        metric_scale = phi[5].exp() * crop.gsd / scale
    return {'output': output, 'canonical_poses': pose, 'canonical_points': points, 'global_phi': phi,
            'camera_pixels': camera_pixels, 'points_pixels': points_pixels,
            'camera_xy_m': camera_xy, 'points_xy_m': points_xy,
            'pixel_scale': phi[5].exp() / scale,
            'metric_scale_xy': metric_scale}
