"""Project decoded UAV geometry into satellite pixels and metric coordinates."""
import torch
from terra3r.network.cameras import pose_enc_to_extri_intri
from terra3r.network.sah import project_to_satellite, pixels_to_world_xy


def global_alignment(output, origin, scale, phi, gsd, satellite_origin):
    pose = pose_enc_to_extri_intri(output['pose_enc'].float())[0].clone()
    pose[..., :3, 3] = (pose[..., :3, 3] - origin) / scale
    points = (output['world_points'].float() - origin) / scale
    camera_pixels = project_to_satellite(pose[..., :3, 3], phi)
    points_pixels = project_to_satellite(points, phi)
    gsd = torch.as_tensor(gsd, device=phi.device, dtype=phi.dtype)
    return {'output': output, 'canonical_poses': pose, 'canonical_points': points, 'global_phi': phi,
            'camera_pixels': camera_pixels, 'points_pixels': points_pixels,
            'camera_xy_m': pixels_to_world_xy(camera_pixels, satellite_origin, gsd),
            'points_xy_m': pixels_to_world_xy(points_pixels, satellite_origin, gsd),
            'pixel_scale': phi[5].exp() / scale,
            'metric_scale_xy': phi[5].exp() * gsd / scale}
