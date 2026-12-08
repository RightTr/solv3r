"""Shared projection of decoded UAV geometry into the satellite crop."""
from terra3r.network.cameras import pose_enc_to_extri_intri
from terra3r.network.sah import project_to_satellite


def global_alignment(output, origin, scale, phi, bounds):
    pose = pose_enc_to_extri_intri(output['pose_enc'].float())[0].clone()
    pose[..., :3, 3] = (pose[..., :3, 3] - origin) / scale
    points = (output['world_points'].float() - origin) / scale
    camera_uv = project_to_satellite(pose[..., :3, 3], phi)
    points_uv = project_to_satellite(points, phi)
    midpoint = (bounds[:2] + bounds[2:]) / 2
    span = (bounds[2:] - bounds[:2]).max()
    direction = bounds.new_tensor((1., -1.))
    return {
        'output': output, 'canonical_poses': pose, 'canonical_points': points, 'global_phi': phi,
        'camera_uv': camera_uv, 'points_uv': points_uv,
        'camera_xy_m': midpoint + (camera_uv - .5) * direction * span,
        'points_xy_m': midpoint + (points_uv - .5) * direction * span,
    }
