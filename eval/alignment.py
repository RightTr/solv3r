"""Project decoded UAV geometry into satellite pixels and metric coordinates."""
import torch
from terra3r.network.cameras import pose_enc_to_extri_intri
from terra3r.network.sah import project_to_satellite, pixels_to_world_xy, satellite_axes


def rebase_alignment(phi, old_crop, new_crop):
    """Express a crop-pixel SAH state in a newly rotated crop's pixels."""
    output_dtype = phi.dtype
    phi, gravity, x_axis, y_axis = (value.double() for value in satellite_axes(phi))
    old_to_global, global_to_new = old_crop.pixel_to_global.double(), new_crop.global_to_pixel.double()
    affine = global_to_new[:2, :2] @ old_to_global[:2, :2]
    offset = global_to_new[:2, :2] @ old_to_global[:2, 2] + global_to_new[:2, 2]
    x_new = affine[0, 0] * x_axis + affine[0, 1] * y_axis
    scale = phi[5].exp() * x_new.norm().clamp_min(1e-8)
    x_new = torch.nn.functional.normalize(x_new, dim=-1)
    ex, ey = gravity.new_tensor((1., 0., 0.)), gravity.new_tensor((0., 1., 0.))
    reference = ex if abs(float(gravity[0])) < .9 else ey
    a = torch.nn.functional.normalize(reference - (reference * gravity).sum() * gravity, dim=-1)
    b = torch.linalg.cross(gravity, a)
    yaw = torch.stack((x_new @ a, x_new @ b))
    translation = affine @ phi[6:8] + offset
    return torch.cat((gravity, torch.nn.functional.normalize(yaw, dim=-1), scale.log()[None], translation)).to(output_dtype)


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
