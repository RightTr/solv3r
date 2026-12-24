"""Scene-level alignment readout and satellite coordinate projection."""
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .heads import alignment_mlp


def activate_phi(raw):
    gravity, yaw = raw[..., :3].float(), raw[..., 3:5].float()
    gravity = torch.where(gravity.norm(dim=-1, keepdim=True) > 1e-8, gravity,
                          gravity.new_tensor((0., 0., 1.)))
    yaw = torch.where(yaw.norm(dim=-1, keepdim=True) > 1e-8, yaw,
                      yaw.new_tensor((1., 0.)))
    return torch.cat((F.normalize(gravity, dim=-1), F.normalize(yaw, dim=-1), raw[..., 5:].float()), dim=-1)


def rotate_xy(xy, yaw, inverse=False):
    c, s = yaw.unbind(-1)
    if inverse:
        s = -s
    x, y = xy.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), -1)


class SatelliteAlignmentHead(nn.Module):
    """Read translation and rotation residuals in the prior heading frame."""
    def __init__(self, embed_dim, satellite_frame, satellite_gates, *, patch_size, key_rope=True):
        super().__init__()
        self.patch_size = patch_size
        self.final_frame = deepcopy(satellite_frame).requires_grad_(True)
        if key_rope:
            self.final_frame.attn.rope.sparse = True
        else:
            self.final_frame.attn.rope = None
        self.final_gates = nn.Parameter(satellite_gates.detach().clone())
        self.relative_xy_proj = nn.Linear(2, embed_dim, bias=False)
        nn.init.zeros_(self.relative_xy_proj.weight)
        self.delta_head = alignment_mlp(embed_dim, 3)

    @torch.no_grad()
    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        self.final_gates.copy_(satellite_gates)

    def forward(self, view, spatial, pos, mask, prior):
        prior = prior.reshape(-1, 8).float()
        origin, direction = prior[:, 6:8], prior[:, 3:5]
        # One-based (row, column) indices to zero-based pixel centres.
        xy = (pos.flip(-1).float() - .5) * self.patch_size - .5
        local = rotate_xy(xy - origin[:, None], direction[:, None], inverse=True)
        value_bias = self.relative_xy_proj(local / 256.)
        # RoPE expects (row, column) in continuous patch units.
        key_pos = local.flip(-1) / self.patch_size
        mask = mask[:, None, None, :] if mask is not None else None
        view = self.final_frame(view, self.final_gates, mask=mask, context=spatial,
                                pos=key_pos, value_bias=value_bias)
        delta = self.delta_head(view[:, 0]).float()
        xy = origin + rotate_xy(delta[:, :2] * 256., direction)
        angle = delta[:, 2]
        yaw = rotate_xy(torch.stack((angle.cos(), angle.sin()), -1), direction)
        return xy, yaw, view


def satellite_axes(phi):
    phi = activate_phi(phi)
    x, y, up = camera_axes(phi[None])[0].unbind()
    return phi, up, x, y


def project_to_satellite(points, phi):
    """Project canonical points to image pixels (u right, v down)."""
    phi, _, x_axis, y_axis = satellite_axes(phi)
    xy = torch.stack(((points.float() * x_axis).sum(-1), (points.float() * y_axis).sum(-1)), dim=-1)
    return phi[5].exp() * xy + phi[6:8]


def pixels_to_world_xy(pixels, origin, gsd):
    pixels = pixels.double()
    origin = torch.as_tensor(origin, device=pixels.device, dtype=pixels.dtype)
    gsd = torch.as_tensor(gsd, device=pixels.device, dtype=pixels.dtype)
    return origin + pixels * gsd * pixels.new_tensor((1., -1.))


def resize_gsd(gsd, original_hw, input_hw):
    """Convert source pixel spacing (x,y) to the resized image spacing."""
    gsd = torch.as_tensor(gsd, dtype=torch.float32)
    old_h, old_w = original_hw
    new_h, new_w = input_hw
    return gsd * gsd.new_tensor((old_w / new_w, old_h / new_h))


def camera_axes(phi):
    """Camera-to-raster basis, with a separate heading reference per camera."""
    up = F.normalize(phi[:, :3], dim=-1)
    ref = torch.where(up[:, :1].abs() < .9, up.new_tensor([1., 0., 0.]), up.new_tensor([0., 1., 0.]))
    a = F.normalize(ref - (ref * up).sum(-1, keepdim=True), dim=-1)
    b = torch.cross(up, a, dim=-1)
    c, s = phi[:, 3:5].split(1, -1)
    return torch.stack((c * a + s * b, s * a - c * b, up), 1)


def camera_transforms(phi, pose_enc):
    from .cameras import pose_enc_to_extri_intri
    rotation = pose_enc_to_extri_intri(pose_enc.float())[0][:, :3, :3]
    return camera_axes(phi.float()) @ rotation.mT


@torch.no_grad()
def camera_priors(output, prior, history):
    """Carry overlapping camera poses in the new raster and extrapolate with UAV motion."""
    from .cameras import canonicalize_geometry, pose_enc_to_extri_intri
    with torch.autocast(device_type=prior.device.type, enabled=False):
        pose = output['pose_enc'].float()
        if 'camera_ranges' in output:
            centers = pose[:, :3]
        else:
            centers = canonicalize_geometry(output['world_points'], pose)['cameras']
        rot = pose_enc_to_extri_intri(pose)[0][:, :3, :3]
        if history is None:
            axes, xy = camera_axes(prior[None]), prior[None, 6:8]
        else:
            axes, xy = history['axes'].float(), history['xy'].float()
        i = len(xy) - 1
        basis = axes[i] @ rot[i].T
        motion = centers[i+1:] - centers[i]
        if 'camera_ranges' in output:
            motion = motion / output['camera_ranges'][i]
        extra = motion @ basis[:2].T
        scale = output['frame_log_scale'].float()
        xy = torch.cat((xy, xy[i] + extra * scale[i].exp()))
        axes = torch.cat((axes, basis @ rot[i+1:]))
        return torch.cat((axes[:, 2], camera_heading(axes), scale, xy), -1)


def camera_heading(axes):
    return F.normalize(torch.where(axes[:, 2, :1].abs() < .9, axes[:, :2, 0], axes[:, :2, 1]), dim=-1)


def frame_projection(state, cameras, points):
    """Project each frame around its own camera anchor, preserving the window Z gauge."""
    phi = state['frame_phi']
    # Convert window points to camera-centered coordinates before applying the
    # physical scale. The third coordinate stays relative to camera zero.
    axes = state['frame_axes']
    centered = points.reshape(len(phi), -1, 3) - cameras[:, None]
    if 'camera_range_ratio' in state:
        centered = centered / state['camera_range_ratio'][:, None, None]
    local = (centered @ axes.mT) * phi[:, 5:6, None].exp()
    window_scale = state.get('window_log_scale', phi[:, 5:6]).exp()
    camera_z = (axes[:, 2] * cameras).sum(-1, keepdim=True) * window_scale
    translation = torch.cat((phi[:, 6:8], camera_z), -1)
    return (local + translation[:, None]).reshape_as(points)


def project_window(state, cameras, points):
    """Return camera and point pixels for either alignment mode."""
    if 'frame_phi' in state:
        return state['frame_phi'][:, 6:8], frame_projection(state, cameras, points)[..., :2]
    phi = state['phi']
    return project_to_satellite(cameras, phi), project_to_satellite(points, phi)
