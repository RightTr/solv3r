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


def frame_axes(phi, frame_gravity):
    """Satellite X, Y and up axes with one heading reference for the entire window."""
    up = F.normalize(frame_gravity, dim=-1)
    # Choose the reference once so noisy frames cannot flip the heading at the .9 threshold.
    ex, ey = up.new_tensor((1., 0., 0.)), up.new_tensor((0., 1., 0.))
    ref = torch.where(phi[0].abs() < .9, ex, ey)
    a = F.normalize(ref - (ref * up).sum(-1, keepdim=True) * up, dim=-1)
    b = torch.cross(up, a, dim=-1)
    c, s = phi[3:5].to(up).unbind()
    return torch.stack((c * a + s * b, s * a - c * b, up), 1)


def satellite_axes(phi):
    phi = activate_phi(phi)
    x, y, up = frame_axes(phi, phi[None, :3])[0].unbind()
    return phi, up, x, y


def project_to_satellite(points, phi):
    """Project canonical points to image pixels (u right, v down)."""
    phi, _, x_axis, y_axis = satellite_axes(phi)
    xy = torch.stack(((points.float() * x_axis).sum(-1), (points.float() * y_axis).sum(-1)), dim=-1)
    return phi[5].exp() * xy + phi[6:8]


def world_xy_to_pixels(xy, origin, gsd):
    xy = xy.double()
    origin = torch.as_tensor(origin, device=xy.device, dtype=xy.dtype)
    gsd = torch.as_tensor(gsd, device=xy.device, dtype=xy.dtype)
    return (xy - origin) / gsd * xy.new_tensor((1., -1.))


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
