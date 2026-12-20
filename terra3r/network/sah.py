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


def prior_coordinates(pos, prior, patch_size, mosaic_hw):
    """XY uses the location prior. Yaw rotates around the full mosaic's pixel centre."""
    xy = (pos[:, 1:].flip(-1).float() - .5) * patch_size - .5
    raster = F.pad(xy - prior[:, None, 6:8], (0, 0, 1, 0))
    h, w = mosaic_hw
    centre = xy.new_tensor(((w - 1) / 2, (h - 1) / 2))
    heading = rotate_xy(xy - centre, prior[:, None, 3:5], inverse=True)
    return raster, F.pad(heading, (0, 0, 1, 0))


class SatelliteAlignmentHead(nn.Module):
    """Read map-axis translation and rotation residuals from the shared satellite view."""
    def __init__(self, embed_dim, satellite_frame, satellite_gates, *, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.final_frame = deepcopy(satellite_frame).requires_grad_(True)
        self.final_frame.attn.rope.sparse = True
        self.final_gates = nn.Parameter(satellite_gates.detach().clone())
        self.relative_xy_proj = nn.Linear(2, embed_dim, bias=False)
        nn.init.zeros_(self.relative_xy_proj.weight)
        self.xy_head = alignment_mlp(embed_dim, 2)
        self.yaw_head = alignment_mlp(embed_dim, 1)

    @torch.no_grad()
    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        self.final_gates.copy_(satellite_gates)

    def forward(self, tokens, pos, mask, prior, mosaic_hw):
        prior = prior.reshape(-1, 8).float()
        raster, heading = prior_coordinates(pos, prior, self.patch_size, mosaic_hw)
        readouts = ((raster.flip(-1) / self.patch_size, self.relative_xy_proj(raster / 256.)),
                    (heading.flip(-1) / self.patch_size, None))
        mask = mask[:, None, None, :] if mask is not None else None
        views = self.final_frame(tokens[:, :1], self.final_gates, mask=mask, context=tokens,
                                 view_readouts=readouts)
        xy_view, yaw_view = views.unbind(1)
        direction = prior[:, 3:5]
        xy = prior[:, 6:8] + self.xy_head(xy_view).float() * 256.
        angle = self.yaw_head(yaw_view).float().squeeze(-1)
        yaw = rotate_xy(torch.stack((angle.cos(), angle.sin()), -1), direction)
        return xy, yaw


def satellite_axes(phi):
    phi = activate_phi(phi)
    gravity = phi[:3]
    ex, ey = gravity.new_tensor((1., 0., 0.)), gravity.new_tensor((0., 1., 0.))
    reference = torch.where(gravity[0].abs() < .9, ex, ey)
    a = F.normalize(reference - (reference * gravity).sum() * gravity, dim=-1)
    b = torch.cross(gravity, a, dim=-1)
    cos, sin = phi[3], phi[4]
    return phi, gravity, cos * a + sin * b, sin * a - cos * b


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
