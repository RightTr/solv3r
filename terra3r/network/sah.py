"""Scene-level alignment readout and satellite coordinate projection."""
import torch
import torch.nn.functional as F
import math
from torch import nn
from copy import deepcopy

def activate_phi(raw):
    gravity, yaw = raw[..., :3].float(), raw[..., 3:5].float()
    gravity = torch.where(gravity.norm(dim=-1, keepdim=True) > 1e-8, gravity,
                          gravity.new_tensor((0., 0., 1.)))
    yaw = torch.where(yaw.norm(dim=-1, keepdim=True) > 1e-8, yaw,
                      yaw.new_tensor((1., 0.)))
    return torch.cat((F.normalize(gravity, dim=-1), F.normalize(yaw, dim=-1), raw[..., 5:].float()), dim=-1)


class SatelliteAlignmentHead(nn.Module):
    """Predict alignment in the satellite raster's pixel coordinates."""
    def __init__(self, embed_dim, satellite_frame, satellite_gates, *, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.final_frame = deepcopy(satellite_frame).requires_grad_(True)
        self.final_gates = nn.Parameter(satellite_gates.detach().clone())
        self.norm = nn.LayerNorm(embed_dim)
        self.readout = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, 8))
        nn.init.normal_(self.readout[-1].weight, std=1e-4)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer('phi0', torch.tensor((0., 0., 1., 1., 0., math.log(256.), 0., 0.)))
        self.relative_xy_proj = nn.Linear(2, embed_dim, bias=False)
        nn.init.zeros_(self.relative_xy_proj.weight)
        nn.init.zeros_(self.readout[-1].weight[6:])
        with torch.no_grad():
            self.readout[-1].bias.copy_(self.phi0)

    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        with torch.no_grad():
            self.final_gates.copy_(satellite_gates)

    def forward(self, satellite_tokens, satellite_pos, satellite_mask=None, satellite_hw=None,
                alignment_init=None):
        """Read alignment with one satellite_hw and optional alignment_init per batch item."""
        mask = satellite_mask[:, None, None, :] if satellite_mask is not None else None
        batch = satellite_tokens.shape[0]
        device = satellite_tokens.device
        if alignment_init is None:
            # Prior-free inference uses the pixel centre of the mosaic.
            wh = torch.as_tensor(satellite_hw, device=device, dtype=torch.float32).reshape(batch, 2).flip(-1)
            prior_xy = (wh - 1) / 2
        else:
            initial = torch.as_tensor(alignment_init, device=device, dtype=torch.float32).reshape(batch, 8)
            prior_xy = initial[:, 6:8]
        # RoPE uses one-based (row, column) patch coordinates in the mosaic.
        pos = satellite_pos.float().clone()
        pos[:, 0] = (prior_xy.flip(-1) + .5) / self.patch_size + .5
        patch_xy = (pos[:, 1:].flip(-1) - .5) * self.patch_size - .5
        relative_xy = (patch_xy - prior_xy[:, None]) / 256.
        value_bias = F.pad(self.relative_xy_proj(relative_xy), (0, 0, 1, 0))
        view = self.final_frame(satellite_tokens, self.final_gates, pos, mask,
                                value_bias=value_bias)[:, 0]
        raw = self.readout(self.norm(view)).float()
        xy = prior_xy + 256. * raw[:, 6:8]
        return activate_phi(torch.cat((raw[:, :6], xy), dim=-1))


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
