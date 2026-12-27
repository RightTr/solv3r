"""Scene-level alignment readout and satellite coordinate projection."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .heads import alignment_mlp


SAH_XY_UNIT = 256.  # crop pixels per unit of the translation readout
_MAX_LOG_AGL_STEP = math.log(1.25)  # one step can undo a 20% underestimate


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


def horizontal_reference(up):
    """Use the reconstruction Y axis when X is nearly vertical."""
    return torch.where(up[0].abs() < .9, up.new_tensor([1., 0., 0.]), up.new_tensor([0., 1., 0.]))


def chunk_axes(phi):
    """Rotation from the shared reconstruction basis to raster axes."""
    up = F.normalize(phi[:3], dim=0)
    ref = horizontal_reference(up)
    a = F.normalize(ref - (ref @ up) * up, dim=0)
    b = torch.cross(up, a, dim=0)
    c, s = phi[3:5].unbind()
    return torch.stack((c * a + s * b, s * a - c * b, up))


@torch.no_grad()
def _optical_ray(prior_up, reference_up):
    """Camera +Z in the prior heading basis, using the predicted tilt."""
    up = F.normalize(reference_up.float(), dim=0)
    ref = horizontal_reference(prior_up)
    right = F.normalize(ref - (ref * up).sum() * up, dim=0)
    down = torch.cross(right, up, dim=0)
    return torch.stack((right[2], down[2])), -up[2]


class HeightCorrection(nn.Module):
    """Predict a bounded log-height update from the shared SAH readout."""

    def __init__(self, dim):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64))
        self.prior = nn.Linear(2, 64, bias=False)
        self.delta = nn.Linear(64, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, view, agl_px, log_scale, reference_up):
        # AGL and median first-view range are both measured in crop pixels.
        # The tilt cosine distinguishes vertical height from slant range.
        relative = agl_px.detach().log() - log_scale.detach().squeeze()
        geometry = torch.stack((relative, -reference_up.detach()[2]))
        features = self.visual(view) + self.prior(geometry)
        raw = self.delta(F.gelu(features)).float().squeeze()
        delta_log = _MAX_LOG_AGL_STEP * torch.tanh(.5 * raw / _MAX_LOG_AGL_STEP)
        return agl_px * delta_log.exp()


class SatelliteAlignmentHead(nn.Module):
    """Two shared attention passes, each updating camera XY, yaw and AGL together."""
    def __init__(self, embed_dim, satellite_frame, satellite_gates, *, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.final_frame = deepcopy(satellite_frame).requires_grad_(True)
        self.final_frame.attn.rope.sparse = True
        self.final_gates = nn.Parameter(satellite_gates.detach().clone())
        self.delta_head = alignment_mlp(embed_dim, 3)
        self.agl_head = HeightCorrection(embed_dim)

    @torch.no_grad()
    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        self.final_gates.copy_(satellite_gates)

    def forward(self, view, spatial, pos, mask, prior, reference_up, agl_px, log_scale):
        prior = prior.reshape(8).float()
        camera, direction = prior[6:8], prior[3:5]
        ray_xy, cosine = _optical_ray(prior[:3], reference_up)
        agl_px = agl_px.float().reshape(()).clamp_min(1e-3)
        # One-based (row, column) indices to zero-based pixel centres.
        xy = (pos.flip(-1).float() - .5) * self.patch_size - .5
        mask = mask[:, None, None, :]
        for _ in range(2):
            # Backpropagate through the accumulated residuals, not the RoPE phases.
            with torch.no_grad():
                # Limit slant range to 6 heights. Upward rays fall back to camera XY.
                distance = torch.where(cosine > 1e-4, agl_px / cosine.clamp_min(1 / 6), 0.)
                origin = camera + distance * rotate_xy(ray_xy, direction)
                local = rotate_xy(xy - origin, direction, inverse=True)
                key_pos = local.flip(-1) / self.patch_size
            readout = self.final_frame(view, self.final_gates, mask=mask, context=spatial, pos=key_pos)
            with torch.autocast(device_type=view.device.type, enabled=False):
                # Half steps keep two small updates close to a single full correction.
                features = readout[0, 0].float()
                delta = .5 * self.delta_head(features).tanh()
                agl_px = self.agl_head(features, agl_px, log_scale, reference_up)
                camera = camera + rotate_xy(delta[:2] * SAH_XY_UNIT, direction.detach())
                c, s = delta[2].cos(), delta[2].sin()
                direction = F.normalize(rotate_xy(torch.stack((c, s)), direction), dim=0)
        return camera, direction, agl_px


def satellite_projection(phi):
    """Build one crop-pixel projection for all geometry in this chunk."""
    phi = activate_phi(phi)
    x, y, _ = chunk_axes(phi).unbind()
    scale = phi[5].exp()

    def project(points):
        points = points.float()
        xy = torch.stack(((points * x).sum(-1), (points * y).sum(-1)), dim=-1)
        return scale * xy + phi[6:8]

    return project
