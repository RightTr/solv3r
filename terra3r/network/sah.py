"""Scene-level alignment readout and satellite coordinate projection."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .block import GatedAttentionBlock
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
def _project_keys(xy, prior, reference_up, agl_px, focal, image_hw, patch_size, reference_K=None):
    """Project the map plane to continuous patch offsets from the image centre."""
    # Preserve the prior's heading convention while using the visual estimate of tilt.
    up = F.normalize(reference_up.float(), dim=0)
    ref = horizontal_reference(prior[:3])
    right = F.normalize(ref - (ref * up).sum() * up, dim=0)
    down = torch.cross(right, up, dim=0)
    local = rotate_xy(xy - prior[6:8], prior[3:5], inverse=True)
    # Horizontal distances and height share the same map-pixel unit, so GSD cancels.
    xyz = local[..., :1] * right + local[..., 1:] * down - agl_px * up
    depth = xyz[..., 2]
    h, w = image_hw
    if reference_K is None:
        uv = xyz[..., :2] * focal / depth.clamp_min(1e-6)[..., None]
    else:
        # K is in resized pixel coordinates. RoPE and PE share a centred query grid.
        with torch.autocast(device_type=xy.device.type, enabled=False):
            size = xyz.new_tensor((w, h))
            pixel = xyz @ reference_K[:2].float().T
            pixel = pixel / depth.clamp_min(1e-6)[..., None]
            uv = (pixel - (size - 1) * .5) / size
    # Keep context outside the image for noisy priors, but bound phases near the horizon.
    u, v = uv.clamp(-1., 1.).unbind(-1)
    rows, cols = h // patch_size, w // patch_size
    return torch.stack((v * rows, u * cols), -1), depth > 0


class HeightCorrection(nn.Module):
    """Predict a bounded log-height update from the shared SAH readout."""

    def __init__(self, dim):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64))
        self.delta = nn.Linear(64, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, view, agl_px):
        raw = self.delta(F.gelu(self.visual(view))).float().squeeze()
        delta_log = _MAX_LOG_AGL_STEP * torch.tanh(raw / _MAX_LOG_AGL_STEP)
        return agl_px * delta_log.exp()


class SatelliteAlignmentHead(nn.Module):
    """Update camera XY, yaw and AGL from a single projection-aware readout."""
    def __init__(self, embed_dim, satellite_frame, satellite_gates, *, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.final_frame = deepcopy(satellite_frame).requires_grad_(True)
        self.final_frame.attn.rope.sparse = True
        self.final_gates = nn.Parameter(satellite_gates.detach().clone())
        self.spatial_blocks = nn.ModuleList(
            GatedAttentionBlock(embed_dim, satellite_frame.attn.num_heads, rope=self.final_frame.attn.rope)
            for _ in range(2))
        self.delta_head = alignment_mlp(embed_dim, 3)
        self.agl_head = HeightCorrection(embed_dim)
        self.match_scale = nn.Parameter(torch.ones(satellite_frame.attn.num_heads))
        self.position_mlp = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, embed_dim))
        nn.init.normal_(self.position_mlp[-1].weight, std=.01)
        nn.init.zeros_(self.position_mlp[-1].bias)

    def _attention_bias(self, matching, valid, dtype):
        """Share detached frame-zero scores across heads, with one learned scale per head."""
        with torch.no_grad(), torch.autocast(device_type=valid.device.type, enabled=False):
            logits = matching['uav'][0].float() @ matching['satellite'].float().T
            logits = F.pad(logits / matching['temperature'], (0, 0, 1, 0))  # No bias for View.
        bias = self.match_scale[None, :, None, None] * logits
        return bias.to(dtype).masked_fill_(~valid[:, None, None, :], -torch.inf)

    @torch.no_grad()
    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        self.final_gates.copy_(satellite_gates)

    def forward(self, view, spatial, pos, mask, prior, reference_up, agl_px, focal, image_hw, uav, uav_pos,
                *, matching, reference_K=None):
        prior = prior.reshape(8).float()
        direction = prior[3:5]
        grid_hw = tuple(size // self.patch_size for size in image_hw)
        agl_px = agl_px.float().reshape(()).clamp_min(1e-3)
        # One-based (row, column) indices to zero-based pixel centres.
        xy = (pos.flip(-1).float() - .5) * self.patch_size - .5
        key_pos, in_front = _project_keys(xy, prior, reference_up, agl_px, focal, image_hw,
                                          self.patch_size, reference_K)
        # RoPE uses centred patch units. The shared MLP uses fractions of the image.
        extent = key_pos.new_tensor(grid_hw)
        query_pos = uav_pos.float() - (extent + 1) / 2
        coords = torch.cat((query_pos, key_pos), dim=1)
        local_pe, map_pe = self.position_mlp(coords / extent).split((uav.size(1), spatial.size(1)), dim=1)

        # The leading View has no position or matching bias.
        positions = F.pad(query_pos, (0, 0, 1, 0))
        bias = self._attention_bias(matching, mask & in_front, map_pe.dtype)
        queries = torch.cat((view, uav), dim=1)
        readout = self.final_frame(queries, self.final_gates, pos=positions, mask=bias,
                                   context=spatial, projection=(key_pos, map_pe))
        readout = readout + F.pad(local_pe.to(readout), (0, 0, 1, 0))
        for block in self.spatial_blocks:
            readout = block(readout, pos=positions)
        with torch.autocast(device_type=view.device.type, enabled=False):
            features = readout[0, 0].float()
            delta = self.delta_head(features).tanh()
            agl_px = self.agl_head(features, agl_px)
            camera = prior[6:8] + rotate_xy(delta[:2] * SAH_XY_UNIT, direction)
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
