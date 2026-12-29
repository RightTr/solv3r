"""Scene-level alignment readout and satellite coordinate projection."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .block import GatedAttentionBlock
from .heads import alignment_mlp
from .matching import matching_descriptors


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
    """Estimate one alignment from all frames in the chunk."""
    def __init__(self, embed_dim, satellite_frame, satellite_gates, *, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.final_frame = deepcopy(satellite_frame).requires_grad_(True)
        spatial_rope = self.final_frame.attn.rope
        spatial_rope.sparse = True
        self.final_frame.attn.rope = None
        self.final_gates = nn.Parameter(satellite_gates.detach().clone())
        self.spatial_blocks = nn.ModuleList(
            GatedAttentionBlock(embed_dim, satellite_frame.attn.num_heads, rope=spatial_rope)
            for _ in range(2))
        self.residual_proj = nn.Linear(2, embed_dim, bias=False)
        self.height_proj = nn.Linear(1, embed_dim, bias=False)
        self.temporal = GatedAttentionBlock(embed_dim, satellite_frame.attn.num_heads, init_values=1.)
        self.delta_head = alignment_mlp(embed_dim, 3)
        self.agl_head = HeightCorrection(embed_dim)
        self.position_mlp = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, embed_dim))
        nn.init.normal_(self.position_mlp[-1].weight, std=.01)
        nn.init.zeros_(self.position_mlp[-1].bias)

    @torch.no_grad()
    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        self.final_gates.copy_(satellite_gates)

    def forward(self, view, spatial, pos, mask, prior, agl_px, uav, uav_pos, camera_tokens,
                patch_points, gravity, log_scale, *, supervised=False):
        frames, patches, dim = uav.shape
        prior = prior.reshape(8).float()
        direction = prior[3:5]
        agl_px = agl_px.float().reshape(()).clamp_min(1e-3)

        # A common origin keeps the coordinate channels small even on a large mosaic.
        with torch.autocast(device_type=view.device.type, enabled=False):
            map_xy = (pos.flip(-1).float() - .5) * self.patch_size - .5
            map_offsets = (map_xy - prior[6:8]) / SAH_XY_UNIT
            initial = torch.cat((gravity, direction, log_scale, prior[6:8]))
            projected = satellite_projection(initial)(patch_points)
            offsets = (projected - prior[6:8]) / SAH_XY_UNIT
            # Height above the map plane, in the same pixel units as XY.
            height = (patch_points * gravity).sum(-1, keepdim=True) * log_scale.exp() + agl_px

        queries = torch.cat((view, uav.flatten(0, 1)[None]), dim=1)
        readout, q, k, matched = self.final_frame(
            queries, self.final_gates, mask=mask[:, None, None, :], context=spatial,
            sah_readout=map_offsets)
        matching = matching_descriptors(q, k, frames, pos) if supervised else None

        # Express both the lever arm and the correction in the prior heading frame.
        residual = matched[:, 1:].reshape(frames, patches, 2) - offsets
        local = rotate_xy(offsets, direction, inverse=True)
        correction = rotate_xy(residual, direction, inverse=True)
        tokens = readout[:, 1:].reshape(frames, patches, dim)
        tokens = tokens + self.position_mlp(local) + self.residual_proj(correction)
        tokens = tokens + self.height_proj(height / SAH_XY_UNIT)

        # Spatial attention is independent per frame. Only summaries mix across frames.
        chunk = readout[:, :1]
        frame_tokens = camera_tokens + chunk
        tokens = torch.cat((frame_tokens, tokens), dim=1)
        positions = F.pad(uav_pos, (0, 0, 1, 0))
        for block in self.spatial_blocks:
            tokens = block(tokens, pos=positions)
        summaries = torch.cat((chunk, tokens[:, 0][None]), dim=1)
        features = self.temporal(summaries)[0, 0].float()
        with torch.autocast(device_type=view.device.type, enabled=False):
            delta = self.delta_head(features).tanh()
            agl_px = self.agl_head(features, agl_px)
            camera = prior[6:8] + rotate_xy(delta[:2] * SAH_XY_UNIT, direction)
            c, s = delta[2].cos(), delta[2].sin()
            direction = F.normalize(rotate_xy(torch.stack((c, s)), direction), dim=0)
        return camera, direction, agl_px, matching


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
