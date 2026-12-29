"""Scene-level alignment readout and satellite coordinate projection."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .block import GatedAttentionBlock
from .heads import alignment_mlp
from .matching import matching_descriptors
from .joint_alignment import fit_alignment, match_candidates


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


def refine_alignment(initial, points, q, k, map_xy, mask, patch_size):
    """One common Sim(3) without Z translation, expressed in the original SAH convention."""
    scores, cells = match_candidates(k[0, :-1], q[0], map_xy[0], mask[0])
    axes, scale_xy = fit_alignment(chunk_axes(initial), initial, points, scores, cells, patch_size)
    up = F.normalize(axes[2], dim=0)
    ref = horizontal_reference(up)
    # Re-express heading after tilt, including changes of the horizontal reference axis.
    yaw = F.normalize(axes[:2] @ ref, dim=0)
    return torch.cat((up, yaw, scale_xy))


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
    """Read the entire projected UAV chunk into the satellite grid, then align the map."""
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
        # A visual alternative for map patches outside the observed footprint.
        self.no_match = nn.Parameter(torch.empty(1, 1, embed_dim))
        nn.init.normal_(self.no_match, std=.02)
        self.delta_head = alignment_mlp(embed_dim, 3)
        self.agl_head = HeightCorrection(embed_dim)
        # Reserve one geometry channel for the probability of a real match.
        pe_dim = self.final_frame.attn.head_dim - 1
        self.position_mlp = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, pe_dim))
        self.map_proj = nn.Linear(pe_dim, embed_dim, bias=False)
        self.geo_proj = nn.Linear(pe_dim, embed_dim, bias=False)
        nn.init.normal_(self.position_mlp[-1].weight, std=.01)
        nn.init.zeros_(self.position_mlp[-1].bias)

    @torch.no_grad()
    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        self.final_gates.copy_(satellite_gates)

    def forward(self, view, spatial, pos, mask, prior, agl_px, uav,
                patch_points, gravity, log_scale, *, supervised=False):
        frames = uav.size(0)
        prior = prior.reshape(8).float()
        direction = prior[3:5]
        agl_px = agl_px.float().reshape(()).clamp_min(1e-3)

        # Both PEs use crop pixels relative to the prior, in the same heading frame.
        with torch.autocast(device_type=view.device.type, enabled=False):
            origin = prior[6:8]
            map_xy = (pos.flip(-1).float() - .5) * self.patch_size - .5
            initial = torch.cat((gravity, direction, log_scale, origin))
            points = patch_points.flatten(0, 1)[None].float()
            projected = satellite_projection(initial)(points)
            local = rotate_xy((projected - origin) / SAH_XY_UNIT, direction, inverse=True)
            map_local = rotate_xy((map_xy - origin) / SAH_XY_UNIT, direction, inverse=True)
            # Match the point-height loss: camera-relative up plus the first
            # camera's AGL, in map pixels. The orthomap defines the Z=0 plane.
            height = (points * gravity.float()).sum(-1, keepdim=True) * log_scale.exp() + agl_px
            local = torch.cat((local, height / SAH_XY_UNIT), dim=-1)
            map_local = F.pad(map_local, (0, 1))

        # Visual Q/K stay independent of the prior. The last key has no position.
        context = torch.cat((uav.flatten(0, 1)[None], self.no_match.to(uav)), dim=1)
        # Real keys carry [PE, 1], the last key carries [0, 0].
        uav_pe = F.pad(self.position_mlp(local), (0, 1), value=1.)
        tokens, q, k, readout = self.final_frame(
            spatial, self.final_gates, context=context, value_pe=F.pad(uav_pe, (0, 0, 0, 1)))
        matching = matching_descriptors(q, k, frames, pos) if supervised else None

        # Sum A_ij * (map_PE_i - UAV_PE_j) over real matches only.
        map_pe = self.position_mlp(map_local)
        difference = map_pe.float() * readout[..., -1:] - readout[..., :-1]
        tokens = tokens + self.geo_proj(difference) + self.map_proj(map_pe)

        # Only valid map patches participate as keys. View pools the whole map.
        tokens = torch.cat((view, tokens), dim=1)
        positions = F.pad(pos, (0, 0, 1, 0))
        valid = F.pad(mask, (1, 0), value=True)[:, None, None, :]
        for block in self.spatial_blocks:
            tokens = block(tokens, pos=positions, mask=valid)
        features = tokens[0, 0].float()
        with torch.autocast(device_type=view.device.type, enabled=False):
            delta = self.delta_head(features).tanh()
            agl_px = self.agl_head(features, agl_px)
            camera = prior[6:8] + rotate_xy(delta[:2] * SAH_XY_UNIT, direction)
            c, s = delta[2].cos(), delta[2].sin()
            direction = F.normalize(rotate_xy(torch.stack((c, s)), direction), dim=0)
            seed = torch.cat((gravity.float(), direction, log_scale.float(), camera))
            phi = refine_alignment(seed, points[0], q, k, map_xy, mask, self.patch_size)
        return phi, agl_px, matching, seed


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
