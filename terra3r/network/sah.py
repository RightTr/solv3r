"""Scene-level alignment readout and satellite coordinate projection."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .block import GatedAttentionBlock
from .heads import alignment_mlp
from .layers import Attention
from .matching import MapMatcher


SAH_XY_PX = 256.  # Map PE and local XY corrections in crop pixels.
SAH_DISTANCE_M = 50.  # Height reference and initial metric scale.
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


def patch_rays(pos, intrinsics, patch_size):
    """Camera-frame ray slopes at one-based (row, column) patch centres."""
    xy = (pos.flip(-1).float() - .5) * patch_size - .5
    pixels = F.pad(xy, (0, 1), value=1.)
    return pixels @ torch.linalg.inv(intrinsics.float())[..., :2, :].transpose(-1, -2)


class SatelliteAlignmentHead(nn.Module):
    """Match camera rays to the map and aggregate per-frame observations."""
    def __init__(self, embed_dim, satellite_frame, *, patch_size):
        super().__init__()
        self.patch_size = patch_size
        heads = satellite_frame.attn.num_heads
        spatial_rope = deepcopy(satellite_frame.attn.rope)
        spatial_rope.sparse = True
        self.matcher = MapMatcher(embed_dim, heads, spatial_rope)
        self.matcher.initialize_from(satellite_frame)
        self.visual_proj = nn.Linear(embed_dim + 64, embed_dim, bias=False)
        self.prior_proj = nn.Linear(embed_dim + 64, embed_dim, bias=False)
        self.source_type = nn.Parameter(torch.empty(2, embed_dim))
        nn.init.normal_(self.source_type, std=.02)
        self.fusion = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.spatial_blocks = nn.ModuleList(
            GatedAttentionBlock(embed_dim, heads, rope=spatial_rope)
            for _ in range(2))
        self.ray_pe = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, embed_dim))
        self.map_pe = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, 64))
        self.height_pe = nn.Linear(1, embed_dim, bias=False)
        self.gravity_head = alignment_mlp(embed_dim, 3, bias=[0., 0., -1.])
        self.scale_head = alignment_mlp(embed_dim, 1, bias=[math.log(SAH_DISTANCE_M)])
        self.align_pool = Attention(embed_dim, heads, qk_norm=True, proj_bias=False)
        self.delta_head = alignment_mlp(2 * embed_dim, 4, hidden=320)

    def forward(self, view, spatial, pos, mask, prior, agl_px, uav, uav_pos, camera_tokens,
                intrinsics, *, gsd, supervised=False):
        frames, patches, dim = uav.shape
        prior = prior.reshape(8).float()
        agl_px = agl_px.float().reshape(()).clamp_min(1e-3)
        gsd = torch.as_tensor(gsd, device=view.device, dtype=torch.float32).reshape(())
        with torch.autocast(device_type=view.device.type, enabled=False):
            rays = patch_rays(uav_pos, intrinsics, self.patch_size)
            map_xy = (pos.flip(-1).float() - .5) * self.patch_size - .5
            direction = F.normalize(prior[3:5], dim=0)
            local_px = rotate_xy(map_xy - prior[6:8], direction, inverse=True)
            log_height = (agl_px * gsd / SAH_DISTANCE_M).log()

            # RoPE uses (row, column) in patch units. Align grid origins without
            # projecting UAV points or assuming a predicted depth, scale or tilt.
            grid = uav_pos.float()
            query_pos = (grid - grid.mean(dim=1, keepdim=True)).reshape(1, frames * patches, 2)
            key_pos = local_px.flip(-1) / self.patch_size

        visual, prior_read, matching = self.matcher(
            uav, spatial, query_pos, key_pos, self.map_pe(local_px / SAH_XY_PX), mask, pos, supervised)
        # One query per patch. Only its own two readouts compete across heads.
        sources = torch.stack((self.visual_proj(visual), self.prior_proj(prior_read)), dim=2)
        sources = sources + self.source_type
        query = (uav + self.ray_pe(rays)).reshape(-1, 1, dim)
        fused = self.fusion(query, context=sources.reshape(-1, 2, dim))
        tokens = torch.where(mask.any(), fused, query).reshape(frames, patches, dim)

        # Keep each camera in its own frame for gravity and scale.
        cameras = F.layer_norm(camera_tokens, (dim,))
        tokens = torch.cat((cameras, tokens), dim=1)
        positions = F.pad(uav_pos, (0, 0, 1, 0))
        for block in self.spatial_blocks:
            tokens = block(tokens, pos=positions)

        camera_features = tokens[:, 0].float()
        # The height-conditioned map view queries the entire window directly.
        summary = F.layer_norm(view, (dim,)) + self.height_pe(log_height.view(1, 1, 1))
        summary = F.layer_norm(summary.float(), (dim,))
        patch_context = F.layer_norm(tokens[:, 1:].reshape(1, -1, dim), (dim,))
        direct = self.align_pool(summary, context=patch_context).float()
        alignment = torch.cat((summary, F.layer_norm(direct, (dim,))), dim=-1)[0, 0]

        with torch.autocast(device_type=view.device.type, enabled=False):
            # Predict absolute up and metric scale per camera. Convert metres
            # to crop pixels only for the existing projection and loss interface.
            up_camera = F.normalize(self.gravity_head(camera_features), dim=-1)
            frame_log_scale = self.scale_head(camera_features) - gsd.log()
            raw = self.delta_head(alignment)
            delta = raw[:3].tanh()
            xy = prior[6:8] + rotate_xy(delta[:2] * SAH_XY_PX, direction)
            yaw = rotate_xy(direction, torch.stack((delta[2].cos(), delta[2].sin())))
            log_agl_step = _MAX_LOG_AGL_STEP * torch.tanh(raw[3] / _MAX_LOG_AGL_STEP)
        return xy, yaw, agl_px * log_agl_step.exp(), matching, up_camera, frame_log_scale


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
