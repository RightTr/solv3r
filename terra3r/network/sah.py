"""Scene-level alignment readout and satellite coordinate projection."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .block import GatedAttentionBlock
from .heads import alignment_mlp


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
    def __init__(self, embed_dim, satellite_frame, satellite_gates, *, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.final_frame = deepcopy(satellite_frame).requires_grad_(True)
        spatial_rope = self.final_frame.attn.rope
        spatial_rope.sparse = True
        self.final_gates = nn.Parameter(satellite_gates.detach().clone())
        self.spatial_blocks = nn.ModuleList(
            GatedAttentionBlock(embed_dim, satellite_frame.attn.num_heads, rope=spatial_rope)
            for _ in range(2))
        self.ray_pe = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, embed_dim))
        self.map_pe = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, 64))
        self.map_proj = nn.Linear(64, embed_dim, bias=False)
        self.uav_value = nn.Linear(embed_dim, 64, bias=False)
        self.uav_proj = nn.Linear(64, embed_dim, bias=False)
        self.consistency_proj = nn.Linear(embed_dim + 128, embed_dim, bias=False)
        self.height_pe = nn.Linear(1, embed_dim, bias=False)
        self.temporal = GatedAttentionBlock(embed_dim, satellite_frame.attn.num_heads, init_values=1.)
        self.gravity_head = alignment_mlp(embed_dim, 3, bias=[0., 0., -1.])
        self.scale_head = alignment_mlp(embed_dim, 1, bias=[math.log(SAH_DISTANCE_M)])
        self.delta_head = alignment_mlp(embed_dim, 4, hidden=320)

    @torch.no_grad()
    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        self.final_gates.copy_(satellite_gates)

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

        uav_values = self.uav_value(F.layer_norm(uav, (dim,)))
        map_pe = self.map_pe(local_px / SAH_XY_PX)
        tokens, readout = self.final_frame(
            uav.flatten(0, 1)[None], self.final_gates, context=spatial, pos=(query_pos, key_pos),
            mask=mask[:, None, None, :], matching_values=(map_pe, uav_values))
        matching = readout.descriptors(frames, pos) if supervised else None
        tokens = tokens + self.map_proj(readout.map_pe) + self.uav_proj(readout.other_uav)
        tokens = tokens + self.consistency_proj(readout.difference)
        tokens = tokens.reshape(frames, patches, dim) + self.ray_pe(rays)

        # Rays live in different camera frames. Mix only their camera summaries.
        cameras = F.layer_norm(camera_tokens, (dim,))
        tokens = torch.cat((cameras, tokens), dim=1)
        positions = F.pad(uav_pos, (0, 0, 1, 0))
        for block in self.spatial_blocks:
            tokens = block(tokens, pos=positions)
        summary = F.layer_norm(view, (dim,)) + self.height_pe(log_height.view(1, 1, 1))
        features = self.temporal(torch.cat((summary, tokens[:, 0][None]), dim=1))[0].float()
        with torch.autocast(device_type=view.device.type, enabled=False):
            # Predict absolute up and metric scale per camera. Convert metres
            # to crop pixels only for the existing projection and loss interface.
            up_camera = F.normalize(self.gravity_head(features[1:]), dim=-1)
            frame_log_scale = self.scale_head(features[1:]) - gsd.log()
            raw = self.delta_head(features[0])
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
