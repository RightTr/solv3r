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


def _unit(value, default):
    value = value.float()
    valid = value.norm(dim=-1, keepdim=True) > 1e-8
    return F.normalize(torch.where(valid, value, value.new_tensor(default)), dim=-1)


def activate_phi(raw):
    return torch.cat((_unit(raw[..., :3], (0., 0., 1.)), _unit(raw[..., 3:5], (1., 0.)),
                      raw[..., 5:].float()), dim=-1)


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


class PatchXYHead(nn.Module):
    """Estimate one window translation from local, metric correspondence votes."""
    def __init__(self, dim):
        super().__init__()
        self.features = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU())
        self.vote = nn.Sequential(nn.Linear(64 + 5, 64), nn.GELU(), nn.Linear(64, 3))
        # Start from geometric votes. Learn a bounded local bias and a log weight.
        nn.init.zeros_(self.vote[-1].weight)
        nn.init.zeros_(self.vote[-1].bias)

    def forward(self, tokens, descriptors, map_xy, mask, projected, prior, gsd):
        q, k = descriptors['uav'], descriptors['satellite']
        if not k.shape[0]:
            return prior
        # Keep the original visual Q/K. Only the voting distribution is sharpened.
        scores, indices = zip(*[
            (frame @ k.T).masked_fill(~mask.reshape(1, -1), -1e4).topk(min(8, len(k)))
            for frame in q.unbind()
        ])
        scores, indices = torch.stack(scores), torch.stack(indices)
        valid = mask.flatten()[indices] & torch.isfinite(projected).all(-1, keepdim=True)
        residual = (map_xy[0][indices] - projected.nan_to_num().unsqueeze(-2)) * gsd
        residual = torch.where(valid[..., None], residual, 0.)
        # A six-metre spatial kernel downweights matches far from the projection.
        norm2 = (residual / 6.).square().sum(-1)
        logits = scores / .025 - .5 * norm2
        prob = logits.masked_fill(~valid, -1e6).softmax(-1) * valid.float()
        vote = (prob[..., None] * residual).sum(-2)
        support = (prob * (-.5 * norm2).exp()).sum(-1)
        strength = (prob * scores).sum(-1)
        stats = torch.stack((strength, prob.amax(-1), support), -1)
        features = self.features(tokens.float()).reshape(*vote.shape[:-1], -1)
        raw = self.vote(torch.cat((features, vote / 12., stats), -1))
        corrected = vote + 3. * raw[..., :2].tanh()
        # A zero-displacement prior competes with the votes. Without this term
        # normalisation amplifies even a tiny amount of unreliable support.
        quality = torch.sigmoid((strength - .3) / .05)
        weights = support * quality * raw[..., 2].clamp(-10., 10.).exp()
        prior_mass = .05 * weights.numel()
        shift = (weights[..., None] * corrected).sum((0, 1)) / (weights.sum() + prior_mass)
        return prior + shift / gsd


class CorrespondenceTransformer(nn.Module):
    """Learn a joint alignment update from the visual candidates of each frame."""
    def __init__(self, dim, width=96):
        super().__init__()
        self.patch = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.geometry = nn.Sequential(nn.Linear(10, width), nn.GELU(), nn.Linear(width, width))
        self.displacement = nn.Linear(6, width, bias=False)
        self.frame_queries = nn.Parameter(torch.randn(1, 8, width) * .02)
        self.pose_queries = nn.Parameter(torch.randn(1, 4, width) * .02)
        self.read = GatedAttentionBlock(width, 4, mlp_ratio=2, init_values=1.)
        self.exchange = GatedAttentionBlock(width, 4, mlp_ratio=2, init_values=1.)
        self.norm = nn.LayerNorm(width)
        self.outputs = nn.ModuleList(nn.Linear(width, n) for n in (2, 3, 1, 1))
        for layer in self.outputs:
            nn.init.normal_(layer.weight, std=.001)
            nn.init.zeros_(layer.bias)

    def forward(self, tokens, descriptors, map_xy, mask, projected, prior, gsd, centers, rays):
        q, k = descriptors['uav'], descriptors['satellite']
        if k.shape[0] == 0:
            return prior.new_zeros(7)
        # The visual matcher selects candidates. Only learned attention combines them.
        scores, ids = zip(*[
            (frame @ k.T).masked_fill(~mask.reshape(1, -1), -1e4).topk(min(8, len(k)))
            for frame in q.unbind()
        ])
        scores, ids = torch.stack(scores), torch.stack(ids)
        valid = mask.flatten()[ids] & torch.isfinite(projected).all(-1, keepdim=True)
        delta_m = (map_xy[0][ids] - projected.unsqueeze(-2)) * gsd
        offset_m = (projected - prior) * gsd
        patch = torch.cat((torch.asinh(offset_m / 50.), centers, rays), dim=-1)
        evidence = torch.cat((torch.asinh(delta_m / 5.), scores[..., None],
                              patch.unsqueeze(2).expand(-1, -1, ids.shape[-1], -1)), dim=-1)
        evidence = evidence.masked_fill(~valid[..., None], 0.)
        # Preserve signed displacement in a separate embedding. Sinusoids keep small
        # translations visible even for distant candidates.
        phase = delta_m.masked_fill(~valid[..., None], 0.) / 5.
        coords = torch.cat((phase.sin(), phase.cos(), (phase / 4.).asinh()), -1)
        context = self.geometry(evidence) + self.displacement(coords)
        context = context + self.patch(tokens.float()).reshape(*q.shape[:2], 1, -1)
        local = self.read(self.frame_queries.expand(len(q), -1, -1),
                          context=context.flatten(1, 2), mask=valid.flatten(1)[:, None, None])
        # Four pose queries jointly attend to every frame's evidence.
        seq = torch.cat((self.pose_queries, local.flatten(0, 1)[None]), dim=1)
        active = F.pad(valid.flatten(1).any(1).repeat_interleave(local.size(1)), (4, 0), value=True)
        states = self.norm(self.exchange(seq, mask=active[None, None, None])[0, :4])
        raw = torch.cat([layer(state) for layer, state in zip(self.outputs, states)])
        return torch.where(valid.any(), raw, torch.zeros_like(raw))


class _AbsoluteInputs(nn.Module):
    """Shared input projections for both absolute readouts."""

    def __init__(self, embed_dim, satellite_frame, *, patch_size):
        super().__init__()
        self.patch_size = patch_size
        heads = satellite_frame.attn.num_heads
        rope = deepcopy(satellite_frame.attn.rope)
        rope.sparse = True
        self.matcher = MapMatcher(embed_dim, heads, rope)
        self.matcher.initialize_from(satellite_frame)
        self.map_pe = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, 64))
        self.ray_pe = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, embed_dim))
        self.fusion = nn.Linear(embed_dim + 64, embed_dim, bias=False)
        self.spatial_blocks = nn.ModuleList(
            GatedAttentionBlock(embed_dim, heads, rope=rope, init_values=.1) for _ in range(2))


class AbsoluteAlignmentHead(_AbsoluteInputs):
    xy_head = None

    def __init__(self, embed_dim, satellite_frame, *, patch_size):
        super().__init__(embed_dim, satellite_frame, patch_size=patch_size)
        heads = satellite_frame.attn.num_heads
        self.scene_token = nn.Parameter(torch.randn(1, 1, embed_dim) * .02)
        self.read = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.temporal = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        # Up in solver coordinates, yaw (cos, sin), log metres per canonical
        # unit, absolute raster XY in units of 512 px, and log AGL in metres.
        self.readout = alignment_mlp(embed_dim, 9, hidden=320, bias=[
            0., 0., -1., 1., 0., math.log(SAH_DISTANCE_M), 1., 1., math.log(SAH_DISTANCE_M)])

    def forward(self, view, spatial, pos, mask, uav, uav_pos, camera_tokens, intrinsics,
                *, gsd, supervised=False):
        frames, patches, dim = uav.shape
        with torch.autocast(device_type=uav.device.type, enabled=False):
            rays = patch_rays(uav_pos, intrinsics, self.patch_size)
            # Fixed map positional embedding. No A @ XY or camera-to-map projection.
            location = (pos.flip(-1).float() - .5) * self.patch_size - .5
            pe = self.map_pe(location / 512.)
        visual, _, matching = self.matcher(uav, spatial, None, None, pe, mask, pos, supervised)
        fused = uav + self.ray_pe(rays) + self.fusion(visual)
        cameras = F.layer_norm(camera_tokens, (dim,))
        tokens = torch.cat((cameras, fused), dim=1)
        positions = F.pad(uav_pos, (0, 0, 1, 0))
        for block in self.spatial_blocks:
            tokens = block(tokens, pos=positions)

        # A global query reads every patch directly, then exchanges information
        # with all frame tokens. The solver tags the reference camera.
        query = self.scene_token + F.layer_norm(view, (dim,))
        scene = self.read(query, context=tokens[:, 1:].reshape(1, frames * patches, dim))
        seq = torch.cat((scene, tokens[:, 0].unsqueeze(0)), dim=1)
        state = self.temporal(seq)[0, 0]
        with torch.autocast(device_type=uav.device.type, enabled=False):
            raw = self.readout(state.float())
            log_gsd = torch.as_tensor(gsd, device=uav.device, dtype=torch.float32).reshape(()).log()
            phi = activate_phi(torch.cat((raw[:5], raw[5:6] - log_gsd, raw[6:8] * 512.)))
            return phi, (raw[8] - log_gsd).exp(), matching


class SatelliteAlignmentHead(nn.Module):
    """Match camera rays to the map and aggregate per-frame observations."""
    def __init__(self, embed_dim, satellite_frame, *, patch_size, patch_xy=False, joint_alignment=False):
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
        if joint_alignment and patch_xy:
            raise ValueError('Select one alignment readout')
        self.delta_head = alignment_mlp(2 * embed_dim, 2 if patch_xy or joint_alignment else 4, hidden=320)
        self.xy_head = (CorrespondenceTransformer(embed_dim) if joint_alignment else
                        PatchXYHead(embed_dim) if patch_xy else None)

    def forward(self, view, spatial, pos, mask, prior, agl_px, uav, uav_pos, camera_tokens,
                intrinsics, *, gsd, supervised=False, geometry=None):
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
            uav, spatial, query_pos, key_pos, self.map_pe(local_px / SAH_XY_PX), mask, pos, supervised or self.xy_head is not None)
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
            angle = raw[-2].tanh()
            yaw = rotate_xy(direction, torch.stack((angle.cos(), angle.sin())))
            log_agl_step = _MAX_LOG_AGL_STEP * torch.tanh(raw[-1] / _MAX_LOG_AGL_STEP)
            if self.xy_head is None:
                xy = prior[6:8] + rotate_xy(raw[:2].tanh() * SAH_XY_PX, direction)
            else:
                centers, world_to_camera = geometry
                # Use exactly the pose convention of decode_aligned. Isolate XY
                # voting from the depth, attitude and scale prediction gradients.
                with torch.no_grad():
                    up = (world_to_camera * up_camera[:, None, :]).sum(-1).mean(0)
                    phi = torch.cat((up, yaw, frame_log_scale.mean(0), prior[6:8]))
                    projected = satellite_projection(phi)(centers)
                if isinstance(self.xy_head, CorrespondenceTransformer):
                    update = self.xy_head(patch_context, matching, map_xy, mask, projected,
                                          prior[6:8], gsd, centers, rays)
                    # Map axes in metres, world-frame up correction, radians, log scale.
                    xy = prior[6:8] + update[:2] * (5. / gsd)
                    up_delta = world_to_camera.transpose(-1, -2) @ (update[2:5] * .1)
                    up_camera = F.normalize(up_camera + up_delta, dim=-1)
                    angle_step = update[5] * .2
                    yaw = rotate_xy(yaw, torch.stack((angle_step.cos(), angle_step.sin())))
                    frame_log_scale = frame_log_scale + update[6] * .1
                else:
                    xy = self.xy_head(patch_context, matching, map_xy, mask, projected, prior[6:8], gsd)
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


def recover_origin_xy(up, yaw, log_scale, xy_center, points_center):
    """Invert the projected offset from the first camera to the cloud centre."""
    axes = chunk_axes(activate_phi(torch.cat((up, yaw))))[:2]
    offset = (axes * points_center.float()).sum(-1)
    return xy_center - log_scale.reshape(()).exp() * offset


def centered_satellite_projection(up, yaw, log_scale, xy_center, points_center):
    # Expand s R (p - centre) + xy once. Both interfaces now use the same
    # FP32 addition order even for large raster coordinates.
    origin = recover_origin_xy(up, yaw, log_scale, xy_center, points_center)
    return satellite_projection(torch.cat((up, yaw, log_scale.reshape(1), origin)))


class DecoupledAbsoluteAlignmentHead(_AbsoluteInputs):
    """Separate spatial readouts on the shared Solver features, with a one-way gravity context."""
    def __init__(self, embed_dim, satellite_frame, *, patch_size, use_up_aux=False):
        super().__init__(embed_dim, satellite_frame, patch_size=patch_size)
        heads = satellite_frame.attn.num_heads
        self.grav_spatial_blocks = deepcopy(self.spatial_blocks)
        for role in ('grav', 'scale', 'yaw', 'xy'):
            setattr(self, 'q_' + role, nn.Parameter(torch.randn(1, 1, embed_dim) * .02))
        self.grav_read = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.grav_temporal = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.match_read = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.match_temporal = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.gravity_head = alignment_mlp(embed_dim, 3, bias=[0., 0., -1.])
        self.scale_head = alignment_mlp(embed_dim, 2, bias=[math.log(SAH_DISTANCE_M)] * 2)
        self.yaw_head = alignment_mlp(embed_dim, 2, bias=[1., 0.])
        self.xy_head = alignment_mlp(embed_dim, 2, bias=[1., 1.])
        self.up_aux_head = nn.Linear(embed_dim, 2) if use_up_aux else None

    def forward(self, view, spatial, pos, mask, uav, uav_pos, camera_tokens, intrinsics,
                *, gsd, supervised=False):
        dim = uav.shape[-1]
        with torch.autocast(device_type=uav.device.type, enabled=False):
            rays = patch_rays(uav_pos, intrinsics, self.patch_size)
            location = (pos.flip(-1).float() - .5) * self.patch_size - .5
            pe = self.map_pe(location / 512.)
        visual, _, matching = self.matcher(uav, spatial, None, None, pe, mask, pos, supervised)
        geometry = uav + self.ray_pe(rays)
        cameras = F.layer_norm(camera_tokens, (dim,))
        positions = F.pad(uav_pos, (0, 0, 1, 0))

        def spatial_stream(patches, blocks):
            tokens = torch.cat((cameras, patches), dim=1)
            for block in blocks:
                tokens = block(tokens, pos=positions)
            return tokens

        geom = spatial_stream(geometry, self.grav_spatial_blocks)
        grav = self.grav_read(self.q_grav, context=geom[:, 1:].reshape(1, -1, dim))
        state = self.grav_temporal(torch.cat((grav, geom[:, 0][None]), 1))[0, 0]
        aux = None
        if self.training and self.up_aux_head is not None:
            aux = F.normalize(self.up_aux_head(geom[:, 1:]).float(), dim=-1)

        tokens = spatial_stream(geometry + self.fusion(visual), self.spatial_blocks)
        queries = torch.cat((self.q_scale, self.q_yaw, self.q_xy), 1) + F.layer_norm(view, (dim,))
        scene = self.match_read(queries, context=tokens[:, 1:].reshape(1, -1, dim))
        seq = torch.cat((scene, state.detach().reshape(1, 1, dim), tokens[:, 0][None]), 1)
        scale, heading, center = self.match_temporal(seq)[0, :3].unbind()
        with torch.autocast(device_type=uav.device.type, enabled=False):
            up = _unit(self.gravity_head(state.float()), (0., 0., 1.))
            yaw = _unit(self.yaw_head(heading.float()), (1., 0.))
            sizes = self.scale_head(scale.float()) - torch.as_tensor(gsd, device=uav.device).float().reshape(()).log()
            return dict(up=up, yaw=yaw, log_scale=sizes[:1],
                        xy_center=self.xy_head(center.float()) * 512., agl_px=sizes[1].exp(),
                        matching=matching, up_aux=aux)
