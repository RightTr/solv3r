"""Scene-level alignment readout and satellite coordinate projection."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

from .block import GatedAttentionBlock
from .heads import alignment_mlp
from .matching import MapMatcher


SAH_XY_PX = 256.  # Normalization for the first-camera pixel metric.
SAH_DISTANCE_M = 50.  # Height reference and initial metric scale.


def _unit(value, default):
    value = value.float()
    valid = value.norm(dim=-1, keepdim=True) > 1e-8
    return F.normalize(torch.where(valid, value, value.new_tensor(default)), dim=-1)


def activate_phi(raw):
    return torch.cat((_unit(raw[..., :3], (0., 0., 1.)), _unit(raw[..., 3:5], (1., 0.)),
                      raw[..., 5:].float()), dim=-1)


def rotate_xy(xy, direction, inverse=False):
    c, s = direction.unbind(-1)
    if inverse:
        s = -s
    x, y = xy.unbind(-1)
    return torch.stack((c*x - s*y, s*x + c*y), -1)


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


class DecoupledAbsoluteAlignmentHead(nn.Module):
    """Separate spatial readouts on the shared Solver features, with a one-way gravity context."""
    def __init__(self, embed_dim, satellite_frame, *, patch_size, relative_height=False):
        super().__init__()
        self.relative_height = relative_height
        self.patch_size = patch_size
        heads = satellite_frame.attn.num_heads
        rope = deepcopy(satellite_frame.attn.rope)
        rope.sparse = True
        self.matcher = MapMatcher(embed_dim, heads)
        self.matcher.initialize_from(satellite_frame)
        self.map_pe = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, 64))
        self.ray_pe = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, embed_dim))
        self.fusion = nn.Linear(embed_dim + 64, embed_dim, bias=False)
        self.spatial_blocks = nn.ModuleList(
            GatedAttentionBlock(embed_dim, heads, rope=rope, init_values=.1) for _ in range(2))
        self.grav_spatial_blocks = deepcopy(self.spatial_blocks)
        for role in ('grav', 'scale', 'yaw', 'xy'):
            setattr(self, 'q_' + role, nn.Parameter(torch.randn(1, 1, embed_dim) * .02))
        self.grav_read = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.grav_temporal = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.match_read = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.match_temporal = GatedAttentionBlock(embed_dim, heads, init_values=1.)
        self.gravity_head = alignment_mlp(embed_dim, 3, bias=[0., 0., -1.])
        self.scale_head = alignment_mlp(embed_dim, 1, bias=[math.log(SAH_DISTANCE_M)])
        self.scale_geom_read = GatedAttentionBlock(embed_dim, heads, init_values=.01)
        if not self.relative_height:
            self.q_agl = nn.Parameter(torch.randn(1, 1, embed_dim) * .02)
            self.agl_read = GatedAttentionBlock(embed_dim, heads, init_values=1.)
            self.agl_temporal = GatedAttentionBlock(embed_dim, heads, init_values=1.)
            self.agl_head = alignment_mlp(embed_dim, 1, bias=[math.log(SAH_DISTANCE_M)])
        self.yaw_head = alignment_mlp(embed_dim, 2, bias=[1., 0.])
        self.xy_head = alignment_mlp(embed_dim, 2, bias=[1., 1.])
        self.up_aux_head = nn.Linear(embed_dim, 2)

    def enable_prior(self):
        """Attach the V33 readout after importing the absolute V32 weights."""
        self.prior_read = deepcopy(self.match_read)
        self.prior_read.attn.rope = deepcopy(self.spatial_blocks[0].attn.rope)
        for head in (self.xy_head, self.yaw_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def enable_view_xy(self, refiner):
        """Initialize V34 after loading the trained satellite attention."""
        self.xy_read = deepcopy(refiner.satellite_global).requires_grad_(True)
        self.xy_gates = nn.Parameter(refiner.global_gates.detach().clone())
        self.xy_head = alignment_mlp(self.q_xy.shape[-1], 2)

    def enable_response_xy(self):
        # Persist the readout convention for inference, including weights-only exports.
        self.register_buffer('xy_view_skip', torch.zeros(()))

    def enable_joint_xy_yaw(self, source=None):
        if hasattr(self, 'xy_view_skip'):
            del self.xy_view_skip
        if hasattr(self, 'prior_read'):
            del self.prior_read
        del self.yaw_head
        self.xy_head = alignment_mlp(self.q_xy.shape[-1], 3)
        if source:
            weights = torch.load(source, weights_only=False, map_location='cpu', mmap=True)['model']
            for name, module in [('final_frame', self.xy_read), ('delta_head', self.xy_head)]:
                prefix = 'alignment_head.' + name + '.'
                module.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
            with torch.no_grad():
                self.xy_gates.copy_(weights['alignment_head.final_gates'])

    def enable_registration(self, source=None):
        from .registration import Registration
        self.registration = Registration('I')
        if source:
            self.registration.load_state_dict(torch.load(source, map_location='cpu', weights_only=True))

    def enable_fused_read(self):
        """Use a separate copy so pose supervision can specialize the readout."""
        if hasattr(self, 'yaw_head'):
            raise ValueError('Fused readout requires joint XY/Yaw')
        self.xy_match_read = deepcopy(self.match_read)
        # Keep the V36 skip dominant but allow gradients from the first step.
        with torch.no_grad():
            self.xy_match_read.ls1.gamma.mul_(0.1)
            self.xy_match_read.ls2.gamma.mul_(0.1)

    def read_view_xy(self, *args):
        return self.read_view_delta(*args)[0]

    def read_view_delta(self, view, spatial, pos, mask, prior, evidence=None):
        initial = prior.float().reshape(8)
        direction = initial[3:5]
        location = (pos.flip(-1).float() - .5) * self.patch_size - .5
        local = rotate_xy(location - initial[6:], direction, inverse=True)
        kwargs = dict(mask=mask[:, None, None, :], pos=local.flip(-1) / self.patch_size)
        if hasattr(self, 'xy_view_skip'):
            block, gates = self.xy_read, self.xy_gates
            att = block.attn(block.norm1(view), context=block.norm1(spatial), **kwargs)
            x = self.xy_view_skip * view + gates[0] * block.ls1(att)
            token = gates[2] * (x + gates[1] * block.ls2(block.mlp(block.norm2(x))))
        else:
            token = self.xy_read(view, self.xy_gates, context=spatial, **kwargs)
        if hasattr(self, 'xy_match_read'):
            if evidence is None:
                raise ValueError('Missing fused UAV patches for joint XY/Yaw')
            token = self.xy_match_read(token, context=evidence)
        with torch.autocast(device_type=view.device.type, enabled=False):
            delta = self.xy_head(token[0, 0].float())
            return rotate_xy(delta[:2] * SAH_XY_PX, direction), delta[2:]

    def forward(self, view, spatial, pos, mask, uav, uav_pos, camera_tokens, intrinsics,
                *, gsd, supervised=False, prior=None):
        dim = uav.shape[-1]
        with torch.autocast(device_type=uav.device.type, enabled=False):
            rays = patch_rays(uav_pos, intrinsics, self.patch_size)
            location = (pos.flip(-1).float() - .5) * self.patch_size - .5
            pe = self.map_pe(location / 512.)
        visual, matching = self.matcher(uav, spatial, pe, mask, pos, supervised or hasattr(self, 'registration'))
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
        if self.training:
            aux = F.normalize(self.up_aux_head(geom[:, 1:]).float(), dim=-1)

        tokens = spatial_stream(geometry + self.fusion(visual), self.spatial_blocks)
        queries = torch.cat((self.q_scale, self.q_yaw, self.q_xy), 1) + F.layer_norm(view, (dim,))
        evidence = tokens[:, 1:].reshape(1, -1, dim)
        scene = self.match_read(queries, context=evidence)
        seq = torch.cat((scene, state.detach().reshape(1, 1, dim), tokens[:, 0][None]), 1)
        scale, heading, center = self.match_temporal(seq)[0, :3].unbind()
        view_delta = None
        joint = not hasattr(self, 'yaw_head')
        tracking = joint or hasattr(self, 'prior_read')
        if tracking:
            initial = prior.float().reshape(8)
            direction = initial[3:5]
            if joint:
                view_delta, angle = self.read_view_delta(view, spatial, pos, mask, initial, evidence)
            else:
                local = rotate_xy(location - initial[6:], direction, inverse=True)
                queries = torch.stack((heading, center))[None]
                heading, center = self.prior_read(
                    queries, context=spatial, mask=mask[:, None, None, :],
                    pos=local.flip(-1) / self.patch_size)[0].unbind()
                if hasattr(self, 'xy_read'):
                    view_delta = self.read_view_xy(view, spatial, pos, mask, initial)
        # Geometry is read-only here. Preserve the gravity path and avoid
        # routing AGL gradients through the matching or scale queries.
        context = geom.detach()
        scale = self.scale_geom_read(scale.reshape(1, 1, dim),
                                     context=context.reshape(1, -1, dim))[0, 0]
        if not self.relative_height:
            agl = self.agl_read(self.q_agl, context=context[:, 1:].reshape(1, -1, dim))
            agl_seq = torch.cat((agl, state.detach().reshape(1, 1, dim), context[:, 0][None]), 1)
            agl_state = self.agl_temporal(agl_seq)[0, 0]
        with torch.autocast(device_type=uav.device.type, enabled=False):
            up = _unit(self.gravity_head(state.float()), (0., 0., 1.))
            if not joint:
                angle = self.yaw_head(heading.float())
            if tracking:
                delta = (torch.cat((angle.cos(), angle.sin())) if joint else
                         _unit(angle + angle.new_tensor([1., 0.]), (1., 0.)))
                yaw = rotate_xy(delta, direction)
                if view_delta is None:
                    view_delta = rotate_xy(self.xy_head(center.float()) * SAH_XY_PX, direction)
                if hasattr(self, 'registration'):
                    from .registration import registration_inputs
                    unit = torch.as_tensor(gsd, device=uav.device).float().reshape(())
                    x = registration_inputs(matching, mask, uav, spatial, camera_tokens, rays,
                                            uav_pos, location, initial, yaw, unit)
                    view_delta = self.registration(x, initial.new_zeros(1, 2))[0] / unit
                translation = dict(xy_c0=initial[6:] + view_delta)
            else:
                yaw = _unit(angle, (1., 0.))
                translation = dict(xy_center=self.xy_head(center.float()) * 512.)
            log_gsd = torch.as_tensor(gsd, device=uav.device).float().reshape(()).log()
            result = dict(up=up, yaw=yaw, log_scale=self.scale_head(scale.float()) - log_gsd,
                          **translation, matching=matching, up_aux=aux)
            if not self.relative_height:
                result['agl_px'] = (self.agl_head(agl_state.float())[0] - log_gsd).exp()
            return result
