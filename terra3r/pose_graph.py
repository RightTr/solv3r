"""Differentiable fixed-lag Sim(3) graph. All spatial observations use metres."""
from dataclasses import dataclass, replace
import math
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .streaming import WINDOW_SIZE, window_step


CONF_KEYS = ('xy_conf', 'scale_conf', 'yaw_conf', 'gravity_conf')


def _conf_head(dim, std):
    head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 2))
    nn.init.zeros_(head[-1].weight)
    with torch.no_grad():
        head[-1].bias.copy_(torch.tensor([2 * math.log(s) for s in std]))
    return head


class PoseConfidence(nn.Module):
    """Independent log variances from the final RoPE query and per-frame geometry."""
    def __init__(self, geometry_dim, view_dim):
        super().__init__()
        self.xy_yaw = _conf_head(view_dim, (.8, .05))
        self.gravity_scale = _conf_head(geometry_dim, (.05, .05))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        if prefix + 'head.3.weight' in state_dict:
            # The joint LayerNorm and hidden layer cannot be split without mixing inputs.
            warnings.warn('Replacing joint pose confidence with newly initialized heads. Recalibrate before use.')
            for key in list(state_dict):
                if key.startswith(prefix + 'head.'):
                    del state_dict[key]
            state_dict.update(self.state_dict(prefix=prefix))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, geometry, view, disagreement):
        with torch.autocast(device_type=geometry.device.type, enabled=False):
            xy, yaw = (-self.xy_yaw(view.float()).clamp(-14, 12)).exp().unbind(-1)
            # Equal-weight mixture of frame predictions. Tilt has two degrees of freedom.
            frame_var = self.gravity_scale(geometry.float()).clamp(-14, 12).exp()
            frame_var = (frame_var + disagreement.float()).clamp_max(math.exp(12))
            frame_gravity, frame_scale = frame_var.reciprocal().unbind(-1)
            if view.ndim == 1:
                gravity, scale = frame_var.mean(0).reciprocal().unbind()
            else:
                gravity, scale = frame_gravity, frame_scale
        result = dict(zip(CONF_KEYS, (xy, scale, yaw, gravity)))
        result['frame_gravity_conf'], result['frame_scale_conf'] = frame_gravity, frame_scale
        return result


@dataclass
class Window:
    """N cameras with either one shared Sim(3) or N per-camera transforms."""
    translation: torch.Tensor
    rotation: torch.Tensor
    log_scale: torch.Tensor
    centers: torch.Tensor
    orientations: torch.Tensor
    log_ranges: torch.Tensor
    conf: torch.Tensor | None

    def detach(self):
        return replace(self, **{key: (value.detach() if value is not None else None) for key, value in vars(self).items()})

    def with_z(self, z):
        return replace(self, translation=torch.cat((self.translation[:, :2], z.expand_as(self.log_scale)[:, None]), -1))

    def transform(self, points, frames=slice(None)):
        """Apply the selected frame transforms to centers or dense point maps."""
        # Broadcast only at readout. A chunk has one set of optimizable parameters.
        n = len(self.centers)
        rotation = self.rotation.expand(n, -1, -1)[frames]
        translation = self.translation.expand(n, -1)[frames]
        scale = self.log_scale.expand(n)[frames].exp()
        shape = points.shape
        rotated = points.to(rotation).reshape(*rotation.shape[:-2], -1, 3) @ rotation.mT
        return (translation[..., None, :] + scale[..., None, None] * rotated).reshape(shape)

    @property
    def xyz(self):
        return self.transform(self.centers)

    @property
    def log_camera_range(self):
        """Physical camera-to-surface range, independent of the window origin and scale."""
        return self.log_ranges + self.log_scale

    @property
    def rotations(self):
        return self.rotation @ self.orientations


def observe(output, crop, canonical, *, graph=True):
    from .network.cameras import pose_enc_to_extri_intri

    state = output['geo_state']
    phi = state['phi']
    affine = crop.pixel_to_global[:2].to(device=phi.device, dtype=torch.double)
    rotation = frame_rotations(output, affine[:, :2] / crop.gsd)
    log_scale = observation_log_scale(output).double() + math.log(crop.gsd)
    cameras = canonical['cameras']
    if 'camera_range_ratio' in state:
        # A graph node transforms the shared window. Divide the predicted metric
        # camera range by its size in window units before applying it to centers.
        log_ranges = state['camera_range_ratio'].double().log()
        log_scale = log_scale - log_ranges
    else:
        points = canonical['points'][:, ::8, ::8]
        offsets = points - cameras[:, None, None]
        finite = torch.isfinite(offsets).all(-1)
        distances = torch.where(finite[..., None], offsets, 0.).norm(dim=-1)
        ranges = distances.masked_fill(~finite, torch.nan).flatten(1).nanmedian(1).values
        log_ranges = ranges.nan_to_num().clamp_min(1e-6).log().masked_fill(~(ranges > 0), torch.nan)
    orientations = pose_enc_to_extri_intri(output['pose_enc'].float())[0][:, :3, :3]
    conf = observation_conf(state).double() if graph else None
    if 'frame_phi' in state:
        # The graph state maps canonical coordinates, SAH measures camera centers.
        pixels = state['frame_phi'][:, 6:8].double()
        xy = pixels @ affine[:, :2].T + affine[:, 2]
        xy = xy - (rotation[:, :2] @ cameras.double()[..., None]).squeeze(-1) * log_scale.exp()[:, None]
    else:
        xy = affine[:, :2] @ phi[6:8].double() + affine[:, 2]
    return Window(F.pad(xy, (0, 1)).reshape(-1, 3), rotation, log_scale,
                  cameras.double(), orientations.double(), log_ranges.double(), conf)


def observation_conf(state):
    """One precision vector per graph node, including pooled tilt and scale for chunks."""
    return torch.stack([state[key] for key in CONF_KEYS], -1).reshape(-1, 4)


def observation_log_scale(output):
    state = output['geo_state']
    if 'frame_phi' in state:
        return state['frame_phi'][:, 5]
    return state['phi'][5:6]


def frame_rotations(output, raster_to_map):
    """Map the canonical frame axes into the physical map basis."""
    from .network.sah import camera_axes
    state = output['geo_state']
    if 'frame_axes' in state:
        axes = state['frame_axes'].to(raster_to_map)
    else:
        phi = state['phi'].to(raster_to_map)
        axes = camera_axes(phi[None])
    return torch.cat((raster_to_map @ axes[:, :2], axes[:, 2:]), 1)


def _skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*v.shape[:-1], 3, 3)


def _rotation_error(r):
    """World-Z twist and up-vector residuals for batched R_pred @ R_target.T."""
    y, x = r[:, 1, 0] - r[:, 0, 1], r[:, 0, 0] + r[:, 1, 1]
    x = torch.where(x.square() + y.square() < 1e-16, x + 1e-8, x)
    yaw = torch.atan2(y, x)
    tilt = r[:, 2] - r.new_tensor([0., 0., 1.])
    dx = torch.stack((-r[:, 2, 1], r[:, 2, 0], -y), -1)
    dy = torch.stack((-r[:, 2, 0], -r[:, 2, 1], x), -1)
    dyaw = (x[:, None] * dy - y[:, None] * dx) / (x.square() + y.square()).clamp_min(1e-16)[:, None]
    jac = torch.cat((dyaw[:, None], torch.stack((r[:, 1], -r[:, 0], torch.zeros_like(r[:, 0])), -1)), 1)
    return torch.cat((yaw[:, None], tilt), 1), jac


def _features(node, eye, *, camera):
    """Per-frame value and local Jacobian for XYZ, rotation axes and log scale."""
    n = len(node.centers)
    if camera:
        # Shared frames must agree in physical coordinates across different window gauges.
        xyz, rotation = node.xyz, node.rotations
        scale = node.log_camera_range
        arm = xyz - node.translation
        position_jac = torch.cat((eye[:3, :3].expand(n, 3, 3), -_skew(arm), arm[..., None]), -1)
    else:
        # Within a window, neighboring frames estimate the same canonical-to-map transform.
        xyz, rotation, scale = node.translation, node.rotation, node.log_scale
        position_jac = eye[:3].expand(n, 3, 7)
    axes = rotation.mT
    rotation_jac = F.pad(-_skew(axes).reshape(n, 9, 3), (3, 1))
    value = torch.cat((xyz, axes.flatten(1), scale[:, None]), 1)
    jac = torch.cat((position_jac, rotation_jac, eye[6:].expand(n, 1, 7)), 1)
    return value, jac


def _anchors(node, target, eye, per_camera=False):
    n = len(node.translation)
    xy, scale, yaw, gravity = target.conf.sqrt().unbind(-1)
    weights = torch.stack((xy, xy, yaw), 1)
    if per_camera:
        delta = node.xyz[:, :2] - target.xyz[:, :2]
        _, camera_jac = _features(node, eye, camera=True)
        jac_xy = camera_jac[:, :2]
    else:
        # Exactly one observation of the window origin and orientation.
        delta = node.translation[:, :2] - target.translation[:, :2]
        jac_xy = eye[:2].expand(n, 2, 7)
    weights = torch.cat((weights, gravity[:, None].expand(n, 3), scale[:, None]), 1)
    rot, jr = _rotation_error(node.rotation @ target.rotation.mT)
    error = torch.cat((delta, rot,
                       (node.log_scale - target.log_scale)[:, None]), 1)
    jac = torch.cat((jac_xy, F.pad(jr, (3, 1)), eye[6:].expand(n, 1, 7)), 1)
    return error * weights, jac * weights[..., None]


def _update(node, delta):
    omega = delta[:, 3:6]
    angle = omega.norm(dim=-1)[:, None, None]
    skew = _skew(omega)
    first = skew @ node.rotation
    rotation = (node.rotation + torch.sinc(angle / math.pi) * first
                + .5 * torch.sinc(angle / (2 * math.pi)).square() * (skew @ first))
    return replace(node, translation=node.translation + delta[:, :3], rotation=rotation,
                   log_scale=node.log_scale + delta[:, 6].clamp(-.3, .3))


def _solve_graph_increment(jacobian, residual):
    """Differentiable minimizer of ||J d + r||² + dᵀ D d after gauge fixing."""
    gram = jacobian.T @ jacobian
    # Positive damping makes the linearized objective strictly convex even
    # with rank-deficient observations. Keep J, D and r connected to autograd.
    damping = 1e-5 * gram.diagonal() + 1e-6
    return torch.linalg.solve(gram + torch.diag(damping), -(jacobian.T @ residual))


class Sim3Graph:
    """Fixed-lag graph with one Sim(3) per chunk or one per camera."""
    def __init__(self, frame_alignment=False):
        self.per_camera = frame_alignment
        self.overlap = WINDOW_SIZE - window_step(frame_alignment)
        self.pending = self.boundary = None

    def push(self, node):
        k = self.overlap
        if self.pending is None:
            raw = [node]
        else:
            raw = [self.pending, node.with_z(self.pending.xyz[-k, 2])]
        eye = torch.eye(7, device=node.rotation.device, dtype=node.rotation.dtype)
        weights = eye.new_tensor([10.] * 3 + [1 / (math.sqrt(2) * .01)] * 9 + [50.])
        sizes = [len(w.translation) for w in raw]
        width = 7 * sum(sizes)
        windows = raw
        for _ in range(4):
            errors, blocks = zip(*[_anchors(w, t, eye, self.per_camera) for w, t in zip(windows, raw)])
            residuals = [torch.cat(errors).flatten()]
            jacobians = [torch.block_diag(*torch.cat(blocks).unbind())]

            def edge(error, left, start, right=None, end=None):
                def place(jac, index):
                    # All overlapping cameras in a chunk differentiate with
                    # respect to the same seven columns.
                    block = torch.block_diag(*jac.unbind()) if self.per_camera else jac.flatten(0, 1)
                    return F.pad(block, (7 * index, width - 7 * index - block.size(1)))
                jac = place(left, start)
                if right is not None:
                    jac = jac - place(right, end)
                weight = (weights * torch.isfinite(error)).flatten()
                residuals.append(error.nan_to_num().flatten() * weight)
                jacobians.append(jac * weight[:, None])

            if self.per_camera:
                offset = 0
                for w in windows:
                    value, jac = _features(w, eye, camera=False)
                    edge(value[:-1] - value[1:], jac[:-1], offset, jac[1:], offset + 1)
                    offset += len(w.centers)
            left, jl = _features(windows[0], eye, camera=True)
            if self.boundary is not None:
                edge(left[:k] - self.boundary, jl[:k], 0)
            if len(windows) == 2:
                right, jr = _features(windows[1], eye, camera=True)
                start = sizes[0] - k if self.per_camera else 0
                edge(left[-k:] - right[:k], jl[-k:], start, jr[:k], sizes[0])
            j, r = torch.cat(jacobians), torch.cat(residuals)
            if self.boundary is None:
                # Fix only the first frame's Z. All other heights remain observable via edges.
                j = torch.cat((j[:, :2], j[:, 3:]), 1)
            step = _solve_graph_increment(j, r)
            if self.boundary is None:
                step = torch.cat((step[:2], step.new_zeros(1), step[2:]))
            windows = [_update(w, d) for w, d in zip(windows, step.reshape(-1, 7).split(sizes))]
        if len(windows) == 2:
            self.boundary = _features(windows[0], eye, camera=True)[0][-k:].detach()
        current = windows[-1]
        # Detach only the state carried to the next optimizer step.
        self.pending = node.with_z(current.translation[:, 2]).detach()
        return (windows[0] if len(windows) == 2 else None), current


def confidence_nll(conf, delta_xy_m, log_scale, gt_scale_m, rotation_error):
    """Calibrate one residual per observation."""
    xy, scale, yaw, gravity = conf.unbind(-1)
    rot, _ = _rotation_error(rotation_error.detach())
    yaw_loss = .5 * (yaw * rot[:, 0].square() - yaw.log())
    gravity_loss = .5 * gravity * rot[:, 1:].square().sum(-1) - gravity.log()
    xy_loss = .5 * xy * delta_xy_m.detach().square().sum(-1) - xy.log()
    valid = torch.isfinite(gt_scale_m) & (gt_scale_m > 0)
    target = torch.where(valid, gt_scale_m, torch.ones_like(gt_scale_m)).log()
    residual = (log_scale - target).detach()
    scale_loss = .5 * (scale * residual.square() - scale.log())
    return (xy_loss + yaw_loss + gravity_loss + torch.where(valid, scale_loss, 0.)).mean()


def graph_loss(solved, gt, gt_scale, clip_origin_z, *, camera_canonical):
    """Supervise the current window after the fixed-lag graph update."""
    xyz = solved.xyz
    # Use the graph's vertical gauge throughout the clip, including overlapping frames.
    target = gt[:, :3, 3].clone()
    target[:, 2] -= clip_origin_z
    translation = xyz - target
    step = translation.diff(dim=0)
    rot = solved.rotations - gt[:, :3, :3]
    solved_scale = solved.log_camera_range if camera_canonical else solved.log_scale
    valid_scale = torch.isfinite(gt_scale) & (gt_scale > 0)
    scale = solved_scale - torch.where(valid_scale, gt_scale, 1.).log()

    def huber(error, beta):
        return F.smooth_l1_loss(error, torch.zeros_like(error), beta=beta)

    scale_error = F.smooth_l1_loss(scale, torch.zeros_like(scale), beta=.05, reduction='none')
    scale_loss = torch.where(valid_scale, scale_error, 0.).sum() / valid_scale.expand_as(scale).sum().clamp_min(1)
    return dict(graph_translation=huber(translation, 1.), graph_step=huber(step, .1), graph_rotation=huber(rot, .02),
                graph_scale=scale_loss,
                graph_xy_m=translation[:, :2].detach().norm(dim=-1).mean(),
                graph_z_m=translation[:, 2].detach().abs().mean(), graph_dz_m=step[:, 2].detach().abs().mean())
