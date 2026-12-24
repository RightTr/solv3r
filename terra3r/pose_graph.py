"""Differentiable fixed-lag Sim(3) graph. All spatial observations use metres."""
from dataclasses import dataclass, replace
import math
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .streaming import DEFAULT_OVERLAP, window_step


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
            gravity, scale = frame_var.mean(0).reciprocal().unbind()
        return dict(zip(CONF_KEYS, (xy, scale, yaw, gravity)))


@dataclass
class Window:
    """One shared Sim(3) for all cameras in a chunk."""
    translation: torch.Tensor
    rotation: torch.Tensor
    log_scale: torch.Tensor
    centers: torch.Tensor
    orientations: torch.Tensor
    log_ranges: torch.Tensor | None
    conf: torch.Tensor | None

    def detach(self):
        return replace(self, **{key: (value.detach() if value is not None else None) for key, value in vars(self).items()})

    def with_z(self, z):
        return replace(self, translation=torch.cat((self.translation[:, :2], z.reshape(1, 1)), -1))

    def transform(self, points):
        """Apply the chunk transform to any subset of camera centers or points."""
        rotated = points.to(self.rotation) @ self.rotation[0].T
        return self.translation[0] + self.log_scale[0].exp() * rotated

    @property
    def xyz(self):
        return self.transform(self.centers)

    @property
    def rotations(self):
        return self.rotation @ self.orientations


def observe(output, crop, canonical, *, graph=True):
    from .network.cameras import pose_enc_to_extri_intri

    state = output['geo_state']
    phi = state['phi']
    affine = crop.pixel_to_global[:2].to(device=phi.device, dtype=torch.double)
    rotation = chunk_rotation(phi, affine[:, :2] / crop.gsd)
    log_scale = phi[5:6].double() + math.log(crop.gsd)
    cameras = canonical['cameras']
    log_ranges = conf = None
    if graph:
        # Compare physical camera-to-surface distances across canonical scales.
        offsets = canonical['points'][:, ::8, ::8] - cameras[:, None, None]
        finite = torch.isfinite(offsets).all(-1)
        distances = torch.where(finite[..., None], offsets, 0.).norm(dim=-1)
        ranges = distances.masked_fill(~finite, torch.nan).flatten(1).nanmedian(1).values
        log_ranges = ranges.nan_to_num().clamp_min(1e-6).log().masked_fill(~(ranges > 0), torch.nan).double()
        conf = observation_conf(state).double()
    orientations = pose_enc_to_extri_intri(output['pose_enc'].float())[0][:, :3, :3]
    xy = affine[:, :2] @ phi[6:8].double() + affine[:, 2]
    return Window(F.pad(xy, (0, 1)).reshape(-1, 3), rotation, log_scale,
                  cameras.double(), orientations.double(), log_ranges, conf)


def observation_conf(state):
    """One precision vector per graph node, including pooled tilt and scale for chunks."""
    return torch.stack([state[key] for key in CONF_KEYS], -1).reshape(1, 4)


def chunk_rotation(phi, raster_to_map):
    """Map the chunk's reconstruction basis into the physical map basis."""
    from .network.sah import chunk_axes
    axes = chunk_axes(phi.to(raster_to_map))
    return torch.cat((raster_to_map @ axes[:2], axes[2:]))[None]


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


def _features(node, eye=None):
    """Shared camera values and, during optimization, their Sim(3) Jacobian."""
    n = len(node.centers)
    # Shared frames must agree in physical coordinates across different window gauges.
    xyz, axes = node.xyz, node.rotations.mT
    scale = node.log_ranges + node.log_scale
    value = torch.cat((xyz, axes.flatten(1), scale[:, None]), 1)
    if eye is None:
        return value
    arm = xyz - node.translation
    position_jac = torch.cat((eye[:3, :3].expand(n, 3, 3), -_skew(arm), arm[..., None]), -1)
    rotation_jac = F.pad(-_skew(axes).reshape(n, 9, 3), (3, 1))
    jac = torch.cat((position_jac, rotation_jac, eye[6:].expand(n, 1, 7)), 1)
    return value, jac


def _anchors(node, target, eye):
    xy, scale, yaw, gravity = target.conf[0].sqrt().unbind()
    weights = torch.stack((xy, xy, yaw, gravity, gravity, gravity, scale))
    delta = node.translation[0, :2] - target.translation[0, :2]
    rot, jr = _rotation_error(node.rotation @ target.rotation.mT)
    error = torch.cat((delta, rot[0], node.log_scale - target.log_scale))
    jac = torch.cat((eye[:2], F.pad(jr[0], (3, 1)), eye[6:]))
    return error * weights, jac * weights[:, None]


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
    """Optimize up to two chunk transforms using all shared camera observations."""
    def __init__(self, overlap=DEFAULT_OVERLAP):
        window_step(overlap)
        self.overlap = overlap
        self.pending = self.boundary = None

    def push(self, node):
        if len(node.translation) != 1 or len(node.rotation) != 1 or node.log_scale.numel() != 1:
            raise ValueError('Expected one Sim(3) per chunk')
        k = self.overlap
        if self.pending is None:
            # The first chunk already satisfies its only anchor.
            self.pending = node.detach()
            return None, node
        target = node.with_z(self.pending.xyz[-k, 2])
        previous, current = self.pending, target
        eye = torch.eye(7, device=node.rotation.device, dtype=node.rotation.dtype)
        weights = eye.new_tensor([10.] * 3 + [1 / (math.sqrt(2) * .01)] * 9 + [50.])
        for _ in range(4):
            e0, j0 = _anchors(previous, self.pending, eye)
            e1, j1 = _anchors(current, target, eye)
            residuals = [e0, e1]
            jacobians = [torch.block_diag(j0, j1)]

            def edge(error, jac):
                # Each shared camera constrains the same pair of Sim(3) nodes.
                weight = (weights * torch.isfinite(error)).flatten()
                residuals.append(error.nan_to_num().flatten() * weight)
                jacobians.append(jac.flatten(0, 1) * weight[:, None])

            left, jl = _features(previous, eye)
            right, jr = _features(current, eye)
            if self.boundary is not None:
                edge(left[:k] - self.boundary, F.pad(jl[:k], (0, 7)))
            edge(left[-k:] - right[:k], torch.cat((jl[-k:], -jr[:k]), -1))
            j, r = torch.cat(jacobians), torch.cat(residuals)
            if self.boundary is None:
                # Fix only the first frame's Z. All other heights remain observable via edges.
                j = torch.cat((j[:, :2], j[:, 3:]), 1)
            step = _solve_graph_increment(j, r)
            if self.boundary is None:
                step = torch.cat((step[:2], step.new_zeros(1), step[2:]))
            previous = _update(previous, step[None, :7])
            current = _update(current, step[None, 7:])
        self.boundary = _features(previous.detach())[-k:]
        # Detach only the state carried to the next optimizer step.
        self.pending = node.with_z(current.translation[:, 2]).detach()
        return previous, current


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


def graph_loss(solved, gt, gt_scale, clip_origin_z):
    """Supervise the current window after the fixed-lag graph update."""
    xyz = solved.xyz
    # Use the graph's vertical gauge throughout the clip, including overlapping frames.
    target = gt[:, :3, 3].clone()
    target[:, 2] -= clip_origin_z
    translation = xyz - target
    step = translation.diff(dim=0)
    rot = solved.rotations - gt[:, :3, :3]
    valid_scale = torch.isfinite(gt_scale) & (gt_scale > 0)
    scale = solved.log_scale - torch.where(valid_scale, gt_scale, 1.).log()

    def huber(error, beta):
        return F.smooth_l1_loss(error, torch.zeros_like(error), beta=beta)

    scale_loss = torch.where(valid_scale, huber(scale, .05), 0.)
    return dict(graph_translation=huber(translation, 1.), graph_step=huber(step, .1), graph_rotation=huber(rot, .02),
                graph_scale=scale_loss,
                graph_xy_m=translation[:, :2].detach().norm(dim=-1).mean(),
                graph_z_m=translation[:, 2].detach().abs().mean(), graph_dz_m=step[:, 2].detach().abs().mean())
