"""Differentiable fixed-lag Sim(3) graph. All spatial observations use metres."""
from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F


PRECISIONS = ('xy_precision', 'scale_precision', 'yaw_precision', 'gravity_precision')


class PoseConfidence(nn.Module):
    """XY, log-scale, heading and tilt precisions."""
    def __init__(self, camera_dim, view_dim):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(camera_dim + view_dim), nn.Linear(camera_dim + view_dim, 128),
                                  nn.GELU(), nn.Linear(128, 4))
        nn.init.zeros_(self.head[-1].weight)
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([2 * math.log(s) for s in (.8, .05, .05, .05)]))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Preserve learned XY / scale rows in old checkpoints.
        for name, param in self.head[-1].named_parameters():
            key = prefix + 'head.3.' + name
            if key in state_dict and state_dict[key].shape[0] == 2:
                old = state_dict[key]
                state_dict[key] = torch.cat((old, param.detach()[2:].to(old)))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, camera, view):
        with torch.autocast(device_type=camera.device.type, enabled=False):
            x = torch.cat((camera.float().mean(0), view.float().flatten()))
            precision = (-self.head(x).clamp(-14, 12)).exp()
        return dict(zip(PRECISIONS, precision.unbind()))


@dataclass
class Window:
    translation: torch.Tensor
    rotation: torch.Tensor
    log_scale: torch.Tensor
    centers: torch.Tensor
    orientations: torch.Tensor
    log_ranges: torch.Tensor
    precision: torch.Tensor

    def with_z(self, z):
        return replace(self, translation=torch.cat((self.translation[:2], z.reshape(1))))

    def transform(self, points):
        return self.translation + self.log_scale.exp() * (points.to(self.rotation) @ self.rotation.T)

    @property
    def xyz(self):
        return self.transform(self.centers)

    @property
    def rotations(self):
        return self.rotation @ self.orientations


def observe(output, crop, canonical):
    from .network.cameras import pose_enc_to_extri_intri
    from .network.sah import satellite_axes

    state = output['geo_state']
    phi, up, x, y = satellite_axes(state['phi'])
    affine = crop.pixel_to_global[:2].to(device=phi.device, dtype=torch.double)
    xy = affine[:, :2] @ phi[6:8].double() + affine[:, 2]
    # Both the raster and satellite basis have downward Y, cancelling the reflection.
    horizontal = affine[:, :2] @ torch.stack((x, y)).double() / crop.gsd
    rotation = torch.cat((horizontal, up[None].double()))
    cameras = canonical['cameras']
    points = canonical['points'][:, ::8, ::8]
    offsets = points - cameras[:, None, None]
    finite = torch.isfinite(offsets).all(-1)
    distances = torch.where(finite[..., None], offsets, 0.).norm(dim=-1)
    ranges = distances.masked_fill(~finite, torch.nan).flatten(1).nanmedian(1).values
    log_ranges = ranges.nan_to_num().clamp_min(1e-6).log().masked_fill(~(ranges > 0), torch.nan)
    orientations = pose_enc_to_extri_intri(output['pose_enc'].float())[0][:, :3, :3]
    precision = (torch.stack([state[k] for k in PRECISIONS])
                 if 'xy_precision' in state else phi.new_tensor([1., 1., 400., 400.]))
    return Window(F.pad(xy, (0, 1)), rotation, phi[5].double() + math.log(crop.gsd),
                  cameras.double(), orientations.double(), log_ranges.double(), precision.double())


def _skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*v.shape[:-1], 3, 3)


def _rotation_error(r):
    """World-Z twist and up-vector residual for R_pred @ R_target.T."""
    y, x = r[1, 0] - r[0, 1], r[0, 0] + r[1, 1]
    # Twist is undefined at upside-down tilt.
    x = torch.where(x.square() + y.square() < 1e-16, x + 1e-8, x)
    yaw = torch.atan2(y, x)
    tilt = r[2] - r.new_tensor([0., 0., 1.])
    dx = torch.stack((-r[2, 1], r[2, 0], -y))
    dy = torch.stack((-r[2, 0], -r[2, 1], x))
    dyaw = (x * dy - y * dx) / (x.square() + y.square()).clamp_min(1e-16)
    jac = torch.cat((dyaw[None], torch.stack((r[1], -r[0], torch.zeros_like(r[0])), 1)))
    return torch.cat((yaw[None], tilt)), jac


def _features(node, frames=None):
    """Observation and Jacobian for additive t, left SO(3) increment and log s."""
    eye = torch.eye(7, dtype=node.rotation.dtype, device=node.rotation.device)
    if frames is None:
        xyz, rotation, scale = node.translation[:2], node.rotation, node.log_scale
        position_jac = eye[:2]
    else:
        xyz, rotation = node.xyz[frames], node.rotations[frames]
        scale = node.log_ranges[frames] + node.log_scale
        arm = xyz - node.translation
        position_jac = torch.cat((eye[:3, :3].expand(len(xyz), 3, 3), -_skew(arm), arm[..., None]), -1)
    axes = rotation.transpose(-1, -2).reshape(-1, 3)
    rotation_jac = F.pad(-_skew(axes), (3, 1))
    value = torch.cat((xyz.flatten(), axes.flatten(), scale.flatten()))
    jac = torch.cat((position_jac.reshape(-1, 7), rotation_jac.reshape(-1, 7), eye[6:].expand(scale.numel(), 7)))
    return value, jac


def _update(node, delta):
    omega = delta[3:6]
    angle = omega.norm()
    skew = _skew(omega)
    # Rodrigues with finite derivatives at the identity.
    rotation = node.rotation + torch.sinc(angle / math.pi) * (skew @ node.rotation)
    rotation = rotation + .5 * torch.sinc(angle / (2 * math.pi)).square() * (skew @ skew @ node.rotation)
    return replace(node, translation=node.translation + delta[:3], rotation=rotation,
                   log_scale=node.log_scale + delta[6].clamp(-.3, .3))


class Sim3Graph:
    """Jointly refine two windows, retaining the last finalized overlap as a fixed boundary."""
    def __init__(self):
        self.pending = self.boundary = None

    def push(self, node):
        if self.pending is None:
            self.pending = node.with_z(node.translation.new_zeros(()))
            return None, self.pending
        # The shared camera supplies a starting point only. No measured Z enters the solve.
        node = node.with_z(self.pending.xyz[-2, 2])
        raw = (self.pending, node)
        anchors = []
        for window in raw:
            xy, scale, yaw, gravity = window.precision.sqrt().unbind()
            anchors.append(torch.cat((xy.expand(2), yaw[None], gravity.expand(3), scale[None])))
        # Shared camera positions, orientations and log scene ranges (two frames).
        overlap = node.translation.new_tensor([10.] * 6 + [1 / (math.sqrt(2) * .01)] * 18 + [50.] * 2)
        a, b = raw
        for _ in range(4):
            residuals, jacobians = [], []
            for i, window in enumerate((a, b)):
                target, weight = raw[i], anchors[i]
                rot, jr = _rotation_error(window.rotation @ target.rotation.T)
                error = torch.cat((window.translation[:2] - target.translation[:2], rot,
                                   (window.log_scale - target.log_scale)[None]))
                eye = torch.eye(7, device=jr.device, dtype=jr.dtype)
                jac = torch.cat((eye[:2], F.pad(jr, (3, 1)), eye[6:]))
                residuals.append(error * weight)
                jacobians.append(F.pad(jac * weight[:, None], (7 * i, 7 * (1 - i))))
            left, jl = _features(a, slice(-2, None))
            right, jr = _features(b, slice(2))
            # Missing surface samples disable only that frame's range constraint.
            weight = overlap * torch.isfinite(left - right)
            residuals.append((left - right).nan_to_num() * weight)
            jacobians.append(torch.cat((jl, -jr), 1) * weight[:, None])
            if self.boundary is not None:
                value, jac = _features(a, slice(2))
                weight = overlap * torch.isfinite(value - self.boundary)
                residuals.append((value - self.boundary).nan_to_num() * weight)
                jacobians.append(F.pad(jac * weight[:, None], (0, 7)))
            j, r = torch.cat(jacobians), torch.cat(residuals)
            if self.boundary is None:
                # Remove the first camera's Z from the unknowns to fix the vertical gauge.
                j = torch.cat((j[:, :2], j[:, 3:]), 1)
            h = j.T @ j
            step = torch.linalg.solve(h + torch.diag(1e-5 * h.diag() + 1e-6), -(j.T @ r))
            if self.boundary is None:
                step = torch.cat((step[:2], step.new_zeros(1), step[2:]))
            a, b = _update(a, step[:7]), _update(b, step[7:])
        self.boundary = _features(a, slice(-2, None))[0]
        self.pending = node.with_z(b.translation[2])
        return a, b


def confidence_nll(precision, delta_xy_m, log_scale, gt_scale_m, rotation_error):
    """XY and tilt each have two degrees of freedom, yaw and scale one."""
    xy, scale, yaw, gravity = precision.unbind()
    rot, _ = _rotation_error(rotation_error.detach())
    yaw_loss = .5 * (yaw * rot[0].square() - yaw.log())
    gravity_loss = .5 * gravity * rot[1:].square().sum() - gravity.log()
    xy_loss = .5 * xy * delta_xy_m.detach().square().sum() - xy.log()
    valid = torch.isfinite(gt_scale_m) & (gt_scale_m > 0)
    target = torch.where(valid, gt_scale_m, torch.ones_like(gt_scale_m)).log()
    residual = (log_scale - target).detach()
    scale_loss = .5 * (scale * residual.square() - scale.log())
    return xy_loss + yaw_loss + gravity_loss + torch.where(valid, scale_loss, 0.)


def graph_loss(observations):
    """Score finalized frames once, calibrating raw predictions against detached errors."""
    positions, targets, rotations, scales, nll = [], [], [], [], []
    for i, (raw, solved, gt, gt_scale) in enumerate(observations):
        keep = slice(None) if i == len(observations) - 1 else slice(None, -2)
        positions.append(solved.xyz[keep])
        targets.append(gt[keep, :3, 3])
        rotations.append((solved.rotations - gt[:, :3, :3])[keep])
        valid = (gt_scale > 0).double()
        target = gt_scale.clamp_min(1e-6).log()
        scales.append((solved.log_scale - target) * valid)
        delta = raw.translation[:2] - gt[0, :2, 3]
        nll.append(confidence_nll(raw.precision, delta, raw.log_scale, gt_scale,
                                  raw.rotations[0] @ gt[0, :3, :3].T))
    xyz, gt = torch.cat(positions), torch.cat(targets)
    xy = xyz[:, :2] - gt[:, :2]
    step = xyz.diff(dim=0) - gt.diff(dim=0)
    rot = torch.cat(rotations)
    scale = torch.stack(scales)

    def huber(error, beta):
        return F.smooth_l1_loss(error, torch.zeros_like(error), beta=beta)

    return dict(graph_xy=huber(xy, 1.), graph_step=huber(step, .1), graph_rotation=huber(rot, .02),
                graph_scale=huber(scale, .05), confidence_nll=torch.stack(nll).mean(),
                graph_xy_m=xy.detach().norm(dim=-1).mean(), graph_dz_m=step[:, 2].detach().abs().mean())
