"""Differentiable fixed-lag Sim(3) graph. All spatial observations use metres."""
from dataclasses import dataclass, replace
import math
import warnings

import torch
from torch import nn
from torch.nn import functional as F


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
            xy, yaw = (-self.xy_yaw(view.float()).clamp(-14, 12)).exp().unbind()
            # Equal-weight mixture of frame predictions. Tilt has two degrees of freedom.
            frame_var = self.gravity_scale(geometry.float()).clamp(-14, 12).exp()
            frame_var = (frame_var + disagreement.float()).clamp_max(math.exp(12))
            gravity, scale = frame_var.mean(0).reciprocal().unbind()
            conf = torch.stack((xy, scale, yaw, gravity))
        result = dict(zip(CONF_KEYS, conf.unbind()))
        result['frame_gravity_conf'], result['frame_scale_conf'] = frame_var.reciprocal().unbind(-1)
        return result


@dataclass
class Window:
    """A batch of per-frame Sim(3) transforms from the window gauge to the map."""
    translation: torch.Tensor
    rotation: torch.Tensor
    log_scale: torch.Tensor
    centers: torch.Tensor
    orientations: torch.Tensor
    log_ranges: torch.Tensor
    conf: torch.Tensor

    def detach(self):
        return replace(self, **{key: value.detach() for key, value in vars(self).items()})

    def with_z(self, z):
        return replace(self, translation=torch.cat((self.translation[:, :2], z.expand_as(self.log_scale)[:, None]), -1))

    def transform(self, points, frames=slice(None)):
        """Apply the selected frame transforms to centers or dense point maps."""
        rotation = self.rotation[frames]
        shape = points.shape
        rotated = points.to(rotation).reshape(*rotation.shape[:-2], -1, 3) @ rotation.mT
        return (self.translation[frames][..., None, :] +
                self.log_scale[frames].exp()[..., None, None] * rotated).reshape(shape)

    @property
    def xyz(self):
        return self.transform(self.centers)

    @property
    def rotations(self):
        return self.rotation @ self.orientations


def observe(output, crop, canonical):
    from .network.cameras import pose_enc_to_extri_intri

    state = output['geo_state']
    phi = state['phi']
    affine = crop.pixel_to_global[:2].to(device=phi.device, dtype=torch.double)
    xy = affine[:, :2] @ phi[6:8].double() + affine[:, 2]
    rotation = frame_rotations(output, affine[:, :2] / crop.gsd)
    log_scale = output['frame_log_scale'].squeeze(-1).double() + math.log(crop.gsd)
    cameras = canonical['cameras']
    points = canonical['points'][:, ::8, ::8]
    offsets = points - cameras[:, None, None]
    finite = torch.isfinite(offsets).all(-1)
    distances = torch.where(finite[..., None], offsets, 0.).norm(dim=-1)
    ranges = distances.masked_fill(~finite, torch.nan).flatten(1).nanmedian(1).values
    log_ranges = ranges.nan_to_num().clamp_min(1e-6).log().masked_fill(~(ranges > 0), torch.nan)
    orientations = pose_enc_to_extri_intri(output['pose_enc'].float())[0][:, :3, :3]
    if 'xy_conf' in state:
        conf = frame_conf(state)
    else:
        conf = phi.new_tensor([1., 1., 400., 400.]).expand(len(cameras), -1)
    return Window(F.pad(xy, (0, 1)).expand(len(cameras), -1), rotation, log_scale,
                  cameras.double(), orientations.double(), log_ranges.double(), conf.double())


def frame_conf(state):
    scale = state['frame_scale_conf']
    return torch.stack((state['xy_conf'].expand_as(scale), scale, state['yaw_conf'].expand_as(scale),
                        state['frame_gravity_conf']), -1)


def frame_rotations(output, raster_to_map):
    """Apply the single SAH heading to each up vector in the same reference basis."""
    from .network.sah import frame_axes
    axes = frame_axes(output['geo_state']['phi'], output['frame_gravity'].to(raster_to_map))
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
        scale = node.log_ranges + node.log_scale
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


def _anchors(node, target, eye):
    n = len(node.centers)
    xy, scale, yaw, gravity = target.conf.sqrt().unbind(-1)
    # One SAH observation per window. Split its information across the frame nodes.
    weights = torch.stack((xy, xy, yaw), 1) / math.sqrt(n)
    weights = torch.cat((weights, gravity[:, None].expand(n, 3), scale[:, None]), 1)
    rot, jr = _rotation_error(node.rotation @ target.rotation.mT)
    error = torch.cat((node.translation[:, :2] - target.translation[:, :2], rot,
                       (node.log_scale - target.log_scale)[:, None]), 1)
    jac = torch.cat((eye[:2].expand(n, 2, 7), F.pad(jr, (3, 1)), eye[6:].expand(n, 1, 7)), 1)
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


class Sim3Graph:
    """Fixed-lag graph with seven unknowns per frame in the active windows."""
    def __init__(self):
        self.pending = self.boundary = None

    def push(self, node):
        if self.pending is None:
            raw = [node]
        else:
            raw = [self.pending, node.with_z(self.pending.xyz[-2, 2])]
        eye = torch.eye(7, device=node.rotation.device, dtype=node.rotation.dtype)
        weights = eye.new_tensor([10.] * 3 + [1 / (math.sqrt(2) * .01)] * 9 + [50.])
        sizes = [len(w.centers) for w in raw]
        width = 7 * sum(sizes)
        windows = raw
        for _ in range(4):
            errors, blocks = zip(*[_anchors(w, t, eye) for w, t in zip(windows, raw)])
            residuals = [torch.cat(errors).flatten()]
            jacobians = [torch.block_diag(*torch.cat(blocks).unbind())]

            def edge(error, left, start, right=None, end=None):
                # Block columns correspond to individual frame nodes.
                def place(jac, index):
                    block = torch.block_diag(*jac.unbind())
                    return F.pad(block, (7 * index, width - 7 * index - block.size(1)))
                jac = place(left, start)
                if right is not None:
                    jac = jac - place(right, end)
                weight = (weights * torch.isfinite(error)).flatten()
                residuals.append(error.nan_to_num().flatten() * weight)
                jacobians.append(jac * weight[:, None])

            offset = 0
            for w in windows:
                value, jac = _features(w, eye, camera=False)
                edge(value[:-1] - value[1:], jac[:-1], offset, jac[1:], offset + 1)
                offset += len(w.centers)
            left, jl = _features(windows[0], eye, camera=True)
            if self.boundary is not None:
                edge(left[:2] - self.boundary, jl[:2], 0)
            if len(windows) == 2:
                right, jr = _features(windows[1], eye, camera=True)
                edge(left[-2:] - right[:2], jl[-2:], sizes[0] - 2, jr[:2], sizes[0])
            j, r = torch.cat(jacobians), torch.cat(residuals)
            if self.boundary is None:
                # Fix only the first frame's Z. All other heights remain observable via edges.
                j = torch.cat((j[:, :2], j[:, 3:]), 1)
            h = j.T @ j
            step = torch.linalg.solve(h + torch.diag(1e-5 * h.diag() + 1e-6), -(j.T @ r))
            if self.boundary is None:
                step = torch.cat((step[:2], step.new_zeros(1), step[2:]))
            windows = [_update(w, d) for w, d in zip(windows, step.reshape(-1, 7).split(sizes))]
        if len(windows) == 2:
            self.boundary = _features(windows[0], eye, camera=True)[0][-2:]
        current = windows[-1]
        self.pending = node.with_z(current.translation[:, 2])
        return (windows[0] if len(windows) == 2 else None), current


def confidence_nll(conf, delta_xy_m, log_scale, gt_scale_m, rotation_error):
    """Calibrate frame tilt and scale, counting the shared XY and yaw only once."""
    xy, scale, yaw, gravity = conf.unbind(-1)
    rot, _ = _rotation_error(rotation_error.detach())
    yaw_loss = .5 * (yaw * rot[:, 0].square() - yaw.log())
    gravity_loss = .5 * gravity * rot[:, 1:].square().sum(-1) - gravity.log()
    xy_loss = .5 * xy * delta_xy_m.detach().square().sum() - xy.log()
    valid = torch.isfinite(gt_scale_m) & (gt_scale_m > 0)
    target = torch.where(valid, gt_scale_m, torch.ones_like(gt_scale_m)).log()
    residual = (log_scale - target).detach()
    scale_loss = .5 * (scale * residual.square() - scale.log())
    return (xy_loss + yaw_loss + gravity_loss + torch.where(valid, scale_loss, 0.)).mean()


def graph_loss(raw, solved, gt, gt_scale, clip_origin_z):
    """Supervise the current window after the fixed-lag graph update."""
    xyz = solved.xyz
    # Use the graph's vertical gauge throughout the clip, including overlapping frames.
    target = gt[:, :3, 3].clone()
    target[:, 2] -= clip_origin_z
    translation = xyz - target
    step = translation.diff(dim=0)
    rot = solved.rotations - gt[:, :3, :3]
    scale = (solved.log_scale - gt_scale.clamp_min(1e-6).log()) * (gt_scale > 0)
    nll = confidence_nll(raw.conf, raw.translation[0, :2] - target[0, :2], raw.log_scale, gt_scale,
                         raw.rotations @ gt[:, :3, :3].mT)

    def huber(error, beta):
        return F.smooth_l1_loss(error, torch.zeros_like(error), beta=beta)

    return dict(graph_translation=huber(translation, 1.), graph_step=huber(step, .1), graph_rotation=huber(rot, .02),
                graph_scale=huber(scale, .05), confidence_nll=nll,
                graph_xy_m=translation[:, :2].detach().norm(dim=-1).mean(),
                graph_z_m=translation[:, 2].detach().abs().mean(), graph_dz_m=step[:, 2].detach().abs().mean())
