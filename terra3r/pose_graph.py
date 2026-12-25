"""Differentiable fixed-lag Sim(3) graph. Map anchors are metric, edge translations use canonical units."""
from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from .streaming import DEFAULT_OVERLAP, window_step


SCALE_SMOOTHNESS_SIGMA = .02
CONF_KEYS = ('xy_conf', 'scale_conf', 'yaw_conf', 'gravity_conf')


def _conf_head(dim, std):
    head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, len(std)))
    nn.init.zeros_(head[-1].weight)
    with torch.no_grad():
        head[-1].bias.copy_(torch.tensor([2 * math.log(s) for s in std]))
    return head


class AbsoluteConfidence(nn.Module):
    """Predict one XY, log-scale, yaw and tilt precision per chunk in CONF_KEYS order."""
    def __init__(self, camera_dim, view_dim):
        super().__init__()
        self.camera = nn.Sequential(nn.Linear(camera_dim, 128), nn.GELU())
        self.view = nn.Sequential(nn.Linear(view_dim, 128), nn.GELU())
        # Broad start for joint training. Uniform 20 m disk gives 10 m per XY axis.
        self.head = _conf_head(256, (10., 1., .2, .2))

    def forward(self, cameras, view):
        with torch.autocast(device_type=view.device.type, enabled=False):
            pooled = self.camera(cameras.float()).mean(0)
            satellite = self.view(view.float())
            log_var = self.head(torch.cat((pooled, satellite))).clamp(-14, 12)
            return dict(zip(CONF_KEYS, (-log_var).exp().unbind()))


class EdgeConfidence(nn.Module):
    """Pair shared camera tokens and predict separate translation and rotation precisions."""
    def __init__(self, camera_dim):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(camera_dim), nn.Linear(camera_dim, 64), nn.GELU())
        self.pair = nn.Sequential(nn.Linear(2 * 64 + 3, 128), nn.GELU(), nn.Linear(128, 64))
        self.head = _conf_head(64, (.001, .01))

    def forward(self, left, right, agreement):
        with torch.autocast(device_type=left.device.type, enabled=False):
            a, b = self.project(left.float()), self.project(right.float())
            pairs = self.pair(torch.cat((a, b, agreement.float()), -1))
            # Return inverse standard deviations in canonical units and radians.
            log_var = self.head(pairs.mean(0)).clamp(-24, 12)
            return (-.5 * log_var).exp().double()


class PoseConfidence(nn.Module):
    def __init__(self, camera_dim, view_dim):
        super().__init__()
        self.absolute = AbsoluteConfidence(camera_dim, view_dim)
        self.edge = EdgeConfidence(camera_dim)


@dataclass
class Window:
    """One shared Sim(3) for all cameras in a chunk."""
    translation: torch.Tensor
    rotation: torch.Tensor
    log_scale: torch.Tensor
    centers: torch.Tensor
    orientations: torch.Tensor
    conf: torch.Tensor
    camera_tokens: torch.Tensor

    def detach(self):
        return replace(self, **{key: value.detach() for key, value in vars(self).items()})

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


def observe(output, crop, canonical):
    from .network.cameras import pose_enc_to_extri_intri

    state = output['geo_state']
    phi = state['phi']
    affine = crop.pixel_to_global[:2].to(device=phi.device, dtype=torch.double)
    rotation = chunk_rotation(phi, affine[:, :2] / crop.gsd)
    log_scale = phi[5:6].double() + math.log(crop.gsd)
    cameras = canonical['cameras']
    conf = torch.stack([state[key] for key in CONF_KEYS]).reshape(1, 4).double()
    orientations = pose_enc_to_extri_intri(output['pose_enc'].float())[0][:, :3, :3]
    xy = affine[:, :2] @ phi[6:8].double() + affine[:, 2]
    return Window(F.pad(xy, (0, 1)).reshape(-1, 3), rotation, log_scale,
                  cameras.double(), orientations.double(), conf, output["camera_tokens"])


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


def _so3_log(rotation):
    """Principal rotation vector, including the identity and near-pi rotations."""
    r = rotation
    sine_axis = .5 * torch.stack((r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0],
                                 r[..., 1, 0] - r[..., 0, 1]), -1)
    cosine = .5 * (r.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1)
    sine = sine_axis.norm(dim=-1, keepdim=True)
    angle = torch.atan2(sine, cosine)
    # Near pi recover the axis from the longest row of (1-cos(theta)) uu^T.
    symmetric = .5 * (r + r.mT) - cosine[..., None] * torch.eye(3, device=r.device, dtype=r.dtype)
    index = symmetric.diagonal(dim1=-2, dim2=-1).argmax(-1, keepdim=True)
    axis = F.normalize(symmetric.gather(-2, index[..., None].expand(*index.shape, 3)).squeeze(-2), dim=-1)
    axis = torch.where((axis * sine_axis).sum(-1, keepdim=True) < 0, -axis, axis)
    regular = sine_axis / torch.sinc(angle / math.pi).clamp_min(1e-8)
    return torch.where(cosine < -.99, axis * angle, regular)


@dataclass
class Sim3Edge:
    """Rigid camera measurement between two Sim(3) nodes, with six learned weights."""
    translation: torch.Tensor
    rotation: torch.Tensor
    sqrt_info: torch.Tensor

    def detach(self):
        return replace(self, translation=self.translation.detach(), rotation=self.rotation.detach(),
                       sqrt_info=self.sqrt_info.detach())


def _camera_edge(left, right, k, edge_head):
    """Fuse shared cameras once, independently of the graph's current pose estimates."""
    a, b = left.centers[-k:], right.centers[:k]
    rotations = left.orientations[-k:] @ right.orientations[:k].mT
    # Average in the tangent space of the first shared camera, avoiding SVD gradients.
    angles = _so3_log(rotations @ rotations[0].T)
    rotation = torch.matrix_exp(_skew(angles.mean(0))) @ rotations[0]
    # Shared cameras are already canonicalized. Use a unit scale ratio.
    offsets = a - b @ rotation.T
    translation = offsets.mean(0)
    dt = (offsets - translation).norm(dim=-1)
    dr = (angles - angles.mean(0)).norm(dim=-1)
    agreement = torch.stack((torch.log1p(dt / .001), torch.log1p(dr / .01), dt.new_full((k,), k / 8.)), -1)
    wt, wr = edge_head(left.camera_tokens[-k:], right.camera_tokens[:k], agreement.detach()).unbind()
    return Sim3Edge(translation, rotation, torch.cat((wt.expand(3), wr.expand(3))))


def _exp_integral(a):
    """Integral of exp(t A) for t in [0, 1], stable at zero and singular A."""
    # Taylor series at A/16 followed by four applications of J(2A)=(I+exp(A))J(A)/2.
    eye = torch.eye(a.size(0), dtype=a.dtype, device=a.device)
    a = a / 16
    j = eye
    for n in range(12, 1, -1):
        j = eye + (a @ j) / n
    exp = eye + a @ j
    for _ in range(4):
        j = .5 * (eye + exp) @ j
        exp = exp @ exp
    return j


def _edge_log(left, right, edge, eye):
    """Unweighted Sim(3) error shared by the solver and GT supervision."""
    # P = T_left Z. Express the discrepancy in P's local coordinates.
    arm = left.log_scale[0].exp() * (left.rotation[0] @ edge.translation)
    delta = right.translation[0] - left.translation[0] - arm
    inverse_rotation = (left.rotation[0] @ edge.rotation).T
    log_s = left.log_scale[0]
    inverse = (-log_s).exp() * inverse_rotation
    omega = _so3_log(inverse_rotation @ right.rotation[0])
    sigma = right.log_scale[0] - log_s
    skew = _skew(omega)
    generator = skew + sigma * eye[:3, :3]
    rho = torch.linalg.solve(_exp_integral(generator), inverse @ delta)
    residual = torch.cat((rho, omega, sigma[None]))

    return residual, generator, inverse, inverse_rotation, arm, delta


def _edge_residual(left, right, edge, eye):
    residual, generator, inverse, inverse_rotation, arm, delta = _edge_log(left, right, edge, eye)
    rho, skew = residual[:3], _skew(residual[3:6])
    # d Log(E) = J_l(Log(E))^-1 dE E^-1, with J_l = integral exp(t ad_Log(E)).
    ad = torch.cat((torch.cat((generator, _skew(rho), -rho[:, None]), 1),
                    F.pad(skew, (3, 1)), eye[6:] * 0))
    def local_jacobian(offset):
        top = inverse @ torch.cat((eye[:3, :3], _skew(offset), -offset[:, None]), 1)
        return torch.cat((top, F.pad(inverse_rotation, (3, 1)), eye[6:]))
    d_error = torch.cat((-local_jacobian(-arm), local_jacobian(delta)), 1)
    jac = torch.linalg.solve(_exp_integral(ad), d_error)
    # The seventh row penalizes log(s_j) - log(s_i) with a fixed weight.
    weights = torch.cat((edge.sqrt_info, residual.new_tensor([1. / SCALE_SMOOTHNESS_SIGMA])))
    return residual * weights, jac * weights[:, None]


def _anchor_weights(conf):
    xy, scale, yaw, gravity = conf.sqrt().unbind(-1)
    return torch.stack((xy, xy, yaw, gravity, gravity, gravity, scale), -1)


def _anchors(node, target, eye):
    weights = _anchor_weights(target.conf[0])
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
    """Jointly solve a clip, retaining a fixed left boundary for long online runs."""
    def __init__(self, overlap=DEFAULT_OVERLAP, windows=5):
        self.step = window_step(overlap)
        self.overlap = overlap
        self.windows = windows
        self.nodes, self.edges, self.solved = [], [], []
        self.boundary = None

    @property
    def edge_source(self):
        return "camera" if self.edges else None

    def record(self, node, edge_head):
        """Collect raw measurements for a clip without optimizing poses."""
        if self.nodes:
            self.edges.append(_camera_edge(self.nodes[-1], node, self.overlap, edge_head))
        self.nodes.append(node)

    def push(self, node, edge_head):
        if len(self.nodes) == self.windows:
            self.boundary = self.solved[0].detach(), self.edges.pop(0).detach()
            self.nodes.pop(0)
        self.record(node, edge_head)
        if self.edges:
            self.nodes[-1] = node.with_z(self.solved[-1].transform(self.edges[-1].translation)[2])
        self.solved = self.solve()
        return self.solved[-2] if self.edges else None, self.solved[-1]

    def solve(self):
        n = len(self.nodes)
        if n == 1:
            return self.nodes.copy()
        active = self.nodes
        eye = torch.eye(7, device=active[0].rotation.device, dtype=active[0].rotation.dtype)
        for _ in range(2):
            anchors = [_anchors(node, target, eye) for node, target in zip(active, self.nodes)]
            residuals, blocks = zip(*anchors)
            residuals, jacobians = list(residuals), [torch.block_diag(*blocks)]
            for i, edge in enumerate(self.edges):
                error, jac = _edge_residual(active[i], active[i + 1], edge, eye)
                residuals.append(error)
                jacobians.append(F.pad(jac, (7 * i, 7 * (n - i - 2))))
            if self.boundary is not None:
                fixed, edge = self.boundary
                error, jac = _edge_residual(fixed, active[0], edge, eye)
                residuals.append(error)
                jacobians.append(F.pad(jac[:, 7:], (0, 7 * (n - 1))))
            j = torch.cat(jacobians)
            if self.boundary is None:
                j = torch.cat((j[:, :2], j[:, 3:]), 1)
            delta = _solve_graph_increment(j, torch.cat(residuals))
            if self.boundary is None:
                delta = torch.cat((delta[:2], delta.new_zeros(1), delta[2:]))
            active = [_update(node, d[None]) for node, d in zip(active, delta.view(n, 7))]
        return active

    def track(self, field):
        """Newest window owns shared frames, exactly as in the streaming export."""
        return torch.cat([field(node)[:self.step] for node in self.solved[:-1]] + [field(self.solved[-1])])


def _weighted_l1(error, weight, valid):
    """R³-style loss on the same residual multipliers used by the solver."""
    loss = weight * error.abs() - .2 * weight.log()
    return loss.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


def _anchor_loss(graph, gt, scales, valid):
    nodes = graph.nodes
    poses = gt[::graph.step][:len(nodes)]
    xy = torch.cat([n.translation[:, :2] for n in nodes]) - poses[:, :2, 3]
    rotation = torch.cat([n.rotations[:1] for n in nodes])
    rot, _ = _rotation_error(rotation @ poses[:, :3, :3].mT)
    scale = torch.cat([n.log_scale for n in nodes]) - scales
    weight = _anchor_weights(torch.cat([n.conf for n in nodes]))
    error = torch.cat((xy, rot, scale[:, None]), dim=1)
    mask = torch.ones_like(error, dtype=torch.bool)
    mask[:, -1] = valid
    return _weighted_l1(error, weight, mask)


def _edge_terms(graph, gt, scales, valid, *, supervise):
    """Measure raw errors at GT transforms and optionally learn edge weights directly."""
    if not graph.edges:
        return {'r3_edge': gt.new_zeros(())} if supervise else {}
    # Each canonical frame has its own arbitrary orientation and first-camera origin.
    # Map that camera to GT. One canonical unit is its median GT surface range in metres.
    targets = []
    for i, node in enumerate(graph.nodes):
        pose = gt[i * graph.step]
        targets.append(replace(node, translation=pose[None, :3, 3],
                               rotation=pose[None, :3, :3] @ node.orientations[:1].mT,
                               log_scale=scales[i:i+1]))
    eye = torch.eye(7, device=gt.device, dtype=gt.dtype)
    residual = torch.stack([_edge_log(targets[i], targets[i+1], edge, eye)[0][:6]
                            for i, edge in enumerate(graph.edges)])
    weight = torch.stack([edge.sqrt_info for edge in graph.edges])
    # Rotations remain observable even when a GT range is missing.
    pair_valid = valid[:-1] & valid[1:]
    mask = pair_valid[:, None].expand_as(weight).clone()
    mask[:, 3:6] = True
    result = {'r3_edge': _weighted_l1(residual, weight, mask)} if supervise else {}
    residual = residual.detach()
    for name, group in [('translation_canonical', slice(0, 3)), ('rotation_rad', slice(3, 6))]:
        keep = mask[:, group]
        count = keep.sum().clamp_min(1)
        rms = (residual[:, group].square().masked_fill(~keep, 0.).sum() / count).sqrt()
        sigma = weight[:, group].detach().clamp_min(1e-12).reciprocal()
        result['edge_' + name + '_rmse'] = rms
        result['edge_' + name + '_sigma'] = sigma.masked_fill(~keep, 0.).sum() / count
    return result


def _trajectory_loss(graph, gt, scales, valid):
    """Score every emitted frame once, including displacements across chunk boundaries."""
    xyz = graph.track(lambda node: node.xyz)
    # Use the graph's vertical gauge throughout the clip, including overlapping frames.
    target = gt[:, :3, 3].clone()
    target[:, 2] -= gt[0, 2, 3]
    translation = xyz - target
    step = translation.diff(dim=0)
    rot = graph.track(lambda node: node.rotations) - gt[:, :3, :3]
    scale = torch.cat([node.log_scale for node in graph.solved]) - scales

    def huber(error, beta):
        return F.smooth_l1_loss(error, torch.zeros_like(error), beta=beta)

    scale_loss = F.smooth_l1_loss(scale, torch.zeros_like(scale), beta=.05, reduction="none")
    scale_loss = (scale_loss * valid).sum() / valid.sum().clamp_min(1)
    return dict(graph_translation=huber(translation, 1.), graph_step=huber(step, .1), graph_rotation=huber(rot, .02),
                graph_scale=scale_loss,
                graph_xy_m=translation[:, :2].detach().norm(dim=-1).mean(),
                graph_z_m=translation[:, 2].detach().abs().mean(), graph_dz_m=step[:, 2].detach().abs().mean())


def clip_loss(graph, gt, gt_scale, mode):
    """Return the Stage 2 objective and its individual metrics."""
    valid = torch.isfinite(gt_scale) & (gt_scale > 0)
    scales = torch.where(valid, gt_scale, 1.).log()
    if mode == 'r3':
        terms = _edge_terms(graph, gt, scales, valid, supervise=True)
        terms['r3_anchor'] = _anchor_loss(graph, gt, scales, valid)
        return .01 * (terms['r3_anchor'] + terms['r3_edge']), terms

    terms = _trajectory_loss(graph, gt, scales, valid)
    with torch.no_grad():
        terms.update(_edge_terms(graph, gt, scales, valid, supervise=False))
    loss = .1 * terms['graph_translation'] + terms['graph_step'] + terms['graph_rotation'] + terms['graph_scale']
    return loss, terms
