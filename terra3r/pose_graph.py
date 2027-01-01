"""Inference-only fixed-lag Sim(3) graph. Map anchors are metric, edge translations use canonical units."""
from dataclasses import dataclass, replace
import math

import torch
from torch.nn import functional as F

from .streaming import WindowConfig


# Per-axis standard deviations in residual order.
# Map anchors: XY (m), yaw (rad), tilt (up vector), log scale.
ANCHOR_SIGMA = (10., 10., .2, .2, .2, .2, 1.)
# Relative pose: canonical translation, rotation (rad), log scale.
EDGE_SIGMA = (.001,) * 3 + (.0012,) * 3 + (.02,)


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
    """Camera measurement from right to left canonical coordinates."""
    translation: torch.Tensor
    rotation: torch.Tensor
    log_ratio: torch.Tensor | None = None


def _camera_edge(left, right, overlap):
    a, b = left.centers[-overlap:], right.centers[:overlap]
    rotations = left.orientations[-overlap:] @ right.orientations[:overlap].mT
    # Average in the tangent space of the first shared camera.
    angles = _so3_log(rotations @ rotations[0].T)
    rotation = torch.matrix_exp(_skew(angles.mean(0))) @ rotations[0]
    # Shared cameras are already canonicalized. Use a unit scale ratio.
    return Sim3Edge((a - b @ rotation.T).mean(0), rotation)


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


def _edge_residual(left, right, edge, eye, weights):
    """Weighted Sim(3) log residual and its Jacobian."""
    # P = T_left Z. Express the discrepancy in P's local coordinates.
    arm = left.log_scale[0].exp() * (left.rotation[0] @ edge.translation)
    delta = right.translation[0] - left.translation[0] - arm
    inverse_rotation = (left.rotation[0] @ edge.rotation).T
    log_s = left.log_scale[0]
    if edge.log_ratio is not None:
        log_s = log_s + edge.log_ratio
    inverse = (-log_s).exp() * inverse_rotation
    omega = _so3_log(inverse_rotation @ right.rotation[0])
    sigma = right.log_scale[0] - log_s
    skew = _skew(omega)
    generator = skew + sigma * eye[:3, :3]
    rho = torch.linalg.solve(_exp_integral(generator), inverse @ delta)
    residual = torch.cat((rho, omega, sigma[None]))

    # d Log(E) = J_l(Log(E))^-1 dE E^-1, with J_l = integral exp(t ad_Log(E)).
    ad = torch.cat((torch.cat((generator, _skew(rho), -rho[:, None]), 1),
                    F.pad(skew, (3, 1)), eye[6:] * 0))
    def local_jacobian(offset):
        top = inverse @ torch.cat((eye[:3, :3], _skew(offset), -offset[:, None]), 1)
        return torch.cat((top, F.pad(inverse_rotation, (3, 1)), eye[6:]))
    d_error = torch.cat((-local_jacobian(-arm), local_jacobian(delta)), 1)
    jac = torch.linalg.solve(_exp_integral(ad), d_error)
    return residual * weights, jac * weights[:, None]


def _anchors(node, target, eye, weights):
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
    """Minimizer of ||J d + r||² + dᵀ D d after gauge fixing."""
    gram = jacobian.T @ jacobian
    # Positive damping makes the linearized objective strictly convex even
    # with rank-deficient observations.
    damping = 1e-5 * gram.diagonal() + 1e-6
    return torch.linalg.solve(gram + torch.diag(damping), -(jacobian.T @ residual))


class Sim3Graph:
    """Jointly solve a clip, retaining a fixed left boundary for long online runs."""
    def __init__(self, window: WindowConfig, windows=5):
        self.window = window
        self.windows = windows
        self.nodes, self.edges, self.solved = [], [], []
        self.boundary = None

    @property
    def edge_source(self):
        return "camera" if self.edges else None

    @torch.no_grad()
    def push(self, node, *, depth_ratio=None):
        if len(self.nodes) == self.windows:
            self.boundary = self.solved[0], self.edges.pop(0)
            self.nodes.pop(0)
        if self.nodes:
            edge = _camera_edge(self.nodes[-1], node, self.window.overlap)
            if depth_ratio is not None:
                k = self.window.overlap
                ratio = depth_ratio.to(node.centers)
                edge.log_ratio = ratio.log()
                edge.translation = (self.nodes[-1].centers[-k:] -
                                    ratio * (node.centers[:k] @ edge.rotation.T)).mean(0)
            self.edges.append(edge)
            node = node.with_z(self.solved[-1].transform(edge.translation)[2])
        self.nodes.append(node)
        self.solved = self.solve()
        return self.solved[-2] if self.edges else None, self.solved[-1]

    def solve(self):
        n = len(self.nodes)
        if n == 1:
            return self.nodes.copy()
        active = self.nodes
        eye = torch.eye(7, device=active[0].rotation.device, dtype=active[0].rotation.dtype)
        anchor_weights = eye.new_tensor(ANCHOR_SIGMA).reciprocal()
        edge_weights = eye.new_tensor(EDGE_SIGMA).reciprocal()
        for _ in range(2):
            anchors = [_anchors(node, target, eye, anchor_weights) for node, target in zip(active, self.nodes)]
            residuals, blocks = zip(*anchors)
            residuals, jacobians = list(residuals), [torch.block_diag(*blocks)]
            for i, edge in enumerate(self.edges):
                error, jac = _edge_residual(active[i], active[i + 1], edge, eye, edge_weights)
                residuals.append(error)
                jacobians.append(F.pad(jac, (7 * i, 7 * (n - i - 2))))
            if self.boundary is not None:
                fixed, edge = self.boundary
                error, jac = _edge_residual(fixed, active[0], edge, eye, edge_weights)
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
        prefixes = [field(node)[:self.window.window_step] for node in self.solved[:-1]]
        return torch.cat(prefixes + [field(self.solved[-1])])
