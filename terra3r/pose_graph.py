"""Differentiable fixed-lag Sim(3) graph. All spatial observations use metres."""
from dataclasses import dataclass, replace
import math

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
    log_ranges: torch.Tensor
    conf: torch.Tensor
    samples: torch.Tensor | None = None  # [frames, sampled pixels, XYZ + confidence]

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


def observe(output, crop, canonical):
    from .network.cameras import pose_enc_to_extri_intri

    state = output['geo_state']
    phi = state['phi']
    affine = crop.pixel_to_global[:2].to(device=phi.device, dtype=torch.double)
    rotation = chunk_rotation(phi, affine[:, :2] / crop.gsd)
    log_scale = phi[5:6].double() + math.log(crop.gsd)
    cameras = canonical['cameras']
    # Identical image pixels in both chunks give direct 3D correspondences.
    points = canonical['points']
    h, w = points.shape[1:3]
    rows = torch.linspace(0, h - 1, min(h, 32), device=points.device).long()
    cols = torch.linspace(0, w - 1, min(w, 32), device=points.device).long()
    xyz = points[:, rows[:, None], cols].flatten(1, 2)
    weights = output['world_points_conf'].detach()[:, rows[:, None], cols].flatten(1)
    samples = torch.cat((xyz, weights[..., None]), -1)
    # The camera edge estimates relative scale from shared camera-to-surface ranges.
    offsets = xyz - cameras[:, None]
    finite = torch.isfinite(offsets).all(-1)
    distances = torch.where(finite[..., None], offsets, 0.).norm(dim=-1)
    ranges = distances.masked_fill(~finite, torch.nan).flatten(1).nanmedian(1).values
    log_ranges = ranges.nan_to_num().clamp_min(1e-6).log().masked_fill(~(ranges > 0), torch.nan).double()
    conf = observation_conf(state).double()
    orientations = pose_enc_to_extri_intri(output['pose_enc'].float())[0][:, :3, :3]
    xy = affine[:, :2] @ phi[6:8].double() + affine[:, 2]
    return Window(F.pad(xy, (0, 1)).reshape(-1, 3), rotation, log_scale,
                  cameras.double(), orientations.double(), log_ranges, conf, samples)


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
    """One measurement Z = T_left^-1 T_right, mapping right canonical points to left."""
    translation: torch.Tensor
    rotation: torch.Tensor
    log_scale: torch.Tensor
    sqrt_info: torch.Tensor
    source: str = "camera"

    def detach(self):
        return replace(self, translation=self.translation.detach(), rotation=self.rotation.detach(),
                       log_scale=self.log_scale.detach(), sqrt_info=self.sqrt_info.detach())


def _umeyama(a, b, weights):
    """Weighted proper similarity mapping b to a. Inputs are finite and in canonical units."""
    w = weights / weights.sum(-1, keepdim=True).clamp_min(1e-15)
    ca = (w[..., None] * a).sum(-2, keepdim=True)
    cb = (w[..., None] * b).sum(-2, keepdim=True)
    x, y = a - ca, b - cb
    cov = (x * w[..., None]).mT @ y
    with torch.no_grad():
        u, singular, vt = torch.linalg.svd(cov)
        sign = torch.linalg.det(u @ vt).sign()
        u[..., -1] *= sign[..., None]
        rotation = u @ vt
        # The two smaller signed singular values determine the weakest rotation.
        support = singular[..., 1] + sign * singular[..., 2]
        stable = support > 1e-4 * singular[..., 0].clamp_min(1e-12)
    if cov.requires_grad:
        # Differentiate the condition cov R^T = symmetric. Unlike SVD backward,
        # this stays finite for repeated singular values (e.g. a square plane).
        sym = cov.detach() @ rotation.T
        eye = torch.eye(3, device=a.device, dtype=a.dtype)
        hessian = torch.where(stable, sym.trace() * eye - sym, eye)
        perturb = (cov - cov.detach()) @ rotation.T
        skew = perturb - perturb.T
        rhs = torch.stack((skew[2, 1], skew[0, 2], skew[1, 0]))
        omega = torch.linalg.solve(hessian, rhs)
        rotation = rotation + _skew(omega) @ rotation
    variance = (w * y.square().sum(-1)).sum(-1)
    scale = (cov * rotation).sum((-2, -1)) / variance.clamp_min(1e-15)
    translation = (ca - scale[..., None, None] * (cb @ rotation.mT)).squeeze(-2)
    return translation, rotation, scale, stable, support


@torch.no_grad()
def _ransac(a, b, confidence):
    """Score three-point hypotheses jointly over all shared frames."""
    # Local seed keeps checkpoint recomputation and streaming reproducible.
    rng = torch.Generator(device=a.device).manual_seed(42)
    ids = torch.randint(len(a), (128, 3), generator=rng, device=a.device)
    t, r, scale, stable, _ = _umeyama(a[ids], b[ids], torch.ones_like(confidence[ids]))
    # Require agreement in both canonical frames to reject collapsed similarities.
    def radius(points):
        return (points - points.median(0).values).norm(dim=-1).median()

    threshold = .05 * torch.minimum(radius(a), scale * radius(b))
    predicted = scale[:, None, None] * (b @ r.mT) + t[:, None]
    error = (a - predicted).norm(dim=-1)
    inliers = stable[:, None] & (error < threshold[:, None])
    count = inliers.sum(1)
    minimum = max(6, math.ceil(.2 * len(a)))
    score = (inliers * confidence).sum(1)
    best = score.masked_fill(count < minimum, -1).argmax()
    if count[best] < minimum:
        return None
    return confidence * inliers[best]


def _point_edge(left, right, k):
    if left.samples is None or right.samples is None or left.samples.shape[1:] != right.samples.shape[1:]:
        return None
    a, b = left.samples[-k:].flatten(0, 1), right.samples[:k].flatten(0, 1)
    valid = torch.isfinite(a).all(1) & torch.isfinite(b).all(1) & (a[:, 3] > 0) & (b[:, 3] > 0)
    a, b = a[valid].double(), b[valid].double()
    if len(a) < 6:
        return None
    with torch.no_grad():
        confidence = (a[:, 3] * b[:, 3]).sqrt()
        weights = _ransac(a[:, :3], b[:, :3], confidence.clamp_max(4 * confidence.median()))
    if weights is None:
        return None
    a, b = a[:, :3], b[:, :3]
    t, r, scale, stable, support = _umeyama(a, b, weights)
    with torch.no_grad():
        residual = a - (scale * (b @ r.T) + t)
        mse = (weights @ residual.square().sum(1)) / weights.sum()
        spread = (scale * support).clamp_min(1e-15)
        # Reject collinear, ambiguous and poorly matched clouds. Planes are valid.
        if not (stable & (scale > 0) & (mse < spread)):
            return None
        metres = left.log_scale[0].exp()
        variance = mse / 3
        # A small consensus should not outweigh consistent camera observations.
        inlier_fraction = (weights > 0).to(weights).mean()
        wt = metres * scale / (.1**2 + metres.square() * variance).sqrt()
        wr = (.01**2 + variance / spread).rsqrt()
        ws = (.02**2 + variance / spread).rsqrt()
        sqrt_info = torch.cat((wt.expand(3), wr.expand(3), ws[None]))
    return Sim3Edge(t, r, scale.log(), sqrt_info * inlier_fraction.sqrt(), 'point_cloud')


def measure_overlap(left, right, k):
    """Aggregate all shared frames into a camera factor and an optional cloud factor."""
    camera = _camera_edge(left, right, k)
    cloud = _point_edge(left, right, k)
    return (camera, cloud) if cloud is not None else (camera,)


def _camera_edge(left, right, k):
    """Fuse shared cameras once, independently of the graph's current pose estimates."""
    a, b = left.centers[-k:], right.centers[:k]
    rotations = left.orientations[-k:] @ right.orientations[:k].mT
    # Average in the tangent space of the first shared camera, avoiding SVD gradients.
    angles = _so3_log(rotations @ rotations[0].T)
    rotation = torch.matrix_exp(_skew(angles.mean(0))) @ rotations[0]
    ratios = left.log_ranges[-k:] - right.log_ranges[:k]
    valid = torch.isfinite(ratios)
    count = valid.sum().clamp_min(1)
    mean = torch.where(valid, ratios, 0.).sum() / count
    # If no ranges survive, the camera baselines can still determine scale.
    span_a, span_b = (a - a.mean(0)).norm(), (b - b.mean(0)).norm()
    baseline = (span_a > 1e-8) & (span_b > 1e-8)
    fallback = span_a.clamp_min(1e-8).log() - span_b.clamp_min(1e-8).log()
    log_scale = torch.where(valid.any(), mean, torch.where(baseline, fallback, 0.))
    offsets = a - log_scale.exp() * (b @ rotation.T)
    translation = offsets.mean(0)
    # One noise floor per edge. Agreement affects precision, duplicating data does not.
    with torch.no_grad():
        metres = left.log_scale[0].exp()
        pos_var = ((offsets - translation) * metres).square().mean()
        rot_var = (angles - angles.mean(0)).square().mean()
        scale_var = torch.where(valid, ratios - mean, 0.).square().sum() / count
        wt = (metres * log_scale.exp()) / (.1**2 + pos_var).sqrt()
        wr = (.01**2 + rot_var).rsqrt()
        ws = (valid.any() | baseline) * (.02**2 + scale_var).rsqrt()
        sqrt_info = torch.cat((wt.expand(3), wr.expand(3), ws[None]))
    return Sim3Edge(translation, rotation, log_scale, sqrt_info)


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


def _edge_residual(left, right, edge, eye):
    """Weighted Log((T_left Z)^-1 T_right) and Jacobians for the two node updates."""
    # P = T_left Z. Express the discrepancy in P's local coordinates.
    arm = left.log_scale[0].exp() * (left.rotation[0] @ edge.translation)
    delta = right.translation[0] - left.translation[0] - arm
    inverse_rotation = (left.rotation[0] @ edge.rotation).T
    log_s = left.log_scale[0] + edge.log_scale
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
    return residual * edge.sqrt_info, jac * edge.sqrt_info[:, None]


def _overlap_residual(left, right, edges, eye):
    """Stack independently weighted Sim(3) residuals for one chunk pair."""
    residuals, jacobians = zip(*(_edge_residual(left, right, edge, eye) for edge in edges))
    return torch.cat(residuals), torch.cat(jacobians)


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
    """Optimize two active chunks with shared camera and point-cloud constraints."""
    def __init__(self, overlap=DEFAULT_OVERLAP):
        window_step(overlap)
        self.overlap = overlap
        self.pending = self.boundary = None

    @property
    def edge_source(self):
        return '+'.join(edge.source for edge in self.boundary[1]) if self.boundary else None

    def push(self, node):
        if len(node.translation) != 1 or len(node.rotation) != 1 or node.log_scale.numel() != 1:
            raise ValueError('Expected one Sim(3) per chunk')
        k = self.overlap
        if self.pending is None:
            # The first chunk already satisfies its only anchor.
            self.pending = node.detach()
            return None, node
        edges = measure_overlap(self.pending, node, k)
        # Initialize height from the camera measurement, then optimize both factors.
        target = node.with_z(self.pending.transform(edges[0].translation)[2])
        previous, current = self.pending, target
        eye = torch.eye(7, device=node.rotation.device, dtype=node.rotation.dtype)
        for _ in range(4):
            e0, j0 = _anchors(previous, self.pending, eye)
            e1, j1 = _anchors(current, target, eye)
            error, jac = _overlap_residual(previous, current, edges, eye)
            residuals = [e0, e1, error]
            jacobians = [torch.block_diag(j0, j1), jac]
            if self.boundary is not None:
                fixed, prior_edges = self.boundary
                error, jac = _overlap_residual(fixed, previous, prior_edges, eye)
                residuals.append(error)
                jacobians.append(F.pad(jac[:, 7:], (0, 7)))
            j, r = torch.cat(jacobians), torch.cat(residuals)
            if self.boundary is None:
                # Fix only the first frame's Z. All other heights remain observable via edges.
                j = torch.cat((j[:, :2], j[:, 3:]), 1)
            step = _solve_graph_increment(j, r)
            if self.boundary is None:
                step = torch.cat((step[:2], step.new_zeros(1), step[2:]))
            previous = _update(previous, step[None, :7])
            current = _update(current, step[None, 7:])
        self.boundary = replace(previous.detach(), samples=None), tuple(edge.detach() for edge in edges)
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
