"""Differentiable robust orthographic registration in the DOP raster frame."""
import torch


def match_candidates(uav, satellite, map_xy, mask):
    """Top visual hypotheses per UAV patch, excluding padding and the null key."""
    values, indices = [], []
    for block in uav.float().split(512):
        sim = block @ satellite.float().T
        sim = sim.masked_fill(~mask[None], -2.)
        scores, ids = sim.topk(min(16, sim.size(1)))
        values.append(scores)
        indices.append(ids)
    return torch.cat(values), map_xy[torch.cat(indices)]


def _skew(v):
    x, y, z = v.unbind()
    o = x.new_zeros(())
    return torch.stack((o, -z, y, z, o, -x, -y, x, o)).view(3, 3)


def _rotation(v):
    # Cayley coordinates about the initial raster axes, with left perturbation Jacobian.
    eye = torch.eye(3, device=v.device, dtype=v.dtype)
    k = _skew(v)
    jac = (eye + .5 * k) / (1 + .25 * v.square().sum())
    return eye + k @ jac, jac


def fit_alignment(axes, initial, points, scores, cells, patch_size):
    """Fit tilt, yaw, log scale and XY jointly to multiple hypotheses per UAV patch."""
    # Work in patch units. The prior keeps weakly observed directions anchored
    # to the SAH, particularly tilt vs. translation on nearly planar terrain.
    finite = points.isfinite().all(-1, keepdim=True)
    pts = (torch.where(finite, points, 0.) @ axes.T) * (initial[5].exp() / patch_size)
    targets = (cells - initial[6:8]) / patch_size
    probs = (scores / .05).softmax(-1)
    confidence = scores[:, :1].clamp(0, 1).pow(4) * finite
    prior = points.new_tensor([.10, .10, .12, .15, 2., 2.])
    state = points.new_zeros(6)
    eye = torch.eye(6, device=points.device, dtype=points.dtype)
    for radius in (12., 6., 3., 1.5):
        r, left = _rotation(state[:3])
        xyz = (pts @ r.T) * state[3].exp()
        projected = xyz[:, :2] + state[4:]
        error = targets - projected[:, None, :]
        # Geman-McClure IRLS: do not average modes before evaluating their residuals.
        weights = confidence * probs / (1 + error.square().sum(-1) / radius**2).square()
        weights = weights * (128. / len(pts))
        x, y, z = xyz.unbind(-1)
        o = torch.zeros_like(x)
        rot_jac = torch.stack((o, z, -y, -z, o, x), -1).view(-1, 2, 3) @ left
        jac = torch.cat((rot_jac, xyz[:, :2, None], eye[4:, 4:].expand(len(pts), -1, -1)), -1)
        jac = (jac * prior).flatten(0, 1)
        rhs = (weights[..., None] * error).sum(1).flatten()
        normal = jac.T @ (jac * weights.sum(1).repeat_interleave(2)[:, None])
        update = torch.linalg.solve(normal + eye, jac.T @ rhs - state / prior)
        state = state + prior * update
    # Reject chance matches on an unrelated DOP. Evidence is the weighted mass
    # that lands within roughly two patches of the final projection.
    fitted = (pts @ _rotation(state[:3])[0].T)[:, :2] * state[3].exp() + state[4:]
    dist2 = (targets - fitted[:, None]).square().sum(-1)
    support = (confidence * probs / (1 + dist2 / 4)).sum() / len(points)
    state = state * (support / .10).clamp(0, 1)
    rotated = _rotation(state[:3])[0] @ axes
    return rotated, initial[5:] + torch.cat((state[3:4], patch_size * state[4:]))
