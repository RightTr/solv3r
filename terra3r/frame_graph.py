"""Two-window, per-frame Sim(3) inference adapted from 8cf4f30."""
from dataclasses import dataclass, replace
import math
import torch
from torch.nn import functional as F
from .streaming import Window
from .pose_graph import _skew, _rotation_error, _update, _solve_graph_increment


@dataclass
class FrameWindow(Window):
    log_ranges: torch.Tensor
    conf: torch.Tensor

    @classmethod
    def from_chunk(cls, raw, points):
        n = len(raw.centers)
        offsets = points[:, ::8, ::8].to(raw.centers) - raw.centers[:, None, None]
        ranges = offsets.norm(dim=-1).flatten(1)
        med = ranges.masked_fill(~ranges.isfinite(), torch.nan).nanmedian(1).values
        logs = med.clamp_min(1e-6).log().masked_fill(~(med > 0), torch.nan)
        # V33 has no variance head. Use the old head's initial standard deviations.
        conf = raw.centers.new_tensor([.8, .05, .05, .05]).square().reciprocal()
        return cls(raw.translation.expand(n, 3), raw.rotation.expand(n, 3, 3),
                   raw.log_scale.expand(n), raw.centers, raw.orientations, raw.agl_m,
                   logs, conf.expand(n, 4))

    def with_z(self, z):
        return replace(self, translation=torch.cat((self.translation[:, :2],
                       z.expand_as(self.log_scale)[:, None]), -1))

    def transform(self, points, frames=None):
        if frames is None:
            frames = slice(0, len(points))
        rotation = self.rotation[frames]
        rotated = points.to(rotation).reshape(len(rotation), -1, 3) @ rotation.mT
        return (self.translation[frames, None, :] +
                self.log_scale[frames, None, None].exp() * rotated).reshape_as(points)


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


class FrameGraph:
    """Refine the previous and current window, preserving the older boundary."""
    windows = 2

    def __init__(self, window):
        self.window = window
        self.pending = self.boundary = None
        self.solved = []

    @property
    def edge_source(self):
        return 'frame_camera_range' if len(self.solved) == 2 else None

    def track(self, field):
        parts = [field(w)[:self.window.window_step] for w in self.solved[:-1]]
        return torch.cat(parts + [field(self.solved[-1])])

    @torch.no_grad()
    def push(self, node):
        k = self.window.overlap
        if self.pending is None:
            raw = [node]
        else:
            raw = [self.pending, node.with_z(self.pending.xyz[-k, 2])]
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
                edge(left[:k] - self.boundary, jl[:k], 0)
            if len(windows) == 2:
                right, jr = _features(windows[1], eye, camera=True)
                edge(left[-k:] - right[:k], jl[-k:], sizes[0] - k, jr[:k], sizes[0])
            j, r = torch.cat(jacobians), torch.cat(residuals)
            if self.boundary is None:
                # Fix only the first frame's Z. All other heights remain observable via edges.
                j = torch.cat((j[:, :2], j[:, 3:]), 1)
            step = _solve_graph_increment(j, r)
            if self.boundary is None:
                step = torch.cat((step[:2], step.new_zeros(1), step[2:]))
            windows = [_update(w, d) for w, d in zip(windows, step.reshape(-1, 7).split(sizes))]
        if len(windows) == 2:
            self.boundary = _features(windows[0], eye, camera=True)[0][-k:]
        current = windows[-1]
        self.pending = node.with_z(current.translation[:, 2])
        self.solved = windows
        return (windows[0] if len(windows) == 2 else None), current
