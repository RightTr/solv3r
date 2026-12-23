"""Differentiable XY pose graph with a one-window delay and two shared views."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _variance_head(width, sigma):
    head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.constant_(head[-1].bias, 2 * math.log(sigma))
    return head


class PoseConfidence(nn.Module):
    """Isotropic per-axis precisions (1/m²) for adjacent motions and the window anchor."""
    def __init__(self, camera_dim, view_dim):
        super().__init__()
        self.uav = _variance_head(2 * camera_dim, .1)
        self.satellite = _variance_head(view_dim, .8)

    def forward(self, camera, view):
        with torch.autocast(device_type=camera.device.type, enabled=False):
            pair = torch.cat((camera[:-1], camera[1:]), -1)
            uav = self.uav(pair.float()).flatten()
            sat = self.satellite(view.float()).reshape(())
            return dict(uav_precision=(-uav.clamp(-14, 12)).exp(),
                        satellite_precision=(-sat.clamp(-14, 12)).exp())


class XYGraph:
    """Exact weighted chain solve. Each push commits the previous prefix and revises the tail."""
    def __init__(self):
        self.pending = None

    def push(self, xy, uav_precision, satellite_precision):
        # A fixed preceding camera contributes a second observation at the new start.
        variance = satellite_precision.reciprocal()
        step_var = uav_precision.reciprocal()
        committed = xy[:0]
        if self.pending is not None:
            old, start_var, motion_var = self.pending
            # Only one discrepancy in the chain: distribute it in proportion to
            # cumulative variance. The shared edge 6->7 belongs to the new window.
            cumulative = torch.cat((start_var.reshape(1), motion_var[:-1])).cumsum(0)
            gain = cumulative / (cumulative[-1] + variance)
            committed = old[:-2] + gain[:-1, None] * (xy[0] - old[-2])
            carried = committed[-1] + (old[-2] - old[-3])
            gain = variance / (variance + motion_var[-2])
            xy = xy + gain * (carried - xy[0])
            variance = gain * motion_var[-2]
        self.pending = xy, variance, step_var
        return committed, xy


def graph_loss(track, truth, uav_precision, sat_precision):
    """Supervise the published trajectory and calibrate raw observations on the same map."""
    graph = XYGraph()
    parts = []
    for xy, motion, anchor in zip(track, uav_precision, sat_precision, strict=True):
        prefix, tail = graph.push(xy, motion, anchor)
        parts.append(prefix)
    optimized = torch.cat([*parts, tail])
    gt = torch.cat([truth[:-1, :-2].reshape(-1, 2), truth[-1]])
    residual = optimized - gt
    steps = residual.diff(dim=0)

    def nll(error, precision):
        # Two dimensions, one log variance. Raw observation losses train the means.
        return (.5 * precision * error.detach().square().sum(-1) - precision.log()).mean()

    return dict(graph_xy=F.smooth_l1_loss(optimized, gt, beta=1.),
                graph_step=F.smooth_l1_loss(steps, torch.zeros_like(steps), beta=.1),
                uav_nll=nll(track.diff(dim=1) - truth.diff(dim=1), uav_precision),
                satellite_nll=nll(track[:, 0] - truth[:, 0], sat_precision),
                graph_xy_m=residual.detach().norm(dim=-1).mean(),
                graph_seam_rmse_m=steps.detach()[5:-2:6].square().sum(-1).mean().sqrt()
                if len(track) > 1 else steps.new_zeros(()),
                uav_sigma_m=uav_precision.detach().rsqrt().mean(),
                satellite_sigma_m=sat_precision.detach().rsqrt().mean())
