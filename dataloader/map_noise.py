"""Correlated map offsets on a video's original timeline."""
import math

import numpy as np
from scipy.signal import lfilter
import torch


def sequence_offsets(frame_count, fps, *, seed, base_std_m, sigma_m, tau_s):
    """Sample one shared uniform shift plus stationary XY Ornstein–Uhlenbeck drift."""
    if fps <= 0 or tau_s <= 0 or sigma_m < 0 or base_std_m < 0:
        raise ValueError('Map noise requires positive FPS and tau, and non-negative standard deviations')
    rng = np.random.default_rng(seed)
    base = rng.uniform(-math.sqrt(3), math.sqrt(3), size=2) * base_std_m
    rho = math.exp(-1. / (fps * tau_s))
    # w[0] ~ N(0, sigma²). Filtering gives w[t] = rho * w[t-1] + innovation[t].
    innovations = rng.normal(0., sigma_m, size=(frame_count, 2))
    innovations[1:] *= math.sqrt(1. - rho * rho)
    walk = lfilter([1.], [1., -rho], innovations, axis=0)
    return torch.from_numpy(base + walk)
