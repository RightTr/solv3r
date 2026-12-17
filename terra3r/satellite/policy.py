"""Crop-update policies evaluated only at causal streaming boundaries."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class CropUpdatePolicy:
    mode: str = 'per_window'
    min_interval_frames: int = 3
    max_interval_frames: int = 20
    min_footprint_coverage: float = .8
    heading_threshold_deg: float = 20.

    def __post_init__(self):
        if self.mode not in {'fixed', 'per_window', 'adaptive'}:
            raise ValueError('mode must be fixed, per_window, or adaptive')
        if not 1 <= self.min_interval_frames <= self.max_interval_frames:
            raise ValueError('expected 1 <= min_interval_frames <= max_interval_frames')
        if not 0 <= self.min_footprint_coverage <= 1:
            raise ValueError('min_footprint_coverage must be in [0, 1]')

    def should_update(self, frames_since_update, coverage, heading_delta_rad=0.):
        if self.mode == 'fixed' or frames_since_update < self.min_interval_frames:
            return False
        if self.mode == 'per_window' or frames_since_update >= self.max_interval_frames:
            return True
        return (coverage < self.min_footprint_coverage or
                abs(math.degrees(heading_delta_rad)) >= self.heading_threshold_deg)
