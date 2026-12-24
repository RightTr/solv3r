"""DINO-anchored cross-view patch descriptors."""
import math

import torch
import torch.nn.functional as F
from torch import nn


class SatelliteMatchingHead(nn.Module):
    """Refine frozen DINO descriptors using the final cross-modal solver tokens."""

    def __init__(self, dim, temperature=.1):
        super().__init__()
        self.temperature = temperature
        self.residual_scale = .5 / math.sqrt(dim)
        self.uav = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.satellite = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        for branch in (self.uav, self.satellite):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def forward(self, uav, satellite, uav_anchor, satellite_anchor):
        # Bound the whole residual's L2 norm by 0.5, not each component by 0.5.
        with torch.autocast(device_type=uav.device.type, enabled=False):
            uav_delta = self.uav(uav.float()).tanh() * self.residual_scale
            sat_delta = self.satellite(satellite.float()).tanh() * self.residual_scale
            uav = F.normalize(F.normalize(uav_anchor.detach().float(), dim=-1) + uav_delta, dim=-1)
            satellite = F.normalize(F.normalize(satellite_anchor.detach().float(), dim=-1) + sat_delta, dim=-1)
        return {'uav': uav, 'satellite': satellite, 'temperature': self.temperature}

    @torch.no_grad()
    def matches(self, descriptors, uav_grid, satellite_mask, patch_size=14,
                confidence_threshold=.01, min_similarity=.35):
        """Per-frame mutual patch matches in resized input pixel coordinates.

        Confidence is the product of directional softmax probabilities, not a
        calibrated inlier probability. No sub-pixel refinement is performed.
        """
        uav, satellite = descriptors['uav'], descriptors['satellite']
        if not satellite_mask.any():
            empty = uav.new_empty((0, 2))
            return dict(frame_ids=empty.new_empty(0, dtype=torch.long), uav_xy=empty,
                        satellite_xy=empty.clone(), confidence=uav.new_empty(0))
        frame_ids, uav_points, sat_points, confidences = [], [], [], []
        for frame, features in enumerate(uav):
            similarity = features.float() @ satellite.float().T
            logits = (similarity / self.temperature).masked_fill(~satellite_mask[None], -torch.inf)
            reverse_logits = logits.masked_fill(~satellite_mask[None], 0.)
            confidence = logits.softmax(-1) * reverse_logits.softmax(-2)
            scores, target = confidence.max(-1)
            source = torch.arange(len(features), device=uav.device)
            reverse = confidence.argmax(-2)
            keep = ((reverse[target] == source) & satellite_mask[target]
                    & (scores >= confidence_threshold) & (similarity[source, target] >= min_similarity))
            source, target = source[keep], target[keep]
            frame_ids.append(torch.full_like(source, frame))
            uav_points.append(torch.stack((source % uav_grid[1], source // uav_grid[1]), -1))
            sat_points.append(descriptors['xy'][target])
            confidences.append(scores[keep])
        return {
            'frame_ids': torch.cat(frame_ids),
            'uav_xy': (torch.cat(uav_points).float() + .5) * patch_size - .5,
            'satellite_xy': (torch.cat(sat_points).float() + .5) * patch_size - .5,
            'confidence': torch.cat(confidences),
        }
