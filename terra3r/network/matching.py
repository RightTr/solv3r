"""DINO-anchored cross-view patch descriptors."""
import torch
import torch.nn.functional as F
from torch import nn


class SatelliteMatchingHead(nn.Module):
    """Refine frozen DINO descriptors using the final cross-modal solver tokens."""

    def __init__(self, dim, temperature=.1):
        super().__init__()
        self.temperature = temperature
        self.uav = nn.Linear(dim, dim)
        self.satellite = nn.Linear(dim, dim)
        for branch in (self.uav, self.satellite):
            nn.init.zeros_(branch.weight)
            nn.init.zeros_(branch.bias)

    def forward(self, uav, satellite, uav_anchor, satellite_anchor):
        with torch.autocast(device_type=uav.device.type, enabled=False):
            uav_delta = self.uav(uav.float())
            sat_delta = self.satellite(satellite.float())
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
        frame_ids, uav_points, sat_points, confidences = [], [], [], []
        for frame, features in enumerate(uav):
            similarity = features.float() @ satellite.float().T
            logits = (similarity / self.temperature).masked_fill(~satellite_mask[None], -torch.inf)
            # Skip crops with no usable satellite patches before softmax.
            if not satellite_mask.any():
                continue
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
        empty_xy = uav.new_empty((0, 2))
        return {
            'frame_ids': torch.cat(frame_ids) if frame_ids else torch.empty(0, device=uav.device, dtype=torch.long),
            'uav_xy': (torch.cat(uav_points).float() + .5) * patch_size - .5 if uav_points else empty_xy,
            'satellite_xy': (torch.cat(sat_points).float() + .5) * patch_size - .5 if sat_points else empty_xy.clone(),
            'confidence': torch.cat(confidences) if confidences else uav.new_empty(0),
        }
