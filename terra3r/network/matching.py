"""Shared cosine matching for satellite readout and patch supervision."""
from typing import NamedTuple

import torch
import torch.nn.functional as F


MATCH_TEMPERATURE = .1


class MapReadout(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    map_pe: torch.Tensor
    other_uav: torch.Tensor
    difference: torch.Tensor

    def descriptors(self, frames, pos):
        """Expose only visual Q/K to the matching loss."""
        return dict(uav=self.q[0].unflatten(0, (frames, -1)), satellite=self.k[0],
                    xy=pos[0].flip(-1).long() - 1, temperature=MATCH_TEMPERATURE)


def merge_heads(x):
    """Use one full-width unit descriptor per patch."""
    return F.normalize(x.transpose(1, 2).flatten(2).float(), dim=-1)


def matching_weights(q, k, mask):
    with torch.autocast(device_type=q.device.type, enabled=False):
        logits = (q @ k.transpose(-1, -2)) / MATCH_TEMPERATURE
        if mask is not None:
            logits = logits.masked_fill(~mask, -torch.inf)
            # A fully padded crop carries no visual or position evidence.
            logits = torch.where(mask.any(-1, keepdim=True), logits, 0.)
        weights = logits.softmax(dim=-1)
        if mask is not None:
            weights = weights.masked_fill(~mask, 0.)
        return weights


def matching_readout(q, k, values, mask=None):
    """Read the map with one distribution for all value channels."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        return matching_weights(q, k, mask) @ values.float()


def write_frame(q, k, uav_values, mask):
    """Accumulate visual correspondences per map patch, including their mass."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        weights = matching_weights(q, k, mask)
        return weights.mT @ F.pad(uav_values.float(), (0, 1), value=1.)


def read_frame(qv, kv, qp, kp, values, total, current, mask):
    """Exclude the query frame and damp weak matches with one unit of zero evidence."""
    other = total - current
    uav = other[..., :-1] / (1. + other[..., -1:].clamp_min(0.))
    augmented = torch.cat((values, uav), dim=-1)
    visual = matching_readout(qv, kv, augmented, mask)
    prior = matching_readout(qp, kp, augmented, mask)
    return visual, visual - prior
