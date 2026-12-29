"""Patch retrieval from the alignment attention's shared visual queries and keys."""
import torch.nn.functional as F


def matching_descriptors(q, k, frames, pos, temperature=.1):
    """Merge satellite queries and UAV keys for bidirectional cosine retrieval."""
    uav = k[0].transpose(0, 1).flatten(1).unflatten(0, (frames, -1))
    satellite = q[0].transpose(0, 1).flatten(1)
    return dict(uav=F.normalize(uav.float(), dim=-1),
                satellite=F.normalize(satellite.float(), dim=-1),
                xy=pos[0].flip(-1).long() - 1, temperature=temperature)
