"""Shared cosine matching for satellite readout and patch supervision."""
import torch
import torch.nn.functional as F


MATCH_TEMPERATURE = .1


def merge_heads(x):
    """Use one full-width unit descriptor per patch."""
    return F.normalize(x.transpose(1, 2).flatten(2).float(), dim=-1)


def matching_readout(q, k, values, mask=None):
    """One satellite-to-UAV distribution for both visual and geometric values."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        logits = (q @ k.transpose(-1, -2)) / MATCH_TEMPERATURE
        if mask is not None:
            logits = logits.masked_fill(~mask, -torch.inf)
        return logits.softmax(dim=-1) @ values.float()


def matching_descriptors(q, k, frames, pos):
    """Reuse the same normalized descriptors, omitting the no-match key."""
    return dict(uav=k[0, :-1].unflatten(0, (frames, -1)), satellite=q[0],
                xy=pos[0].flip(-1).long() - 1, temperature=MATCH_TEMPERATURE)
