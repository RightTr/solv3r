"""Shared cosine matching for satellite readout and patch supervision."""
import torch
import torch.nn.functional as F


MATCH_TEMPERATURE = .1


def merge_heads(x):
    """Use one full-width unit descriptor per patch."""
    return F.normalize(x.transpose(1, 2).flatten(2).float(), dim=-1)


def matching_readout(q, k, values, mask=None):
    """One UAV-to-satellite distribution for both visual and geometric values."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        logits = (q @ k.transpose(-1, -2)) / MATCH_TEMPERATURE
        if mask is not None:
            logits = logits.masked_fill(~mask, -torch.inf)
            # A fully padded crop carries no visual or position evidence.
            logits = torch.where(mask.any(-1, keepdim=True), logits, 0.)
        weights = logits.softmax(dim=-1)
        if mask is not None:
            weights = weights.masked_fill(~mask, 0.)
        return weights @ values.float()


def matching_descriptors(q, k, frames, pos):
    """Restore the frame axis while preserving the original tile order."""
    return dict(uav=q[0].unflatten(0, (frames, -1)), satellite=k[0],
                xy=pos[0].flip(-1).long() - 1, temperature=MATCH_TEMPERATURE)
