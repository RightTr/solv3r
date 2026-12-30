"""Shared visual descriptors, reverse attention and two map readouts."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .layers import QKVProjection, recompute


MATCH_TEMPERATURE = .1


def merge_heads(x):
    """Use one full-width unit descriptor per patch."""
    return F.normalize(x.transpose(1, 2).flatten(2).float(), dim=-1)


def matching_readout(q, k, values, mask):
    with torch.autocast(device_type=q.device.type, enabled=False):
        logits = (q @ k.mT) / MATCH_TEMPERATURE
        if mask is not None:
            # A fully padded crop must produce zero instead of softmax(-inf).
            logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=-1)
        if mask is not None:
            weights = weights.masked_fill(~mask, 0.)
        return weights @ values.float()


def reverse_terms(q, k, uav):
    """Numerator and denominator of satellite-to-UAV softmax for one frame."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        # Unit descriptors keep logits in [-10, 10]. Accumulate in float32.
        weights = ((k @ q.mT) / MATCH_TEMPERATURE).exp()
        return weights @ F.pad(uav.float(), (0, 1), value=1.)


class MapMatcher(QKVProjection):
    """Read one enhanced map per query frame without copying its own UAV values."""
    def __init__(self, dim, heads, rope):
        super().__init__(dim, heads, qk_norm=True)
        self.rope = rope
        self.norm = nn.LayerNorm(dim)
        self.uav_value = nn.Linear(dim, 64, bias=False)
        self.reverse_out = nn.Linear(64, dim, bias=False)
        self.null_key = nn.Parameter(torch.randn(dim) / math.sqrt(dim))
        self.null_bias = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def initialize_from(self, frame):
        self.norm.load_state_dict(frame.norm1.state_dict())
        for name in ('qkv', 'q_norm', 'k_norm'):
            getattr(self, name).load_state_dict(getattr(frame.attn, name).state_dict())

    def null_mass(self, k, count):
        # A zero-valued null contributes only to the softmax denominator.
        # Match the initial mass of 'count' neutral logits across window sizes.
        with torch.autocast(device_type=k.device.type, enabled=False):
            key = F.normalize(self.null_key.float(), dim=0)
            score = (k @ key[:, None]) / MATCH_TEMPERATURE + self.null_bias.float()
            return max(count, 1) * score.clamp(-30., 30.).exp()

    def read_frame(self, q, k, qp, kp, sat, pe, mask, others, null):
        context = others[..., :-1] / (others[..., -1:] + null)
        enhanced = sat + self.reverse_out(context)
        values = torch.cat((enhanced, pe), dim=-1)
        visual = matching_readout(q, k, values, mask)
        prior = matching_readout(qp, kp, values, mask) if qp is not None else None
        return visual, prior

    def forward(self, uav, spatial, query_pos, key_pos, map_pe, mask, pos, supervised):
        frames, patches, dim = uav.shape
        q, k, sat = self.project(self.norm(uav.reshape(1, -1, dim)), self.norm(spatial))
        if query_pos is None:
            qp = [None] * frames
            kp = None
        else:
            qp = merge_heads(self.rope(q.float(), query_pos)).reshape(frames, patches, dim)
            kp = merge_heads(self.rope(k.float(), key_pos))
        q = merge_heads(q).reshape(frames, patches, dim)
        k = merge_heads(k)
        matching = None
        if supervised:
            matching = dict(uav=q, satellite=k[0], xy=pos[0].flip(-1).long() - 1,
                            temperature=MATCH_TEMPERATURE)

        # Split by frame so backward need not retain either dense attention map.
        u = self.uav_value(F.layer_norm(uav, (dim,)))
        writes = [recompute(self.training, reverse_terms, qi, k, ui) for qi, ui in zip(q, u)]
        null = self.null_mass(k, (frames - 1) * patches)
        total = sum(writes)
        reads = [recompute(self.training, self.read_frame, qi, k, pi, kp, sat, map_pe,
                           mask[:, None, :], total - own, null)
                 for qi, pi, own in zip(q, qp, writes)]
        visual, prior = zip(*reads)
        return torch.cat(visual), torch.cat(prior) if kp is not None else None, matching
