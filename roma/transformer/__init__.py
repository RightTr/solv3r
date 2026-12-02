"""MatchAnything RoMa scale-16 Transformer hidden features."""

import torch
from torch import nn

from .layers.block import Block
from .layers.attention import MemEffAttention


class TransformerDecoder(nn.Module):
    """Five MatchAnything RoMa Transformer blocks."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(*[
            Block(1024, 8, attn_class=MemEffAttention) for _ in range(5)
        ])

    def forward(self, gp_posterior, features):
        with torch.autocast(device_type=gp_posterior.device.type, enabled=False):
            tokens = torch.cat((gp_posterior, features), dim=1).flatten(2).transpose(1, 2)
            return self.blocks(tokens.float())
