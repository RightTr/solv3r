"""Cross-view attention without shared UAV/satellite spatial positional encoding."""
from torch import nn

from .layers import Mlp


class CrossAttentionBlock(nn.Module):
    """Return a cross-attention update, optionally exposing per-head weights.

    key_padding_mask follows PyTorch convention: True marks an invalid key.
    Queries and context can have different token counts.
    """
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out_norm = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, q, kv, key_padding_mask=None, need_weights=False):
        kv = self.kv_norm(kv)
        h, weights = self.attn(self.q_norm(q), kv, kv, key_padding_mask=key_padding_mask,
                               need_weights=need_weights, average_attn_weights=False)
        h = h + self.mlp(self.out_norm(h))
        return (h, weights) if need_weights else h
