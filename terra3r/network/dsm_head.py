"""Satellite height prediction using Solv3R's dense geometry decoder."""
import torch
from torch import nn
from .heads import DecoderHead


class SatelliteDSMHead(nn.Module):
    def __init__(self, **head_kwargs):
        super().__init__()
        self.patch_size = head_kwargs['patch_size']
        self.decoder = DecoderHead(out_dim=1, head_type='conv', **head_kwargs)

    def initialize_from(self, depth_head):
        state = depth_head.state_dict()
        for key in ('output_block.2.weight', 'output_block.2.bias'):
            state[key] = state[key][:1]
        self.decoder.load_state_dict(state)

    def forward(self, satellite_spatial, grid_hw, pos):
        h, w = grid_hw
        output, _ = self.decoder(satellite_spatial, H=h * self.patch_size, W=w * self.patch_size,
                                 patch_start_idx=0, pos=pos)
        return output


def dsm_to_pointmap(height, gsd, center=True):
    """Crop-local pointmap in meters; pixel coordinates use edge-based centers."""
    b, _, h, w = height.shape
    g = torch.as_tensor(gsd, device=height.device, dtype=torch.float32)
    if g.numel() == 1:
        g = g.expand(b)
    z = height.float()
    if center:
        z = z - z.mean(dim=(-2, -1), keepdim=True)
    y, x = torch.meshgrid(torch.arange(h, device=height.device, dtype=z.dtype) + .5,
                          torch.arange(w, device=height.device, dtype=z.dtype) + .5, indexing='ij')
    return torch.stack((g[:, None, None] * x, -g[:, None, None] * y, z[:, 0]), -1)
