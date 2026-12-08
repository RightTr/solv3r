"""Scene-level alignment readout and satellite coordinate projection."""
import torch
import torch.nn.functional as F
from torch import nn
from copy import deepcopy

def activate_phi(raw):
    gravity, yaw = raw[..., :3].float(), raw[..., 3:5].float()
    gravity = torch.where(gravity.norm(dim=-1, keepdim=True) > 1e-8, gravity,
                          gravity.new_tensor((0., 0., 1.)))
    yaw = torch.where(yaw.norm(dim=-1, keepdim=True) > 1e-8, yaw,
                      yaw.new_tensor((1., 0.)))
    return torch.cat((F.normalize(gravity, dim=-1), F.normalize(yaw, dim=-1), raw[..., 5:].float()), dim=-1)


class SatelliteAlignmentHead(nn.Module):
    """Gather final spatial tokens into the view token and read alignment."""
    def __init__(self, embed_dim, satellite_frame):
        super().__init__()
        self.view_norm = deepcopy(satellite_frame.norm1).requires_grad_(True)
        self.view_attention = deepcopy(satellite_frame.attn).requires_grad_(True)
        self.gamma = nn.Parameter(torch.tensor(.01))
        self.norm = nn.LayerNorm(embed_dim)
        self.readout = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, 8))
        nn.init.normal_(self.readout[-1].weight, std=1e-4)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer('phi0', torch.tensor((0., 0., 1., 1., 0., 0., .5, .5)))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for key in list(state_dict):
            if key == prefix + 'gates' or key.startswith(prefix + 'frame_attention.'):
                del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def initialize_from(self, satellite_frame):
        self.view_norm.load_state_dict(satellite_frame.norm1.state_dict())
        self.view_attention.load_state_dict(satellite_frame.attn.state_dict())

    def forward(self, satellite_tokens, satellite_pos, satellite_mask=None, return_view=False):
        batch, count, channels = satellite_tokens.shape
        attn = self.view_attention
        tokens = self.view_norm(satellite_tokens)
        weight, bias = attn.qkv.weight, attn.qkv.bias
        q = F.linear(tokens[:, :1], weight[:channels], None if bias is None else bias[:channels])
        kv = F.linear(tokens[:, 1:], weight[channels:], None if bias is None else bias[channels:])
        q = q.reshape(batch, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
        k, v = kv.reshape(batch, count - 1, 2, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)
        if attn.rope is not None and satellite_pos is not None:
            q, k = attn.rope(q, satellite_pos[:, :1]), attn.rope(k, satellite_pos[:, 1:])
        mask = satellite_mask[:, None, None, 1:] if satellite_mask is not None else None
        gathered = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.)
        gathered = attn.proj(gathered.transpose(1, 2).reshape(batch, channels))
        view = satellite_tokens[:, 0] + self.gamma * gathered
        phi = activate_phi(self.phi0 + self.readout(self.norm(view)).float())
        return (phi, view) if return_view else phi


def satellite_axes(phi):
    phi = activate_phi(phi)
    gravity = phi[:3]
    ex, ey = gravity.new_tensor((1., 0., 0.)), gravity.new_tensor((0., 1., 0.))
    reference = torch.where(gravity[0].abs() < .9, ex, ey)
    a = F.normalize(reference - (reference * gravity).sum() * gravity, dim=-1)
    b = torch.cross(gravity, a, dim=-1)
    cos, sin = phi[3], phi[4]
    return phi, gravity, cos * a + sin * b, sin * a - cos * b


def project_to_satellite(points, phi):
    phi, _, x_axis, y_axis = satellite_axes(phi)
    xy = torch.stack(((points.float() * x_axis).sum(-1), (points.float() * y_axis).sum(-1)), dim=-1)
    return phi[5].exp() * xy + phi[6:8]


def satellite_xy_to_uv(xy, bounds):
    bounds = torch.as_tensor(bounds, device=xy.device, dtype=xy.dtype)
    low, high = bounds[:2], bounds[2:]
    return (xy - (low + high) / 2) / (high - low).max() * xy.new_tensor((1., -1.)) + .5
