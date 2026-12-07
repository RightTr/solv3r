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
    """Aggregate satellite tokens before reading the global alignment."""
    def __init__(self, embed_dim, satellite_frame, satellite_gates):
        super().__init__()
        self.frame_attention = deepcopy(satellite_frame)
        self.gates = nn.Parameter(satellite_gates.detach().clone())
        self.norm = nn.LayerNorm(embed_dim)
        self.readout = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, 8))
        nn.init.normal_(self.readout[-1].weight, std=1e-4)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer('phi0', torch.tensor((0., 0., 1., 1., 0., 0., .5, .5)))

    def initialize_from(self, satellite_frame, satellite_gates):
        self.frame_attention.load_state_dict(satellite_frame.state_dict())
        with torch.no_grad():
            self.gates.copy_(satellite_gates)

    def forward(self, satellite_tokens, satellite_pos, satellite_mask=None, return_view=False):
        block = self.frame_attention
        attn = block.attn
        batch, count, channels = satellite_tokens.shape
        tokens = block.norm1(satellite_tokens)
        weight, bias = attn.qkv.weight, attn.qkv.bias
        q = F.linear(tokens[:, :1], weight[:channels], None if bias is None else bias[:channels])
        kv = F.linear(tokens, weight[channels:], None if bias is None else bias[channels:])
        q = q.reshape(batch, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
        k, v = kv.reshape(batch, count, 2, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)
        if attn.rope is not None and satellite_pos is not None:
            q, k = attn.rope(q, satellite_pos[:, :1]), attn.rope(k, satellite_pos)
        mask = satellite_mask[:, None, None, :] if satellite_mask is not None else None
        view = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        view = attn.proj(view.transpose(1, 2).reshape(batch, 1, channels))
        view = satellite_tokens[:, :1] + self.gates[0] * block.ls1(view)
        view = view + self.gates[1] * block.ls2(block.mlp(block.norm2(view)))
        view = self.gates[2] * view
        view = view[:, 0]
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
