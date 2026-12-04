"""Scene-level alignment readout and satellite coordinate projection."""
import torch
import torch.nn.functional as F
from torch import nn

from .layers import Block


def activate_phi(raw):
    gravity, yaw = raw[..., :3].float(), raw[..., 3:5].float()
    gravity = torch.where(gravity.norm(dim=-1, keepdim=True) > 1e-8, gravity,
                          gravity.new_tensor((0., 0., 1.)))
    yaw = torch.where(yaw.norm(dim=-1, keepdim=True) > 1e-8, yaw,
                      yaw.new_tensor((1., 0.)))
    return torch.cat((F.normalize(gravity, dim=-1), F.normalize(yaw, dim=-1), raw[..., 5:].float()), dim=-1)


class SatelliteAlignmentHead(nn.Module):
    """Refine a scene transform by reading the satellite view token."""
    def __init__(self, embed_dim, hidden_dim=512, num_heads=8, refine_steps=4):
        super().__init__()
        self.refine_steps = refine_steps
        self.projection = nn.Linear(embed_dim, hidden_dim)
        self.phi_projection = nn.Sequential(nn.Linear(8, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.blocks = nn.ModuleList([Block(hidden_dim, num_heads, qk_norm=True) for _ in range(2)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.initial_phi = nn.Parameter(torch.tensor((0., 0., 1., 1., 0., 0., .5, .5)))
        self.delta = nn.Linear(hidden_dim, 8)
        nn.init.normal_(self.delta.weight, std=1e-4)
        nn.init.zeros_(self.delta.bias)

    def forward(self, uav, satellite, initial_phi=None):
        tokens = self.projection(torch.cat((uav[:, 0], satellite), dim=0)).unsqueeze(0)
        raw = self.initial_phi.float() if initial_phi is None else initial_phi.float()
        steps = []
        for _ in range(self.refine_steps):
            h = tokens + self.phi_projection(raw.to(tokens.dtype))
            for block in self.blocks:
                h = block(h)
            raw = raw + self.delta(self.norm(h[0, -1])).float()
            steps.append(activate_phi(raw))
        return {'phi': steps[-1], 'phi_steps': torch.stack(steps)}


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
