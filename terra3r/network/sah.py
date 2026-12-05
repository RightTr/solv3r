"""Scene-level alignment readout and satellite coordinate projection."""
import torch
import torch.nn.functional as F
from torch import nn

def activate_phi(raw):
    gravity, yaw = raw[..., :3].float(), raw[..., 3:5].float()
    gravity = torch.where(gravity.norm(dim=-1, keepdim=True) > 1e-8, gravity,
                          gravity.new_tensor((0., 0., 1.)))
    yaw = torch.where(yaw.norm(dim=-1, keepdim=True) > 1e-8, yaw,
                      yaw.new_tensor((1., 0.)))
    return torch.cat((F.normalize(gravity, dim=-1), F.normalize(yaw, dim=-1), raw[..., 5:].float()), dim=-1)


class SatelliteAlignmentHead(nn.Module):
    """X-VGGT-style iterative scene alignment from UAV and satellite view tokens."""
    def __init__(self, embed_dim, num_heads, iterations=4):
        super().__init__()
        dim = 2 * embed_dim
        self.iterations = iterations
        self.empty_alignment = nn.Parameter(torch.zeros(1, 1, dim))
        self.phi_embed = nn.Linear(8, dim)
        layer = nn.TransformerEncoderLayer(dim, num_heads, dim_feedforward=4 * dim,
                                           dropout=0., activation='gelu', batch_first=True,
                                           norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.readout = nn.Linear(dim, 8)
        nn.init.normal_(self.readout.weight, std=1e-4)
        with torch.no_grad():
            self.readout.bias.copy_(torch.tensor((0., 0., 1., 1., 0., 0., .5, .5)) / iterations)

    def forward(self, tokens):
        tokens = tokens.unsqueeze(0)
        raw = None
        estimates = []
        for _ in range(self.iterations):
            condition = self.empty_alignment if raw is None else self.phi_embed(raw).view(1, 1, -1)
            mixed = self.transformer(tokens + condition)
            delta = self.readout(self.norm(mixed[:, -1]))[0].float()
            raw = delta if raw is None else raw + delta
            estimates.append(activate_phi(raw))
        return estimates[-1], torch.stack(estimates)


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
