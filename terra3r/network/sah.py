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
    """Read the global alignment directly from the satellite view token."""
    def __init__(self, embed_dim):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.readout = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, 8))
        nn.init.normal_(self.readout[-1].weight, std=1e-4)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer('phi0', torch.tensor((0., 0., 1., 1., 0., 0., .5, .5)))

    def forward(self, satellite_view):
        return activate_phi(self.phi0 + self.readout(self.norm(satellite_view)).float())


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


def project_canonical_to_satellite(canonical_points, phi):
    """Project canonical geometry using a directly predicted canonical scale."""
    return project_to_satellite(canonical_points, phi)


def canonical_teacher_phi(phi, origin, scale):
    """Convert a raw-alignment teacher into equivalent canonical targets."""
    phi = activate_phi(phi)
    return torch.cat((phi[:5], (phi[5] + scale.log()).unsqueeze(0),
                      project_to_satellite(origin, phi)))


def satellite_xy_to_uv(xy, bounds):
    bounds = torch.as_tensor(bounds, device=xy.device, dtype=xy.dtype)
    low, high = bounds[:2], bounds[2:]
    return (xy - (low + high) / 2) / (high - low).max() * xy.new_tensor((1., -1.)) + .5
