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


class AlignmentUpdate(nn.Module):
    """Update the scene transform and feed it back into the alignment token."""
    def __init__(self, embed_dim, hidden_dim=512):
        super().__init__()
        self.token = nn.Parameter(torch.randn(1, 1, embed_dim) * .02)
        self.initial_phi = nn.Parameter(torch.tensor((0., 0., 1., 1., 0., 0., .5, .5)))
        self.delta = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden_dim),
                                   nn.GELU(), nn.Linear(hidden_dim, 8))
        self.phi_projection = nn.Sequential(nn.Linear(8, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embed_dim))
        self.feedback_scale = nn.Parameter(torch.tensor(.01))
        nn.init.normal_(self.delta[-1].weight, std=1e-4)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, alignment, phi):
        phi = activate_phi(phi + self.delta(alignment[0, 0]).float())
        feedback = self.phi_projection(phi.to(self.phi_projection[0].weight.dtype))
        alignment = alignment + self.feedback_scale * feedback.view(1, 1, -1)
        return alignment, phi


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
