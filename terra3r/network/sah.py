"""Scene-level satellite alignment with shared iterative refinement."""

import torch
import torch.nn.functional as F
from torch import nn

from .layers import Block


def activate_phi(raw_phi):
    """Normalize gravity and yaw; keep log scale and translation unchanged."""
    gravity = raw_phi[..., :3].float()
    yaw = raw_phi[..., 3:5].float()
    gravity_default = gravity.new_tensor((0., 0., 1.))
    yaw_default = yaw.new_tensor((1., 0.))
    gravity = torch.where(gravity.norm(dim=-1, keepdim=True) > 1e-8, gravity, gravity_default)
    yaw = torch.where(yaw.norm(dim=-1, keepdim=True) > 1e-8, yaw, yaw_default)
    return torch.cat((F.normalize(gravity, dim=-1), F.normalize(yaw, dim=-1),
                      raw_phi[..., 5:].float()), dim=-1)


class SatelliteAlignmentHead(nn.Module):
    """Four refinements of one scene-level alignment, with shared weights."""

    def __init__(self, embed_dim=768, hidden_dim=512, num_heads=8, depth=2, refine_steps=4):
        super().__init__()
        self.refine_steps = refine_steps
        self.uav_projection = nn.Linear(embed_dim, hidden_dim)
        self.satellite_projection = nn.Linear(embed_dim, hidden_dim)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.satellite_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.phi_projection = nn.Sequential(nn.Linear(8, hidden_dim), nn.GELU(),
                                            nn.Linear(hidden_dim, hidden_dim))
        self.blocks = nn.ModuleList([Block(hidden_dim, num_heads, qk_norm=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.recurrent_delta_head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim),
                                                  nn.GELU(), nn.Linear(hidden_dim, 4))
        nn.init.zeros_(self.recurrent_delta_head[-1].weight)
        nn.init.zeros_(self.recurrent_delta_head[-1].bias)
        self.delta_head = nn.Linear(hidden_dim, 8)
        nn.init.normal_(self.delta_head.weight, std=1e-4)
        nn.init.zeros_(self.delta_head.bias)

    def _refine(self, z, sat_state, initial_phi=None, recurrent=False, new_observation_mask=None):
        uav = self.uav_projection(z[:, 0])
        satellite = self.satellite_projection(sat_state["static"] + sat_state["memory"])
        satellite = self.satellite_norm(satellite).unsqueeze(0)
        raw = (uav.new_tensor((0., 0., 1., 1., 0., 0., .5, .5))
               if initial_phi is None else initial_phi.to(device=uav.device, dtype=uav.dtype))
        raw_history, phi_history = [], []
        for _ in range(self.refine_steps):
            phi_embedding = self.phi_projection(raw.to(self.phi_projection[0].weight.dtype))
            query = uav + phi_embedding
            context, _ = self.cross_attn(self.query_norm(query).unsqueeze(0), satellite, satellite,
                                         need_weights=False)
            h = query.unsqueeze(0) + context
            for block in self.blocks:
                h = block(h)
            summary = self.norm(h.mean(dim=1)[0])
            if recurrent:
                # Per-window total bounds: yaw 0.1 rad, log scale 0.1, UV 0.05.
                new_h = h if new_observation_mask is None else h[:, new_observation_mask]
                new_summary = self.norm(new_h.mean(dim=1)[0])
                delta = torch.tanh(self.recurrent_delta_head(torch.cat((summary, new_summary))).float())
                delta = delta * delta.new_tensor((.1, .1, .05, .05)) / self.refine_steps
                yaw = raw[3:5]
                cos, sin = delta[0].cos(), delta[0].sin()
                yaw = torch.stack((yaw[0] * cos - yaw[1] * sin,
                                   yaw[1] * cos + yaw[0] * sin))
                raw = torch.cat((raw[:3], yaw, raw[5:6] + delta[1:2], raw[6:8] + delta[2:4]))
            else:
                raw = raw + self.delta_head(summary).float()
            raw_history.append(raw)
            phi_history.append(activate_phi(raw))
        phi = phi_history[-1]
        result = {"phi": phi, "phi_steps": torch.stack(phi_history),
                  "raw_phi_steps": torch.stack(raw_history), "gravity": phi[:3],
                  "yaw_vector": phi[3:5], "log_scale": phi[5],
                  "scale": phi[5].exp(), "translation": phi[6:8]}
        return result, h

    def forward(self, z, sat_state, initial_phi=None):
        return self._refine(z, sat_state, initial_phi)[0]

    def stream(self, z, sat_state, state=None, new_observation_mask=None):
        """Update one alignment in a shared geometry frame and fixed satellite crop.

        The recurrent readout uses both all views and the marked new views.
        Geometry and the previous phi must use the same coordinate frame.
        """
        if new_observation_mask is not None and not new_observation_mask.any():
            if state is None:
                raise ValueError("The first window needs new observations")
            phi = state["phi"]
            return {"phi": phi, "phi_steps": phi.expand(self.refine_steps, -1),
                    "raw_phi_steps": phi.expand(self.refine_steps, -1), "gravity": phi[:3],
                    "yaw_vector": phi[3:5], "log_scale": phi[5], "scale": phi[5].exp(),
                    "translation": phi[6:8]}, state
        initial_phi = None if state is None else state["phi"]
        output, _ = self._refine(z, sat_state, initial_phi, recurrent=state is not None,
                                 new_observation_mask=new_observation_mask)
        return output, {"phi": output["phi"]}



def satellite_axes(phi):
    """Local axes corresponding to satellite image u, v and up."""
    phi = activate_phi(phi)
    gravity = phi[:3]
    ex = gravity.new_tensor((1., 0., 0.))
    ey = gravity.new_tensor((0., 1., 0.))
    reference = torch.where(gravity[0].abs() < .9, ex, ey)
    a = F.normalize(reference - (reference * gravity).sum() * gravity, dim=-1)
    b = torch.cross(gravity, a, dim=-1)
    cos, sin = phi[3], phi[4]
    x_axis = cos * a + sin * b
    y_axis = sin * a - cos * b
    return phi, gravity, x_axis, y_axis


def transform_alignment(phi, scale, rotation, translation):
    """Express phi in a frame where canonical points = scale * local @ rotation + translation."""
    phi, gravity, x_axis, y_axis = satellite_axes(phi)
    gravity_local = rotation @ gravity
    x_local = rotation @ x_axis
    template = torch.cat((gravity_local, phi.new_tensor((1., 0.)), phi[5:]))
    _, _, basis_x, basis_y = satellite_axes(template)
    yaw = torch.stack(((x_local * basis_x).sum(), -(x_local * basis_y).sum()))
    offset = phi[5].exp() * torch.stack(((translation * x_axis).sum(),
                                         (translation * y_axis).sum()))
    return torch.cat((gravity_local, yaw, (phi[5] + scale.log()).reshape(1), phi[6:8] + offset))


def project_to_satellite(points, phi):
    """Project local 3D points to normalized satellite image coordinates (u, v)."""
    phi, _, x_axis, y_axis = satellite_axes(phi)
    xy = torch.stack(((points.float() * x_axis).sum(-1), (points.float() * y_axis).sum(-1)), dim=-1)
    return phi[5].exp() * xy + phi[6:8]


def satellite_uv_to_xy(uv, bounds):
    """Convert square-normalized image UV to projected metres; bounds=(xmin,ymin,xmax,ymax).

    The crop center maps to (0.5, 0.5), with one scale max(width, height)
    shared by both axes; v increases downward. Bounds must be in metres.
    """
    bounds = torch.as_tensor(bounds, device=uv.device, dtype=uv.dtype)
    low, high = bounds[:2], bounds[2:]
    span = (high - low).max()
    return (low + high) / 2 + (uv - .5) * span * uv.new_tensor((1., -1.))


def satellite_xy_to_uv(xy, bounds):
    """Inverse of satellite_uv_to_xy, for projected metre coordinates."""
    bounds = torch.as_tensor(bounds, device=xy.device, dtype=xy.dtype)
    low, high = bounds[:2], bounds[2:]
    span = (high - low).max()
    return (xy - (low + high) / 2) / span * xy.new_tensor((1., -1.)) + .5


def metric_scale(scale_norm, scale_pixel, bounds, gsd):
    """Convert pixel scale to metres and check the map metadata."""
    bounds = torch.as_tensor(bounds, device=scale_norm.device, dtype=torch.float64)
    gsd = torch.as_tensor(gsd, device=scale_norm.device, dtype=torch.float64).flatten()
    if gsd.numel() != 2 or not torch.isfinite(gsd).all() or (gsd <= 0).any():
        raise ValueError("Satellite GSD must contain positive X and Y pixel sizes")
    spans = bounds[2:] - bounds[:2]
    span = spans.max()
    pixel_span = scale_pixel.double() / scale_norm.double()
    if not torch.isclose((spans / gsd).max(), pixel_span, rtol=1e-4, atol=1e-4):
        raise ValueError("Satellite bounds, crop size and GSD are inconsistent")
    return (scale_norm.double() * span).to(scale_pixel.dtype)


def metric_alignment(depth, points, poses, phi, bounds, gsd=None, scale_pixel=None):
    """Map local geometry to projected metres, with height relative to the first camera."""
    phi, gravity, x_axis, y_axis = satellite_axes(phi)
    bounds = torch.as_tensor(bounds, device=phi.device)
    span = (bounds[2:] - bounds[:2]).max()
    scale_metric = (phi[5].exp() * span).float()
    if gsd is not None and scale_pixel is not None:
        scale_metric = metric_scale(phi[5].exp(), scale_pixel, bounds, gsd)
    origin = poses[0, :3, 3].float()

    def transform(x):
        xy = satellite_uv_to_xy(project_to_satellite(x, phi), bounds)
        height = ((x.float() - origin) * gravity).sum(-1) * scale_metric
        return torch.cat((xy, height.unsqueeze(-1)), dim=-1)

    rotation = torch.stack((x_axis, -y_axis, gravity))
    metric_poses = torch.cat((rotation @ poses[:, :3, :3].float(),
                              transform(poses[:, :3, 3]).unsqueeze(-1)), dim=-1)
    result = {"scale_metric": scale_metric, "metric_depth": depth.float() * scale_metric,
              "metric_poses": metric_poses, "metric_points": transform(points)}
    return result
