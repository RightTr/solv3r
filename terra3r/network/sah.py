"""Scene-level alignment readout and satellite coordinate projection."""
import torch
import torch.nn.functional as F
import math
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
    """Refine all satellite tokens, then read the view token."""
    def __init__(self, embed_dim, satellite_frame, satellite_gates, mode="single", steps=4, depth=2, heads=12):
        super().__init__()
        self.final_frame = deepcopy(satellite_frame).requires_grad_(True)
        self.final_gates = nn.Parameter(satellite_gates.detach().clone())
        self.norm = nn.LayerNorm(embed_dim)
        # The only explicit prior feature is the initial translation relative
        # to this crop's centre.  The view token remains the alignment state.
        self.readout = nn.Sequential(nn.Linear(embed_dim + 2, embed_dim), nn.GELU(), nn.Linear(embed_dim, 8))
        nn.init.normal_(self.readout[-1].weight, std=1e-4)
        nn.init.zeros_(self.readout[-1].bias)
        self.mode, self.steps = mode, steps
        if mode == 'refine4':
            self.refiner = SAHRefiner(embed_dim, heads, depth)
        elif mode != 'single':
            raise ValueError(f'Unknown SAH mode: {mode}')
        self.register_buffer('phi0', torch.tensor((0., 0., 1., 1., 0., math.log(256.), 0., 0.)))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for key in list(state_dict):
            if key == prefix + 'gates' or key.startswith(prefix + 'frame_attention.'):
                del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def initialize_from(self, satellite_frame, satellite_gates):
        self.final_frame.load_state_dict(satellite_frame.state_dict())
        with torch.no_grad():
            self.final_gates.copy_(satellite_gates)

    def forward(self, satellite_tokens, satellite_pos, satellite_mask=None, camera_tokens=None,
                satellite_hw=None, alignment_init=None, previous_view=None, return_steps=False):
        mask = satellite_mask[:, None, None, :] if satellite_mask is not None else None
        batch = satellite_tokens.shape[0]
        if previous_view is not None:
            previous_view = torch.as_tensor(previous_view, device=satellite_tokens.device, dtype=satellite_tokens.dtype)
            if previous_view.ndim == 2:
                previous_view = previous_view[:, None]
            if previous_view.shape != (batch, 1, satellite_tokens.shape[-1]):
                raise ValueError('previous_view must be [batch, embed_dim] or [batch, 1, embed_dim]')
            satellite_tokens = torch.cat((previous_view, satellite_tokens[:, 1:]), dim=1)
        hw = torch.as_tensor(satellite_hw, device=satellite_tokens.device, dtype=torch.float32).reshape(-1, 2)
        if len(hw) == 1 and batch != 1:
            hw = hw.expand(batch, -1)
        if len(hw) != batch:
            raise ValueError('satellite_hw batch size must match satellite tokens')
        base = self.phi0.expand(batch, -1).clone()
        base[:, 6:8] = hw.flip(-1) / 2.
        if alignment_init is not None:
            base = torch.as_tensor(alignment_init, device=satellite_tokens.device, dtype=torch.float32).reshape(-1, 8)
            if len(base) == 1 and batch != 1:
                base = base.expand(batch, -1)
            if len(base) != batch:
                raise ValueError('alignment_init batch size must match satellite tokens')
        view = self.final_frame(satellite_tokens, self.final_gates, satellite_pos, mask)[:, 0]
        steps = []
        if self.mode == 'refine4':
            raw = base
            for _ in range(self.steps):
                raw = raw + self.refiner(view, camera_tokens, activate_phi(raw))
                steps.append(activate_phi(raw))
        else:
            offset = (base[:, 6:8] - hw.flip(-1) / 2.).to(view.dtype) / 512.
            raw = base + self.readout(torch.cat((self.norm(view), offset), dim=-1)).float()
            steps.append(activate_phi(raw))
        phi_steps = torch.stack(steps, dim=1)
        return (phi_steps[:, -1], view, phi_steps) if return_steps else (phi_steps[:, -1], view)


class SAHRefiner(nn.Module):
    """Shared low-token transformer for iterative alignment updates."""
    def __init__(self, dim, heads, depth):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.,
                                                              batch_first=True, norm_first=True)
                                    for _ in range(depth))
        self.delta = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 8))
        nn.init.normal_(self.delta[-1].weight, std=1e-5)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, view, camera_tokens, phi):
        condition = torch.cat((phi[..., :5], phi[..., 5:6] - math.log(256.), phi[..., 6:8] / 512.), -1)
        tokens = torch.cat((view[:, None], camera_tokens), dim=1) + self.condition(condition)[:, None]
        for layer in self.layers:
            tokens = layer(tokens)
        return self.delta(tokens[:, 0]).float()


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
    """Project canonical points to image pixels (u right, v down)."""
    phi, _, x_axis, y_axis = satellite_axes(phi)
    xy = torch.stack(((points.float() * x_axis).sum(-1), (points.float() * y_axis).sum(-1)), dim=-1)
    return phi[5].exp() * xy + phi[6:8]


def world_xy_to_pixels(xy, origin, gsd):
    origin = torch.as_tensor(origin, device=xy.device, dtype=xy.dtype)
    gsd = torch.as_tensor(gsd, device=xy.device, dtype=xy.dtype)
    return (xy - origin) / gsd * xy.new_tensor((1., -1.))


def pixels_to_world_xy(pixels, origin, gsd):
    origin = torch.as_tensor(origin, device=pixels.device, dtype=pixels.dtype)
    gsd = torch.as_tensor(gsd, device=pixels.device, dtype=pixels.dtype)
    return origin + pixels * gsd * pixels.new_tensor((1., -1.))


def resize_gsd(gsd, original_hw, input_hw):
    """Convert source pixel spacing (x,y) to the resized image spacing."""
    gsd = torch.as_tensor(gsd, dtype=torch.float32)
    old_h, old_w = original_hw
    new_h, new_w = input_hw
    return gsd * gsd.new_tensor((old_w / new_w, old_h / new_h))
