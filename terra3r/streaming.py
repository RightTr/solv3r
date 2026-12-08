"""Inference-only, fixed-crop streaming alignment for a single UAV sequence."""
from dataclasses import dataclass, field

import torch

from .network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from .network.sah import project_to_satellite


@dataclass
class TerraStreamingState:
    frame0_id: object
    anchor_z: torch.Tensor
    recent_states: dict
    alignment_view: torch.Tensor
    global_phi: torch.Tensor
    canonical_origin: torch.Tensor
    canonical_scale: torch.Tensor
    satellite_features: torch.Tensor
    satellite_spatial: torch.Tensor
    satellite_bounds: torch.Tensor
    history_geometry: dict = field(default_factory=dict)


class TerraStreamingAlignment:
    """Reuse one fixed satellite crop while processing overlapping six-frame windows.

    Frames and satellite images use the same preprocessing and device as offline
    inference. Call ``step`` with six ordered IDs and images, or ``sequence``
    for the standard anchor + recent + new schedule. Spatial satellite tokens
    persist across windows; the view token starts fresh. No ground truth is used.
    """

    def __init__(self, model, satellite_image, satellite_bounds, bootstrap_calls=16, calls=8,
                 canonical_options=None):
        self.model = model
        self.satellite_image = satellite_image.detach().clone()
        self.satellite_bounds = torch.as_tensor(satellite_bounds, device=satellite_image.device,
                                                dtype=torch.float32).detach().clone()
        self.bootstrap_calls = bootstrap_calls
        self.calls = calls
        self.canonical_options = canonical_options or {}
        self.state = None

    @torch.inference_mode()
    def step(self, frame_ids, images):
        """Process one window and return current outputs and the reprojected history."""
        if len(frame_ids) != 6 or images.shape[0] != 6 or len(set(frame_ids)) != 6:
            raise ValueError('Each streaming window must contain six distinct frames')
        if self.state is not None and frame_ids[0] != self.state.frame0_id:
            raise ValueError('The first frame must remain the sequence anchor')
        model = self.model
        _, _, height, width = images.shape
        features = model.encode_images(images)
        x0 = torch.cat((model.view_tokens(len(images)), features), dim=1).float()
        pos = model.rope_positions(len(images), height, width, images.device)
        if self.state is None:
            encoder = model.satellite_encoder
            sat_features = encoder.backbone((self.satellite_image[None] - encoder._mean) / encoder._std)
            initial_z = fixed_anchor = satellite_spatial = None
            calls = self.bootstrap_calls
        else:
            sat_features = self.state.satellite_features
            initial_z = x0.clone()
            for index, frame_id in enumerate(frame_ids):
                if frame_id in self.state.recent_states:
                    initial_z[index] = self.state.recent_states[frame_id]
            fixed_anchor = self.state.anchor_z
            initial_z[0] = fixed_anchor
            satellite_spatial = self.state.satellite_spatial
            calls = self.calls
        satellite = model.encode_satellite(self.satellite_image[None], features=sat_features)
        z, geo = model.solve(x0, pos, satellite, calls=calls, initial_z=initial_z,
                             fixed_anchor_z=fixed_anchor, satellite_spatial=satellite_spatial,
                             return_satellite_state=True)
        output = model.decode(z, height, width, pos)
        output['geo_state'] = geo
        poses = pose_enc_to_extri_intri(output['pose_enc'].float())[0]
        if self.state is None:
            canonical = canonicalize_geometry(output['world_points'], output['pose_enc'], **self.canonical_options)
            self.state = TerraStreamingState(
                frame0_id=frame_ids[0], anchor_z=z[0].detach().clone(), recent_states={},
                alignment_view=geo['alignment_view'].detach(), global_phi=geo['phi'].detach(),
                canonical_origin=canonical['origin'].detach(), canonical_scale=canonical['scale'].detach(),
                satellite_features=sat_features.detach(), satellite_spatial=geo['satellite_spatial'].detach(),
                satellite_bounds=self.satellite_bounds,
            )
        state = self.state
        state.recent_states = {frame_id: z[i].detach().clone() for i, frame_id in enumerate(frame_ids)}
        state.alignment_view = geo['alignment_view'].detach()
        state.global_phi = geo['phi'].detach()
        state.satellite_spatial = geo['satellite_spatial'].detach()
        for i, frame_id in enumerate(frame_ids):
            pose = poses[i].detach().clone()
            pose[:3, 3] = (pose[:3, 3] - state.canonical_origin) / state.canonical_scale
            points = (output['world_points'][i].detach() - state.canonical_origin) / state.canonical_scale
            state.history_geometry[frame_id] = {'pose': pose, 'points': points}
        return {'frame_ids': list(frame_ids), 'output': output, 'state': state,
                'history': self.project_history()}

    def project_history(self):
        """Project all stored canonical geometry with the latest alignment estimate."""
        state = self.state
        bounds = state.satellite_bounds
        midpoint = (bounds[:2] + bounds[2:]) / 2
        span = (bounds[2:] - bounds[:2]).max()
        direction = bounds.new_tensor((1., -1.))
        projected = {}
        for frame_id, geometry in state.history_geometry.items():
            camera_uv = project_to_satellite(geometry['pose'][:3, 3], state.global_phi)
            points_uv = project_to_satellite(geometry['points'], state.global_phi)
            projected[frame_id] = {
                'pose': geometry['pose'], 'points': geometry['points'],
                'camera_uv': camera_uv, 'points_uv': points_uv,
                'camera_xy_m': midpoint + (camera_uv - .5) * direction * span,
                'points_xy_m': midpoint + (points_uv - .5) * direction * span,
            }
        return projected

    def sequence(self, images, frame_ids=None):
        """Yield six-frame windows: first six, then anchor + recent + up to three new."""
        ids = list(range(len(images))) if frame_ids is None else list(frame_ids)
        if len(ids) != len(images) or len(ids) < 6 or len(set(ids)) != len(ids):
            raise ValueError('A sequence needs at least six uniquely identified frames')
        yield self.step(ids[:6], images[:6])
        for start in range(6, len(ids), 3):
            end = min(start + 3, len(ids))
            recent = 5 - (end - start)
            indices = [0, *range(start - recent, start), *range(start, end)]
            yield self.step([ids[i] for i in indices], images[indices])
