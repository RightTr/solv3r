"""Incremental global alignment using all observed UAV frames."""
from dataclasses import dataclass

import torch

from terra3r.network.cameras import canonicalize_geometry
from .alignment import global_alignment


@dataclass
class TerraIncrementalState:
    x0: torch.Tensor
    z: torch.Tensor
    pos: torch.Tensor
    anchor_z: torch.Tensor
    satellite_features: torch.Tensor
    satellite_spatial: torch.Tensor
    satellite_bounds: torch.Tensor
    canonical_origin: torch.Tensor
    canonical_scale: torch.Tensor
    global_phi: torch.Tensor
    frame_ids: list
    image_size: tuple


class TerraIncrementalAlignment:
    """Infer with six initial frames and up to three additional frames per step.

    Images must be preprocessed like offline inputs and placed on the model's
    device. One satellite crop and its metre bounds are fixed for the session.
    All historical UAV tokens remain in the solver, so memory grows with length.
    """

    def __init__(self, model, satellite_image, satellite_bounds, bootstrap_calls=16,
                 incremental_calls=8, lock_anchor=True, canonical_options=None,
                 persist_satellite=True):
        self.model = model
        self.satellite_image = satellite_image.detach().clone()
        self.satellite_bounds = torch.as_tensor(satellite_bounds, device=satellite_image.device,
                                                dtype=torch.float32).detach().clone()
        self.bootstrap_calls = bootstrap_calls
        self.incremental_calls = incremental_calls
        self.lock_anchor = lock_anchor
        self.canonical_options = canonical_options or {}
        self.persist_satellite = persist_satellite
        self.state = None

    def _encode(self, images, first):
        features = self.model.encode_images(images)
        count, _, height, width = images.shape
        # Only the sequence's first image receives the reference camera token.
        tokens = self.model.view_tokens(count if first else count + 1)
        if not first:
            tokens = tokens[1:]
        x0 = torch.cat((tokens, features), dim=1).float()
        pos = self.model.rope_positions(count, height, width, images.device)
        return x0, pos

    @torch.inference_mode()
    def bootstrap(self, images, frame_ids=None):
        """Initialize from six frames and return their globally aligned output."""
        if self.state is not None:
            raise ValueError('This incremental session has already been initialized')
        if images.ndim != 4 or images.shape[0] != 6:
            raise ValueError('Bootstrap requires six images [6, 3, H, W]')
        ids = list(range(6)) if frame_ids is None else list(frame_ids)
        if len(ids) != 6 or len(set(ids)) != 6:
            raise ValueError('Bootstrap requires six distinct frame IDs')
        x0, pos = self._encode(images, first=True)
        encoder = self.model.satellite_encoder
        sat_features = encoder.backbone((self.satellite_image[None] - encoder._mean) / encoder._std)
        satellite = self.model.encode_satellite(self.satellite_image[None], features=sat_features)
        z, geo = self.model.solve(x0, pos, satellite, calls=self.bootstrap_calls,
                                  return_satellite_state=True)
        height, width = images.shape[-2:]
        output = self.model.decode(z, height, width, pos)
        canonical = canonicalize_geometry(output['world_points'], output['pose_enc'], **self.canonical_options)
        self.state = TerraIncrementalState(
            x0=x0.detach(), z=z.detach(), pos=pos.detach(), anchor_z=z[0].detach().clone(),
            satellite_features=sat_features.detach(), satellite_spatial=geo['satellite_spatial'].detach(),
            satellite_bounds=self.satellite_bounds, canonical_origin=canonical['origin'].detach(),
            canonical_scale=canonical['scale'].detach(), global_phi=geo['phi'].detach(),
            frame_ids=ids, image_size=(height, width),
        )
        return self._global_output(output)

    @torch.inference_mode()
    def add_frames(self, new_images, frame_ids=None):
        """Append one to three new frames, then update all accumulated UAV states."""
        state = self.state
        if state is None:
            raise ValueError('Call bootstrap before adding frames')
        if new_images.ndim != 4 or not 1 <= new_images.shape[0] <= 3:
            raise ValueError('Add one to three images [N, 3, H, W]')
        if tuple(new_images.shape[-2:]) != state.image_size:
            raise ValueError('All UAV images must have the same dimensions')
        count = new_images.shape[0]
        ids = list(range(len(state.frame_ids), len(state.frame_ids) + count)) if frame_ids is None else list(frame_ids)
        if len(ids) != count or len(set(ids)) != count or set(ids).intersection(state.frame_ids):
            raise ValueError('New frame IDs must be unique and match the image count')
        x0_new, pos_new = self._encode(new_images, first=False)
        x0 = torch.cat((state.x0, x0_new), dim=0)
        pos = torch.cat((state.pos, pos_new), dim=0)
        initial_z = torch.cat((state.z, x0_new), dim=0)
        satellite = self.model.encode_satellite(self.satellite_image[None], features=state.satellite_features)
        z, geo = self.model.solve(
            x0, pos, satellite, calls=self.incremental_calls, initial_z=initial_z,
            fixed_anchor_z=state.anchor_z if self.lock_anchor else None,
            satellite_spatial=state.satellite_spatial if self.persist_satellite else None,
            return_satellite_state=True,
        )
        state.x0, state.pos, state.z = x0.detach(), pos.detach(), z.detach()
        state.satellite_spatial = geo['satellite_spatial'].detach()
        state.global_phi = geo['phi'].detach()
        state.frame_ids.extend(ids)
        return self.decode_global()

    @torch.inference_mode()
    def decode_global(self):
        """Decode every observed frame and project it with the latest global phi."""
        state = self.state
        if state is None:
            raise ValueError('Call bootstrap before decoding')
        output = self.model.decode(state.z, *state.image_size, state.pos)
        return self._global_output(output)

    def _global_output(self, output):
        state = self.state
        return {'frame_ids': list(state.frame_ids), **global_alignment(
            output, state.canonical_origin, state.canonical_scale, state.global_phi, state.satellite_bounds)}

    def get_state(self):
        return self.state
