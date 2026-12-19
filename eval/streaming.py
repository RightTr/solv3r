"""Full-window Terra3R streaming using the same solver step as offline inference."""
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataclasses import dataclass
from itertools import islice
import math
from time import perf_counter

import torch
import torch.nn.functional as F

from terra3r.network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from terra3r.network.sah import satellite_axes
from eval.alignment import global_alignment, rebase_alignment


def rotate_alignment(phi, rotation):
    """Express an SAH projection in coordinates transformed by rotation."""
    phi, gravity, x_axis, _ = satellite_axes(phi.float())
    gravity = rotation @ gravity
    x_axis = rotation @ x_axis
    ex, ey = gravity.new_tensor((1., 0., 0.)), gravity.new_tensor((0., 1., 0.))
    reference = torch.where(gravity[0].abs() < .9, ex, ey)
    a = torch.nn.functional.normalize(reference - (reference * gravity).sum() * gravity, dim=-1)
    b = torch.cross(gravity, a, dim=-1)
    return torch.cat((gravity, torch.stack((x_axis @ a, x_axis @ b)), phi[5:]))


def refresh_due(previous_frames, new_frames, interval):
    """Check once when an incoming batch crosses a frame-count boundary."""
    return previous_frames // interval != (previous_frames + new_frames) // interval


@dataclass
class TerraStreamingState:
    anchor_ids: list
    memory_ids: list
    recent_ids: list
    x0: dict
    z: dict
    pos: dict
    satellite_features: torch.Tensor
    satellite_gsd: torch.Tensor
    satellite_origin_xy: torch.Tensor
    satellite_hw: tuple
    global_phi: torch.Tensor
    canonical_origin: torch.Tensor
    canonical_scale: torch.Tensor
    anchor_pose: torch.Tensor
    output_origin: torch.Tensor
    output_scale: torch.Tensor
    output_rotation: torch.Tensor
    refresh_checks: list
    alignment_state: torch.Tensor | None = None
    refresh_count: int = 0
    steps: int = 0
    active_crop: object | None = None
    last_output_crop: object | None = None
    frames_since_crop: int = 0
    crop_update_count: int = 0


class TerraStreamingAlignment:
    """Keep anchors and selected memory fixed while refining recent/new frames.

    Input images and satellite crop must already be on the model device. The
    controller keeps only held/recent states; callers archive decoded geometry.
    Refresh updates held states while output geometry stays in the bootstrap gauge.
    """
    def __init__(self, model, satellite_image, satellite_gsd, satellite_origin_xy=(0., 0.), anchors=6, recent=6, memory=16,
                 memory_stride=16, bootstrap_calls=16, calls=8, enable_refresh=True,
                 refresh_check=4, refresh_tau=.02, canonical_options=None,
                 crop_manager=None, initial_crop=None, crop_policy=None,
                 carry_alignment_state=True):
        if anchors < 1 or recent < 1 or memory < 0 or memory_stride < 1 or refresh_check < 1:
            raise ValueError('Invalid cached streaming window settings')
        if initial_crop is not None:
            satellite_image, satellite_gsd = initial_crop.image, initial_crop.gsd
            satellite_origin_xy = initial_crop.pixels_to_global(
                torch.zeros(2, device=initial_crop.image.device)).detach()
        if crop_manager is not None and initial_crop is None:
            raise ValueError('dynamic crop streaming requires an initialized SatelliteCrop')
        self.model, self.satellite_image = model, satellite_image.detach().clone()
        self.gsd = torch.as_tensor(satellite_gsd, device=satellite_image.device, dtype=torch.float32).expand(2).clone()
        self.satellite_origin_xy = torch.as_tensor(satellite_origin_xy, device=satellite_image.device, dtype=torch.float64).clone()
        self.anchors, self.recent_limit, self.memory_limit = anchors, recent, memory
        self.memory_stride, self.bootstrap_calls, self.calls = memory_stride, bootstrap_calls, calls
        self.enable_refresh, self.refresh_check, self.refresh_tau = enable_refresh, refresh_check, refresh_tau
        self.canonical_options = canonical_options or {}
        self.crop_manager, self.crop_policy = crop_manager, crop_policy
        self.active_crop = initial_crop
        self.carry_alignment_state = bool(carry_alignment_state)
        self.state = None
        self.last_id = None

    @torch.inference_mode()
    def _encode_active_crop(self):
        enc = self.model.satellite_encoder
        return enc.backbone((self.satellite_image[None] - enc._mean) / enc._std).detach()

    def _active_satellite_mask(self, grid_size):
        crop = self.active_crop
        count = grid_size[0] * grid_size[1]
        if crop is None:
            patch = torch.ones(count, dtype=torch.bool, device=self.satellite_image.device)
        else:
            patch = F.max_pool2d(crop.valid_mask.float()[None, None], kernel_size=self.model.patch_size,
                                 stride=self.model.patch_size)[0, 0].bool().reshape(-1)
        return torch.cat((torch.ones(1, dtype=torch.bool, device=patch.device), patch)).unsqueeze(0)

    @staticmethod
    def _track_heading(camera_xy, fallback):
        finite = camera_xy[torch.isfinite(camera_xy).all(-1)]
        if len(finite) < 2:
            return float(fallback)
        delta = finite[-1] - finite[-2]
        if float(delta.norm()) < 1e-6:
            return float(fallback)
        return float(torch.atan2(delta[1], delta[0]))

    @torch.inference_mode()
    def _maybe_update_crop(self, output, new_frames):
        """Schedule the following window's crop from this window's prediction."""
        state, manager, policy = self.state, self.crop_manager, self.crop_policy
        crop = state.active_crop
        if manager is None or policy is None or crop is None:
            return None
        aligned = global_alignment(output, state.output_origin, state.output_scale,
                                   state.global_phi, crop=crop)
        points = aligned['points_xy_m'][-new_frames:].reshape(-1, 2)
        cameras = aligned['camera_xy_m'][-new_frames:]
        finite = points[torch.isfinite(points).all(-1)]
        coverage = float(crop.contains_global(finite).float().mean()) if len(finite) else 0.
        heading = self._track_heading(cameras, crop.heading_rad)
        heading_delta = math.atan2(math.sin(heading - crop.heading_rad), math.cos(heading - crop.heading_rad))
        frames = state.frames_since_crop + new_frames
        if not policy.should_update(frames, coverage, heading_delta):
            state.frames_since_crop = frames
            return {'updated': False, 'coverage': coverage, 'heading_rad': heading}
        if not len(finite):
            state.frames_since_crop = frames
            return {'updated': False, 'coverage': coverage, 'heading_rad': heading, 'reason': 'no_finite_points'}
        next_crop = manager.crop_from_points(finite, heading)
        # Satellite tokens are crop-coordinate dependent. Re-encode them while
        # preserving the recurrent UAV states; no satellite hidden state exists.
        self.satellite_image = next_crop.image.detach().clone()
        state.satellite_features = self._encode_active_crop()
        state.satellite_gsd = torch.as_tensor(next_crop.gsd, device=self.satellite_image.device).expand(2)
        state.satellite_origin_xy = next_crop.pixels_to_global(
            torch.zeros(2, device=self.satellite_image.device)).detach()
        state.satellite_hw = next_crop.hw
        state.last_output_crop, state.active_crop = crop, next_crop
        if self.carry_alignment_state and state.alignment_state is not None:
            state.alignment_state = rebase_alignment(state.alignment_state, crop, next_crop).detach()
            state.global_phi = rotate_alignment(state.alignment_state, state.output_rotation).detach()
        self.active_crop = next_crop
        state.frames_since_crop, state.crop_update_count = 0, state.crop_update_count + 1
        return {'updated': True, 'coverage': coverage, 'heading_rad': heading,
                'crop_id': next_crop.crop_id, 'crop_hw': next_crop.hw}

    def _encode(self, images, reference=False):
        n, _, height, width = images.shape
        features = self.model.encode_images(images)
        tokens = self.model.view_tokens(n if reference else n + 1)
        if not reference:
            tokens = tokens[1:]
        return torch.cat((tokens, features), dim=1).float(), self.model.rope_positions(n, height, width, images.device)

    @torch.inference_mode()
    def bootstrap(self, images):
        if self.state is not None or len(images) != self.anchors:
            raise ValueError('Bootstrap requires one new session and exactly anchors frames')
        self.hw = tuple(images.shape[-2:])
        x0, pos = self._encode(images, reference=True)
        features = self._encode_active_crop()
        satellite = self.model.encode_satellite(self.satellite_image[None], features=features)
        z, geo = self.model.solve(x0, pos, satellite, calls=self.bootstrap_calls,
                                  satellite_mask=self._active_satellite_mask(satellite['grid_size']))
        output = self.model.decode(z, *self.hw, pos)
        canonical = canonicalize_geometry(output['world_points'], output['pose_enc'], **self.canonical_options)
        if not bool(canonical['scale_valid']) or not bool(torch.isfinite(canonical['scale'])):
            raise ValueError('Bootstrap anchor geometry has an invalid canonical scale')
        pose = pose_enc_to_extri_intri(output['pose_enc'].float())[0][0].clone()
        if not bool(torch.isfinite(pose).all()):
            raise ValueError('Bootstrap anchor pose is not finite')
        ids = list(range(self.anchors))
        self.state = TerraStreamingState(
            ids, [], [], {i: x0[i].detach().clone() for i in ids}, {i: z[i].detach().clone() for i in ids},
            {i: pos[i].detach().clone() for i in ids}, features.detach(),
            self.gsd, self.satellite_origin_xy, tuple(self.satellite_image.shape[-2:]),
            geo['phi'].detach(), canonical['origin'].detach(),
            canonical['scale'].detach(), pose.detach(), canonical['origin'].detach(),
            canonical['scale'].detach(), torch.eye(3, device=pose.device, dtype=pose.dtype), [],
            alignment_state=geo['phi'].detach(),
            active_crop=self.active_crop, last_output_crop=self.active_crop)
        self.last_id = ids[-1]
        return {'frame_ids': ids, 'output': output, 'state': self.state, 'refresh': False}

    @torch.inference_mode()
    def add_frames(self, images):
        if self.state is None:
            raise ValueError('Call bootstrap first')
        if not 1 <= len(images) <= 3 or tuple(images.shape[-2:]) != self.hw:
            raise ValueError('Add one to three frames with the bootstrap image size')
        state, model = self.state, self.model
        if images.device.type == 'cuda':
            torch.cuda.synchronize(images.device)
        start = perf_counter()
        x0_new, pos_new = self._encode(images)
        new_ids = list(range(self.last_id + 1, self.last_id + len(images) + 1))
        held = state.anchor_ids + state.memory_ids
        active = state.recent_ids + new_ids
        ids = held + active
        previous = held + state.recent_ids
        x = torch.cat((torch.stack([state.x0[i] for i in previous]), x0_new), dim=0)
        z = torch.cat((torch.stack([state.z[i] for i in previous]), x0_new), dim=0)
        pos = torch.cat((torch.stack([state.pos[i] for i in previous]), pos_new), dim=0)
        count = len(held)
        refresh = False
        next_step = state.steps + 1
        residual = None
        check_start = perf_counter()
        previous_frames = self.last_id + 1 - self.anchors
        checked = self.enable_refresh and refresh_due(previous_frames, len(images), self.refresh_check)
        if checked:
            frame = model.block._frame(z, x, pos)
            candidate = model.block.global_attn(frame.reshape(1, -1, frame.shape[-1]), model.block.g_global)
            candidate = model.block._rescale(candidate).reshape_as(z)
            residual = float((candidate[:count] - z[:count]).float().norm() /
                             z[:count].float().norm().clamp_min(1e-12))
            refresh = residual > self.refresh_tau
        check_ms = (perf_counter() - check_start) * 1000
        anchor_translation_change = anchor_rotation_change = anchor_scale_ratio = sah_change = None
        old_phi = state.global_phi.clone()
        # Full-window solve is intentionally used for every update.  The old
        # frozen-K/V path applied a different operator from offline training.
        satellite = model.encode_satellite(self.satellite_image[None], features=state.satellite_features)
        z, geo = model.solve(x, pos, satellite, calls=self.calls, initial_z=z,
                             satellite_mask=self._active_satellite_mask(satellite['grid_size']))
        if refresh:
            anchor_output = model.decode(z[:1], *self.hw, pos[:1])
            current_pose = pose_enc_to_extri_intri(anchor_output['pose_enc'].float())[0][0]
            canonical = canonicalize_geometry(anchor_output['world_points'], anchor_output['pose_enc'],
                                               **self.canonical_options)
            if (not bool(canonical['scale_valid']) or not bool(torch.isfinite(canonical['scale'])) or
                    not bool(torch.isfinite(current_pose).all())):
                raise ValueError('Refresh anchor geometry or pose is invalid; cannot align the output gauge')
            previous_rotation = state.output_rotation.T @ state.anchor_pose[:3, :3]
            anchor_translation_change = float((canonical['origin'] - state.output_origin).norm())
            relative_rotation = current_pose[:3, :3] @ previous_rotation.T
            cosine = ((torch.trace(relative_rotation) - 1) / 2).clamp(-1, 1)
            anchor_rotation_change = float(torch.rad2deg(torch.acos(cosine)))
            anchor_scale_ratio = float(canonical['scale'] / state.output_scale)
            state.output_origin = canonical['origin'].detach()
            state.output_scale = canonical['scale'].detach()
            state.output_rotation = (state.anchor_pose[:3, :3] @ current_pose[:3, :3].T).detach()
            state.refresh_count += 1
        phi = geo['phi']
        state.alignment_state = phi.detach()
        for j, frame_id in enumerate(new_ids):
            state.x0[frame_id], state.pos[frame_id] = x0_new[j].detach(), pos_new[j].detach()
        self.last_id = new_ids[-1]
        state.steps = next_step
        for i, frame_id in enumerate(ids):
            state.z[frame_id] = z[i].detach().clone()
        state.global_phi = rotate_alignment(phi, state.output_rotation).detach()
        if refresh:
            sah_change = float((state.global_phi - old_phi).norm())
        output = model.decode(z, *self.hw, pos)
        crop_update = self._maybe_update_crop(output, len(new_ids))
        state.recent_ids.extend(new_ids)
        while len(state.recent_ids) > self.recent_limit:
            old = state.recent_ids.pop(0)
            if old % self.memory_stride == 0 and self.memory_limit:
                state.memory_ids.append(old)
                removed = state.memory_ids.pop(0) if len(state.memory_ids) > self.memory_limit else None
            else:
                removed = old
            if removed is not None:
                for store in (state.x0, state.z, state.pos):
                    del store[removed]
        if images.device.type == 'cuda':
            torch.cuda.synchronize(images.device)
        latency_ms = (perf_counter() - start) * 1000
        check = {'frame_id': new_ids[-1], 'residual': residual, 'threshold': self.refresh_tau,
                 'refresh': refresh, 'check_ms': check_ms, 'latency_ms': latency_ms,
                 'anchor_translation_change': anchor_translation_change,
                 'anchor_rotation_change_deg': anchor_rotation_change,
                 'anchor_scale_ratio': anchor_scale_ratio, 'sah_change': sah_change,
                 'streaming_mode': 'full_window'}
        if checked:
            state.refresh_checks.append(check)
        return {'frame_ids': ids, 'output': output, 'state': state, 'refresh': refresh,
                'refresh_check': check if checked else None,
                'latency_ms': latency_ms, 'new_frames': len(new_ids),
                'crop_update': crop_update, 'crop_for_output': state.last_output_crop}

    def sequence(self, images, new_frames=3):
        """Consume an iterable lazily, solving anchors and then one to three frames."""
        if new_frames not in (1, 2, 3):
            raise ValueError('new_frames must be 1, 2 or 3')
        frames = iter(images)
        first = list(islice(frames, self.anchors))
        if len(first) != self.anchors:
            raise ValueError('A sequence needs at least anchors frames')
        yield self.bootstrap(torch.stack(first))
        while batch := list(islice(frames, new_frames)):
            yield self.add_frames(torch.stack(batch))


if __name__ == '__main__' and '--history' in sys.argv:
    from eval.incremental import animation_cli
    animation_cli('Streaming')
    sys.exit()
