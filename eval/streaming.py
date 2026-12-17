"""Bounded held/active Terra3R streaming with separate geometry and satellite KV."""
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataclasses import dataclass
from itertools import islice
import math
from time import perf_counter

import torch

from terra3r.network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from terra3r.network.sah import satellite_axes
from eval.alignment import global_alignment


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
    held_cache: dict | None
    cache_key: tuple | None
    satellite_features: torch.Tensor
    satellite_spatial: torch.Tensor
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
    refresh_count: int = 0
    cache_rebuild_count: int = 0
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
                 crop_manager=None, initial_crop=None, crop_policy=None):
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
        self.satellite_origin_xy = torch.as_tensor(satellite_origin_xy, device=satellite_image.device, dtype=torch.float32).clone()
        self.anchors, self.recent_limit, self.memory_limit = anchors, recent, memory
        self.memory_stride, self.bootstrap_calls, self.calls = memory_stride, bootstrap_calls, calls
        self.enable_refresh, self.refresh_check, self.refresh_tau = enable_refresh, refresh_check, refresh_tau
        self.canonical_options = canonical_options or {}
        self.crop_manager, self.crop_policy = crop_manager, crop_policy
        self.active_crop = initial_crop
        self.state = None
        self.last_id = None

    @torch.inference_mode()
    def _encode_active_crop(self):
        enc = self.model.satellite_encoder
        return enc.backbone((self.satellite_image[None] - enc._mean) / enc._std).detach()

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
        # Satellite tokens are crop-coordinate dependent. Re-encode and reset
        # only this state; the UAV streaming memory is deliberately preserved.
        self.satellite_image = next_crop.image.detach().clone()
        state.satellite_features = self._encode_active_crop()
        state.satellite_spatial = None
        state.satellite_gsd = torch.as_tensor(next_crop.gsd, device=self.satellite_image.device).expand(2)
        state.satellite_origin_xy = next_crop.pixels_to_global(
            torch.zeros(2, device=self.satellite_image.device)).detach()
        state.satellite_hw = next_crop.hw
        state.last_output_crop, state.active_crop = crop, next_crop
        self.active_crop = next_crop
        state.cache_key, state.held_cache = None, None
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

    def _satellite(self, features, spatial=None):
        model = self.model
        static = model.encode_satellite(self.satellite_image[None], features=features)
        sat0 = torch.cat((model.satellite_encoder.view_token, static['features'][None]), dim=1)
        height, width = static['grid_size']
        pos = model.position_getter(1, height, width, sat0.device) + 1
        pos = torch.cat((pos.new_zeros(1, 1, 2), pos), dim=1)
        sat = sat0 if spatial is None else torch.cat((sat0[:, :1], spatial), dim=1)
        return sat0, sat, pos

    @torch.inference_mode()
    def bootstrap(self, images):
        if self.state is not None or len(images) != self.anchors:
            raise ValueError('Bootstrap requires one new session and exactly anchors frames')
        self.hw = tuple(images.shape[-2:])
        x0, pos = self._encode(images, reference=True)
        features = self._encode_active_crop()
        satellite = self.model.encode_satellite(self.satellite_image[None], features=features)
        z, geo = self.model.solve(x0, pos, satellite, calls=self.bootstrap_calls, return_satellite_state=True)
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
            {i: pos[i].detach().clone() for i in ids}, None, None, features.detach(),
            geo['satellite_spatial'].detach(), self.gsd, self.satellite_origin_xy, tuple(self.satellite_image.shape[-2:]),
            geo['phi'].detach(), canonical['origin'].detach(),
            canonical['scale'].detach(), pose.detach(), canonical['origin'].detach(),
            canonical['scale'].detach(), torch.eye(3, device=pose.device, dtype=pose.dtype), [],
            active_crop=self.active_crop, last_output_crop=self.active_crop)
        self.last_id = ids[-1]
        return {'frame_ids': ids, 'output': output, 'state': self.state, 'refresh': False}

    def _cache(self, held):
        state, block = self.state, self.model.block
        key = (tuple(held), state.refresh_count)
        if key != state.cache_key:
            z = torch.stack([state.z[i] for i in held])
            x = torch.stack([state.x0[i] for i in held])
            pos = torch.stack([state.pos[i] for i in held])
            geometry = block.cache(z, x, pos)
            satellite = self.model.refiner.cache(block, z)
            state.held_cache = {'geometry': geometry, 'satellite': satellite}
            state.cache_key = key
            state.cache_rebuild_count += 1
        return state.held_cache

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
        sat0, sat, sat_pos = self._satellite(state.satellite_features, state.satellite_spatial)
        if refresh:
            satellite = model.encode_satellite(self.satellite_image[None], features=state.satellite_features)
            z, geo = model.solve(x, pos, satellite, calls=self.calls, initial_z=z,
                                 satellite_spatial=state.satellite_spatial, return_satellite_state=True)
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
            state.cache_key = None
            spatial, phi = geo['satellite_spatial'], geo['phi']
        else:
            cache = self._cache(held)
            active_z = z[count:]
            for _ in range(self.calls):
                active_z = model.block.forward_cached(active_z, x[count:], pos[count:], cache['geometry'])
                sat = model.refiner(model.block, active_z, sat, sat0, sat_pos, held_kv=cache['satellite'])
                injection = model.uav_satellite_injection
                if injection is not None:
                    active_z = injection(active_z[None], sat)[0]
            z = torch.cat((z[:count], active_z), dim=0)
            phi, _ = model.alignment_head(sat, sat_pos, camera_tokens=z[:, 0][None],
                                          satellite_hw=self.satellite_image.shape[-2:])
            spatial, phi = sat[:, 1:], phi[0]
        for j, frame_id in enumerate(new_ids):
            state.x0[frame_id], state.pos[frame_id] = x0_new[j].detach(), pos_new[j].detach()
        self.last_id = new_ids[-1]
        state.steps = next_step
        for i, frame_id in enumerate(ids):
            state.z[frame_id] = z[i].detach().clone()
        state.satellite_spatial = spatial.detach()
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
        if refresh:
            self._cache(state.anchor_ids + state.memory_ids)
        if images.device.type == 'cuda':
            torch.cuda.synchronize(images.device)
        latency_ms = (perf_counter() - start) * 1000
        check = {'frame_id': new_ids[-1], 'residual': residual, 'threshold': self.refresh_tau,
                 'refresh': refresh, 'check_ms': check_ms, 'latency_ms': latency_ms,
                 'anchor_translation_change': anchor_translation_change,
                 'anchor_rotation_change_deg': anchor_rotation_change,
                 'anchor_scale_ratio': anchor_scale_ratio, 'sah_change': sah_change,
                 'cache_rebuild_count': state.cache_rebuild_count}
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


if __name__ == '__main__':
    """Streaming camera-pose benchmark (paper Table 3, pose columns): Sintel, TUM-dynamics and ScanNet.

    Frames and ground truth follow the relpose evaluation of CUT3R / TTT3R (sintel, tum_s1_1000, scannet_s3_1000):
      <data-root>/sintel/training/final/<seq>/*.png, camdata_left/<seq>/*.cam       (14 sequences)
      <data-root>/long_tum_s1/<seq>/rgb_1000/*.png, groundtruth_1000.txt              (8 sequences, one GT row per image)
      <data-root>/long_scannet_s3/<scene>/color_1000/*.jpg, pose_1000.txt             (scans with a complete GT trajectory)
    Every frame is answered when it arrives. Metrics as in those evaluations: ATE (RMSE of camera centres after a Sim(3)
    alignment), RPE translation and rotation (consecutive frames, after the same alignment), averaged over sequences.

    usage:
      python eval/streaming.py --data-root /path/to/data --task tumdyn --config L8 --out results/streaming
      python eval/streaming.py --data-root /path/to/data --task all --config S4 --out results/streaming
      python eval/streaming.py --data-root /path/to/data --task sintel --out results/streaming --score-only
    """
    import argparse
    import glob
    import json
    import os
    import sys

    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from solv3r.images import load_images  # noqa: E402

    SINTEL = ["alley_2", "ambush_4", "ambush_5", "ambush_6", "cave_2", "cave_4", "market_2", "market_5", "market_6",
              "shaman_3", "sleeping_1", "sleeping_2", "temple_2", "temple_3"]
    TASKS = ("sintel", "tumdyn", "scannet")


    # ---------------------------------------------------------------------- data
    def _sintel_cam(path):
        with open(path, "rb") as f:
            assert np.fromfile(f, np.float32, 1)[0] == 202021.25, path
            np.fromfile(f, np.float64, 9)
            w2c = np.fromfile(f, np.float64, 12).reshape(3, 4)
        return np.linalg.inv(np.vstack([w2c, [0, 0, 0, 1]]))


    def sequences(root, task):
        """-> list of (name, frame paths, ground-truth camera-to-world (N, 4, 4))."""
        out = []
        if task == "sintel":
            for s in SINTEL:
                frames = sorted(glob.glob(f"{root}/sintel/training/final/{s}/*.png"))
                cams = sorted(glob.glob(f"{root}/sintel/training/camdata_left/{s}/*.cam"))
                if not frames or not cams:
                    raise FileNotFoundError(f"Sintel sequence {s} not found in {root}/sintel/training/{{final,camdata_left}}")
                out.append((s, frames, np.stack([_sintel_cam(p) for p in cams])))
        elif task == "tumdyn":
            for d in sorted(glob.glob(f"{root}/long_tum_s1/*/")):
                frames = sorted(glob.glob(f"{d}rgb_1000/*.png"))
                rows = [l.split() for l in open(f"{d}groundtruth_1000.txt") if l.strip() and not l.startswith("#")]
                gt = np.tile(np.eye(4), (len(rows), 1, 1))
                for i, r in enumerate(rows):
                    gt[i, :3, :3] = Rotation.from_quat([float(x) for x in r[4:8]]).as_matrix()
                    gt[i, :3, 3] = [float(x) for x in r[1:4]]
                out.append((os.path.basename(d.rstrip("/")).replace("rgbd_dataset_", ""), frames, gt))
        elif task == "scannet":
            for d in sorted(glob.glob(f"{root}/long_scannet_s3/*/")):
                if not os.path.isfile(f"{d}pose_1000.txt"):
                    continue
                gt = np.loadtxt(f"{d}pose_1000.txt").reshape(-1, 4, 4)
                if not np.isfinite(gt).all():
                    continue                              # incomplete ground truth: skipped, as in the reference evaluation
                out.append((os.path.basename(d.rstrip("/")), sorted(glob.glob(f"{d}color_1000/*.jpg")), gt))
        else:
            raise ValueError(task)
        if not out:
            raise FileNotFoundError(f"no {task} sequences found in {root}")
        for name, frames, gt in out:
            assert len(frames) == len(gt), (name, len(frames), len(gt))
        return out


    # ---------------------------------------------------------------------- metrics
    def umeyama(src, dst):
        """Sim(3) (s, R, t) minimising |s R src + t - dst|^2 over points (N, 3)."""
        mu_s, mu_d = src.mean(0), dst.mean(0)
        xs, xd = src - mu_s, dst - mu_d
        U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
        S = np.eye(3)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[2, 2] = -1
        R = U @ S @ Vt
        s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
        return s, R, mu_d - s * R @ mu_s


    def _orthonormal(R):
        return Rotation.from_matrix(R).as_matrix()


    def pose_metrics(pred, gt):
        """pred, gt: camera-to-world (N, 4, 4). -> ATE, RPE translation, RPE rotation (deg)."""
        s, R, t = umeyama(pred[:, :3, 3], gt[:, :3, 3])
        est = np.tile(np.eye(4), (len(pred), 1, 1))
        est[:, :3, :3] = R[None] @ _orthonormal(pred[:, :3, :3])
        est[:, :3, 3] = s * pred[:, :3, 3] @ R.T + t
        ref = gt.copy()
        ref[:, :3, :3] = _orthonormal(gt[:, :3, :3])
        ate = np.sqrt(np.mean(np.sum((est[:, :3, 3] - ref[:, :3, 3]) ** 2, 1)))
        rel = lambda P: np.linalg.inv(P[:-1]) @ P[1:]
        E = np.linalg.inv(rel(ref)) @ rel(est)
        rpe_t = np.sqrt(np.mean(np.sum(E[:, :3, 3] ** 2, 1)))
        cos = np.clip((np.trace(E[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)
        rpe_r = np.sqrt(np.mean(np.degrees(np.arccos(cos)) ** 2))
        return dict(ate=float(ate), rpe_trans=float(rpe_t), rpe_rot=float(rpe_r))


    def score(out_dir, task, seqs):
        rows = {}
        for name, _, gt in seqs:
            f = f"{out_dir}/{task}/{name}/pred.npz"
            if os.path.isfile(f):
                rows[name] = pose_metrics(np.load(f)["c2w"], gt)
        if not rows:
            print(f"{task}: no predictions in {out_dir}/{task}")
            return None
        mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("ate", "rpe_trans", "rpe_rot")}
        print(f"{task}: {len(rows)}/{len(seqs)} sequences  ATE {mean['ate']:.4f}  RPE trans {mean['rpe_trans']:.4f}  "
              f"RPE rot {mean['rpe_rot']:.3f} deg")
        json.dump(dict(mean=mean, sequences=rows), open(f"{out_dir}/{task}/scores.json", "w"), indent=1)
        return mean


    # ---------------------------------------------------------------------- run
    def weights_id(model):
        """The weights file a prediction was made with: its path, size and modification time."""
        st = os.stat(model.source)
        return f"{model.source}:{st.st_size}:{int(st.st_mtime)}"


    def saved(d, weights, depth, n):
        """A sequence's saved prediction can be reused: same weights, same number of frames, depth if asked for."""
        try:
            s = json.load(open(f"{d}/stats.json"))
        except (OSError, ValueError):
            return False
        return os.path.isfile(f"{d}/pred.npz") and s.get("weights") == weights and s.get("frames") == n and (s.get("depth") or not depth)


    def run(model, seqs, out_dir, task, config, depth=False):
        from solv3r.streaming import run_stream

        weights, reused = weights_id(model), 0
        for name, frames, _ in seqs:
            d = f"{out_dir}/{task}/{name}"
            if saved(d, weights, depth, len(frames)):
                reused += 1
                continue
            torch.cuda.reset_peak_memory_stats()
            res = run_stream(model, load_images(frames), config, depth=depth)
            os.makedirs(d, exist_ok=True)
            extra = dict(depth=res.depth, depth_conf=res.depth_conf) if depth else {}
            np.savez(f"{d}/pred.npz", c2w=res.c2w, c2w_exit=res.c2w_exit, intrinsics=res.intrinsics, **extra)
            json.dump(dict(frames=len(frames), ms_per_frame=res.ms_per_frame, refresh_rate=float(np.mean(res.refreshed)),
                           peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30, weights=weights, depth=depth),
                      open(f"{d}/stats.json", "w"))
            print(f"{task}/{name}: {len(frames)} frames, {res.ms_per_frame:.1f} ms/frame (solver)", flush=True)
        if reused:
            print(f"{task}: reused {reused} saved predictions in {out_dir}/{task} (same weights and options)", flush=True)


    def main():
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--data-root", required=True)
        ap.add_argument("--task", default="all", choices=TASKS + ("all",))
        ap.add_argument("--config", default="L8", choices=("L8", "L4", "S4"))
        ap.add_argument("--checkpoint", default=None, help="a .safetensors file or a Hugging Face repo id (default: checkpoints/ if present, else the released weights)")
        ap.add_argument("--out", required=True)
        ap.add_argument("--depth", action="store_true", help="also save the depth of every frame on arrival")
        ap.add_argument("--score-only", action="store_true")
        a = ap.parse_args()
        out = f"{a.out}/{a.config}"
        model = None
        for task in TASKS if a.task == "all" else (a.task,):
            seqs = sequences(a.data_root, task)
            if not a.score_only:
                if model is None:
                    from solv3r.model import Solv3R
                    model = Solv3R.from_pretrained(a.checkpoint)
                run(model, seqs, out, task, a.config, a.depth)
            score(out, task, seqs)


    if __name__ == "__main__":
        main()
