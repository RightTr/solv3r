"""Streaming in 8-frame chunks with 2-frame overlap and a fresh crop per chunk."""
from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import replace
import json
from functools import partial
from itertools import islice
from pathlib import Path
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terra3r.images import list_images, load_images
from terra3r.network import Terra3RNetwork
from terra3r.pose_graph import XYGraph
from terra3r.network.satellite_enc import TileMemory
from terra3r.network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from terra3r.network.sah import project_to_satellite, satellite_axes
from terra3r.satellite.initializer import InitialPosePrior, PriorAssistedInitializer, crop_sample, roll_pitch_from_up
from terra3r.satellite.geotiff import GeoTIFFCropManager
from train.terra3r_utils import predict


def load_inference_model(weights, config):
    config = dict(config)
    config.pop('sah_key_rope', None)  # Retired flag in saved checkpoint metadata.
    model = Terra3RNetwork(**config)
    state = dict(weights)
    if 'refiner.satellite_gates' in state:
        warnings.warn('Skipping removed Tile Local Attention weights. Predictions may differ from the old model.')
        state = {k: v for k, v in state.items() if not k.startswith(('refiner.satellite_frame.', 'refiner.satellite_gates'))}
    # Earlier checkpoints passed the satellite residual directly to the UAV solver.
    if not any(k.startswith('refiner.uav_proj.') for k in state):
        model.refiner.uav_proj = torch.nn.Identity()
    # Convert legacy checkpoints once at load time.
    if 'satellite_encoder.history_gate' in state:
        alpha = state.pop('satellite_encoder.history_gate').sigmoid()
        state['satellite_encoder.history_fusion.weight'] = torch.cat(((1 - alpha).diag(), alpha.diag()), dim=1)
        state['satellite_encoder.history_fusion.bias'] = torch.zeros_like(alpha)
    if 'satellite_encoder.history_fusion.weight' in state:
        # Old models learned both sides of [S0, H], including a non-identity S0 transform.
        del model.satellite_encoder.history_proj
        model.satellite_encoder.history_fusion = torch.nn.Linear(2 * model.embed_dim, model.embed_dim)
    model.load_state_dict(state, strict=True)
    return model


def chunk_indices(count):
    """Only complete chunks: 0–7, 6–13, 12–19, ..."""
    for start in range(0, count - 7, 6):
        yield list(range(start, start + 8))


def tile_cache_directory(root, manager, dop, checkpoint):
    """Namespace frozen features by DOP, encoder checkpoint and sampling grid."""
    if root is None:
        return None
    def identity(path):
        path = Path(path).resolve()
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns
    key = ('tiles-3x3-native-v3', identity(dop), identity(checkpoint), manager.tile_size, manager.patch_size,
           manager.output_gsd, manager.tile_angle)
    return Path(root) / hashlib.sha256(repr(key).encode()).hexdigest()


def predicted_prior(output, crop, index, previous, canonical_options=None):
    """Recover XY, camera-right heading and surface-relative height without GT."""
    canonical = canonicalize_geometry(output['world_points'], output['pose_enc'], **(canonical_options or {}))
    phi, gravity, x_axis, y_axis = satellite_axes(output['geo_state']['phi'])
    centers = canonical['cameras']
    xy = crop.pixels_to_global(project_to_satellite(centers, phi).cpu())
    if not torch.isfinite(xy).all():
        raise ValueError('non-finite predicted camera locations; recursive localization stopped')
    pose = pose_enc_to_extri_intri(output['pose_enc'].float())[0]
    roll, pitch = roll_pitch_from_up(gravity @ pose[index, :3, :3])
    right = pose[index, :3, 0]
    right_pixel = torch.stack((right @ x_axis, right @ y_axis)).double().cpu()
    right_world = crop.pixel_to_global[:2, :2] @ right_pixel
    heading = (float(torch.atan2(right_world[1], right_world[0]))
               if torch.isfinite(right_world).all() and right_world.norm() > 1e-8 else previous.heading)
    height = ((centers[index] - canonical['points'][index]) * gravity).sum(-1) * phi[5].exp() * crop.gsd
    valid = torch.isfinite(height) & (height > 1e-3)
    agl = float(height[valid].median()) if valid.any() else previous.agl
    return replace(previous, xy=xy[index].clone(), heading=heading, roll=roll, pitch=pitch, agl=agl), xy, canonical


def next_window_state(output, crop, prior, options):
    """Propagate the two overlap frames in world coordinates."""
    next_prior, xy, canonical = predicted_prior(output, crop, 6, prior, options)
    pixels = project_to_satellite(canonical['points'][-2:], output['geo_state']['phi'])
    return next_prior, crop.pixels_to_global(pixels), xy, canonical


class Terra3rStreaming:
    """Carry overlapping UAV states and fixed-grid satellite states across windows."""

    def __init__(self, model, manager, prior, *, calls=16,
                 canonical_options=None, infer=None,
                 initial_crop=None, bootstrap_calls=None, tile_history=True, tile_cache=None, initial_padding_m=None):
        self.model, self.manager, self.prior = model, manager, prior
        self.calls = calls
        self.bootstrap_calls = bootstrap_calls or calls
        self.initial_crop = initial_crop
        self.tile_memory = TileMemory(directory=tile_cache, history=tile_history)
        self.overlap_offset = None
        self.options = canonical_options or {}
        self.initializer = PriorAssistedInitializer(manager, initial_padding_m=initial_padding_m)
        self.infer = infer or partial(predict, overlap=2)
        self.graph = XYGraph() if getattr(model, 'confidence', None) is not None else None
        self.pending_ids = []
        self.raw_trajectory = {}
        self.trajectory = {} if self.graph else self.raw_trajectory
        self.windows = 0

    @torch.inference_mode()
    def process(self, images, frame_ids, *, features=None):
        frame_ids = list(frame_ids)
        candidate, prior = self.initial_crop, self.prior
        if self.windows:
            candidate = self.manager.crop_from_points(self.footprint, prior.heading, center_xy=prior.xy)
        elif candidate is None:
            candidate, prior = self.initializer.initialize(prior, images.shape[-2:])
        if candidate is None or not candidate.valid_mask.any():
            raise ValueError('chunk crop is entirely outside the DOP')
        sample = crop_sample(images, candidate, prior, self.model.patch_size)
        sample.update(overlap_offset=self.overlap_offset, uav_features=features)
        sample['tile_memory'] = self.tile_memory
        reused = [key for key in candidate.tile_ids if key in self.tile_memory.hidden]
        calls = self.calls if self.windows else self.bootstrap_calls
        output = self.infer(self.model, sample, calls)
        next_prior, self.footprint, xy, canonical = next_window_state(output, candidate, prior, self.options)
        self.overlap_offset = output.get('overlap_offset')
        errors = [(xy[i] - self.raw_trajectory[frame]).norm().item()
                  for i, frame in enumerate(frame_ids) if frame in self.raw_trajectory]
        self.raw_trajectory.update(zip(frame_ids, xy, strict=True))
        self.prior = next_prior
        self.overlap_ids = frame_ids[-2:]
        self.next_frame = frame_ids[6]
        self.windows += 1
        record = {'window': self.windows - 1, 'frame_ids': frame_ids, 'calls': calls,
                  'warm_start_ids': frame_ids[:2] if sample['overlap_offset'] is not None else [],
                  'prior_source': 'input_prior' if self.windows == 1 else 'prediction',
                  'prior': {'xy': prior.xy.tolist(), 'heading_rad': prior.heading, 'agl_m': prior.agl,
                            'roll_rad': prior.roll, 'pitch_rad': prior.pitch},
                  'crop_id': candidate.crop_id, 'crop_hw': list(candidate.hw),
                  'crop_gsd': candidate.gsd, 'pixel_to_global': candidate.pixel_to_global.tolist(),
                  'alignment_init': sample['alignment_init'].cpu().tolist(),
                  'phi': output['geo_state']['phi'].float().cpu().tolist(), 'camera_xy_m': xy.tolist(),
                  'overlap_error_m': errors,
                  'next_prior': {'frame_id': self.next_frame, 'xy': next_prior.xy.tolist(),
                                 'heading_rad': next_prior.heading, 'agl_m': next_prior.agl,
                                 'roll_rad': next_prior.roll, 'pitch_rad': next_prior.pitch}}
        if self.graph:
            state = output['geo_state']
            motion = state['uav_precision'].to(xy)
            anchor = state['satellite_precision'].to(xy)
            prefix, tail = self.graph.push(xy, motion, anchor)
            ids = self.pending_ids + frame_ids
            updated = torch.cat((prefix, tail))
            self.trajectory.update(zip(ids, updated, strict=True))
            self.pending_ids = frame_ids[:-2]
            record.update(graph_frame_ids=ids, graph_xy_m=updated.tolist(),
                          uav_precision=motion.tolist(), satellite_precision=anchor.item())
        record.update(tile_ids=candidate.tile_ids, inherited_tiles=reused, tile_slots=candidate.tile_slots,
                      encoded_tiles=self.tile_memory.encoded_last,
                      cached_tiles=len(self.tile_memory.features), tile_angle_rad=candidate.heading_rad)
        return {'record': record, 'output': output, 'canonical': canonical, 'crop': candidate}

    def sequence(self, images):
        """Read 8 frames initially, then 6 new frames for each subsequent chunk."""
        frames = iter(images)
        chunk = list(islice(frames, 8))
        start = 0
        while len(chunk) == 8:
            yield self.process(torch.stack(chunk), range(start, start + 8))
            chunk = chunk[-2:] + list(islice(frames, 6))
            start += 6


def window_tracks(records):
    """Reconstruct each trajectory as it appeared after updating the overlap."""
    positions = {}
    for record in records:
        positions.update(zip(record.get('graph_frame_ids', record['frame_ids']),
                             record.get('graph_xy_m', record['camera_xy_m']), strict=True))
        yield np.asarray(list(positions.values()))


def animate_stream(source, out):
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from eval.plot_utils import animate_tracks

    # Render a north-up preview without loading the full-resolution GeoTIFF.
    with WarpedVRT(source) as raster:
        scale = min(1., 1600 / max(raster.height, raster.width))
        shape = (3, max(1, round(raster.height * scale)), max(1, round(raster.width * scale)))
        image = raster.read((1, 2, 3), out_shape=shape, resampling=Resampling.bilinear)
        bounds = raster.bounds
    with (out / 'windows.jsonl').open() as log:
        animate_tracks(image.transpose(1, 2, 0), window_tracks(map(json.loads, log)), bounds,
                       out / 'trajectory.gif', label='Streaming')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True)
    parser.add_argument('--dop', required=True)
    parser.add_argument('--prior', required=True, help='JSON: xy, heading_rad, optional roll_rad/pitch_rad, agl, K, image_hw')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--animate', action='store_true', help='Save a trajectory GIF with one frame per window')
    parser.add_argument('--calls', type=int, default=16)
    parser.add_argument('--image-size', type=int, nargs=2, default=(252, 448))
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--crop-max-side', type=int, default=1036)
    parser.add_argument('--gsd', type=float)
    parser.add_argument('--tile-angle-deg', type=float, help='Fixed grid rotation in degrees for a tiled checkpoint')
    parser.add_argument('--tile-cache', type=Path, help='Persist frozen DINO features across runs')
    parser.add_argument('--no-tile-history', action='store_true', help='Reuse DINO only, without recurrent tile states')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    paths = list_images(args.images, stride=args.stride)
    indices = list(chunk_indices(len(paths)))
    unused = (len(paths) - 8) % 6
    if unused:
        print(f'Skipping {unused} trailing frames: each chunk requires 8 frames with overlap 2')
    data = json.loads(Path(args.prior).read_text())
    K = torch.tensor(data['K'], dtype=torch.float64)
    sy, sx = (new / old for new, old in zip(args.image_size, data['image_hw']))
    K[0] *= sx; K[1] *= sy
    K[0, 2] += (sx - 1) * .5; K[1, 2] += (sy - 1) * .5
    prior = InitialPosePrior(torch.tensor(data['xy'], dtype=torch.float64), float(data['heading_rad']),
                             float(data.get('roll_rad', 0.)), float(data.get('pitch_rad', 0.)), float(data['agl']), K)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint.get('args', {})
    model = load_inference_model(checkpoint['model'], config.get('model', {}))
    del checkpoint
    model = model.to(args.device).eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('output directory must be empty')
    (out / 'geometry').mkdir()
    grid = config.get('satellite_crop', {})
    angle = grid.get('tile_angle_deg', 0.) if args.tile_angle_deg is None else args.tile_angle_deg
    with GeoTIFFCropManager(args.dop, max_side=args.crop_max_side,
                            expansion_ratio=grid.get('crop_expansion_ratio', 1.3), padding_m=grid.get('crop_padding_m', 10.),
                            patch_size=model.patch_size, tile_size=model.satellite_encoder.tile_size,
                            tile_gsd=grid.get('tile_gsd', .2) if args.gsd is None else args.gsd,
                            tile_angle_deg=angle, tile_min_coverage=grid.get('tile_min_coverage', 0.)) as manager:
        runner = Terra3rStreaming(model, manager, prior,
                    initial_padding_m=grid.get('initial_padding_m'),
                    tile_history=not args.no_tile_history,
                    tile_cache=tile_cache_directory(args.tile_cache, manager, args.dop, args.checkpoint),
                    calls=args.calls, canonical_options=config.get('canonical_options', {}))
        pending = {}
        with (out / 'windows.jsonl').open('w') as log:
            for ids in indices:
                images = load_images([paths[i] for i in ids], tuple(args.image_size)).to(args.device)
                result = runner.process(images, ids)
                log.write(json.dumps(result['record'], allow_nan=False) + '\n'); log.flush()
                crop, canonical = result['crop'], result['canonical']
                phi, gravity, _, _ = satellite_axes(result['output']['geo_state']['phi'])
                pixels = project_to_satellite(canonical['points'], phi).cpu()
                xy = crop.pixels_to_global(pixels)
                z = (canonical['points'] * gravity).sum(-1).cpu().double() * float(phi[5].exp()) * crop.gsd
                # Z is relative to this window's first predicted camera, not absolute altitude.
                for i, frame in enumerate(ids):
                    pending[frame] = (xy[i], z[i], images[i].permute(1, 2, 0).cpu(), runner.windows - 1)
                # Write each cloud once its camera is final, including the last eight at EOF.
                cutoff = ids[0] if runner.graph else ids[6]
                for frame in list(pending):
                    if frame >= cutoff and ids != indices[-1]:
                        continue
                    cloud, height, rgb, window = pending.pop(frame)
                    shift = runner.trajectory[frame] - runner.raw_trajectory[frame]
                    np.savez_compressed(out / 'geometry' / f'{frame:08d}.npz',
                        xy_m=(cloud + shift).numpy(), z_relative_m=height.numpy(),
                        rgb=rgb.numpy(), window=window)
                print(f"chunk {runner.windows}: frames {ids[0]}–{ids[-1]}, crop={crop.crop_id}")
        with (out / 'trajectory.csv').open('w', newline='') as handle:
            writer = csv.writer(handle); writer.writerow(['frame_id', 'image', 'x_m', 'y_m'])
            for frame, xy in sorted(runner.trajectory.items()):
                writer.writerow([frame, Path(paths[frame]).name, *xy.tolist()])
        if args.animate and runner.windows:
            animate_stream(manager.source, out)


if __name__ == '__main__':
    main()
