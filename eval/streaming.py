"""Eight-frame streaming with one or six new frames per update."""
from __future__ import annotations

import argparse
import csv
import hashlib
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
from terra3r.streaming import WINDOW_SIZE, chunk_indices, frame_history, next_window_state, window_features, window_step
from terra3r.pose_graph import CONF_KEYS, Sim3Graph, observe
from terra3r.network.satellite_enc import TileMemory
from terra3r.network.cameras import canonicalize_geometry
from terra3r.satellite.initializer import InitialPosePrior, PriorAssistedInitializer, crop_sample
from terra3r.satellite.geotiff import GeoTIFFCropManager
from train.terra3r_utils import predict


def load_inference_model(weights, config):
    config = dict(config)
    config.pop('sah_iterations', None)  # Legacy checkpoints now use a single readout.
    # Before camera-local scales were introduced, all heads predicted the first view's unit.
    config.setdefault('camera_canonical', False)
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


class CropOutsideMap(ValueError):
    """The predicted footprint has left the available satellite imagery."""


class Terra3rStreaming:
    """Carry overlapping UAV states and fixed-grid satellite states across windows."""

    def __init__(self, model, manager, prior, *, calls=16,
                 canonical_options=None, infer=None, pose_graph=None,
                 initial_crop=None, bootstrap_calls=None, tile_history=True, tile_cache=None, initial_padding_m=None):
        self.model, self.manager, self.prior = model, manager, prior
        self.calls = calls
        self.bootstrap_calls = bootstrap_calls or calls
        self.initial_crop = initial_crop
        self.tile_memory = TileMemory(directory=tile_cache, history=tile_history)
        self.overlap_offset = None
        self.options = canonical_options or {}
        self.initializer = PriorAssistedInitializer(manager, initial_padding_m=initial_padding_m)
        self.per_camera = model.frame_alignment
        self.step = window_step(self.per_camera)
        self.overlap = WINDOW_SIZE - self.step
        self.infer = infer or partial(predict, overlap=self.overlap)
        if pose_graph is None:
            pose_graph = model.pose_graph
        if pose_graph and model.confidence is None:
            raise ValueError('Use a checkpoint trained with pose_graph=true or pass --no-pose-graph')
        self.graph = Sim3Graph(self.per_camera) if pose_graph else None
        self.feature_tail = None
        self.pending_ids = []
        self.raw_trajectory = {}
        self.xyz = {}
        self.windows = 0

    @property
    def trajectory(self):
        """Expose the current XY track without maintaining a second optimized track."""
        return {frame: point[:2] for frame, point in self.xyz.items()}

    @torch.inference_mode()
    def process(self, images, frame_ids, *, features=None):
        frame_ids = list(frame_ids)
        k = self.overlap
        if self.per_camera:
            if len(frame_ids) != WINDOW_SIZE or len(images) != WINDOW_SIZE or (self.windows and frame_ids[:k] != self.overlap_ids):
                raise ValueError('Expected eight frames with seven shared frame IDs')
            if features is None:
                features = window_features(self.model, images, self.feature_tail)
        candidate, prior = self.initial_crop, self.prior
        if self.windows:
            candidate = self.manager.crop_from_points(self.footprint, prior.heading, center_xy=prior.xy)
        elif candidate is None:
            candidate, prior = self.initializer.initialize(prior, images.shape[-2:])
        if candidate is None or not candidate.valid_mask.any():
            raise CropOutsideMap('chunk crop is entirely outside the DOP')
        sample = crop_sample(images, candidate, prior, self.model.patch_size)
        sample.update(overlap_offset=self.overlap_offset, uav_features=features, tile_memory=self.tile_memory)
        if self.per_camera and self.windows:
            sample['frame_history'] = frame_history(self.current, self.views, candidate)
        reused = [key for key in candidate.tile_ids if key in self.tile_memory.hidden]
        calls = self.calls if self.windows else self.bootstrap_calls
        output = self.infer(self.model, sample, calls)
        canonical = canonicalize_geometry(output['world_points'], output['pose_enc'], **self.options)
        raw = observe(output, candidate, canonical, graph=self.graph is not None)
        xy = raw.xyz[:, :2].cpu()
        previous, current = self.graph.push(raw) if self.graph else (None, raw)
        next_prior, self.footprint = next_window_state(current, canonical, prior, self.step)
        if self.per_camera:
            self.current, self.views = current, output['geo_state']['views']
            self.feature_tail = features[-k:].clone()
        ids = self.pending_ids + frame_ids

        def joined(field):
            values = field(current)
            return torch.cat((field(previous)[:-k], values)) if previous else values

        updated = joined(lambda node: node.xyz).cpu()
        self.xyz.update(zip(ids, updated, strict=True))
        self.overlap_offset = output.get('overlap_offset')
        errors = [(xy[i] - self.raw_trajectory[frame]).norm().item()
                  for i, frame in enumerate(frame_ids) if frame in self.raw_trajectory]
        self.raw_trajectory.update(zip(frame_ids, xy, strict=True))
        self.prior = next_prior
        self.overlap_ids = frame_ids[-k:]
        self.windows += 1
        state = output['geo_state']
        record = {'window': self.windows - 1, 'frame_ids': frame_ids, 'calls': calls,
                  'warm_start_ids': frame_ids[:k] if sample['overlap_offset'] is not None else [],
                  'prior_source': 'input_prior' if self.windows == 1 else 'prediction',
                  'prior': {'xy': prior.xy.tolist(), 'heading_rad': prior.heading, 'agl_m': prior.agl,
                            'roll_rad': prior.roll, 'pitch_rad': prior.pitch},
                  'crop_id': candidate.crop_id, 'crop_hw': list(candidate.hw),
                  'crop_gsd': candidate.gsd, 'pixel_to_global': candidate.pixel_to_global.tolist(),
                  'alignment_init': sample['alignment_init'].cpu().tolist(),
                  'phi': state['phi'].tolist(), 'camera_xy_m': xy.tolist(),
                  'overlap_error_m': errors,
                  'next_prior': {'frame_id': frame_ids[self.step], 'xy': next_prior.xy.tolist(),
                                 'heading_rad': next_prior.heading, 'agl_m': next_prior.agl,
                                 'roll_rad': next_prior.roll, 'pitch_rad': next_prior.pitch}}
        if self.per_camera:
            record.update(frame_phi=state['frame_phi'].tolist(), frame_priors=state['frame_priors'].tolist())
        if self.graph:
            self.pending_ids = frame_ids[:-k]
            rotations = joined(lambda node: node.rotations)
            scales = joined(lambda node: node.log_camera_range if self.model.camera_canonical
                            else node.log_scale.expand(len(node.centers)))
            record.update(graph_frame_ids=ids, graph_xy_m=updated[:, :2].tolist(), graph_xyz_m=updated.tolist(),
                          graph_z_reference='first_camera', graph_rotations=rotations.tolist(),
                          graph_scales_m=scales.exp().tolist(),
                          graph_scale_basis='camera' if self.model.camera_canonical else 'window')
            if self.per_camera:
                record.update({f'frame_{key}': raw.conf[:, i].tolist() for i, key in enumerate(CONF_KEYS)})
            else:
                # Diagnostics only. The graph receives the four pooled values below.
                record.update(frame_gravity_conf=state['frame_gravity_conf'].tolist(),
                              frame_scale_conf=state['frame_scale_conf'].tolist())
            record.update({key: float(state[key].mean()) for key in CONF_KEYS})
        record.update(tile_ids=candidate.tile_ids, inherited_tiles=reused, tile_slots=candidate.tile_slots,
                      encoded_tiles=self.tile_memory.encoded_last,
                      cached_tiles=len(self.tile_memory.features), tile_angle_rad=candidate.heading_rad)
        return {'record': record, 'previous': previous, 'current': current, 'output': output, 'canonical': canonical, 'crop': candidate}

    def sequence(self, images):
        """Bootstrap once, then consume only new frames."""
        frames = iter(images)
        chunk = list(islice(frames, WINDOW_SIZE))
        start = 0
        while len(chunk) == WINDOW_SIZE:
            yield self.process(torch.stack(chunk), range(start, start + WINDOW_SIZE))
            chunk = chunk[self.step:] + list(islice(frames, self.step))
            start += self.step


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
    parser.add_argument('--pose-graph', action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    paths = list_images(args.images, stride=args.stride)
    data = json.loads(Path(args.prior).read_text())
    K = torch.tensor(data['K'], dtype=torch.float64)
    sy, sx = (new / old for new, old in zip(args.image_size, data['image_hw']))
    K[0] *= sx; K[1] *= sy
    K[0, 2] += (sx - 1) * .5; K[1, 2] += (sy - 1) * .5
    prior = InitialPosePrior(torch.tensor(data['xy'], dtype=torch.float64), float(data['heading_rad']),
                             float(data.get('roll_rad', 0.)), float(data.get('pitch_rad', 0.)),
                             float(data['agl']), K)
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
        runner = Terra3rStreaming(model, manager, prior, pose_graph=args.pose_graph,
                    initial_padding_m=grid.get('initial_padding_m'),
                    tile_history=not args.no_tile_history,
                    tile_cache=tile_cache_directory(args.tile_cache, manager, args.dop, args.checkpoint),
                    calls=args.calls, canonical_options=config.get('canonical_options', {}))
        indices = list(chunk_indices(len(paths), runner.step))
        if not indices:
            raise ValueError('At least eight frames are needed for bootstrap')
        unused = len(paths) - indices[-1][-1] - 1
        if unused:
            print(f'Skipping {unused} trailing frames outside complete windows')
        pending = {}
        with (out / 'windows.jsonl').open('w') as log:
            for ids in indices:
                fresh = ids[-runner.step:] if runner.windows else ids
                batch = load_images([paths[i] for i in fresh], tuple(args.image_size)).to(args.device)
                images = torch.cat((images[runner.step:], batch)) if runner.windows else batch
                result = runner.process(images, ids)
                log.write(json.dumps(result['record'], allow_nan=False) + '\n'); log.flush()
                crop, canonical = result['crop'], result['canonical']
                for i, frame in enumerate(ids):
                    pending[frame] = (canonical['points'][i], images[i].permute(1, 2, 0).cpu(), runner.windows - 1, i)
                # Write each cloud once its camera is final, including the last eight at EOF.
                cutoff = ids[0] if runner.graph else ids[runner.step]
                for frame in list(pending):
                    if frame >= cutoff and ids != indices[-1]:
                        continue
                    cloud, rgb, window, index = pending.pop(frame)
                    node = result['current'] if window == runner.windows - 1 else result['previous']
                    world = node.transform(cloud, index).cpu()
                    np.savez_compressed(out / 'geometry' / f'{frame:08d}.npz',
                        xy_m=world[..., :2].numpy(),
                        **({'z_from_start_m': world[..., 2].numpy()} if runner.graph else {}),
                        z_relative_m=(world[..., 2] - float(node.translation[0, 2])).numpy(),
                        rgb=rgb.numpy(), window=window)
                print(f"chunk {runner.windows}: frames {ids[0]}–{ids[-1]}, crop={crop.crop_id}")
        with (out / 'trajectory.csv').open('w', newline='') as handle:
            writer = csv.writer(handle); writer.writerow(['frame_id', 'image', 'x_m', 'y_m', 'z_from_start_m' if runner.graph else 'z_relative_m'])
            for frame, xyz in sorted(runner.xyz.items()):
                writer.writerow([frame, Path(paths[frame]).name, *xyz.tolist()])
        if args.animate and runner.windows:
            animate_stream(manager.source, out)


if __name__ == '__main__':
    main()
