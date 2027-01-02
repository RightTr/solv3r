"""Streaming inference with configurable overlapping windows."""
from __future__ import annotations

import argparse
from collections import deque
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terra3r.images import list_images, load_images
from terra3r.network import Terra3RNetwork
from terra3r.streaming import WindowConfig, next_window_state
from terra3r.frame_graph import FrameGraph, FrameWindow
from terra3r.pose_graph import Sim3Graph
from terra3r.satellite.initializer import InitialPosePrior, PriorAssistedInitializer
from terra3r.satellite.geotiff import GeoTIFFCropManager
from train.terra3r_utils import WindowInference


def load_inference_model(weights, config):
    config = dict(config)
    weights = weights.copy()
    # Old V32 snapshots stored architecture switches alongside shape parameters.
    for key in ('overlap', 'absolute_alignment', 'decoupled_alignment', 'split_scale_agl', 'use_up_aux'):
        config.pop(key, None)
    model = Terra3RNetwork(**config)
    if 'alignment_head.prior_read.attn.qkv.weight' in weights:
        model.alignment_head.enable_prior()
    if 'alignment_head.xy_gates' in weights:
        model.alignment_head.enable_view_xy(model.refiner)
        if weights['alignment_head.xy_head.3.weight'].shape[0] == 3:
            model.alignment_head.enable_joint_xy_yaw()
            if 'alignment_head.xy_match_read.attn.qkv.weight' in weights:
                model.alignment_head.enable_fused_read()
    if 'alignment_head.registration.queries' in weights:
        model.alignment_head.enable_registration()
    if 'alignment_head.xy_view_skip' in weights:
        model.alignment_head.enable_response_xy()
    from train.terra3r_utils import _migrate_alignment
    _migrate_alignment(model, {'model': weights})
    model.load_state_dict(weights)
    return model


def inference_window(config, path=None):
    if path is None and 'window' in config:
        return WindowConfig(**config['window'])
    path = path or Path(__file__).resolve().parents[1] / 'train/config/tiles.json'
    return WindowConfig(**json.loads(path.read_text())['window'])


def load_validation(args, split_root=Path('.')):
    """Load the experiment, validation windows and checkpoint for rendering."""
    from dataloader import TerraDataset

    exp = Path(args.experiment)
    resolved = json.loads((exp / 'resolved_config.json').read_text())
    cfg = resolved['args']
    split = split_root / (getattr(args, 'split', None) or cfg['split'])
    paths = json.loads(split.read_text())['val']
    args.window = inference_window(cfg)
    if getattr(args, 'frames', None) is None:
        args.frames = args.window.window_size
    if args.frames < args.window.window_size:
        raise ValueError(f'Each sample requires at least {args.window.window_size} frames')
    dataset = TerraDataset(paths, frames=args.frames, stride=cfg['val_stride'],
                           image_size=tuple(cfg['image_size']), crop_max_side=cfg['crop_max_side'],
                           crop_seed=cfg['seed'], **cfg.get('satellite_crop', resolved.get('satellite_crop', {})))
    state = torch.load(args.checkpoint or exp / 'latest.pt', map_location='cpu', weights_only=False, mmap=True)
    model = load_inference_model(state['model'], resolved.get('model', {}))
    return model.to(args.device).eval(), dataset, resolved, int(state.get('step', 0))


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


class Terra3rStreaming(WindowInference):
    """Carry overlapping UAV states and fixed-grid satellite states across windows."""

    def __init__(self, model, manager, prior, *, window, calls=16,
                 canonical_options=None, infer=None,
                 initial_crop=None, tile_cache=None, initial_padding_m=None, graph_windows=None, depth_ratio_edges=False):
        super().__init__(model, calls, canonical_options, window, infer, tile_cache)
        self.manager, self.prior, self.initial_crop = manager, prior, initial_crop
        self.initializer = PriorAssistedInitializer(manager, initial_padding_m=initial_padding_m)
        self.per_frame = graph_windows is None and not depth_ratio_edges
        self.graph = FrameGraph(window) if self.per_frame else Sim3Graph(window, graph_windows or 5)
        self.depth_ratio_edges = depth_ratio_edges
        self.tail_depth = None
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
        k = self.window.overlap
        if len(frame_ids) != self.window.window_size or len(images) != self.window.window_size or (self.windows and frame_ids[:k] != self.overlap_ids):
            raise ValueError(f'Expected {self.window.window_size} frames with {k} shared frame IDs')
        candidate, prior = self.initial_crop, self.prior
        if self.windows:
            candidate = self.manager.crop_from_points(self.footprint, prior.heading, center_xy=prior.xy)
        elif candidate is None:
            candidate, prior = self.initializer.initialize(prior, images.shape[-2:])
        if candidate is None or not candidate.valid_mask.any():
            raise CropOutsideMap('chunk crop is entirely outside the DOP')
        reused = [key for key in candidate.tile_ids if key in self.tile_memory.hidden]
        sample, output, canonical, raw = self.infer_window(images, candidate, prior, features)
        xy = raw.xyz[:, :2].cpu()
        ratio = None
        if self.depth_ratio_edges:
            # Use the same grid and alternating shared frames as overlap_edges.B.
            depth = output['depth'][:, ::8, ::8].float() / canonical['scale']
            if self.tail_depth is not None:
                current_depth = depth[:k:2]
                ratios = self.tail_depth / current_depth
                valid = torch.isfinite(ratios) & (ratios > 0)
                if valid.any():
                    ratio = ratios[valid].double().median()
            self.tail_depth = depth[-k::2].clone()
        if self.per_frame:
            previous, current = self.graph.push(FrameWindow.from_chunk(raw, canonical['points']))
        else:
            previous, current = self.graph.push(raw, depth_ratio=ratio)
        next_prior, self.footprint = next_window_state(current, canonical, prior, self.window.window_step)
        prefix = (len(self.graph.solved) - 1) * self.window.window_step
        ids = self.pending_ids[len(self.pending_ids) - prefix:] + frame_ids
        self.pending_ids = ids[:-k]
        updated = self.graph.track(lambda node: node.xyz).cpu()
        self.xyz.update(zip(ids, updated, strict=True))
        errors = [(xy[i] - self.raw_trajectory[frame]).norm().item()
                  for i, frame in enumerate(frame_ids) if frame in self.raw_trajectory]
        self.raw_trajectory.update(zip(frame_ids, xy, strict=True))
        self.prior = next_prior
        self.overlap_ids = frame_ids[-k:]
        self.windows += 1
        state = output['geo_state']
        def pose_fields(p):
            return dict(xy=p.xy.tolist(), heading_rad=p.heading, agl_m=p.agl, roll_rad=p.roll, pitch_rad=p.pitch)

        record = {'window': self.windows - 1, 'overlap': k, 'frame_ids': frame_ids, 'calls': self.calls,
                  'warm_start_ids': frame_ids[:k] if sample['overlap_offset'] is not None else [],
                  'prior_source': 'input_prior' if self.windows == 1 else 'prediction',
                  'prior': pose_fields(prior),
                  'refined_agl_m': None if raw.agl_m is None else float(raw.agl_m),
                  'crop_id': candidate.crop_id, 'crop_hw': list(candidate.hw),
                  'crop_gsd': candidate.gsd, 'pixel_to_global': candidate.pixel_to_global.tolist(),
                  'alignment_init': sample['alignment_init'].cpu().tolist(),
                  'phi': state['phi'].tolist(), 'camera_xy_m': xy.tolist(),
                  'overlap_error_m': errors, 'depth_ratio': None if ratio is None else float(ratio),
                  'next_prior': dict(frame_id=frame_ids[self.window.window_step], **pose_fields(next_prior))}
        rotations = self.graph.track(lambda node: node.rotations)
        scales = self.graph.track(lambda node: node.log_scale.expand(len(node.centers)))
        record.update(graph_edge_source=self.graph.edge_source,
                      graph_frame_ids=ids, graph_xy_m=updated[:, :2].tolist(), graph_xyz_m=updated.tolist(),
                      graph_z_reference='first_camera', graph_rotations=rotations.tolist(),
                      graph_scales_m=scales.exp().tolist(),
                      graph_scale_basis='frame' if self.per_frame else 'window')
        record.update(tile_ids=candidate.tile_ids, inherited_tiles=reused, tile_slots=candidate.tile_slots,
                      encoded_tiles=self.tile_memory.encoded_last,
                      cached_tiles=len(self.tile_memory.features), tile_angle_rad=candidate.heading_rad)
        return {'record': record, 'previous': previous, 'current': current, 'output': output, 'canonical': canonical, 'crop': candidate}

    def sequence(self, images):
        """Bootstrap once, then consume only new frames."""
        frames = iter(images)
        chunk = list(islice(frames, self.window.window_size))
        start = 0
        while len(chunk) == self.window.window_size:
            yield self.process(torch.stack(chunk), range(start, start + self.window.window_size))
            chunk = chunk[self.window.window_step:] + list(islice(frames, self.window.window_step))
            start += self.window.window_step


def window_tracks(records):
    """Reconstruct each trajectory as it appeared after updating the overlap."""
    positions = {}
    for record in records:
        positions.update(zip(record['graph_frame_ids'], record['graph_xy_m'], strict=True))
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
    from terra3r.viewer.pack import depth_edges

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True)
    parser.add_argument('--dop', required=True)
    parser.add_argument('--prior', required=True, help='JSON: xy, heading_rad, optional roll_rad/pitch_rad, agl, K, image_hw')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', type=Path, help='Override the checkpoint window settings from JSON')
    parser.add_argument('--out', required=True)
    parser.add_argument('--visualize', action='store_true', help='Export raw/fused PLY, HTML and DOP projection')
    parser.add_argument('--animate', action='store_true', help='Save a trajectory GIF with one frame per window')
    parser.add_argument('--calls', type=int, default=16)
    parser.add_argument('--image-size', type=int, nargs=2, default=(252, 448))
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--crop-max-side', type=int, default=1036)
    parser.add_argument('--gsd', type=float)
    parser.add_argument('--tile-angle-deg', type=float, help='Fixed grid rotation in degrees for a tiled checkpoint')
    parser.add_argument('--tile-cache', type=Path, help='Persist frozen DINO features across runs')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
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
    layout = inference_window(config, args.config)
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
        runner = Terra3rStreaming(model, manager, prior, window=layout,
                    initial_padding_m=grid.get('initial_padding_m'),
                    tile_cache=tile_cache_directory(args.tile_cache, manager, args.dop, args.checkpoint),
                    calls=args.calls, canonical_options=config.get('canonical_options', {}),
                    graph_windows=None)
        indices = list(layout.chunk_indices(len(paths)))
        if not indices:
            raise ValueError(f'At least {layout.window_size} frames are needed for bootstrap')
        unused = len(paths) - indices[-1][-1] - 1
        if unused:
            print(f'Skipping {unused} trailing frames outside complete windows')
        pending = deque()
        with (out / 'windows.jsonl').open('w') as log:
            for ids in indices:
                fresh = ids[-layout.window_step:] if runner.windows else ids
                batch = load_images([paths[i] for i in fresh], tuple(args.image_size)).to(args.device)
                images = torch.cat((images[layout.window_step:], batch)) if runner.windows else batch
                result = runner.process(images, ids)
                log.write(json.dumps(result['record'], allow_nan=False) + '\n'); log.flush()
                crop, canonical = result['crop'], result['canonical']
                # Same ownership as Sim3Graph.track. Future windows own the shared suffix.
                last = ids == indices[-1]
                owned = ids if last else ids[:layout.window_step]
                edges = depth_edges(result['output']['depth'][:len(owned), ..., 0].float()).cpu()
                points = canonical['points'][:len(owned)].clone()
                rgb = images[:len(owned)].movedim(1, -1).cpu()
                pending.append((runner.windows - 1, owned, points, rgb, edges))
                # The oldest node has its final pose once the fixed-lag graph fills.
                ready = len(pending) if last else int(len(pending) == runner.graph.windows)
                for node in runner.graph.solved[:ready]:
                    window, frames, points, rgb, edges = pending.popleft()
                    world = node.transform(points).cpu().numpy()
                    z0 = float(node.translation[0, 2])
                    for frame, xyz, color, edge in zip(frames, world, rgb, edges, strict=True):
                        np.savez_compressed(out / 'geometry' / f'{frame:08d}.npz',
                            xy_m=xyz[..., :2], z_from_start_m=xyz[..., 2], z_relative_m=xyz[..., 2] - z0,
                            rgb=color.numpy(), depth_edge=edge.numpy(), window=window)
                print(f"chunk {runner.windows}: frames {ids[0]}–{ids[-1]}, crop={crop.crop_id}")
        with (out / 'trajectory.csv').open('w', newline='') as handle:
            writer = csv.writer(handle); writer.writerow(['frame_id', 'image', 'x_m', 'y_m', 'z_from_start_m'])
            for frame, xyz in sorted(runner.xyz.items()):
                writer.writerow([frame, Path(paths[frame]).name, *xyz.tolist()])
        if args.visualize:
            from eval.visualize_stream import export_stream
            export_stream(out, args.dop)
        if args.animate and runner.windows:
            animate_stream(manager.source, out)


if __name__ == '__main__':
    main()
