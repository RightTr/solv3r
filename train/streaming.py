"""Clip-level streaming training and fixed-trajectory evaluation."""
import json
import math
from bisect import bisect_right
from collections import defaultdict
from random import Random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from dataloader import TerraDataset
from terra3r.streaming import WindowConfig, next_window_state
from terra3r.network.satellite_enc import TileMemory
from .terra3r_utils import WindowInference


class StreamClip:
    """Keep detached recurrent states between optimizer updates."""
    def __init__(self, window):
        self.window = window
        self.feature_tail = None
        self.memory = TileMemory(device='cuda')
        self.offset = None

    @torch.no_grad()
    def advance(self, current, canonical, z, x0, info):
        xy = current.xyz[:, :2]
        if self.overlap:
            info['overlap_change_m'] = float((xy[:self.overlap] - self.previous_xy).norm(dim=-1).mean())
        step = self.next_step
        if step < self.window.window_size:
            self.offset = z[step:] - x0[step:]
            self.prior, self.footprint = next_window_state(current, canonical, self.prior, step)
            self.previous_xy = xy[step:].clone()

    def windows(self, clip, dataset, seed):
        manager, crop, self.prior = dataset.initial_crop(clip, seed)
        count = len(clip['rgb'])
        for i, ids in enumerate(self.window.chunk_indices(count)):
            self.index = i
            self.overlap = len(self.offset) if i else 0
            self.next_step = self.window.window_step if ids[-1] + 1 < count else self.window.window_size
            if i:
                crop = manager.crop_from_points(self.footprint, self.prior.heading, center_xy=self.prior.xy)
            if crop is None:
                break
            frames = slice(ids[0], ids[-1] + 1)
            sample = {key: clip[key][frames] for key in ('rgb', 'absolute_poses', 'depth', 'K', 'frame_ids')}
            poses = sample['absolute_poses']
            sample['poses'] = (torch.linalg.inv(poses[:1]) @ poses).float()
            self.prior_error_m = float((self.prior.xy - poses[0, :2, 3]).norm())
            dataset.supervise_crop(sample, manager, crop, self.prior)
            sample.update(stream=self, tile_memory=self.memory, overlap_offset=self.offset)
            yield sample


def loader_options(args):
    options = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers:
        options.update(prefetch_factor=1, multiprocessing_context='spawn')
    return options


def window_dataset(args, paths, stride, frames=None, *, tile_gsd_range=None, stratified_xy=False):
    return TerraDataset(paths, frames=args.window['window_size'] if frames is None else frames, stride=stride, image_size=args.image_size,
                        crop_max_side=args.crop_max_side, crop_seed=args.seed,
                        stratified_xy=stratified_xy, tile_gsd_range=tile_gsd_range, **args.satellite_crop)


def validation_windows(args):
    paths = json.loads(Path(args.split).read_text())['val']
    dataset = window_dataset(args, paths, args.val_stride)
    indices = torch.linspace(0, len(dataset)-1, min(args.val_max_windows, len(dataset))).round().long()
    return DataLoader(Subset(dataset, indices.tolist()), batch_size=None, **loader_options(args))


class BalancedStarts:
    """Select clip starts by depression angle, then uniformly over occupied AGL bins."""
    def __init__(self, dataset, frames, pitch_edges, pitch_weights, height_edges):
        if (len(pitch_weights) != len(pitch_edges) + 1 or min(pitch_weights) < 0
                or pitch_edges != sorted(pitch_edges) or height_edges != sorted(height_edges)):
            raise ValueError('Invalid pose sampling bins')
        source = dataset.dataset
        bins = [defaultdict(list) for _ in pitch_weights]
        # The index selects the sequence; the fifth request field fixes its
        # actual start. All valid starts remain eligible, including off-stride ones.
        first_index = {}
        for i, (sequence, _) in enumerate(source.index):
            first_index.setdefault(sequence, i)
        for sequence, index in first_index.items():
            poses = source.load_poses(sequence)
            for start, n in source.frame_runs[sequence]:
                for fid in range(start, start + n - frames + 1):
                    pose = poses[fid][0]
                    pitch = math.degrees(math.asin(max(-1., min(1., -pose[2, 2]))))
                    height = pose[2, 3] - dataset.ground_z
                    angle_bin = bisect_right(pitch_edges, round(pitch, 5))
                    bins[angle_bin][bisect_right(height_edges, height)].append((index, fid))
        self.groups = [list(group.values()) for group in bins if group]
        self.weights = [w for w, group in zip(pitch_weights, bins) if group]
        if not sum(self.weights):
            raise ValueError('No eligible clip starts for pose sampling')

    def request(self, seed, frames, max_step):
        rng = Random(f'pose:{seed}')
        group = rng.choices(self.groups, weights=self.weights)[0]
        index, start = rng.choice(rng.choice(group))
        return index, frames, seed, max_step, start


def training_clips(args, start):
    paths = json.loads(Path(args.split).read_text())['train']
    streaming = start >= args.noise_steps
    windows = args.stream_windows if streaming else 1
    window = WindowConfig(**args.window)
    frames = window.frame_count(windows)
    dataset = window_dataset(args, paths, args.stride, frames,
                             tile_gsd_range=getattr(args, 'tile_gsd_range', None), stratified_xy=True)
    # Stage 2 shares the map and tile memory across windows on the host.
    source = dataset.dataset if streaming else dataset
    starts = BalancedStarts(dataset, frames, **args.pose_sampling)
    sampler = DistributedSampler(source, seed=args.seed)
    requests = []
    loader = DataLoader(source, sampler=requests, batch_size=None,
                        persistent_workers=args.num_workers > 0, **loader_options(args))
    clips_done = (start - args.noise_steps) // args.stream_windows if streaming else start
    epoch, skip = divmod(clips_done, len(sampler))
    while True:
        sampler.set_epoch(epoch)
        epoch_seed = args.seed + epoch * len(dataset)
        indices = list(sampler)[skip:]
        requests[:] = [starts.request(epoch_seed + i, frames, args.max_frame_step) for i in indices]
        if streaming:
            for i, clip in zip(indices, loader):
                yield from StreamClip(window).windows(clip, dataset, epoch_seed + i)
        else:
            yield from loader
        epoch += 1
        skip = 0


def _seam_rmse(error, window):
    # Newer windows replace all shared frames.
    jumps = error.diff(dim=0)[window.window_step - 1:-window.overlap:window.window_step]
    return float(jumps.square().sum(-1).mean().sqrt()) if len(jumps) else None


@torch.inference_mode()
def validate_stream(model, args, step, output, write_log):
    paths = {}
    for path in json.loads(Path(args.split).read_text())['val']:
        paths.setdefault(Path(path).parent.name, path)
    window = WindowConfig(**args.window)
    lengths = args.stream_val_windows
    longest = window.frame_count(max(lengths.values()))
    dataset = window_dataset(args, list(paths.values()), stride=longest, frames=longest)
    rows = []
    for i, (scene, indices) in enumerate(dataset.dataset.indices_by_scene.items()):
        index = indices[0]
        sample = dataset.dataset[index, window.window_size]
        manager, crop, prior = dataset.initial_crop(sample, args.seed + i)
        sequence, frame_ids = dataset.dataset.index[index]
        count = lengths.get(scene, lengths['default'])
        ids = frame_ids[:window.frame_count(count)]
        poses = dataset.dataset.load_poses(sequence)
        truth = torch.stack([torch.as_tensor(poses[k][0][:3, 3]) for k in ids])
        initial_error = float((prior.xy - truth[0, :2]).norm())
        changes, windows = [], []
        runner = WindowInference(model, args.solver_calls, args.canonical_options, window)
        images = sample['rgb']
        for j, group in enumerate(window.chunk_indices(len(ids))):
            if j:
                crop = manager.crop_from_points(footprint, prior.heading, center_xy=prior.xy)
                if crop is None or not crop.valid_mask.any():
                    break
                fresh = [ids[k] for k in group[window.overlap:]]
                images = torch.cat((images[window.window_step:], dataset.dataset.load_images(sequence, fresh)))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                batch, pred, canonical, current = runner.infer_window(images.cuda(), crop, prior)
                prior, footprint = next_window_state(current, canonical, prior, window.window_step)
                xyz = current.xyz.cpu()
            if windows:
                shared = windows[-1][window.window_step:]
                changes.extend((xyz[:window.overlap, :2] - shared[:, :2]).norm(dim=-1).tolist())
                # Carry the first shared camera's height across window-local Z origins.
                xyz[:, 2] += shared[0, 2]
            windows.append(xyz)
            del batch, pred, canonical, current
        xyz = torch.cat([w[:window.window_step] for w in windows[:-1]] + [windows[-1]])
        track = xyz[:, :2]
        target = truth[:len(track), :2]
        error = track - target
        row = dict(scene=scene, windows=len(windows), requested=count, frames=len(track),
                   prior_m=initial_error, xy_m=float(error.norm(dim=-1).mean()),
                   end_m=float(error[-1].norm()), overlap_m=sum(changes)/len(changes) if changes else None,
                   seam_rmse_m=_seam_rmse(error, window))
        gt_z = truth[:len(track), 2]
        dz = (xyz[:, 2] - xyz[0, 2]) - (gt_z - gt_z[0])
        row.update(relative_z_mae_m=float(dz.abs().mean()),
                   relative_z_rmse_m=float(dz.square().mean().sqrt()))
        print('stream_val', step, row, flush=True)
        row.update(trajectory_xy=track.tolist(), truth_xy=target.tolist())
        row['trajectory_xyz'] = xyz.tolist()
        rows.append(row)
    dataset.dataset.close()
    report = dict(step=step, sequences=rows)
    directory = output / 'stream_val'
    directory.mkdir(exist_ok=True)
    (directory / f'step_{step:06d}.json').write_text(json.dumps(report))
    complete = all(r['windows'] == r['requested'] for r in rows)
    keys = ('xy_m', 'relative_z_mae_m', 'relative_z_rmse_m', 'seam_rmse_m', 'overlap_m')
    metrics = {key: sum(r[key] for r in rows) / len(rows) for key in keys
               if all(r.get(key) is not None for r in rows)}
    write_log(dict(split='stream_validation', step=step, complete=complete, **metrics))
    return metrics['xy_m'] if complete else None
