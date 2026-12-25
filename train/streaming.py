"""Clip-level streaming training and fixed-trajectory evaluation."""
import json
from pathlib import Path
from random import Random

import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from dataloader import TerraDataset
from eval.streaming import CropOutsideMap, Terra3rStreaming
from terra3r.streaming import WINDOW_SIZE, chunk_indices, next_window_state, window_step
from terra3r.network.satellite_enc import TileMemory
from terra3r.pose_graph import Sim3Graph


class StreamClip:
    """Carry detached network states and a differentiable graph through one clip."""
    def __init__(self, manager, crop, prior, overlap, windows):
        self.manager, self.crop, self.prior = manager, crop, prior
        self.step = window_step(overlap)
        self.overlap = overlap
        self.graph = Sim3Graph(overlap, windows)
        self.feature_tail = None
        self.memory = TileMemory(device='cuda')
        self.offset = None
        self.index = 0

    @torch.no_grad()
    def advance(self, current, canonical, offset, info):
        self.offset = offset
        self.prior, self.footprint = next_window_state(current, canonical, self.prior, self.step)
        xy = current.xyz[:, :2]
        if self.index:
            info['overlap_change_m'] = float((xy[:self.overlap] - self.previous_xy).norm(dim=-1).mean())
        self.previous_xy = xy[self.step:].clone()
        self.index += 1

    def windows(self, clip):
        for ids in chunk_indices(len(clip['rgb']), self.step):
            if self.index:
                self.crop = self.manager.crop_from_points(self.footprint, self.prior.heading, center_xy=self.prior.xy)
                if self.crop is None:
                    break
            frames = slice(ids[0], ids[-1] + 1)
            sample = {key: clip[key][frames] for key in ('rgb', 'absolute_poses', 'depth', 'K')}
            poses = sample['absolute_poses']
            sample['poses'] = (torch.linalg.inv(poses[:1]) @ poses).float()
            TerraDataset.supervise_crop(sample, self.manager, self.crop, self.prior)
            sample.update(stream=self, tile_memory=self.memory, overlap_offset=self.offset)
            yield sample


def loader_options(args):
    options = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers:
        options.update(prefetch_factor=1, multiprocessing_context='spawn')
    return options


def window_dataset(args, paths, stride, frames=WINDOW_SIZE):
    return TerraDataset(paths, frames=frames, stride=stride, image_size=args.image_size,
                        crop_max_side=args.crop_max_side, crop_seed=args.seed, **args.satellite_crop)


def validation_windows(args):
    paths = json.loads(Path(args.split).read_text())['val']
    dataset = window_dataset(args, paths, args.val_stride)
    indices = torch.linspace(0, len(dataset)-1, min(args.val_max_windows, len(dataset))).round().long()
    return DataLoader(Subset(dataset, indices.tolist()), batch_size=None, **loader_options(args))


def training_clips(args, start):
    paths = json.loads(Path(args.split).read_text())['train']
    streaming = start >= args.noise_steps
    lengths = {k: WINDOW_SIZE + window_step(k) * (args.stream_windows - 1) for k in args.stream_overlaps}
    dataset = window_dataset(args, paths, args.stride, max(lengths.values()) if streaming else WINDOW_SIZE)
    # Stage 1 workers build independent crops. Stage 2 crops follow predictions on the host.
    source = dataset.dataset if streaming else dataset
    sampler = DistributedSampler(source, seed=args.seed)
    requests = []
    loader = DataLoader(source, sampler=requests, batch_size=None,
                        persistent_workers=args.num_workers > 0, **loader_options(args))
    epoch, skip = divmod(start - args.noise_steps if streaming else start, len(sampler))
    while True:
        sampler.set_epoch(epoch)
        indices = list(sampler)[skip:]
        if streaming:
            epoch_seed = args.seed + epoch * len(dataset)
            overlaps = [Random(epoch_seed + i).choice(args.stream_overlaps) for i in indices]
            requests[:] = [(i, lengths[k]) for i, k in zip(indices, overlaps)]
            for i, overlap, clip in zip(indices, overlaps, loader):
                manager, crop, prior = dataset.initial_crop(clip, epoch_seed + i)
                if crop is not None:
                    yield dict(stream=StreamClip(manager, crop, prior, overlap, args.stream_windows), clip=clip)
        else:
            requests[:] = [(i, WINDOW_SIZE, epoch) for i in indices]
            yield from loader
        epoch += 1
        skip = 0


def _seam_rmse(error, stride):
    # Newer windows replace all shared frames.
    jumps = error.diff(dim=0)[stride - 1:-(WINDOW_SIZE - stride):stride]
    return float(jumps.square().sum(-1).mean().sqrt()) if len(jumps) else None


@torch.inference_mode()
def validate_stream(model, args, step, output, write_log):
    paths = {}
    for path in json.loads(Path(args.split).read_text())['val']:
        paths.setdefault(Path(path).parent.name, path)
    lengths = args.stream_val_windows
    stride = window_step(model.overlap)
    longest = WINDOW_SIZE + stride * (max(lengths.values()) - 1)
    dataset = window_dataset(args, list(paths.values()), stride=longest, frames=longest)
    rows = []
    for i, (scene, indices) in enumerate(dataset.dataset.indices_by_scene.items()):
        index = indices[0]
        sample = dataset.dataset[index, WINDOW_SIZE]
        manager, crop, prior = dataset.initial_crop(sample, args.seed + i)
        sequence, frame_ids = dataset.dataset.index[index]
        count = lengths.get(scene, lengths['default'])
        ids = frame_ids[:WINDOW_SIZE + stride * (count - 1)]
        poses = dataset.dataset.load_poses(sequence)
        truth = torch.stack([torch.as_tensor(poses[k][0][:3, 3]) for k in ids])
        runner = Terra3rStreaming(model, manager, prior, initial_crop=crop, calls=args.solver_calls,
                                  canonical_options=args.canonical_options, graph_windows=args.stream_windows)
        changes, observations = [], []
        images = sample['rgb']
        for j, group in enumerate(chunk_indices(len(ids), stride)):
            frames = ids[group[0]:group[-1]+1]
            if j:
                images = torch.cat((images[stride:], dataset.dataset.load_images(sequence, frames[WINDOW_SIZE - stride:])))
            try:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    result = runner.process(images.cuda(), frames)
            except CropOutsideMap:
                break
            record = result['record']
            changes.extend(record['overlap_error_m'])
            anchor = runner.raw_trajectory[frames[0]]
            observations.append((float((anchor - truth[j * stride, :2]).norm()), record['xy_conf'] ** -.5))
            del result
        xyz = torch.stack(list(runner.xyz.values()))
        track = xyz[:, :2]
        target = truth[:len(track), :2]
        error = track - target
        row = dict(scene=scene, windows=runner.windows, requested=count, frames=len(track),
                   prior_m=float((prior.xy - target[0]).norm()), xy_m=float(error.norm(dim=-1).mean()),
                   end_m=float(error[-1].norm()), overlap_m=sum(changes)/len(changes) if changes else None,
                   seam_rmse_m=_seam_rmse(error, stride))
        gt_z = truth[:len(track), 2]
        row.update(relative_z_mae_m=float((xyz[:, 2] - (gt_z - gt_z[0])).abs().mean()))
        raw = torch.stack(list(runner.raw_trajectory.values())) - target
        row.update(raw_xy_m=float(raw.norm(dim=-1).mean()),
                   raw_seam_rmse_m=_seam_rmse(raw, stride))
        row['xy_coverage95'] = sum(err <= 2.447747 * sigma for err, sigma in observations) / len(observations)
        print('stream_val', step, row, flush=True)
        row['anchor_error_sigma_m'] = observations
        row.update(trajectory_xy=track.tolist(), truth_xy=target.tolist())
        row['trajectory_xyz'] = xyz.tolist()
        rows.append(row)
    dataset.dataset.close()
    report = dict(step=step, sequences=rows)
    directory = output / 'stream_val'
    directory.mkdir(exist_ok=True)
    (directory / f'step_{step:06d}.json').write_text(json.dumps(report))
    complete = all(r['windows'] == r['requested'] for r in rows)
    keys = ('xy_m', 'relative_z_mae_m', 'seam_rmse_m', 'overlap_m', 'raw_xy_m', 'raw_seam_rmse_m', 'xy_coverage95')
    metrics = {key: sum(r[key] for r in rows) / len(rows) for key in keys
               if all(r.get(key) is not None for r in rows)}
    write_log(dict(split='stream_validation', step=step, complete=complete, **metrics))
    return metrics['xy_m'] if complete else None
