"""Clip-level streaming training and fixed-trajectory evaluation."""
import json
from dataclasses import replace
from itertools import accumulate, pairwise
from pathlib import Path
from random import Random

import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from dataloader import TerraDataset
from eval.streaming import CropOutsideMap, Terra3rStreaming
from terra3r.streaming import OVERLAP, WINDOW_SIZE, WINDOW_STEP, chunk_indices, next_window_state
from terra3r.network.satellite_enc import TileMemory
from terra3r.pose_graph import Sim3Graph


def training_starts(seed, windows, min_overlap):
    """Sample each overlap independently before requesting the clip from disk."""
    if windows == 1:
        return [0]
    rng = Random(seed)
    steps = (WINDOW_SIZE - rng.randrange(min_overlap, WINDOW_SIZE) for _ in range(windows - 1))
    return list(accumulate(steps, initial=0))


class StreamClip:
    """Keep graph measurements and recurrent states between optimizer updates."""
    def __init__(self, starts):
        self.starts = starts
        self.graph = Sim3Graph(len(starts))
        self.feature_tail = None
        self.memory = TileMemory(device='cuda')
        self.offset = None
        self.gt_scales = []

    @torch.no_grad()
    def advance(self, current, canonical, z, x0, info):
        xy = current.xyz[:, :2]
        if self.overlap:
            info['overlap_change_m'] = float((xy[:self.overlap] - self.previous_xy).norm(dim=-1).mean())
        step = self.next_step
        if step < WINDOW_SIZE:
            self.offset = z[step:] - x0[step:]
            self.prior, self.footprint = next_window_state(current, canonical, self.prior, step)
            self.previous_xy = xy[step:].clone()

    def windows(self, clip, initializer, noise_max_m):
        crop, self.prior = TerraDataset.noisy_crop(clip, initializer)
        # Half of the clips follow the predicted trajectory without further noise.
        shock = -1
        if noise_max_m and torch.rand((), generator=initializer.generator) < .5:
            shock = int(torch.randint(1, len(self.starts), (), generator=initializer.generator))
        anchors = clip['absolute_poses'][self.starts]
        for i, (start, stop) in enumerate(pairwise(self.starts + [len(clip['rgb'])])):
            self.index = i
            self.overlap = len(self.offset) if i else 0
            self.next_step = stop - start
            if i:
                # Keep the predicted footprint and SAH prior in the same translated frame.
                shift = initializer.sample_xy_offset(noise_max_m if i == shock else 0.)
                self.noise_m = float(shift.norm())
                self.prior = replace(self.prior, xy=self.prior.xy + shift)
                crop = initializer.manager.crop_from_points(
                    self.footprint + shift, self.prior.heading, center_xy=self.prior.xy)
            if crop is None:
                break
            frames = slice(start, start + WINDOW_SIZE)
            sample = {key: clip[key][frames] for key in ('rgb', 'absolute_poses', 'depth', 'K', 'frame_ids')}
            poses = sample['absolute_poses']
            sample['poses'] = (torch.linalg.inv(poses[:1]) @ poses).float()
            self.prior_error_m = float((self.prior.xy - poses[0, :2, 3]).norm())
            if not i:
                self.noise_m = self.prior_error_m
            TerraDataset.supervise_crop(sample, initializer.manager, crop, self.prior)
            sample.update(stream=self, tile_memory=self.memory, overlap_offset=self.offset,
                          clip_origin_z=anchors[0, 2, 3], anchor_poses=anchors[:i + 1])
            yield sample


def loader_options(args):
    options = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers:
        options.update(prefetch_factor=1, multiprocessing_context='spawn')
    return options


def window_dataset(args, paths, stride, frames=WINDOW_SIZE, *, tile_gsd_range=None):
    return TerraDataset(paths, frames=frames, stride=stride, image_size=args.image_size,
                        crop_max_side=args.crop_max_side, crop_seed=args.seed,
                        tile_gsd_range=tile_gsd_range, **args.satellite_crop)


def validation_windows(args):
    paths = json.loads(Path(args.split).read_text())['val']
    dataset = window_dataset(args, paths, args.val_stride)
    indices = torch.linspace(0, len(dataset)-1, min(args.val_max_windows, len(dataset))).round().long()
    return DataLoader(Subset(dataset, indices.tolist()), batch_size=None, **loader_options(args))


def training_clips(args, start):
    paths = json.loads(Path(args.split).read_text())['train']
    streaming = start >= args.noise_steps
    # Index starts that fit the longest draw, but decode only the frames used.
    windows = args.stream_windows if streaming else 1
    frames = WINDOW_SIZE + (WINDOW_SIZE - args.min_train_overlap) * (windows - 1)
    dataset = window_dataset(args, paths, args.stride, frames,
                             tile_gsd_range=getattr(args, 'tile_gsd_range', None))
    # Stage 2 shares the map and tile memory across windows on the host.
    source = dataset.dataset if streaming else dataset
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
        starts = [training_starts(epoch_seed + i, windows, args.min_train_overlap) for i in indices]
        requests[:] = [(i, s[-1] + WINDOW_SIZE, epoch_seed + i, args.max_frame_step) for i, s in zip(indices, starts)]
        if streaming:
            for i, s, clip in zip(indices, starts, loader):
                initializer = dataset.crop_initializer(clip, epoch_seed + i)
                yield from StreamClip(s).windows(clip, initializer, args.stream_xy_noise_max_m)
        else:
            yield from loader
        epoch += 1
        skip = 0


def _seam_rmse(error):
    # Newer windows replace all shared frames.
    jumps = error.diff(dim=0)[WINDOW_STEP - 1:-OVERLAP:WINDOW_STEP]
    return float(jumps.square().sum(-1).mean().sqrt()) if len(jumps) else None


@torch.inference_mode()
def validate_stream(model, args, step, output, write_log):
    paths = {}
    for path in json.loads(Path(args.split).read_text())['val']:
        paths.setdefault(Path(path).parent.name, path)
    lengths = args.stream_val_windows
    longest = WINDOW_SIZE + WINDOW_STEP * (max(lengths.values()) - 1)
    dataset = window_dataset(args, list(paths.values()), stride=longest, frames=longest)
    rows = []
    for i, (scene, indices) in enumerate(dataset.dataset.indices_by_scene.items()):
        index = indices[0]
        sample = dataset.dataset[index, WINDOW_SIZE]
        manager, crop, prior = dataset.initial_crop(sample, args.seed + i)
        sequence, frame_ids = dataset.dataset.index[index]
        count = lengths.get(scene, lengths['default'])
        ids = frame_ids[:WINDOW_SIZE + WINDOW_STEP * (count - 1)]
        poses = dataset.dataset.load_poses(sequence)
        truth = torch.stack([torch.as_tensor(poses[k][0][:3, 3]) for k in ids])
        runner = Terra3rStreaming(model, manager, prior, initial_crop=crop, calls=args.solver_calls,
                                  canonical_options=args.canonical_options, graph_windows=args.stream_windows)
        changes, observations = [], []
        images = sample['rgb']
        for j, group in enumerate(chunk_indices(len(ids))):
            frames = ids[group[0]:group[-1]+1]
            if j:
                images = torch.cat((images[WINDOW_STEP:], dataset.dataset.load_images(sequence, frames[OVERLAP:])))
            try:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    result = runner.process(images.cuda(), frames)
            except CropOutsideMap:
                break
            record = result['record']
            changes.extend(record['overlap_error_m'])
            anchor = runner.raw_trajectory[frames[0]]
            observations.append((float((anchor - truth[j * WINDOW_STEP, :2]).norm()), record['xy_conf'] ** -.5))
            del result
        xyz = torch.stack(list(runner.xyz.values()))
        track = xyz[:, :2]
        target = truth[:len(track), :2]
        error = track - target
        row = dict(scene=scene, windows=runner.windows, requested=count, frames=len(track),
                   prior_m=float((prior.xy - target[0]).norm()), xy_m=float(error.norm(dim=-1).mean()),
                   end_m=float(error[-1].norm()), overlap_m=sum(changes)/len(changes) if changes else None,
                   seam_rmse_m=_seam_rmse(error))
        gt_z = truth[:len(track), 2]
        row.update(relative_z_mae_m=float((xyz[:, 2] - (gt_z - gt_z[0])).abs().mean()))
        raw = torch.stack(list(runner.raw_trajectory.values())) - target
        row.update(raw_xy_m=float(raw.norm(dim=-1).mean()),
                   raw_seam_rmse_m=_seam_rmse(raw))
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
