"""Clip-level streaming training and fixed-trajectory evaluation."""
import json
from itertools import accumulate, pairwise
from pathlib import Path
from random import Random

import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from dataloader import TerraDataset
from terra3r.streaming import OVERLAP, WINDOW_SIZE, WINDOW_STEP, chunk_indices, next_window_state, observe, window_features
from terra3r.network.satellite_enc import TileMemory
from terra3r.network.cameras import canonicalize_geometry
from terra3r.satellite.initializer import crop_sample
from .terra3r_utils import predict


def training_starts(seed, windows, min_overlap):
    """Sample each overlap independently before requesting the clip from disk."""
    if windows == 1:
        return [0]
    rng = Random(seed)
    steps = (WINDOW_SIZE - rng.randrange(min_overlap, WINDOW_SIZE) for _ in range(windows - 1))
    return list(accumulate(steps, initial=0))


class StreamClip:
    """Keep detached recurrent states between optimizer updates."""
    def __init__(self, starts):
        self.starts = starts
        self.feature_tail = None
        self.memory = TileMemory(device='cuda')
        self.offset = None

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

    def windows(self, clip, dataset, seed):
        manager, crop, self.prior = dataset.initial_crop(clip, seed, training=True)
        for i, (start, stop) in enumerate(pairwise(self.starts + [len(clip['rgb'])])):
            self.index = i
            self.overlap = len(self.offset) if i else 0
            self.next_step = stop - start
            if i:
                crop = manager.crop_from_points(self.footprint, self.prior.heading, center_xy=self.prior.xy)
            if crop is None:
                break
            frames = slice(start, start + WINDOW_SIZE)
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
                yield from StreamClip(s).windows(clip, dataset, epoch_seed + i)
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
        initial_error = float((prior.xy - truth[0, :2]).norm())
        changes, windows = [], []
        memory = TileMemory()
        tail = offset = None
        images = sample['rgb']
        for j, group in enumerate(chunk_indices(len(ids))):
            if j:
                crop = manager.crop_from_points(footprint, prior.heading, center_xy=prior.xy)
                if crop is None or not crop.valid_mask.any():
                    break
                fresh = [ids[k] for k in group[OVERLAP:]]
                images = torch.cat((images[WINDOW_STEP:], dataset.dataset.load_images(sequence, fresh)))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                batch = crop_sample(images.cuda(), crop, prior, model.patch_size)
                features = window_features(model, batch['rgb'], tail)
                batch.update(tile_memory=memory, uav_features=features, overlap_offset=offset)
                pred = predict(model, batch, args.solver_calls)
                tail, offset = features[-OVERLAP:].clone(), pred['overlap_offset']
                canonical = canonicalize_geometry(pred['world_points'], pred['pose_enc'], **args.canonical_options)
                current = observe(pred, crop, canonical)
                prior, footprint = next_window_state(current, canonical, prior)
                xyz = current.xyz.cpu()
            if windows:
                shared = windows[-1][WINDOW_STEP:]
                changes.extend((xyz[:OVERLAP, :2] - shared[:, :2]).norm(dim=-1).tolist())
                # Carry the first shared camera's height across window-local Z origins.
                xyz[:, 2] += shared[0, 2]
            windows.append(xyz)
            del batch, pred, canonical, current
        xyz = torch.cat([w[:WINDOW_STEP] for w in windows[:-1]] + [windows[-1]])
        track = xyz[:, :2]
        target = truth[:len(track), :2]
        error = track - target
        row = dict(scene=scene, windows=len(windows), requested=count, frames=len(track),
                   prior_m=initial_error, xy_m=float(error.norm(dim=-1).mean()),
                   end_m=float(error[-1].norm()), overlap_m=sum(changes)/len(changes) if changes else None,
                   seam_rmse_m=_seam_rmse(error))
        gt_z = truth[:len(track), 2]
        row.update(relative_z_mae_m=float((xyz[:, 2] - (gt_z - gt_z[0])).abs().mean()))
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
    keys = ('xy_m', 'relative_z_mae_m', 'seam_rmse_m', 'overlap_m')
    metrics = {key: sum(r[key] for r in rows) / len(rows) for key in keys
               if all(r.get(key) is not None for r in rows)}
    write_log(dict(split='stream_validation', step=step, complete=complete, **metrics))
    return metrics['xy_m'] if complete else None
