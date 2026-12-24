"""Truncated streaming training and fixed-trajectory evaluation."""
import json
import math
from pathlib import Path
from random import Random

import torch
from torch.utils.data import DataLoader, DistributedSampler

from dataloader import TerraDataset
from eval.streaming import CropOutsideMap, Terra3rStreaming
from terra3r.streaming import WINDOW_SIZE, chunk_indices, next_window_state, window_step
from terra3r.network.satellite_enc import TileMemory
from terra3r.pose_graph import Sim3Graph


def alignment_prior(node, crop, step):
    """Next reference pose in the new, discretely selected raster."""
    rotation = node.rotations[step]
    up = rotation[2]
    # Match satellite_axes' horizontal reference for near-vertical camera X.
    reference = torch.where(up[0].abs() >= .9, rotation[:2, 1], rotation[:2, 0])
    affine = crop.global_to_pixel[:2].to(rotation)
    yaw = torch.nn.functional.normalize(affine[:, :2] @ reference, dim=0)
    xyz = node.xyz[step]
    xy = affine[:, :2] @ xyz[:2] + affine[:, 2]
    return torch.cat((up, yaw, xyz.new_tensor([math.log(256.)]), xy)).float()


class StreamClip:
    """Carry observations across windows, truncating gradients at every update."""
    def __init__(self, manager, crop, prior, overlap, pose_graph=True):
        self.manager, self.crop, self.prior = manager, crop, prior
        self.step = window_step(overlap)
        self.overlap = overlap
        self.graph = Sim3Graph(overlap) if pose_graph else None
        self.feature_tail = None
        self.memory = TileMemory(device='cuda')
        self.offset = self.current = None
        self.index = 0

    @torch.no_grad()
    def advance(self, current, canonical, z, x0, info):
        # Keep the live window intact for its loss and only detach the next window's inputs.
        self.current = current.detach()
        self.offset = z[self.step:] - x0[self.step:]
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
            sample = {key: clip[key][ids[0]:ids[-1]+1] for key in
                      ('frame_ids', 'timestamps', 'rgb', 'absolute_poses', 'depth', 'K')}
            poses = sample['absolute_poses']
            sample['poses'] = (torch.linalg.inv(poses[:1]) @ poses).float()
            TerraDataset.supervise_crop(sample, self.manager, self.crop, self.prior)
            if self.current is not None:
                sample['alignment_init'] = alignment_prior(self.current, self.crop, self.step)
            sample.update(stream=self, tile_memory=self.memory, clip_origin_z=clip['absolute_poses'][0, 2, 3])
            yield sample


def stream_batches(args, paths, start, options):
    lengths = {k: WINDOW_SIZE + window_step(k) * (args.stream_windows - 1) for k in args.stream_overlaps}
    # Index starts that support every overlap, then decode only the selected length.
    dataset = TerraDataset(paths, frames=max(lengths.values()), stride=args.stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           crop_seed=args.seed, **args.satellite_crop)
    sampler = DistributedSampler(dataset.dataset, seed=args.seed)
    requests = []
    loader = DataLoader(dataset.dataset, sampler=requests, batch_size=None,
                        persistent_workers=args.num_workers > 0, **options)
    epoch, skip = divmod(start // args.stream_windows, len(sampler))
    while True:
        sampler.set_epoch(epoch)
        # Sampling by epoch and clip keeps worker prefetch and skipped indices independent.
        epoch_seed = args.seed + epoch * len(dataset)
        indices = list(sampler)[skip:]
        overlaps = [Random(epoch_seed + i).choice(args.stream_overlaps) for i in indices]
        requests[:] = [(i, lengths[k]) for i, k in zip(indices, overlaps)]
        for i, overlap, clip in zip(indices, overlaps, loader):
            seed = epoch_seed + i
            manager, crop, prior = dataset.initial_crop(clip, seed)
            if crop is not None:
                stream = StreamClip(manager, crop, prior, overlap, args.model['pose_graph'])
                yield from stream.windows(clip)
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
    dataset = TerraDataset(list(paths.values()), frames=longest, stride=longest,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           crop_seed=args.seed, **args.satellite_crop)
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
                                  canonical_options=args.canonical_options)
        changes = []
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
            changes.extend(result['record']['overlap_error_m'])
            del result
        xyz = torch.stack(list(runner.xyz.values()))
        track = xyz[:, :2]
        target = truth[:len(track), :2]
        error = track - target
        row = dict(scene=scene, windows=runner.windows, requested=count, frames=len(track),
                   prior_m=float((prior.xy - target[0]).norm()), xy_m=float(error.norm(dim=-1).mean()),
                   end_m=float(error[-1].norm()), overlap_m=sum(changes)/len(changes) if changes else None,
                   seam_rmse_m=_seam_rmse(error, stride))
        if runner.graph:
            gt_z = truth[:len(track), 2]
            row.update(relative_z_mae_m=float((xyz[:, 2] - (gt_z - gt_z[0])).abs().mean()))
            raw = torch.stack(list(runner.raw_trajectory.values())) - target
            row.update(raw_xy_m=float(raw.norm(dim=-1).mean()),
                       raw_seam_rmse_m=_seam_rmse(raw, stride))
        print('stream_val', step, row, flush=True)
        row.update(trajectory_xy=track.tolist(), truth_xy=target.tolist())
        if runner.graph:
            row['trajectory_xyz'] = xyz.tolist()
        rows.append(row)
    dataset.dataset.close()
    report = dict(step=step, sequences=rows)
    directory = output / 'stream_val'
    directory.mkdir(exist_ok=True)
    (directory / f'step_{step:06d}.json').write_text(json.dumps(report))
    complete = all(r['windows'] == r['requested'] for r in rows)
    keys = ('xy_m', 'relative_z_mae_m', 'seam_rmse_m', 'overlap_m', 'raw_xy_m', 'raw_seam_rmse_m')
    metrics = {key: sum(r[key] for r in rows) / len(rows) for key in keys
               if all(r.get(key) is not None for r in rows)}
    write_log(dict(split='stream_validation', step=step, complete=complete, **metrics))
    return metrics['xy_m'] if complete else None
