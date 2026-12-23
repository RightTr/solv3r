"""Full-clip streaming training and fixed-trajectory evaluation."""
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler

from dataloader import TerraDataset
from eval.streaming import Terra3rStreaming, chunk_indices, next_window_state
from terra3r.network.satellite_enc import TileMemory
from terra3r.pose_graph import Sim3Graph


def alignment_prior(node, crop):
    """Differentiable frame-six pose in the new, discretely selected raster."""
    rotation = node.rotations[6]
    up = rotation[2]
    # Match satellite_axes' horizontal reference for near-vertical camera X.
    reference = torch.where(up[0].abs() >= .9, rotation[:2, 1], rotation[:2, 0])
    affine = crop.global_to_pixel[:2].to(rotation)
    yaw = torch.nn.functional.normalize(affine[:, :2] @ reference, dim=0)
    xyz = node.xyz[6]
    xy = affine[:, :2] @ xyz[:2] + affine[:, 2]
    return torch.cat((up, yaw, xyz.new_tensor([math.log(256.)]), xy)).float()


class StreamClip:
    """Retain recurrent gradients for one clip, then start a fresh graph."""
    def __init__(self, manager, crop, prior):
        self.manager, self.crop, self.prior = manager, crop, prior
        self.graph = Sim3Graph()
        self.memory = TileMemory(device='cuda')
        self.offset = self.current = None
        self.index = 0

    def advance(self, current, canonical, z, x0, info):
        self.current = current
        self.offset = z[-2:] - x0[-2:]
        self._select_crop(current, canonical, info)

    @torch.no_grad()
    def _select_crop(self, current, canonical, info):
        self.prior, self.footprint = next_window_state(current, canonical, self.prior)
        xy = current.xyz[:, :2]
        if self.index:
            info['overlap_change_m'] = float((xy[:2] - self.previous_xy).norm(dim=-1).mean())
        self.previous_xy = xy[-2:].clone()
        self.index += 1

    def windows(self, clip):
        for ids in chunk_indices(len(clip['rgb'])):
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
                sample['alignment_init'] = alignment_prior(self.current, self.crop)
            sample.update(stream=self, tile_memory=self.memory)
            yield sample


def stream_batches(args, paths, start, options):
    dataset = TerraDataset(paths, frames=6 * args.stream_windows + 2, stride=args.stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           crop_seed=args.seed, **args.satellite_crop)
    sampler = DistributedSampler(dataset.dataset, seed=args.seed)
    indices = []
    loader = DataLoader(dataset.dataset, sampler=indices, batch_size=None,
                        persistent_workers=args.num_workers > 0, **options)
    online = getattr(args, 'stream_step_per_window', False)
    epoch, skip = divmod(start // args.stream_windows if online else start, len(sampler))
    while True:
        sampler.set_epoch(epoch)
        # Skip already consumed clips before decoding the video.
        indices[:] = list(sampler)[skip:]
        for i, clip in enumerate(loader):
            seed = args.seed + epoch * len(dataset) + indices[i]
            manager, crop, prior = dataset.initial_crop(clip, seed)
            if crop is not None:
                stream = StreamClip(manager, crop, prior)
                if online:
                    for sample in stream.windows(clip):
                        yield [dict(stream=stream, clip=clip, window=sample)]
                        # Keep the overlap and graph boundary as observations for the next update.
                        stream.offset = stream.offset.detach()
                        stream.memory.hidden = {k: v.detach() for k, v in stream.memory.hidden.items()}
                        if stream.memory.view is not None:
                            stream.memory.view = stream.memory.view.detach()
                        for node in (stream.current, stream.graph.pending):
                            for key, value in vars(node).items():
                                setattr(node, key, value.detach())
                        if stream.graph.boundary is not None:
                            stream.graph.boundary = stream.graph.boundary.detach()
                else:
                    yield [dict(stream=stream, clip=clip)]
        epoch += 1
        skip = 0


def _seam_rmse(error):
    # Newer windows replace both shared frames. Seams are 5→6, 11→12, ...
    jumps = error.diff(dim=0)[5:-2:6]
    return float(jumps.square().sum(-1).mean().sqrt()) if len(jumps) else None


@torch.inference_mode()
def validate_stream(model, args, step, output, write_log):
    paths = {}
    for path in json.loads(Path(args.split).read_text())['val']:
        paths.setdefault(Path(path).parent.name, path)
    lengths = args.stream_val_windows
    longest = 6 * max(lengths.values()) + 2
    dataset = TerraDataset(list(paths.values()), frames=longest, stride=longest,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           crop_seed=args.seed, **args.satellite_crop)
    rows = []
    for i, (scene, indices) in enumerate(dataset.dataset.indices_by_scene.items()):
        index = indices[0]
        sample = dataset.dataset[index, 8]
        manager, crop, prior = dataset.initial_crop(sample, args.seed + i)
        sequence, frame_ids = dataset.dataset.index[index]
        count = lengths.get(scene, lengths['default'])
        ids = frame_ids[:6 * count + 2]
        poses = dataset.dataset.load_poses(sequence)
        truth = torch.stack([torch.as_tensor(poses[k][0][:3, 3]) for k in ids])
        runner = Terra3rStreaming(model, manager, prior, initial_crop=crop, calls=args.solver_calls,
                                  canonical_options=args.canonical_options)
        changes = []
        images = sample['rgb']
        for j, group in enumerate(chunk_indices(len(ids))):
            frames = ids[group[0]:group[-1]+1]
            if j:
                images = torch.cat((images[-2:], dataset.dataset.load_images(sequence, frames[2:])))
            try:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    result = runner.process(images.cuda(), frames)
            except ValueError as exc:
                if 'crop is entirely outside' not in str(exc):
                    raise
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
                   seam_rmse_m=_seam_rmse(error))
        if runner.graph:
            gt_z = truth[:len(track), 2]
            row.update(relative_z_mae_m=float((xyz[:, 2] - (gt_z - gt_z[0])).abs().mean()))
            raw = torch.stack(list(runner.raw_trajectory.values())) - target
            row.update(raw_xy_m=float(raw.norm(dim=-1).mean()),
                       raw_seam_rmse_m=_seam_rmse(raw))
        print('stream_val', step, row, flush=True)
        if runner.graph:
            row['trajectory_xyz'] = xyz.tolist()
        rows.append(dict(**row, trajectory_xy=track.tolist(), truth_xy=target.tolist()))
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
