"""Fine-tune only the original Solv3R solver on MovingDrone geometry.

Run with: python -m train.train_solv3r --config train/config/solv3r.json
"""
import argparse
import json
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as checkpoint_block
from torch.utils.data import DataLoader, Subset

from dataloader.movingdrone import MovingDroneDataset
from solv3r.model import Solv3R, _CHECKPOINT_KEYS
from solv3r.network.cameras import pose_enc_to_extri_intri
from solv3r.streaming import run_stream, PRESETS
from terra3r.loss.geometry import relative_geometry_loss


class GeometryDataset(MovingDroneDataset):
    """Use the same windows and training depth as Terra3R, without satellite data."""
    def __init__(self, paths, frames, stride, image_size):
        super().__init__(paths, output='training', mode='window', window_size=frames,
                         stride=stride, image_size=image_size)

    def load_requested_fields(self, sequence, frame_ids):
        poses = torch.stack([torch.from_numpy(self.load_poses(sequence)[i][0].copy()) for i in frame_ids])
        height, width = self.image_size
        scale = float(json.loads((sequence / 'depth' / 'metadata.json').read_text())['scale_m_per_unit'])
        depths = []
        for frame_id in frame_ids:
            path = sequence / 'depth' / f'depth_{frame_id:06d}.png'
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise FileNotFoundError(path)
            depth = raw.astype(np.float32) * scale
            depth[raw == 0] = 0
            depths.append(torch.from_numpy(cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST_EXACT).copy()))
        depth = torch.stack(depths)
        return {'poses': (torch.linalg.inv(poses[:1]) @ poses).float(), 'depth': depth,
                'depth_mask': torch.isfinite(depth) & (depth > 0),
                'K': self.scaled_intrinsics(sequence).expand(len(frame_ids), -1, -1).clone()}


def move(sample, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in sample.items()}


def rollout(model, ctx, calls, use_checkpoint=False, initial=None):
    z = ctx.x0.clone() if initial is None else initial
    for _ in range(calls):
        if use_checkpoint and torch.is_grad_enabled():
            z = checkpoint_block(model.net.block, z, ctx.x0, ctx.pos, use_reentrant=False)
        else:
            z = model.net.block(z, ctx.x0, ctx.pos)
    return z


def geometry_metrics(pred, sample):
    depth = pred['depth'].float().squeeze(-1)
    gt_depth = sample['depth'].float()
    valid = sample['depth_mask'] & torch.isfinite(depth)
    metrics = {}
    if valid.any():
        metrics['depth_abs_rel'] = float(((depth[valid] - gt_depth[valid]).abs() / gt_depth[valid]).mean())
        depth_scale = (depth[valid] / gt_depth[valid]).median()
        metrics['depth_scale_ratio'] = float(depth_scale)
        aligned_scale = (gt_depth[valid] / depth[valid].clamp_min(1e-6)).median()
        metrics['depth_abs_rel_aligned'] = float(((depth[valid] * aligned_scale - gt_depth[valid]).abs() / gt_depth[valid]).mean())
    pose = pose_enc_to_extri_intri(pred['pose_enc'].float())[0]
    gt = sample['poses'].float()
    ray_origin = pred['rays'].float()[..., 3:].mean(dim=(1, 2))
    metrics['camera_ray_origin_error'] = float((pose[:, :3, 3] - ray_origin).norm(dim=-1).mean())
    if len(pose) >= 2:
        pr, gr = pose[:, :3, :3], gt[:, :3, :3]
        rel = pr[:-1].transpose(-1, -2) @ pr[1:]
        gt_rel = gr[:-1].transpose(-1, -2) @ gr[1:]
        diff = rel.transpose(-1, -2) @ gt_rel
        cos = ((diff.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
        metrics['rpe_rotation_deg'] = float(torch.rad2deg(torch.acos(cos)).mean())
        p, q = pose[:, :3, 3], gt[:, :3, 3]
        dp = (pr[:-1].transpose(-1, -2) @ (p[1:] - p[:-1])[..., None]).squeeze(-1)
        dq = (gr[:-1].transpose(-1, -2) @ (q[1:] - q[:-1])[..., None]).squeeze(-1)
        metrics['rpe_translation'] = float((dp - dq).norm(dim=-1).mean())
        gt_distance = dq.norm(dim=-1).sum()
        if gt_distance > 1e-8:
            pose_scale = dp.norm(dim=-1).sum() / gt_distance
            metrics['pose_scale_ratio'] = float(pose_scale)
            if valid.any() and depth_scale > 1e-8:
                metrics['pose_depth_scale_ratio'] = float(pose_scale / depth_scale)
        if len(p) >= 3:
            pc, qc = p - p.mean(0), q - q.mean(0)
            variance = pc.square().sum()
            if variance > 1e-12:
                u, singular, vh = torch.linalg.svd(pc.T @ qc)
                sign = torch.ones(3, device=p.device)
                sign[-1] = torch.det(u @ vh).sign()
                rotation = u @ torch.diag(sign) @ vh
                scale = (singular * sign).sum() / variance
                metrics['sim3_ate'] = float((scale * pc @ rotation - qc).square().sum(-1).mean().sqrt())
    return metrics


def append_json(path, data):
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(data, allow_nan=False) + '\n')


@torch.no_grad()
def validate_streaming(model, paths, image_size, preset):
    """Evaluate complete held-out sequences with the original streaming solver."""
    dataset = MovingDroneDataset(paths, output='pose', mode='frame', image_size=image_size)
    results = []
    for path in paths:
        sequence = Path(path)
        ids = [ids[0] for seq, ids in dataset.index if seq == sequence]
        if len(ids) < PRESETS[preset].anchors:
            continue
        frames = (dataset.load_images(sequence, [frame_id])[0] for frame_id in ids)
        result = run_stream(model, frames, config=preset)
        pred = torch.from_numpy(result.c2w).float()
        gt = torch.stack([torch.from_numpy(dataset.load_poses(sequence)[i][0].copy()) for i in ids])
        gt = (torch.linalg.inv(gt[:1]) @ gt).float()
        pr, gr = pred[:, :3, :3], gt[:, :3, :3]
        diff = (pr[:-1].transpose(-1, -2) @ pr[1:]).transpose(-1, -2) @ (gr[:-1].transpose(-1, -2) @ gr[1:])
        angle = torch.acos(((diff.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))
        p, q = pred[:, :3, 3], gt[:, :3, 3]
        pc, qc = p - p.mean(0), q - q.mean(0)
        variance = pc.square().sum()
        metrics = {'sequence': str(sequence), 'frames': len(ids),
                   'rpe_rotation_deg': float(torch.rad2deg(angle).mean()),
                   'rpe_translation': float(((p[1:] - p[:-1]) - (q[1:] - q[:-1])).norm(dim=-1).mean()),
                   'ms_per_frame': result.ms_per_frame}
        if variance > 1e-12:
            u, singular, vh = torch.linalg.svd(pc.T @ qc)
            sign = torch.ones(3)
            sign[-1] = torch.det(u @ vh).sign()
            rotation = u @ torch.diag(sign) @ vh
            scale = (singular * sign).sum() / variance
            metrics['sim3_ate'] = float((scale * pc @ rotation - qc).square().sum(-1).mean().sqrt())
        results.append(metrics)
    dataset.close()
    return results


@torch.no_grad()
def validate(model, dataset, calls, device, amp, loss_weights):
    results = {n: [] for n in calls}
    model.eval()
    for sample in dataset:
        sample = move(sample, device)
        ctx = model.encode(sample['rgb'])
        z = ctx.x0.clone()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            for step in range(1, max(calls) + 1):
                z = model.net.block(z, ctx.x0, ctx.pos)
                if step in results:
                    pred = model.net.decode(z, ctx.H, ctx.W, ctx.pos)
                    losses = relative_geometry_loss(pred, sample, **loss_weights)
                    next_z = model.net.block(z, ctx.x0, ctx.pos)
                    residual = (next_z.float() - z.float()).norm() / z.float().norm().clamp_min(1e-9)
                    values = {k: float(v) for k, v in losses.items()}
                    values.update(geometry_metrics(pred, sample), solver_residual=float(residual))
                    results[step].append(values)
    return {str(n): {key: sum(row[key] for row in rows if key in row) / sum(key in row for row in rows)
                     for key in set().union(*(row.keys() for row in rows))} for n, rows in results.items()}


def save_weights(path, model, original):
    """Export the released checkpoint key layout for Solv3R.from_pretrained()."""
    current = model.state_dict()
    weights = {}
    for key, value in original.items():
        pattern, replacement = next((pat, repl) for pat, repl in _CHECKPOINT_KEYS if re.match(pat, key))
        mapped = None if replacement is None else re.sub('^' + pattern, replacement, key)
        weights[key] = value if mapped is None else current[mapped].detach().cpu().contiguous()
    save_file(weights, str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='train/config/solv3r.json')
    parser.add_argument('--checkpoint')
    parser.add_argument('--split')
    parser.add_argument('--output')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    paths, train, validation = config['paths'], config['train'], config['validation']
    loss_weights = config.get('geometry_weights', {})
    for key in ('checkpoint', 'split', 'output'):
        if getattr(args, key) is not None:
            paths[key] = getattr(args, key)
    for key in ('steps',):
        if getattr(args, key) is not None:
            train[key] = getattr(args, key)
    output = Path(paths['output'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'resolved_config.json').write_text(json.dumps(config, indent=2) + '\n')
    random.seed(train['seed'])
    torch.manual_seed(train['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train['seed'])
    device = torch.device(args.device)
    amp = train['amp'] == 'bf16' and device.type == 'cuda'
    split = json.loads(Path(paths['split']).read_text())
    data = GeometryDataset(split['train'], train['frames'], train['stride'], train['image_size'])
    val = GeometryDataset(split['val'], train['frames'], validation['val_stride'], train['image_size'])
    count = min(len(val), validation['val_max_windows'])
    val = Subset(val, torch.linspace(0, len(val) - 1, count).round().long().tolist())
    loader = DataLoader(data, batch_size=train['batch_size'], shuffle=True, num_workers=train['num_workers'],
                        pin_memory=device.type == 'cuda', collate_fn=list, drop_last=False)
    model = Solv3R.from_pretrained(paths['checkpoint'], device=device)
    model.net.block.requires_grad_(True)
    block = model.net.block
    gates = [block.g_frame, block.g_global]
    gate_ids = {id(p) for p in gates}
    other = [p for p in block.parameters() if id(p) not in gate_ids]
    optimizer = torch.optim.AdamW([{'params': other, 'lr': train['lr']},
                                   {'params': gates, 'lr': train['gate_lr']}], weight_decay=train['weight_decay'])
    def schedule(step):
        return min((step + 1) / max(train['warmup'], 1), 1.) * .5 * (1 + math.cos(math.pi * min(step, train['steps']) / train['steps']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start, best = 0, float('inf')
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best = state['step'], state['best']
        random.setstate(state['random_state'])
        torch.set_rng_state(state['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'].cpu(), device)
    original = load_file(paths['checkpoint'])
    calls = sorted(set(validation['solver_calls']))
    stream_paths = split['val'][:validation.get('streaming_sequences', 0)]
    if start == 0 and validation['validate_at_start']:
        baseline = validate(model, val, calls, device, amp, loss_weights)
        (output / 'baseline.json').write_text(json.dumps(baseline, indent=2) + '\n')
        append_json(output / 'validation.jsonl', {'step': 0, 'results': baseline})
        if stream_paths:
            stream = validate_streaming(model, stream_paths, train['image_size'], validation['streaming_preset'])
            append_json(output / 'validation.jsonl', {'step': 0, 'streaming': stream})
    iterator = iter(loader)
    for step in range(start, train['steps']):
        try:
            samples = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            samples = next(iterator)
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        sums = {}
        for sample in samples:
            sample = move(sample, device)
            ctx = model.encode(sample['rgb'])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                with torch.no_grad():
                    z = rollout(model, ctx, random.randint(train['random_pre_min'], train['random_pre_max']))
                z = rollout(model, ctx, train['random_grad_calls'], train['gradient_checkpointing'], z.detach())
                pred = model.net.decode(z, ctx.H, ctx.W, ctx.pos)
                losses = relative_geometry_loss(pred, sample, **loss_weights)
                (losses['geo_total'] / len(samples)).backward()
            for key, value in losses.items():
                sums[key] = sums.get(key, 0.) + float(value.detach()) / len(samples)
        torch.nn.utils.clip_grad_norm_(block.parameters(), train['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        append_json(output / 'train.jsonl', {'step': step + 1, **sums, 'lr': optimizer.param_groups[0]['lr']})
        if (step + 1) % validation['validate_every'] == 0 or step + 1 == train['steps']:
            scores = validate(model, val, calls, device, amp, loss_weights)
            append_json(output / 'validation.jsonl', {'step': step + 1, 'results': scores})
            score = scores[str(train['solver_calls'])]['geo_total']
            improved = score < best
            best = min(best, score)
            state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict(), 'step': step + 1, 'best': best,
                     'random_state': random.getstate(), 'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}
            torch.save(state, output / 'latest.pt')
            save_weights(output / 'latest.safetensors', model, original)
            if improved:
                torch.save(state, output / 'best.pt')
                save_weights(output / 'best.safetensors', model, original)
            if step + 1 == train['steps'] and stream_paths:
                stream = validate_streaming(model, stream_paths, train['image_size'], validation['streaming_preset'])
                append_json(output / 'validation.jsonl', {'step': step + 1, 'streaming': stream})
            print(f"step {step + 1}: validation geo_total={score:.5f}", flush=True)


if __name__ == '__main__':
    main()
