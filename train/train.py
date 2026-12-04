"""Stage-aware Terra3R training on MovingDrone scene windows."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from .cache import FeatureCache, TeacherCache
from .validation import WrongSatellite
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from solv3r import Solv3R
from solv3r.model import remap_checkpoint
from terra3r.loss import Terra3RLoss
from terra3r.loss.targets import target_points
from terra3r.loss.spatial import spatial_loss, matching_recall
from terra3r.network import Terra3RNetwork


def keep_frozen_eval(model):
    # .train() otherwise toggles frozen encoder/head dropout back to train mode.
    model.encoder.eval()
    model.satellite_encoder.backbone.eval()
    model.ray_head.eval()
    model.depth_head.eval()
    model.camera_head.eval()


def load_base(model, path):
    state = {key.removeprefix('net.'): value
             for key, value in remap_checkpoint(load_file(str(path))).items()}
    model.load_state_dict(state, strict=False)
    model.refiner.load_state_dict(model.block.state_dict(), strict=False)
    model.satellite_encoder.backbone.load_state_dict(model.encoder.state_dict())


def predict(model, sample, steps=16, use_satellite=True):
    """Run the frozen UAV solver and then the satellite-conditioned solver."""
    images = sample['rgb']
    _, _, h, w = images.shape
    with torch.no_grad():
        features = sample.get('uav_features')
        if features is None:
            features = model.encode_images(images)
        x0 = torch.cat((model.view_tokens(len(images)), features), 1).float()
        pos = model.rope_positions(len(images), h, w, images.device)
    sat = (model.encode_satellite(sample['satellite'][None], sample.get('satellite_gsd'),
                                  features=sample.get('satellite_features'))
           if use_satellite else None)
    z, uav = model.solve(x0, pos, None if sat is None else sat['features'],
                         calls=steps)
    if sat is not None:
        sat['uav_patches'] = uav[:, model.patch_start_idx:].reshape(-1, uav.shape[-1])
    return model.decode(z, h, w, pos), sat


def scene_loss(model, sample, stage, criterion, teacher_output, spatial_options=None):
    pred, sat = predict(model, sample, stage['differentiable_calls'])
    spatial = (spatial_loss(model.matcher, sat['uav_patches'], sat['features'], sat['xy'],
                            sample, patch_size=model.patch_size, **(spatial_options or {}))
               if criterion.lambda_spatial else None)
    losses = criterion(pred, teacher_output, sample, spatial)
    return pred, sat, losses


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, device, cuda_streams=2):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.streams = ([torch.cuda.Stream(device=device) for _ in range(2)]
                        if cuda_streams == 2 else None)

    def forward(self, windows, stage, spatial_options):
        current = torch.cuda.current_stream() if self.streams is not None else None
        results = []
        for index, (sample, teacher_output) in enumerate(windows):
            stream = self.streams[index] if self.streams is not None else None
            if stream is not None:
                stream.wait_stream(current)
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                results.append(scene_loss(self.model, sample, stage, self.criterion, teacher_output, spatial_options))
        if self.streams is not None:
            for stream in self.streams:
                current.wait_stream(stream)
        losses = {key: torch.stack([result[2][key] for result in results]).mean()
                  for key in results[0][2]}
        return results, losses


def window_batch(samples):
    return samples


def move(sample, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in sample.items()}


def teacher_predict(teacher, sample, teacher_device, student_device):
    # Do not use inference_mode(): loss terms may need to save detached teacher targets.
    with torch.no_grad():
        images = sample['rgb'].to(teacher_device)
        ctx = teacher.encode(images)
        t_z = teacher.solve(ctx, calls=32)
        output = teacher.decode(t_z, ctx)
    return {key: value.detach().to(student_device) for key, value in output.items() if torch.is_tensor(value)}


def cached_teacher(cache, path, teacher, sample, device, checkpoint):
    if cache is None:
        return None, teacher
    output = cache.get(path, device)
    if output is None:
        if teacher is None:
            teacher = Solv3R.from_pretrained(checkpoint, device=str(device)).eval()
            teacher.requires_grad_(False)
        output = teacher_predict(teacher, sample, device, device)
        cache.put(path, output)
    return output, teacher


def geometry_metrics(pred, sample):
    depth = pred['depth'].detach().float().squeeze(-1)
    target = sample['depth'].float()
    mask = torch.isfinite(depth) & torch.isfinite(target) & (target > 0)
    error = (depth - target).abs()
    return {'depth_abs_rel': float((error[mask] / target[mask]).mean())} if mask.any() else {}


def save_state(output, model, optimizer, scheduler, step, args, stage, rank_rng=None, best_score=None, best=False):
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 stage_config=stage, architecture='satellite_two_pass_v1', rank_rng=rank_rng, best_score=best_score)
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)
    if best:
        temporary = output / 'best.pt.tmp'
        shutil.copyfile(path, temporary)
        temporary.replace(output / 'best.pt')


def make_args():
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=str(Path(__file__).parent / 'config' / 'default.json'))
    seed, _ = seed_parser.parse_known_args()
    config = json.loads(Path(seed.config).read_text())
    seed_parser.add_argument('--stage', type=int, choices=(1, 2, 3))
    selected, _ = seed_parser.parse_known_args()
    stage_id = selected.stage or config['train']['stage']
    defaults = {**config['paths'], **config['train'], **config['validation'],
                **config['stages'][str(stage_id)].get('train', {})}
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    parser.add_argument('--split')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--validate-every', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--init', help='load model weights only from previous stage checkpoint')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--cuda-streams', type=int, choices=(1, 2), default=2)
    parser.add_argument('--spatial-chunk-size', type=int, default=128)
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--teacher-cache', default=None)
    parser.add_argument('--feature-cache', default=None)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--grad-clip', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--image-size', type=int, nargs=2)
    parser.add_argument('--crop-max-side', type=int)
    parser.add_argument('--val-stride', type=int)
    parser.add_argument('--val-max-windows', type=int)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    stage = config['stages'][str(args.stage)]
    return args, stage, config


def main():
    args, stage, config = make_args()
    from dataloader import TerraDataset
    world_size = int(os.environ['WORLD_SIZE'])
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')
    device = torch.device('cuda', local_rank)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    output = Path(args.output)
    if not output.is_absolute():
        output = Path(__file__).resolve().parent.parent / output
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'resolved_config.json').write_text(json.dumps({'args': vars(args), 'stage': stage}, indent=2))
    dist.barrier()
    experiment = config.get('experiment', {})
    split = json.loads(Path(args.split).read_text())
    train_set = TerraDataset(split['train'], frames=args.frames, stride=args.stride,
                             image_size=args.image_size, crop_max_side=args.crop_max_side)
    val_set = TerraDataset(split['val'], frames=args.frames, stride=args.val_stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side)
    if args.val_max_windows is not None:
        count = min(len(val_set), args.val_max_windows)
        indices = torch.linspace(0, len(val_set) - 1, steps=count).round().long().tolist() if count else []
        val_set = torch.utils.data.Subset(val_set, indices)
    loader_options = dict(num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=True, prefetch_factor=2, multiprocessing_context='spawn')
    sampler = DistributedSampler(train_set, shuffle=True, seed=args.seed)
    train_loader = DataLoader(train_set, batch_size=2, sampler=sampler,
                              collate_fn=window_batch, drop_last=True, **loader_options)
    val_loader = DataLoader(val_set, batch_size=None, shuffle=False, **loader_options)
    wrong_satellite = (WrongSatellite(val_set) if rank == 0 and experiment.get('evaluate_wrong_satellite')
                       else None)
    spatial_options = dict(chunk_size=args.spatial_chunk_size)
    model_config = config.get('model', {})
    model = Terra3RNetwork(**model_config)
    load_base(model, args.checkpoint)
    if args.init:
        previous = torch.load(args.init, map_location='cpu', weights_only=False)
        model.load_state_dict(previous['model'], strict=True)
    model.refiner.requires_grad_(args.stage >= 2)
    model = model.to(device).train()
    keep_frozen_eval(model)
    criterion = Terra3RLoss(**stage['loss'])
    teacher = None
    teacher_cache = (TeacherCache(args.teacher_cache, args.checkpoint, 'bf16')
                     if stage['loss']['lambda_distill'] > 0 else None)
    feature_cache = FeatureCache(args.feature_cache, args.checkpoint, 'bf16')
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    def schedule(step):
        warmup = min((step + 1) / max(args.warmup, 1), 1.)
        decay = .5 * (1. + math.cos(math.pi * step / max(args.steps, 1)))
        return warmup * decay
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start = 0
    best_score = float('inf')
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start = int(state['step'])
        best_score = state.get('best_score', float('inf'))
        rng = state['rank_rng'][rank]
        torch.set_rng_state(rng['torch'].cpu())
        random.setstate(rng['python'])
        torch.cuda.set_rng_state(rng['cuda'].cpu(), device)
    training_step = DistributedDataParallel(TrainingStep(model, criterion, device, args.cuda_streams), device_ids=[local_rank],
                                            broadcast_buffers=False, find_unused_parameters=True)
    feature_cache.bind(model)
    epoch, offset = divmod(start, len(train_loader))
    sampler.set_epoch(epoch)
    iterator = iter(train_loader)
    for _ in range(offset):
        next(iterator)
    progress = tqdm(range(start, args.steps), initial=start, total=args.steps,
                    desc=f"Stage {args.stage}: {stage.get('name', '')}", unit='step', disable=rank != 0)
    last_log_time, last_log_step = time.monotonic(), start
    cache_hits = cache_lookups = 0
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        measure = rank == 0 and ((step + 1) % args.log_every == 0 or
                                 (step + 1) % args.validate_every == 0 or step + 1 == args.steps)
        data_start = time.monotonic()
        try:
            samples = next(iterator)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            iterator = iter(train_loader)
            samples = next(iterator)
        data_time_ms = (time.monotonic() - data_start) * 1000
        windows = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for sample in samples:
                cache_path = teacher_cache.key(sample) if teacher_cache else None
                feature_paths = {'uav_features': feature_cache.key(sample, 'uav'),
                                 'satellite_features': feature_cache.key(sample, 'satellite')}
                sample = move(sample, device)
                sample['world_points'], sample['point_mask'] = target_points(sample)
                for key, path in feature_paths.items():
                    cached = feature_cache.get(path, device)
                    cache_lookups += 1
                    cache_hits += int(cached is not None)
                    if cached is None:
                        with torch.no_grad():
                            if key == 'uav_features':
                                cached = model.encode_images(sample['rgb'])
                            else:
                                encoder = model.satellite_encoder
                                cached = encoder.backbone((sample['satellite'][None] - encoder._mean) / encoder._std)
                        feature_cache.put(path, cached)
                    sample[key] = cached
                if teacher_cache is not None:
                    cache_lookups += 1
                    cache_hits += int(cache_path.exists())
                target, teacher = cached_teacher(teacher_cache, cache_path, teacher, sample, device, args.checkpoint)
                windows.append((sample, target))
            if measure:
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                events[0].record()
            results, losses = training_step(windows, stage, spatial_options)
            if measure:
                events[1].record()
            losses['total'].backward()
            if measure:
                events[2].record()
        pred, sat, _ = results[0]
        sample, _ = windows[0]
        loss_sums = {key: value.detach() for key, value in losses.items()}
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if measure:
            events[3].record()
            events[3].synchronize()
            now = time.monotonic()
            throughput = (step + 1 - last_log_step) * world_size * len(windows) / (now - last_log_time)
            last_log_time, last_log_step = now, step + 1
            log = {**{key: float(value) for key, value in loss_sums.items()},
                   'windows_per_second': throughput, 'data_time_ms': data_time_ms,
                   'forward_time_ms': events[0].elapsed_time(events[1]),
                   'backward_time_ms': events[1].elapsed_time(events[2]),
                   'optimizer_time_ms': events[2].elapsed_time(events[3]),
                   'cache_hit_rate': cache_hits / max(cache_lookups, 1), **geometry_metrics(pred, sample), 'step': step+1, 'stage': args.stage,
                   'calls_per_pass': stage['differentiable_calls'],
                   'lr': float(optimizer.param_groups[0]['lr']),
                   'gpu_peak_bytes': torch.cuda.max_memory_allocated(device)}
            with (output / 'train.log').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'split': 'train', **log}) + '\n')
            progress.set_postfix(loss=f"{log['total']:.4f}", windows_s=f"{throughput:.2f}")
            cache_hits = cache_lookups = 0
        if (step + 1) % args.validate_every == 0 or (step + 1) == args.steps:
            local_rng = {'torch': torch.get_rng_state(), 'python': random.getstate(),
                         'cuda': torch.cuda.get_rng_state(device)}
            rank_rng = [None] * world_size
            dist.all_gather_object(rank_rng, local_rng)
            if rank != 0:
                dist.barrier()
                continue
            model.eval()
            records = []
            with torch.no_grad():
                for val in tqdm(val_loader, desc='Validation', unit='scene', leave=False):
                    cache_path = teacher_cache.key(val) if teacher_cache else None
                    val = move(val, device)
                    val['world_points'], val['point_mask'] = target_points(val)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        t_val, teacher = cached_teacher(teacher_cache, cache_path, teacher, val, device, args.checkpoint)
                        for val_calls in stage.get('validation_calls', [stage['differentiable_calls']]):
                            out, sat_val = predict(model, val, val_calls)
                            spatial = (spatial_loss(model.matcher, sat_val['uav_patches'],
                                                    sat_val['features'], sat_val['xy'], val,
                                                    patch_size=model.patch_size, **spatial_options)
                                       if criterion.lambda_spatial else None)
                            result = criterion(out, t_val, val, spatial)
                            values = {key: float(value.detach()) for key, value in result.items()}
                            values.update(geometry_metrics(out, val))
                            baseline, _ = predict(model, val, val_calls, use_satellite=False)
                            for key, value in geometry_metrics(baseline, val).items():
                                values['original_' + key] = value
                                values['correct_minus_original_' + key] = values[key] - value
                            values.update(matching_recall(model.matcher, sat_val['uav_patches'],
                                                          sat_val['features'], sat_val['xy'], val,
                                                          patch_size=model.patch_size,
                                                          chunk_size=args.spatial_chunk_size))
                            if experiment.get('evaluate_wrong_satellite'):
                                wrong_image = wrong_satellite.image(val['satellite_dop_path'])
                                if wrong_image is not None:
                                    wrong_image = torch.nn.functional.interpolate(
                                        wrong_image[None].to(device), size=val['satellite'].shape[-2:],
                                        mode='bilinear', align_corners=False)[0]
                                    wrong_out, _ = predict(model, {**val, 'satellite': wrong_image}, val_calls)
                                    wrong_metrics = geometry_metrics(wrong_out, val)
                                    for key, value in wrong_metrics.items():
                                        values['wrong_' + key] = value
                                        values['wrong_minus_correct_' + key] = value - values[key]
                            records.append((int(val_calls), values))
            model.train()
            keep_frozen_eval(model)
            validation_results = []
            for val_calls in stage.get('validation_calls', [stage['differentiable_calls']]):
                rows = [r for c, r in records if c == val_calls]
                if not rows:
                    continue
                keys = set().union(*(row.keys() for row in rows))
                metrics = {key: sum(row[key] for row in rows if key in row) /
                           sum(key in row for row in rows) for key in keys}
                validation_results.append({'calls_per_pass': val_calls, **metrics})
                with (output / 'train.log').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({'split':'validation','step':step+1,'stage':args.stage,
                                             'calls_per_pass':val_calls,**metrics}) + '\n')
                tqdm.write(f"stage={args.stage} step={step+1} calls_per_pass={val_calls} "
                           f"train={log['total']:.4f} val={metrics['total']:.4f}")
            val_dir = output / 'val'
            val_dir.mkdir(exist_ok=True)
            (val_dir / f'step_{step + 1:06d}.json').write_text(
                json.dumps({'step': step + 1, 'stage': args.stage,
                            'results': validation_results}, indent=2) + '\n')
            reference = next((row for row in validation_results
                              if row['calls_per_pass'] == stage['differentiable_calls']), None)
            score = reference.get('geo_total') if reference else None
            improved = score is not None and math.isfinite(score) and score < best_score
            if improved:
                best_score = score
            save_state(output, model, optimizer, scheduler, step + 1, args, stage,
                       rank_rng=rank_rng, best_score=best_score, best=improved)
            dist.barrier()

    dist.destroy_process_group()


if __name__ == '__main__':
    main()
