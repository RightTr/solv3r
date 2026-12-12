"""Jointly train UAV geometry and satellite alignment on MovingDrone."""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from .cache import FeatureCache
from .validation import (WrongSatellite, se3_xy_trajectory_error, trajectory_metrics,
                         validation_rollout, calibrate_adaptive, geometry_metrics, alignment_metrics,
                         average_metrics, wrong_uav_dsm_metrics, DEFAULT_ADAPTIVE)
from .terra3r_utils import (keep_frozen_eval, load_base, uav_inputs, predict, prepare_matching,
                            TrainingStep, RandomFrameBatchSampler, window_batch, move, save_state, load_training_state,
                            configure_alignment, make_args, initialize_checkpoint, build_optimizer)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from terra3r.loss import Terra3RLoss
from terra3r.network import Terra3RNetwork


def main(default_config=None, training_step_factory=None, configure_extra=None, require_init=False):
    args, config = make_args(default_config)
    if require_init and not (args.init_checkpoint or args.resume):
        raise ValueError('Supply --init-checkpoint with a joint Terra3R checkpoint, or --resume')
    if args.resume and args.init_checkpoint:
        raise ValueError('Use either --resume or --init-checkpoint')
    output = Path(args.output)
    if not output.is_absolute():
        output = Path(__file__).resolve().parent.parent / output
    if not args.resume and output.exists() and any(output.iterdir()):
        raise ValueError(f'Canonical output directory is not empty: {output}; choose a new --output or use --resume')
    from dataloader import TerraDataset
    world_size = int(os.environ['WORLD_SIZE'])
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')
    device = torch.device('cuda', local_rank)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'resolved_config.json').write_text(json.dumps({'args': vars(args), 'model': config.get('model', {}),
                                         'loss': config['loss'], 'dsm': config.get('dsm'),
                                         'satellite_trainable': config.get('satellite_trainable', {})}, indent=2))
    dist.barrier()
    split = json.loads(Path(args.split).read_text())
    val_set = TerraDataset(split['val'], frames=args.frames, stride=args.val_stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           dsm=config.get('dsm'))
    if args.val_max_windows is not None:
        count = min(len(val_set), args.val_max_windows)
        indices = torch.linspace(0, len(val_set) - 1, steps=count).round().long().tolist() if count else []
        val_set = torch.utils.data.Subset(val_set, indices)
    loader_options = dict(num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=True, prefetch_factor=2, multiprocessing_context='spawn')
    val_loader = DataLoader(val_set, batch_size=None, shuffle=False, **loader_options)
    wrong_satellite = WrongSatellite(val_set) if rank == 0 else None
    model_config = config.get('model', {})
    model = Terra3RNetwork(**{**model_config, 'matching_mode': args.matching_mode})
    load_base(model, args.checkpoint)
    initialize_checkpoint(model, args, rank)
    configure_alignment(model, args.freeze_uav,
                        config.get('satellite_trainable'), args.train_all_except_dino, args.freeze_decoder, args.train_solver)
    if configure_extra is not None:
        configure_extra(model, config)
    if args.dsm_only:
        model.requires_grad_(False)
        model.dsm_head.requires_grad_(True)
    model = model.to(device).train()
    keep_frozen_eval(model)
    loss_config = {**config['loss'], 'canonical_options': config.get('canonical'),
                   'monitor_geometry': args.freeze_uav and not args.train_all_except_dino}
    criterion = Terra3RLoss(**loss_config).to(device)
    feature_cache = FeatureCache(args.feature_cache, args.checkpoint, 'bf16')
    optimizer, params = build_optimizer(model, criterion, args)
    def schedule(step):
        warmup = min((step + 1) / max(args.warmup, 1), 1.)
        decay = .5 * (1. + math.cos(math.pi * step / max(args.steps, 1)))
        return warmup * decay
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start = 0
    best_score = float('inf')
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        load_training_state(state, model, criterion, optimizer, scheduler, args)
        start = int(state['step'])
        best_score = state.get('best_score', float('inf'))
        rng = state['rank_rng'][rank]
        torch.set_rng_state(rng['torch'].cpu())
        random.setstate(rng['python'])
        torch.cuda.set_rng_state(rng['cuda'].cpu(), device)
    step_module = (training_step_factory(model, criterion, config) if training_step_factory
                   else TrainingStep(model, criterion, rdd=config.get('rdd')))
    training_step = DistributedDataParallel(step_module, device_ids=[local_rank],
                                            broadcast_buffers=False, find_unused_parameters=True)
    feature_cache.bind(model)
    dataset = TerraDataset(split['train'], frames=args.frames, stride=args.stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           crop_jitter_patches=args.crop_jitter_patches,
                           satellite_resize_range=args.satellite_resize_range, dsm=config.get('dsm'),
                           frame_sampling=config.get('frame_sampling'))
    sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed)
    batch_sampler = RandomFrameBatchSampler(sampler, args.batch_size, args.min_frames or args.frames,
                                            args.frames, args.seed + rank)
    loader = DataLoader(dataset, batch_sampler=batch_sampler, collate_fn=window_batch, **loader_options)
    epoch, offset = divmod(start, len(loader))
    sampler.set_epoch(epoch)
    iterator = iter(loader)
    for _ in range(offset):
        next(iterator)

    def next_window():
        nonlocal iterator, epoch
        try:
            return next(iterator)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            iterator = iter(loader)
            return next(iterator)
    progress = tqdm(range(start, args.steps), initial=start, total=args.steps,
                    desc="Terra3R", unit='step', disable=rank != 0)
    last_log_time, last_log_step = time.monotonic(), start
    cache_hits = cache_lookups = 0
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        measure = rank == 0 and ((step + 1) % args.log_every == 0 or
                                 (step + 1) % args.validate_every == 0 or step + 1 == args.steps)
        data_start = time.monotonic()
        samples = next_window()
        frames = len(samples[0]['frame_ids'])
        data_time_ms = (time.monotonic() - data_start) * 1000
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prepared = []
            for item in samples:
                feature_paths = {'uav_features': feature_cache.key(item, 'uav'),
                                 'satellite_features': feature_cache.key(item, 'satellite')}
                sample = move(item, device)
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
                prepared.append(sample)
            if measure:
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                events[0].record()
            pred, losses = training_step(prepared, args.solver_calls)
            sample = prepared[-1]
            if measure:
                events[1].record()
            losses['total'].backward()
            if measure:
                events[2].record()
        loss_sums = {key: value.detach() for key, value in losses.items()}
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if measure:
            events[3].record()
            events[3].synchronize()
            now = time.monotonic()
            throughput = (step + 1 - last_log_step) * world_size * len(prepared) / (now - last_log_time)
            last_log_time, last_log_step = now, step + 1
            log = {**{key: float(value) for key, value in loss_sums.items()},
                   'windows_per_second': throughput, 'data_time_ms': data_time_ms,
                   'forward_time_ms': events[0].elapsed_time(events[1]),
                   'backward_time_ms': events[1].elapsed_time(events[2]),
                   'optimizer_time_ms': events[2].elapsed_time(events[3]),
                   'cache_hit_rate': cache_hits / max(cache_lookups, 1), **geometry_metrics(pred, sample), 'step': step+1,
                   **getattr(step_module, 'rollout_info', {}),
                   'solver_calls': args.solver_calls, 'frames': frames, 'batch_size_per_gpu': args.batch_size,
                   'frame_sampling': [item.get('frame_sampling', 'fixed') for item in samples],
                   'matching_mode': args.matching_mode,
                   'frame_sampling_metrics': [item.get('frame_sampling_metrics', {}) for item in samples],
                   'learning_rates': {group['name']: group['lr'] for group in optimizer.param_groups},
                   'lr': float(optimizer.param_groups[0]['lr']), 'grad_norm': float(grad_norm),
                   'gpu_peak_bytes': torch.cuda.max_memory_allocated(device)}
            log.update(alignment_metrics(pred, sample, config.get('canonical')))
            log.update(se3_xy_trajectory_error(pred, sample))
            log['sat_cross_gate'] = float(model.refiner.cross_gate.tanh().detach())
            if model.uav_satellite_injection is not None:
                log['uav_cross_gate'] = float(model.uav_satellite_injection.gate.tanh().detach())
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
            eval_calls = config['validation'].get('eval_solver_calls', [args.solver_calls])
            adaptive_options = config['validation'].get('adaptive', DEFAULT_ADAPTIVE)
            records = {call: [] for call in eval_calls}
            convergence_windows = []
            ablation_records = {'correct': [], 'wrong': [], 'shuffle': []}
            wrong_uav_records, donor_uav = [], None
            with torch.no_grad():
                for val_index, val in enumerate(tqdm(val_loader, desc='Validation', unit='scene', leave=False)):
                    val = move(val, device)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        val_calls = args.solver_calls
                        labels = prepare_matching(model, val, criterion) if criterion.lambda_matching else None
                        def ablation_metrics(prediction):
                            losses = criterion(prediction, val)
                            return {**{key: float(value) for key, value in losses.items()},
                                    **geometry_metrics(prediction, val), **trajectory_metrics(prediction, val, args.canonical_options),
                                    **alignment_metrics(prediction, val, config.get('canonical'))}
                        values_by_call, trace, outputs = validation_rollout(
                            model, val, eval_calls, adaptive_options, ablation_metrics, labels,
                            uav_inputs, baseline_call=val_calls)
                        for call in eval_calls:
                            records[call].append(values_by_call[call])
                        convergence_windows.append({'sequence': val['sequence'], 'trace': trace,
                                                    'values': values_by_call})
                        out = outputs[val_calls]
                        ablation_records['correct'].append(values_by_call[val_calls])
                        if criterion.lambda_dsm_centered:
                            if (donor_uav is not None and donor_uav[0] != val['sequence']
                                    and donor_uav[1].shape == out['uav_features'].shape):
                                wrong_uav_records.append(
                                    wrong_uav_dsm_metrics(model, val, out, donor_uav[1], val_calls))
                            donor_uav = (val['sequence'], out['uav_features'].detach())
                        shared_val = {**val, 'uav_features': out['uav_features']}
                        donor = wrong_satellite.image(val['satellite_dop_path'])
                        if donor is not None:
                            wrong_image = torch.nn.functional.interpolate(
                                donor[None].to(device), size=val['satellite'].shape[-2:],
                                mode='bilinear', align_corners=False)[0]
                            wrong_out = predict(model, {**shared_val, 'satellite': wrong_image}, val_calls,
                                                matching=labels)
                            ablation_records['wrong'].append(ablation_metrics(wrong_out))
                        # Shuffle content among spatial patch slots; positional encodings stay fixed.
                        raw = out['satellite_features']
                        generator = torch.Generator(device='cpu').manual_seed(args.seed + val_index)
                        permutation = torch.randperm(len(raw), generator=generator).to(raw.device)
                        shuffled_val = {**shared_val, 'satellite_features': raw[permutation].unsqueeze(0)}
                        shuffled_out = predict(model, shuffled_val, val_calls, matching=labels)
                        ablation_records['shuffle'].append(ablation_metrics(shuffled_out))
            model.train()
            keep_frozen_eval(model)
            validation_results = []
            for call, rows in records.items():
                if not rows:
                    continue
                metrics = average_metrics(rows)
                validation_results.append({'solver_calls': call, **metrics})
                with (output / 'train.log').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({'split': 'validation', 'step': step + 1,
                                             'solver_calls': call, **metrics}) + '\n')
                tqdm.write(f"step={step+1} solver_calls={call} train={log['total']:.4f} val={metrics['total']:.4f}")
            adaptive_result = calibrate_adaptive(convergence_windows, adaptive_options)
            with (output / 'train.log').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'split': 'validation_adaptive', 'step': step + 1,
                                         **adaptive_result}) + '\n')
            ablations = {}
            for name, condition_rows in ablation_records.items():
                ablations[name] = {'windows': len(condition_rows), **average_metrics(condition_rows)}
            if criterion.lambda_dsm_centered:
                ablations['wrong_uav'] = {'windows': len(wrong_uav_records), **average_metrics(wrong_uav_records)}
            with (output / 'train.log').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'split': 'validation_satellite_ablation', 'step': step + 1,
                                         'conditions': ablations}) + '\n')
            val_dir = output / 'val'
            val_dir.mkdir(exist_ok=True)
            (val_dir / f'step_{step + 1:06d}.json').write_text(
                json.dumps({'step': step + 1, 'results': validation_results,
                            'satellite_ablation': ablations, 'adaptive': adaptive_result,
                            'convergence_windows': convergence_windows}, indent=2) + '\n')
            baseline_rows = records.get(args.solver_calls, [])
            score = average_metrics(baseline_rows)['total'] if baseline_rows else None
            improved = score is not None and math.isfinite(score) and score < best_score
            if improved:
                best_score = score
            save_state(output, model, criterion, optimizer, scheduler, step + 1, args,
                       rank_rng=rank_rng, best_score=best_score, best=improved)
            dist.barrier()

    dist.destroy_process_group()


if __name__ == '__main__':
    main()
