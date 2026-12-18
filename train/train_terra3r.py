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

from .validation import (se3_xy_trajectory_error, trajectory_metrics,
                         validation_rollout, geometry_metrics, alignment_metrics,
                         average_metrics, satellite_ablation_inputs)
from .terra3r_utils import (keep_frozen_eval, load_base, uav_inputs,
                            TrainingStep, prepare_matching_labels, RandomFrameBatchSampler, window_batch, move, save_state, load_training_state,
                            configure_trainable, make_args, build_optimizer)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from terra3r.loss import Terra3RLoss
from terra3r.network import Terra3RNetwork


def module_grad_norm(module):
    gradients = [parameter.grad.detach().float().norm() for parameter in module.parameters()
                 if parameter.grad is not None]
    return float(torch.stack(gradients).norm()) if gradients else 0.


def main(default_config=None, training_step_factory=None, configure_extra=None):
    args, config = make_args(default_config)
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
                                         'loss': config['loss'], 'validation': config['validation'],
                                         'trainable': 'frozen_solver_and_geometry_heads_trainable_satellite'}, indent=2))
    dist.barrier()
    split = json.loads(Path(args.split).read_text())
    crop_options = config.get('satellite_crop', {})
    use_satellite_ablation = config['validation'].get('satellite_ablation', False)
    if use_satellite_ablation and len({Path(path).parent.name for path in split['val']}) < 2:
        raise ValueError('Wrong-satellite validation requires at least two validation scenes')
    val_base = TerraDataset(split['val'], frames=args.frames, stride=args.val_stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           crop_seed=args.seed, **crop_options,
                           )
    val_set = val_base
    if args.val_max_windows is not None:
        count = min(len(val_set), args.val_max_windows)
        indices = torch.linspace(0, len(val_set) - 1, steps=count).round().long().tolist() if count else []
        val_set = torch.utils.data.Subset(val_set, indices)
    loader_options = dict(num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=True, prefetch_factor=1, multiprocessing_context='spawn')
    val_loader_options = {**loader_options, 'persistent_workers': False}
    val_loader = DataLoader(val_set, batch_size=None, shuffle=False, **val_loader_options)
    model_config = config.get('model', {})
    if config['loss'].get('lambda_matching', 0.) and not model_config.get('matching_head'):
        raise ValueError('lambda_matching requires model.matching_head')
    model = Terra3RNetwork(**model_config)
    load_base(model, args.checkpoint)
    configure_trainable(model)
    if configure_extra is not None:
        configure_extra(model, config)
    model = model.to(device).train()
    keep_frozen_eval(model)
    loss_config = {**config['loss'], 'canonical_options': config.get('canonical'),
                   'matching_patch_size': model.patch_size,
                   # Frozen base weights do not imply a monitoring-only geometry
                   # loss: it must still train the satellite-mediated injection.
                   'monitor_geometry': bool(config['loss'].get('monitor_geometry', False))}
    criterion = Terra3RLoss(**loss_config).to(device)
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
                   else TrainingStep(model, criterion, rdd=config.get('rdd'), backprop_mode=args.backprop_mode))
    training_step = DistributedDataParallel(step_module, device_ids=[local_rank],
                                            broadcast_buffers=False, find_unused_parameters=True)
    dataset = TerraDataset(split['train'], frames=args.frames, stride=args.stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           crop_jitter_patches=args.crop_jitter_patches,
                           satellite_resize_range=args.satellite_resize_range,
                           frame_sampling=config.get('frame_sampling'), **crop_options)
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
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        measure = rank == 0 and ((step + 1) % args.log_every == 0 or
                                 (step + 1) % args.validate_every == 0 or step + 1 == args.steps)
        data_start = time.monotonic()
        samples = next_window()
        frames = len(samples[0]['frame_ids'])
        data_time_ms = (time.monotonic() - data_start) * 1000
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prepared = [move(item, device) for item in samples]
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
        cross_grad_norm = (module_grad_norm(model.refiner.uav_cross) ** 2 +
                           module_grad_norm(model.refiner.satellite_cross) ** 2) ** .5
        height_grad_norm = module_grad_norm(model.satellite_height_head)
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
                   **geometry_metrics(pred, sample), 'step': step+1,
                   **getattr(step_module, 'rollout_info', {}),
                   'solver_calls': args.solver_calls, 'frames': frames, 'batch_size_per_gpu': args.batch_size,
                   'frame_sampling': [item.get('frame_sampling', 'fixed') for item in samples],
                   'frame_sampling_metrics': [item.get('frame_sampling_metrics', {}) for item in samples],
                   'learning_rates': {group['name']: group['lr'] for group in optimizer.param_groups},
                   'lr': float(optimizer.param_groups[0]['lr']), 'grad_norm': float(grad_norm),
                   'cross_grad_norm': cross_grad_norm, 'sat_height_grad_norm': height_grad_norm,
                   'gpu_peak_bytes': torch.cuda.max_memory_allocated(device)}
            log.update(alignment_metrics(pred, sample, config.get('canonical')))
            log.update(se3_xy_trajectory_error(pred, sample))
            with (output / 'train.log').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'split': 'train', **log}) + '\n')
            progress.set_postfix(loss=f"{log['total']:.4f}", windows_s=f"{throughput:.2f}")
        if (step + 1) % args.validate_every == 0 or (step + 1) == args.steps:
            local_rng = {'torch': torch.get_rng_state(), 'python': random.getstate(),
                         'cuda': torch.cuda.get_rng_state(device)}
            rank_rng = [None] * world_size
            dist.all_gather_object(rank_rng, local_rng)
            if rank != 0:
                dist.barrier()
                continue
            # Preserve the completed optimizer step even if validation fails.
            save_state(output, model, criterion, optimizer, scheduler, step + 1, args,
                       rank_rng=rank_rng, best_score=best_score)
            model.eval()
            eval_calls = sorted(set(config['validation'].get('eval_solver_calls', [])) | {args.solver_calls})
            records = {call: [] for call in eval_calls}
            ablation_records = {name: [] for name in ('wrong', 'shuffle')} if use_satellite_ablation else {}
            with torch.no_grad():
                match_rng = torch.Generator(device=device).manual_seed(args.seed)
                for index, val in enumerate(tqdm(val_loader, desc='Validation', unit='window', leave=False)):
                    val = move(val, device)
                    variants = satellite_ablation_inputs(val_base, val, model.patch_size, args.seed + index) \
                        if use_satellite_ablation else {}
                    if variants:
                        val.pop('satellite_features', None)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        if variants:
                            val['uav_features'] = model.encode_images(val['rgb'])
                        matching = None
                        if criterion.lambda_matching:
                            matching = {'labels': prepare_matching_labels(model, val, criterion, match_rng)}
                        def ablation_metrics(prediction):
                            losses = criterion(prediction, val)
                            return {**{key: float(value) for key, value in losses.items()},
                                    **geometry_metrics(prediction, val), **trajectory_metrics(prediction, val, args.canonical_options),
                                    **alignment_metrics(prediction, val, config.get('canonical'))}
                        values_by_call, _, _ = validation_rollout(
                            model, val, eval_calls, None, ablation_metrics,
                            uav_inputs, baseline_call=args.solver_calls, matching=matching)
                        for call in eval_calls:
                            records[call].append(values_by_call[call])
                        for name, image in variants.items():
                            val['satellite'] = image
                            controls, _, _ = validation_rollout(
                                model, val, [args.solver_calls], None, ablation_metrics,
                                uav_inputs, baseline_call=args.solver_calls, matching=matching)
                            ablation_records[name].append(controls[args.solver_calls])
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
            val_dir = output / 'val'
            val_dir.mkdir(exist_ok=True)
            report = {'step': step + 1, 'results': validation_results}
            if ablation_records and records[args.solver_calls]:
                correct = records[args.solver_calls]
                satellite_metrics = {
                    'correct': next(row for row in validation_results
                                    if row['solver_calls'] == args.solver_calls),
                    **{name: average_metrics(rows) for name, rows in ablation_records.items()},
                }
                rmse = 'camera_trajectory_satellite_xy_rmse_m'
                gaps = {}
                for name, rows in ablation_records.items():
                    differences = [other[rmse] - reference[rmse]
                                   for other, reference in zip(rows, correct)
                                   if rmse in other and rmse in reference
                                   and math.isfinite(other[rmse]) and math.isfinite(reference[rmse])]
                    gaps[name] = {'paired_windows': len(differences),
                                  'correct_wins': sum(value > 0 for value in differences),
                                  'mean_rmse_increase_m': sum(differences) / len(differences) if differences else None}
                ablation = {'solver_calls': args.solver_calls, 'windows': len(correct),
                            'conditions': satellite_metrics, 'paired_xy_rmse': gaps}
                report['satellite_ablation'] = ablation
                with (output / 'train.log').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({'split': 'validation_satellite_ablation', 'step': step + 1,
                                             **ablation}) + '\n')
                scores = ', '.join(f'{name}={metrics[rmse]:.3f} m' for name, metrics in satellite_metrics.items()
                                   if rmse in metrics)
                tqdm.write(f'step={step+1} satellite ablation solver_calls={args.solver_calls} {scores}')
            (val_dir / f'step_{step + 1:06d}.json').write_text(json.dumps(report, indent=2) + '\n')
            score = next((row['total'] for row in validation_results
                          if row['solver_calls'] == args.solver_calls), None)
            improved = score is not None and math.isfinite(score) and score < best_score
            if improved:
                best_score = score
                save_state(output, model, criterion, optimizer, scheduler, step + 1, args,
                           rank_rng=rank_rng, best_score=best_score, best=True)
            dist.barrier()

    dist.destroy_process_group()


if __name__ == '__main__':
    main()
