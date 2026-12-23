"""Jointly train UAV geometry and satellite alignment on MovingDrone."""
import json
import math
import os
import random
import time
from datetime import datetime
from functools import partial
from itertools import islice
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm.auto import tqdm

from dataloader import TerraDataset
from terra3r.loss import Terra3RLoss
from terra3r.network import Terra3RNetwork
from .terra3r_utils import (RandomFrameBatchSampler, TrainingStep, build_optimizer, configure_trainable,
                            initialize_model_weights, keep_frozen_eval, load_base, load_training_state, make_args,
                            move, save_state, window_batch)
from .validation import alignment_metrics, geometry_metrics, run_validation, se3_xy_trajectory_error


def training_batches(loader, sampler, start, seed, window):
    """Pair batches of similar tile counts across ranks, including after resume."""
    epoch, offset = divmod(start, len(loader))
    while True:
        sampler.set_epoch(epoch)
        rng = random.Random(seed + epoch)
        # Skip complete groups before image decoding, preserving the group's shuffle sequence.
        skip = offset - offset % window
        loader.batch_sampler.skip_batches = skip
        for _ in range(skip // window):
            rng.shuffle(list(range(window)))
        offset -= skip
        batches = iter(loader)
        while group := list(islice(batches, window)):
            if window > 1:
                group.sort(key=lambda batch: sum(len(sample['tile_slots']) for sample in batch))
                rng.shuffle(group)  # Same permutation on every rank.
            while group:
                batch = group.pop()
                if offset:
                    offset -= 1
                else:
                    yield batch
        epoch += 1


def streaming_stage(args, completed):
    return bool(getattr(args, 'stream_windows', 0)) and completed >= args.noise_steps


def make_loaders(args, start, rank, world_size):
    split = json.loads(Path(args.split).read_text())
    data = dict(frames=args.frames, image_size=args.image_size, crop_max_side=args.crop_max_side,
                crop_seed=args.seed, **args.satellite_crop)
    options = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers:
        options.update(prefetch_factor=1, multiprocessing_context='spawn')
    if streaming_stage(args, start):
        from .streaming import stream_batches
        return stream_batches(args, split['train'], start - args.noise_steps, options), None
    train = TerraDataset(split['train'], stride=args.stride,
                         tile_expand_prob=getattr(args, 'tile_expand_prob', 0.), **data)
    sampler = DistributedSampler(train, shuffle=True, seed=args.seed)
    batches = RandomFrameBatchSampler(sampler, args.batch_size, args.min_frames or args.frames,
                                      args.frames, args.seed + rank)
    loader = DataLoader(train, batch_sampler=batches, collate_fn=window_batch,
                        persistent_workers=args.num_workers > 0, **options)
    window = args.tile_balance_window if world_size > 1 else 1
    windows = training_batches(loader, sampler, start, args.seed, max(1, window))
    val_loader = None
    if getattr(args, 'satellite_ablation', False) and len({Path(p).parent.name for p in split['val']}) < 2:
        raise ValueError('Wrong-satellite validation requires at least two validation scenes')
    if rank == 0:
        val = TerraDataset(split['val'], stride=args.val_stride, **data)
        if args.val_max_windows is not None:
            count = min(len(val), args.val_max_windows)
            val = Subset(val, torch.linspace(0, len(val) - 1, steps=count).round().long().tolist())
        val_loader = DataLoader(val, batch_size=None, **options)
    return windows, val_loader


def module_grad_norm(*modules):
    norms = [p.grad.detach().float().norm() for m in modules for p in m.parameters() if p.grad is not None]
    return torch.stack(norms).norm() if norms else 0.


def peak_memory(device, world_size):
    peak = torch.cuda.max_memory_allocated(device)
    peaks = [peak]
    if world_size > 1:
        gathered = torch.empty(world_size, device=device, dtype=torch.long)
        dist.all_gather_into_tensor(gathered, gathered.new_tensor(peaks))
        if dist.get_rank() == 0:
            peaks = gathered.tolist()
    return dict(gpu_peak_bytes=peak, gpu_peak_gib_by_rank=[round(n / 2**30, 2) for n in peaks])


@torch.no_grad()
def training_metrics(pred, losses, samples, args, optimizer, events):
    sample = samples[-1]
    times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    rates = {group['name']: group['lr'] for group in optimizer.param_groups}
    if 'clip' in sample:
        metrics = dict(frames=8 if 'window' in sample else 6 * sample['stream'].index + 2)
    else:
        metrics = dict(frames=len(sample['frame_ids']), **geometry_metrics(pred, sample),
                       **alignment_metrics(pred, sample, args.canonical_options),
                       **se3_xy_trajectory_error(pred, sample))
    return {**{k: float(v) for k, v in losses.items()}, **metrics,
            'forward_time_ms': times[0], 'backward_time_ms': times[1], 'optimizer_time_ms': times[2],
            'batch_size_per_gpu': len(samples),
            'learning_rates': rates, 'lr': optimizer.param_groups[0]['lr']}


def main(default_config=None):
    args, config = make_args(default_config)
    output = Path(__file__).resolve().parents[1] / args.output
    if not args.resume and output.exists() and any(output.iterdir()):
        raise ValueError(f'Output directory is not empty: {output}. Choose a new --output or use --resume')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group(backend='nccl')
    rank, world_size = dist.get_rank(), dist.get_world_size()
    deadline = datetime.fromisoformat(args.stop_at).timestamp() if getattr(args, 'stop_at', None) else None
    if deadline and world_size != 1:
        raise ValueError('Wall-clock stop requires single-GPU training')
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        resolved = dict(args=vars(args), model=args.model, loss=config['loss'], validation=config['validation'],
                        trainable='frozen_solver_trainable_satellite_and_geometry_heads')
        (output / 'resolved_config.json').write_text(json.dumps(resolved, indent=2))

    def write_log(record):
        with (output / 'train.log').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record) + '\n')

    model = Terra3RNetwork(**args.model)
    if not args.resume:
        load_base(model, args.checkpoint)
    if args.init_training_checkpoint:
        loaded = initialize_model_weights(args.init_training_checkpoint, model)
        if rank == 0:
            print(f"Initialized from {args.init_training_checkpoint}: {loaded['loaded']} tensors, "
                  f"{len(loaded['skipped'])} skipped")
    configure_trainable(model)
    model.to(device).train()
    keep_frozen_eval(model)
    criterion = Terra3RLoss(**config['loss'], canonical_options=args.canonical_options,
                            patch_size=model.patch_size).to(device)
    optimizer, params = build_optimizer(model, criterion, args)

    def schedule(step):
        warmup = min((step + 1) / max(args.warmup, 1), 1.)
        return getattr(args, 'lr_factor', 1.) * warmup * .5 * (1. + math.cos(math.pi * step / max(args.steps, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start, best_score = 0, float('inf')
    if args.resume:
        start, best_score = load_training_state(args.resume, model, criterion, optimizer, scheduler, args, rank)
        if streaming_stage(args, start):
            for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
                group['lr'] = base_lr * schedule(start)
        # A new output directory tracks its own best score when the objective changes.
        if Path(args.resume).resolve().parent != output.resolve():
            best_score = float('inf')

    module = TrainingStep(model, criterion, args)
    train = module
    if world_size > 1:
        train = DistributedDataParallel(module, device_ids=[device.index], broadcast_buffers=False,
                                        gradient_as_bucket_view=True, find_unused_parameters=True)
    streaming = streaming_stage(args, start)
    windows, val_loader = make_loaders(args, start, rank, world_size)
    if streaming:
        from .streaming import validate_stream
        if rank == 0 and not (output / 'stream_val' / f'step_{start:06d}.json').exists():
            model.eval()
            validate_stream(model, args, start, output, write_log)
            model.train()
            keep_frozen_eval(model)
        dist.barrier()
    progress = tqdm(range(start, args.steps), initial=start, total=args.steps, desc='Terra3R', disable=rank != 0)
    last_time = time.monotonic()
    processed = 0
    for step in progress:
        number = step + 1
        stopping = deadline is not None and time.time() >= deadline
        switching = not streaming and streaming_stage(args, number)
        validate = switching or number % args.validate_every == 0 or number == args.steps or stopping
        log_step = number % args.log_every == 0 or validate
        measure = rank == 0 and log_step
        if step == start or step % args.log_every == 0 or step % args.validate_every == 0:
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        data_start = time.monotonic()
        batch = next(windows)
        data_ms = (time.monotonic() - data_start) * 1000
        samples = [move(item, device) for item in batch]
        if measure:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred, losses = train(samples, step)
        processed += module.rollout_info.get('clip_windows', len(samples))
        if measure:
            events[1].record()
        losses['total'].backward()
        if measure:
            events[2].record()
            module.rollout_info.update(gravity_grad_norm=float(module_grad_norm(model.gravity_head)),
                                       scale_grad_norm=float(module_grad_norm(model.scale_head)))
            if streaming:
                module.rollout_info['history_grad_norm'] = float(module_grad_norm(model.satellite_encoder.history_proj))
            if model.confidence is not None:
                module.rollout_info['conf_grad_norm'] = float(module_grad_norm(model.confidence))
            cross_norm = module_grad_norm(model.refiner.uav_cross, model.refiner.satellite_cross)
            height_norm = module_grad_norm(model.satellite_height_head)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if measure:
            events[3].record()
        if log_step:
            peaks = peak_memory(device, world_size)
            module.adjust_cache(peaks['gpu_peak_bytes'])
        if measure:
            events[3].synchronize()
            now = time.monotonic()
            speed = processed * world_size / (now - last_time)
            last_time, processed = now, 0
            metrics = training_metrics(pred, losses, samples, args, optimizer, events)
            write_log(dict(split='train', step=number, stage='stream_sim3' if streaming else 'noisy_prior',
                           windows_per_second=speed, data_time_ms=data_ms,
                           solver_calls=module.rollout_info['train_solver_calls'], grad_norm=float(grad_norm),
                           cross_grad_norm=float(cross_norm), sat_height_grad_norm=float(height_norm),
                           **metrics, **module.rollout_info, **peaks))
            progress.set_postfix(loss=f"{metrics['total']:.4f}", windows_s=f"{speed:.2f}")
        del pred, losses, samples, batch
        if not validate:
            continue

        if switching:
            from .streaming import validate_stream
            # The completed noise checkpoint starts the stream sampler at clip zero.
            streaming = True
            best_score = float('inf')
            del windows, val_loader
            windows, val_loader = make_loaders(args, number, rank, world_size)
        optimizer.zero_grad(set_to_none=True)
        rank_rng = [None] * world_size
        dist.all_gather_object(rank_rng, dict(torch=torch.get_rng_state(), python=random.getstate(),
                                              cuda=torch.cuda.get_rng_state(device)))
        if rank == 0:
            save = partial(save_state, output, model, criterion, optimizer, scheduler, number, args, rank_rng)
            save(best_score=best_score)
            model.eval()
            criterion.eval()
            if val_loader is not None:
                score = run_validation(model, criterion, val_loader, args, number, output, write_log)
            if streaming:
                score = validate_stream(model, args, number, output, write_log)
            criterion.train()
            model.train()
            keep_frozen_eval(model)
            if score is not None and math.isfinite(score) and score < best_score:
                best_score = score
                save(best_score=score, best=True)
        dist.barrier()
        if stopping or (deadline is not None and time.time() >= deadline):
            break
        last_time = time.monotonic()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
