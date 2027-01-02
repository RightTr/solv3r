"""Jointly train UAV geometry and satellite alignment on MovingDrone."""
import json
import math
import os
import random
import time
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from tqdm.auto import tqdm

from terra3r.loss import Terra3RLoss
from terra3r.network import Terra3RNetwork
from .terra3r_utils import (TrainingStep, build_optimizer, configure_trainable,
                            keep_frozen_eval, load_base, load_training_state, make_args,
                            save_state)
from .streaming import training_clips, validation_windows, validate_stream
from .validation import run_validation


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
def training_metrics(losses, optimizer, events):
    times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    rates = {group['name']: group['lr'] for group in optimizer.param_groups}
    return {**{k: float(v) for k, v in losses.items()},
            'forward_time_ms': times[0], 'backward_time_ms': times[1], 'optimizer_time_ms': times[2],
            'batch_size_per_gpu': 1,
            'learning_rates': rates, 'lr': optimizer.param_groups[0]['lr']}


def lr_multiplier(args, base_lr, step):
    if args.noise_steps is not None and step >= args.noise_steps:
        return args.stage2_lr / base_lr
    warmup = min((step + 1) / max(args.warmup, 1), 1.)
    return warmup * .5 * (1. + math.cos(math.pi * step / max(args.steps, 1)))


def main():
    args, config = make_args()
    output = Path(__file__).resolve().parents[1] / args.output
    if not args.resume and output.exists() and any(output.iterdir()):
        raise ValueError(f'Output directory is not empty: {output}. Choose a new --output or use --resume')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group(backend='gloo' if int(os.environ['WORLD_SIZE']) == 1 else 'nccl')
    rank, world_size = dist.get_rank(), dist.get_world_size()
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    def write_log(record):
        with (output / 'train.log').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record) + '\n')

    model = Terra3RNetwork(**args.model)
    if not args.resume:
        load_base(model, args.checkpoint)
    if hasattr(model.alignment_head, "yaw_head") and not hasattr(model.alignment_head, "prior_read"):
        model.alignment_head.enable_prior()
    if getattr(args, 'view_xy', False) and not hasattr(model.alignment_head, 'xy_read'):
        model.alignment_head.enable_view_xy(model.refiner)
    joint = getattr(args, 'joint_source', None)
    if joint and hasattr(model.alignment_head, 'yaw_head'):
        model.alignment_head.enable_joint_xy_yaw(None if args.resume else joint)
    if getattr(args, 'fused_read', False) and not hasattr(model.alignment_head, 'xy_match_read'):
        model.alignment_head.enable_fused_read()
    registration = getattr(args, 'registration_source', None)
    if registration and not hasattr(model.alignment_head, 'registration'):
        model.alignment_head.enable_registration(None if args.resume else registration)
    configure_trainable(model)
    correction = getattr(args, 'registration_correction', False)
    if correction:
        for decoder in (model.ray_head, model.depth_head, model.camera_head, model.ray_embed):
            decoder.requires_grad_(False)
    response_xy = getattr(args, 'response_xy', False)
    if response_xy:
        head = model.alignment_head
        if not hasattr(head, 'xy_view_skip'):
            head.enable_response_xy()
        model.requires_grad_(False)
        head.xy_read.requires_grad_(True)
        head.xy_head.requires_grad_(True)
        head.xy_gates.requires_grad_(True)
    model.to(device).train(not response_xy)
    keep_frozen_eval(model)
    criterion = Terra3RLoss(**config['loss'], canonical_options=args.canonical_options,
                            patch_size=model.patch_size).to(device)
    optimizer, params = build_optimizer(model, args)

    schedules = [partial(lr_multiplier, args, group['lr']) for group in optimizer.param_groups]
    start = 0 if args.resume else int(getattr(args, 'start_step', 0))
    if start:
        for group in optimizer.param_groups:
            group['initial_lr'] = group['lr']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedules, last_epoch=start - 1)
    best_score = float('inf')
    if args.resume:
        start, best_score = load_training_state(args.resume, model, criterion, optimizer, scheduler, args, rank)
        for group, base_lr, schedule in zip(optimizer.param_groups, scheduler.base_lrs, schedules):
            group['lr'] = base_lr * schedule(start)
        # A new output directory tracks its own best score when the objective changes.
        if Path(args.resume).resolve().parent != output.resolve():
            best_score = float('inf')

    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        resolved = dict(args=vars(args), model=args.model, loss=config['loss'], validation=config['validation'],
                        update_unit='window', trainable='registration_and_satellite_alignment' if correction else ('xy_only' if response_xy else 'regression_matching_then_streaming'))
        (output / 'resolved_config.json').write_text(json.dumps(resolved, indent=2))

    module = TrainingStep(model, criterion, args)
    train = module
    if world_size > 1:
        # Crop labels are built on CPU. TrainingStep transfers each window after cropping.
        train = DistributedDataParallel(module, device_ids=None, broadcast_buffers=False,
                                        gradient_as_bucket_view=True, find_unused_parameters=True)
    # Keep the original LR schedule when stopping a short ablation early.
    end = min(args.steps, getattr(args, 'stop_at', args.steps))
    progress = tqdm(range(start, end), initial=start, total=end, desc='Terra3R', disable=rank != 0)
    last_time = time.monotonic()
    processed = 0
    for step in progress:
        number = step + 1
        streaming = step >= args.noise_steps
        if step in (start, args.noise_steps):
            clips = training_clips(args, 0 if step == start and not args.resume and not streaming else step)
        if step == args.noise_steps:
            best_score = float('inf')
        validate = ((response_xy or joint) and number == 50) or number % args.validate_every == 0 or number in (args.noise_steps, end)
        log_step = number % args.log_every == 0 or validate or step == start
        measure = rank == 0 and log_step
        if step == start or step % args.log_every == 0 or step % args.validate_every == 0:
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        data_start = time.monotonic()
        sample = next(clips)
        data_ms = (time.monotonic() - data_start) * 1000
        if measure:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            losses = train(sample)
        processed += 1
        if measure:
            events[1].record()
        losses['total'].backward()
        if measure:
            events[2].record()
        if measure and not response_xy:
            names = ['scale_head', 'xy_head']
            if hasattr(model.alignment_head, 'agl_head'):
                names.append('agl_head')
            if correction:
                names.append('registration')
            for name in names:
                head = getattr(model.alignment_head, name)
                losses[name + '_grad_norm'] = torch.stack([
                    p.grad.detach().norm() for p in head.parameters() if p.grad is not None]).norm()
            losses['up_aux_grad_norm'] = model.alignment_head.up_aux_head.weight.grad.detach().norm()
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
            metrics = training_metrics(losses, optimizer, events)
            write_log(dict(split='train', step=number, stage='stage2_streaming' if streaming else 'stage1_regression_matching',
                           windows_per_second=speed, data_time_ms=data_ms,
                           solver_calls=args.solver_calls, grad_norm=float(grad_norm),
                           **metrics, **module.rollout_info, **peaks))
            progress.set_postfix(loss=f"{metrics['total']:.4f}", windows_s=f"{speed:.2f}")
        del losses, sample
        if not validate and number % 250:
            continue

        optimizer.zero_grad(set_to_none=True)
        rank_rng = [None] * world_size
        dist.all_gather_object(rank_rng, dict(torch=torch.get_rng_state(), python=random.getstate(),
                                              cuda=torch.cuda.get_rng_state(device)))
        if rank == 0:
            save = partial(save_state, output, model, criterion, optimizer, scheduler, number, args, rank_rng)
            save(best_score=best_score)
        if not validate:
            dist.barrier()
            continue
        if rank == 0:
            model.eval()
            if streaming:
                score = validate_stream(model, args, number, output, write_log)
                if getattr(args, 'view_xy', False):
                    run_validation(model, criterion, validation_windows(args), args, number, output, write_log)
            else:
                score = run_validation(model, criterion, validation_windows(args), args, number, output, write_log)
            model.train(not response_xy)
            keep_frozen_eval(model)
            if score is not None and math.isfinite(score) and score < best_score:
                best_score = score
                save(best_score=score, best=True)
            if number == args.noise_steps:
                boundary = output / f'stage1_step_{number:06d}.pt'
                boundary.unlink(missing_ok=True)
                boundary.hardlink_to(output / 'latest.pt')
        dist.barrier()
        last_time = time.monotonic()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
