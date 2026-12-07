"""Joint Terra3R training on MovingDrone scene windows."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from .cache import FeatureCache
from .validation import WrongSatellite
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from solv3r.model import remap_checkpoint
from terra3r.loss import Terra3RLoss
from terra3r.loss.satellite import target_points
from terra3r.loss.relative_pose import trajectory_metrics
from terra3r.loss.geometry import geometry_loss
from terra3r.loss.matching import matching_labels
from terra3r.network import Terra3RNetwork
from terra3r.network.canonical import canonicalize_geometry
from terra3r.network.sah import project_to_satellite, satellite_xy_to_uv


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
    expected = {key for key in model.state_dict() if key.startswith(
        ('encoder.', 'block.', 'ray_head.', 'depth_head.', 'camera_head.'))
        or key in ('camera_token', 'register_token')}
    missing, unexpected = expected - state.keys(), state.keys() - expected
    if missing or unexpected:
        raise RuntimeError(f'Base checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}')
    model.load_state_dict(state, strict=False)
    model.refiner.initialize_from(model.block)
    model.satellite_encoder.backbone.load_state_dict(model.encoder.state_dict())


def uav_inputs(model, sample):
    images = sample['rgb']
    _, _, h, w = images.shape
    with torch.no_grad():
        features = sample.get('uav_features')
        if features is None:
            features = model.encode_images(images)
        x0 = torch.cat((model.view_tokens(len(images)), features), 1).float()
        pos = model.rope_positions(len(images), h, w, images.device)
    return features, x0, pos, h, w


def predict(model, sample, steps=16, on_refinement=None, matching=None, stage=1):
    """Run the joint solver and decode UAV geometry and alignment."""
    features, x0, pos, h, w = uav_inputs(model, sample)
    sat_features = sample.get('satellite_features')
    if sat_features is None:
        with torch.no_grad():
            encoder = model.satellite_encoder
            sat_features = encoder.backbone((sample['satellite'][None] - encoder._mean) / encoder._std)
    def decode(state, geo_state):
        return {**model.decode(state, h, w, pos), 'geo_state': geo_state}

    callback = (lambda step, state, geo: on_refinement(step, decode(state, geo))) if on_refinement else None
    sat = model.encode_satellite(sample['satellite'][None], features=sat_features)
    z, geo = model.solve(x0, pos, sat, calls=steps, on_refinement=callback, matching=matching, stage=stage)
    decoded = decode(z, geo)
    return {**decoded, 'uav_features': features, 'satellite_features': sat_features[0]}


def predict_uav_only(model, sample, steps=16, block=None):
    _, x0, pos, h, w = uav_inputs(model, sample)
    z = model.solve_uav_only(x0, pos, calls=steps, block=block)
    return model.decode(z, h, w, pos)


def training_frames(step, args):
    """Choose the same window length on every rank without consuming training RNG."""
    if args.stage == 1 or args.fixed_frames:
        return args.frames
    phases = args.frame_schedule
    phase = next((entry for entry in reversed(phases) if step >= entry['start']), phases[0])
    draw = random.Random(args.seed + step).random()
    cumulative = 0.
    for frames, probability in zip(phase['frames'], phase['probabilities']):
        cumulative += probability
        if draw < cumulative:
            return frames
    return phase['frames'][-1]


def prepare_matching(model, sample, criterion):
    grid = tuple(size // model.patch_size for size in sample['satellite'].shape[-2:])
    labels = matching_labels(sample, model.patch_size, grid, model.patch_start_idx,
                             max_queries=criterion.matching_queries,
                             overlap_threshold=criterion.matching_overlap_threshold,
                             min_valid_fraction=criterion.matching_min_valid_fraction,
                             negative_margin_patches=criterion.matching_negative_margin_patches)
    return {'labels': labels}


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, stage):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.stage = stage

    def forward(self, windows, calls, replay):
        sample = windows[0]
        if replay:
            pred = predict_uav_only(self.model, sample, calls)
        else:
            labels = prepare_matching(self.model, sample, self.criterion) if self.criterion.lambda_matching else None
            pred = predict(self.model, sample, calls, matching=labels, stage=self.stage)
        return pred, self.criterion(pred, sample, replay=replay)


def window_batch(samples):
    return samples


def move(sample, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in sample.items()}


def geometry_metrics(pred, sample):
    depth = pred['depth'].detach().float().squeeze(-1)
    target = sample['depth'].float()
    mask = torch.isfinite(depth) & torch.isfinite(target) & (target > 0)
    error = (depth - target).abs()
    return {'depth_abs_rel': float((error[mask] / target[mask]).mean())} if mask.any() else {}


def alignment_metrics(pred, sample, canonical_options=None):
    """Camera XY error in metres in the satellite crop coordinate frame."""
    phi = pred['geo_state']['phi'].detach().float()
    target = sample['absolute_poses'].float()[:, :2, 3]
    bounds = sample['satellite_bounds'].to(device=phi.device, dtype=phi.dtype)
    canonical = canonicalize_geometry(pred['world_points'].detach(), pred['pose_enc'].detach(), **(canonical_options or {}))
    predicted = project_to_satellite(canonical['cameras'], phi)
    truth = satellite_xy_to_uv(target, bounds)
    mask = torch.isfinite(predicted).all(-1) & torch.isfinite(truth).all(-1)
    if 'camera_mask' in sample:
        mask = mask & sample['camera_mask'].bool()
    if not mask.any():
        return {}
    error = (predicted[mask] - truth[mask]).norm(dim=-1) * (bounds[2:] - bounds[:2]).max()
    result = {'camera_xy_error_m': float(error.mean())}
    result.update(raw_uav_scale=float(canonical['scale']),
                  canonical_scale=float(canonicalize_geometry(canonical['points'],
                      torch.cat((canonical['cameras'], pred['pose_enc'].detach().float()[:, 3:]), -1), **(canonical_options or {}))['scale']),
                  sah_log_scale=float(phi[5]), sah_scale=float(phi[5].exp()), effective_raw_scale=float(phi[5].exp() / canonical['scale']))
    gt, mask_points = target_points(sample)
    predicted_points = project_to_satellite(canonical['points'], phi)
    truth_points = satellite_xy_to_uv(gt[..., :2], bounds)
    mask_points = mask_points & torch.isfinite(predicted_points).all(-1) & torch.isfinite(truth_points).all(-1)
    if mask_points.any():
        p, t = predicted_points[mask_points], truth_points[mask_points]
        pred_span = (p.max(0).values - p.min(0).values).norm()
        gt_span = (t.max(0).values - t.min(0).values).norm()
        if gt_span > 1e-8:
            result['sat_span_ratio'] = float(pred_span / gt_span)
    return result


def average_metrics(rows):
    keys = set().union(*(row.keys() for row in rows))
    return {key: sum(row[key] for row in rows if key in row) / sum(key in row for row in rows)
            for key in keys}


def save_state(output, model, criterion, optimizer, scheduler, step, args, rank_rng=None, best_score=None, best=False):
    state = dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 architecture='terra_joint_v3', stage=args.stage, rank_rng=rank_rng, best_score=best_score)
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)
    if best:
        temporary = output / 'best.pt.tmp'
        shutil.copyfile(path, temporary)
        temporary.replace(output / 'best.pt')


def load_training_state(state, model, criterion, optimizer, scheduler, args):
    if state.get('architecture') != 'terra_joint_v3':
        raise ValueError('Resume requires a checkpoint from the current QKV-delta architecture')
    if state.get('stage', 1) != args.stage:
        raise ValueError('Resume must use the same stage; use --stage1-checkpoint to start stage 2')
    old_args = state.get('args', {})
    if old_args.get('alignment_mode', 'raw') != args.alignment_mode:
        raise ValueError('Resume requires the same alignment mode')
    if (old_args.get('canonical_recipe') != args.canonical_recipe or
            old_args.get('canonical_options') != args.canonical_options):
        raise ValueError('Resume requires the same supervised canonical recipe and scale settings')
    if args.stage == 2 and any(old_args.get(key) != getattr(args, key)
                               for key in ('frame_schedule', 'fixed_frames', 'frames', 'seed')):
        raise ValueError('Resume requires the same frame schedule, frame count and seed')
    model.load_state_dict(state['model'], strict=True)
    criterion.load_state_dict(state['criterion'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])


def configure_stage(model, stage):
    """Freeze the backbone and select the trainable modules for each stage."""
    model.requires_grad_(False)
    model.refiner.qkv_delta.requires_grad_(True)
    model.alignment_head.requires_grad_(True)
    model.refiner.separate_satellite_frame(model.block)
    model.satellite_encoder.position_projection.requires_grad_(True)
    if stage == 2:
        model.block.inj.requires_grad_(True)
        model.block.frame_attn.requires_grad_(True)
        model.block.global_attn.requires_grad_(True)
        model.block.g_global.requires_grad_(True)
        model.refiner.satellite_inj.requires_grad_(True)
        model.refiner.satellite_gates.requires_grad_(True)
        model.satellite_encoder.output_projection.requires_grad_(True)
        model.satellite_encoder.view_token.requires_grad_(True)



def prepare_model(model, args):
    """Initialize the selected stage and load its starting weights."""
    configure_stage(model, args.stage)
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        old_args = state.get('args', {})
        if (state.get('architecture') != 'terra_joint_v3' or state.get('stage') != 2 or
                old_args.get('alignment_mode') != 'canonical' or
                old_args.get('canonical_options') != args.canonical_options or
                old_args.get('canonical_recipe') != args.canonical_recipe):
            raise ValueError('Expected a compatible Canonical Stage 2 checkpoint')
        model.load_state_dict(state['model'], strict=True)
        return
    legacy = bool(args.legacy_stage1_checkpoint)
    path = args.legacy_stage1_checkpoint or args.stage1_checkpoint
    if not path:
        return
    state = torch.load(path, map_location='cpu', weights_only=False)
    old_args = state.get('args', {})
    if (state.get('architecture') != 'terra_joint_v3' or state.get('stage') != 1 or
            old_args.get('alignment_mode', 'raw') != ('raw' if legacy else 'canonical') or
            (not legacy and (old_args.get('canonical_options') != args.canonical_options or
                             old_args.get('canonical_recipe') != args.canonical_recipe))):
        raise ValueError('Expected a compatible Stage 1 checkpoint')
    weights = dict(state['model'])
    if legacy:
        weights = {key: value for key, value in weights.items() if not key.startswith('alignment_head.')}
    # Older Stage 1 checkpoints shared the UAV frame; new ones have their own trained frame.
    has_satellite_frame = any(key.startswith('refiner.satellite_frame.') for key in weights)
    for key, value in model.state_dict().items():
        if legacy and key.startswith('alignment_head.'):
            weights[key] = value
        elif not has_satellite_frame and key.startswith('refiner.satellite_frame.'):
            source = 'block.frame_attn.' + key[len('refiner.satellite_frame.'):]
            weights[key] = weights[source].clone()
    model.load_state_dict(weights, strict=True)


def make_args():
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=str(Path(__file__).parent / 'config' / 'default.json'))
    seed, _ = seed_parser.parse_known_args()
    config = json.loads(Path(seed.config).read_text())
    stage_parser = argparse.ArgumentParser(add_help=False)
    stage_parser.add_argument('--stage', type=int, choices=(1, 2))
    stage_parser.add_argument('--resume')
    stage_parser.add_argument('--init-checkpoint')
    stage_parser.add_argument('--stage1-checkpoint')
    stage_parser.add_argument('--legacy-stage1-checkpoint')
    selected, _ = stage_parser.parse_known_args()
    stage = selected.stage if selected.stage is not None else config['train'].get('stage', 1)
    defaults = {**config['paths'], **config['train'], **config['validation'],
                **config.get(f'stage{stage}', {})}
    if selected.resume or selected.init_checkpoint or selected.legacy_stage1_checkpoint:
        defaults.pop('stage1_checkpoint', None)
    if selected.resume or selected.init_checkpoint or selected.stage1_checkpoint:
        defaults.pop('legacy_stage1_checkpoint', None)
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    parser.add_argument('--split')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--solver-calls', type=int)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--fixed-frames', action='store_true',
                        help='Use --frames for all Stage 2 steps (fixed-length comparison)')
    parser.add_argument('--stride', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--validate-every', type=int)
    parser.add_argument('--stage', type=int, choices=(1, 2))
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument('--resume')
    checkpoint_group.add_argument('--stage1-checkpoint')
    checkpoint_group.add_argument('--legacy-stage1-checkpoint', help='Initialize from Raw Stage 1 without its alignment head')
    checkpoint_group.add_argument('--init-checkpoint', help='Initialize a new experiment from Stage 2 weights')
    parser.add_argument('--mixed-frames', action='store_true', help='Enable the configured Stage 2 frame schedule')
    parser.add_argument('--satellite-lr', type=float)
    parser.add_argument('--alignment-lr', type=float)
    parser.add_argument('--global-lr', type=float)
    parser.add_argument('--delta-lr', type=float)
    parser.add_argument('--uav-frame-lr', type=float)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--feature-cache', default=None)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--grad-clip', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--image-size', type=int, nargs=2)
    parser.add_argument('--crop-max-side', type=int)
    parser.add_argument('--crop-jitter-patches', type=int, default=0)
    parser.add_argument('--val-stride', type=int)
    parser.add_argument('--val-max-windows', type=int)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    args.lambda_relative = config['loss']['lambda_relative'] if args.stage == 2 else 0.
    args.relative_translation_weight = config['loss']['relative_translation_weight']
    if args.stage == 2 and args.lambda_relative <= 0:
        parser.error('loss.lambda_relative must be positive')
    args.canonical_options = config.get('canonical', {})
    args.alignment_mode = 'canonical'
    args.canonical_recipe = 'canonical_two_stage_v1'
    args.fixed_frames = not args.mixed_frames
    if args.stage == 1 and (args.stage1_checkpoint or args.init_checkpoint):
        parser.error('Stage 1 starts from pretrained Solv3R or a legacy Raw Stage 1 checkpoint')
    if args.stage == 2 and not (args.resume or args.stage1_checkpoint or args.legacy_stage1_checkpoint or args.init_checkpoint):
        parser.error('Stage 2 requires a checkpoint or --resume')
    return args, config


def main():
    args, config = make_args()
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
                                                                         'loss': config['loss']}, indent=2))
    dist.barrier()
    split = json.loads(Path(args.split).read_text())
    val_set = TerraDataset(split['val'], frames=args.frames, stride=args.val_stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side)
    if args.val_max_windows is not None:
        count = min(len(val_set), args.val_max_windows)
        indices = torch.linspace(0, len(val_set) - 1, steps=count).round().long().tolist() if count else []
        val_set = torch.utils.data.Subset(val_set, indices)
    loader_options = dict(num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=True, prefetch_factor=2, multiprocessing_context='spawn')
    val_loader = DataLoader(val_set, batch_size=None, shuffle=False, **loader_options)
    wrong_satellite = WrongSatellite(val_set) if rank == 0 else None
    model_config = config.get('model', {})
    model = Terra3RNetwork(**model_config)
    load_base(model, args.checkpoint)
    # Kept on CPU and used only for validation against the original solver.
    original_block = deepcopy(model.block).eval()
    prepare_model(model, args)
    model = model.to(device).train()
    keep_frozen_eval(model)
    loss_config = {**config['loss'], 'lambda_geo': float(args.stage == 2),
                   'canonical_options': config.get('canonical'), 'monitor_geometry': args.stage == 1,
                   'lambda_relative': args.lambda_relative,
                   'relative_translation_weight': args.relative_translation_weight}
    criterion = Terra3RLoss(**loss_config).to(device)
    feature_cache = FeatureCache(args.feature_cache, args.checkpoint, 'bf16')
    params = [p for module in (model, criterion) for p in module.parameters() if p.requires_grad]
    if args.stage == 1:
        groups = [{'params': params, 'lr': args.lr, 'name': 'stage1'}]
    else:
        groups = [
            {'params': list(model.refiner.satellite_frame.parameters()), 'lr': args.satellite_lr, 'name': 'satellite_frame'},
            {'params': list(model.refiner.satellite_inj.parameters()) + [model.refiner.satellite_gates] +
                       [p for p in model.satellite_encoder.parameters() if p.requires_grad],
             'lr': args.satellite_lr, 'name': 'satellite'},
            {'params': list(model.refiner.qkv_delta.parameters()), 'lr': args.delta_lr, 'name': 'qkv_delta'},
            {'params': list(model.alignment_head.parameters()), 'lr': args.alignment_lr, 'name': 'alignment'},
            {'params': list(model.block.global_attn.parameters()) + [model.block.g_global],
             'lr': args.global_lr, 'name': 'global'},
            {'params': list(model.block.frame_attn.parameters()) + list(model.block.inj.parameters()),
             'lr': args.uav_frame_lr, 'name': 'uav_frame'},
        ]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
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
    training_step = DistributedDataParallel(TrainingStep(model, criterion, args.stage), device_ids=[local_rank],
                                            broadcast_buffers=False, find_unused_parameters=True)
    feature_cache.bind(model)
    lengths = {training_frames(step, args) for step in range(args.steps)}
    counts = {frames: 0 for frames in lengths}
    for step in range(start):
        counts[training_frames(step, args)] += 1
    streams = {}
    def next_window(frames):
        if frames not in streams:
            dataset = TerraDataset(split['train'], frames=frames, stride=args.stride,
                                   image_size=args.image_size, crop_max_side=args.crop_max_side,
                                   crop_jitter_patches=args.crop_jitter_patches)
            sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed)
            loader = DataLoader(dataset, batch_size=1, sampler=sampler,
                                collate_fn=window_batch, drop_last=True, **loader_options)
            epoch, offset = divmod(counts[frames], len(loader))
            sampler.set_epoch(epoch)
            iterator = iter(loader)
            for _ in range(offset):
                next(iterator)
            streams[frames] = [loader, sampler, iterator, epoch]
        stream = streams[frames]
        try:
            sample = next(stream[2])
        except StopIteration:
            stream[3] += 1
            stream[1].set_epoch(stream[3])
            stream[2] = iter(stream[0])
            sample = next(stream[2])
        counts[frames] += 1
        return sample
    progress = tqdm(range(start, args.steps), initial=start, total=args.steps,
                    desc="Terra3R", unit='step', disable=rank != 0)
    last_log_time, last_log_step = time.monotonic(), start
    cache_hits = cache_lookups = 0
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        measure = rank == 0 and ((step + 1) % args.log_every == 0 or
                                 (step + 1) % args.validate_every == 0 or step + 1 == args.steps)
        data_start = time.monotonic()
        frames = training_frames(step, args)
        samples = next_window(frames)
        data_time_ms = (time.monotonic() - data_start) * 1000
        windows = []
        replay = args.stage == 2 and step % 4 == 3
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for sample in samples:
                feature_paths = {'uav_features': feature_cache.key(sample, 'uav')}
                if not replay:
                    feature_paths['satellite_features'] = feature_cache.key(sample, 'satellite')
                sample = move(sample, device)
                if not replay:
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
                windows.append(sample)
            if measure:
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                events[0].record()
            pred, losses = training_step(windows, args.solver_calls, replay)
            if measure:
                events[1].record()
            losses['total'].backward()
            if measure:
                events[2].record()
        sample = windows[0]
        loss_sums = {key: value.detach() for key, value in losses.items()}
        if measure:
            delta_grads = [p.grad.detach().float().norm() for p in model.refiner.qkv_delta.parameters() if p.grad is not None]
            delta_grad_norm = torch.stack(delta_grads).norm() if delta_grads else torch.zeros((), device=device)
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
                   'cache_hit_rate': cache_hits / max(cache_lookups, 1), **geometry_metrics(pred, sample), 'step': step+1,
                   'solver_calls': args.solver_calls, 'stage': args.stage, 'frames': frames, 'replay': replay,
                   'learning_rates': {group['name']: group['lr'] for group in optimizer.param_groups},
                   'lr': float(optimizer.param_groups[0]['lr']),
                   'qkv_delta_grad_norm': float(delta_grad_norm),
                   'gpu_peak_bytes': torch.cuda.max_memory_allocated(device)}
            if not replay:
                log.update(alignment_metrics(pred, sample, config.get('canonical')))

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
            original_block.to(device)
            records = []
            geometry_comparison = {'original': [], 'uav_only': [], 'correct': []}
            preserve_deltas = []
            refinement_records = []
            ablation_records = {'correct': [], 'wrong': [], 'shuffle': []}
            with torch.no_grad():
                for val_index, val in enumerate(tqdm(val_loader, desc='Validation', unit='scene', leave=False)):
                    val = move(val, device)
                    val['world_points'], val['point_mask'] = target_points(val)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        val_calls = args.solver_calls
                        original = predict_uav_only(model, val, val_calls, block=original_block)
                        uav_only = predict_uav_only(model, val, val_calls)
                        def geometry_evaluation(output):
                            geo = geometry_loss(output, val)
                            return {**geometry_metrics(output, val),
                                    **trajectory_metrics(output, val, args.canonical_options),
                                    **{key: float(value) for key, value in geo.items()}}
                        geometry_comparison['original'].append(geometry_evaluation(original))
                        geometry_comparison['uav_only'].append(geometry_evaluation(uav_only))
                        preserve_deltas.append({key: float((uav_only[key].float() - original[key].float()).abs().max())
                                                for key in ('depth', 'world_points', 'pose_enc')})
                        def record_refinement(call, output):
                            metrics = criterion(output, val, compute_relative=False)
                            refinement_records.append({'solver_call': call,
                                                       **geometry_metrics(output, val),
                                                       **alignment_metrics(output, val, config.get('canonical')),
                                                       **{key: float(value) for key, value in metrics.items()}})
                        labels = prepare_matching(model, val, criterion) if criterion.lambda_matching else None
                        out = predict(model, val, val_calls, on_refinement=record_refinement, matching=labels,
                                      stage=args.stage)
                        result = criterion(out, val)
                        values = {key: float(value.detach()) for key, value in result.items()}
                        values.update(geometry_metrics(out, val))
                        values.update(trajectory_metrics(out, val, args.canonical_options))
                        geometry_comparison['correct'].append(values)
                        values.update(alignment_metrics(out, val, config.get('canonical')))
                        records.append((int(val_calls), values))
                        # Compare all three runs to the original window's ground truth.
                        def ablation_metrics(prediction):
                            losses = criterion(prediction, val)
                            return {**{key: float(value) for key, value in losses.items()},
                                    **geometry_metrics(prediction, val), **trajectory_metrics(prediction, val, args.canonical_options),
                                    **alignment_metrics(prediction, val, config.get('canonical'))}
                        ablation_records['correct'].append(values)
                        shared_val = {**val, 'uav_features': out['uav_features']}
                        donor = wrong_satellite.image(val['satellite_dop_path'])
                        if donor is not None:
                            wrong_image = torch.nn.functional.interpolate(
                                donor[None].to(device), size=val['satellite'].shape[-2:],
                                mode='bilinear', align_corners=False)[0]
                            wrong_out = predict(model, {**shared_val, 'satellite': wrong_image}, val_calls,
                                                matching=labels, stage=args.stage)
                            ablation_records['wrong'].append(ablation_metrics(wrong_out))
                        # Shuffle content among spatial patch slots; positional encodings stay fixed.
                        raw = out['satellite_features']
                        generator = torch.Generator(device='cpu').manual_seed(args.seed + val_index)
                        permutation = torch.randperm(len(raw), generator=generator).to(raw.device)
                        shuffled_val = {**shared_val, 'satellite_features': raw[permutation].unsqueeze(0)}
                        shuffled_out = predict(model, shuffled_val, val_calls, matching=labels, stage=args.stage)
                        ablation_records['shuffle'].append(ablation_metrics(shuffled_out))
            original_block.cpu()
            model.train()
            keep_frozen_eval(model)
            validation_results = []
            val_calls = args.solver_calls
            rows = [r for c, r in records if c == val_calls]
            if rows:
                metrics = average_metrics(rows)
                validation_results.append({'solver_calls': val_calls, **metrics})
                with (output / 'train.log').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({'split':'validation','step':step+1,
                                             'solver_calls':val_calls,**metrics}) + '\n')
                tqdm.write(f"step={step+1} solver_calls={val_calls} "
                           f"train={log['total']:.4f} val={metrics['total']:.4f}")
            ablations = {}
            for name, condition_rows in ablation_records.items():
                ablations[name] = {'windows': len(condition_rows), **average_metrics(condition_rows)}
            with (output / 'train.log').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'split': 'validation_satellite_ablation', 'step': step + 1,
                                         'conditions': ablations}) + '\n')
            val_dir = output / 'val'
            val_dir.mkdir(exist_ok=True)
            refinement_summary = []
            for call in (1, 4, 8, 12, 16):
                call_rows = [row for row in refinement_records if row['solver_call'] == call]
                if call_rows:
                    refinement_summary.append({**average_metrics(call_rows), 'solver_call': call,
                                               'windows': len(call_rows)})
            (val_dir / f'step_{step + 1:06d}.json').write_text(
                json.dumps({'step': step + 1, 'results': validation_results,
                            'refinement_summary': refinement_summary, 'satellite_ablation': ablations,
                            'uav_geometry_delta_max': {key: max(row[key] for row in preserve_deltas)
                                                       for key in preserve_deltas[0]} if preserve_deltas else {},
                            'geometry_comparison': {name: average_metrics(rows)
                                                    for name, rows in geometry_comparison.items()}}, indent=2) + '\n')
            reference = next((row for row in validation_results
                              if row['solver_calls'] == args.solver_calls), None)
            score = reference.get('total') if reference else None
            improved = score is not None and math.isfinite(score) and score < best_score
            if improved:
                best_score = score
            save_state(output, model, criterion, optimizer, scheduler, step + 1, args,
                       rank_rng=rank_rng, best_score=best_score, best=improved)
            dist.barrier()

    dist.destroy_process_group()


if __name__ == '__main__':
    main()
