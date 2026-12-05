"""Joint Terra3R training on MovingDrone scene windows."""
from __future__ import annotations

import argparse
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
from terra3r.network import Terra3RNetwork
from terra3r.network.cameras import pose_enc_to_extri_intri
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
    model.load_state_dict(state, strict=False)
    model.refiner.initialize_from(model.block)
    model.satellite_encoder.backbone.load_state_dict(model.encoder.state_dict())


def predict(model, sample, steps=16, on_refinement=None, feedback_step=None):
    """Run the joint Terra solver and decode the UAV geometry and alignment."""
    images = sample['rgb']
    _, _, h, w = images.shape
    with torch.no_grad():
        features = sample.get('uav_features')
        if features is None:
            features = model.encode_images(images)
        x0 = torch.cat((model.view_tokens(len(images)), features), 1).float()
        pos = model.rope_positions(len(images), h, w, images.device)
    sat_features = sample.get('satellite_features')
    if sat_features is None:
        with torch.no_grad():
            encoder = model.satellite_encoder
            sat_features = encoder.backbone((sample['satellite'][None] - encoder._mean) / encoder._std)
    sat = model.encode_satellite(sample['satellite'][None], features=sat_features)
    def decode(state, geo_state):
        output = model.decode(state, h, w, pos)
        output['geo_state'] = geo_state
        return output
    callback = (lambda step, state, geo: on_refinement(step, decode(state, geo))
                if step in (1, 4, 8, 16) else None) if on_refinement else None
    z, geo = model.solve(x0, pos, sat, calls=steps, on_refinement=callback, feedback_step=feedback_step)
    output = decode(z, geo)
    output.update(visual_uav_features=features, visual_satellite_features=sat_features[0],
                  visual_uav_grid=(h // model.patch_size, w // model.patch_size),
                  visual_satellite_grid=sat['grid_size'])
    return output


def scene_loss(model, sample, calls, criterion, feedback_step=None):
    pred = predict(model, sample, calls, feedback_step=feedback_step)
    losses = criterion(pred, sample, step=feedback_step or 0)
    return pred, losses


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion):
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(self, windows, calls, feedback_step=None):
        pred, losses = scene_loss(self.model, windows[0], calls, self.criterion, feedback_step)
        return [(pred, losses)], losses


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


def alignment_metrics(pred, sample):
    """Camera XY error in metres in the satellite crop coordinate frame."""
    phi = pred['geo_state']['phi'].detach().float()
    camera = pose_enc_to_extri_intri(pred['pose_enc'].detach().float())[0][:, :3, 3]
    target = sample['absolute_poses'].float()[:, :2, 3]
    bounds = sample['satellite_bounds'].to(device=phi.device, dtype=phi.dtype)
    predicted = project_to_satellite(camera, phi)
    truth = satellite_xy_to_uv(target, bounds)
    mask = torch.isfinite(predicted).all(-1) & torch.isfinite(truth).all(-1)
    if 'camera_mask' in sample:
        mask = mask & sample['camera_mask'].bool()
    if not mask.any():
        return {}
    error = (predicted[mask] - truth[mask]).norm(dim=-1) * (bounds[2:] - bounds[:2]).max()
    return {'camera_xy_error_m': float(error.mean())}


def save_state(output, model, criterion, optimizer, scheduler, step, args, rank_rng=None, best_score=None, best=False):
    state = dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 architecture=f'terra_{model.solver_type}_v1', rank_rng=rank_rng, best_score=best_score)
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)
    if best:
        temporary = output / 'best.pt.tmp'
        shutil.copyfile(path, temporary)
        temporary.replace(output / 'best.pt')


def load_training_state(state, model, criterion, optimizer, scheduler):
    """Restore optimizer state while initializing new phi conditioning when needed."""
    loaded = model.load_state_dict(state['model'], strict=False)
    new_keys = {name for name in model.state_dict() if name.startswith('refiner.phi_modulation.')}
    missing = set(loaded.missing_keys)
    if loaded.unexpected_keys or (missing and missing != new_keys):
        raise RuntimeError(f'Checkpoint model mismatch: missing={loaded.missing_keys}, unexpected={loaded.unexpected_keys}')
    criterion_state = state.get('criterion', {})
    removed = {key for key in criterion_state if key.startswith('visual.projection.')}
    criterion.load_state_dict({key: value for key, value in criterion_state.items() if key not in removed}, strict=True)
    old_optimizer = state['optimizer']
    if missing or removed:
        if len(old_optimizer['param_groups']) != 1 or len(optimizer.param_groups) != 1:
            raise ValueError('Checkpoint migration requires one optimizer parameter group')
        current_optimizer = optimizer.state_dict()
        current_ids = current_optimizer['param_groups'][0]['params']
        current_params = optimizer.param_groups[0]['params']
        names = {id(param): name for name, param in model.named_parameters()}
        existing_ids = [pid for pid, param in zip(current_ids, current_params)
                        if names.get(id(param)) not in missing]
        saved_ids = old_optimizer['param_groups'][0]['params']
        if len(saved_ids) != len(existing_ids) + len(removed):
            raise ValueError('Checkpoint optimizer parameters do not match the model and removed projection heads')
        old_states = old_optimizer['state']
        migrated = {new_id: old_states[old_id] for new_id, old_id in zip(existing_ids, saved_ids)
                    if old_id in old_states}
        group = dict(old_optimizer['param_groups'][0], params=current_ids)
        old_optimizer = {'state': migrated, 'param_groups': [group]}
    optimizer.load_state_dict(old_optimizer)
    scheduler.load_state_dict(state['scheduler'])


def make_args():
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=str(Path(__file__).parent / 'config' / 'default.json'))
    seed, _ = seed_parser.parse_known_args()
    config = json.loads(Path(seed.config).read_text())
    defaults = {**config['paths'], **config['train'], **config['validation']}
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    parser.add_argument('--split')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--solver-calls', type=int)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--validate-every', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=25)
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
    return args, config


def main():
    args, config = make_args()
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
        (output / 'resolved_config.json').write_text(json.dumps({'args': vars(args), 'model': config.get('model', {}),
                                                                         'loss': config['loss']}, indent=2))
    dist.barrier()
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
    train_loader = DataLoader(train_set, batch_size=1, sampler=sampler,
                              collate_fn=window_batch, drop_last=True, **loader_options)
    val_loader = DataLoader(val_set, batch_size=None, shuffle=False, **loader_options)
    wrong_satellite = WrongSatellite(val_set) if rank == 0 else None
    model_config = config.get('model', {})
    model = Terra3RNetwork(**model_config)
    load_base(model, args.checkpoint)
    model = model.to(device).train()
    keep_frozen_eval(model)
    criterion = Terra3RLoss(**config['loss']).to(device)
    feature_cache = FeatureCache(args.feature_cache, args.checkpoint, 'bf16')
    params = [p for module in (model, criterion) for p in module.parameters() if p.requires_grad]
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
        load_training_state(state, model, criterion, optimizer, scheduler)
        start = int(state['step'])
        best_score = state.get('best_score', float('inf'))
        rng = state['rank_rng'][rank]
        torch.set_rng_state(rng['torch'].cpu())
        random.setstate(rng['python'])
        torch.cuda.set_rng_state(rng['cuda'].cpu(), device)
    training_step = DistributedDataParallel(TrainingStep(model, criterion), device_ids=[local_rank],
                                            broadcast_buffers=False, find_unused_parameters=True)
    feature_cache.bind(model)
    epoch, offset = divmod(start, len(train_loader))
    sampler.set_epoch(epoch)
    iterator = iter(train_loader)
    for _ in range(offset):
        next(iterator)
    progress = tqdm(range(start, args.steps), initial=start, total=args.steps,
                    desc="Terra3R", unit='step', disable=rank != 0)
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
                windows.append(sample)
            if measure:
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                events[0].record()
            results, losses = training_step(windows, args.solver_calls, step)
            if measure:
                events[1].record()
                phi = results[0][0]['geo_state']['phi']
                visual_phi_grad = torch.autograd.grad(losses['visual_triplet'], phi, retain_graph=True)[0]
            losses['total'].backward()
            if measure:
                events[2].record()
        pred, _ = results[0]
        sample = windows[0]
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
                   'cache_hit_rate': cache_hits / max(cache_lookups, 1), **geometry_metrics(pred, sample), 'step': step+1,
                   'solver_calls': args.solver_calls,
                   'lr': float(optimizer.param_groups[0]['lr']),
                   'gpu_peak_bytes': torch.cuda.max_memory_allocated(device),
                   'visual_phi_grad_norm': float(visual_phi_grad.detach().float().norm()),
                   'uav_scale': float(model.refiner.uav_scale.detach()),
                   'satellite_scale': float(model.refiner.satellite_scale.detach()),
                   'feedback_by_call': {key: value.tolist() for key, value in
                                        pred['geo_state']['feedback_steps'].items()},
                   'feedback_weight': pred['geo_state']['feedback_weight']}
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
            refinement_records = []
            ablation_records = {'correct': [], 'wrong': [], 'shuffle': []}
            with torch.no_grad():
                for val_index, val in enumerate(tqdm(val_loader, desc='Validation', unit='scene', leave=False)):
                    val = move(val, device)
                    val['world_points'], val['point_mask'] = target_points(val)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        val_calls = args.solver_calls
                        def record_refinement(call, output):
                            metrics = criterion(output, val, include_visual=False)
                            refinement_records.append({'solver_call': call, **geometry_metrics(output, val),
                                                       **{key: float(value) for key, value in metrics.items()}})
                        out = predict(model, val, val_calls, on_refinement=record_refinement, feedback_step=step + 1)
                        result = criterion(out, val, step=step + 1)
                        values = {key: float(value.detach()) for key, value in result.items()}
                        values.update(geometry_metrics(out, val))
                        values.update(alignment_metrics(out, val))
                        records.append((int(val_calls), values))
                        # Compare all three runs to the original window's ground truth.
                        def ablation_metrics(prediction):
                            losses = criterion(prediction, val, include_visual=False)
                            return {**{key: float(value) for key, value in losses.items()},
                                    **geometry_metrics(prediction, val), **alignment_metrics(prediction, val)}
                        ablation_records['correct'].append(ablation_metrics(out))
                        shared_val = {**val, 'uav_features': out['visual_uav_features']}
                        donor = wrong_satellite.image(val['satellite_dop_path'])
                        if donor is not None:
                            wrong_image = torch.nn.functional.interpolate(
                                donor[None].to(device), size=val['satellite'].shape[-2:],
                                mode='bilinear', align_corners=False)[0]
                            wrong_out = predict(model, {**shared_val, 'satellite': wrong_image}, val_calls,
                                                feedback_step=step + 1)
                            ablation_records['wrong'].append(ablation_metrics(wrong_out))
                        # Shuffle content among spatial patch slots; positional encodings stay fixed.
                        raw = out['visual_satellite_features']
                        generator = torch.Generator(device='cpu').manual_seed(args.seed + val_index)
                        permutation = torch.randperm(len(raw), generator=generator).to(raw.device)
                        shuffled_val = {**shared_val, 'satellite_features': raw[permutation].unsqueeze(0)}
                        shuffled_out = predict(model, shuffled_val, val_calls, feedback_step=step + 1)
                        ablation_records['shuffle'].append(ablation_metrics(shuffled_out))
            model.train()
            keep_frozen_eval(model)
            validation_results = []
            val_calls = args.solver_calls
            rows = [r for c, r in records if c == val_calls]
            if rows:
                keys = set().union(*(row.keys() for row in rows))
                metrics = {key: sum(row[key] for row in rows if key in row) /
                           sum(key in row for row in rows) for key in keys}
                validation_results.append({'solver_calls': val_calls, **metrics})
                with (output / 'train.log').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({'split':'validation','step':step+1,
                                             'solver_calls':val_calls,**metrics}) + '\n')
                tqdm.write(f"step={step+1} solver_calls={val_calls} "
                           f"train={log['total']:.4f} val={metrics['total']:.4f}")
            ablations = {}
            for name, condition_rows in ablation_records.items():
                keys = set().union(*(row.keys() for row in condition_rows))
                ablations[name] = {'windows': len(condition_rows),
                    **{key: sum(row[key] for row in condition_rows if key in row) /
                       sum(key in row for row in condition_rows) for key in keys}}
            with (output / 'train.log').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'split': 'validation_satellite_ablation', 'step': step + 1,
                                         'conditions': ablations}) + '\n')
            val_dir = output / 'val'
            val_dir.mkdir(exist_ok=True)
            refinement_summary = []
            for call in (1, 4, 8, 16):
                call_rows = [row for row in refinement_records if row['solver_call'] == call]
                if call_rows:
                    keys = set().union(*(row.keys() for row in call_rows)) - {'solver_call'}
                    refinement_summary.append({'solver_call': call, 'windows': len(call_rows),
                        **{key: sum(row[key] for row in call_rows if key in row) /
                           sum(key in row for row in call_rows) for key in keys}})
            (val_dir / f'step_{step + 1:06d}.json').write_text(
                json.dumps({'step': step + 1, 'results': validation_results,
                            'refinement_summary': refinement_summary, 'satellite_ablation': ablations}, indent=2) + '\n')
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
