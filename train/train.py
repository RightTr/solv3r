"""Stage-aware Terra3R training on MovingDrone scene windows.

Run at repository root: python -m train.train --config train/config/default.json

Requires the project's matching-aware Terra3RLoss interface:
    Terra3RLoss(lambda_match=..., lambda_geo=..., lambda_distill=...,
                lambda_sat=..., satellite_weights=...)
    criterion(prediction, teacher_output, sample, satellite_state)

The actual attention must be returned as sat_state['attention'] with a live
computation graph. Stage 1 verifies this before its first optimizer step.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

from solv3r import Solv3R
from solv3r.model import remap_checkpoint
from terra3r.loss import Terra3RLoss
from terra3r.loss.satellite import target_points
from terra3r.network import Terra3RNetwork
from terra3r.network.sah import satellite_uv_to_xy
from terra3r.network.cameras import pose_enc_to_extri_intri
from dataloader import TerraDataset
from roma import GRMInitializer


def stage_settings(config, stage):
    return config['stages'][str(stage)]


def make_criterion(stage):
    return Terra3RLoss(**stage['loss'])


def sample_pre_calls(stage, progress):
    """Stage 3 interpolates Solv3R-style no-grad calls from [0,8] to [16,40]."""
    begin, end = stage['pre_calls_start'], stage['pre_calls_end']
    lo = round(begin[0] + (end[0] - begin[0]) * progress)
    hi = round(begin[1] + (end[1] - begin[1]) * progress)
    return random.randint(lo, hi)


def keep_frozen_eval(model):
    # .train() otherwise toggles frozen encoder/head dropout back to train mode.
    model.encoder.eval()
    model.satellite_encoder.backbone.eval()
    model.ray_head.eval()
    model.depth_head.eval()
    model.camera_head.eval()


def rollout(model, x0, pos, sat_state, patch_grid, steps, pre_steps=0,
            perturb=False, use_checkpoint=False, match_initial=None):
    z = x0.clone()
    static = sat_state['static']
    matching_history = []
    if model.block.enable_grm:
        sat_state = model.block.initialize_match(match_initial, sat_state)
    if pre_steps:
        with torch.no_grad():
            for _ in range(pre_steps):
                z, sat_state = model.block(z, x0, pos, sat_state, patch_grid, model.patch_start_idx)
        # Truncated BPTT. The satellite static branch must retain its gradient path.
        z = z.detach()
        sat_state = {key: (value.detach() if torch.is_tensor(value) else value)
                     for key, value in sat_state.items() if key != 'attention' or model.block.enable_grm}
        sat_state['static'] = static
    if perturb:
        if torch.rand((), device=z.device) < .5:
            scale = z.float().square().mean().sqrt().to(z.dtype)
            z = z + torch.randn_like(z) * scale * (.5 * torch.rand((), device=z.device))
        else:
            reset = torch.rand(z.shape[0], device=z.device) < .5
            z = torch.where(reset[:, None, None], x0, z)
    for _ in range(steps):
        if use_checkpoint and torch.is_grad_enabled():
            if model.block.enable_grm:
                grid_size, coarse_grid = sat_state['grid_size'], sat_state['coarse_grid']
                def run_grm(current, memory, static, xy, match, attention):
                    state = {'memory': memory, 'static': static, 'xy': xy, 'match_hidden': match,
                             'attention': attention, 'grid_size': grid_size, 'coarse_grid': coarse_grid}
                    updated, state = model.block(current, x0, pos, state, patch_grid, model.patch_start_idx)
                    return updated, state['memory'], state['attention'], state['match_hidden'], state['match_logits'], state['match_certainty']
                z, memory, attention, match, logits, certainty = checkpoint(
                    run_grm, z, sat_state['memory'], sat_state['static'], sat_state['xy'],
                    sat_state['match_hidden'], sat_state['attention'], use_reentrant=False)
                sat_state = {**sat_state, 'memory': memory, 'attention': attention, 'match_hidden': match,
                             'match_logits': logits, 'match_certainty': certainty}
            else:
                def run(current, memory, static, xy):
                    state = {'memory': memory, 'static': static, 'xy': xy}
                    updated, state = model.block(current, x0, pos, state, patch_grid, model.patch_start_idx)
                    return updated, state['memory'], state['attention']
                z, memory, attention = checkpoint(run, z, sat_state['memory'], sat_state['static'],
                                                  sat_state['xy'], use_reentrant=False)
                sat_state = {**sat_state, 'memory': memory, 'attention': attention}
        else:
            z, sat_state = model.block(z, x0, pos, sat_state, patch_grid, model.patch_start_idx)
        if model.block.enable_grm:
            matching_history.append({key: sat_state[key] for key in
                                     ('attention', 'match_logits', 'match_certainty', 'xy', 'coarse_grid')})
    if matching_history:
        sat_state = {**sat_state, 'matching_history': matching_history}
    return z, sat_state


def load_base(model, path):
    state = {key.removeprefix('net.'): value
             for key, value in remap_checkpoint(load_file(str(path))).items()}
    info = model.load_state_dict(state, strict=False)
    missing = [key for key in info.missing_keys
               if not key.startswith(('block.geo_', 'block.grm.', 'satellite_encoder.', 'sah.'))]
    if missing or info.unexpected_keys:
        raise RuntimeError(f'Checkpoint mismatch: missing={missing}, unexpected={info.unexpected_keys}')
    model.satellite_encoder.backbone.load_state_dict(model.encoder.state_dict())
    model.satellite_encoder.backbone.requires_grad_(False)
    # The new memory starts small; do not reset this if loading a prior Terra3R checkpoint.
    with torch.no_grad():
        model.block.geo_memory_gate.weight.zero_()
        model.block.geo_memory_gate.bias.fill_(-4.)


def predict(model, sample, steps, pre_steps=0, perturb=False, gradient_checkpointing=False, match_initial=None):
    images, satellite = sample['rgb'], sample['satellite'][None]
    _, _, h, w = images.shape
    with torch.no_grad():
        features = model.encode_images(images)
        x0 = torch.cat((model.view_tokens(len(images)), features), 1).float()
        pos = model.rope_positions(len(images), h, w, images.device)
    sat = model.encode_satellite(satellite)
    z, sat = rollout(model, x0, pos, sat, (h // model.patch_size, w // model.patch_size),
                     steps, pre_steps=pre_steps, perturb=perturb, use_checkpoint=gradient_checkpointing,
                     match_initial=match_initial)
    pred = model.decode(z, h, w, pos, sat)
    return pred, sat


def move(sample, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in sample.items()}


def teacher_predict(teacher, sample, teacher_device, student_device):
    # Do not use inference_mode(): loss terms may need to save detached teacher targets.
    with torch.no_grad():
        images = sample['rgb'].to(teacher_device)
        ctx = teacher.encode(images)
        t_z = teacher.solve(ctx, calls=16)
        output = teacher.decode(t_z, ctx)
    return {key: value.detach().to(student_device) for key, value in output.items() if torch.is_tensor(value)}


def geographic_errors(pred, sample):
    metrics = {}
    bounds = sample.get('satellite_bounds')
    if bounds is None:
        return metrics
    if 'camera_sat_uv' in pred and 'absolute_poses' in sample:
        xy = satellite_uv_to_xy(pred['camera_sat_uv'].float(), bounds)
        gt = sample['absolute_poses'][:, :2, 3].float()
        valid = torch.isfinite(xy).all(-1) & torch.isfinite(gt).all(-1)
        if bool(valid.any()):
            metrics['camera_xy_error_m'] = float((xy[valid] - gt[valid]).norm(dim=-1).mean().detach())
    if 'pointmap_sat_uv' in pred:
        points, mask = target_points(sample)
        if points is not None:
            xy = satellite_uv_to_xy(pred['pointmap_sat_uv'].float(), bounds)
            mask = mask & torch.isfinite(xy).all(-1)
            if bool(mask.any()):
                err = (xy[mask] - points[..., :2][mask]).norm(dim=-1)
                metrics['point_xy_error_m'] = float(err.mean().detach())
                pose = pose_enc_to_extri_intri(pred['pose_enc'].float())[0]
                camera = pose[0, :3, 3]
                phi = pred['geo_state']['phi'].float()
                span = (bounds[2:] - bounds[:2]).max()
                h = ((pred['world_points'].float() - camera) * phi[:3]).sum(-1) * phi[5].exp() * span
                gt_h = points[..., 2] - sample['absolute_poses'][0, 2, 3]
                valid3d = mask & torch.isfinite(h) & torch.isfinite(gt_h)
                if bool(valid3d.any()):
                    dxy = (xy - points[..., :2]).square().sum(-1)
                    err3d = (dxy + (h - gt_h).square()).sqrt()
                    metrics['point_3d_error_m'] = float(err3d[valid3d].mean().detach())
    return metrics


def save_state(output, model, optimizer, scheduler, step, args, stage):
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 stage_config=stage, torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                 cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith('cuda') else None,
                 matching_init='roma_gp_v1' if model.block.enable_grm else None)
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)


def make_args():
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=str(Path(__file__).parent / 'config' / 'default.json'))
    seed, _ = seed_parser.parse_known_args()
    config = json.loads(Path(seed.config).read_text())
    stage_probe = argparse.ArgumentParser(add_help=False)
    stage_probe.add_argument('--stage', type=int)
    selected, _ = stage_probe.parse_known_args()
    stage_id = selected.stage or config['train']['stage']
    defaults = {**config['paths'], **config['train'], **config['validation'],
                **config['stages'][str(stage_id)].get('train', {})}
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    parser.add_argument('--split')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--stage', type=int, choices=(1,2,3))
    parser.add_argument('--steps', type=int)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--accumulate', type=int)
    parser.add_argument('--validate-every', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--init', help='load model weights only from previous stage checkpoint')
    parser.add_argument('--gradient-checkpointing', action='store_true', default=None)
    parser.add_argument('--device')
    parser.add_argument('--teacher-device')
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--grad-clip', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--image-size', type=int, nargs=2)
    parser.add_argument('--crop-max-side', type=int)
    parser.add_argument('--val-stride', type=int)
    parser.add_argument('--val-max-windows', type=int)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    stage = stage_settings(config, args.stage)
    if args.stage > 1 and not (args.init or args.resume):
        parser.error('Stage 2/3 must start with --init previous/latest.pt or --resume this/latest.pt')
    if args.init and args.resume:
        parser.error('--init and --resume have distinct meanings and cannot be used together')
    return args, stage, config


def main():
    args, stage, config = make_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    output = Path(args.output)
    if not output.is_absolute():
        output = Path(__file__).resolve().parent.parent / output
    output.mkdir(parents=True, exist_ok=True)
    (output / 'resolved_config.json').write_text(json.dumps({'args': vars(args), 'stage': stage}, indent=2))
    split = json.loads(Path(args.split).read_text())
    train_set = TerraDataset(split['train'], frames=args.frames, stride=args.stride,
                             image_size=args.image_size, crop_max_side=args.crop_max_side)
    val_set = TerraDataset(split['val'], frames=args.frames, stride=args.val_stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side)
    if args.val_max_windows is not None:
        count = min(len(val_set), args.val_max_windows)
        indices = torch.linspace(0, len(val_set) - 1, steps=count).round().long().tolist() if count else []
        val_set = torch.utils.data.Subset(val_set, indices)
    train_loader = DataLoader(train_set, batch_size=None, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=None, shuffle=False, num_workers=0)
    model_config = config.get('model', {})
    grm_config = {**model_config.get('grm', {}), **stage.get('grm', {})}
    model = Terra3RNetwork(enable_grm=model_config.get('enable_grm', False),
                           grm=grm_config)
    load_base(model, args.checkpoint)
    if model.block.enable_grm and model_config.get('roma_checkpoint'):
        model.block.grm.load_roma(model_config['roma_checkpoint'], model_config.get('roma_block_index', 0))
    if args.init:
        previous = torch.load(args.init, map_location='cpu', weights_only=False)
        weights = {key.replace('block.geom.', 'block.grm.', 1): value
                   for key, value in previous['model'].items()}
        if model.block.enable_grm and previous.get('matching_init') != 'roma_gp_v1':
            reset = ('block.grm.uav_projection.', 'block.grm.satellite_projection.',
                     'block.grm.pos_conv.', 'block.grm.adapter.', 'block.grm.head.')
            weights = {key: value for key, value in weights.items() if not key.startswith(reset)}
        info = model.load_state_dict(weights, strict=False)
        missing = [key for key in info.missing_keys if not key.startswith('block.grm.')]
        if missing or info.unexpected_keys:
            raise RuntimeError(f'Checkpoint mismatch: missing={missing}, unexpected={info.unexpected_keys}')
    model = model.to(device).train()
    keep_frozen_eval(model)
    criterion = make_criterion(stage)
    teacher = None
    teacher_device = torch.device(args.teacher_device)
    initializer = None
    if model.block.enable_grm:
        initializer = GRMInitializer(**config['roma_teacher'], device=teacher_device)
    elif criterion.lambda_hidden:
        raise ValueError('Hidden distillation requires enable_grm=true')
    if stage['loss']['lambda_distill'] > 0:
        teacher = Solv3R.from_pretrained(args.checkpoint, device=str(teacher_device))
        teacher.eval()
        teacher.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    def schedule(step):
        warmup = min((step + 1) / max(args.warmup, 1), 1.)
        decay = .5 * (1. + math.cos(math.pi * step / max(args.steps, 1)))
        return warmup * decay
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        if model.block.enable_grm and state.get('matching_init') != 'roma_gp_v1':
            raise ValueError('This checkpoint predates RoMa GP initialization; use --init with a new output directory')
        if state.get('args', {}).get('stage') != args.stage or state.get('stage_config') != stage:
            raise ValueError('Resume stage/config mismatch. Use --init for a new stage.')
        for key in ('steps','frames','stride','accumulate','warmup'):
            if state['args'].get(key) != getattr(args, key):
                raise ValueError(f'Cannot resume with changed {key}')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start = int(state['step'])
        torch.set_rng_state(state['torch_rng'].cpu())
        random.setstate(state['python_rng'])
        if device.type == 'cuda' and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    iterator = iter(train_loader)
    progress = tqdm(range(start, args.steps), initial=start, total=args.steps,
                    desc=f"Stage {args.stage}: {stage.get('name', '')}", unit='step')
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        loss_sums = {}
        for _ in range(args.accumulate):
            try:
                sample = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                sample = next(iterator)
            sample = move(sample, device)
            pre = sample_pre_calls(stage, step / max(args.steps - 1, 1))
            perturb = pre > 0 and random.random() < stage['perturb_probability']
            match_initial, hidden_target = (initializer(sample, model.block.geo_uav_grid, device,
                                                       return_teacher=bool(criterion.lambda_hidden))
                                             if initializer is not None else (None, None))
            with amp():
                pred, sat = predict(model, sample, stage['differentiable_calls'], pre,
                                    perturb, args.gradient_checkpointing, match_initial)
                if stage['loss']['lambda_match'] > 0:
                    attn = sat.get('attention')
                    if attn is None or not attn.requires_grad:
                        raise RuntimeError("L_match enabled but sat_state['attention'] is missing or detached. "
                                           'Return attention.mean(dim=0) from SolverBlock.satellite_step().')
                target = teacher_predict(teacher, sample, teacher_device, device) if teacher else None
                if hidden_target is not None:
                    sat['distill_hidden'] = model.block.grm.hidden_adapter(sat['match_hidden'])
                losses = criterion(pred, target, sample, sat, hidden_target)
            (losses['total'] / args.accumulate).backward()
            for key, value in losses.items():
                loss_sums[key] = loss_sums.get(key, 0.) + float(value.detach()) / args.accumulate
        params = [p for p in model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        log = {**loss_sums, **geographic_errors(pred, sample), 'step': step+1, 'stage': args.stage,
               'pre_steps': pre, 'unroll': stage['differentiable_calls'],
               'memory_rms': float(sat['memory'].detach().float().square().mean().sqrt()),
               'feedback_gate': float(model.block.geo_feedback_gate.detach()),
               'scale': float(pred['geo_state']['scale'].detach()),
               'lr': float(optimizer.param_groups[0]['lr']),
               'gpu_peak_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0}
        with (output / 'train.log').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'split': 'train', **log}) + '\n')
        progress.set_postfix(loss=f"{log['total']:.4f}", match=f"{log['matching']:.4f}")
        if (step + 1) % args.validate_every == 0 or (step + 1) == args.steps:
            model.eval()
            records = []
            with torch.no_grad():
                for val in tqdm(val_loader, desc='Validation', unit='scene', leave=False):
                    val = move(val, device)
                    with amp():
                        t_val = teacher_predict(teacher, val, teacher_device, device) if teacher else None
                        match_initial, hidden_target = (initializer(val, model.block.geo_uav_grid, device,
                                                                    return_teacher=bool(criterion.lambda_hidden))
                                                        if initializer is not None else (None, None))
                        for val_pre in stage.get('validation_pre_calls', [0]):
                            out, sat_val = predict(model, val, stage['differentiable_calls'], pre_steps=val_pre,
                                                   match_initial=match_initial)
                            if hidden_target is not None:
                                sat_val['distill_hidden'] = model.block.grm.hidden_adapter(sat_val['match_hidden'])
                            result = criterion(out, t_val, val, sat_val, hidden_target)
                            values = {key: float(value.detach()) for key, value in result.items()}
                            values.update(geographic_errors(out, val))
                            records.append((int(val_pre), values))
            model.train()
            keep_frozen_eval(model)
            validation_results = []
            for val_pre in stage.get('validation_pre_calls', [0]):
                rows = [r for p, r in records if p == val_pre]
                if not rows:
                    continue
                metrics = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
                validation_results.append({'pre_steps': val_pre, **metrics})
                with (output / 'train.log').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({'split':'validation','step':step+1,'stage':args.stage,
                                             'pre_steps':val_pre,**metrics}) + '\n')
                tqdm.write(f"stage={args.stage} step={step+1} pre={val_pre} "
                           f"train={log['total']:.4f} val={metrics['total']:.4f}")
            val_dir = output / 'val'
            val_dir.mkdir(exist_ok=True)
            (val_dir / f'step_{step + 1:06d}.json').write_text(
                json.dumps({'step': step + 1, 'stage': args.stage,
                            'results': validation_results}, indent=2) + '\n')
            save_state(output, model, optimizer, scheduler, step + 1, args, stage)


if __name__ == '__main__':
    main()
