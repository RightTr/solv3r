"""Stage-aware Terra3R training on MovingDrone scene windows."""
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
from terra3r.loss.spatial import spatial_loss
from terra3r.network import Terra3RNetwork
from terra3r.network.sah import satellite_uv_to_xy, metric_scale
from terra3r.network.cameras import pose_enc_to_extri_intri
from dataloader import TerraDataset
from roma import GRMInitializer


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
            perturb=False, use_checkpoint=False, match_initial=None, capture_spatial=False):
    z = x0.clone()
    static = sat_state['static']
    if model.block.enable_grm:
        sat_state = model.block.initialize_match(match_initial, sat_state)
    if pre_steps:
        with torch.no_grad():
            for _ in range(pre_steps):
                z, sat_state = model.block(z, x0, pos, sat_state, patch_grid, model.patch_start_idx)
        # Truncated BPTT. The satellite static branch must retain its gradient path.
        z = z.detach()
        sat_state = {key: (value.detach() if torch.is_tensor(value) else value)
                     for key, value in sat_state.items()}
        sat_state['static'] = static
    if perturb:
        if torch.rand((), device=z.device) < .5:
            scale = z.float().square().mean().sqrt().to(z.dtype)
            z = z + torch.randn_like(z) * scale * (.5 * torch.rand((), device=z.device))
        else:
            reset = torch.rand(z.shape[0], device=z.device) < .5
            z = torch.where(reset[:, None, None], x0, z)
    for step in range(steps):
        capture = capture_spatial and step == steps - 1
        sat_state['capture_spatial'] = capture
        if use_checkpoint and torch.is_grad_enabled() and model.block.enable_grm:
            def run_grm(current, memory, static, match, capture=capture):
                state = {'memory': memory, 'static': static, 'match_hidden': match,
                         'capture_spatial': capture}
                updated, state = model.block(current, x0, pos, state, patch_grid, model.patch_start_idx)
                result = (updated, state['memory'], state['match_hidden'])
                return result + (state['read_query'], state['read_satellite']) if capture else result
            result = checkpoint(run_grm, z, sat_state['memory'], sat_state['static'],
                                sat_state['match_hidden'], use_reentrant=False)
            z, memory, match = result[:3]
            sat_state = {**sat_state, 'memory': memory, 'match_hidden': match}
            if capture:
                sat_state.update(read_query=result[3], read_satellite=result[4])
        else:
            z, sat_state = model.block(z, x0, pos, sat_state, patch_grid, model.patch_start_idx)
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


def predict(model, sample, steps, pre_steps=0, perturb=False, gradient_checkpointing=False,
            match_initial=None, mask_ratio=0., capture_spatial=False):
    images, satellite = sample['rgb'], sample['satellite'][None]
    _, _, h, w = images.shape
    with torch.no_grad():
        features = model.encode_images(images)
        x0 = torch.cat((model.view_tokens(len(images)), features), 1).float()
        pos = model.rope_positions(len(images), h, w, images.device)
    sat = model.encode_satellite(satellite)
    if mask_ratio:
        count = max(1, round(match_initial.shape[0] * mask_ratio))
        indices = torch.randperm(match_initial.shape[0], device=match_initial.device)[:count]
        mask = torch.zeros(match_initial.shape[0], device=match_initial.device, dtype=torch.bool)
        mask[indices] = True
        match_initial = match_initial.masked_fill(mask[:, None], 0)
        sat['hidden_mask'] = mask
    z, sat = rollout(model, x0, pos, sat, (h // model.patch_size, w // model.patch_size),
                     steps, pre_steps=pre_steps, perturb=perturb, use_checkpoint=gradient_checkpointing,
                     match_initial=match_initial, capture_spatial=capture_spatial)
    pred = model.decode(z, h, w, pos, sat)
    return pred, sat


def scene_loss(model, sample, stage, criterion, match_initial, teacher_output,
               pre_steps=0, perturb=False, gradient_checkpointing=False):
    pred, sat = predict(model, sample, stage['differentiable_calls'], pre_steps, perturb,
                        gradient_checkpointing, match_initial,
                        stage.get('hidden_mask_ratio', .15) if criterion.lambda_hidden else 0.,
                        capture_spatial=bool(criterion.lambda_spatial))
    if criterion.lambda_hidden:
        sat['distill_hidden'] = model.block.grm.hidden_adapter(sat['match_hidden'])
    spatial = (spatial_loss(model.block.grm.read, sat['read_query'], sat['read_satellite'],
                            sat['xy'], sample, patch_size=model.patch_size)
               if criterion.lambda_spatial else None)
    losses = criterion(pred, teacher_output, sample, sat, match_initial, spatial)
    return pred, sat, losses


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


def scale_metrics(pred, sample):
    """Report scale and trajectory-derived relative scale error when observable."""
    scale_norm = pred['scale_norm'].detach().float()
    scale_pixel = pred['scale_pixel'].detach().float()
    scale_metric = metric_scale(scale_norm, scale_pixel, sample['satellite_bounds'], sample['satellite_gsd'])
    metrics = {'scale_norm': float(scale_norm), 'scale_pixel': float(scale_pixel),
               'scale_metric': float(scale_metric)}
    poses = pose_enc_to_extri_intri(pred['pose_enc'].detach().float())[0]
    local = poses[:, :3, 3]
    gt = sample['absolute_poses'][:, :3, 3].float()
    valid = torch.isfinite(local).all(-1) & torch.isfinite(gt).all(-1)
    local_dist = torch.pdist(local[valid])
    gt_dist = torch.pdist(gt[valid])
    denom = local_dist.square().sum()
    if local_dist.numel() and denom > 1e-12:
        reference = (local_dist * gt_dist).sum() / denom
        if reference > 1e-12:
            metrics['scale_relative_error'] = float((scale_metric - reference).abs() / reference)
    return metrics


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
                 matching_init='geometry_cross_attention_v1' if model.block.enable_grm else None)
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)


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
    stage = config['stages'][str(args.stage)]
    if args.stage > 1 and not (args.init or args.resume):
        parser.error('Stage 2/3 must start with --init previous/latest.pt or --resume this/latest.pt')
    if args.init and args.resume:
        parser.error('--init and --resume have distinct meanings and cannot be used together')
    return args, stage, config


def main(args_stage_config=None, model_setup=None, train_mode=None):
    args, stage, config = args_stage_config or make_args()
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
        if model.block.enable_grm and previous.get('matching_init') != 'geometry_cross_attention_v1':
            expected = model.state_dict()
            weights = {key: value for key, value in weights.items()
                       if key in expected and value.shape == expected[key].shape}
        # Older SAH checkpoints used a satellite pooling query.
        obsolete = ('sah.pool_query', 'sah.history_slots', 'sah.history_read.',
                    'sah.history_modulation.', 'sah.memory_write.', 'sah.memory_gate')
        weights = {key: value for key, value in weights.items() if not key.startswith(obsolete)}
        if 'sah.recurrent_delta_head.weight' in weights:
            weights.pop('sah.recurrent_delta_head.weight')
            weights.pop('sah.recurrent_delta_head.bias')
        info = model.load_state_dict(weights, strict=False)
        missing = [key for key in info.missing_keys
                   if not key.startswith(('block.grm.', 'sah.cross_attn.',
                                          'sah.query_norm.', 'sah.satellite_norm.',
                                          'sah.recurrent_delta_head.'))]
        if missing or info.unexpected_keys:
            raise RuntimeError(f'Checkpoint mismatch: missing={missing}, unexpected={info.unexpected_keys}')
    if model_setup is not None:
        model_setup(model)
    model = model.to(device).train()
    keep_frozen_eval(model)
    if train_mode is not None:
        train_mode(model)
    criterion = Terra3RLoss(**stage['loss'])
    teacher = None
    teacher_device = torch.device(args.teacher_device)
    initializer = None
    if model.block.enable_grm:
        initializer = GRMInitializer(**config['roma_teacher'], device=teacher_device)
    elif criterion.lambda_hidden or criterion.lambda_spatial:
        raise ValueError('Hidden and spatial supervision require enable_grm=true')
    if stage['loss']['lambda_distill'] > 0:
        teacher = Solv3R.from_pretrained(args.checkpoint, device=str(teacher_device))
        teacher.eval()
        teacher.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    def schedule(step):
        warmup = min((step + 1) / max(args.warmup, 1), 1.)
        decay = .5 * (1. + math.cos(math.pi * step / max(args.steps, 1)))
        return warmup * decay
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        if model.block.enable_grm and state.get('matching_init') != 'geometry_cross_attention_v1':
            raise ValueError('This checkpoint uses a different solver; use --init with a new output directory')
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
            match_initial = initializer(sample, device) if initializer is not None else None
            with amp():
                target = teacher_predict(teacher, sample, teacher_device, device) if teacher else None
                pred, sat, losses = scene_loss(model, sample, stage, criterion, match_initial, target,
                                                pre, perturb, args.gradient_checkpointing)
            (losses['total'] / args.accumulate).backward()
            for key, value in losses.items():
                loss_sums[key] = loss_sums.get(key, 0.) + float(value.detach()) / args.accumulate
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        log = {**loss_sums, **geographic_errors(pred, sample), **scale_metrics(pred, sample), 'step': step+1, 'stage': args.stage,
               'pre_steps': pre, 'unroll': stage['differentiable_calls'],
               'memory_rms': float(sat['memory'].detach().float().square().mean().sqrt()),
               'feedback_gate': float(model.block.geo_feedback_gate.detach()),
               'scale': float(pred['geo_state']['scale'].detach()),
               'lr': float(optimizer.param_groups[0]['lr']),
               'gpu_peak_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0}
        with (output / 'train.log').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'split': 'train', **log}) + '\n')
        progress.set_postfix(loss=f"{log['total']:.4f}", hidden=f"{log['hidden_distill']:.4f}")
        if (step + 1) % args.validate_every == 0 or (step + 1) == args.steps:
            model.eval()
            records = []
            with torch.no_grad():
                for val in tqdm(val_loader, desc='Validation', unit='scene', leave=False):
                    val = move(val, device)
                    with amp():
                        t_val = teacher_predict(teacher, val, teacher_device, device) if teacher else None
                        match_initial = initializer(val, device) if initializer is not None else None
                        for val_pre in stage.get('validation_pre_calls', [0]):
                            for val_calls in stage.get('validation_calls', [stage['differentiable_calls']]):
                                out, sat_val = predict(model, val, val_calls, pre_steps=val_pre,
                                                       match_initial=match_initial,
                                                       mask_ratio=stage.get('hidden_mask_ratio', .15) if criterion.lambda_hidden else 0.,
                                                       capture_spatial=bool(criterion.lambda_spatial))
                                if criterion.lambda_hidden:
                                    sat_val['distill_hidden'] = model.block.grm.hidden_adapter(sat_val['match_hidden'])
                                spatial = (spatial_loss(model.block.grm.read, sat_val['read_query'],
                                                        sat_val['read_satellite'], sat_val['xy'], val,
                                                        patch_size=model.patch_size)
                                           if criterion.lambda_spatial else None)
                                result = criterion(out, t_val, val, sat_val, match_initial, spatial)
                                values = {key: float(value.detach()) for key, value in result.items()}
                                values.update(geographic_errors(out, val))
                                values.update(scale_metrics(out, val))
                                records.append((int(val_pre), int(val_calls), values))
            model.train()
            keep_frozen_eval(model)
            if train_mode is not None:
                train_mode(model)
            validation_results = []
            for val_pre in stage.get('validation_pre_calls', [0]):
                for val_calls in stage.get('validation_calls', [stage['differentiable_calls']]):
                    rows = [r for p, c, r in records if p == val_pre and c == val_calls]
                    if not rows:
                        continue
                    keys = set().union(*(row.keys() for row in rows))
                    metrics = {key: sum(row[key] for row in rows if key in row) /
                               sum(key in row for row in rows) for key in keys}
                    validation_results.append({'pre_steps': val_pre, 'calls': val_calls, **metrics})
                    with (output / 'train.log').open('a', encoding='utf-8') as handle:
                        handle.write(json.dumps({'split':'validation','step':step+1,'stage':args.stage,
                                                 'pre_steps':val_pre,'calls':val_calls,**metrics}) + '\n')
                    tqdm.write(f"stage={args.stage} step={step+1} pre={val_pre} calls={val_calls} "
                               f"train={log['total']:.4f} val={metrics['total']:.4f}")
            val_dir = output / 'val'
            val_dir.mkdir(exist_ok=True)
            (val_dir / f'step_{step + 1:06d}.json').write_text(
                json.dumps({'step': step + 1, 'stage': args.stage,
                            'results': validation_results}, indent=2) + '\n')
            save_state(output, model, optimizer, scheduler, step + 1, args, stage)


if __name__ == '__main__':
    main()
