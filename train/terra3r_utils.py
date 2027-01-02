"""Shared Terra3R training, input and checkpoint helpers."""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors.torch import load_file

from terra3r.network.layers import ActivationCache
from terra3r.network.satellite_enc import TileMemory
from terra3r.satellite.initializer import crop_sample
from terra3r.streaming import WindowConfig, observe, window_features


_ARCHITECTURE = 'terra_ortho_geometry_v33'


def remap_checkpoint(state_dict):
    """Map the released UAV weights directly to Terra3R modules."""
    prefixes = {
        'base.patch_embed_encoder.': 'encoder.',
        'base.ray_decoder.': 'ray_head.',
        'base.depth_decoder.': 'depth_head.',
        'base.camera_head.': 'camera_head.',
        'base.camera_token': 'camera_token',
        'base.register_token': 'register_token',
        'block.': 'block.',
    }
    result = {}
    for key, value in state_dict.items():
        if key == 'base.patch_embed_encoder.mask_token':
            continue
        name = next((dst + key[len(src):] for src, dst in prefixes.items() if key.startswith(src)), 'block.' + key)
        result[name] = value
    return result


def keep_frozen_eval(model):
    # Keep the frozen DINO encoders in evaluation mode.
    model.encoder.eval()
    model.satellite_encoder.backbone.eval()


def _split_v31(model, state, optimizer=None):
    """Split the two V31 output rows. New geometry readers start with fresh Adam moments."""
    head = model.alignment_head
    prefix = 'alignment_head.'
    weights = state['model']
    for name, value in head.state_dict().items():
        key = prefix + name
        if name.startswith('scale_geom_read.'):
            weights[key] = value
        elif name == 'q_agl':
            weights[key] = weights[prefix + 'q_scale'].clone()
        elif name.startswith(('agl_read.', 'agl_temporal.')):
            weights[key] = weights[prefix + name.replace('agl_', 'match_', 1)].clone()
        elif name.startswith('agl_head.'):
            old = prefix + name.replace('agl_head.', 'scale_head.')
            shared = weights[old]
            if name.startswith('agl_head.3.'):
                weights[key] = shared[1:].clone()
                weights[old] = shared[:1].clone()
            else:
                weights[key] = shared.clone()

    if optimizer is None:
        return
    # V31 stored positional Adam IDs. Only the alignment group changes;
    # removing the new parameters restores its original registration order.
    saved = state['optimizer']
    group = next(g for g in saved['param_groups'] if g['name'] == 'alignment')
    new_id = max(i for g in saved['param_groups'] for i in g['params']) + 1
    old_ids = iter(group['params'])
    ids = []
    for name, param in head.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('up_aux_head.') and prefix + name not in weights:
            continue
        if name.startswith(('q_agl', 'agl_', 'scale_geom_read.')):
            ids.append(new_id)
            new_id += 1
            continue
        idx = next(old_ids)
        ids.append(idx)
        for field, value in saved['state'].get(idx, {}).items():
            if field == 'step':
                continue
            if name.startswith('scale_head.3.'):
                value = value[:1].clone()
                saved['state'][idx][field] = value
            if value.shape != param.shape:
                raise ValueError(f'V31 optimizer shape mismatch for {name}')
    if next(old_ids, None) is not None:
        raise ValueError('Unexpected V31 alignment parameters')
    group['params'] = ids


def _migrate_alignment(model, state, *, resume=False):
    """Migrate legacy alignment parameters and their Adam slots in memory."""
    aux = model.alignment_head.up_aux_head
    prefix = 'alignment_head.up_aux_head.'
    weights = state['model']
    removed = weights.pop('alignment_head.relative_xy_proj.weight', None)
    if removed is not None and resume:
        # Old enable_prior registered the bias-free projection last.
        opt = state['optimizer']
        group = next(g for g in opt['param_groups'] if g['name'] == 'alignment')
        if len(group['params']) != len(list(model.alignment_head.parameters())) + 1:
            raise ValueError('Unexpected legacy prior optimizer layout')
        opt['state'].pop(group['params'].pop(), None)
    if any(k.startswith(prefix) for k in weights):
        return
    weights.update({prefix + k: v for k, v in aux.state_dict().items()})
    if resume:
        # up_aux_head is registered last, after all existing SAH parameters.
        params = list(model.alignment_head.parameters())
        extra = list(aux.parameters())
        assert all(a is b for a, b in zip(params[-len(extra):], extra))
        groups = state['optimizer']['param_groups']
        group = next(g for g in groups if g['name'] == 'alignment')
        first = max(i for g in groups for i in g['params']) + 1
        group['params'].extend(range(first, first + len(extra)))


def load_base(model, path):
    if Path(path).suffix == '.pt':
        saved = torch.load(path, map_location='cpu', weights_only=False)
        weights = saved['model']
        architecture = saved.get('architecture')
        if architecture in (_ARCHITECTURE, 'terra_ortho_geometry_v34', 'terra_ortho_geometry_v35'):
            model.alignment_head.enable_prior()
        if 'alignment_head.xy_gates' in weights:
            model.alignment_head.enable_view_xy(model.refiner)
            if weights['alignment_head.xy_head.3.weight'].shape[0] == 3:
                model.alignment_head.enable_joint_xy_yaw()
                if 'alignment_head.xy_match_read.attn.qkv.weight' in weights:
                    model.alignment_head.enable_fused_read()
        if 'alignment_head.registration.queries' in weights:
            model.alignment_head.enable_registration()
        if 'alignment_head.xy_view_skip' in weights:
            model.alignment_head.enable_response_xy()
        if architecture == 'terra_ortho_geometry_v31':
            _split_v31(model, saved)
        if architecture == 'terra_ortho_geometry_v30':
            prefix = 'alignment_head.'
            shared = {k: v for k, v in weights.items() if not k.startswith(prefix)}
            for name, initial in model.alignment_head.state_dict().items():
                source = name.replace('grav_spatial_blocks.', 'spatial_blocks.').replace(
                    'match_read.', 'read.').replace('match_temporal.', 'temporal.')
                shared[prefix + name] = weights.get(prefix + source, initial)
            weights = shared
        else:
            _migrate_alignment(model, saved)
        if model.alignment_head.relative_height:
            weights = {k: v for k, v in weights.items()
                       if not k.startswith(('alignment_head.q_agl', 'alignment_head.agl_'))}
        model.load_state_dict(weights)
        return
    state = remap_checkpoint(load_file(str(path)))
    expected = {key for key in model.state_dict() if key.startswith(
        ('encoder.', 'block.', 'ray_head.', 'depth_head.', 'camera_head.'))
        or key in ('camera_token', 'register_token')}
    missing, unexpected = expected - state.keys(), state.keys() - expected
    if missing or unexpected:
        raise RuntimeError(f'Base checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}')
    model.load_state_dict(state, strict=False)
    model.refiner.initialize_from(model.block)
    model.alignment_head.matcher.initialize_from(model.block.frame_attn)
    model.satellite_encoder.backbone.load_state_dict(model.encoder.state_dict())


class WindowInputs(NamedTuple):
    x0: torch.Tensor
    pos: torch.Tensor
    intrinsics: torch.Tensor
    encoded: dict
    mask: torch.Tensor


def window_inputs(model, sample):
    images = sample['rgb']
    h, w = images.shape[-2:]
    features = sample.get('uav_features')
    if features is None:
        stream = sample.get('stream')
        features = window_features(model, images, stream.feature_tail if stream else None)
        if stream:
            stream.feature_tail = features[stream.next_step:].clone()
    intrinsics = sample['K'].to(device=images.device, dtype=torch.float32)
    if intrinsics.shape not in ((3, 3), (len(images), 3, 3)):
        raise ValueError('K must have shape [3,3] or [frames,3,3]')
    x0 = model.uav_tokens(images, features, intrinsics)
    pos = model.rope_positions(len(images), h, w, images.device)

    encoder = model.satellite_encoder
    encoded = encoder(sample['satellite'].shape[-2:], sample['satellite_context'],
                      tuple(map(tuple, sample['tile_ids'])), sample['tile_slots'], sample.get('tile_memory'))
    mask = encoder.tile_mask(encoded, sample['satellite_patch_mask'])
    return WindowInputs(x0, pos, intrinsics, encoded, mask)


def run_window(model, sample, inputs, steps, *, supervised=False, cache=None, cross_metrics=None,
               canonical_options=None):
    """Share the solver and alignment readout across training, validation and inference."""
    x0, pos, intrinsics, encoded, mask = inputs
    z, sat, coords = model.solve(x0, pos, encoded, mask, steps, offset=sample.get('overlap_offset'),
                                 cross_metrics=cross_metrics, cache=cache)
    if not supervised:
        model.satellite_encoder.remember(encoded, sat, mask)
    pred = model.decode_aligned(z, pos, sat, coords, encoded, mask,
                                sample['rgb'].shape[-2:],
                                supervised=supervised, canonical_options=canonical_options,
                                intrinsics=intrinsics, gsd=sample['satellite_gsd'], prior=sample['alignment_init'])
    if not supervised and 'overlap_offset' in sample and 'stream' not in sample:
        step = sample['window_step']
        pred['overlap_offset'] = (z[step:] - x0[step:]).detach()
    return pred, z, sat


def predict(model, sample, steps=16):
    return run_window(model, sample, window_inputs(model, sample), steps,
                      canonical_options=sample.get('canonical_options'))[0]


class WindowInference:
    """Manage the overlap and tile cache for fixed-stride streaming."""
    def __init__(self, model, calls, canonical_options, window, infer=None, tile_cache=None):
        self.window = window
        self.model, self.calls = model, calls
        self.options = canonical_options or {}
        self.infer = infer or predict
        self.tile_memory = TileMemory(directory=tile_cache)
        self.feature_tail = self.overlap_offset = None

    def infer_window(self, images, crop, prior, features=None):
        if features is None:
            features = window_features(self.model, images, self.feature_tail)
        sample = crop_sample(images, crop, prior, self.model.patch_size)
        sample.update(K=prior.intrinsics, canonical_options=self.options, tile_memory=self.tile_memory, uav_features=features,
                      overlap_offset=self.overlap_offset, window_step=self.window.window_step)
        output = self.infer(self.model, sample, self.calls)
        canonical = output['canonical']
        self.feature_tail = features[-self.window.overlap:].clone()
        self.overlap_offset = output.get('overlap_offset')
        return sample, output, canonical, observe(output, crop, canonical)


def response_loss(head, features, sample, shifts=None):
    """Same crop, same yaw, same features. Only the XY prior changes."""
    prior = sample['alignment_init'].float().reshape(8)
    target = sample['satellite_camera_pixels'][0].float()
    gsd = torch.as_tensor(sample['satellite_gsd'], device=target.device, dtype=torch.float32).reshape(())
    if shifts is None:
        theta = torch.rand((), device=target.device) * math.tau
        unit = torch.stack((theta.cos(), theta.sin()))
        offset = unit * target.new_empty(()).uniform_(3., 15.)
        shifts = torch.stack((offset, -offset))
    errors = torch.cat((((prior[6:] - target) * gsd)[None], target.new_zeros(1, 2), shifts))
    corrections = torch.stack([
        head.read_view_xy(*features, torch.cat((prior[:6], target + err / gsd))) * gsd
        for err in errors])
    residual = corrections + errors
    paired = residual[2:] - corrections[1]
    huber = torch.nn.functional.smooth_l1_loss
    absolute = huber(residual, torch.zeros_like(residual))
    response = huber(paired, torch.zeros_like(paired))
    gain = 1 - (paired * shifts).sum(-1) / shifts.square().sum(-1)
    return dict(total=absolute + response, xy_absolute=absolute, xy_pair=response,
                xy_response=gain.mean(), xy_clean_error_m=corrections[1].norm())


def registration_correction_loss(head, features, x, sample):
    """One fixed crop, five prior radii. Only the alignment readout is replayed."""
    from terra3r.network.sah import rotate_xy
    init = sample['alignment_init'].float().reshape(8)
    gt = sample['satellite_camera_pixels'][0].float()
    gsd = torch.as_tensor(sample['satellite_gsd'], device=gt.device).float().reshape(())
    edges = gt.new_tensor([0., 2., 5., 10., 20.])
    radii = edges[:-1] + edges.diff() * torch.rand(4, device=gt.device)
    theta = torch.rand(4, device=gt.device) * math.tau
    errors = torch.cat((gt.new_zeros(1, 2), radii[:, None] * torch.stack((theta.cos(), theta.sin()), -1)))
    shifts = errors - (init[6:] - gt) * gsd
    with torch.no_grad():
        yaws = []
        for err in errors:
            prior = torch.cat((init[:6], gt + err / gsd))
            _, angle = head.read_view_delta(*features, prior)
            yaws.append(rotate_xy(torch.cat((angle.cos(), angle.sin())), prior[3:5]))
    with torch.autocast(device_type=gt.device.type, enabled=False):
        batch = {k: v.expand(len(errors), *v.shape[1:]) for k, v in x.items()}
        batch['yaw'] = torch.stack(yaws)
        delta = head.registration(batch, shifts)
        loss = torch.nn.functional.smooth_l1_loss(delta, -errors, reduction='none').mean(1)
        residual = (delta.detach() + errors).norm(dim=1)
        stats = dict(zip(('clean', '0_2', '2_5', '5_10', '10_20'), residual.unbind()))
        return loss @ gt.new_tensor([.15, .15, .25, .25, .20]), stats


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, args):
        super().__init__()
        self.model, self.criterion, self.args = model, criterion, args
        self.rollout_info = {}
        self.target_gib = args.gpu_target_gib
        self.margin_gib = 0.

    def adjust_cache(self, peak_bytes):
        """Back off after peak overshoots and recover up to 1 GiB per interval."""
        if self.target_gib:
            excess = peak_bytes / 2**30 - (self.target_gib - 1)
            self.margin_gib = min(self.target_gib, max(0., self.margin_gib + max(-1., excess)))

    def forward(self, sample):
        ids = sample['frame_ids']
        self.rollout_info = dict(first_frame=int(ids[0]), frame_step=int(ids[1] - ids[0]),
                                 satellite_gsd=float(sample['satellite_gsd']))
        pose = sample['absolute_poses'][0]
        self.rollout_info.update(sample_pitch_deg=math.degrees(math.asin(max(-1., min(1., -float(pose[2, 2]))))),
                                 sample_agl_m=float(sample['agl_gt_px'] * sample['satellite_gsd']))
        device = next(self.model.parameters()).device
        sample = move(sample, device)
        model, stream = self.model, sample.get('stream')
        inputs = window_inputs(model, sample)
        x0, encoded, mask = inputs.x0, inputs.encoded, inputs.mask
        calls = self.args.solver_calls
        if getattr(self.args, 'response_xy', False):
            captured = []
            head = model.alignment_head
            hook = head.register_forward_pre_hook(lambda _, xs: captured.append(xs[:4]))
            try:
                with torch.no_grad():
                    pred, z, sat = run_window(model, sample, inputs, calls,
                                              canonical_options=self.args.canonical_options)
            finally:
                hook.remove()
            canonical = pred['canonical']
            losses = response_loss(head, captured[0], sample)
        else:
            state_bytes = (x0.numel() + mask.numel() * x0.size(-1)) * 4
            cache = ActivationCache(device, state_bytes, calls, self.target_gib - self.margin_gib if self.target_gib else None)
            correction = getattr(self.args, 'registration_correction', False)
            if correction:
                head = model.alignment_head
                features, reg = [], []
                h1 = head.register_forward_pre_hook(lambda _, xs: features.append(xs[:4]))
                h2 = head.registration.register_forward_pre_hook(lambda _, xs: reg.append(xs[0]))
            try:
                pred, z, sat = run_window(model, sample, inputs, calls, supervised=True, cache=cache,
                                          canonical_options=self.args.canonical_options)
            finally:
                if correction:
                    h1.remove()
                    h2.remove()
            self.rollout_info.update(active_tiles=len(encoded['ids']), solver_cache_gib=round(cache.budget / 2**30, 3),
                                     cached_calls=cache.cached, attention_cache_calls=cache.attention_calls,
                                     checkpointed_calls=calls-cache.cached)
            canonical = pred['canonical']
            losses = self.criterion(pred, sample, canonical=canonical)
            if correction:
                balanced, stats = registration_correction_loss(head, features[0], reg[0], sample)
                # Replace the original XY term exactly once, leaving the other tasks intact.
                change = balanced - losses['sat_xy_center']
                losses['total'] = losses['total'] + change
                losses['sat_total'] = losses['sat_total'] + change
                losses['sat_xy_center'] = balanced
                losses.update({f'paired_{k}_error_m': v for k, v in stats.items()})
        with torch.no_grad():
            target = sample['satellite_camera_pixels'][0]
            prior_xy = sample['alignment_init'][6:]
            xy = pred['geo_state']['phi'][6:]
            gsd = sample['satellite_gsd']
            losses['prior_xy_m'] = (prior_xy-target).norm()*gsd
            losses['correction_m'] = (xy-prior_xy).norm()*gsd
            losses['gain_xy_m'] = losses['prior_xy_m'] - (xy-target).norm()*gsd
        if stream is not None:
            self.rollout_info.update(stream_window=stream.index, stream_overlap=stream.overlap,
                                     xy_prior_error_m=stream.prior_error_m,
                                     inherited_tiles=sum(k in stream.memory.hidden for k in encoded['ids']))
            with torch.no_grad():
                if not getattr(self.args, "response_xy", False):
                    model.satellite_encoder.remember(encoded, sat.detach(), mask)
                current = observe(pred, sample['satellite_crop'], canonical)
                stream.advance(current, canonical, z, x0, self.rollout_info)
                losses['xy_anchor_error_m'] = (current.xyz[0, :2] - sample['absolute_poses'][0, :2, 3]).norm()
        return losses


def move(sample, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in sample.items()}


def save_state(output, model, criterion, optimizer, scheduler, step, args, rank_rng=None, best_score=None, best=False):
    state = dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 architecture=_architecture(model),
                 rank_rng=rank_rng, best_score=best_score)
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)
    if best:
        temporary = output / 'best.pt.tmp'
        shutil.copyfile(path, temporary)
        temporary.replace(output / 'best.pt')


def _architecture(model):
    if model.alignment_head.relative_height:
        return 'terra_ortho_geometry_v39'
    if hasattr(model.alignment_head, 'registration'):
        return 'terra_ortho_geometry_v38'
    if hasattr(model.alignment_head, 'xy_match_read'):
        return 'terra_ortho_geometry_v37'
    if not hasattr(model.alignment_head, 'yaw_head'):
        return 'terra_ortho_geometry_v36'
    if hasattr(model.alignment_head, 'xy_view_skip'):
        return 'terra_ortho_geometry_v35'
    return 'terra_ortho_geometry_v34' if hasattr(model.alignment_head, 'xy_read') else _ARCHITECTURE


def load_training_state(path, model, criterion, optimizer, scheduler, args, rank):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('architecture') != _architecture(model):
        raise ValueError(f'Resume requires a {_architecture(model)} checkpoint.')
    _migrate_alignment(model, state, resume=True)
    old = state['args']
    if args.noise_steps is None:
        args.noise_steps = old.get('noise_steps', 0)
    if old['canonical_options'] != args.canonical_options:
        raise ValueError('Canonical settings changed. Initialize with --checkpoint instead of --resume.')
    model.load_state_dict(state['model'])
    criterion.load_state_dict(state['criterion'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    rng = state['rank_rng'][rank]
    torch.set_rng_state(rng['torch'])
    random.setstate(rng['python'])
    torch.cuda.set_rng_state(rng['cuda'])
    return int(state['step']), state['best_score']


def configure_trainable(model):
    """Freeze the encoder/solver; train satellite modules and geometry heads."""
    model.requires_grad_(False)
    sat = model.satellite_encoder
    for module in (sat.output_projection, sat.view_token, sat.history_proj, model.refiner,
                   model.alignment_head, model.satellite_height_head,
                   model.ray_embed, model.ray_head, model.depth_head, model.camera_head):
        module.requires_grad_(True)


def make_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).parent / 'config' / 'tiles.json'))
    for name in ('split', 'checkpoint', 'output', 'resume'):
        parser.add_argument('--' + name)
    for name in ('steps', 'noise-steps', 'validate-every', 'seed', 'num-workers', 'log-every'):
        parser.add_argument('--' + name, type=int)
    cli, _ = parser.parse_known_args()
    config = json.loads(Path(cli.config).read_text())
    parser.set_defaults(**config['paths'], **config['train'], **config['validation'])
    args = parser.parse_args()
    args.model = config['model']
    args.window = config['window']
    try:
        WindowConfig(**args.window)
    except (TypeError, ValueError) as exc:
        parser.error(f'Invalid window configuration: {exc}')
    args.canonical_options = dict(min_scale=1e-4)
    args.satellite_crop = dict(config['satellite_crop'], tile_size=args.model['tile_size'])
    if args.noise_steps < 0:
        parser.error('--noise-steps must be non-negative')
    if args.resume:
        # Unspecified CLI values are restored with the optimizer.
        args.noise_steps = cli.noise_steps
    if args.stream_windows < 2:
        parser.error('Stage 2 requires at least two windows')
    if type(args.max_frame_step) is not int or args.max_frame_step < 1:
        parser.error('train.max_frame_step must be a positive integer')
    return args, config


def build_optimizer(model, args):
    params = [p for p in model.parameters() if p.requires_grad]
    refiner = model.refiner

    def group(name, lr, *modules):
        parameters = ((m,) if isinstance(m, torch.nn.Parameter) else m.parameters() for m in modules)
        return dict(name=name, lr=lr, params=[p for layer in parameters for p in layer if p.requires_grad])

    groups = [
        group('geometry_heads', args.geometry_head_lr, model.ray_head, model.depth_head, model.camera_head),
        group('bidirectional_cross', args.qkv_lr, refiner.satellite_cross, refiner.uav_cross, refiner.uav_proj),
        group('satellite', args.satellite_lr, refiner.satellite_inj, model.satellite_encoder),
        group('alignment', args.alignment_lr, model.alignment_head),
        group('satellite_height', args.height_lr, model.satellite_height_head),
        group('satellite_global', args.satellite_lr, refiner.satellite_global, refiner.global_gates),
        group('ray_embed', args.qkv_lr, model.ray_embed),
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay, fused=params[0].is_cuda)
    return optimizer, params
