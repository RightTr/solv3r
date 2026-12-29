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
from terra3r.streaming import OVERLAP, WINDOW_SIZE, WINDOW_STEP, observe, window_features


_ARCHITECTURE = 'terra_ortho_geometry_v20'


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


def _patch_embed_weights(weights):
    """The original v11 convolution has the same parameters as PatchEmbed.proj."""
    if 'ray_embed.weight' not in weights:
        return weights
    rename = {'ray_embed.weight': 'ray_embed.proj.weight', 'ray_embed.bias': 'ray_embed.proj.bias'}
    return {rename.get(k, k): v for k, v in weights.items()}


def _merge_alignment_heads(model, weights):
    """Keep legacy XY/yaw and AGL predictions in a single shared MLP."""
    prefix = 'alignment_head.delta_head.'
    height = 'alignment_head.agl_head.'
    if prefix + '3.bias' not in weights or weights[prefix + '3.bias'].shape != (3,):
        return weights

    # Both old heads normalized the same View. Fold their different LayerNorm
    # affine parameters into the two input projections, then concatenate them.
    merged = {k: v.detach().clone() for k, v in model.alignment_head.delta_head.state_dict().items()}
    merged['0.weight'].fill_(1)
    merged['0.bias'].zero_()
    merged['3.weight'].zero_()
    merged['3.bias'].zero_()

    def copy_branch(visual, output, hidden, rows):
        w = weights[visual + '1.weight']
        merged['1.weight'][hidden] = w * weights[visual + '0.weight']
        merged['1.bias'][hidden] = weights[visual + '1.bias'] + w @ weights[visual + '0.bias']
        merged['3.weight'][rows, hidden] = weights[output + 'weight']
        merged['3.bias'][rows] = weights[output + 'bias']

    copy_branch(prefix, prefix + '3.', slice(0, 256), slice(0, 3))
    if any(k.startswith(height) for k in weights):
        copy_branch(height + 'visual.', height + 'delta.', slice(256, 320), slice(6, 7))
    result = {k: v for k, v in weights.items() if not k.startswith(height)}
    result.update({prefix + k: v for k, v in merged.items()})
    return result


def load_model_weights(model, weights, *, warm_start=False):
    """Allow complete new modules to start from scratch only when training."""
    weights = _merge_alignment_heads(model, _patch_embed_weights(weights))
    if warm_start:
        # Older heads appended fx/W and fy/H. Trim only their LayerNorm and input projection.
        width = model.scale_head[1].in_features
        keys = [f'{head}.{key}' for head in ('scale_head', 'gravity_head')
                for key in ('0.weight', '0.bias', '1.weight')]
        if all(k in weights and weights[k].shape[-1] == width + 2 for k in keys):
            weights = {**weights, **{k: weights[k][..., :width] for k in keys}}
        # Preserve the learned XY projection while the new height column learns.
        pe = 'alignment_head.position_mlp.0.weight'
        if pe in weights and weights[pe].shape[1] == 2:
            weights = {**weights, pe: torch.nn.functional.pad(weights[pe], (0, 1))}
        # v17 projected directly to model width. Reuse its XYZ input layer only.
        if 'alignment_head.geo_proj.weight' not in weights:
            weights = {k: v for k, v in weights.items() if not k.startswith('alignment_head.position_mlp.2.')}
        # Older SAHs queried the map with UAV tokens. Preserve visual matching
        # when reversing attention, including the per-head normalization.
        if 'alignment_head.no_match' not in weights:
            weights = dict(weights)
            prefix = 'alignment_head.final_frame.attn.'
            for suffix in ('weight', 'bias'):
                packed = prefix + 'qkv.' + suffix
                if packed in weights:
                    q, k, v = weights[packed].chunk(3)
                    weights[packed] = torch.cat((k, q, v))
                qn, kn = prefix + 'q_norm.' + suffix, prefix + 'k_norm.' + suffix
                if qn in weights and kn in weights:
                    weights[qn], weights[kn] = weights[kn].clone(), weights[qn].clone()
    missing, _ = model.load_state_dict(weights, strict=False)
    if not missing:
        return
    if warm_start:
        # v10 lacks the ray embedding. v7 also lacks the spatial SAH readout.
        rays = {'ray_embed.' + k for k in model.ray_embed.state_dict()}
        keys = model.alignment_head.state_dict()
        added = {'alignment_head.' + k for k in keys
                 if k.startswith(('position_mlp.', 'spatial_blocks.'))}
        geometry = {'alignment_head.' + k for k in keys
                    if k.startswith(('position_mlp.2.', 'map_proj.', 'geo_proj.'))}
        chunk = geometry | {'alignment_head.no_match'}
        if set(missing) in (geometry, chunk, chunk | rays, chunk | rays | added):
            return
    raise RuntimeError(f'Missing checkpoint weights: {missing}')


def load_base(model, path):
    if Path(path).suffix == '.pt':
        saved = torch.load(path, map_location='cpu', weights_only=False)
        load_model_weights(model, saved['model'], warm_start=True)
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
    model.alignment_head.initialize_from(model.block.frame_attn, model.block.g_frame)
    model.satellite_encoder.backbone.load_state_dict(model.encoder.state_dict())


class WindowInputs(NamedTuple):
    x0: torch.Tensor
    pos: torch.Tensor
    intrinsics: torch.Tensor | None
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
    intrinsics = sample.get('K')
    if intrinsics is not None:
        intrinsics = intrinsics.to(device=images.device, dtype=torch.float32)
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
               canonical_options=None, extra_xy=None):
    """Share the solver and alignment readout across training, validation and inference."""
    x0, pos, _, encoded, mask = inputs
    z, sat, coords = model.solve(x0, pos, encoded, mask, steps, offset=sample.get('overlap_offset'),
                                 cross_metrics=cross_metrics, cache=cache)
    if not supervised:
        model.satellite_encoder.remember(encoded, sat, mask)
    pred = model.decode_aligned(z, pos, sat, coords, encoded, mask,
                                sample['alignment_init'], sample['agl_px'], sample['rgb'].shape[-2:],
                                supervised=supervised, canonical_options=canonical_options, extra_xy=extra_xy)
    if not supervised and 'overlap_offset' in sample:
        pred['overlap_offset'] = (z[WINDOW_STEP:] - x0[WINDOW_STEP:]).detach()
    return pred, z, sat


def predict(model, sample, steps=16):
    return run_window(model, sample, window_inputs(model, sample), steps,
                      canonical_options=sample.get('canonical_options'))[0]


class WindowInference:
    """Manage the overlap and tile cache for fixed-stride streaming."""
    def __init__(self, model, calls, canonical_options, infer=None, tile_cache=None):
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
                      overlap_offset=self.overlap_offset)
        output = self.infer(self.model, sample, self.calls)
        canonical = output['canonical']
        self.feature_tail = features[-OVERLAP:].clone()
        self.overlap_offset = output.get('overlap_offset')
        return sample, output, canonical, observe(output, crop, canonical)


def paired_xy(sample, settings):
    """Apply a metric shift only to the SAH prior, without recropping the DOP."""
    if not settings or random.random() >= settings['probability']:
        return None
    xy = sample['alignment_init'].reshape(8)[6:].float()
    radius = random.uniform(*settings['radius_m'])
    angle = random.random() * math.tau
    direction = xy.new_tensor([math.cos(angle), math.sin(angle)])
    return (xy + direction * (radius / sample['satellite_gsd'])).reshape(1, 2)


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

    def forward(self, sample, step=None):
        ids = sample['frame_ids']
        self.rollout_info = dict(first_frame=int(ids[0]), frame_step=int(ids[1] - ids[0]),
                                 satellite_gsd=float(sample['satellite_gsd']))
        device = next(self.model.parameters()).device
        sample = move(sample, device)
        model, stream = self.model, sample.get('stream')
        inputs = window_inputs(model, sample)
        x0, encoded, mask = inputs.x0, inputs.encoded, inputs.mask
        self.rollout_info['has_intrinsics'] = inputs.intrinsics is not None
        calls = self.args.solver_calls
        state_bytes = (x0.numel() + mask.numel() * x0.size(-1)) * 4
        cache = ActivationCache(device, state_bytes, calls, self.target_gib - self.margin_gib if self.target_gib else None)
        pair = getattr(self.args, 'xy_pair', None)
        extra_xy = paired_xy(sample, pair)
        self.rollout_info['xy_paired'] = extra_xy is not None
        pred, z, sat = run_window(model, sample, inputs, calls, supervised=True, cache=cache,
                                  canonical_options=self.args.canonical_options, extra_xy=extra_xy)
        self.rollout_info.update(active_tiles=len(encoded['ids']), solver_cache_gib=round(cache.budget / 2**30, 3),
                                 cached_calls=cache.cached, attention_cache_calls=cache.attention_calls,
                                 checkpointed_calls=calls-cache.cached)
        canonical = pred['canonical']
        end = self.args.noise_steps
        weight = 1. if step is None or step >= end else 0.1 + 0.9 * (step - 1) / (end - 1)
        self.rollout_info['projection_weight'] = weight
        if extra_xy is not None:
            pred['xy_pair_shift'] = extra_xy[0] - sample['alignment_init'].reshape(8)[6:]
            pred['xy_response_weight'] = pair['weight']
        losses = self.criterion(pred, sample, canonical=canonical, projection_weight=weight)
        if stream is not None:
            self.rollout_info.update(stream_window=stream.index, stream_overlap=stream.overlap,
                                     xy_prior_error_m=stream.prior_error_m,
                                     inherited_tiles=sum(k in stream.memory.hidden for k in encoded['ids']))
            with torch.no_grad():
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
                 architecture=_ARCHITECTURE,
                 rank_rng=rank_rng, best_score=best_score)
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)
    if best:
        temporary = output / 'best.pt.tmp'
        shutil.copyfile(path, temporary)
        temporary.replace(output / 'best.pt')


def load_training_state(path, model, criterion, optimizer, scheduler, args, rank):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('architecture') != _ARCHITECTURE:
        raise ValueError('Model architecture changed. Use --checkpoint to initialize from older weights.')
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
                   model.alignment_head, model.scale_head, model.gravity_head, model.satellite_height_head,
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
    args.model.pop('overlap', None)
    args.canonical_options = config['canonical']
    args.satellite_crop = dict(config['satellite_crop'], tile_size=args.model['tile_size'])
    if args.noise_steps < 0:
        parser.error('--noise-steps must be non-negative')
    if args.resume:
        # Unspecified CLI values are restored with the optimizer.
        args.noise_steps = cli.noise_steps
    if args.stream_windows < 2:
        parser.error('Stage 2 requires at least two windows')
    if type(args.min_train_overlap) is not int or not 1 <= args.min_train_overlap < WINDOW_SIZE:
        parser.error(f'train.min_train_overlap must be an integer from 1 to {WINDOW_SIZE - 1}')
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
        group('alignment', args.alignment_lr, model.alignment_head, model.scale_head, model.gravity_head),
        group('satellite_height', args.height_lr, model.satellite_height_head),
        group('satellite_global', args.satellite_lr, refiner.satellite_global, refiner.global_gates),
        group('ray_embed', args.qkv_lr, model.ray_embed),
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay, fused=params[0].is_cuda)
    return optimizer, params
