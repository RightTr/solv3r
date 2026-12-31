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
from terra3r.network.sah import AbsoluteAlignmentHead, CorrespondenceTransformer, DecoupledAbsoluteAlignmentHead
from terra3r.network.satellite_enc import TileMemory
from terra3r.satellite.initializer import crop_sample
from terra3r.streaming import WindowConfig, observe, window_features


_ARCHITECTURE = 'terra_ortho_geometry_v27'


def architecture_for(model):
    if isinstance(model.alignment_head, DecoupledAbsoluteAlignmentHead):
        return 'terra_ortho_geometry_v31'
    if isinstance(model.alignment_head, AbsoluteAlignmentHead):
        return 'terra_ortho_geometry_v30'
    if isinstance(model.alignment_head.xy_head, CorrespondenceTransformer):
        return 'terra_ortho_geometry_v29'
    return 'terra_ortho_geometry_v28' if model.alignment_head.xy_head is not None else _ARCHITECTURE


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


def load_base(model, path):
    if Path(path).suffix == '.pt':
        saved = torch.load(path, map_location='cpu', weights_only=False)
        weights = saved['model']
        architecture = saved.get('architecture')
        if isinstance(model.alignment_head, DecoupledAbsoluteAlignmentHead):
            if architecture == 'terra_ortho_geometry_v30':
                prefix = 'alignment_head.'
                shared = {k: v for k, v in weights.items() if not k.startswith(prefix)}
                for name, initial in model.alignment_head.state_dict().items():
                    source = name.replace('grav_spatial_blocks.', 'spatial_blocks.').replace(
                        'match_read.', 'read.').replace('match_temporal.', 'temporal.')
                    shared[prefix + name] = weights.get(prefix + source, initial)
                weights = shared
            model.load_state_dict(weights)
            return
        if isinstance(model.alignment_head, AbsoluteAlignmentHead) and architecture != architecture_for(model):
            # Transfer shared feature extractors only. Never interpret a residual head as absolute.
            prior_head = {k.removeprefix('alignment_head.'): weights.pop(k)
                          for k in list(weights) if k.startswith('alignment_head.')}
            for k, v in model.alignment_head.state_dict().items():
                if k.startswith(('matcher.', 'ray_pe.', 'spatial_blocks.', 'gravity_head.', 'scale_head.')):
                    if k in prior_head and prior_head[k].shape == v.shape:
                        v = prior_head[k]
                weights['alignment_head.' + k] = v
        elif architecture == 'terra_ortho_geometry_v26':
            weights = {k: v for k, v in weights.items() if not k.startswith('alignment_head.temporal.')}
        elif architecture in ('terra_ortho_geometry_v23', 'terra_ortho_geometry_v24', 'terra_ortho_geometry_v25'):
            # Transfer compatible SAH parameters. Keep the old correction head
            # on the view half and train the new patch inputs from zero.
            prefix = 'alignment_head.'
            head = model.alignment_head.state_dict()
            for key in list(weights):
                if key.startswith(prefix):
                    name = key[len(prefix):]
                    source = weights.pop(key)
                    name = name.replace('final_frame.norm1.', 'matcher.norm.').replace(
                        'final_frame.attn.', 'matcher.')
                    if name == 'uav_value.weight':
                        name = 'matcher.uav_value.weight'
                    if model.alignment_head.xy_head is not None and name in ('delta_head.3.weight', 'delta_head.3.bias'):
                        source = source[-2:].clone()
                    if name in ('delta_head.0.weight', 'delta_head.0.bias', 'delta_head.1.weight'):
                        target = head[name].clone()
                        if name == 'delta_head.1.weight':
                            target.zero_()
                        target[..., :source.size(-1)] = source
                        head[name] = target
                    elif name in head and source.shape == head[name].shape:
                        head[name] = source
            weights.update({prefix + name: tensor for name, tensor in head.items()})
        if model.alignment_head.xy_head is not None and architecture != architecture_for(model):
            weights = {k: v for k, v in weights.items() if not k.startswith('alignment_head.xy_head.')}
            # Keep only yaw / AGL from the old shared readout.
            for suffix in ('weight', 'bias'):
                key = 'alignment_head.delta_head.3.' + suffix
                weights[key] = weights[key][-2:].clone()
            weights.update({'alignment_head.xy_head.' + k: v
                            for k, v in model.alignment_head.xy_head.state_dict().items()})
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
               canonical_options=None, extra_xy=None):
    """Share the solver and alignment readout across training, validation and inference."""
    x0, pos, intrinsics, encoded, mask = inputs
    z, sat, coords = model.solve(x0, pos, encoded, mask, steps, offset=sample.get('overlap_offset'),
                                 cross_metrics=cross_metrics, cache=cache)
    if not supervised:
        model.satellite_encoder.remember(encoded, sat, mask)
    pred = model.decode_aligned(z, pos, sat, coords, encoded, mask,
                                sample.get('alignment_init'), sample.get('agl_px'), sample['rgb'].shape[-2:],
                                supervised=supervised, canonical_options=canonical_options, extra_xy=extra_xy,
                                intrinsics=intrinsics, gsd=sample['satellite_gsd'])
    if not supervised and 'overlap_offset' in sample:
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
        calls = self.args.solver_calls
        state_bytes = (x0.numel() + mask.numel() * x0.size(-1)) * 4
        cache = ActivationCache(device, state_bytes, calls, self.target_gib - self.margin_gib if self.target_gib else None)
        pair = None if isinstance(model.alignment_head, (AbsoluteAlignmentHead, DecoupledAbsoluteAlignmentHead)) else getattr(self.args, 'xy_pair', None)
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
                 architecture=architecture_for(model),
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
    if state.get('architecture') != architecture_for(model):
        raise ValueError(f'Resume requires a {architecture_for(model)} checkpoint.')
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
    if config['loss'].get('decoupled_stepwise_loss') and not args.model.get('decoupled_alignment'):
        parser.error('decoupled_stepwise_loss requires model.decoupled_alignment')
    args.window = config['window']
    try:
        WindowConfig(**args.window)
    except (TypeError, ValueError) as exc:
        parser.error(f'Invalid window configuration: {exc}')
    args.canonical_options = config['canonical']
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
