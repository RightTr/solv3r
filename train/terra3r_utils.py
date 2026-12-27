"""Shared Terra3R training, input and checkpoint helpers."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

from terra3r.network.cameras import canonicalize_geometry
from terra3r.network.layers import ActivationCache
from terra3r.streaming import WINDOW_SIZE, WINDOW_STEP, observe, window_features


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


def load_model_weights(model, weights):
    weights = {k: v for k, v in weights.items() if not k.startswith('confidence.')}
    model.load_state_dict(weights, strict=True)


def load_base(model, path):
    if Path(path).suffix == '.pt':
        saved = torch.load(path, map_location='cpu', weights_only=False)
        load_model_weights(model, saved['model'])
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


def uav_inputs(model, sample):
    images = sample['rgb']
    h, w = images.shape[-2:]
    features = sample.get('uav_features')
    if features is None:
        stream = sample.get('stream')
        features = window_features(model, images, stream.feature_tail if stream else None)
        if stream:
            stream.feature_tail = features[stream.next_step:].clone()
    x0 = torch.cat((model.view_tokens(len(images)), features), 1).float()
    pos = model.rope_positions(len(images), h, w, images.device)
    return x0, pos, h, w


def satellite_inputs(model, sample):
    encoder = model.satellite_encoder
    sat = encoder(sample['satellite'].shape[-2:], sample['satellite_context'],
                  tuple(map(tuple, sample['tile_ids'])), sample['tile_slots'], sample.get('tile_memory'))
    return sat, encoder.tile_mask(sat, sample['satellite_patch_mask'])


def warm_start(x0, offset):
    """Transfer residuals onto the new window's reference and camera tokens."""
    if offset is None:
        return x0
    z = x0.clone()
    z[:len(offset)] += offset
    return z


def predict(model, sample, steps=16):
    """Run UAV geometry and predict satellite alignment."""
    x0, pos, h, w = uav_inputs(model, sample)
    encoded, mask = satellite_inputs(model, sample)
    initial_z = warm_start(x0, sample.get('overlap_offset'))
    z, sat, coords = model.solve(x0, pos, encoded, mask, steps, initial_z=initial_z)
    model.satellite_encoder.remember(encoded, sat, mask)
    output = model.decode_aligned(z, pos, sat, coords, encoded, mask, sample['alignment_init'], (h, w))
    if 'overlap_offset' in sample:
        output['overlap_offset'] = (z[WINDOW_STEP:] - x0[WINDOW_STEP:]).detach()
    return output


def decode_supervised(model, sample, uav, encoded, mask, coords, z, sat):
    """Decode the same alignment and matching descriptors for both losses and validation."""
    x0, pos, h, w = uav
    pred = model.decode_aligned(z, pos, sat, coords, encoded, mask,
                                sample['alignment_init'], (h, w))
    pred['geo_state']['matching'] = model.decode_matching(z, sat, x0, encoded, coords)
    return pred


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
        device = next(self.model.parameters()).device
        sample = move(sample, device)
        model, stream = self.model, sample.get('stream')
        uav = uav_inputs(model, sample)
        x0, pos, _, _ = uav
        encoded, mask = satellite_inputs(model, sample)
        calls = self.args.solver_calls
        state_bytes = (x0.numel() + mask.numel() * x0.size(-1)) * 4
        cache = ActivationCache(x0.device, state_bytes, calls,
                                self.target_gib - self.margin_gib if self.target_gib else None)
        initial_z = warm_start(x0, sample.get('overlap_offset'))
        z, sat, coords = model.solve(x0, pos, encoded, mask, calls, initial_z=initial_z, cache=cache)
        self.rollout_info.update(active_tiles=len(encoded['ids']),
                                 solver_cache_gib=round(cache.budget / 2**30, 3), cached_calls=cache.cached,
                                 attention_cache_calls=cache.attention_calls, checkpointed_calls=calls-cache.cached)
        pred = decode_supervised(model, sample, uav, encoded, mask, coords, z, sat)
        canonical = canonicalize_geometry(pred['world_points'], pred['pose_enc'], **self.args.canonical_options)
        losses = self.criterion(pred, sample, canonical=canonical)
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
                 architecture='terra_ortho_height_v2',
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
    old = state['args']
    if args.noise_steps is None:
        args.noise_steps = old.get('noise_steps', 0)
    if old['canonical_options'] != args.canonical_options:
        raise ValueError('Canonical settings changed. Initialize with --checkpoint instead of --resume.')
    load_model_weights(model, state['model'])
    # Older runs saved a separate optimizer group for the removed heads.
    saved = state['optimizer']
    for i, group in enumerate(saved['param_groups']):
        if group['name'] == 'confidence':
            for param_id in group['params']:
                saved['state'].pop(param_id, None)
            saved['param_groups'].pop(i)
            for key in ('base_lrs', '_last_lr', 'lr_lambdas'):
                state['scheduler'][key].pop(i)
            break
    criterion.load_state_dict(state['criterion'])
    optimizer.load_state_dict(saved)
    scheduler.load_state_dict(state['scheduler'])
    rng = state['rank_rng'][rank]
    torch.set_rng_state(rng['torch'])
    random.setstate(rng['python'])
    torch.cuda.set_rng_state(rng['cuda'])
    # Previous streaming runs ranked graph-optimized trajectories.
    best = state.get('best_score', float('inf'))
    if 'stage2' in old and state['step'] > args.noise_steps:
        best = float('inf')
    return int(state['step']), best


def configure_trainable(model):
    """Freeze the encoder/solver; train satellite modules and geometry heads."""
    model.requires_grad_(False)
    sat = model.satellite_encoder
    for module in (sat.output_projection, sat.view_token, sat.history_proj, model.refiner,
                   model.alignment_head, model.scale_head, model.gravity_head, model.satellite_height_head,
                   model.ray_head, model.depth_head, model.camera_head, model.matching_head):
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
        group('matching_head', args.qkv_lr, model.matching_head),
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay, fused=params[0].is_cuda)
    return optimizer, params
