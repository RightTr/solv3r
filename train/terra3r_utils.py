"""Shared Terra3R training, input and checkpoint helpers."""
from __future__ import annotations

import argparse
import json
import random
import shutil
import warnings
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

from terra3r.network.cameras import canonicalize_geometry
from terra3r.network.layers import ActivationCache
from terra3r.streaming import WINDOW_SIZE, window_features, window_step
from terra3r.pose_graph import CONF_KEYS, clip_loss, observe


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
    """Import older matching checkpoints for initialization, never their optimizer."""
    if not any(key.startswith('confidence.absolute.') for key in weights):
        warnings.warn('No absolute confidence MLP in checkpoint. Missing confidence heads start untrained.')
        weights = {k: v for k, v in weights.items()
                   if not k.startswith('confidence.') or k.startswith('confidence.edge.')}
        weights.update(model.confidence.absolute.state_dict(prefix='confidence.absolute.'))
        if not any(k.startswith('confidence.edge.') for k in weights):
            weights.update(model.confidence.edge.state_dict(prefix='confidence.edge.'))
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
            stream.feature_tail = features[stream.step:].clone()
    x0 = torch.cat((model.view_tokens(len(images)), features), 1).float()
    pos = model.rope_positions(len(images), h, w, images.device)
    return x0, pos, h, w


def satellite_inputs(model, sample):
    ids = tuple(map(tuple, sample.get('tile_ids', ())))
    sat = model.encode_satellite(sample['satellite'][None], features=sample.get('satellite_features'),
                                 context=sample.get('satellite_context'), ids=ids, slots=sample.get('tile_slots'), memory=sample.get('tile_memory'))
    return sat, model.satellite_encoder.tile_mask(sat, sample.get('satellite_patch_mask'))


def warm_start(x0, offset):
    """Transfer residuals onto the new window's reference and camera tokens."""
    if offset is None:
        return x0
    z = x0.clone()
    z[:len(offset)] += offset
    return z


def predict(model, sample, steps=16, *, overlap=0):
    """Run UAV geometry and predict satellite alignment."""
    x0, pos, h, w = uav_inputs(model, sample)
    sat, mask = satellite_inputs(model, sample)
    initial_z = warm_start(x0, sample.get('overlap_offset')) if overlap else x0
    z, output = model.solve(x0, pos, sat, (h, w), calls=steps, initial_z=initial_z,
                            satellite_mask=mask, alignment_init=sample.get('alignment_init'))
    if overlap:
        output['overlap_offset'] = (z[-overlap:] - x0[-overlap:]).detach()
    return output


def decode_supervised(model, sample, uav, encoded, mask, coords, z, sat):
    """Decode the same alignment and matching descriptors for both losses and validation."""
    x0, pos, h, w = uav
    pred = model.decode_aligned(z, pos, sat, coords, encoded, mask,
                                sample.get('alignment_init'), (h, w), confidence='stream' in sample)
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
        self.rollout_info = {}
        device = next(self.model.parameters()).device
        if 'stream' not in sample:
            return self.window(move(sample, device))
        stream, clip = sample['stream'], sample['clip']
        stats = [self.window(move(window, device)) for window in stream.windows(clip)]
        losses = {k: torch.stack([row[k].reshape(()) for row in stats]).mean() for k in stats[0]}
        graph = stream.graph
        frames = WINDOW_SIZE + stream.step * (len(stats) - 1)
        gt = clip['absolute_poses'][:frames].to(device=device, dtype=torch.double)
        with torch.autocast(device_type=device.type, enabled=False):
            gt_scale = torch.stack([row['geo_gt_scale_m'].reshape(()) for row in stats]).double()
            extra, terms = clip_loss(graph, gt, gt_scale, self.args.stage2)
        losses.update(terms, window_loss=losses['total'], total=losses['total'] + extra)
        self.rollout_info.update(graph_edge_source=graph.edge_source, graph_windows=len(stats), frames=frames)
        return losses

    def window(self, sample):
        model, stream = self.model, sample.get('stream')
        uav = uav_inputs(model, sample)
        x0, pos, _, _ = uav
        encoded, mask = satellite_inputs(model, sample)
        base, coords = model.satellite_tokens(encoded)
        sat = model.satellite_encoder.restore(encoded, base)
        calls = self.args.solver_calls
        cache = ActivationCache(x0.device, (x0.numel() + base.numel()) * 4, calls,
                                self.target_gib - self.margin_gib if self.target_gib else None,
                                self.args.stream_windows - stream.index if stream else 1)
        z, sat = model.solve_iterations(x0, pos, sat, coords, mask, calls=calls,
                                        initial_z=warm_start(x0, sample.get('overlap_offset')), satellite0=base, cache=cache)
        self.rollout_info.update(active_tiles=len(encoded['ids']),
                                 solver_cache_gib=round(cache.budget / 2**30, 3), cached_calls=cache.cached,
                                 attention_cache_calls=cache.attention_calls, checkpointed_calls=calls-cache.cached)
        if stream is None:
            pred = decode_supervised(model, sample, uav, encoded, mask, coords, z, sat)
            return self.criterion(pred, sample)

        self.rollout_info.update(stream_overlap=stream.overlap,
                                 inherited_tiles=sum(k in stream.memory.hidden for k in encoded['ids']))
        # Keep all state mutations outside checkpoint recomputation.
        model.satellite_encoder.remember(encoded, sat.detach(), mask)
        raw, points, losses = checkpoint(self.decode_window, sample, uav, encoded, mask, coords, z, sat,
                                         use_reentrant=False)
        with torch.autocast(device_type=z.device.type, enabled=False):
            if self.args.stage2 == 'r3':
                stream.graph.record(raw, model.confidence.edge)
                current = raw
            else:
                _, current = stream.graph.push(raw, model.confidence.edge)
        stream.advance(current, {'points': points}, (z[stream.step:] - x0[stream.step:]).detach(), self.rollout_info)
        return losses

    def decode_window(self, sample, uav, encoded, mask, coords, z, sat):
        pred = decode_supervised(self.model, sample, uav, encoded, mask, coords, z, sat)
        canonical = canonicalize_geometry(pred['world_points'], pred['pose_enc'], **self.args.canonical_options)
        losses = self.criterion(pred, sample, canonical=canonical)
        with torch.autocast(device_type=z.device.type, enabled=False):
            raw = observe(pred, sample['satellite_crop'], canonical)
            gt = sample['absolute_poses'].double()
            delta = raw.translation[:, :2] - gt[:1, :2, 3]
        losses.update({k: v.detach() for k, v in zip(CONF_KEYS, raw.conf[0])})
        losses['xy_anchor_error_m'] = delta.detach().norm()
        return raw, canonical['points'].detach(), losses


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
    if args.stage2 is None:
        args.stage2 = old.get('stage2', 'graph')
    if args.noise_steps is None:
        args.noise_steps = old.get('noise_steps', 0)
    if old['canonical_options'] != args.canonical_options:
        raise ValueError('Canonical settings changed. Initialize with --checkpoint instead of --resume.')
    if not any(k.startswith('confidence.absolute.') for k in state['model']):
        raise ValueError('Use --checkpoint to initialize from older weights. The optimizer has changed.')
    model.load_state_dict(state['model'])
    criterion.load_state_dict(state['criterion'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    rng = state['rank_rng'][rank]
    torch.set_rng_state(rng['torch'])
    random.setstate(rng['python'])
    torch.cuda.set_rng_state(rng['cuda'])
    return int(state['step']), state.get('best_score', float('inf'))


def configure_trainable(model):
    """Freeze the encoder/solver; train satellite modules and geometry heads."""
    model.requires_grad_(False)
    sat = model.satellite_encoder
    for module in (sat.output_projection, sat.view_token, sat.history_proj, model.refiner,
                   model.alignment_head, model.scale_head, model.gravity_head, model.satellite_height_head,
                   model.ray_head, model.depth_head, model.camera_head, model.matching_head, model.confidence):
        module.requires_grad_(True)


def make_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).parent / 'config' / 'tiles.json'))
    for name in ('split', 'checkpoint', 'output', 'resume'):
        parser.add_argument('--' + name)
    for name in ('steps', 'noise-steps', 'validate-every', 'seed', 'num-workers', 'log-every'):
        parser.add_argument('--' + name, type=int)
    parser.add_argument('--stage2', choices=('graph', 'r3'))
    cli, _ = parser.parse_known_args()
    config = json.loads(Path(cli.config).read_text())
    parser.set_defaults(**config['paths'], **config['train'], **config['validation'])
    args = parser.parse_args()
    args.model = config['model']
    args.canonical_options = config['canonical']
    args.satellite_crop = dict(config['satellite_crop'], tile_size=args.model['tile_size'])
    if args.noise_steps < 0:
        parser.error('--noise-steps must be non-negative')
    if args.stage2 not in ('graph', 'r3'):
        parser.error('stage2 must be graph or r3')
    if args.resume:
        # Unspecified CLI values are restored with the optimizer.
        args.stage2, args.noise_steps = cli.stage2, cli.noise_steps
    if args.stream_windows < 2:
        parser.error('Stage 2 requires at least two windows')
    for overlap in [args.model['overlap'], *args.stream_overlaps]:
        window_step(overlap)
    return args, config


def build_optimizer(model, criterion, args):
    params = [p for module in (model, criterion) for p in module.parameters() if p.requires_grad]
    refiner = model.refiner

    def group(name, lr, *modules):
        parameters = ((m,) if isinstance(m, torch.nn.Parameter) else m.parameters() for m in modules)
        return dict(name=name, lr=lr, params=[p for layer in parameters for p in layer if p.requires_grad])

    satellite = [refiner.satellite_inj, model.satellite_encoder]
    groups = [
        group('geometry_heads', args.geometry_head_lr, model.ray_head, model.depth_head, model.camera_head),
        group('bidirectional_cross', args.qkv_lr, refiner.satellite_cross, refiner.uav_cross, refiner.uav_proj),
        group('satellite', args.satellite_lr, *satellite),
        group('alignment', args.alignment_lr, model.alignment_head, model.scale_head, model.gravity_head),
        group('satellite_height', args.height_lr, model.satellite_height_head),
    ]
    groups.append(group('satellite_global', args.satellite_lr, refiner.satellite_global, refiner.global_gates))
    groups.append(group('matching_head', args.qkv_lr, model.matching_head))
    groups.append(group('confidence', args.alignment_lr, model.confidence))
    optimizer = torch.optim.AdamW([g for g in groups if g['params']], weight_decay=args.weight_decay,
                                  fused=params[0].is_cuda)
    return optimizer, params
