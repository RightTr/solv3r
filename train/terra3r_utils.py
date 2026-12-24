"""Shared Terra3R training, input and checkpoint helpers."""
from __future__ import annotations

import argparse
import inspect
import json
import random
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

from terra3r.network import Terra3RNetwork
from terra3r.network.cameras import canonicalize_geometry, pose_enc_to_extri_intri
from terra3r.network.layers import ActivationCache
from terra3r.streaming import DEFAULT_OVERLAP, WINDOW_SIZE, window_features, window_step
from terra3r.pose_graph import (CONF_KEYS, chunk_rotation, confidence_nll, graph_loss, observe,
                               observation_conf)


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


def checkpoint_model_config(config):
    """Accept retired disabled flags, reject unsupported active model options."""
    options = inspect.signature(Terra3RNetwork).parameters
    config = dict(config)
    config.pop('sah_iterations', None)
    for key in config.keys() - options.keys():
        if config[key] is not False:
            raise ValueError(f'Unsupported checkpoint model option: {key}')
        del config[key]
    # Older chunk checkpoints always used two shared frames.
    config.setdefault('overlap', 2)
    return config


def load_base(model, path):
    if Path(path).suffix == '.pt':
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('sah_parameterization') != 'pixel_v1':
            raise ValueError('Expected a Terra3R pixel_v1 checkpoint')
        state = saved['model']
        # Legacy XY confidence heads predict different quantities. Reuse all other weights.
        checkpoint_model_config(saved.get('args', {}).get('model', {}))
        if (model.confidence is None or
                any(k.startswith(('confidence.uav.', 'confidence.satellite.')) for k in state)):
            state = {k: v for k, v in state.items() if not k.startswith('confidence.')}
        if model.confidence is not None and not any(k.startswith('confidence.') for k in state):
            state.update(model.confidence.state_dict(prefix='confidence.'))
        model.load_state_dict(state, strict=True)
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


def decode_supervised(model, sample, uav, encoded, mask, coords, z, sat, *, cache_depth=False):
    """Decode the same alignment and optional matching descriptors for both losses and validation."""
    x0, pos, h, w = uav
    pred = model.decode_aligned(z, pos, sat, coords, encoded, mask,
                                sample.get('alignment_init'), (h, w), cache_depth=cache_depth,
                                detach_confidence_inputs='stream' not in sample)
    if model.matching_head is not None:
        pred['geo_state']['matching'] = model.decode_matching(z, sat, x0, encoded, coords)
    return pred


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, args):
        super().__init__()
        self.model, self.criterion, self.args = model, criterion, args
        self.rollout_info = {}
        self.target_gib = args.gpu_target_gib
        self.cache_gib = args.solver_cache_gib
        self.margin_gib = 0.

    def adjust_cache(self, peak_bytes):
        """Back off after peak overshoots and recover up to 1 GiB per interval."""
        if self.target_gib and self.cache_gib is None:
            excess = peak_bytes / 2**30 - (self.target_gib - 1)
            self.margin_gib = min(self.target_gib, max(0., self.margin_gib + max(-1., excess)))

    def forward(self, sample):
        model = self.model
        calls = self.args.solver_calls
        self.rollout_info = {}
        uav = uav_inputs(model, sample)
        x0, pos, h, w = uav
        encoded, mask = satellite_inputs(model, sample)
        stream = sample.get('stream')
        if stream is None and sample.get('all_tiles_valid'):
            mask = None
        base, coords = model.satellite_tokens(encoded)

        sat = model.satellite_encoder.restore(encoded, base)
        z = warm_start(x0, stream.offset if stream else None)
        if stream is not None:
            self.rollout_info.update(stream_window=stream.index, stream_overlap=stream.overlap,
                                     inherited_tiles=sum(k in stream.memory.hidden for k in encoded['ids']))
        cache = None
        if model.training and torch.is_grad_enabled():
            state_bytes = (x0.numel() + base.numel()) * 4
            target = self.target_gib - self.margin_gib if self.target_gib else None
            cache = ActivationCache(x0.device, state_bytes, calls, self.cache_gib, target)

        z, sat = model.solve_iterations(x0, pos, sat, coords, mask, calls=calls,
                                        initial_z=z, satellite0=base, cache=cache)
        keep_depth = stream is None and cache is not None and cache.keep_depth(len(z) * h * w)
        pred = decode_supervised(model, sample, uav, encoded, mask, coords, z, sat, cache_depth=keep_depth)
        canonical = canonicalize_geometry(pred['world_points'], pred['pose_enc'], **self.args.canonical_options)
        losses = self.criterion(pred, sample, canonical=canonical)
        gt_scale = losses['geo_gt_scale_m']
        side = model.satellite_encoder.side
        if cache is not None:
            rows, cols = ((n + side - 1) // side for n in encoded['grid_size'])
            self.rollout_info.update(solver_cache_gib=round(cache.budget / 2**30, 3), cached_calls=cache.cached,
                                     attention_cache_calls=cache.attention_calls,
                                     checkpointed_calls=calls - cache.cached,
                                     depth_cached=keep_depth, active_tiles=len(encoded['slots']),
                                     mosaic_tiles=rows * cols, mosaic_hw=list(sample['satellite'].shape[-2:]))
        if model.confidence is not None:
            # Both stages calibrate raw observations in metres, before any graph update.
            state = pred['geo_state']
            phi = state['phi']
            gsd = sample['satellite_gsd'].float()
            delta = (phi[6:8] - sample['satellite_camera_pixels'][:1]) * gsd
            with torch.autocast(device_type=z.device.type, enabled=False):
                rotation = chunk_rotation(phi, sample['satellite_axes_xy'].float().T)
                pose = pose_enc_to_extri_intri(pred['pose_enc'][:1].float())[0]
                error = rotation @ pose[:, :3, :3] @ sample['absolute_poses'][:1, :3, :3].float().mT
                nll = confidence_nll(observation_conf(state), delta, phi[5:6] + gsd.log(), gt_scale, error)
            losses.update({k: state[k].detach() for k in CONF_KEYS})
            losses['confidence_nll'] = nll
            losses['total'] = losses['total'] + self.args.confidence_weight * nll

        if stream is not None:
            model.satellite_encoder.remember(encoded, sat.detach(), mask)
            graph = stream.graph
            with torch.set_grad_enabled(graph is not None and torch.is_grad_enabled()), torch.autocast(device_type=z.device.type, enabled=False):
                current = observe(pred, sample['satellite_crop'], canonical, graph=graph is not None)
                if graph is not None:
                    _, current = graph.push(current)
                    losses.update(graph_loss(current, sample['absolute_poses'].double(), gt_scale.double(),
                                             sample['clip_origin_z'].double()))
                    for key in ('graph_translation', 'graph_step', 'graph_rotation', 'graph_scale'):
                        losses['total'] = losses['total'] + getattr(self.args, key + '_weight') * losses[key]
            stream.advance(current, canonical, z, x0, self.rollout_info)
            return {}, losses
        return pred, losses


class RandomFrameBatchSampler(torch.utils.data.BatchSampler):
    """Sample one frame count per batch while retaining the first reference view."""
    def __init__(self, sampler, min_frames, max_frames, seed):
        super().__init__(sampler, 1, drop_last=True)
        self.min_frames, self.max_frames = min_frames, max_frames
        self.seed = seed
        self.skip_batches = 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.sampler.epoch)
        for i, batch in enumerate(super().__iter__()):
            count = torch.randint(self.min_frames, self.max_frames + 1, (), generator=generator).item()
            if i < self.skip_batches:
                continue
            # Persistent workers receive the epoch with the sample, including after resume.
            yield [(index, count, self.sampler.epoch) for index in batch]


def window_batch(samples):
    # Discard evaluation-only data before worker IPC and pinned-memory copies.
    sample, = samples
    sample.pop('satellite_crop', None)
    return sample


def move(sample, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in sample.items()}


def save_state(output, model, criterion, optimizer, scheduler, step, args, rank_rng=None, best_score=None, best=False):
    state = dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 architecture='terra_ortho_height_v2', sah_parameterization='pixel_v1',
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
    checkpoint_model_config(old['model'])
    if state['sah_parameterization'] != 'pixel_v1' or old['canonical_options'] != args.canonical_options:
        raise ValueError('Coordinate conventions changed. Initialize with --checkpoint instead of --resume.')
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
        if module is not None:
            module.requires_grad_(True)


def load_config(path):
    """Presets override individual keys inside the shared configuration sections."""
    path = Path(path)
    config = json.loads(path.read_text())
    if 'base' not in config:
        return config
    base = json.loads((path.parent / config.pop('base')).read_text())
    for section, overrides in config.items():
        base[section].update(overrides)
    return base


def make_args():
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=str(Path(__file__).parent / 'config' / 'tiles.json'))
    seed, _ = seed_parser.parse_known_args()
    config = load_config(seed.config)
    defaults = {**config['paths'], **config['train'], **config['validation']}
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    for name in ('split', 'checkpoint', 'output', 'resume'):
        parser.add_argument('--' + name)
    for name in ('steps', 'solver-calls', 'min-frames', 'stride', 'warmup',
                 'validate-every', 'seed', 'crop-max-side', 'val-stride', 'val-max-windows',
                 'num-workers', 'log-every'):
        parser.add_argument('--' + name, type=int)
    for name in ('satellite-lr', 'qkv-lr', 'alignment-lr', 'height-lr', 'geometry-head-lr', 'weight-decay', 'grad-clip'):
        parser.add_argument('--' + name, type=float)
    parser.add_argument('--image-size', type=int, nargs=2)
    parser.add_argument('--tile-balance-window', type=int, default=1,
                        help='Number of local DDP batches to pair by active tile count. Use 1 to disable.')
    parser.add_argument('--solver-cache-gib', type=float,
                        help='Override automatic solver cache sizing. Use 0 for full checkpointing.')
    parser.add_argument('--tile-angle-deg', type=float, help='Fixed map grid angle for tiled training')
    parser.add_argument('--noise-steps', type=int, default=0)
    parser.set_defaults(frames=WINDOW_SIZE, min_frames=WINDOW_SIZE, height_lr=1e-4, geometry_head_lr=3e-6,
                        stop_at=None, lr_factor=1., eval_solver_calls=[])
    parser.set_defaults(graph_translation_weight=.1, graph_step_weight=1.,
                        graph_rotation_weight=1., graph_scale_weight=1., confidence_weight=.01)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    args.model = config['model']
    args.model.setdefault('overlap', DEFAULT_OVERLAP)
    args.stream_overlaps = getattr(args, 'stream_overlaps', [args.model['overlap']])
    if not isinstance(args.stream_overlaps, list) or not args.stream_overlaps:
        parser.error('train.stream_overlaps must be a nonempty list')
    try:
        for overlap in [args.model['overlap'], *args.stream_overlaps]:
            window_step(overlap)
    except ValueError as exc:
        parser.error(str(exc))
    args.model.setdefault('pose_graph', False)
    args.canonical_options = config['canonical']
    args.satellite_crop = dict(config['satellite_crop'], tile_size=args.model['tile_size'])
    if args.tile_angle_deg is not None:
        args.satellite_crop['tile_angle_deg'] = args.tile_angle_deg
    if not 2 <= args.min_frames <= WINDOW_SIZE or args.noise_steps < 0 or args.stream_windows < 1:
        parser.error('Expected 2–8 frames, nonnegative noise steps and at least one window')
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
    if model.matching_head is not None:
        groups.append(group('matching_head', args.qkv_lr, model.matching_head))
    if model.confidence is not None:
        groups.append(group('confidence', args.alignment_lr, model.confidence))
    optimizer = torch.optim.AdamW([g for g in groups if g['params']], weight_decay=args.weight_decay,
                                  fused=params[0].is_cuda)
    return optimizer, params
