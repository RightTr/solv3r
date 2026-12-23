"""Shared Terra3R training, input and checkpoint helpers."""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

from torch.utils.checkpoint import checkpoint

from terra3r.network.cameras import canonicalize_geometry
from terra3r.network.layers import ActivationCache
from terra3r.pose_graph import PRECISIONS, confidence_nll, graph_loss, observe

# Parameter names in the released checkpoint (DVLT-style) -> names in Solv3R. The rules are mutually exclusive.
_CHECKPOINT_KEYS = [
    (r"base\.patch_embed_encoder\.mask_token", None),       # DINOv2's masked-training token, unused at inference
    (r"base\.patch_embed_encoder\.(?!mask_token$)", "net.encoder."),
    (r"base\.camera_token", "net.camera_token"),
    (r"base\.register_token", "net.register_token"),
    (r"base\.ray_decoder\.", "net.ray_head."),
    (r"base\.depth_decoder\.", "net.depth_head."),
    (r"base\.camera_head\.", "net.camera_head."),
    (r"block\.", "net.block."),
    (r"(g_frame|g_global|inj\.weight|inj\.bias|target_rms)$", r"net.block.\1"),
]


def remap_checkpoint(state_dict):
    """Released checkpoint -> Solv3R state dict. Every key must match exactly one rule (a rule mapping to None drops
    the key), and every rule must be used."""
    out, used = {}, set()
    for key, value in state_dict.items():
        hits = [i for i, (pat, _) in enumerate(_CHECKPOINT_KEYS) if re.match(pat, key)]
        if len(hits) != 1:
            raise KeyError(f"checkpoint key {key} matches {len(hits)} remapping rules")
        pat, repl = _CHECKPOINT_KEYS[hits[0]]
        used.add(hits[0])
        if repl is not None:
            out[re.sub("^" + pat, repl, key)] = value
    if len(used) != len(_CHECKPOINT_KEYS):
        raise KeyError(f"unused remapping rules: {[_CHECKPOINT_KEYS[i][0] for i in sorted(set(range(len(_CHECKPOINT_KEYS))) - used)]}")
    return out


def keep_frozen_eval(model):
    # Keep the frozen DINO encoders in evaluation mode.
    model.encoder.eval()
    model.satellite_encoder.backbone.eval()


def load_base(model, path):
    if Path(path).suffix == '.pt':
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('sah_parameterization') != 'pixel_v1':
            raise ValueError('Expected a Terra3R pixel_v1 checkpoint')
        state = saved['model']
        # Legacy XY confidence heads predict different quantities. Reuse all other weights.
        if any(k.startswith(('confidence.uav.', 'confidence.satellite.')) for k in state):
            state = {k: v for k, v in state.items() if not k.startswith('confidence.')}
        if model.confidence is not None and not any(k.startswith('confidence.') for k in state):
            state.update(model.confidence.state_dict(prefix='confidence.'))
        model.load_state_dict(state, strict=True)
        return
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
    model.alignment_head.initialize_from(model.block.frame_attn, model.block.g_frame)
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
    return x0, pos, h, w


def satellite_inputs(model, sample):
    ids = tuple(map(tuple, sample.get('tile_ids', ())))
    sat = model.encode_satellite(sample['satellite'][None], features=sample.get('satellite_features'),
                                 context=sample.get('satellite_context'), ids=ids, slots=sample.get('tile_slots'), memory=sample.get('tile_memory'))
    return sat, model.satellite_encoder.tile_mask(sat, sample.get('satellite_patch_mask'))


def predict(model, sample, steps=16, *, overlap=0):
    """Run UAV geometry and predict satellite alignment."""
    x0, pos, h, w = uav_inputs(model, sample)
    sat, mask = satellite_inputs(model, sample)
    initial_z = None
    if overlap and sample.get('overlap_offset') is not None:
        # The first overlapping view now has the reference token. Transfer its residual.
        initial_z = x0.clone()
        initial_z[:overlap] += sample['overlap_offset']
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


def _mean_losses(rows):
    return {key: torch.stack([row[key] for row in rows]).mean() for key in rows[0]}


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, args):
        super().__init__()
        self.model, self.criterion, self.args = model, criterion, args
        self.rollout_info = {}
        self.target_gib = getattr(args, 'gpu_target_gib', None)
        self.cache_gib = args.solver_cache_gib
        self.margin_gib = 0.

    def adjust_cache(self, peak_bytes):
        """Back off after peak overshoots and recover up to 1 GiB per interval."""
        if self.target_gib and self.cache_gib is None:
            excess = peak_bytes / 2**30 - (self.target_gib - 1)
            self.margin_gib = min(self.target_gib, max(0., self.margin_gib + max(-1., excess)))

    def _window(self, sample, pre, grad):
        model = self.model
        uav = uav_inputs(model, sample)
        x0, pos, h, w = uav
        encoded, mask = satellite_inputs(model, sample)
        stream = sample.get('stream')
        if stream is None and sample.get('all_tiles_valid'):
            mask = None
        base, coords = model.satellite_tokens(encoded)

        z, sat = x0, base
        if stream is not None:
            sat = model.satellite_encoder.restore(encoded, base)
            if stream.offset is not None:
                z = x0.clone()
                z[:2] += stream.offset
            self.rollout_info.update(stream_window=stream.index,
                                     inherited_tiles=sum(k in stream.memory.hidden for k in encoded['ids']))
        if pre:
            with torch.no_grad():
                z, sat = model.solve_iterations(x0, pos, base, coords, mask, calls=pre)
            # Parameter casts from no_grad must not leak into the differentiable suffix.
            if torch.is_autocast_enabled():
                torch.clear_autocast_cache()
        cache = None
        if model.training and torch.is_grad_enabled():
            state_bytes = (x0.numel() + base.numel()) * 4
            target = self.target_gib - self.margin_gib if self.target_gib else None
            budget = self.cache_gib
            if stream is not None and not getattr(self.args, 'stream_step_per_window', False) and budget:
                # Cap retained activations across the entire clip, including earlier windows.
                budget = max(0., self.clip_limit - torch.cuda.memory_allocated(x0.device) / 2**30)
            cache = ActivationCache(x0.device, state_bytes, grad, budget, target)

        def solve(initial, satellite):
            # Recompute only tensor operations. Advance history and crops once, outside checkpoint.
            latent, tiles = model.solve_iterations(x0, pos, satellite, coords, mask, calls=grad,
                                                   initial_z=initial, satellite0=base, cache=cache)
            keep = stream is None and cache is not None and cache.keep_depth(len(latent) * h * w)
            pred = decode_supervised(model, sample, uav, encoded, mask, coords, latent, tiles, cache_depth=keep)
            return latent, tiles, pred, self.criterion(pred, sample), keep

        if stream is not None and not getattr(self.args, 'stream_step_per_window', False) and not (cache and cache.budget):
            z, sat, pred, losses, keep_depth = checkpoint(solve, z, sat, use_reentrant=False)
        else:
            z, sat, pred, losses, keep_depth = solve(z, sat)
        side = model.satellite_encoder.side
        if cache is not None:
            rows, cols = ((n + side - 1) // side for n in encoded['grid_size'])
            self.rollout_info.update(solver_cache_gib=round(cache.budget / 2**30, 3), cached_calls=cache.cached,
                                     attention_cache_calls=cache.attention_calls,
                                     checkpointed_calls=grad - cache.cached,
                                     depth_cached=keep_depth, active_tiles=len(encoded['slots']),
                                     mosaic_tiles=rows * cols, mosaic_hw=list(sample['satellite'].shape[-2:]))
        if stream is not None:
            model.satellite_encoder.remember(encoded, sat, mask)
            with torch.autocast(device_type=z.device.type, enabled=False):
                canonical = canonicalize_geometry(pred['world_points'], pred['pose_enc'], **self.args.canonical_options)
                raw = observe(pred, sample['satellite_crop'], canonical)
                previous, current = stream.graph.push(raw)
            stream.advance(current, canonical, z, x0, self.rollout_info)
            return (raw, previous, current), losses
        if model.confidence is not None:
            # The first canonical camera is at the origin. Its map position is SAH's final XY.
            state = pred['geo_state']
            phi, gsd = state['phi'].float(), sample['satellite_gsd'].float()
            delta = (phi[6:8] - sample['satellite_camera_pixels'][0]) * gsd
            from terra3r.network.sah import satellite_axes
            from terra3r.network.cameras import pose_enc_to_extri_intri
            precision = torch.stack([state[k] for k in PRECISIONS])
            with torch.autocast(device_type=phi.device.type, enabled=False):
                _, up, x, y = satellite_axes(phi)
                horizontal = sample['satellite_axes_xy'].float().T @ torch.stack((x, y))
                pose = pose_enc_to_extri_intri(pred['pose_enc'][:1].float())[0]
                rotation = torch.cat((horizontal, up[None])) @ pose[0, :3, :3]
                error = rotation @ sample['absolute_poses'][0, :3, :3].float().T
                nll = confidence_nll(precision, delta, phi[5] + gsd.log(), losses['geo_gt_scale_m'], error)
            losses.update({k: state[k].detach() for k in PRECISIONS})
            losses['confidence_nll'] = nll
            losses['total'] = losses['total'] + self.args.confidence_weight * nll
        return pred, losses

    def _graph_clip(self, batch, schedule):
        args, stream = self.args, batch['stream']
        device = next(self.model.parameters()).device
        observations, rows = [], []
        self.clip_limit = torch.cuda.memory_allocated(device) / 2**30 + (self.cache_gib or 0.)
        retained = 0
        windows = [batch['window']] if 'window' in batch else stream.windows(batch['clip'])
        for sample in windows:
            sample = move(sample, device)
            (raw, previous, current), row = self._window(sample, *schedule)
            retained += self.rollout_info.get('cached_calls', 0)
            rows.append(row)
            if previous is not None and observations:
                observations[-1][1] = previous
            scale = row['geo_gt_scale_m']
            observations.append([raw, current, sample['absolute_poses'].double(), scale.double()])
        self.rollout_info['clip_windows'] = len(rows)
        self.rollout_info['clip_cached_calls'] = retained
        losses = _mean_losses(rows)
        with torch.autocast(device_type=device.type, enabled=False):
            losses.update(graph_loss(observations))
            losses.update(dict(zip(PRECISIONS, raw.precision.detach().unbind())))
            losses['total'] = (losses['total'] + args.graph_xy_weight * losses['graph_xy']
                               + args.graph_step_weight * losses['graph_step']
                               + args.graph_rotation_weight * losses['graph_rotation']
                               + args.graph_scale_weight * losses['graph_scale']
                               + args.confidence_weight * losses['confidence_nll'])
        return {}, losses

    def forward(self, samples, step):
        args = self.args
        pre, grad = 0, args.solver_calls
        if self.model.training and args.backprop_mode == 'rdd':
            grad = args.rdd['grad_calls']
            pre = random.choice(args.rdd['train_calls']) - grad
        schedule = pre, grad
        self.rollout_info = dict(backprop_mode=args.backprop_mode, train_solver_calls=pre + grad,
                                 pre_calls=pre, grad_calls=grad)
        if 'clip' in samples[0]:
            return self._graph_clip(samples[0], schedule)
        if len(samples) == 1:
            return self._window(samples[0], *schedule)
        # Keep windows independent so smaller maps never pay for padding to the largest one.
        schedule_info = self.rollout_info
        losses = []
        for sample in samples:
            self.rollout_info = schedule_info.copy()
            pred, loss = self._window(sample, *schedule)
            losses.append(loss)
        return pred, _mean_losses(losses)


class RandomFrameBatchSampler(torch.utils.data.BatchSampler):
    """Sample one frame count per batch while retaining the first reference view."""
    def __init__(self, sampler, batch_size, min_frames, max_frames, seed):
        super().__init__(sampler, batch_size, drop_last=True)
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
    for sample in samples:
        sample.pop('satellite_crop', None)
    return samples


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
    if state.get('architecture') != 'terra_ortho_height_v2':
        raise ValueError('Resume requires a Terra3R Ortho Height checkpoint')
    if state.get('sah_parameterization') != 'pixel_v1':
        raise ValueError('Resume checkpoint uses incompatible SAH coordinates')
    old_args = state.get('args', {})
    if old_args.get('canonical_options') != args.canonical_options:
        raise ValueError('Resume requires the same canonical scale settings')
    if old_args.get('rdd') != args.rdd:
        raise ValueError('Resume requires the same RDD settings')
    if model.confidence is not None and not any(k.startswith('confidence.') for k in state['model']):
        groups = state['optimizer']['param_groups']
        current = optimizer.state_dict()['param_groups']
        signature = lambda gs: [(g['name'], len(g['params'])) for g in gs]
        if current[-1]['name'] != 'confidence' or signature(groups) != signature(current[:-1]):
            raise ValueError('Expected only the new Pose Graph confidence parameter group')
        state['model'].update(model.confidence.state_dict(prefix='confidence.'))
        groups.append(current[-1])
        schedule = state['scheduler']
        schedule['base_lrs'].append(current[-1]['initial_lr'])
        schedule['_last_lr'].append(current[-1]['lr'])
        schedule['lr_lambdas'].append(None)
        print('Restoring Stream5 with a newly initialized Pose Graph confidence head', flush=True)
    model.load_state_dict(state['model'], strict=True)
    criterion.load_state_dict(state['criterion'], strict=True)
    # Expand Adam moments for the two new output rows, leaving step counters intact.
    if model.confidence is not None:
        for saved, live in zip(state['optimizer']['param_groups'], optimizer.param_groups):
            for key, param in zip(saved['params'], live['params']):
                if not any(param is p for p in model.confidence.head[-1].parameters()):
                    continue
                moments = state['optimizer']['state'].get(key, {})
                for name, value in moments.items():
                    if torch.is_tensor(value) and value.shape == param[:2].shape:
                        moments[name] = torch.cat((value, torch.zeros_like(value)))
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    rng = state['rank_rng'][rank]
    torch.set_rng_state(rng['torch'])
    random.setstate(rng['python'])
    torch.cuda.set_rng_state(rng['cuda'])
    return int(state['step']), state.get('best_score', float('inf'))


def initialize_model_weights(path, model):
    """Load model weights from a training checkpoint without restoring optimizer state."""
    state = torch.load(path, map_location='cpu', weights_only=False)
    weights = state.get('model', state) if isinstance(state, dict) else state
    if not isinstance(weights, dict):
        raise ValueError(f'No model state found in initialization checkpoint: {path}')
    current = model.state_dict()
    compatible = {name: value for name, value in weights.items()
                  if name in current and torch.is_tensor(value) and current[name].shape == value.shape}
    if not compatible:
        raise ValueError(f'No compatible model weights found in initialization checkpoint: {path}')
    result = model.load_state_dict(compatible, strict=False)
    return dict(loaded=len(compatible), missing=result.missing_keys, unexpected=result.unexpected_keys,
                skipped=[name for name in weights if name not in compatible])


def configure_trainable(model):
    """Freeze the encoder/solver; train satellite modules and geometry heads."""
    model.requires_grad_(False)
    if model.confidence is not None:
        model.confidence.requires_grad_(True)
    for module in (model.satellite_encoder.output_projection, model.satellite_encoder.view_token,
                   model.refiner, model.alignment_head, model.scale_head, model.gravity_head, model.satellite_height_head,
                   model.ray_head, model.depth_head, model.camera_head):
        module.requires_grad_(True)
    if model.matching_head is not None:
        model.matching_head.requires_grad_(True)
    model.satellite_encoder.history_proj.requires_grad_(True)


def make_args(default_config=None):
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=default_config or str(Path(__file__).parent / 'config' / 'tiles.json'))
    seed, _ = seed_parser.parse_known_args()
    config = json.loads(Path(seed.config).read_text())
    defaults = {**config['paths'], **config['train'], **config['validation']}
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    for name in ('split', 'checkpoint', 'output', 'resume', 'init_training_checkpoint'):
        parser.add_argument('--' + name)
    for name in ('steps', 'batch-size', 'solver-calls', 'frames', 'min-frames', 'stride', 'warmup',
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
    parser.add_argument('--backprop-mode', choices=('full', 'rdd'), default='rdd' if config.get('rdd') else 'full')
    parser.add_argument('--noise-steps', type=int, default=0)
    parser.set_defaults(height_lr=1e-4, geometry_head_lr=3e-6, num_workers=0, log_every=25)
    parser.set_defaults(graph_xy_weight=.1, graph_step_weight=1.,
                        graph_rotation_weight=1., graph_scale_weight=1., confidence_weight=.01)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    args.canonical_options = config.get('canonical', {})
    args.satellite_crop = config.get('satellite_crop', {})
    args.model = config.setdefault('model', {})
    args.satellite_crop['tile_size'] = args.model.setdefault('tile_size', 252)
    if args.tile_angle_deg is not None:
        args.satellite_crop['tile_angle_deg'] = args.tile_angle_deg
    if args.noise_steps < 0:
        parser.error('noise_steps cannot be negative')
    if args.model.get('pose_graph'):
        if getattr(args, 'stream_windows', 0) < 2 or args.frames != 8 or args.batch_size != 1:
            parser.error('Sim(3) training requires at least two 8-frame windows and batch size one')
        if args.backprop_mode != 'full':
            parser.error('Both Sim(3) training stages require full backpropagation')
    elif args.noise_steps or getattr(args, 'stream_windows', 0):
        parser.error('Streaming training requires model.pose_graph')
    args.rdd = config.get('rdd')
    if args.backprop_mode == 'rdd' and args.rdd is None:
        parser.error('--backprop-mode rdd requires an rdd configuration')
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
