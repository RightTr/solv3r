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
from torch.nn.utils.rnn import pad_sequence

# Main-stage rollout from Solv3R, Appendix A. The tile curriculum warms up the new heads first.
SOLV3R_STAGE = dict(start=0, pre_calls=[16, 40], grad_calls=8, perturb_prob=.15)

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


def satellite_token_mask(sample, features):
    """View-token plus patch validity for a single satellite crop."""
    patch = sample.get('satellite_patch_mask')
    if patch is None:
        patch = torch.ones(features.shape[-2], dtype=torch.bool, device=features.device)
    return torch.cat((torch.ones(1, dtype=torch.bool, device=features.device), patch.bool())).unsqueeze(0)


def alignment_init(sample, device):
    """Keep the crop-frame prior for heading and alignment metrics."""
    value = sample.get('alignment_init')
    return None if value is None else torch.as_tensor(value, device=device, dtype=torch.float32)


def satellite_inputs(model, sample):
    ids = tuple(map(tuple, sample.get('tile_ids', ())))
    sat = model.encode_satellite(sample['satellite'][None], features=sample.get('satellite_features'),
                                 ids=ids, slots=sample.get('tile_slots'), memory=sample.get('tile_memory'))
    if model.satellite_encoder.side:
        return sat, model.satellite_encoder.tile_mask(sat, sample.get('satellite_patch_mask'))
    return sat, satellite_token_mask(sample, sat['features'])


def predict(model, sample, steps=16, *, overlap=0):
    """Run UAV geometry and predict satellite alignment."""
    x0, pos, h, w = uav_inputs(model, sample)
    sat, mask = satellite_inputs(model, sample)
    initial_z = None
    if overlap and sample.get('overlap_offset') is not None:
        # The first overlapping view now has the reference token. Transfer its residual.
        initial_z = x0.clone()
        initial_z[:overlap] += sample['overlap_offset']
    z, geo = model.solve(x0, pos, sat, calls=steps, initial_z=initial_z, satellite_mask=mask,
                         alignment_init=alignment_init(sample, x0.device))
    output = dict(model.decode(z, h, w, pos), geo_state=geo)
    if overlap:
        output['overlap_offset'] = (z[-overlap:] - x0[-overlap:]).detach()
    return output


def _noisy_state(state, sigma, mask=None):
    power = state.detach().float().square()
    if mask is None:
        rms = power.mean().sqrt()
    else:
        rms = ((power * mask[..., None]).sum() / (mask.sum() * state.size(-1))).sqrt()
    return state + torch.randn_like(state) * (sigma * rms).to(state.dtype)


def _reset_indices(count):
    return random.sample(range(count), random.randint(1, count // 2)) if count > 1 else []


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, rdd=None, backprop_mode=None, rollout_stages=None, seed=42,
                 solver_cache_gib=0.):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.rdd = None if backprop_mode == 'full' else rdd
        self.mode = backprop_mode or ('rdd' if self.rdd else 'full')
        self.stages = rollout_stages
        self.solver_cache_gib = solver_cache_gib
        self.seed, self.step = seed, 0
        self.rollout_info = {}

    def _perturb(self, z, x0, sat, base, mask, pre_calls):
        # A reset before any refinement would leave the state unchanged.
        if not pre_calls or random.random() < .5:
            sigma = random.uniform(0., .5)
            self.rollout_info.update(perturbation='noise', noise_sigma=sigma)
            return _noisy_state(z, sigma), _noisy_state(sat, sigma, mask)

        encoder = self.model.satellite_encoder
        views = _reset_indices(len(z))
        count = (base.size(1) - 1) // encoder.tile_length
        fresh = set(_reset_indices(count))
        self.rollout_info.update(perturbation='reset', reset_views=len(views), reset_tiles=len(fresh))
        z = z.clone()
        z[views] = x0[views].to(z.dtype)
        # Re-enter the shared view and retained tiles through the same projection as streaming.
        # The prefix has no graph, but both the projection and static features need gradients.
        kept = [i for i in range(count) if i not in fresh]
        idx = encoder.token_indices(kept, base.device)
        restored = encoder.with_history(base[:, idx], sat[:, idx])
        return z, base.index_copy(1, idx, restored)

    def solve_states(self, x0, pos, tokens, positions, mask, calls):
        pre_calls, grad_calls, prob = 0, calls, 0.
        self.rollout_info = dict(backprop_mode=self.mode, perturbation='none')
        if self.model.training and self.stages:
            stage = next(s for s in reversed(self.stages) if self.step >= s['start'])
            # Match rollout length across DDP ranks while keeping perturbations independent.
            pre_calls = random.Random(self.seed + self.step).randint(*stage['pre_calls'])
            grad_calls, prob = stage['grad_calls'], stage['perturb_prob']
            self.rollout_info.update(stage_start=stage['start'], perturb_prob=prob)
        elif self.model.training and self.rdd is not None:
            grad_calls = self.rdd['grad_calls']
            pre_calls = random.choice(self.rdd['train_calls']) - grad_calls
        self.rollout_info.update(train_solver_calls=pre_calls + grad_calls,
                                 pre_calls=pre_calls, grad_calls=grad_calls)
        z, sat = x0, tokens
        if pre_calls:
            with torch.no_grad():
                z, sat = self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=pre_calls)
            # Do not reuse parameter casts created in no_grad for the differentiable suffix.
            if torch.is_autocast_enabled():
                torch.clear_autocast_cache()
        if prob and random.random() < prob:
            z, sat = self._perturb(z, x0, sat, tokens, mask, pre_calls)
        return self.model.solve_iterations(x0, pos, sat, positions, mask, calls=grad_calls,
                                           initial_z=z, satellite0=tokens, cache_gib=self.solver_cache_gib,
                                           rollout_info=self.rollout_info)

    def _tile_window(self, sample, calls):
        """Use the full window throughout and supervise only the final state."""
        model = self.model
        x0, pos, h, w = uav_inputs(model, sample)
        encoded, mask = satellite_inputs(model, sample)
        if sample.get('all_tiles_valid'):
            mask = None
        tokens, positions = model.satellite_tokens(encoded)
        z, sat = self.solve_states(x0, pos, tokens, positions, mask, calls)
        geo = model.satellite_readout(sat, positions, encoded['grid_size'], mask, sample['alignment_init'])
        # Recheck after DSM readout. Keep the fast path within the normal 8-view pixel budget.
        cache_depth = (self.rollout_info['cached_calls'] > 0 and len(z) * h * w <= 8 * 252 * 448
                       and torch.cuda.memory_allocated(z.device) + 9 * 2**30
                       <= torch.cuda.get_device_properties(z.device).total_memory)
        side = model.satellite_encoder.side
        rows, cols = ((n + side - 1) // side for n in encoded['grid_size'])
        self.rollout_info.update(depth_cached=cache_depth, active_tiles=len(encoded['slots']), mosaic_tiles=rows * cols,
                                 mosaic_hw=list(sample['satellite'].shape[-2:]))
        pred = dict(model.decode(z, h, w, pos, cache_depth=cache_depth), geo_state=geo)
        return pred, self.criterion(pred, sample)

    def forward(self, samples, calls):
        model = self.model
        if model.satellite_encoder.side:
            # A different number of active tiles per window would make global padding quadratic.
            rows = [self._tile_window(sample, calls) for sample in samples]
            if len(rows) == 1:
                return rows[0]
            return rows[-1][0], {k: torch.stack([loss[k] for _, loss in rows]).mean() for k in rows[0][1]}
        x0, pos, h, w = zip(*(uav_inputs(model, sample) for sample in samples))
        tokens, positions, masks = [], [], []
        for sample in samples:
            encoded, mask = satellite_inputs(model, sample)
            token, position = model.satellite_tokens(encoded)
            tokens.append(token[0])
            positions.append(position[0])
            masks.append(mask[0])

        # Padding each crop's validity mask with False also excludes batch padding.
        lengths = [len(token) for token in tokens]
        if len(samples) == 1:
            x0, pos, tokens, positions, mask = (rows[0].unsqueeze(0) for rows in (x0, pos, tokens, positions, masks))
        else:
            x0, pos = torch.stack(x0), torch.stack(pos)
            tokens, positions, mask = (pad_sequence(rows, batch_first=True) for rows in (tokens, positions, masks))
        z, satellite = self.solve_states(x0, pos, tokens, positions, mask, calls)
        inits = [alignment_init(sample, tokens.device) for sample in samples]
        if any(value is None for value in inits):
            raise ValueError('Initialization-correction SAH requires alignment_init for every training sample')
        sizes = [sample['satellite'].shape[-2:] for sample in samples]
        phi = model.alignment_head(satellite, positions, mask, satellite_hw=sizes, alignment_init=torch.stack(inits))
        decoded = model.decode(z.flatten(0, 1), h[0], w[0], pos.flatten(0, 1))
        decoded = {key: value.unflatten(0, z.shape[:2]) for key, value in decoded.items()}
        losses = []
        for i, sample in enumerate(samples):
            n = lengths[i]
            height = model.decode_satellite_height(satellite[i:i + 1, :n], positions[i:i + 1, :n], *sizes[i])[0]
            pred = {key: value[i] for key, value in decoded.items()}
            pred['geo_state'] = dict(phi=phi[i], alignment_init=inits[i], satellite_height=height)
            losses.append(self.criterion(pred, sample))
        if len(losses) == 1:
            return pred, losses[0]
        return pred, {key: torch.stack([row[key] for row in losses]).mean() for key in losses[0]}


class RandomFrameBatchSampler(torch.utils.data.BatchSampler):
    """Sample one frame count per batch while retaining the first reference view."""
    def __init__(self, sampler, batch_size, min_frames, max_frames, seed):
        super().__init__(sampler, batch_size, drop_last=True)
        self.min_frames, self.max_frames = min_frames, max_frames
        self.seed = seed

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.sampler.epoch)
        for batch in super().__iter__():
            count = torch.randint(self.min_frames, self.max_frames + 1, (), generator=generator).item()
            # Persistent workers receive the epoch with the sample, including after resume.
            yield [(index, count, self.sampler.epoch) for index in batch]


def window_batch(samples, *, point_3d=True):
    # Discard evaluation-only data before worker IPC and pinned-memory copies.
    for sample in samples:
        sample.pop('satellite_crop', None)
        if not point_3d:
            sample.pop('satellite_point_height_px', None)
    return samples


def move(sample, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in sample.items()}


def save_state(output, model, criterion, optimizer, scheduler, step, args, rank_rng=None, best_score=None, best=False):
    state = dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 architecture='terra_ortho_height_v2', sah_parameterization='pixel_v1',
                 rank_rng=rank_rng, best_score=best_score,
                 sah_single_initialization=model.alignment_head.initialization)
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)
    if best:
        temporary = output / 'best.pt.tmp'
        shutil.copyfile(path, temporary)
        temporary.replace(output / 'best.pt')


def load_training_state(state, model, criterion, optimizer, scheduler, args):
    if state.get('architecture') != 'terra_ortho_height_v2':
        raise ValueError('Resume requires a Terra3R Ortho Height checkpoint')
    if state.get('sah_parameterization') != 'pixel_v1':
        raise ValueError('Resume checkpoint uses incompatible SAH coordinates')
    if state.get('sah_single_initialization') != model.alignment_head.initialization:
        raise ValueError('Cannot resume across different SAH XY parameterizations. Start from the base checkpoint.')
    old_args = state.get('args', {})
    if old_args.get('canonical_options') != args.canonical_options:
        raise ValueError('Resume requires the same canonical scale settings')
    if old_args.get('rdd') != args.rdd:
        raise ValueError('Resume requires the same RDD settings')
    if model.refiner.tiled and 'refiner.satellite_gates' in state['model']:
        raise ValueError('This checkpoint used Tile Local Attention. Start a new run from the base checkpoint.')
    model.load_state_dict(state['model'], strict=True)
    criterion.load_state_dict(state['criterion'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])


def configure_trainable(model):
    """Freeze the encoder/solver; train satellite modules and geometry heads."""
    model.requires_grad_(False)
    for module in (model.satellite_encoder.output_projection, model.satellite_encoder.view_token,
                   model.refiner, model.alignment_head, model.satellite_height_head,
                   model.ray_head, model.depth_head, model.camera_head):
        module.requires_grad_(True)
    if model.satellite_encoder.side:
        model.satellite_encoder.history_proj.requires_grad_(True)


def make_args(default_config=None):
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=default_config or str(Path(__file__).parent / 'config' / 'tiles.json'))
    seed, _ = seed_parser.parse_known_args()
    config = json.loads(Path(seed.config).read_text())
    defaults = {**config['paths'], **config['train'], **config['validation']}
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    for name in ('split', 'checkpoint', 'output', 'resume'):
        parser.add_argument('--' + name)
    for name in ('steps', 'batch-size', 'solver-calls', 'frames', 'min-frames', 'stride', 'warmup',
                 'validate-every', 'seed', 'crop-max-side', 'val-stride', 'val-max-windows',
                 'num-workers', 'log-every', 'crop-jitter-patches'):
        parser.add_argument('--' + name, type=int)
    for name in ('satellite-lr', 'qkv-lr', 'alignment-lr', 'height-lr', 'geometry-head-lr', 'weight-decay', 'grad-clip'):
        parser.add_argument('--' + name, type=float)
    parser.add_argument('--image-size', type=int, nargs=2)
    parser.add_argument('--solver-cache-gib', type=float, default=0.,
                        help='Soft per-GPU budget for retaining solver activations. Use 0 for full checkpointing.')
    parser.add_argument('--tile-angle-deg', type=float, help='Fixed map grid angle for tiled training')
    parser.add_argument('--satellite-resize-range', type=float, nargs=2, default=(1., 1.))
    default_mode = 'curriculum' if defaults.get('rollout_stages') else 'rdd' if config.get('rdd') else 'full'
    parser.add_argument('--backprop-mode', choices=('full', 'rdd', 'curriculum', 'solv3r'), default=default_mode,
                        help='Tiled training uses the configured curriculum or the Solv3R main-stage rollout.')
    parser.set_defaults(height_lr=1e-4, geometry_head_lr=3e-6, num_workers=0, log_every=25, crop_jitter_patches=0)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    args.canonical_options = config.get('canonical', {})
    args.frame_sampling = config.get('frame_sampling')
    args.satellite_crop = config.get('satellite_crop', {})
    args.model = config.setdefault('model', {})
    if args.model.get('tile_size'):
        args.satellite_crop['tile_size'] = args.model['tile_size']
        if args.tile_angle_deg is not None:
            args.satellite_crop['tile_angle_deg'] = args.tile_angle_deg
    if args.backprop_mode in ('curriculum', 'solv3r') and not args.model.get('tile_size'):
        parser.error('The joint UAV and satellite rollout requires tiled inputs')
    if args.backprop_mode == 'solv3r':
        args.rollout_stages = [SOLV3R_STAGE]
    elif args.backprop_mode == 'curriculum':
        if not defaults.get('rollout_stages'):
            parser.error('The curriculum requires train.rollout_stages')
    else:
        args.rollout_stages = None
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
    if not refiner.tiled:
        satellite.insert(1, refiner.satellite_gates)
    groups = [
        group('geometry_heads', args.geometry_head_lr, model.ray_head, model.depth_head, model.camera_head),
        group('bidirectional_cross', args.qkv_lr, refiner.satellite_cross, refiner.uav_cross, refiner.uav_proj),
        group('satellite', args.satellite_lr, *satellite),
        group('alignment', args.alignment_lr, model.alignment_head),
        group('satellite_height', args.height_lr, model.satellite_height_head),
    ]
    if refiner.tiled:
        groups.append(group('satellite_global', args.satellite_lr, refiner.satellite_global, refiner.global_gates))
    else:
        groups.insert(1, group('satellite_frame', args.satellite_lr, refiner.satellite_frame))
    optimizer = torch.optim.AdamW([g for g in groups if g['params']], weight_decay=args.weight_decay,
                                  fused=params[0].is_cuda)
    return optimizer, params
