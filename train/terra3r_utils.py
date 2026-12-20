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
    output = {**model.decode(z, h, w, pos), 'geo_state': geo}
    if overlap:
        output['overlap_offset'] = (z[-overlap:] - x0[-overlap:]).detach()
    return output


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, rdd=None, backprop_mode=None, joint_mask_prob=0.5):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.rdd = None if backprop_mode == 'full' else rdd
        self.joint_mask_prob = joint_mask_prob
        self.rollout_info = {}

    def solve_states(self, x0, pos, tokens, positions, mask, calls):
        total = grad_calls = calls
        if self.rdd is not None:
            total, grad_calls = random.choice(self.rdd['train_calls']), self.rdd['grad_calls']
        pre_calls = total - grad_calls
        self.rollout_info = dict(backprop_mode='full' if self.rdd is None else 'rdd',
                                 train_solver_calls=total, pre_calls=pre_calls, grad_calls=grad_calls)
        z, satellite = None, tokens
        if pre_calls:
            with torch.no_grad():
                z, satellite = self.model.solve_iterations(x0, pos, satellite, positions, mask, calls=pre_calls,
                                                            initial_z=z, satellite0=tokens)
            z, satellite = z.detach(), satellite.detach()
        return self.model.solve_iterations(x0, pos, satellite, positions, mask, calls=grad_calls,
                                           initial_z=z, satellite0=tokens)

    def _tile_window(self, sample, calls):
        """Use a partial UAV/map view to initialize the full chunk, keeping the first camera fixed."""
        model = self.model
        x0, pos, h, w = uav_inputs(model, sample)
        encoded, mask = satellite_inputs(model, sample)
        base, positions = model.satellite_tokens(encoded)
        prefix = len(x0) // 2
        tiles = sample.get('prefix_tiles', ())
        warmup = 0
        z, sat = None, base
        if model.training and tiles and prefix >= 2 and calls >= 2 and random.random() < self.joint_mask_prob:
            warmup = calls // 2
            # Keep the original mosaic coordinates, even when active tiles are non-contiguous.
            indices = torch.arange(base.size(1), device=base.device).view(len(encoded['slots']), -1)
            visible = indices[tiles].flatten()
            with torch.no_grad():
                uav, history = model.solve_iterations(x0[:prefix], pos[:prefix], base[:, visible],
                                                       positions[:, visible], mask[:, visible], calls=warmup)
            # Rebuild autocast weights with gradients for the supervised phase.
            torch.clear_autocast_cache()
            overlap = slice(prefix - 2, prefix)
            z = x0.clone()
            z[overlap] += uav[-2:] - x0[overlap]
            sat = base.clone()
            sat[:, visible] = model.satellite_encoder.with_history(base[:, visible], history)
        self.rollout_info = dict(backprop_mode='full', train_solver_calls=calls, pre_calls=warmup,
                                 grad_calls=calls - warmup, active_tiles=len(encoded['slots']),
                                 history_tiles=len(tiles) if warmup else 0, history_frames=prefix if warmup else 0)
        calls -= warmup
        z, sat = model.solve_iterations(x0, pos, sat, positions, mask, calls=calls, initial_z=z, satellite0=base)
        geo = model.satellite_readout(sat, positions, encoded['grid_size'], mask, sample['alignment_init'])
        pred = dict(model.decode(z, h, w, pos), geo_state=geo)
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
    parser.add_argument('--joint-mask-prob', type=float, default=0.5)
    parser.add_argument('--tile-angle-deg', type=float, help='Fixed map grid angle for tiled training')
    parser.add_argument('--satellite-resize-range', type=float, nargs=2, default=(1., 1.))
    parser.add_argument('--backprop-mode', choices=('full', 'rdd'), default='rdd' if config.get('rdd') else 'full',
                        help='full: backpropagate through every solver call; rdd: use truncated RDD')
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
        if args.backprop_mode == 'rdd':
            parser.error('Use full backpropagation to train the tile history projection')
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
