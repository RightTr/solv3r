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
    model.alignment_head.initialize_from(model.refiner.satellite_frame, model.refiner.satellite_gates)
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


def satellite_features(model, sample):
    features = sample.get('satellite_features')
    if features is None:
        with torch.no_grad():
            encoder = model.satellite_encoder
            features = encoder.backbone((sample['satellite'][None] - encoder._mean) / encoder._std)
    return features


def satellite_token_mask(sample, features):
    """View-token plus patch validity for a single satellite crop."""
    patch = sample.get('satellite_patch_mask')
    if patch is None:
        patch = torch.ones(features.shape[-2], dtype=torch.bool, device=features.device)
    return torch.cat((torch.ones(1, dtype=torch.bool, device=features.device), patch.bool())).unsqueeze(0)


def alignment_init(sample, device):
    """Noisy crop-frame alignment; it is corrected by SAH, never by the solver."""
    value = sample.get('alignment_init')
    return None if value is None else torch.as_tensor(value, device=device, dtype=torch.float32)


def predict(model, sample, steps=16, *, overlap=0):
    """Run UAV geometry and predict satellite alignment."""
    x0, pos, h, w = uav_inputs(model, sample)
    sat_features = satellite_features(model, sample)
    sat = model.encode_satellite(sample['satellite'][None], features=sat_features)
    initial_z = None
    if overlap and sample.get('overlap_offset') is not None:
        # The first overlapping view now has the reference token. Transfer its residual.
        initial_z = x0.clone()
        initial_z[:overlap] += sample['overlap_offset']
    z, geo = model.solve(x0, pos, sat, calls=steps, initial_z=initial_z,
                         satellite_mask=satellite_token_mask(sample, sat_features),
                         alignment_init=alignment_init(sample, x0.device))
    output = {**model.decode(z, h, w, pos), 'geo_state': geo}
    if overlap:
        output['overlap_offset'] = (z[-overlap:] - x0[-overlap:]).detach()
    return output

class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, rdd=None, backprop_mode=None):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.rdd = None if backprop_mode == 'full' else rdd
        self.rollout_info = {}

    def solve_states(self, x0, pos, tokens, positions, mask, calls):
        if self.rdd is None:
            # Keep the recurrent UAV and satellite graphs through every call.
            self.rollout_info = {'backprop_mode': 'full', 'train_solver_calls': calls,
                                 'pre_calls': 0, 'grad_calls': calls}
            return self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=calls)
        total = random.choice(self.rdd['train_calls'])
        grad_calls = self.rdd['grad_calls']
        pre_calls = total - grad_calls
        self.rollout_info = {'backprop_mode': 'rdd', 'train_solver_calls': total,
                             'pre_calls': pre_calls, 'grad_calls': grad_calls}
        if pre_calls:
            with torch.no_grad():
                z, satellite = self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=pre_calls)
            return self.model.solve_iterations(x0, pos, satellite.detach(), positions, mask, calls=grad_calls,
                                               initial_z=z.detach(), satellite0=tokens)
        return self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=grad_calls)

    def forward(self, samples, calls):
        model = self.model
        inputs = [uav_inputs(model, sample) for sample in samples]
        x0, pos, h, w = zip(*inputs)
        sat_features = [satellite_features(model, sample) for sample in samples]
        satellites = [model.encode_satellite(sample['satellite'][None], features=raw)
                      for sample, raw in zip(samples, sat_features)]
        tokens, positions = [], []
        for satellite in satellites:
            tokens.append(torch.cat((model.satellite_encoder.view_token[0], satellite['features']), dim=0))
            grid_h, grid_w = satellite['grid_size']
            spatial = model.position_getter(1, grid_h, grid_w, x0[0].device)[0] + 1
            positions.append(torch.cat((spatial.new_zeros(1, 2), spatial), dim=0))
        lengths = torch.tensor([len(token) for token in tokens], device=x0[0].device)
        tokens = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)
        positions = torch.nn.utils.rnn.pad_sequence(positions, batch_first=True)
        mask = torch.arange(tokens.shape[1], device=x0[0].device)[None, :] < lengths[:, None]
        # Padding and source-DOP validity are distinct.  A rotated crop can
        # contain padded pixels outside the source image, which must not be a
        # satellite attention key/value.
        patch_masks = []
        for sample, satellite in zip(samples, satellites):
            patch = sample.get('satellite_patch_mask')
            if patch is None:
                patch = torch.ones(len(satellite['features']), dtype=torch.bool, device=tokens.device)
            patch_masks.append(torch.cat((torch.ones(1, dtype=torch.bool, device=patch.device), patch.bool())))
        valid_tokens = torch.nn.utils.rnn.pad_sequence(patch_masks, batch_first=True, padding_value=False)
        mask = mask & valid_tokens
        z, satellite = self.solve_states(torch.stack(x0), torch.stack(pos), tokens, positions, mask, calls)
        inits = [alignment_init(sample, tokens.device) for sample in samples]
        if any(value is None for value in inits):
            raise ValueError('Initialization-correction SAH requires alignment_init for every training sample')
        phi = model.alignment_head(satellite, positions, mask,
                                                    satellite_hw=[sample['satellite'].shape[-2:] for sample in samples],
                                                    alignment_init=torch.stack(inits))
        batch, views = z.shape[:2]
        decoded = model.decode(z.flatten(0, 1), h[0], w[0], torch.stack(pos).flatten(0, 1))
        decoded = {key: value.reshape(batch, views, *value.shape[1:]) for key, value in decoded.items()}
        losses = []
        for i, sample in enumerate(samples):
            token_count = int(lengths[i])
            height, width = sample['satellite'].shape[-2:]
            satellite_height = model.decode_satellite_height(
                satellite[i:i + 1, :token_count], positions[i:i + 1, :token_count], height, width)[0]
            geo = {'phi': phi[i], 'alignment_init': inits[i], 'satellite_height': satellite_height}
            pred = {key: value[i] for key, value in decoded.items()}
            pred['geo_state'] = geo
            losses.append(self.criterion(pred, sample))
        mean = {key: torch.stack([loss[key] for loss in losses]).mean() for key in losses[0]}
        return pred, mean


class RandomFrameBatchSampler:
    """Sample one frame count per batch while retaining the first reference view."""
    def __init__(self, sampler, batch_size, min_frames, max_frames, seed):
        self.sampler = sampler
        self.batches = torch.utils.data.BatchSampler(sampler, batch_size, drop_last=True)
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.seed = seed

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.sampler.epoch)
        for batch in self.batches:
            count = torch.randint(self.min_frames, self.max_frames + 1, (), generator=generator).item()
            yield [(index, count) for index in batch]

    def __len__(self):
        return len(self.batches)


def window_batch(samples):
    return samples


def move(sample, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in sample.items()}


def save_state(output, model, criterion, optimizer, scheduler, step, args, rank_rng=None, best_score=None, best=False):
    state = dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 architecture='terra_ortho_height_v2', sah_parameterization='pixel_v1',
                 rank_rng=rank_rng, best_score=best_score,
                 sah_single_initialization='initial_correction_view_v1')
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
    if state.get('sah_single_initialization') != 'initial_correction_view_v1':
        raise ValueError('Resume checkpoint uses incompatible SAH initialization')
    old_args = state.get('args', {})
    if old_args.get('canonical_options') != args.canonical_options:
        raise ValueError('Resume requires the same canonical scale settings')
    if old_args.get('rdd') != args.rdd:
        raise ValueError('Resume requires the same RDD settings')
    model.load_state_dict(state['model'], strict=True)
    criterion.load_state_dict(state['criterion'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])


def configure_trainable(model):
    """Freeze the encoder/solver; train satellite modules and geometry heads."""
    model.requires_grad_(False)
    model.encoder.requires_grad_(False)
    model.satellite_encoder.backbone.requires_grad_(False)
    model.satellite_encoder.output_projection.requires_grad_(True)
    model.satellite_encoder.view_token.requires_grad_(True)
    model.refiner.satellite_inj.requires_grad_(True)
    model.refiner.satellite_frame.requires_grad_(True)
    model.refiner.satellite_gates.requires_grad_(True)
    model.refiner.satellite_cross.requires_grad_(True)
    model.refiner.uav_cross.requires_grad_(True)
    model.alignment_head.requires_grad_(True)
    model.satellite_height_head.requires_grad_(True)
    model.ray_head.requires_grad_(True)
    model.depth_head.requires_grad_(True)
    model.camera_head.requires_grad_(True)



def make_args(default_config=None):
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=default_config or str(Path(__file__).parent / 'config' / 'default.json'))
    seed, _ = seed_parser.parse_known_args()
    config = json.loads(Path(seed.config).read_text())
    defaults = {**config['paths'], **config['train'], **config['validation']}
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    parser.add_argument('--split')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--solver-calls', type=int)
    parser.add_argument('--backprop-mode', choices=('full', 'rdd'),
                        default='rdd' if config.get('rdd') else 'full',
                        help='full: backpropagate through every solver call; rdd: use truncated RDD')
    parser.add_argument('--frames', type=int)
    parser.add_argument('--min-frames', type=int)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--validate-every', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--satellite-lr', type=float)
    parser.add_argument('--qkv-lr', type=float)
    parser.add_argument('--alignment-lr', type=float)
    parser.add_argument('--height-lr', type=float, default=1e-4)
    parser.add_argument('--geometry-head-lr', type=float, default=3e-6)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--grad-clip', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--image-size', type=int, nargs=2)
    parser.add_argument('--crop-max-side', type=int)
    parser.add_argument('--crop-jitter-patches', type=int, default=0)
    parser.add_argument('--satellite-resize-range', type=float, nargs=2, default=(1., 1.))
    parser.add_argument('--val-stride', type=int)
    parser.add_argument('--val-max-windows', type=int)
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    args.canonical_options = config.get('canonical', {})
    args.frame_sampling = config.get('frame_sampling')
    args.satellite_crop = config.get('satellite_crop', {})
    args.rdd = config.get('rdd')
    if args.backprop_mode == 'rdd' and args.rdd is None:
        parser.error('--backprop-mode rdd requires an rdd configuration')
    return args, config


def build_optimizer(model, criterion, args):
    params = [p for module in (model, criterion) for p in module.parameters() if p.requires_grad]
    groups = [
        {'params': list(model.ray_head.parameters()) + list(model.depth_head.parameters()) +
                   list(model.camera_head.parameters()), 'lr': args.geometry_head_lr, 'name': 'geometry_heads'},
        {'params': list(model.refiner.satellite_frame.parameters()), 'lr': args.satellite_lr, 'name': 'satellite_frame'},
        {'params': list(model.refiner.satellite_cross.parameters()) + list(model.refiner.uav_cross.parameters()),
         'lr': args.qkv_lr, 'name': 'bidirectional_cross'},
        {'params': list(model.refiner.satellite_inj.parameters()) + [model.refiner.satellite_gates] +
                   list(model.satellite_encoder.parameters()),
         'lr': args.satellite_lr, 'name': 'satellite'},
        {'params': list(model.alignment_head.parameters()), 'lr': args.alignment_lr, 'name': 'alignment'},
        {'params': list(model.satellite_height_head.parameters()), 'lr': args.height_lr, 'name': 'satellite_height'},
    ]
    for group in groups:
        group['params'] = [p for p in group['params'] if p.requires_grad]
    groups = [group for group in groups if group['params']]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    return optimizer, params
