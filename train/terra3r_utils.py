"""Shared Terra3R training, input and checkpoint helpers."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

from solv3r.model import remap_checkpoint
from terra3r.loss.matching import matching_labels, direct_matching_labels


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
    if model.uav_satellite_injection is not None:
        model.uav_satellite_injection.initialize_from(model.block.global_attn)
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
    return features, x0, pos, h, w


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


def predict(model, sample, steps=16, matching=None):
    """Run UAV geometry and predict satellite alignment."""
    features, x0, pos, h, w = uav_inputs(model, sample)
    sat_features = satellite_features(model, sample)
    sat = model.encode_satellite(sample['satellite'][None], features=sat_features)
    z, geo = model.solve(x0, pos, sat, calls=steps, matching=matching,
                         satellite_mask=satellite_token_mask(sample, sat_features),
                         alignment_init=alignment_init(sample, x0.device))
    return {**model.decode(z, h, w, pos), 'geo_state': geo,
            'uav_features': features, 'satellite_features': sat_features[0]}



def prepare_matching(model, sample, criterion):
    grid = tuple(size // model.patch_size for size in sample['satellite'].shape[-2:])
    if criterion.matching_mode == 'direct':
        return {'labels': direct_matching_labels(
            sample, model.patch_size, grid, model.patch_start_idx,
            max_queries=criterion.matching_queries,
            overlap_threshold=criterion.matching_overlap_threshold,
            min_valid_fraction=criterion.matching_min_valid_fraction,
            negative_margin_patches=criterion.matching_negative_margin_patches)}
    labels = matching_labels(sample, model.patch_size, grid,
                             max_queries=criterion.matching_queries,
                             overlap_threshold=criterion.matching_overlap_threshold,
                             min_valid_fraction=criterion.matching_min_valid_fraction,
                             negative_radius_m=criterion.matching_negative_radius_m)
    return {'labels': labels}


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion, rdd=None):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.rdd = rdd
        self.rollout_info = {}

    def forward(self, samples, calls):
        pred, losses, _ = self.run_windows(samples, calls)
        return pred, losses

    def solve_states(self, x0, pos, tokens, positions, mask, calls):
        if self.rdd is None:
            return self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=calls)
        total = random.choice(self.rdd['train_calls'])
        grad_calls = self.rdd['grad_calls']
        pre_calls = total - grad_calls
        self.rollout_info = {'train_solver_calls': total, 'pre_calls': pre_calls, 'grad_calls': grad_calls}
        if pre_calls:
            with torch.no_grad():
                z, satellite = self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=pre_calls)
            return self.model.solve_iterations(x0, pos, satellite.detach(), positions, mask, calls=grad_calls,
                                               initial_z=z.detach(), satellite0=tokens)
        return self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=grad_calls)

    def run_windows(self, samples, calls):
        model = self.model
        inputs = [uav_inputs(model, sample) for sample in samples]
        features, x0, pos, h, w = zip(*inputs)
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
        matching = ([prepare_matching(model, sample, self.criterion) for sample in samples]
                    if self.criterion.lambda_matching else None)
        z, satellite = self.solve_states(torch.stack(x0), torch.stack(pos), tokens, positions, mask, calls)
        inits = [alignment_init(sample, tokens.device) for sample in samples]
        if any(value is None for value in inits):
            raise ValueError('Initialization-correction SAH requires alignment_init for every training sample')
        phi, view, phi_steps = model.alignment_head(satellite, positions, mask,
                                                    camera_tokens=z[:, :, 0],
                                                    satellite_hw=[sample['satellite'].shape[-2:] for sample in samples],
                                                    alignment_init=torch.stack(inits),
                                                    return_steps=True)
        batch, views = z.shape[:2]
        decoded = model.decode(z.flatten(0, 1), h[0], w[0], torch.stack(pos).flatten(0, 1))
        decoded = {key: value.reshape(batch, views, *value.shape[1:]) for key, value in decoded.items()}
        losses = []
        for i, sample in enumerate(samples):
            labels = matching[i] if matching is not None else None
            geo = {'phi': phi[i], 'phi_steps': phi_steps[i], 'alignment_init': inits[i],
                   'view_state': view[i]}
            if labels is not None:
                geo['matching'] = model.matching_output(z[i, :, model.patch_start_idx:],
                                                        satellite[i:i + 1, 1:lengths[i]], labels)
            pred = {key: value[i] for key, value in decoded.items()}
            pred.update(geo_state=geo, uav_features=features[i], satellite_features=sat_features[i][0])
            losses.append(self.criterion(pred, sample))
        mean = {key: torch.stack([loss[key] for loss in losses]).mean() for key in losses[0]}
        return pred, mean, view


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
                 architecture='terra_bidirectional_matching_v1', sah_parameterization='pixel_v1',
                 rank_rng=rank_rng, best_score=best_score,
                 sah_mode=model.alignment_head.mode, sah_refine_steps=model.alignment_head.steps,
                 sah_refine_initialization='crop_center_v1',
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
    if state.get('architecture') not in ('terra_bidirectional_token_bce_v1', 'terra_bidirectional_matching_v1'):
        raise ValueError('Resume requires a compatible bidirectional checkpoint; use --init-checkpoint')
    if state.get('sah_parameterization') != 'pixel_v1':
        raise ValueError('Old SAH uses normalized coordinates; use --init-checkpoint to reinitialize its pixel readout')
    if state.get('sah_mode', 'single') != model.alignment_head.mode or (
            model.alignment_head.mode == 'refine4' and state.get('sah_refine_steps') != model.alignment_head.steps):
        raise ValueError('Resume requires the same SAH mode and refinement steps; use --init-checkpoint')
    if model.alignment_head.mode == 'refine4' and state.get('sah_refine_initialization') != 'crop_center_v1':
        raise ValueError('Old refine4 used Single initialization; use --init-checkpoint for the new architecture')
    if model.alignment_head.mode == 'single' and state.get('sah_single_initialization') != 'initial_correction_view_v1':
        raise ValueError('Single SAH architecture changed; use --init-checkpoint to start a new run')
    old_args = state.get('args', {})
    if old_args.get('matching_mode', 'bce') != args.matching_mode:
        raise ValueError('Resume requires the same matching mode; use --init-checkpoint')
    if old_args.get('geometry_loss_mode', 'solv3r') != args.geometry_loss_mode:
        raise ValueError('Resume requires the same geometry loss; use --init-checkpoint')
    if old_args.get('canonical_options') != args.canonical_options:
        raise ValueError('Resume requires the same canonical scale settings')
    if old_args.get('rdd') != args.rdd:
        raise ValueError('Resume requires the same RDD settings; use --init-checkpoint')
    if old_args.get('solver_dynamics') != args.solver_dynamics:
        raise ValueError('Resume requires the same solver dynamics settings; use --init-checkpoint')
    model.load_state_dict(state['model'], strict=True)
    criterion.load_state_dict(state['criterion'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])


def configure_alignment(model, freeze_uav=False,
                        satellite_trainable=None, train_all_except_dino=False, freeze_decoder=False, train_solver=False):
    """Configure trainable satellite and geometry modules."""
    model.requires_grad_(False)
    if train_all_except_dino:
        model.requires_grad_(True)
        model.encoder.requires_grad_(False)
        model.satellite_encoder.backbone.requires_grad_(False)
        if model.alignment_head.mode == 'refine4':
            model.alignment_head.norm.requires_grad_(False)
            model.alignment_head.readout.requires_grad_(False)
        if freeze_decoder:
            model.ray_head.requires_grad_(False)
            model.depth_head.requires_grad_(False)
            model.camera_head.requires_grad_(False)
        return
    model.block.requires_grad_(train_solver)
    model.ray_head.requires_grad_(not (freeze_uav or freeze_decoder))
    model.depth_head.requires_grad_(not (freeze_uav or freeze_decoder))
    model.camera_head.requires_grad_(not (freeze_uav or freeze_decoder))
    model.alignment_head.requires_grad_(True)
    if model.matching_head is not None:
        model.matching_head.requires_grad_(True)
    if model.alignment_head.mode == 'refine4':
        model.alignment_head.norm.requires_grad_(False)
        model.alignment_head.readout.requires_grad_(False)
    model.refiner.qkv.requires_grad_(True)
    if model.uav_satellite_injection is not None:
        model.uav_satellite_injection.requires_grad_(True)
    modules = {
        'output_projection': model.satellite_encoder.output_projection,
        'view_token': model.satellite_encoder.view_token,
        'frame_attention': model.refiner.satellite_frame,
        'input_injection': model.refiner.satellite_inj,
        'gates': model.refiner.satellite_gates,
        'cross_output_projection': model.refiner.cross_projection,
        'cross_gate': model.refiner.cross_gate,
    }
    for name, module in modules.items():
        module.requires_grad_((satellite_trainable or {}).get(name, False))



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
    parser.add_argument('--freeze-uav', action='store_true')
    parser.add_argument('--train-all-except-dino', action='store_true')
    parser.add_argument('--freeze-decoder', action='store_true')
    parser.add_argument('--train-solver', action='store_true')
    parser.add_argument('--injection-lr', type=float, default=2e-5)
    parser.add_argument('--solver-calls', type=int)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--min-frames', type=int)
    parser.add_argument('--matching-mode', choices=('bce', 'direct'), default=config['loss'].get('matching_mode', 'bce'))
    parser.add_argument('--stride', type=int)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--validate-every', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--init-checkpoint')
    parser.add_argument('--satellite-lr', type=float)
    parser.add_argument('--qkv-lr', type=float)
    parser.add_argument('--alignment-lr', type=float)
    parser.add_argument('--solver-lr', type=float)
    parser.add_argument('--geometry-head-lr', type=float)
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
    config['loss']['matching_mode'] = args.matching_mode
    args.canonical_options = config.get('canonical', {})
    args.geometry_loss_mode = config['loss'].get('geometry_loss_mode', 'solv3r')
    args.frame_sampling = config.get('frame_sampling')
    args.solver_dynamics = config.get('solver_dynamics')
    args.rdd = config.get('rdd')
    return args, config


def initialize_checkpoint(model, args, rank):
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        old_sah = (state.get('sah_parameterization') != 'pixel_v1' or
                   (model.alignment_head.mode == 'single' and
                    state.get('sah_single_initialization') != 'initial_correction_view_v1'))
        injection = model.uav_satellite_injection
        injection_init = ({key: value.clone() for key, value in injection.state_dict().items()}
                          if injection is not None and not any(
                              key.startswith('uav_satellite_injection.') for key in state['model']) else None)
        checkpoint_model = dict(state['model'])
        sah_prefix = 'alignment_head.'
        sah_new = {sah_prefix + key: value for key, value in model.alignment_head.state_dict().items()
                   if key.startswith('readout.')}
        sah_changed = old_sah or any(key not in checkpoint_model or checkpoint_model[key].shape != value.shape
                                     for key, value in sah_new.items())
        if sah_changed:
            checkpoint_model = {key: value for key, value in checkpoint_model.items()
                                if not key.startswith((sah_prefix + 'readout.', sah_prefix + 'prior_encoder.'))}
        ignored = [key for key in checkpoint_model
                   if key == 'refiner.cross_gates' or key.startswith('refiner.cross_mlp.')
                   or key.startswith('satellite_encoder.position_projection.')
                   or (model.matching_head is None and key.startswith('matching_head.'))]
        for key in ignored:
            del checkpoint_model[key]
        old_cross = any(key == 'refiner.cross_gates' or key.startswith('refiner.cross_mlp.') for key in ignored)
        if old_cross and injection is not None and 'uav_satellite_injection.gate' in checkpoint_model:
            checkpoint_model['uav_satellite_injection.gate'] = injection.gate.detach().clone().zero_()
        if ignored and rank == 0:
            print(f'Ignored obsolete checkpoint parameters: {ignored}', flush=True)
        if old_cross and injection is not None and rank == 0:
            print('Reset UAV cross gate to 0 for the old cross architecture', flush=True)
        initialized = []
        if 'refiner.cross_gate' not in checkpoint_model:
            initialized.append('refiner.cross_gate=0.1')
        if injection is not None and not any(k.startswith('uav_satellite_injection.') for k in checkpoint_model):
            initialized.append('uav_satellite_injection from Solv3R, gate=0')
        if initialized and rank == 0:
            print(f'Initialized new parameters: {initialized}', flush=True)
        missing, unexpected = model.load_state_dict(checkpoint_model, strict=False)
        allowed = 'alignment_head.refiner.'
        expected_refiner = {key for key in model.state_dict() if key.startswith(allowed)}
        allowed_missing = expected_refiner
        if sah_changed:
            allowed_missing.update(sah_new)
        allowed_missing.update(key for key in model.state_dict() if key.startswith('matching_head.'))
        if 'refiner.cross_gate' not in checkpoint_model:
            allowed_missing.add('refiner.cross_gate')
        if injection_init is not None:
            allowed_missing.update('uav_satellite_injection.' + key for key in injection.state_dict())
        if unexpected or (missing and not set(missing) <= allowed_missing):
            raise RuntimeError(f'Checkpoint mismatch: missing={missing}, unexpected={unexpected}')
        if sah_changed:
            if rank == 0:
                print('Initialized direct Single SAH readout; retained the remaining checkpoint weights.', flush=True)
        if injection_init is not None:
            injection.load_state_dict(injection_init)


def build_optimizer(model, criterion, args):
    params = [p for module in (model, criterion) for p in module.parameters() if p.requires_grad]
    groups = [
        {'params': list(model.block.parameters()) + [model.camera_token, model.register_token],
         'lr': args.solver_lr, 'name': 'solver'},
        {'params': list(model.ray_head.parameters()) + list(model.depth_head.parameters()) +
                   list(model.camera_head.parameters()), 'lr': args.geometry_head_lr, 'name': 'geometry_heads'},
        {'params': list(model.refiner.satellite_frame.parameters()), 'lr': args.satellite_lr, 'name': 'satellite_frame'},
        {'params': list(model.refiner.qkv.parameters()), 'lr': args.qkv_lr, 'name': 'satellite_qkv'},
        {'params': list(model.refiner.satellite_inj.parameters()) + [model.refiner.satellite_gates] +
                   list(model.refiner.cross_projection.parameters()) +
                   list(model.satellite_encoder.parameters()),
         'lr': args.satellite_lr, 'name': 'satellite'},
        {'params': list(model.alignment_head.parameters()), 'lr': args.alignment_lr, 'name': 'alignment'},
    ]
    if model.matching_head is not None:
        groups.append({'params': list(model.matching_head.parameters()), 'lr': args.satellite_lr, 'name': 'matching_head'})
    if model.uav_satellite_injection is not None:
        groups.append({'params': [p for name, p in model.uav_satellite_injection.named_parameters() if name != 'gate'],
                       'lr': args.injection_lr, 'name': 'uav_satellite_injection'})
    gates = [model.refiner.cross_gate]
    if model.uav_satellite_injection is not None:
        gates.append(model.uav_satellite_injection.gate)
    groups.append({'params': gates, 'lr': 1e-4, 'weight_decay': 0., 'name': 'cross_scalar_gates'})
    for group in groups:
        group['params'] = [p for p in group['params'] if p.requires_grad]
    groups = [group for group in groups if group['params']]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    return optimizer, params
