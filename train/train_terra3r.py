"""Jointly train UAV geometry and satellite alignment on MovingDrone."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from .cache import FeatureCache
from .validation import WrongSatellite, se3_xy_trajectory_error, trajectory_metrics
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from solv3r.model import remap_checkpoint
from terra3r.loss import Terra3RLoss
from terra3r.loss.matching import matching_labels
from terra3r.loss.dsm import centered_dsm_loss
from terra3r.network import Terra3RNetwork
from terra3r.network.cameras import canonicalize_geometry
from terra3r.network.sah import project_to_satellite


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
    if model.dsm_head is not None:
        model.dsm_head.initialize_from(model.depth_head)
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


def predict(model, sample, steps=16, matching=None):
    """Run UAV geometry and predict satellite alignment."""
    features, x0, pos, h, w = uav_inputs(model, sample)
    sat_features = sample.get('satellite_features')
    if sat_features is None:
        with torch.no_grad():
            encoder = model.satellite_encoder
            sat_features = encoder.backbone((sample['satellite'][None] - encoder._mean) / encoder._std)
    sat = model.encode_satellite(sample['satellite'][None], features=sat_features)
    z, geo = model.solve(x0, pos, sat, calls=steps, matching=matching)
    return {**model.decode(z, h, w, pos), 'geo_state': geo,
            'uav_features': features, 'satellite_features': sat_features[0]}



def wrong_uav_dsm_metrics(model, sample, reference, donor_features, calls):
    """Compare the same satellite crop with features from another UAV sequence."""
    wrong = predict(model, {**sample, 'uav_features': donor_features,
                            'satellite_features': reference['satellite_features'][None]}, calls)
    original = reference['geo_state']['dsm_height'].float()
    changed = wrong['geo_state']['dsm_height'].float()
    original = original - original.mean()
    changed = changed - changed.mean()
    metrics = centered_dsm_loss(changed, sample['dsm_sample_pixels'],
                                sample['dsm_sample_height_m'], sample['dsm_sample_mask'])
    return {**{key: float(value) for key, value in metrics.items()},
            'dsm_change_mae_m': float((changed - original).abs().mean())}

def prepare_matching(model, sample, criterion):
    grid = tuple(size // model.patch_size for size in sample['satellite'].shape[-2:])
    labels = matching_labels(sample, model.patch_size, grid, model.patch_start_idx,
                             max_queries=criterion.matching_queries,
                             overlap_threshold=criterion.matching_overlap_threshold,
                             min_valid_fraction=criterion.matching_min_valid_fraction,
                             negative_margin_patches=criterion.matching_negative_margin_patches)
    return {'labels': labels}


class TrainingStep(torch.nn.Module):
    def __init__(self, model, criterion):
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(self, samples, calls):
        pred, losses, _ = self.run_windows(samples, calls)
        return pred, losses

    def solve_states(self, x0, pos, tokens, positions, mask, calls):
        return self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=calls)

    def run_windows(self, samples, calls):
        model = self.model
        inputs = [uav_inputs(model, sample) for sample in samples]
        features, x0, pos, h, w = zip(*inputs)
        satellites = [model.encode_satellite(sample['satellite'][None], features=sample['satellite_features'])
                      for sample in samples]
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
        matching = ([prepare_matching(model, sample, self.criterion) for sample in samples]
                    if self.criterion.lambda_matching else None)
        z, satellite = self.solve_states(torch.stack(x0), torch.stack(pos), tokens, positions, mask, calls)
        phi, view, phi_steps = model.alignment_head(satellite, positions, mask,
                                                    camera_tokens=z[:, :, 0],
                                                    satellite_hw=[sample['satellite'].shape[-2:] for sample in samples],
                                                    return_steps=True)
        batch, views = z.shape[:2]
        decoded = model.decode(z.flatten(0, 1), h[0], w[0], torch.stack(pos).flatten(0, 1))
        decoded = {key: value.reshape(batch, views, *value.shape[1:]) for key, value in decoded.items()}
        losses = []
        for i, sample in enumerate(samples):
            labels = matching[i] if matching is not None else None
            geo = {'phi': phi[i], 'phi_steps': phi_steps[i]}
            if model.dsm_head is not None:
                geo['dsm_height'] = model.dsm_head(
                    (tokens if model.dsm_source == 'static' else satellite)[i:i + 1, 1:lengths[i]],
                    satellites[i]['grid_size'], positions[i:i + 1, 1:lengths[i]])
            if labels is not None:
                geo['matching'] = {**labels, 'uav_tokens': z[i, :, model.patch_start_idx:],
                                   'satellite_tokens': satellite[i:i + 1, 1:lengths[i]]}
                if labels['labels'] is not None:
                    geo['matching']['output_logits'] = model.matching_head(
                        geo['matching']['uav_tokens'], geo['matching']['satellite_tokens'], labels['labels'])
            pred = {key: value[i] for key, value in decoded.items()}
            pred.update(geo_state=geo, uav_features=features[i], satellite_features=sample['satellite_features'][0])
            losses.append(self.criterion(pred, sample))
        mean = {key: torch.stack([loss[key] for loss in losses]).mean() for key in losses[0]}
        return pred, mean, view


def window_batch(samples):
    return samples


def move(sample, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in sample.items()}


def geometry_metrics(pred, sample):
    depth = pred['depth'].detach().float().squeeze(-1)
    target = sample['depth'].float()
    mask = torch.isfinite(depth) & torch.isfinite(target) & (target > 0)
    error = (depth - target).abs()
    return {'depth_abs_rel': float((error[mask] / target[mask]).mean())} if mask.any() else {}


def alignment_metrics(pred, sample, canonical_options=None):
    """Camera and point alignment metrics in satellite pixels."""
    phi = pred['geo_state']['phi'].detach().float()
    canonical = canonicalize_geometry(pred['world_points'].detach(), pred['pose_enc'].detach(), **(canonical_options or {}))
    predicted = project_to_satellite(canonical['cameras'], phi)
    truth = sample['satellite_camera_pixels'].float()
    mask = torch.isfinite(predicted).all(-1) & torch.isfinite(truth).all(-1) & sample['camera_mask'].bool()
    coverage = {'camera_inside_dop_fraction': float(sample['camera_mask'].float().mean())}
    if not mask.any():
        return coverage
    pixel_delta = predicted[mask] - truth[mask]
    error = pixel_delta.norm(dim=-1)
    result = {**coverage, 'camera_xy_error_px': float(error.mean()),
              'camera_trajectory_satellite_xy_rmse_m': float(
                  pixel_delta.square().sum(-1).mean().sqrt() * sample['satellite_gsd'])}
    ray_centers = pred['rays'].detach().float()[..., 3:].mean(dim=(1, 2))
    ray_centers = (ray_centers - canonical['origin']) / canonical['scale']
    result['camera_ray_center_gap_canonical'] = float(
        (ray_centers - canonical['cameras']).norm(dim=-1).mean())
    result['camera_ray_center_gap_px'] = float(
        (project_to_satellite(ray_centers, phi) - predicted).norm(dim=-1).mean())
    result.update(raw_uav_scale=float(canonical['raw_scale']),
                  canonical_scale_valid=bool(canonical['scale_valid']),
                  canonical_valid_points=int(canonical['valid_points']),
                  canonical_sampled_points=canonical['sampled_points'],
                  sah_log_scale=float(phi[5]), sah_scale=float(phi[5].exp()),
                  pixel_scale=float(phi[5].exp() / canonical['scale']))
    mask_points = sample['satellite_point_mask'].bool()
    predicted_points = project_to_satellite(canonical['points'], phi)
    truth_points = sample['satellite_point_pixels'].float()
    h, w = sample['satellite'].shape[-2:]
    mask_points = (mask_points & torch.isfinite(predicted_points).all(-1) & torch.isfinite(truth_points).all(-1)
                   & (truth_points[..., 0] >= 0) & (truth_points[..., 0] < w)
                   & (truth_points[..., 1] >= 0) & (truth_points[..., 1] < h))
    if mask_points.any():
        p, t = predicted_points[mask_points], truth_points[mask_points]
        result['point_pixel_error_px'] = float((p - t).norm(dim=-1).mean())
        pred_span = (p.max(0).values - p.min(0).values).norm()
        gt_span = (t.max(0).values - t.min(0).values).norm()
        if gt_span > 1e-8:
            result['pixel_scale_ratio'] = float(pred_span / gt_span)
    for index, step_phi in enumerate(pred['geo_state'].get('phi_steps', []) if len(pred['geo_state'].get('phi_steps', [])) > 1 else []):
        step_phi = step_phi.detach().float()
        step_camera = project_to_satellite(canonical['cameras'], step_phi)
        step_points = project_to_satellite(canonical['points'][mask_points], step_phi)
        prefix = f'sah_step{index + 1}'
        result[f'{prefix}_camera_error_px'] = float((step_camera[mask] - truth[mask]).norm(dim=-1).mean())
        if mask_points.any():
            result[f'{prefix}_point_error_px'] = float((step_points - truth_points[mask_points]).norm(dim=-1).mean())
        result[f'{prefix}_scale'] = float(step_phi[5].exp())
        result[f'{prefix}_yaw'] = float(torch.atan2(step_phi[4], step_phi[3]))
        result[f'{prefix}_translation_u'] = float(step_phi[6])
        result[f'{prefix}_translation_v'] = float(step_phi[7])
    return result


def average_metrics(rows):
    keys = set().union(*(row.keys() for row in rows))
    return {key: sum(row[key] for row in rows if key in row) / sum(key in row for row in rows)
            for key in keys}


def save_state(output, model, criterion, optimizer, scheduler, step, args, rank_rng=None, best_score=None, best=False):
    state = dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), step=step, args=vars(args),
                 architecture='terra_satellite_cross_v3', sah_parameterization='pixel_v1',
                 rank_rng=rank_rng, best_score=best_score,
                 sah_mode=model.alignment_head.mode, sah_refine_steps=model.alignment_head.steps,
                 sah_refine_initialization='crop_center_v1',
                 sah_single_initialization='fixed_pixel_scale_v1')
    path = output / 'latest.pt'
    temporary = output / 'latest.pt.tmp'
    torch.save(state, temporary)
    temporary.replace(path)
    if best:
        temporary = output / 'best.pt.tmp'
        shutil.copyfile(path, temporary)
        temporary.replace(output / 'best.pt')


def load_training_state(state, model, criterion, optimizer, scheduler, args):
    if state.get('architecture') != 'terra_satellite_cross_v3':
        raise ValueError('Resume requires a satellite cross-attention checkpoint')
    if state.get('sah_parameterization') != 'pixel_v1':
        raise ValueError('Old SAH uses normalized coordinates; use --init-checkpoint to reinitialize its pixel readout')
    if state.get('sah_mode', 'single') != model.alignment_head.mode or (
            model.alignment_head.mode == 'refine4' and state.get('sah_refine_steps') != model.alignment_head.steps):
        raise ValueError('Resume requires the same SAH mode and refinement steps; use --init-checkpoint')
    if model.alignment_head.mode == 'refine4' and state.get('sah_refine_initialization') != 'crop_center_v1':
        raise ValueError('Old refine4 used Single initialization; use --init-checkpoint for the new architecture')
    if model.alignment_head.mode == 'single' and state.get('sah_single_initialization') != 'fixed_pixel_scale_v1':
        raise ValueError('Single SAH initialization changed; use --init-checkpoint to start a new run')
    old_args = state.get('args', {})
    if old_args.get('canonical_options') != args.canonical_options:
        raise ValueError('Resume requires the same canonical scale settings')
    if old_args.get('solver_dynamics') != args.solver_dynamics:
        raise ValueError('Resume requires the same solver dynamics settings; use --init-checkpoint')
    if old_args.get('use_alignment_prior', False):
        raise ValueError('Cannot resume training with the removed alignment prior; use --init-checkpoint')
    model.load_state_dict(state['model'], strict=True)
    criterion.load_state_dict(state['criterion'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])


def configure_alignment(model, freeze_uav=False,
                        satellite_trainable=None, train_all_except_dino=False, freeze_decoder=False):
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
    model.ray_head.requires_grad_(not (freeze_uav or freeze_decoder))
    model.depth_head.requires_grad_(not (freeze_uav or freeze_decoder))
    model.camera_head.requires_grad_(not (freeze_uav or freeze_decoder))
    model.alignment_head.requires_grad_(True)
    if model.alignment_head.mode == 'refine4':
        model.alignment_head.norm.requires_grad_(False)
        model.alignment_head.readout.requires_grad_(False)
    model.refiner.qkv.requires_grad_(True)
    model.matching_head.requires_grad_(True)
    if model.dsm_head is not None:
        model.dsm_head.requires_grad_(True)
    modules = {
        'position_projection': model.satellite_encoder.position_projection,
        'output_projection': model.satellite_encoder.output_projection,
        'view_token': model.satellite_encoder.view_token,
        'frame_attention': model.refiner.satellite_frame,
        'input_injection': model.refiner.satellite_inj,
        'gates': model.refiner.satellite_gates,
        'cross_output_projection': model.refiner.cross_projection,
        'cross_mlp': model.refiner.cross_mlp,
        'cross_gates': model.refiner.cross_gates,
    }
    for name, module in modules.items():
        module.requires_grad_((satellite_trainable or {}).get(name, False))



def make_args(default_config=None):
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument('--config', default=default_config or str(Path(__file__).parent / 'config' / 'default.json'))
    seed, _ = seed_parser.parse_known_args()
    config = json.loads(Path(seed.config).read_text())
    if config.get('train', {}).get('use_alignment_prior', False):
        raise ValueError('Alignment prior has been removed; remove use_alignment_prior from the config')
    defaults = {**config['paths'], **config['train'], **config['validation']}
    parser = argparse.ArgumentParser(description=__doc__, parents=[seed_parser])
    parser.add_argument('--split')
    parser.add_argument('--checkpoint')
    parser.add_argument('--output')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--freeze-uav', action='store_true')
    parser.add_argument('--dsm-only', action='store_true', help='Freeze all parameters except the DSM head')
    parser.add_argument('--train-all-except-dino', action='store_true')
    parser.add_argument('--freeze-decoder', action='store_true')
    parser.add_argument('--injection-lr', type=float, default=2e-5)
    parser.add_argument('--solver-calls', type=int)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--validate-every', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--init-checkpoint')
    parser.add_argument('--satellite-lr', type=float)
    parser.add_argument('--dsm-lr', type=float)
    parser.add_argument('--qkv-lr', type=float)
    parser.add_argument('--alignment-lr', type=float)
    parser.add_argument('--solver-lr', type=float)
    parser.add_argument('--geometry-head-lr', type=float)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--feature-cache', default=None)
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
    args.solver_dynamics = config.get('solver_dynamics')
    return args, config


def main(default_config=None, training_step_factory=None, configure_extra=None, require_init=False):
    args, config = make_args(default_config)
    if require_init and not (args.init_checkpoint or args.resume):
        raise ValueError('Supply --init-checkpoint with a joint Terra3R checkpoint, or --resume')
    if args.resume and args.init_checkpoint:
        raise ValueError('Use either --resume or --init-checkpoint')
    output = Path(args.output)
    if not output.is_absolute():
        output = Path(__file__).resolve().parent.parent / output
    if not args.resume and output.exists() and any(output.iterdir()):
        raise ValueError(f'Canonical output directory is not empty: {output}; choose a new --output or use --resume')
    from dataloader import TerraDataset
    world_size = int(os.environ['WORLD_SIZE'])
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')
    device = torch.device('cuda', local_rank)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'resolved_config.json').write_text(json.dumps({'args': vars(args), 'model': config.get('model', {}),
                                         'loss': config['loss'], 'dsm': config.get('dsm'),
                                         'satellite_trainable': config.get('satellite_trainable', {})}, indent=2))
    dist.barrier()
    split = json.loads(Path(args.split).read_text())
    val_set = TerraDataset(split['val'], frames=args.frames, stride=args.val_stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           dsm=config.get('dsm'))
    if args.val_max_windows is not None:
        count = min(len(val_set), args.val_max_windows)
        indices = torch.linspace(0, len(val_set) - 1, steps=count).round().long().tolist() if count else []
        val_set = torch.utils.data.Subset(val_set, indices)
    loader_options = dict(num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=True, prefetch_factor=2, multiprocessing_context='spawn')
    val_loader = DataLoader(val_set, batch_size=None, shuffle=False, **loader_options)
    wrong_satellite = WrongSatellite(val_set) if rank == 0 else None
    model_config = config.get('model', {})
    model = Terra3RNetwork(**model_config)
    load_base(model, args.checkpoint)
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        old_sah = (state.get('sah_parameterization') != 'pixel_v1' or
                   (model.alignment_head.mode == 'single' and
                    state.get('sah_single_initialization') != 'fixed_pixel_scale_v1'))
        fresh_sah = ({key: value.clone() for key, value in model.alignment_head.state_dict().items()
                      if key == 'phi0' or key.startswith('readout.') } if old_sah else None)
        injection = model.uav_satellite_injection
        injection_init = ({key: value.clone() for key, value in injection.state_dict().items()}
                          if injection is not None and not any(
                              key.startswith('uav_satellite_injection.') for key in state['model']) else None)
        checkpoint_model = state['model']
        if model.dsm_head is not None and any(k.startswith('dsm_head.projection.') for k in checkpoint_model):
            checkpoint_model = {k: v for k, v in checkpoint_model.items() if not k.startswith('dsm_head.')}
            if rank == 0:
                print('Reinitialized the DSM head because the checkpoint uses the previous decoder.', flush=True)
        # Older geometry decoders predicted height and log variance; keep height.
        output_weight = 'dsm_head.decoder.output_block.2.weight'
        if model.dsm_head is not None and output_weight in checkpoint_model and checkpoint_model[output_weight].shape[0] == 2:
            checkpoint_model = dict(checkpoint_model)
            for key in (output_weight, 'dsm_head.decoder.output_block.2.bias'):
                checkpoint_model[key] = checkpoint_model[key][:1]
        missing, unexpected = model.load_state_dict(checkpoint_model, strict=False)
        allowed = 'alignment_head.refiner.'
        expected_refiner = {key for key in model.state_dict() if key.startswith(allowed)}
        allowed_missing = expected_refiner | {key for key in model.state_dict() if key.startswith('dsm_head.')}
        if unexpected or (missing and not set(missing) <= allowed_missing):
            raise RuntimeError(f'Checkpoint mismatch: missing={missing}, unexpected={unexpected}')
        if fresh_sah is not None:
            model.alignment_head.load_state_dict(fresh_sah, strict=False)
            if rank == 0:
                print('Initialized new pixel-scale SAH readout; retained the remaining checkpoint weights.', flush=True)
        if injection_init is not None:
            injection.load_state_dict(injection_init)
    configure_alignment(model, args.freeze_uav,
                        config.get('satellite_trainable'), args.train_all_except_dino, args.freeze_decoder)
    if configure_extra is not None:
        configure_extra(model, config)
    if args.dsm_only:
        if model.dsm_head is None:
            raise ValueError('--dsm-only requires model.dsm_enabled')
        model.requires_grad_(False)
        model.dsm_head.requires_grad_(True)
    model = model.to(device).train()
    keep_frozen_eval(model)
    loss_config = {**config['loss'], 'canonical_options': config.get('canonical'),
                   'monitor_geometry': args.freeze_uav and not args.train_all_except_dino}
    criterion = Terra3RLoss(**loss_config).to(device)
    feature_cache = FeatureCache(args.feature_cache, args.checkpoint, 'bf16')
    params = [p for module in (model, criterion) for p in module.parameters() if p.requires_grad]
    groups = [
        {'params': list(model.block.parameters()) + [model.camera_token, model.register_token],
         'lr': args.solver_lr, 'name': 'solver'},
        {'params': list(model.ray_head.parameters()) + list(model.depth_head.parameters()) +
                   list(model.camera_head.parameters()), 'lr': args.geometry_head_lr, 'name': 'geometry_heads'},
        {'params': list(model.refiner.satellite_frame.parameters()), 'lr': args.satellite_lr, 'name': 'satellite_frame'},
        {'params': list(model.refiner.qkv.parameters()), 'lr': args.qkv_lr, 'name': 'satellite_qkv'},
        {'params': list(model.refiner.satellite_inj.parameters()) + [model.refiner.satellite_gates] +
                   list(model.refiner.cross_projection.parameters()) + list(model.refiner.cross_mlp.parameters()) +
                   [model.refiner.cross_gates] +
                   [p for p in model.satellite_encoder.parameters() if p.requires_grad],
         'lr': args.satellite_lr, 'name': 'satellite'},
        {'params': list(model.alignment_head.parameters()), 'lr': args.alignment_lr, 'name': 'alignment'},
        {'params': list(model.matching_head.parameters()), 'lr': args.satellite_lr, 'name': 'matching_head'},
    ]
    if model.dsm_head is not None:
        groups.append({'params': list(model.dsm_head.parameters()), 'lr': args.dsm_lr if args.dsm_lr is not None else args.satellite_lr, 'name': 'dsm_head'})
    if model.uav_satellite_injection is not None:
        groups.append({'params': list(model.uav_satellite_injection.parameters()), 'lr': args.injection_lr,
                       'name': 'uav_satellite_injection'})
    groups = [{**group, 'params': [p for p in group['params'] if p.requires_grad]}
              for group in groups if any(p.requires_grad for p in group['params'])]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    def schedule(step):
        warmup = min((step + 1) / max(args.warmup, 1), 1.)
        decay = .5 * (1. + math.cos(math.pi * step / max(args.steps, 1)))
        return warmup * decay
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start = 0
    best_score = float('inf')
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        load_training_state(state, model, criterion, optimizer, scheduler, args)
        start = int(state['step'])
        best_score = state.get('best_score', float('inf'))
        rng = state['rank_rng'][rank]
        torch.set_rng_state(rng['torch'].cpu())
        random.setstate(rng['python'])
        torch.cuda.set_rng_state(rng['cuda'].cpu(), device)
    step_module = (training_step_factory(model, criterion, config) if training_step_factory
                   else TrainingStep(model, criterion))
    training_step = DistributedDataParallel(step_module, device_ids=[local_rank],
                                            broadcast_buffers=False, find_unused_parameters=True)
    feature_cache.bind(model)
    dataset = TerraDataset(split['train'], frames=args.frames, stride=args.stride,
                           image_size=args.image_size, crop_max_side=args.crop_max_side,
                           crop_jitter_patches=args.crop_jitter_patches,
                           satellite_resize_range=args.satellite_resize_range, dsm=config.get('dsm'))
    sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                        collate_fn=window_batch, drop_last=True, **loader_options)
    epoch, offset = divmod(start, len(loader))
    sampler.set_epoch(epoch)
    iterator = iter(loader)
    for _ in range(offset):
        next(iterator)

    def next_window():
        nonlocal iterator, epoch
        try:
            return next(iterator)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            iterator = iter(loader)
            return next(iterator)
    progress = tqdm(range(start, args.steps), initial=start, total=args.steps,
                    desc="Terra3R", unit='step', disable=rank != 0)
    last_log_time, last_log_step = time.monotonic(), start
    cache_hits = cache_lookups = 0
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        measure = rank == 0 and ((step + 1) % args.log_every == 0 or
                                 (step + 1) % args.validate_every == 0 or step + 1 == args.steps)
        data_start = time.monotonic()
        frames = args.frames
        samples = next_window()
        data_time_ms = (time.monotonic() - data_start) * 1000
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prepared = []
            for item in samples:
                feature_paths = {'uav_features': feature_cache.key(item, 'uav'),
                                 'satellite_features': feature_cache.key(item, 'satellite')}
                sample = move(item, device)
                for key, path in feature_paths.items():
                    cached = feature_cache.get(path, device)
                    cache_lookups += 1
                    cache_hits += int(cached is not None)
                    if cached is None:
                        with torch.no_grad():
                            if key == 'uav_features':
                                cached = model.encode_images(sample['rgb'])
                            else:
                                encoder = model.satellite_encoder
                                cached = encoder.backbone((sample['satellite'][None] - encoder._mean) / encoder._std)
                        feature_cache.put(path, cached)
                    sample[key] = cached
                prepared.append(sample)
            if measure:
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                events[0].record()
            pred, losses = training_step(prepared, args.solver_calls)
            sample = prepared[-1]
            if measure:
                events[1].record()
            losses['total'].backward()
            if measure:
                events[2].record()
        loss_sums = {key: value.detach() for key, value in losses.items()}
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if measure:
            events[3].record()
            events[3].synchronize()
            now = time.monotonic()
            throughput = (step + 1 - last_log_step) * world_size * len(prepared) / (now - last_log_time)
            last_log_time, last_log_step = now, step + 1
            log = {**{key: float(value) for key, value in loss_sums.items()},
                   'windows_per_second': throughput, 'data_time_ms': data_time_ms,
                   'forward_time_ms': events[0].elapsed_time(events[1]),
                   'backward_time_ms': events[1].elapsed_time(events[2]),
                   'optimizer_time_ms': events[2].elapsed_time(events[3]),
                   'cache_hit_rate': cache_hits / max(cache_lookups, 1), **geometry_metrics(pred, sample), 'step': step+1,
                   **getattr(step_module, 'rollout_info', {}),
                   'solver_calls': args.solver_calls, 'frames': frames, 'batch_size_per_gpu': args.batch_size,
                   'learning_rates': {group['name']: group['lr'] for group in optimizer.param_groups},
                   'lr': float(optimizer.param_groups[0]['lr']), 'grad_norm': float(grad_norm),
                   'gpu_peak_bytes': torch.cuda.max_memory_allocated(device)}
            log.update(alignment_metrics(pred, sample, config.get('canonical')))
            log.update(se3_xy_trajectory_error(pred, sample))
            if model.uav_satellite_injection is not None:
                log['injection_gate'] = float(model.uav_satellite_injection.gate.tanh().detach())
            with (output / 'train.log').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'split': 'train', **log}) + '\n')
            progress.set_postfix(loss=f"{log['total']:.4f}", windows_s=f"{throughput:.2f}")
            cache_hits = cache_lookups = 0
        if (step + 1) % args.validate_every == 0 or (step + 1) == args.steps:
            local_rng = {'torch': torch.get_rng_state(), 'python': random.getstate(),
                         'cuda': torch.cuda.get_rng_state(device)}
            rank_rng = [None] * world_size
            dist.all_gather_object(rank_rng, local_rng)
            if rank != 0:
                dist.barrier()
                continue
            model.eval()
            records = []
            ablation_records = {'correct': [], 'wrong': [], 'shuffle': []}
            wrong_uav_records, donor_uav = [], None
            with torch.no_grad():
                for val_index, val in enumerate(tqdm(val_loader, desc='Validation', unit='scene', leave=False)):
                    val = move(val, device)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        val_calls = args.solver_calls
                        labels = prepare_matching(model, val, criterion) if criterion.lambda_matching else None
                        out = predict(model, val, val_calls, matching=labels)
                        result = criterion(out, val)
                        values = {key: float(value.detach()) for key, value in result.items()}
                        values.update(geometry_metrics(out, val))
                        values.update(trajectory_metrics(out, val, args.canonical_options))
                        values.update(alignment_metrics(out, val, config.get('canonical')))
                        records.append(values)
                        # Compare all three runs to the original window's ground truth.
                        def ablation_metrics(prediction):
                            losses = criterion(prediction, val)
                            return {**{key: float(value) for key, value in losses.items()},
                                    **geometry_metrics(prediction, val), **trajectory_metrics(prediction, val, args.canonical_options),
                                    **alignment_metrics(prediction, val, config.get('canonical'))}
                        ablation_records['correct'].append(values)
                        if criterion.lambda_dsm_centered:
                            if (donor_uav is not None and donor_uav[0] != val['sequence']
                                    and donor_uav[1].shape == out['uav_features'].shape):
                                wrong_uav_records.append(
                                    wrong_uav_dsm_metrics(model, val, out, donor_uav[1], val_calls))
                            donor_uav = (val['sequence'], out['uav_features'].detach())
                        shared_val = {**val, 'uav_features': out['uav_features']}
                        donor = wrong_satellite.image(val['satellite_dop_path'])
                        if donor is not None:
                            wrong_image = torch.nn.functional.interpolate(
                                donor[None].to(device), size=val['satellite'].shape[-2:],
                                mode='bilinear', align_corners=False)[0]
                            wrong_out = predict(model, {**shared_val, 'satellite': wrong_image}, val_calls,
                                                matching=labels)
                            ablation_records['wrong'].append(ablation_metrics(wrong_out))
                        # Shuffle content among spatial patch slots; positional encodings stay fixed.
                        raw = out['satellite_features']
                        generator = torch.Generator(device='cpu').manual_seed(args.seed + val_index)
                        permutation = torch.randperm(len(raw), generator=generator).to(raw.device)
                        shuffled_val = {**shared_val, 'satellite_features': raw[permutation].unsqueeze(0)}
                        shuffled_out = predict(model, shuffled_val, val_calls, matching=labels)
                        ablation_records['shuffle'].append(ablation_metrics(shuffled_out))
            model.train()
            keep_frozen_eval(model)
            validation_results = []
            val_calls = args.solver_calls
            if records:
                metrics = average_metrics(records)
                validation_results.append({'solver_calls': val_calls, **metrics})
                with (output / 'train.log').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({'split':'validation','step':step+1,
                                             'solver_calls':val_calls,**metrics}) + '\n')
                tqdm.write(f"step={step+1} solver_calls={val_calls} "
                           f"train={log['total']:.4f} val={metrics['total']:.4f}")
            ablations = {}
            for name, condition_rows in ablation_records.items():
                ablations[name] = {'windows': len(condition_rows), **average_metrics(condition_rows)}
            if criterion.lambda_dsm_centered:
                ablations['wrong_uav'] = {'windows': len(wrong_uav_records), **average_metrics(wrong_uav_records)}
            with (output / 'train.log').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'split': 'validation_satellite_ablation', 'step': step + 1,
                                         'conditions': ablations}) + '\n')
            val_dir = output / 'val'
            val_dir.mkdir(exist_ok=True)
            (val_dir / f'step_{step + 1:06d}.json').write_text(
                json.dumps({'step': step + 1, 'results': validation_results,
                            'satellite_ablation': ablations}, indent=2) + '\n')
            score = metrics['total'] if records else None
            improved = score is not None and math.isfinite(score) and score < best_score
            if improved:
                best_score = score
            save_state(output, model, criterion, optimizer, scheduler, step + 1, args,
                       rank_rng=rank_rng, best_score=best_score, best=improved)
            dist.barrier()

    dist.destroy_process_group()


if __name__ == '__main__':
    main()
