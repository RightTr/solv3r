"""Fine-tune the recurrent SAH on overlapping MovingDrone windows."""
import argparse
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataloader import TerraDataset
from roma import GRMInitializer
from terra3r.loss.geometry import masked_mean
from terra3r.loss.satellite import target_points
from terra3r.network import Terra3RNetwork
from terra3r.network.cameras import pose_enc_to_extri_intri
from terra3r.network.sah import project_to_satellite, satellite_xy_to_uv, transform_alignment
from .train import load_base, move, rollout


def similarity_transform(source, target):
    """Fit predicted overlap cameras to the first window, without GT."""
    source, target = source.float(), target.float()
    a, b = source.mean(0), target.mean(0)
    x, y = source - a, target - b
    variance = x.square().sum()
    if variance < 1e-10:
        raise ValueError('Cannot align windows with coincident predicted cameras')
    u, singular, vh = torch.linalg.svd(x.T @ y)
    sign = torch.ones(3, device=x.device, dtype=x.dtype)
    sign[-1] = torch.det(u @ vh)
    rotation = (u * sign) @ vh
    scale = (singular * sign).sum() / variance
    return scale, rotation, b - scale * (a @ rotation)


def alignment_loss(phi, geometry, bounds):
    camera, points, gt_camera, gt_points, valid = geometry
    camera_gt = satellite_xy_to_uv(gt_camera[:, :2], bounds)
    camera_pred = project_to_satellite(camera, phi)
    cam_mask = torch.isfinite(camera_pred).all(-1) & torch.isfinite(camera_gt).all(-1)
    camera_loss = masked_mean(F.smooth_l1_loss(camera_pred, torch.nan_to_num(camera_gt),
                                               beta=.01, reduction='none').mean(-1), cam_mask)
    pred = project_to_satellite(torch.nan_to_num(points), phi)
    target = satellite_xy_to_uv(torch.nan_to_num(gt_points[..., :2]), bounds)
    valid = valid & torch.isfinite(points).all(-1) & torch.isfinite(gt_points).all(-1)
    point_loss = masked_mean(F.smooth_l1_loss(pred, target, beta=.01, reduction='none').mean(-1), valid)
    return camera_loss + point_loss


def slice_window(sample, start, size):
    per_frame = ('rgb', 'depth', 'K', 'poses', 'absolute_poses', 'frame_ids', 'timestamps')
    return {key: value[start:start + size] if key in per_frame else value
            for key, value in sample.items()}


@torch.no_grad()
def window_features(model, initializer, sample, sat, calls):
    images = sample['rgb']
    _, _, h, w = images.shape
    initial = initializer(sample, images.device)
    x0 = torch.cat((model.view_tokens(len(images)), model.encode_images(images)), 1).float()
    pos = model.rope_positions(len(images), h, w, images.device)
    z, sat = rollout(model, x0, pos, sat, (h // model.patch_size, w // model.patch_size),
                     calls, match_initial=initial)
    pred = model.decode(z, h, w, pos, sat)
    poses = pose_enc_to_extri_intri(pred['pose_enc'].float())[0]
    return z.detach(), sat, poses[:, :3, 3], pred['world_points'].float()


def perturb_phi(phi, amount):
    noise = torch.randn(4, device=phi.device) * amount
    c, s = noise[0].cos(), noise[0].sin()
    yaw = torch.stack((phi[3] * c - phi[4] * s, phi[4] * c + phi[3] * s))
    return torch.cat((phi[:3], yaw, phi[5:6] + noise[1:2], phi[6:8] + noise[2:4]))


def stream_loss(model, initializer, sample, cfg, training):
    size, stride = cfg['window_size'], cfg['window_stride']
    sat = model.encode_satellite(sample['satellite'][None])
    state, history, previous_cameras = None, [], None
    losses, components = [], []
    for index in range(cfg['unroll_windows']):
        window = slice_window(sample, index * stride, size)
        z, sat, cameras, points = window_features(model, initializer, window, sat, cfg['solver_calls'])
        if previous_cameras is not None:
            overlap = size - stride
            scale, rotation, translation = similarity_transform(cameras[:overlap], previous_cameras[-overlap:])
            cameras = scale * (cameras @ rotation) + translation
            points = scale * (points @ rotation) + translation
        previous_cameras = cameras
        gt_points, valid = target_points(window)
        sample_step = cfg['point_stride']
        geometry = (cameras, points[:, ::sample_step, ::sample_step],
                    window['absolute_poses'][:, :3, 3].float(),
                    gt_points[:, ::sample_step, ::sample_step], valid[:, ::sample_step, ::sample_step])
        read_state = state
        if state is not None:
            phi = state['phi']
            if training and random.random() < cfg['perturb_probability']:
                phi = perturb_phi(phi, cfg['perturb_std'])
            read_state = {'phi': transform_alignment(phi, scale, rotation, translation)}
        mask = torch.ones(size, device=z.device, dtype=torch.bool)
        if index:
            mask[:size - stride] = False
        output, local_state = model.sah.stream(z, sat, read_state, mask)
        if index:
            inverse_scale = scale.reciprocal()
            inverse_rotation = rotation.T
            inverse_translation = -inverse_scale * (translation @ inverse_rotation)
            phi = transform_alignment(local_state['phi'], inverse_scale, inverse_rotation, inverse_translation)
        else:
            phi = local_state['phi']
        state = {'phi': phi}
        current = alignment_loss(phi, geometry, sample['satellite_bounds'])
        past = (torch.stack([alignment_loss(phi, item, sample['satellite_bounds'])
                             for item in history]).mean() if history else current.new_zeros(()))
        losses.append(current + cfg['history_weight'] * past)
        components.append((current.detach(), past.detach()))
        # Only new frames are retained; overlapping anchors are not duplicated.
        history.append(tuple(value[mask] for value in geometry))
    return torch.stack(losses).mean(), torch.stack([torch.stack(item) for item in components]).mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='train/config/streaming_sah.json')
    parser.add_argument('--init', help='offline Stage 2 or v2 joint checkpoint')
    parser.add_argument('--resume', help='resume a Stage 4 checkpoint')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    device = torch.device(cfg['device'])
    split = json.loads(Path(cfg['split']).read_text())
    frames = cfg['window_size'] + (cfg['unroll_windows'] - 1) * cfg['window_stride']
    def dataset(paths, stride):
        return TerraDataset(paths, frames=frames, stride=stride, image_size=cfg['image_size'],
                            crop_max_side=cfg['crop_max_side'])
    train_loader = DataLoader(dataset(split['train'], cfg['stride']), batch_size=None, shuffle=True)
    val_loader = DataLoader(dataset(split['val'], cfg['val_stride']), batch_size=None)
    model = Terra3RNetwork(enable_grm=True, grm=cfg['model']['grm'])
    load_base(model, cfg['base_checkpoint'])
    source = torch.load(args.resume or args.init or cfg['init'], map_location='cpu', weights_only=False)
    weights = {k.replace('block.geom.', 'block.grm.', 1): v for k, v in source['model'].items()}
    weights.pop('sah.pool_query', None)
    old_history = ('sah.history_slots', 'sah.history_read.', 'sah.history_modulation.',
                   'sah.memory_write.', 'sah.memory_gate')
    weights = {k: v for k, v in weights.items() if not k.startswith(old_history)}
    if 'sah.recurrent_delta_head.weight' in weights:
        if args.resume:
            raise ValueError('Previous recurrent architecture cannot be resumed; use --init for a new run')
        weights.pop('sah.recurrent_delta_head.weight')
        weights.pop('sah.recurrent_delta_head.bias')
    info = model.load_state_dict(weights, strict=False)
    new_prefixes = ('sah.recurrent_delta_head.',)
    missing = [key for key in info.missing_keys if not key.startswith(new_prefixes)]
    if missing or info.unexpected_keys:
        raise RuntimeError(f'Offline checkpoint mismatch: missing={missing}, unexpected={info.unexpected_keys}')
    model.requires_grad_(False)
    for name, parameter in model.named_parameters():
        if name.startswith(new_prefixes):
            parameter.requires_grad_(True)
    model = model.to(device).eval()
    initializer = GRMInitializer(**cfg['roma_teacher'], device=device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg['lr'])
    start = 0
    if args.resume:
        optimizer.load_state_dict(source['optimizer'])
        start = source['step']
        torch.set_rng_state(source['torch_rng'].cpu())
        random.setstate(source['python_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(source['cuda_rng'])
    output = Path(cfg['output']); output.mkdir(parents=True, exist_ok=True)
    iterator = iter(train_loader)
    for step in tqdm(range(start, cfg['steps']), initial=start, total=cfg['steps'], desc='Streaming SAH'):
        try:
            sample = next(iterator)
        except StopIteration:
            iterator = iter(train_loader); sample = next(iterator)
        sample = move(sample, device)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = stream_loss(model, initializer, sample, cfg, training=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), cfg['grad_clip'])
        optimizer.step()
        log = {'step': step + 1, 'loss': float(loss.detach()),
               'current_uv': float(parts[0]), 'history_uv': float(parts[1])}
        with (output / 'train.log').open('a') as handle:
            handle.write(json.dumps({'split': 'train', **log}) + '\n')
        if (step + 1) % cfg['validate_every'] == 0 or step + 1 == cfg['steps']:
            values = []
            with torch.no_grad():
                for i, val in enumerate(val_loader):
                    if i >= cfg['val_max_windows']:
                        break
                    result, _ = stream_loss(model, initializer, move(val, device), cfg, training=False)
                    values.append(float(result))
            with (output / 'train.log').open('a') as handle:
                handle.write(json.dumps({'split': 'validation', 'step': step + 1,
                                         'loss': sum(values) / len(values)}) + '\n')
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'step': step + 1, 'torch_rng': torch.get_rng_state(),
                        'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                        'python_rng': random.getstate()}, output / 'latest.pt')


if __name__ == '__main__':
    main()
