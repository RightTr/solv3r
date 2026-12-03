"""Inspect satellite memory over solver calls on one UAV window.

Run from the repository root, for example:
  python -m eval.terra_memory --checkpoint /path/to/step9000.pt --sequence /path/to/tile
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataloader import TerraDataset
from roma import GRMInitializer
from terra3r.loss.satellite import target_points
from terra3r.network import Terra3RNetwork
from eval.terra_ablation import PooledSatelliteAlignmentHead
from train.train import geographic_errors, move, scale_metrics


def heatmaps(values, image, footprint, title, path):
    count = len(values)
    columns = min(4, count)
    rows = math.ceil(count / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows), squeeze=False,
                             constrained_layout=True)
    vmax = max(float(values.max()), 1e-12)
    for index, ax in enumerate(axes.flat):
        if index >= count:
            ax.axis('off')
            continue
        ax.imshow(image)
        heat = ax.imshow(values[index], cmap='inferno', vmin=0, vmax=vmax, alpha=.58,
                         extent=(-.5, image.shape[1] - .5, image.shape[0] - .5, -.5),
                         interpolation='nearest')
        if len(footprint):
            ax.scatter(footprint[:, 0], footprint[:, 1], s=.4, c='cyan', alpha=.35, rasterized=True)
        ax.set_title(f'Call {index + 1}'); ax.axis('off')
    fig.colorbar(heat, ax=axes.ravel().tolist(), shrink=.7, label='L2 norm (shared scale)')
    fig.suptitle(title + ' · cyan: GT visible surface')
    fig.savefig(path, dpi=150); plt.close(fig)


def summarize(memory, static):
    update = memory[1:] - memory[:-1]
    scale = static.norm().clamp_min(1e-12)
    directions = [None]
    for current, previous in zip(update[1:], update[:-1]):
        if current.norm() == 0 or previous.norm() == 0:
            directions.append(None)
        else:
            directions.append(float(F.cosine_similarity(current.flatten(), previous.flatten(), dim=0).clamp(-1, 1)))
    return {'update_over_static': (update.flatten(1).norm(dim=1) / scale).tolist(),
            'memory_over_static': (memory[1:].flatten(1).norm(dim=1) / scale).tolist(),
            'update_cosine': directions}


def save_curves(metrics, path):
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True, constrained_layout=True)
    for ax, (key, label) in zip(axes, (('update_over_static', '||ΔM|| / ||S||'),
                                       ('memory_over_static', '||M|| / ||S||'),
                                       ('update_cosine', 'Adjacent update cosine'))):
        ax.plot(range(1, len(metrics[key]) + 1),
                [float('nan') if x is None else x for x in metrics[key]], marker='o')
        ax.set_ylabel(label); ax.grid(alpha=.3)
    axes[-1].set_xlabel('Solver call')
    fig.savefig(path, dpi=150); plt.close(fig)


def gt_footprint(sample):
    points, valid = target_points(sample)
    points, valid = points[:, ::14, ::14, :2], valid[:, ::14, ::14]
    points = points[valid]
    bounds = sample['satellite_bounds']
    h, w = sample['satellite'].shape[-2:]
    xy = torch.stack(((points[:, 0] - bounds[0]) / (bounds[2] - bounds[0]) * (w - 1),
                      (bounds[3] - points[:, 1]) / (bounds[3] - bounds[1]) * (h - 1)), -1)
    valid = torch.isfinite(xy).all(-1) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    return xy[valid].float().cpu().numpy()


def satellite_variant(sample, condition, wrong_dop):
    if condition == 'correct':
        return sample
    result = dict(sample)
    satellite = sample['satellite']
    height, width = satellite.shape[-2:]
    if condition == 'wrong':
        with Image.open(wrong_dop) as image:
            if image.width < width or image.height < height:
                raise ValueError('Wrong DOP is smaller than the correct satellite crop')
            left, top = (image.width - width) // 2, (image.height - height) // 2
            crop = np.array(image.crop((left, top, left + width, top + height)).convert('RGB'), copy=True)
        result['satellite'] = torch.from_numpy(crop).permute(2, 0, 1).float() / 255
    else:
        patch = 14
        if height % patch or width % patch:
            raise ValueError('Satellite crop must be divisible into 14-pixel patches')
        rows, cols = height // patch, width // patch
        tiles = satellite.reshape(3, rows, patch, cols, patch).permute(1, 3, 0, 2, 4)
        order = torch.from_numpy(np.random.default_rng(42).permutation(rows * cols))
        result['satellite'] = tiles.reshape(rows * cols, 3, patch, patch)[order].reshape(
            rows, cols, 3, patch, patch).permute(2, 0, 3, 1, 4).reshape(3, height, width).contiguous()
    return result


def save_ablation(root):
    conditions = ('correct', 'wrong', 'shuffled')
    records = {name: json.loads((root / name / 'summary.json').read_text()) for name in conditions}
    first = records['correct']
    summary = {'checkpoint': first['checkpoint'], 'checkpoint_step': first['checkpoint_step'],
               'sequence': first['sequence'], 'frame_ids': first['frame_ids'],
               'alignment': 'direct SAH, no GT fit', 'conditions': records}
    (root / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for name in conditions:
        record = records[name]
        memory = record['metrics']['memory_over_static']
        axes[0].plot(range(1, len(memory) + 1), memory, marker='o', label=name)
        compare = record['fixed_final_uav_memory_comparison']
        steps = sorted(int(step) for step in compare)
        axes[1].plot(steps, [compare[str(step)]['camera_xy_error_m'] for step in steps],
                     marker='o', label=name)
    axes[0].set(xlabel='Solver call', ylabel='||Memory|| / ||Static||', title='Memory accumulation')
    axes[1].set(xlabel='Memory from call', ylabel='Camera XY error (m)',
                title='Fixed final UAV state, swapped Memory')
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    fig.savefig(root / 'ablation.png', dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--sequence', required=True)
    p.add_argument('--config', default='train/config/long_16.json')
    p.add_argument('--start-frame', type=int, default=0)
    p.add_argument('--frame-step', type=int, default=1)
    p.add_argument('--calls', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default='experiments/memory_diagnostic')
    p.add_argument('--condition', choices=('correct', 'wrong', 'shuffled', 'all'), default='correct')
    p.add_argument('--wrong-dop', default='/mnt/Data/RIght/MovingDrone_Tiles/airport10/tile04/dop.jpg')
    p.add_argument('--view', type=int, default=0)
    p.add_argument('--patch-y', type=int, default=0)
    p.add_argument('--patch-x', type=int, default=0)
    args = p.parse_args()
    if args.condition == 'all':
        root = Path(args.out)
        root.mkdir(parents=True, exist_ok=True)
        for name in ('correct', 'wrong', 'shuffled'):
            subprocess.run([sys.executable, '-m', 'eval.terra_memory', *sys.argv[1:],
                            '--condition', name, '--out', str(root / name)], check=True)
        save_ablation(root)
        print(f'Saved satellite-memory ablation to {root}')
        return
    config = json.loads(Path(args.config).read_text())
    device = torch.device(args.device)
    data = TerraDataset([args.sequence], frames=8, stride=1, frame_step=args.frame_step,
                        image_size=config['train']['image_size'], crop_max_side=config['train']['crop_max_side'])
    index = next(i for i, (_, ids) in enumerate(data.dataset.index) if ids[0] == args.start_frame)
    sample_cpu = satellite_variant(data[index], args.condition, args.wrong_dop)
    sample = move(sample_cpu, device)
    mc = config['model']
    model = Terra3RNetwork(enable_grm=True, grm={**mc['grm'], **config['stages']['2'].get('grm', {})})
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    weights = {key.replace('block.geom.', 'block.grm.', 1): value for key, value in checkpoint['model'].items()}
    if 'sah.pool_query' in weights:
        model.sah = PooledSatelliteAlignmentHead(embed_dim=model.embed_dim)
    model.load_state_dict(weights, strict=True)
    model = model.to(device).eval()
    initializer = GRMInitializer(**config['roma_teacher'], device=device)
    output = Path(args.out); output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        images = sample['rgb']; _, _, height, width = images.shape
        matching = initializer(sample, device)
        x0 = torch.cat((model.view_tokens(len(images)), model.encode_images(images)), 1).float()
        pos = model.rope_positions(len(images), height, width, device)
        sat = model.encode_satellite(sample['satellite'][None])
        sat = model.block.initialize_match(matching, sat)
        memory = [sat['memory'].float().cpu().clone()]
        z = x0.clone()
        for step in range(args.calls):
            sat['capture_spatial'] = step == args.calls - 1
            z, sat = model.block(z, x0, pos, sat, (height // model.patch_size, width // model.patch_size),
                                 model.patch_start_idx)
            memory.append(sat['memory'].float().cpu().clone())
        memory = torch.stack(memory)
        static = sat['static'].float().cpu()
        grid = sat['grid_size']
        torch.save({'memory': memory, 'static': static, 'grid_size': grid,
                    'condition': args.condition,
                    'satellite': sample_cpu['satellite'], 'frame_ids': sample_cpu['frame_ids'],
                    'satellite_bounds': sample_cpu['satellite_bounds'],
                    'checkpoint': args.checkpoint, 'checkpoint_step': checkpoint.get('step')},
                   output / 'memory_steps.pt')
        # Hold final UAV state fixed while changing only the satellite memory.
        comparisons = {}
        for step in sorted({0, min(4, args.calls), min(8, args.calls), args.calls}):
            current = {**sat, 'memory': memory[step].to(device=device, dtype=sat['memory'].dtype)}
            pred = model.decode(z, height, width, pos, current)
            phi = pred['geo_state']['phi'].float()
            comparisons[str(step)] = {'yaw_radians': float(torch.atan2(phi[4], phi[3])),
                                      'phi': phi.cpu().tolist(),
                                      **geographic_errors(pred, sample), **scale_metrics(pred, sample)}
        patch_w = width // model.patch_size
        query_index = args.patch_y * patch_w + args.patch_x
        query = sat['read_query'][args.view:args.view + 1, query_index:query_index + 1]
        keys = sat['read_satellite'].unsqueeze(0)
        _, attention = model.block.grm.read(query, keys, keys, need_weights=True)
        attention = attention[0, 0].float().cpu().reshape(grid).numpy()
        gt_points, valid = target_points(sample)
        py = min(args.patch_y * model.patch_size + model.patch_size // 2, height - 1)
        px = min(args.patch_x * model.patch_size + model.patch_size // 2, width - 1)
        point = gt_points[args.view, py, px, :2]
        bounds = sample['satellite_bounds']; sh, sw = sample['satellite'].shape[-2:]
        gt_pixel = ((float((point[0] - bounds[0]) / (bounds[2] - bounds[0]) * (sw - 1)),
                     float((bounds[3] - point[1]) / (bounds[3] - bounds[1]) * (sh - 1)))
                    if valid[args.view, py, px] else None)
        footprint = gt_footprint(sample)
    image = sample_cpu['satellite'].permute(1, 2, 0).numpy()
    delta = (memory[1:] - memory[:-1]).norm(dim=-1).reshape(-1, *grid).numpy()
    strength = memory[1:].norm(dim=-1).reshape(-1, *grid).numpy()
    heatmaps(delta, image, footprint, 'Memory update', output / 'memory_update.png')
    heatmaps(strength, image, footprint, 'Memory strength', output / 'memory_strength.png')
    metrics = summarize(memory, static)
    save_curves(metrics, output / 'memory_curves.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    axes[0].imshow(sample_cpu['rgb'][args.view].permute(1, 2, 0).numpy())
    axes[0].add_patch(plt.Rectangle((args.patch_x * model.patch_size, args.patch_y * model.patch_size),
                                     model.patch_size, model.patch_size, fill=False, color='red', linewidth=2))
    axes[0].set_title('UAV query patch'); axes[0].axis('off')
    axes[1].imshow(image)
    axes[1].imshow(attention, cmap='inferno', alpha=.6, extent=(-.5, image.shape[1] - .5, image.shape[0] - .5, -.5))
    if gt_pixel is not None:
        axes[1].scatter(*gt_pixel, c='cyan', marker='x', s=70, label='GT patch center')
        axes[1].legend()
    axes[1].set_title('Final-call read attention (head mean)'); axes[1].axis('off')
    fig.savefig(output / 'read_attention.png', dpi=150); plt.close(fig)
    summary = {'checkpoint': args.checkpoint, 'checkpoint_step': checkpoint.get('step'),
               'condition': args.condition,
               'wrong_dop': args.wrong_dop if args.condition == 'wrong' else None,
               'shuffle_seed': 42 if args.condition == 'shuffled' else None,
               'sequence': args.sequence, 'frame_ids': sample_cpu['frame_ids'].tolist(),
               'grid_size': list(grid), 'memory_update_enabled': model.block.grm.memory_update,
               'metrics': metrics, 'fixed_final_uav_memory_comparison': comparisons,
               'read_query': {'view': args.view, 'patch_y': args.patch_y, 'patch_x': args.patch_x,
                              'gt_pixel': gt_pixel}}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f'Saved memory diagnostics to {output}')


if __name__ == '__main__':
    main()
