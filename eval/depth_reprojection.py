"""Compare Z-depth and ray-distance hypotheses using cross-frame GT reprojection.

This measures sampled forward reprojection consistency, not a definitive proof:
occlusion, moving objects, depth/RGB timing, poses and intrinsics can affect it.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from train.train_solv3r import GeometryDataset


def reprojection(depth, poses, K, hypothesis, pixel_stride):
    h, w = depth.shape[-2:]
    y, x = torch.meshgrid(torch.arange(0, h, pixel_stride, device=depth.device),
                          torch.arange(0, w, pixel_stride, device=depth.device), indexing='ij')
    pixels = torch.stack((x, y, torch.ones_like(x)), -1).float()
    results = []
    for index in range(len(depth) - 1):
        source = depth[index, ::pixel_stride, ::pixel_stride]
        source_rays = torch.einsum('ij,hwj->hwi', torch.linalg.inv(K[index]), pixels)
        z = source / source_rays.norm(dim=-1) if hypothesis == 'ray' else source
        source_points = source_rays * z[..., None]
        transform = torch.linalg.inv(poses[index + 1]) @ poses[index]
        target_points = source_points @ transform[:3, :3].T + transform[:3, 3]
        target_z = target_points[..., 2]
        projected = target_points @ K[index + 1].T
        uv = projected[..., :2] / projected[..., 2:3].clamp_min(1e-8)
        grid = torch.stack((uv[..., 0] * 2 / (w - 1) - 1, uv[..., 1] * 2 / (h - 1) - 1), -1)
        measured = F.grid_sample(depth[index + 1][None, None], grid[None], mode='nearest',
                                 padding_mode='zeros', align_corners=True)[0, 0]
        # Nearest-neighbour sampling selects this target pixel and its associated ray.
        target_pixels = torch.cat((uv.round(), torch.ones_like(uv[..., :1])), -1)
        target_rays = torch.einsum('ij,hwj->hwi', torch.linalg.inv(K[index + 1]), target_pixels)
        observed_z = measured / target_rays.norm(dim=-1) if hypothesis == 'ray' else measured
        valid = ((source > 0) & (target_z > 0) & (measured > 0) & torch.isfinite(target_z) &
                 torch.isfinite(observed_z) & torch.isfinite(uv).all(-1) &
                 (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1))
        if valid.any():
            errors = ((target_z - observed_z).abs() / observed_z.clamp_min(1e-8))[valid]
            results.append(errors.cpu())
    if not results:
        return {'valid_samples': 0}
    errors = torch.cat(results)
    return {'valid_samples': len(errors), 'median_relative_error': float(errors.median()),
            'p90_relative_error': float(torch.quantile(errors, .9)),
            'fraction_within_5_percent': float((errors < .05).float().mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='train/config/solv3r.json')
    parser.add_argument('--split', choices=('train', 'val'), default='val')
    parser.add_argument('--windows', type=int, default=3)
    parser.add_argument('--pixel-stride', type=int, default=4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    split = json.loads(Path(config['paths']['split']).read_text())
    train = config['train']
    stride = config['validation']['val_stride'] if args.split == 'val' else train['stride']
    dataset = GeometryDataset(split[args.split], train['frames'], stride, train['image_size'])
    count = min(args.windows, len(dataset))
    if not count:
        raise ValueError('No windows found for the selected split')
    records = []
    for index in torch.linspace(0, len(dataset) - 1, count).round().long().tolist():
        sample = dataset[index]
        depth, poses, K = (sample[k].to(args.device) for k in ('depth', 'poses', 'K'))
        records.append({'sequence': sample['sequence'], 'frame_ids': sample['frame_ids'].tolist(),
                        'z_depth_hypothesis': reprojection(depth, poses, K, 'z', args.pixel_stride),
                        'ray_distance_hypothesis': reprojection(depth, poses, K, 'ray', args.pixel_stride)})
    dataset.close()
    result = json.dumps({'note': __doc__, 'windows': records}, indent=2, allow_nan=False)
    print(result)
    if args.output:
        Path(args.output).write_text(result + '\n')


if __name__ == '__main__':
    main()
