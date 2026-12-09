"""Inspect GT geometry against the exact Terra3R/DVLT loss without running a model.

Example: python -m eval.geometry_oracle --split val --windows 3
Each depth interpretation is self-consistent by construction: a low oracle loss
alone does not establish whether the source depth is Z depth or ray distance.
"""
import argparse
import json
from pathlib import Path

import torch

from dvlt.common.rays import compute_world_rays
from dvlt.model_components.pose_encoding import extri_intri_to_pose_enc
from train.train_solv3r import GeometryDataset
from terra3r.loss.geometry import geometry_loss


def inspect(sample, depth_kind):
    depth = sample['depth'].float()
    poses = sample['poses'].float()
    K = sample['K'].float().clone()
    n, h, w = depth.shape
    mask = sample['depth_mask'] & torch.isfinite(depth) & (depth > 0)
    y, x = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing='ij')
    pixels = torch.stack((x, y, torch.ones_like(x)), -1).float()
    camera_rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(K), pixels)
    ray_factor = camera_rays.norm(dim=-1)
    zdepth = torch.where(mask, depth / ray_factor if depth_kind == 'ray' else depth, 0.)
    # Match geometry_loss's pixel-center convention exactly.
    K[:, 0, 2] += .5
    K[:, 1, 2] += .5
    rays = compute_world_rays(poses[None], K[None], h, w)[0]
    points = rays[..., 3:] + rays[..., :3] * zdepth[..., None]
    independent = torch.einsum('nij,nhwj->nhwi', poses[:, :3, :3], camera_rays * zdepth[..., None])
    independent = independent + poses[:, None, None, :3, 3]
    pose_enc = extri_intri_to_pose_enc(poses[None], K[None], (h, w))[0]
    outputs = {'world_points': points, 'world_points_conf': torch.ones_like(zdepth),
               'depth': zdepth[..., None], 'depth_conf': torch.ones_like(zdepth),
               'rays': rays, 'pose_enc': pose_enc}
    target = {**sample, 'depth': zdepth}
    losses = geometry_loss(outputs, target)
    diff = (points - independent).norm(dim=-1)
    return {'oracle_loss': {k: float(v) for k, v in losses.items()},
            'unprojection_max_abs_m': float(diff[mask].max()),
            'median_input_to_z_ratio': float((depth[mask] / zdepth[mask]).median()),
            'edge_input_to_z_ratio_p95': float(torch.quantile(ray_factor[mask], .95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='train/config/solv3r.json')
    parser.add_argument('--split', choices=('train', 'val'), default='val')
    parser.add_argument('--windows', type=int, default=3)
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
    indices = torch.linspace(0, len(dataset) - 1, count).round().long().tolist()
    records = []
    for index in indices:
        sample = dataset[index]
        sample = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in sample.items()}
        if not sample['depth_mask'].any():
            raise ValueError(f'No valid depth in window {index}')
        records.append({'sequence': sample['sequence'], 'frame_ids': sample['frame_ids'].cpu().tolist(),
                        'valid_depth_fraction': float(sample['depth_mask'].float().mean()),
                        'z_depth_hypothesis': inspect(sample, 'z'),
                        'ray_distance_hypothesis': inspect(sample, 'ray')})
    dataset.close()
    result = {'note': 'Both hypotheses are self-consistent oracles; neither validates the source depth convention.',
              'windows': records}
    result = json.dumps(result, indent=2, allow_nan=False)
    print(result)
    if args.output:
        Path(args.output).write_text(result + '\n')


if __name__ == '__main__':
    main()
