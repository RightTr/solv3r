"""Measure frozen DINO BEV agreement at GT alignment and controlled perturbations.

Example: python -m eval.check_dino_bev --config train/config/default.json --windows 20
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from dataloader import TerraDataset
from terra3r.loss.bev_visual import center_visual_features, crop_uv, sample_map, soft_splat, transform_crop_uv
from terra3r.loss.satellite import target_points
from terra3r.network import Terra3RNetwork
from terra3r.network.sah import satellite_xy_to_uv
from train.train import load_base, move


def scores(uav_features, sat_features, points, bounds, sat_grid):
    """Compare each perturbation on the same valid GT/perturbed coverage."""
    h, w = sat_grid
    uv = crop_uv(satellite_xy_to_uv(points[:, :2], bounds), bounds)
    inside = ((uv >= 0) & (uv <= 1)).all(-1)
    uv, uav_features = uv[inside], uav_features[inside]
    if not len(uv):
        return {}
    sat = F.normalize(sat_features.float(), dim=-1).reshape(1, h, w, -1).permute(0, 3, 1, 2)
    uav = F.normalize(uav_features.float(), dim=-1)
    base, base_cov = soft_splat(uav, uv, h, w)
    center = uv.mean(0)
    span = bounds[2:] - bounds[:2]
    perturbations = {'xy_2patch': uv + uv.new_tensor((2 / w, 0))}
    for degrees in (-30, -20, -15, -10, 10, 15, 20, 30):
        perturbations[f'yaw_{degrees:+d}deg'] = transform_crop_uv(uv, center, span, yaw_degrees=degrees)
    for factor in (.8, .9, 1.1, 1.2, 1.25, 1.3):
        perturbations[f'scale_{factor:g}'] = transform_crop_uv(uv, center, span, scale=factor)
    result = {}
    target = F.normalize(sample_map(sat, uv), dim=-1)
    reference = F.normalize(sample_map(base, uv), dim=-1)
    base_valid = sample_map(base_cov, uv)[:, 0] >= .01
    for name, shifted in perturbations.items():
        shared = base_valid & ((shifted >= 0) & (shifted <= 1)).all(-1)
        if shared.any():
            negative = F.normalize(sample_map(sat, shifted[shared]), dim=-1)
            ref_score = (reference[shared] * target[shared]).sum(-1)
            neg_score = (reference[shared] * negative).sum(-1)
            result['satellite_' + name] = {
                'points': int(shared.sum()), 'gt_similarity': float(ref_score.mean()),
                'shift_similarity': float(neg_score.mean()),
                'gt_better_fraction': float((ref_score > neg_score).float().mean()),
                'gap_mean': float((ref_score - neg_score).mean()),
                'gap_std': float((ref_score - neg_score).std(unbiased=False))}
        bev, coverage = soft_splat(uav, shifted, h, w)
        valid = base_valid & (sample_map(coverage, uv)[:, 0] >= .01)
        if valid.any():
            perturbed = F.normalize(sample_map(bev, uv[valid]), dim=-1)
            ref_score = (reference[valid] * target[valid]).sum(-1)
            pert_score = (perturbed * target[valid]).sum(-1)
            result[name] = {'points': int(valid.sum()), 'gt_similarity': float(ref_score.mean()),
                            'perturbed_similarity': float(pert_score.mean()),
                            'gt_better_fraction': float((ref_score > pert_score).float().mean()),
                            'gap_mean': float((ref_score - pert_score).mean()),
                            'gap_std': float((ref_score - pert_score).std(unbiased=False))}
    for magnitude in (2, 4, 8, 16):
        for axis, shift in [('x_plus', (magnitude / w, 0)), ('x_minus', (-magnitude / w, 0)),
                            ('y_plus', (0, magnitude / h)), ('y_minus', (0, -magnitude / h))]:
            shifted = uv + uv.new_tensor(shift)
            valid = base_valid & ((shifted >= 0) & (shifted <= 1)).all(-1)
            if valid.any():
                negative = F.normalize(sample_map(sat, shifted[valid]), dim=-1)
                ref_score = (reference[valid] * target[valid]).sum(-1)
                neg_score = (reference[valid] * negative).sum(-1)
                result[f'shift_{magnitude}_{axis}'] = {
                    'points': int(valid.sum()), 'gt_similarity': float(ref_score.mean()),
                    'shift_similarity': float(neg_score.mean()),
                    'gt_better_fraction': float((ref_score > neg_score).float().mean()),
                    'gap_mean': float((ref_score - neg_score).mean()),
                    'gap_std': float((ref_score - neg_score).std(unbiased=False))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='train/config/default.json')
    parser.add_argument('--windows', type=int, default=20)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    split = json.loads(Path(config['paths']['split']).read_text())
    opt = config['train']
    dataset = TerraDataset(split['val'], frames=opt['frames'], stride=config['validation']['val_stride'],
                           image_size=opt['image_size'], crop_max_side=opt['crop_max_side'])
    model = Terra3RNetwork(**config.get('model', {}))
    load_base(model, config['paths']['checkpoint'])
    model = model.to(args.device).eval()
    results = []
    with torch.no_grad():
        for index in range(min(args.windows, len(dataset))):
            sample = move(dataset[index], args.device)
            uav = model.encode_images(sample['rgb'])
            encoder = model.satellite_encoder
            satellite = encoder.backbone((sample['satellite'][None] - encoder._mean) / encoder._std)[0]
            uav, satellite = center_visual_features(uav, satellite)
            points, valid = target_points(sample)
            uh, uw = sample['rgb'].shape[-2] // model.patch_size, sample['rgb'].shape[-1] // model.patch_size
            points = F.interpolate(torch.nan_to_num(points).permute(0, 3, 1, 2), size=(uh, uw),
                                   mode='bilinear', align_corners=False).permute(0, 2, 3, 1).reshape(-1, 3)
            valid = F.interpolate(valid[:, None].float(), size=(uh, uw), mode='bilinear',
                                  align_corners=False).reshape(-1) > .999
            sh, sw = sample['satellite'].shape[-2] // model.patch_size, sample['satellite'].shape[-1] // model.patch_size
            sat_map = satellite.reshape(sh, sw, -1).permute(2, 0, 1).unsqueeze(0).float()
            for name, factor in (('coarse', 4), ('medium', 2), ('fine', 1)):
                lh, lw = (sh + factor - 1) // factor, (sw + factor - 1) // factor
                level = sat_map if factor == 1 else F.interpolate(sat_map, size=(lh, lw), mode='area')
                level = level.permute(0, 2, 3, 1).reshape(-1, satellite.shape[-1])
                results.append({'window': index, 'scale': name,
                    'metrics': scores(uav.reshape(-1, uav.shape[-1])[valid], level, points[valid],
                                      sample['satellite_bounds'], (lh, lw))})
    summary = {}
    for scale in ('coarse', 'medium', 'fine'):
        records = [row for row in results if row['scale'] == scale]
        names = sorted({name for row in records for name in row['metrics']})
        summary[scale] = {name: {'windows': len(rows),
            'mean_gt_better_fraction': sum(r['gt_better_fraction'] for r in rows) / len(rows),
            'mean_gt_similarity': sum(r['gt_similarity'] for r in rows) / len(rows),
            'mean_gap': sum(r['gap_mean'] for r in rows) / len(rows),
            'mean_within_window_gap_std': sum(r['gap_std'] for r in rows) / len(rows),
            'mean_other_similarity': sum(r.get('perturbed_similarity', r.get('shift_similarity')) for r in rows) / len(rows)}
            for name in names if (rows := [row['metrics'][name] for row in records if name in row['metrics']])} 
    print(json.dumps({'summary': summary, 'windows': results}, indent=2))


if __name__ == '__main__':
    main()
