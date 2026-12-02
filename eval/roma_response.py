"""Render one resized RoMa UAV-to-satellite coarse response map."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from dataloader import TerraDataset
from roma.coarse_matcher import RoMaCoarseMatcher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', default='/mnt/Data/RIght/MovingDrone_Tiles/potsdamerplatz11/tile01')
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--frame-offset', type=int, default=0)
    parser.add_argument('--frame-step', type=int, default=8)
    parser.add_argument('--satellite-size', type=int, default=518)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', default='experiments/roma_response.png')
    args = parser.parse_args()

    sample = TerraDataset([args.sequence], frames=8, stride=24, frame_step=args.frame_step)[args.window]
    device = torch.device(args.device)
    model = RoMaCoarseMatcher('/home/pi/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth',
                              'checkpoints/matchanything_roma/matchanything_roma.ckpt').to(device).eval()
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    sat_rgb = sample['satellite'][None].to(device)
    sat_rgb = F.interpolate(sat_rgb, size=(args.satellite_size, args.satellite_size),
                             mode='bilinear', align_corners=False)
    sat_normalized = (sat_rgb - mean) / std
    frame_idx = min(max(args.frame_offset, 0), len(sample['rgb']) - 1)
    uav_rgb = sample['rgb'][frame_idx:frame_idx + 1].to(device)
    uav_normalized = (uav_rgb - mean) / std

    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        target = model.encode_target(sat_normalized)
        features = model.project_image(uav_normalized)
        gp = model.gp(features, target)
        _, _, grid_h, grid_w = gp.shape
        tokens = torch.cat((gp, features), dim=1).flatten(2).transpose(1, 2)
        hidden = model.embedding_decoder.blocks(tokens.float())
        logits = model.embedding_decoder.to_out(hidden)
        coarse_logits = logits[0, :, :-1].float()
        all_probability = coarse_logits.softmax(-1)
        no_match = logits[0, :, -1].float()
        matchability = (torch.logsumexp(coarse_logits, dim=-1) - no_match).sigmoid()
        responses = all_probability.reshape(grid_h, grid_w, 64, 64)
        # Mean conditional response over every UAV patch, weighted by RoMa matchability.
        aggregate = (responses * matchability.reshape(grid_h, grid_w, 1, 1)).sum((0, 1))
        aggregate = aggregate / matchability.sum().clamp_min(1e-8)
        peak_indices = all_probability.argmax(-1)
    response = aggregate.cpu().numpy()
    matchability = matchability.cpu().numpy().reshape(grid_h, grid_w)
    peak_indices = peak_indices.cpu().numpy().reshape(grid_h, grid_w)
    uav = sample['rgb'][frame_idx].permute(1, 2, 0).numpy()
    sat = sat_rgb[0].permute(1, 2, 0).cpu().numpy()

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6))
    left.imshow(uav)
    qx_px = (np.arange(grid_w) + .5) * uav.shape[1] / grid_w
    qy_px = (np.arange(grid_h) + .5) * uav.shape[0] / grid_h
    qxx, qyy = np.meshgrid(qx_px, qy_px)
    left.imshow(matchability, extent=(0, uav.shape[1], uav.shape[0], 0),
                cmap='magma', alpha=.42, interpolation='nearest')
    left.scatter(qxx, qyy, c=matchability, cmap='viridis', s=8, linewidths=0)
    left.set_title(f'All {grid_h * grid_w} UAV queries | frame {int(sample["frame_ids"][frame_idx])}')
    left.axis('off')

    right.imshow(sat)
    right.imshow(response, extent=(0, sat.shape[1], sat.shape[0], 0), cmap='turbo', alpha=.58,
                 interpolation='bilinear')
    peaks_x = (peak_indices % 64 + .5) * sat.shape[1] / 64
    peaks_y = (peak_indices // 64 + .5) * sat.shape[0] / 64
    right.scatter(peaks_x.ravel(), peaks_y.ravel(), c=matchability.ravel(), cmap='viridis',
                  s=7, edgecolors='none', alpha=.65)
    right.set_title(f'Mean satellite response from all {grid_h * grid_w} queries')
    right.axis('off')
    fig.suptitle(f'RoMa GP + 5-block decoder | UAV {tuple(uav.shape[:2])} → satellite {args.satellite_size}²')
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    metadata = {'sequence': args.sequence, 'frame_id': int(sample['frame_ids'][frame_idx]),
                'uav_hw': list(uav.shape[:2]), 'satellite_hw': [args.satellite_size] * 2,
                'uav_patch_grid': [grid_h, grid_w], 'query_count': int(grid_h * grid_w),
                'mean_matchability': float(matchability.mean()),
                'response_peak_yx': [int(i) for i in divmod(int(response.argmax()), 64)],
                'output': str(out)}
    out.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
