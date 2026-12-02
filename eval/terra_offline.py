"""Offline Terra3R check on one MovingDrone validation window and its shared satellite crop."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataloader import TerraDataset
from terra3r.network import Terra3RNetwork
from terra3r.network.sah import satellite_uv_to_xy
from train.train import geographic_errors, move, predict


def image_pixels(xy, bounds, height, width):
    xmin, ymin, xmax, ymax = bounds.tolist()
    return np.column_stack(((xy[:, 0] - xmin) / (xmax - xmin) * (width - 1),
                            (ymax - xy[:, 1]) / (ymax - ymin) * (height - 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', default='train/config/movingdrone_tiles_split.json')
    parser.add_argument('--sequence', default=None)
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--frame-step', type=int, default=8)
    parser.add_argument('--checkpoint', default='experiments/terra3r_stage3/latest.pt')
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--out', default='experiments/terra3r_stage3/offline_val_potsdamerplatz11_tile01')
    args = parser.parse_args()

    split = json.loads(Path(args.split).read_text())
    sequence = args.sequence or next(path for path in split['val'] if path.endswith('potsdamerplatz11/tile01'))
    if sequence not in split['val']:
        raise ValueError('The selected sequence must belong to the validation split')
    dataset = TerraDataset([sequence], frames=8, stride=24, frame_step=args.frame_step)
    sample_cpu = dataset[args.window]
    device = torch.device(args.device)
    sample = move(sample_cpu, device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = Terra3RNetwork().to(device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    bounds = sample['satellite_bounds']
    gt_xy = sample['absolute_poses'][:, :2, 3].float().cpu().numpy()
    satellite = sample_cpu['satellite'].permute(1, 2, 0).numpy()
    height, width = satellite.shape[:2]
    results = {}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for calls, pre_calls in ((8, 0), (16, 8)):
            prediction, _ = predict(model, sample, steps=8, pre_steps=pre_calls)
            xy = satellite_uv_to_xy(prediction['camera_sat_uv'].float(), bounds).cpu().numpy()
            errors = np.linalg.norm(xy - gt_xy, axis=1)
            results[str(calls)] = {
                'camera_xy_m': xy.tolist(),
                'camera_error_m': errors.tolist(),
                'camera_error_mean_m': float(errors.mean()),
                **geographic_errors(prediction, sample),
            }

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(satellite)
    ax.plot(*image_pixels(gt_xy, bounds.cpu(), height, width).T, 'o-', color='#32d05e',
            label='GT camera', markersize=5, linewidth=2)
    for calls, color in ((8, '#ffb92e'), (16, '#f04444')):
        xy = np.asarray(results[str(calls)]['camera_xy_m'])
        ax.plot(*image_pixels(xy, bounds.cpu(), height, width).T, 'o-', color=color,
                label=f'{calls} calls ({results[str(calls)]["camera_error_mean_m"]:.1f} m mean)',
                markersize=5, linewidth=2)
    ax.set(xlim=(0, width), ylim=(height, 0), xlabel='satellite crop x (px)',
           ylabel='satellite crop y (px)', title=f'{Path(sequence).parent.name}/{Path(sequence).name}: frames {sample_cpu["frame_ids"].tolist()}')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(output / 'satellite_overlay.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 5))
    for ax, rgb, frame_id in zip(axes.flat, sample_cpu['rgb'], sample_cpu['frame_ids']):
        ax.imshow(rgb.permute(1, 2, 0).numpy())
        ax.set_title(f'frame {int(frame_id)}')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(output / 'uav_frames.png', dpi=120)
    plt.close(fig)

    summary = {
        'sequence': sequence,
        'checkpoint': args.checkpoint,
        'checkpoint_step': checkpoint['step'],
        'frame_ids': sample_cpu['frame_ids'].tolist(),
        'satellite_crop_box_xyxy': sample_cpu['satellite_crop_box'].tolist(),
        'satellite_bounds_xyxy_m': bounds.cpu().tolist(),
        'gt_camera_xy_m': gt_xy.tolist(),
        'calls': results,
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'checkpoint_step': checkpoint['step'],
                      'camera_error_8_m': results['8']['camera_error_mean_m'],
                      'camera_error_16_m': results['16']['camera_error_mean_m']}, indent=2))


if __name__ == '__main__':
    main()
