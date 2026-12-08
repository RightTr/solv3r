"""Animate saved Terra3R incremental camera positions against MovingDrone GT."""
import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', required=True)
    parser.add_argument('--gt-csv', required=True)
    parser.add_argument('--satellite', required=True)
    parser.add_argument('--bounds', type=float, nargs=4, required=True)
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    history = json.loads(Path(args.history).read_text())
    with open(args.gt_csv, newline='') as file:
        poses = {int(row['frame_id']): (float(row['x']), float(row['y'])) for row in csv.DictReader(file)}
    gt = np.array([poses[i * args.stride] for i in range(history[-1]['frames'])])
    with Image.open(args.satellite) as image:
        background = np.asarray(image.convert('RGB'))
    pred_all = np.concatenate([np.asarray(row['cameras']) for row in history])
    points = np.concatenate((gt, pred_all), axis=0)
    low, high = np.minimum(points.min(0), args.bounds[:2]), np.maximum(points.max(0), args.bounds[2:])
    margin = .05 * max(high - low)
    frames, metrics = [], []
    for row in history:
        n = row['frames']
        pred = np.asarray(row['cameras'])
        error = np.linalg.norm(pred - gt[:n], axis=-1)
        metrics.append({'frames': n, 'source_frame': (n - 1) * args.stride,
                        'xy_mean_m': float(error.mean()), 'xy_last_m': float(error[-1])})
        fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
        ax.imshow(background, extent=(args.bounds[0], args.bounds[2], args.bounds[1], args.bounds[3]),
                  origin='upper', alpha=.7)
        ax.plot(gt[:, 0], gt[:, 1], '-', color='black', lw=1, alpha=.25)
        ax.plot(gt[:n, 0], gt[:n, 1], '-o', color='black', lw=2, ms=3, label='GT observed')
        ax.plot(pred[:, 0], pred[:, 1], '-o', color='#ed1677', lw=2, ms=3, label='Incremental')
        ax.set(xlim=(low[0]-margin, high[0]+margin), ylim=(low[1]-margin, high[1]+margin),
               aspect='equal', xlabel='Easting (m)', ylabel='Northing (m)',
               title=f'{n}/60 frames | source 0–{(n-1)*args.stride} | XY mean {error.mean():.1f} m')
        ax.legend(loc='upper right')
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=110)
        plt.close(fig)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert('RGB').copy())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=450, loop=0, optimize=True)
    (out.with_suffix('.json')).write_text(json.dumps(metrics, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
