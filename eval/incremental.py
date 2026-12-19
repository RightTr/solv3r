"""Incremental alignment with a two-frame overlap and dynamic satellite crops."""
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.streaming import TerraStreamingAlignment
import torch


class TerraIncrementalAlignment(TerraStreamingAlignment):
    """Bootstrap with eight views, then append six and re-solve the last two."""

    def __init__(self, model, manager, prior, *, bootstrap_calls=16, incremental_calls=8, **kwargs):
        super().__init__(model, manager, prior, bootstrap_calls=bootstrap_calls, calls=incremental_calls, **kwargs)

    def bootstrap(self, images, frame_ids=None):
        if self.windows:
            raise ValueError('This incremental session has already been initialized')
        result = self.process(images, range(8) if frame_ids is None else frame_ids)
        self.tail = images[-2:].detach().clone()
        return result

    def add_frames(self, new_images, frame_ids=None):
        if not self.windows:
            raise ValueError('Call bootstrap before adding frames')
        if len(new_images) != 6:
            raise ValueError('Each update requires six new images')
        start = self.overlap_ids[-1] + 1
        ids = list(range(start, start + 6) if frame_ids is None else frame_ids)
        result = self.process(torch.cat((self.tail, new_images)), self.overlap_ids + ids)
        self.tail = new_images[-2:].detach().clone()
        return result


def animate_history(history, satellite, bounds, out, ground_truth=None, label='Incremental', stride=1, start=0):
    """Render stage-by-stage global trajectories and optional GT errors to GIF."""
    import io
    import json
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    background = np.asarray(satellite)
    tracks = [np.asarray(row['cameras'], dtype=float) for row in history]
    points = [track[np.isfinite(track).all(axis=1)] for track in tracks]
    if ground_truth is not None:
        points.append(np.asarray(ground_truth)[np.isfinite(ground_truth).all(axis=1)])
    points = np.concatenate([np.asarray(bounds[:2])[None], np.asarray(bounds[2:])[None], *points])
    low, high = points.min(0), points.max(0)
    margin = .05 * max(high - low)
    frames, metrics = [], []
    for row, pred in zip(history, tracks):
        n = len(pred)
        fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
        ax.imshow(background, extent=(bounds[0], bounds[2], bounds[1], bounds[3]), origin='upper', alpha=.7)
        title = f'{label}: {n} frames'
        metric = {'frames': n, 'source_frame': start + (n - 1) * stride}
        if ground_truth is not None:
            gt = np.asarray(ground_truth)[:n]
            valid = np.isfinite(pred).all(axis=1) & np.isfinite(gt).all(axis=1)
            ax.plot(gt[:, 0], gt[:, 1], '-o', color='black', lw=2, ms=3, label='GT')
            if valid.any():
                error = np.linalg.norm(pred[valid] - gt[valid], axis=1)
                metric.update(xy_mean_m=float(error.mean()), xy_rmse_m=float(np.sqrt(np.mean(error ** 2))))
                title += f" | XY mean {metric['xy_mean_m']:.1f} m"
        metrics.append(metric)
        ax.plot(pred[:, 0], pred[:, 1], '-o', color='#ed1677', lw=2, ms=3, label=label)
        ax.set(xlim=(low[0] - margin, high[0] + margin), ylim=(low[1] - margin, high[1] + margin),
               aspect='equal', xlabel='Easting (m)', ylabel='Northing (m)', title=title)
        ax.legend(loc='best')
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=110)
        plt.close(fig)
        buffer.seek(0)
        with Image.open(buffer) as image:
            frames.append(image.convert('RGB'))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=450, loop=0, optimize=True)
    out.with_suffix('.json').write_text(json.dumps(metrics, indent=2) + '\n')


def animation_cli(label):
    import argparse
    import csv
    import json
    from pathlib import Path
    import numpy as np
    from PIL import Image

    parser = argparse.ArgumentParser(description=f'Animate saved {label} trajectories')
    parser.add_argument('--history', required=True)
    parser.add_argument('--gt-csv')
    parser.add_argument('--satellite', required=True)
    parser.add_argument('--gsd', type=float, nargs='+', required=True, help='source image metres per pixel: one value or x y')
    parser.add_argument('--origin', type=float, nargs=2, default=(0., 0.), metavar=('X_LEFT', 'Y_TOP'))
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if len(args.gsd) not in (1, 2) or any(value <= 0 for value in args.gsd):
        parser.error('--gsd requires one or two positive values')
    history = json.loads(Path(args.history).read_text())
    gt = None
    if args.gt_csv:
        with open(args.gt_csv, newline='') as file:
            poses = {int(row['frame_id']): (float(row['x']), float(row['y'])) for row in csv.DictReader(file)}
        gt = np.array([poses[args.start + i * args.stride] for i in range(history[-1]['frames'])])
    with Image.open(args.satellite) as image:
        gx, gy = args.gsd if len(args.gsd) == 2 else args.gsd * 2
        x, y = args.origin
        bounds = (x, y - image.height * gy, x + image.width * gx, y)
        animate_history(history, image.convert('RGB'), bounds, args.out, gt, label, args.stride, args.start)
    print(args.out)


if __name__ == '__main__':
    animation_cli('Incremental')
