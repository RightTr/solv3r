"""Incremental alignment with configurable overlap and dynamic satellite crops."""
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.streaming import Terra3rStreaming
from terra3r.streaming import WINDOW_SIZE
import torch


class Terra3rIncremental(Terra3rStreaming):
    """Bootstrap with eight views, then append the configured number of new frames."""

    def __init__(self, model, manager, prior, *, bootstrap_calls=16, incremental_calls=8, **kwargs):
        super().__init__(model, manager, prior, bootstrap_calls=bootstrap_calls, calls=incremental_calls, **kwargs)

    def bootstrap(self, images, frame_ids=None):
        result = self.process(images, range(WINDOW_SIZE) if frame_ids is None else frame_ids)
        self.tail = images[self.step:].detach().clone()
        return result

    def add_frames(self, new_images, frame_ids=None):
        start = self.overlap_ids[-1] + 1
        ids = list(range(start, start + len(new_images)) if frame_ids is None else frame_ids)
        if len(new_images) != self.step or len(ids) != self.step:
            raise ValueError(f'Expected {self.step} new frames')
        images = torch.cat((self.tail, new_images))
        result = self.process(images, self.overlap_ids + ids)
        self.tail = images[self.step:].detach().clone()
        return result


def animate_history(history, satellite, bounds, out, ground_truth=None, label='Incremental', stride=1, start=0):
    """Convert saved camera histories into tracks and per-stage error summaries."""
    import json
    from pathlib import Path
    import numpy as np
    from eval.plot_utils import animate_tracks

    tracks = [np.asarray(row['cameras'], dtype=float) for row in history]
    titles, metrics = [], []
    for pred in tracks:
        n = len(pred)
        title = f'{label}: {n} frames'
        metric = {'frames': n, 'source_frame': start + (n - 1) * stride}
        if ground_truth is not None:
            gt = np.asarray(ground_truth)[:n]
            valid = np.isfinite(pred).all(axis=1) & np.isfinite(gt).all(axis=1)
            if valid.any():
                error = np.linalg.norm(pred[valid] - gt[valid], axis=1)
                metric.update(xy_mean_m=float(error.mean()), xy_rmse_m=float(np.sqrt(np.mean(error ** 2))))
                title += f" | XY mean {metric['xy_mean_m']:.1f} m"
        metrics.append(metric)
        titles.append(title)
    animate_tracks(satellite, tracks, bounds, out, gt=ground_truth, label=label, titles=titles)
    Path(out).with_suffix('.json').write_text(json.dumps(metrics, indent=2) + '\n')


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
