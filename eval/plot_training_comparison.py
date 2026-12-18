"""Write one standalone train/validation plot into each Terra3R experiment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_RUNS = (
    'experiments/terra3r_B_matching_head_c377620_run1',
    'experiments/terra3r_B_qk_infonce_806a146_run1',
    'experiments/terra3r_B_matching_head_806a146_run1',
)


def read_run(path):
    train = []
    log = path / 'train.log'
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('split') == 'train' and isinstance(row.get('step'), int):
                train.append(row)
    val = []
    for file in sorted((path / 'val').glob('step_*.json')):
        try:
            row = json.loads(file.read_text())
        except (ValueError, OSError):
            continue
        if row.get('results'):
            val.append({'step': row['step'], **row['results'][0],
                        'ablation': row.get('satellite_ablation', {})})
    return train, val


def plot_line(ax, rows, key, color, label, style='-', smooth=False, marker=None):
    xy = [(row['step'], row[key]) for row in rows
          if key in row and isinstance(row[key], (int, float)) and np.isfinite(row[key])]
    if not xy:
        return
    x, y = np.array(xy, dtype=float).T
    if smooth and len(y) >= 9:
        window = min(11, len(y) // 2 * 2 + 1)
        y = np.array([np.median(y[max(0, i-window//2):i+window//2+1])
                      for i in range(len(y))])
    ax.plot(x, y, style, color=color, label=label, linewidth=1.8, marker=marker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments', nargs='*', default=DEFAULT_RUNS)
    parser.add_argument('--output-name', default='train_val_satellite.png')
    args = parser.parse_args()
    paths = [Path(p) for p in args.experiments]
    for path in paths:
        train, val = read_run(path)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        color = '#2878b5'
        for ax, title in zip(axes.flat, ('Train total loss', 'Validation total loss',
                                         'Train satellite loss', 'Validation satellite metrics')):
            ax.set(title=title, xlabel='Training step')
            ax.grid(True, alpha=.25)
        plot_line(axes[0, 0], train, 'total', color, 'train total', smooth=True)
        plot_line(axes[0, 1], val, 'total', color, 'validation total', marker='o')
        plot_line(axes[1, 0], train, 'sat_total', '#218c74', 'train satellite', smooth=True)
        plot_line(axes[1, 1], val, 'sat_total', '#218c74', 'satellite total', marker='o')
        plot_line(axes[1, 1], val, 'sat_camera_xy', '#d35400', 'sat camera XY loss', style='--', marker='o')
        plot_line(axes[1, 1], val, 'sat_point_xy', '#7d3c98', 'sat point XY loss', style=':', marker='o')
        plot_line(axes[1, 1], val, 'camera_xy_error_m', '#222222', 'camera XY error (m)', style='-.', marker='o')
        for condition, style, offset in (('correct', '-', 0), ('wrong', '--', 1)):
            xy = [(row['step'], row['ablation'][condition]['camera_xy_error_m']) for row in val
                  if condition in row['ablation'] and 'camera_xy_error_m' in row['ablation'][condition]]
            if xy:
                x, y = np.array(xy, dtype=float).T
                axes[0, 1].plot(x, y, style, marker='o', label=f'{condition} satellite XY (m)')
        axes[1, 1].set_ylabel('Loss / metres')
        for ax in axes.flat:
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=8, loc='best')
            else:
                ax.text(.5, .5, 'Validation pending', transform=ax.transAxes,
                        ha='center', va='center', color='gray')
        fig.suptitle(path.name)
        output = path / args.output_name
        fig.savefig(output, dpi=160)
        plt.close(fig)
        print(output)


if __name__ == '__main__':
    main()
