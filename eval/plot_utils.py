"""Shared map, trajectory and point-cloud plotting helpers."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
from matplotlib.animation import PillowWriter


def plot_map(ax, image, track, *, bounds=None, gt=None, cloud=None, colors=None,
             color='#ed1677', label='Prediction', size=2, alpha=.5):
    """Draw in image pixels or in (left, bottom, right, top) map bounds."""
    extent = None if bounds is None else (bounds[0], bounds[2], bounds[1], bounds[3])
    ax.imshow(image, extent=extent, origin='upper', alpha=alpha)
    ax.set_autoscale_on(False)
    if cloud is not None:
        ax.scatter(*cloud.T, c=colors, s=size, linewidths=0, rasterized=True)
    gt_line = None
    if gt is not None:
        gt_line, = ax.plot(*gt.T, '-o', color='black', mec='white', ms=4, label='GT')
    line, = ax.plot(*track.T, '-o', color=color, mec='white', ms=4, label=label)
    return line, gt_line


def track_limits(*tracks, padding=.7, minimum=2., y_down=False):
    """Shared square view around all finite positions."""
    points = np.concatenate(tracks)
    points = points[np.isfinite(points).all(-1)]
    if not len(points):
        return {}
    x, y = (points.min(0) + points.max(0)) / 2
    r = max(minimum, np.ptp(points, axis=0).max() * padding)
    return dict(xlim=(x - r, x + r), ylim=(y + r, y - r) if y_down else (y - r, y + r))


def save_figure(fig, path, dpi=160):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def vivid_rgb(colors):
    """Boost saturation and brightness of RGB values in [0, 1]."""
    values = np.asarray(colors, dtype=np.float32).clip(0, 1)
    hsv = rgb_to_hsv(values)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.75, 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] * 1.08, 0, 1)
    return hsv_to_rgb(hsv).clip(0, 1)


def animate_tracks(image, tracks, bounds, out, *, gt=None, label='Prediction', titles=None, duration_ms=450):
    """Save successive XY tracks as a GIF with a fixed map extent."""
    tracks = [np.asarray(track) for track in tracks]
    if not tracks:
        raise ValueError('At least one trajectory is required')
    if gt is not None:
        gt = np.asarray(gt)
    paths = [np.asarray(bounds).reshape(2, 2), *tracks]
    if gt is not None:
        paths.append(gt)
    points = np.concatenate(paths)
    points = points[np.isfinite(points).all(1)]
    low, high = points.min(0), points.max(0)
    margin = .05 * max(high - low)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    try:
        line, gt_line = plot_map(ax, image, tracks[0], bounds=bounds, gt=gt, label=label, alpha=.7)
        ax.set(xlim=(low[0] - margin, high[0] + margin), ylim=(low[1] - margin, high[1] + margin),
               xlabel='Easting (m)', ylabel='Northing (m)')
        ax.legend(loc='upper right')
        writer = PillowWriter(fps=1000 / duration_ms)
        with writer.saving(fig, out, dpi=110):
            for i, track in enumerate(tracks):
                line.set_data(*track.T)
                if gt is not None:
                    gt_line.set_data(*gt[:len(track)].T)
                ax.set_title(titles[i] if titles is not None else f'{label} · {len(track)} frames')
                writer.grab_frame()
    finally:
        plt.close(fig)
