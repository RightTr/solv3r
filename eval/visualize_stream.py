"""Export finalized Terra3R streaming frames as metric PLY, HTML and DOP overlays."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.enums import Resampling
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.plot_utils import plot_map, plt, save_figure, track_limits, vivid_rgb
from terra3r.export import write_html
from terra3r.viewer.pack import depth_edges

# Float64 preserves centimetres even when XY contains large projected coordinates.
VERTEX = np.dtype([('xyz', '<f8', 3), ('rgb', 'u1', 3)])


def write_cloud(path, batches):
    """Stream vertices to disk and fill the PLY count once it is known."""
    with path.open('wb') as file:
        file.write(b'ply\nformat binary_little_endian 1.0\nelement vertex ')
        offset = file.tell()
        file.write(b' ' * 20 + b'\nproperty double x\nproperty double y\nproperty double z\n'
                   b'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        start = file.tell()
        count = 0
        for batch in batches:
            file.write(batch.tobytes())
            count += len(batch)
        file.seek(offset)
        file.write(str(count).encode())
    return np.memmap(path, mode='r', dtype=VERTEX, offset=start, shape=(count,))


def split_frames(root, frames, buckets, voxel):
    """Send each voxel to just one partition, even across distant revisits."""
    for frame, camera in frames.items():
        with np.load(root / 'geometry' / f'{frame:08d}.npz') as data:
            xyz = np.dstack((data['xy_m'], data['z_from_start_m']))
            rgb = data['rgb']
            if 'depth_edge' in data:
                edge = data['depth_edge']
            else:
                # Older metric archives only stored world points and camera centres.
                distance = np.linalg.norm(xyz - camera, axis=-1)
                edge = depth_edges(torch.from_numpy(distance)[None])[0].numpy()
        valid = np.isfinite(xyz).all(-1)
        points = np.empty(valid.sum(), dtype=VERTEX)
        points['xyz'] = xyz[valid]
        colors = rgb[valid]
        if colors.dtype.kind == 'f':
            colors = np.rint(colors.clip(0, 1) * 255)
        points['rgb'] = colors
        yield points

        points = points[~edge[valid]]
        cells = np.floor(points['xyz'] / voxel).astype(np.int64)
        group = (cells @ [73856093, 19349663, 83492791]) % len(buckets)
        ordered = points[group.argsort()]
        counts = np.bincount(group, minlength=len(buckets))
        for file, part in zip(buckets, np.split(ordered, counts.cumsum()[:-1])):
            file.write(part.tobytes())


def fuse(buckets, voxel):
    """Keep the real observation nearest each voxel centre, with its original colour."""
    for file in buckets:
        file.seek(0)
        points = np.fromfile(file, dtype=VERTEX)
        if not len(points):
            continue
        scaled = points['xyz'] / voxel
        cells = np.floor(scaled).astype(np.int64)
        distance = np.square(scaled - cells - .5).sum(axis=1)
        order = np.lexsort((distance, *cells.T))
        cells = cells[order]
        first = np.r_[True, np.any(cells[1:] != cells[:-1], axis=1)]
        yield points[order[first]]


def project_map(dop, track, points, path):
    """Use the source affine, including rotation, to project onto a bounded preview."""
    with rasterio.open(dop) as src:
        ratio = min(1., 2600 / max(src.height, src.width))
        h, w = max(1, round(src.height * ratio)), max(1, round(src.width * ratio))
        image = src.read([1, 2, 3], out_shape=(3, h, w), resampling=Resampling.bilinear)
        transform = ~(src.transform * rasterio.Affine.scale(src.width / w, src.height / h))

    def pixels(xyz):
        return np.column_stack(transform * (xyz[:, 0], xyz[:, 1])) - .5

    # Draw higher surfaces last so roads do not obscure roofs in the top view.
    points = points[points['xyz'][:, 2].argsort()]
    cameras, cloud = pixels(track), pixels(points['xyz'])
    colors = vivid_rgb(points['rgb'] / 255.)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)
    for ax, title in zip(axes, ('Flight path', 'Fused point cloud')):
        show = ax is axes[1]
        line, _ = plot_map(ax, image.transpose(1, 2, 0), cameras,
                           cloud=cloud if show else None, colors=colors, size=1.1,
                           alpha=.45 if show else 1., label='Graph trajectory')
        if len(track) > 50:
            line.set_marker('')
        ax.scatter(*cameras[0], c='#14b8a6', edgecolors='white', s=70, zorder=4, label='Start')
        ax.set(title=title, **track_limits(cameras, np.percentile(cloud, [1, 99], axis=0), y_down=True))
        ax.set_axis_off()
    axes[0].legend(loc='upper right')
    if np.ptp(cameras, axis=0).max() < .25 * np.ptp(axes[0].get_xlim()):
        inset = axes[0].inset_axes([.03, .65, .31, .32])
        inset.plot(*track[:, :2].T, '-o', ms=3, lw=1.6, color='#ed1677')
        inset.scatter(*track[0, :2], color='#14b8a6', zorder=3)
        inset.set(**track_limits(track[:, :2], minimum=.5))
        inset.set_aspect('equal')
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title('Trajectory detail', fontsize=9, backgroundcolor='white')
    fig.suptitle(f'Terra3R   /   {len(track):,} frames   /   {len(points):,} displayed points')
    save_figure(fig, path)


def export_stream(root, dop, voxel=.2):
    root = Path(root)
    with (root / 'trajectory.csv').open(newline='') as file:
        frames = {int(row['frame_id']): [float(row[k]) for k in ('x_m', 'y_m', 'z_from_start_m')]
                  for row in csv.DictReader(file)}
    if not frames or not np.isfinite(voxel) or voxel <= 0:
        raise ValueError('Expected a nonempty trajectory and a positive voxel size in metres')
    with TemporaryDirectory(dir=root) as tmp, ExitStack() as stack:
        buckets = [stack.enter_context((Path(tmp) / str(i)).open('w+b'))
                   for i in range(min(128, 1 + len(frames) // 10))]
        raw = write_cloud(root / 'cloud_raw.ply', split_frames(root, frames, buckets, voxel))
        fused = write_cloud(root / 'cloud_fused.ply', fuse(buckets, voxel))
    if not len(fused):
        raise ValueError('No valid points after depth edge filtering')
    track = np.asarray(list(frames.values()))
    ids = np.random.default_rng(0).choice(len(fused), min(300000, len(fused)), replace=False)
    preview = fused[np.sort(ids)]
    write_html(root / 'predicted_cloud_and_cameras.html', preview['xyz'], preview['rgb'],
               map_track=track, title=f'Terra3R · {len(track)} frames · {voxel:g} m voxels')
    project_map(dop, track, preview, root / 'trajectory_pointcloud_on_dop.png')
    print(f'{len(frames)} frames, {len(raw):,} raw points, {len(fused):,} fused points')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Existing streaming output directory')
    parser.add_argument('--dop', required=True, help='Original RGB GeoTIFF')
    parser.add_argument('--voxel', type=float, default=.2, help='Voxel side length in metres')
    args = parser.parse_args()
    export_stream(args.out, args.dop, args.voxel)
