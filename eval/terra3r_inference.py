"""Compare Terra3R offline, incremental and streaming satellite alignment.

Example: python eval/terra3r_inference.py --mode incremental streaming --images frames/
    --satellite crop.png --gsd 0.2 --checkpoint best.pt --out output/
The 2D trajectory plot is always saved; --html also exports a 3D viewer.
GSD is the original crop's metres per pixel; an optional origin gives absolute coordinates.
"""
import argparse
import base64
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from terra3r.images import list_images, load_images  # noqa: E402
from terra3r.export import write_html, write_ply  # noqa: E402
from eval.incremental import TerraIncrementalAlignment, animate_history  # noqa: E402
from terra3r.network import Terra3RNetwork  # noqa: E402
from terra3r.network.cameras import pose_enc_to_extri_intri  # noqa: E402
from terra3r.network.sah import project_to_satellite, satellite_axes, pixels_to_world_xy, resize_gsd  # noqa: E402
from eval.offline import TerraOfflineAlignment  # noqa: E402
from eval.streaming import TerraStreamingAlignment  # noqa: E402


def satellite_image(path, patch_size):
    with Image.open(path) as source:
        image = source.convert('RGB')
        width = max(patch_size, round(image.width / patch_size) * patch_size)
        height = max(patch_size, round(image.height / patch_size) * patch_size)
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        pixels = np.array(image, copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1).float() / 255


def archive_window(directory, ids, output, images, state):
    """Write all finite points in the fixed bootstrap canonical frame."""
    poses = pose_enc_to_extri_intri(output['pose_enc'].float())[0]
    points = output['world_points'].float()
    origin = getattr(state, 'output_origin', state.canonical_origin)
    scale = getattr(state, 'output_scale', state.canonical_scale)
    rotation = getattr(state, 'output_rotation', torch.eye(3, device=points.device))
    for i, frame_id in enumerate(ids):
        xyz = ((points[i].reshape(-1, 3) - origin) / scale) @ rotation.T
        color = images[i].permute(1, 2, 0).reshape(-1, 3).to(xyz.device)
        valid = torch.isfinite(xyz).all(-1)
        pose = poses[i].clone()
        pose[:3, :3] = rotation @ pose[:3, :3]
        pose[:3, 3] = rotation @ ((pose[:3, 3] - origin) / scale)
        np.savez_compressed(directory / f'{int(frame_id):08d}.npz',
                            points=xyz[valid].cpu().numpy(),
                            rgb=(color[valid].clamp(0, 1) * 255).byte().cpu().numpy(),
                            pose=pose.cpu().numpy())


def export_result(out, satellite, state, names, title, html=False):
    """Reproject archived canonical geometry with the final shared alignment."""
    phi = state.global_phi.float().cpu()
    gsd = state.satellite_gsd.float().cpu()
    origin = state.satellite_origin_xy.double().cpu()
    height_px, width_px = state.satellite_hw
    bounds = torch.stack((origin[0] - .5 * gsd[0], origin[1] - (height_px - .5) * gsd[1],
                          origin[0] + (width_px - .5) * gsd[0], origin[1] + .5 * gsd[1]))
    _, gravity, x_axis, y_axis = satellite_axes(phi)
    rotation = torch.stack((x_axis, -y_axis, gravity))
    scale = phi[5].exp() * gsd.mean()
    points, colors, poses, camera_pixel_positions = [], [], [], []
    for file in sorted((out / 'geometry').glob('*.npz')):
        with np.load(file) as data:
            xyz = torch.from_numpy(data['points']).float()
            pose = torch.from_numpy(data['pose']).float()
            pixels = project_to_satellite(xyz, phi)
            xy = pixels_to_world_xy(pixels, origin, gsd)
            height = (xyz * gravity).sum(-1) * scale
            points.append(torch.cat((xy, height[:, None]), dim=-1).numpy())
            colors.append(data['rgb'])
            camera_pixels = project_to_satellite(pose[:3, 3], phi)
            camera_pixel_positions.append(camera_pixels.numpy())
            camera_xy = pixels_to_world_xy(camera_pixels, origin, gsd)
            camera = torch.zeros(3, 4, dtype=torch.float64)
            camera[:, :3] = rotation @ pose[:3, :3]
            camera[:, 3] = torch.cat((camera_xy, (pose[:3, 3] @ gravity * scale).view(1)))
            poses.append(camera.numpy())
    xyz, rgb, c2w = np.concatenate(points), np.concatenate(colors), np.stack(poses)
    if not len(xyz):
        raise ValueError('No finite point-cloud samples are available for the viewer')
    np.savez_compressed(out / 'solve.npz', c2w=c2w, phi=phi.numpy(), gsd=gsd.numpy(), satellite_origin_xy=origin.numpy(),
                        camera_pixels=np.stack(camera_pixel_positions),
                        pixel_scale=(phi[5].exp() / state.canonical_scale.float().cpu()).numpy(),
                        metric_scale_xy=(phi[5].exp() * gsd / state.canonical_scale.float().cpu()).numpy(),
                        canonical_origin=state.canonical_origin.float().cpu().numpy(),
                        canonical_scale=state.canonical_scale.float().cpu().numpy(), names=np.array(names))
    result = {'cameras': c2w[:, :2, 3], 'points': xyz[:, :2], 'colors': rgb,
              'phi': phi.numpy(), 'canonical_scale': float(state.canonical_scale),
              'pixel_scale': float(phi[5].exp() / state.canonical_scale),
              'metric_scale_xy': (phi[5].exp() * gsd / state.canonical_scale.float().cpu()).tolist(),
              'effective_gsd': gsd.tolist()}
    if not html:
        return result
    write_ply(str(out / 'solve.ply'), xyz, rgb)
    write_html(str(out / 'solve.html'), xyz, rgb, c2w=c2w, title=title)
    # Add the fixed DOP and the final trajectory to the same viewer page.
    image = Image.fromarray((satellite.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    positions = c2w[:, :2, 3]
    lo, hi = bounds[:2].numpy(), bounds[2:].numpy()
    coords = np.stack(((positions[:, 0] - lo[0]) / (hi[0] - lo[0]),
                       (hi[1] - positions[:, 1]) / (hi[1] - lo[1])), axis=-1)
    data = json.dumps({'image': base64.b64encode(buffer.getvalue()).decode(), 'path': coords.tolist()})
    overlay = '''<div style="position:absolute;left:12px;bottom:12px;background:#111;padding:6px;color:white">
<div>Satellite crop · latest global alignment</div><canvas id="terra-map" style="width:320px;max-width:40vw"></canvas></div>
<script>const TERRA=__TERRA__;const tc=document.getElementById('terra-map');const ti=new Image();
ti.onload=()=>{tc.width=ti.width;tc.height=ti.height;const c=tc.getContext('2d');c.drawImage(ti,0,0);
c.strokeStyle='#ffdd33';c.lineWidth=Math.max(2,tc.width/300);c.beginPath();
TERRA.path.forEach((p,i)=>{const x=p[0]*tc.width,y=p[1]*tc.height;i?c.lineTo(x,y):c.moveTo(x,y)});c.stroke();
c.fillStyle='#ff4433';TERRA.path.forEach(p=>{c.beginPath();c.arc(p[0]*tc.width,p[1]*tc.height,Math.max(3,tc.width/200),0,7);c.fill()})};
ti.src='data:image/png;base64,'+TERRA.image;</script>'''.replace('__TERRA__', data)
    html = out / 'solve.html'
    html.write_text(html.read_text().replace('</body>', overlay + '</body>'))
    return result



def archived_cameras(archive, state, device):
    positions = []
    for file in sorted(archive.glob('*.npz')):
        with np.load(file) as data:
            positions.append(data['pose'][:3, 3].copy())
    pixels = project_to_satellite(torch.as_tensor(np.stack(positions), device=device), state.global_phi)
    xy = pixels_to_world_xy(pixels, state.satellite_origin_xy, state.satellite_gsd)
    return {'frames': len(positions), 'cameras': xy.float().cpu().tolist()}


def run_mode(mode, model, satellite, paths, size, gsd, origin, config, args, out, device):
    archive = out / 'geometry'
    archive.mkdir(parents=True, exist_ok=True)
    if any(archive.glob('*.npz')):
        raise ValueError(f'{archive} is not empty; choose a new output directory')
    options = config.get('canonical', {})
    history = []
    if mode == 'offline':
        images = load_images(paths, size).to(device)
        solver = TerraOfflineAlignment(model, satellite.to(device), gsd, origin, args.bootstrap_calls, options)
        output = solver.predict(images)['output']
        for start in range(0, len(paths), 3):
            indices = list(range(start, min(start + 3, len(paths))))
            batch_output = {key: value[indices] for key, value in output.items()}
            archive_window(archive, indices, batch_output, images[indices], solver.state)
    elif mode == 'incremental':
        solver = TerraIncrementalAlignment(model, satellite.to(device), gsd, origin, args.bootstrap_calls,
                                           args.calls, options)
        result = solver.bootstrap(load_images(paths[:6], size).to(device))
        if args.animate:
            history.append({'frames': 6, 'cameras': result['camera_xy_m'].float().cpu().tolist()})
        for start in range(6, len(paths), 3):
            result = solver.add_frames(load_images(paths[start:start + 3], size).to(device))
            if args.animate:
                history.append({'frames': len(result['frame_ids']),
                                'cameras': result['camera_xy_m'].float().cpu().tolist()})
        for start in range(0, len(paths), 3):
            images = load_images(paths[start:start + 3], size).to(device)
            indices = list(range(start, start + len(images)))
            output = {key: value[indices] for key, value in result['output'].items()}
            archive_window(archive, indices, output, images, solver.state)
    else:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        solver = TerraStreamingAlignment(
            model, satellite.to(device), gsd, origin, anchors=args.anchors, recent=args.recent, memory=args.memory,
            memory_stride=args.memory_stride, bootstrap_calls=args.bootstrap_calls, calls=args.calls,
            enable_refresh=args.enable_refresh, refresh_check=args.refresh_check, refresh_tau=args.refresh_tau,
            canonical_options=options)
        first = load_images(paths[:args.anchors], size).to(device)
        result = solver.bootstrap(first)
        archive_window(archive, result['frame_ids'], result['output'], first, solver.state)
        if args.animate:
            history.append(archived_cameras(archive, solver.state, device))
        timings, new_count = [], 0
        for start in range(args.anchors, len(paths), args.new_frames):
            images = load_images(paths[start:start + args.new_frames], size).to(device)
            result = solver.add_frames(images)
            timings.append(result['latency_ms'])
            new_count += result['new_frames']
            ids = result['frame_ids']
            window = load_images([paths[i] for i in ids], size).to(device)
            archive_window(archive, ids, result['output'], window, solver.state)
            if args.animate:
                history.append(archived_cameras(archive, solver.state, device))
        (out / 'cache_metrics.json').write_text(json.dumps({
            'refresh_count': solver.state.refresh_count,
            'refresh_checks': solver.state.refresh_checks,
            'held_frames': len(solver.state.anchor_ids) + len(solver.state.memory_ids),
            'active_frames': len(solver.state.recent_ids),
            'latency_ms_per_frame': float(sum(timings) / new_count) if new_count else None,
            'peak_gpu_memory_gb': torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == 'cuda' else None,
        }, indent=2) + '\n')
    names = [os.path.basename(path) for path in paths]
    exported = export_result(out, satellite, solver.state, names, f'Terra3R {mode}', args.html)
    if history:
        (out / 'history.json').write_text(json.dumps(history) + '\n')
        exported['history'] = history
    return exported


def plot_results(results, satellite, bounds, ground_truth, output):
    modes = list(dict.fromkeys(mode for mode, _ in results))
    conditions = list(dict.fromkeys(condition for _, condition in results))
    fig, axes = plt.subplots(len(modes), len(conditions), figsize=(7 * len(conditions), 7 * len(modes)),
                             squeeze=False, constrained_layout=True)
    image = satellite.permute(1, 2, 0).numpy()
    outline = [path_effects.Stroke(linewidth=4, foreground='white'), path_effects.Normal()]
    summary = {}
    for row, mode in enumerate(modes):
        for col, condition in enumerate(conditions):
            ax = axes[row, col]
            result = results[(mode, condition)]
            ax.imshow(image, extent=(bounds[0], bounds[2], bounds[1], bounds[3]), origin='upper', alpha=.72)
            points, colors = result['points'], result['colors']
            valid = np.isfinite(points).all(axis=1)
            ax.scatter(points[valid, 0], points[valid, 1], c=colors[valid] / 255., s=.8, alpha=.7,
                       linewidths=0, rasterized=True)
            pred = result['cameras']
            ax.plot(pred[:, 0], pred[:, 1], '-o', color='#ed1677', linewidth=2, markersize=4,
                    path_effects=outline, label='Predicted cameras')
            metrics = {'sah_scale': float(np.exp(result['phi'][5])), 'canonical_scale': result['canonical_scale'],
                       'pixel_scale': result['pixel_scale'], 'metric_scale_xy': result['metric_scale_xy'],
                       'effective_gsd': result['effective_gsd']}
            finite_step = np.isfinite(pred[1:]).all(axis=1) & np.isfinite(pred[:-1]).all(axis=1)
            if finite_step.any():
                steps = np.linalg.norm(np.diff(pred, axis=0)[finite_step], axis=1)
                metrics.update(trajectory_step_mean_m=float(steps.mean()), trajectory_step_max_m=float(steps.max()))
            title = f'{mode} / {condition}'
            if ground_truth is not None:
                ax.plot(ground_truth[:, 0], ground_truth[:, 1], '-o', color='black', linewidth=2,
                        markersize=4, path_effects=outline, label='GT cameras')
                mask = np.isfinite(pred).all(axis=1) & np.isfinite(ground_truth).all(axis=1)
                if mask.any():
                    error = np.linalg.norm(pred[mask] - ground_truth[mask], axis=1)
                    metrics.update(xy_mean_m=float(error.mean()), xy_rmse_m=float(np.sqrt(np.mean(error ** 2))),
                                   valid_frames=int(mask.sum()))
                    pairs = mask[1:] & mask[:-1]
                    if pairs.any():
                        rel = np.diff(pred, axis=0)[pairs] - np.diff(ground_truth, axis=0)[pairs]
                        metrics['rpe_translation_xy_rmse_m'] = float(np.sqrt(np.mean(np.square(rel).sum(axis=1))))
                    title += f" | XY mean {metrics['xy_mean_m']:.1f} m"
            summary.setdefault(mode, {})[condition] = metrics
            ax.set(xlabel='Easting (m)', ylabel='Northing (m)', title=title, aspect='equal')
            ax.legend(loc='best', fontsize=8)
    fig.savefig(output / 'trajectory_comparison.png', dpi=160)
    plt.close(fig)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', nargs='+', choices=('offline', 'incremental', 'streaming'), default=['offline'])
    parser.add_argument('--images', required=True, help='UAV image directory or video')
    parser.add_argument('--satellite', required=True, help='correct fixed satellite crop image')
    parser.add_argument('--wrong-dop', help='optional wrong satellite crop for ablation')
    parser.add_argument('--shuffle', action='store_true', help='also test shuffled satellite patches')
    parser.add_argument('--gsd', type=float, nargs='+', required=True, help='original crop metres per pixel: GSD or GSD_X GSD_Y')
    parser.add_argument('--origin', type=float, nargs=2, default=(0., 0.), metavar=('X_LEFT', 'Y_TOP'),
                        help='absolute projected metres of crop upper-left boundary; defaults to local coordinates')
    parser.add_argument('--checkpoint', required=True, help='trained Terra3R .pt checkpoint')
    parser.add_argument('--config', default='train/config/default.json')
    parser.add_argument('--gt-csv', help='optional MovingDrone poses.csv (frame_id,x,y)')
    parser.add_argument('--gt-start', type=int, default=0)
    parser.add_argument('--gt-stride', type=int, help='GT frame interval (defaults to --stride)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--html', action='store_true', help='also export 3D HTML and PLY')
    parser.add_argument('--animate', action='store_true', help='also render incremental/streaming trajectory GIFs')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--bootstrap-calls', type=int, default=16)
    parser.add_argument('--calls', type=int, default=8)
    parser.add_argument('--anchors', type=int, default=6)
    parser.add_argument('--recent', type=int, default=6)
    parser.add_argument('--memory', type=int, default=16)
    parser.add_argument('--memory-stride', type=int, default=16)
    parser.add_argument('--new-frames', type=int, choices=(1, 2, 3), default=3)
    refresh_group = parser.add_mutually_exclusive_group()
    refresh_group.add_argument('--enable-refresh', dest='enable_refresh', action='store_true')
    refresh_group.add_argument('--no-refresh', dest='enable_refresh', action='store_false')
    parser.set_defaults(enable_refresh=True)
    parser.add_argument('--refresh-check', type=int, default=4)
    parser.add_argument('--refresh-tau', type=float, default=.02)
    args = parser.parse_args()
    if args.gt_stride is None:
        args.gt_stride = args.stride
    if len(args.gsd) not in (1, 2) or any(value <= 0 for value in args.gsd):
        parser.error('--gsd requires one or two positive values')
    if args.stride < 1 or args.gt_stride < 1:
        parser.error('strides must be positive')
    config = json.loads(Path(args.config).read_text())
    device = torch.device(args.device)
    model = Terra3RNetwork(**config.get('model', {})).to(device).eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint.get('architecture') != 'terra_ortho_height_v2':
        raise ValueError('Checkpoint is not a Terra3R Ortho Height checkpoint')
    if checkpoint.get('sah_parameterization') != 'pixel_v1':
        raise ValueError('This checkpoint uses the old SAH coordinate units; initialize pixel-scale SAH and fine-tune first')
    if checkpoint.get('sah_single_initialization') != 'initial_correction_view_v1':
        raise ValueError('Checkpoint uses a different Single SAH; reinitialize and train first')
    # Older checkpoints may still contain the removed matching head.
    state = {key: value for key, value in checkpoint['model'].items()
             if not key.startswith('matching_head.')}
    model.load_state_dict(state, strict=True)
    with Image.open(args.satellite) as source:
        original_width, original_height = source.size
    correct = satellite_image(args.satellite, model.patch_size)
    height, width = correct.shape[-2:]
    original_gsd = args.gsd if len(args.gsd) == 2 else args.gsd * 2
    gsd = resize_gsd(torch.tensor(original_gsd), (original_height, original_width), (height, width)).tolist()
    # CLI origin is the raster's upper-left edge; the solver uses pixel centres.
    origin = (args.origin[0] + .5 * gsd[0], args.origin[1] - .5 * gsd[1])
    bounds = (args.origin[0], args.origin[1] - height * gsd[1],
              args.origin[0] + width * gsd[0], args.origin[1])
    conditions = {'correct': correct}
    if args.wrong_dop:
        wrong = satellite_image(args.wrong_dop, model.patch_size)
        conditions['wrong'] = F.interpolate(wrong[None], size=correct.shape[-2:], mode='bilinear',
                                             align_corners=False, antialias=True)[0]
    if args.shuffle:
        patch = model.patch_size
        patches = correct.unfold(1, patch, patch).unfold(2, patch, patch)
        rows, cols = patches.shape[1:3]
        patches = patches.permute(1, 2, 0, 3, 4).reshape(-1, 3, patch, patch)
        perm = torch.randperm(len(patches), generator=torch.Generator().manual_seed(42))
        conditions['shuffled'] = patches[perm].reshape(rows, cols, 3, patch, patch).permute(2, 0, 3, 1, 4).reshape_as(correct)
    paths = list_images(args.images, args.stride, args.max_frames)
    if len(paths) < 6 and 'incremental' in args.mode:
        parser.error('incremental and streaming require at least six UAV frames')
    if 'streaming' in args.mode and len(paths) < args.anchors:
        parser.error('cached streaming requires at least --anchors frames')
    ground_truth = None
    if args.gt_csv:
        with open(args.gt_csv, newline='') as file:
            poses = {int(row['frame_id']): (float(row['x']), float(row['y'])) for row in csv.DictReader(file)}
        ids = [args.gt_start + i * args.gt_stride for i in range(len(paths))]
        missing = [frame_id for frame_id in ids if frame_id not in poses]
        if missing:
            raise ValueError(f'Ground truth is missing frame IDs: {missing[:10]}')
        ground_truth = np.array([poses[frame_id] for frame_id in ids])
    size = tuple(config['train']['image_size'])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                enabled=device.type == 'cuda'):
        for mode in dict.fromkeys(args.mode):
            for condition, satellite in conditions.items():
                print(f'Running {mode} / {condition}', flush=True)
                results[(mode, condition)] = run_mode(mode, model, satellite, paths, size, gsd, origin,
                                                      config, args, out / mode / condition, device)
    plot_results(results, correct, bounds, ground_truth, out)
    if args.animate:
        image = Image.fromarray((correct.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        for (mode, condition), result in results.items():
            if 'history' in result:
                animate_history(result['history'], image, bounds, out / mode / condition / 'trajectory.gif',
                                ground_truth, f'{mode} / {condition}', args.gt_stride, args.gt_start)
    print(f'Wrote {out / "trajectory_comparison.png"} and {out / "summary.json"}')


if __name__ == '__main__':
    main()
