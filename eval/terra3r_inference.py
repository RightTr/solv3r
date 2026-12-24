"""Compare Terra3R offline and incremental alignment on one satellite map.

Example: python eval/terra3r_inference.py --mode incremental --images frames/
    --satellite crop.png --gsd 0.2 --checkpoint best.pt --out output/
The 2D trajectory plot is always saved; --html also exports a 3D viewer.
GSD is the original crop's metres per pixel; an optional origin gives absolute coordinates.
"""
import argparse
import io
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from terra3r.images import list_images, load_images  # noqa: E402
from terra3r.export import write_html, write_ply  # noqa: E402
from eval.incremental import Terra3rIncremental, animate_history
from eval.plot_utils import plot_map, plt, save_figure  # noqa: E402
from terra3r.network.cameras import pose_enc_to_extri_intri  # noqa: E402
from terra3r.network.sah import frame_projection, project_to_satellite, satellite_axes, pixels_to_world_xy, resize_gsd  # noqa: E402
from eval.offline import Terra3rOffline, Terra3rOfflineState
from eval.streaming import chunk_indices, load_inference_model
from terra3r.satellite import InitialPosePrior, SatelliteCropManager


def satellite_image(path, patch_size):
    with Image.open(path) as source:
        image = source.convert('RGB')
        width = max(patch_size, round(image.width / patch_size) * patch_size)
        height = max(patch_size, round(image.height / patch_size) * patch_size)
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        pixels = np.array(image, copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1).float() / 255


def archive_frame(directory, frame_id, xyz, image, pose):
    xyz = xyz.reshape(-1, 3)
    color = image.permute(1, 2, 0).reshape(-1, 3).to(xyz.device)
    valid = torch.isfinite(xyz).all(-1)
    np.savez_compressed(directory / f'{int(frame_id):08d}.npz',
                        points=xyz[valid].cpu().numpy(),
                        rgb=(color[valid].clamp(0, 1) * 255).byte().cpu().numpy(),
                        pose=pose.cpu().numpy())


def archive_window(directory, ids, output, images, state):
    """Write offline points in the shared canonical frame."""
    poses = pose_enc_to_extri_intri(output['pose_enc'].float())[0]
    origin, scale = state.canonical_origin, state.canonical_scale
    geo = output['geo_state']
    centers = (poses[:, :3, 3] - origin) / scale
    if 'frame_phi' in geo:
        # The archive exporter applies phi once. Express every corrected frame
        # in that reference system first, including its camera orientation.
        with torch.autocast(device_type=poses.device.type, enabled=False):
            points = (output['world_points'].float() - origin) / scale
            raster = frame_projection(geo, centers, points)
            cameras = frame_projection(geo, centers, centers)
            ref_axes = geo['frame_axes'][0]
            offset = F.pad(geo['phi'][6:8], (0, 1))
            unit = geo['phi'][5].exp()
            centers = (cameras - offset) @ ref_axes / unit
            rotations = ref_axes.T @ geo['frame_axes'] @ poses[:, :3, :3]
    for i, frame_id in enumerate(ids):
        pose = poses[i].clone()
        pose[:3, 3] = centers[i]
        if 'frame_phi' in geo:
            with torch.autocast(device_type=poses.device.type, enabled=False):
                xyz = (raster[i] - offset) @ ref_axes / unit
                pose[:3, :3] = rotations[i]
        else:
            xyz = (output['world_points'][i].float() - origin) / scale
        archive_frame(directory, frame_id, xyz, images[i], pose)


def add_map_overlay(out, satellite, bounds, c2w):
    import base64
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
    add_map_overlay(out, satellite, bounds, c2w)
    return result



def run_incremental(model, satellite, paths, size, gsd, origin, options, args, archive, device, history):
    """Bootstrap at the supplied raster center and project every chunk into its frame."""
    h, w = satellite.shape[-2:]
    # Work in raster units (x right, y up). Export applies the two original GSDs.
    manager = SatelliteCropManager(satellite, torch.diag(torch.tensor([1., -1., 1.])),
                                   tile_size=model.satellite_encoder.tile_size, tile_gsd=args.tile_gsd / np.mean(gsd),
                                   patch_size=model.patch_size, max_side=max(h, w), tile_min_coverage=args.tile_min_coverage,
                                   expansion_ratio=args.crop_expansion_ratio, padding_m=args.crop_padding_m / np.mean(gsd))
    center = torch.tensor([(w - 1) / 2, -(h - 1) / 2], dtype=torch.float64)
    # Without a pose prior the supplied crop defines the initial footprint.
    crop = manager.crop(center, 0., (w, h))
    prior = InitialPosePrior(center, 0., 0., 0., 1., torch.eye(3))
    solver = Terra3rIncremental(model, manager, prior, initial_crop=crop, bootstrap_calls=args.bootstrap_calls,
                                       incremental_calls=args.calls, canonical_options=options)
    pending = None
    height = 0.

    def write_frames(node, data, count):
        # Convert each corrected map transform back to the fixed bootstrap frame for export_result.
        frame_ids, points, rgb = data
        rotations = base_rotation.T @ node.rotations
        centers = (node.xyz - base_center) @ base_rotation / base_scale
        for i in range(count):
            world = node.transform(points[i], i)
            xyz = (world - base_center) @ base_rotation / base_scale
            pose = torch.cat((rotations[i], centers[i, :, None]), 1)
            archive_frame(archive, frame_ids[i], xyz.float(), rgb[i], pose.float())

    for ids in chunk_indices(len(paths), solver.step):
        images = load_images([paths[i] for i in ids], size).to(device)
        result = solver.process(images, ids)
        geo, node = result['canonical'], result['current']
        if ids[0] == 0:
            crop = result['crop']
            phi, gravity, x_axis, y_axis = satellite_axes(result['output']['geo_state']['phi'])
            axes = (crop.pixel_to_global[:2, :2] / crop.gsd).to(phi) @ torch.stack((x_axis, y_axis))
            base_rotation = torch.vstack((axes, gravity)).double()
            base_scale = phi[5].double().exp() * crop.gsd
            base_center = F.pad(crop.pixels_to_global(phi[6:8]).to(base_rotation), (0, 1))
            raster_phi = phi.clone()
            raster_phi[5] += float(np.log(crop.gsd))
            raster_phi[6:8] = base_center[:2] * phi.new_tensor([1., -1.])
            base = Terra3rOfflineState(geo['origin'], geo['scale'], raster_phi, torch.tensor(gsd),
                                      torch.tensor(origin, dtype=torch.float64), (h, w))
        if pending is not None:
            write_frames(result['previous'], pending, solver.step)
        data = ids, geo['points'], images
        if solver.graph:
            pending = data
        else:
            node = node.with_z(node.translation.new_tensor(height))
            write_frames(node, data, len(ids))
            height = float(node.xyz[solver.step, 2])
        if args.animate:
            xy = torch.stack(list(solver.trajectory.values())) * torch.tensor(gsd) + base.satellite_origin_xy
            history.append({'frames': len(xy), 'cameras': xy.tolist()})
    if pending is not None:
        write_frames(node, pending, len(ids))
    return base


def run_mode(mode, model, satellite, paths, size, gsd, origin, config, args, out, device):
    archive = out / 'geometry'
    archive.mkdir(parents=True, exist_ok=True)
    if any(archive.glob('*.npz')):
        raise ValueError(f'{archive} is not empty; choose a new output directory')
    options = config.get('canonical_options', config.get('canonical', model.canonical_options))
    history = []
    if mode == 'offline':
        images = load_images(paths, size).to(device)
        solver = Terra3rOffline(model, satellite.to(device), gsd, origin, args.bootstrap_calls, options)
        output = solver.predict(images)['output']
        archive_window(archive, range(len(paths)), output, images, solver.state)
        state = solver.state
    elif mode == 'incremental':
        state = run_incremental(model, satellite, paths, size, gsd, origin, options, args, archive, device, history)
    names = [os.path.basename(path) for path in paths]
    exported = export_result(out, satellite, state, names, f'Terra3R {mode}', args.html)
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
    summary = {}
    for row, mode in enumerate(modes):
        for col, condition in enumerate(conditions):
            ax = axes[row, col]
            result = results[(mode, condition)]
            pred = result['cameras']
            plot_map(ax, image, pred, bounds=bounds, gt=ground_truth, cloud=result['points'][:, :2],
                     colors=result['colors'] / 255., size=.8, alpha=.72)
            metrics = {'sah_scale': float(np.exp(result['phi'][5])), 'canonical_scale': result['canonical_scale'],
                       'pixel_scale': result['pixel_scale'], 'metric_scale_xy': result['metric_scale_xy'],
                       'effective_gsd': result['effective_gsd']}
            finite_step = np.isfinite(pred[1:]).all(axis=1) & np.isfinite(pred[:-1]).all(axis=1)
            if finite_step.any():
                steps = np.linalg.norm(np.diff(pred, axis=0)[finite_step], axis=1)
                metrics.update(trajectory_step_mean_m=float(steps.mean()), trajectory_step_max_m=float(steps.max()))
            title = f'{mode} / {condition}'
            if ground_truth is not None:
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
    save_figure(fig, output / 'trajectory_comparison.png')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', nargs='+', choices=('offline', 'incremental'), default=['offline'])
    parser.add_argument('--images', required=True, help='UAV image directory or video')
    parser.add_argument('--satellite', required=True, help='correct fixed satellite crop image')
    parser.add_argument('--wrong-dop', help='optional wrong satellite crop for ablation')
    parser.add_argument('--shuffle', action='store_true', help='also test shuffled satellite patches')
    parser.add_argument('--gsd', type=float, nargs='+', required=True, help='original crop metres per pixel: GSD or GSD_X GSD_Y')
    parser.add_argument('--origin', type=float, nargs=2, default=(0., 0.), metavar=('X_LEFT', 'Y_TOP'),
                        help='absolute projected metres of crop upper-left boundary; defaults to local coordinates')
    parser.add_argument('--checkpoint', required=True, help='trained Terra3R .pt checkpoint')
    parser.add_argument('--image-size', type=int, nargs=2, metavar=('H', 'W'))
    parser.add_argument('--gt-csv', help='optional MovingDrone poses.csv (frame_id,x,y)')
    parser.add_argument('--gt-start', type=int, default=0)
    parser.add_argument('--gt-stride', type=int, help='GT frame interval (defaults to --stride)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--html', action='store_true', help='also export 3D HTML and PLY')
    parser.add_argument('--animate', action='store_true', help='also render incremental trajectory GIFs')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--bootstrap-calls', type=int, default=16)
    parser.add_argument('--calls', type=int, default=8)
    args = parser.parse_args()
    if args.gt_stride is None:
        args.gt_stride = args.stride
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint.get('architecture') != 'terra_ortho_height_v2':
        raise ValueError('Checkpoint is not a Terra3R Ortho Height checkpoint')
    if checkpoint.get('sah_parameterization') != 'pixel_v1':
        raise ValueError('This checkpoint uses the old SAH coordinate units; initialize pixel-scale SAH and fine-tune first')
    saved = checkpoint.get('args', {})
    grid = saved.get('satellite_crop', {})
    args.tile_gsd = grid.get('tile_gsd', .2)
    args.tile_min_coverage = grid.get('tile_min_coverage', 0.)
    args.crop_expansion_ratio = grid.get('crop_expansion_ratio', 1.3)
    args.crop_padding_m = grid.get('crop_padding_m', 10.)
    model = load_inference_model(checkpoint['model'], saved.get('model', {})).to(device).eval()
    del checkpoint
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
    ground_truth = None
    if args.gt_csv:
        with open(args.gt_csv, newline='') as file:
            poses = {int(row['frame_id']): (float(row['x']), float(row['y'])) for row in csv.DictReader(file)}
        ids = [args.gt_start + i * args.gt_stride for i in range(len(paths))]
        missing = [frame_id for frame_id in ids if frame_id not in poses]
        if missing:
            raise ValueError(f'Ground truth is missing frame IDs: {missing[:10]}')
        ground_truth = np.array([poses[frame_id] for frame_id in ids])
    size = tuple(args.image_size or saved.get('image_size', (252, 448)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                enabled=device.type == 'cuda'):
        for mode in dict.fromkeys(args.mode):
            for condition, satellite in conditions.items():
                print(f'Running {mode} / {condition}', flush=True)
                results[(mode, condition)] = run_mode(mode, model, satellite, paths, size, gsd, origin,
                                                      saved, args, out / mode / condition, device)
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
