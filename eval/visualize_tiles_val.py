"""Render validation-window trajectories and coloured point clouds for Terra3R."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataloader import TerraDataset
from terra3r.export import write_html, write_ply
from terra3r.network import Terra3RNetwork
from terra3r.network.sah import satellite_axes
from train.terra3r_utils import move, predict
from train.validation import _poses_and_scales, alignment_projection, projected_metrics


def point_colours(rgb, mask, max_points, seed):
    ids = mask.flatten().nonzero().flatten()
    if ids.numel() > max_points:
        gen = torch.Generator(device=ids.device).manual_seed(seed)
        ids = ids[torch.randperm(ids.numel(), generator=gen, device=ids.device)[:max_points]]
    frame_ids = torch.div(ids, mask.shape[1] * mask.shape[2], rounding_mode='floor')
    pixel_ids = ids % (mask.shape[1] * mask.shape[2])
    y = torch.div(pixel_ids, mask.shape[2], rounding_mode='floor')
    x = pixel_ids % mask.shape[2]
    colors = rgb[frame_ids, :, y, x]
    return ids, colors


def vivid_rgb(colors):
    """Boost UAV texture saturation slightly so the cloud reads clearly over DOP."""
    values = colors.detach().float().cpu().numpy().clip(0, 1)
    hsv = rgb_to_hsv(values)
    hsv[:, 1] = np.clip(hsv[:, 1] * 1.75, 0, 1)
    hsv[:, 2] = np.clip(hsv[:, 2] * 1.08, 0, 1)
    return hsv_to_rgb(hsv).clip(0, 1)


def crop_pixels_to_full_dop(sample, pixels, full_hw):
    """Convert crop pixel coordinates through map coordinates to source-DOP pixels."""
    crop = sample['satellite_crop']
    xy = torch.as_tensor(pixels, dtype=torch.float32).reshape(-1, 2).cpu()
    world = crop.pixels_to_global(xy)
    h, w = full_hw
    xmin, ymin, xmax, ymax = sample['satellite_dop_bounds'].float().cpu()
    u = (world[:, 0] - xmin) / (xmax - xmin) * w - .5
    v = (ymax - world[:, 1]) / (ymax - ymin) * h - .5
    return torch.stack((u, v), -1).numpy()


@torch.inference_mode()
def render_one(model, sample, resolved, out_dir, max_points, step):
    device = sample['rgb'].device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        pred = predict(model, sample, steps=resolved['args']['solver_calls'])
    geo = pred['geo_state']
    options = resolved['args']['canonical_options']
    projection = alignment_projection(pred, sample, options)
    metrics = projected_metrics(pred, sample, *projection)
    canonical, pred_cameras, pred_pixels, gt_point_pixels, point_mask = projection
    gt_scale_m = float(_poses_and_scales(pred, sample, options)[-1])
    phi = geo['phi'].float()
    gt_cameras = sample['satellite_camera_pixels'].float()
    camera_mask = torch.isfinite(gt_cameras).all(-1)
    safe_camera = camera_mask & torch.isfinite(pred_cameras).all(-1)
    camera_err_px = (pred_cameras[safe_camera] - gt_cameras[safe_camera]).norm(dim=-1)
    gsd = sample['satellite_gsd'].float()
    camera_rmse_m = float(camera_err_px.square().mean().sqrt() * gsd) if camera_err_px.numel() else float('nan')
    point_mae_px = metrics.get('point_pixel_error_px', float('nan'))

    point_ids, colors = point_colours(sample['rgb'].float(), point_mask, max_points,
                                      seed=sum(map(ord, sample['sequence'])) + int(sample['frame_ids'][0]))
    pred_px = pred_pixels.reshape(-1, 2)[point_ids]
    gt_px = gt_point_pixels.reshape(-1, 2)[point_ids]
    color_np = (vivid_rgb(colors) * 255).astype(np.uint8)
    pred_px_np, gt_px_np = pred_px.cpu().numpy(), gt_px.cpu().numpy()
    pred_cam_np, gt_cam_np = pred_cameras.cpu().numpy(), gt_cameras.cpu().numpy()
    cam_valid_np = camera_mask.cpu().numpy()
    with Image.open(sample['satellite_dop_path']) as image:
        full_dop = np.asarray(image.convert('RGB'))
    full_h, full_w = full_dop.shape[:2]
    max_side = 2600
    display_scale = min(1., max_side / max(full_h, full_w))
    if display_scale < 1.:
        display_hw = (max(1, round(full_h * display_scale)), max(1, round(full_w * display_scale)))
        full_dop = np.asarray(Image.fromarray(full_dop).resize((display_hw[1], display_hw[0]), Image.Resampling.BILINEAR))
    display_h, display_w = full_dop.shape[:2]
    pred_px_np = crop_pixels_to_full_dop(sample, pred_px_np, (full_h, full_w)) * display_scale
    gt_px_np = crop_pixels_to_full_dop(sample, gt_px_np, (full_h, full_w)) * display_scale
    pred_cam_np = crop_pixels_to_full_dop(sample, pred_cam_np, (full_h, full_w)) * display_scale
    gt_cam_np = crop_pixels_to_full_dop(sample, gt_cam_np, (full_h, full_w)) * display_scale
    sat_img = full_dop.astype(np.float32) / 255.

    fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=180, constrained_layout=True)
    panels = [(axes[0], pred_px_np, pred_cam_np, 'Predicted points + GT / predicted cameras'),
              (axes[1], gt_px_np, pred_cam_np, 'GT points + GT / predicted cameras')]
    for ax, point_xy, cameras_xy, title in panels:
        ax.imshow(sat_img, origin='upper', alpha=.5)
        ax.scatter(point_xy[:, 0], point_xy[:, 1], c=color_np / 255., s=3.1,
                   alpha=.96, linewidths=0, rasterized=True, label='UAV coloured points')
        ax.plot(gt_cam_np[cam_valid_np, 0], gt_cam_np[cam_valid_np, 1], '-o', color='black',
                linewidth=2.2, markersize=4.2, markeredgecolor='white', markeredgewidth=.5,
                label='GT camera path')
        ax.plot(cameras_xy[cam_valid_np, 0], cameras_xy[cam_valid_np, 1], '-o', color='#ff1684',
                linewidth=2.0, markersize=3.6, markeredgecolor='white', markeredgewidth=.4,
                label='Predicted camera path')
        ax.set_xlim(-.5, display_w - .5); ax.set_ylim(display_h - .5, -.5); ax.set_aspect('equal')
        ax.set_title(title); ax.set_xlabel('Full DOP x (px)'); ax.set_ylabel('Full DOP y (px)')
        ax.legend(loc='upper right', fontsize=8, framealpha=.9)
        ax.grid(alpha=.15)
        # A short path can look like a single dot at full DOP scale.
        # Add a local crop while keeping the full-scene context visible.
        inset = ax.inset_axes([.04, .04, .36, .32])
        inset.imshow(sat_img, origin='upper', alpha=.5)
        inset.plot(gt_cam_np[cam_valid_np, 0], gt_cam_np[cam_valid_np, 1], '-o', color='black',
                   linewidth=1.6, markersize=5, markeredgecolor='white', markeredgewidth=.5)
        inset.plot(cameras_xy[cam_valid_np, 0], cameras_xy[cam_valid_np, 1], '-o', color='#ff1684',
                   linewidth=1.6, markersize=4.5, markeredgecolor='white', markeredgewidth=.4)
        for frame_number, (gx, gy) in enumerate(gt_cam_np):
            if cam_valid_np[frame_number]:
                inset.annotate(str(frame_number + 1), (gx, gy), xytext=(3, 3),
                               textcoords='offset points', fontsize=6, color='black')
        path_xy = np.concatenate((gt_cam_np[cam_valid_np], cameras_xy[cam_valid_np]), axis=0)
        if len(path_xy):
            centre = np.nanmedian(path_xy, axis=0)
            extent = max(float(np.nanmax(np.abs(path_xy - centre))), 4.0) * 2.8
            inset.set_xlim(centre[0] - extent, centre[0] + extent)
            inset.set_ylim(centre[1] + extent, centre[1] - extent)
        inset.set_title('trajectory zoom', fontsize=7)
        inset.tick_params(labelsize=6, length=2)
        inset.grid(alpha=.2)
    fig.suptitle(f"Step {step} · {sample['scene']} · frames {int(sample['frame_ids'][0])}–{int(sample['frame_ids'][-1])} · "
                 f"camera RMSE {camera_rmse_m:.2f} m · point error {point_mae_px:.1f} px")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / 'trajectory_pointcloud_on_dop.png', bbox_inches='tight')
    plt.close(fig)

    # Export the metric-scale 3D cloud in the same SAH/DOP coordinate system.
    _, gravity, _, _ = satellite_axes(phi)
    all_ids, all_colors = point_colours(sample['rgb'].float(), point_mask, max_points * 8,
                                        seed=1701 + int(sample['frame_ids'][0]))
    canon_flat = canonical['points'].reshape(-1, 3)[all_ids].float()
    px_flat = pred_pixels.reshape(-1, 2)[all_ids].float()
    def world(pixels):
        return sample['satellite_crop'].pixels_to_global(pixels.cpu()).to(device)
    xy_m = world(px_flat)
    z_m = (canon_flat * gravity).sum(-1) * phi[5].exp() * gsd
    xyz_pred = torch.cat((xy_m, z_m[:, None]), -1).cpu().numpy()
    rgb_pred = (vivid_rgb(all_colors) * 255).astype(np.uint8)
    gt_xy_m = world(gt_point_pixels.reshape(-1, 2)[all_ids].float())
    gt_height = sample['satellite_point_height_px'].reshape(-1)[all_ids].float() * gsd
    xyz_gt = torch.cat((gt_xy_m, gt_height[:, None]), -1).cpu().numpy()
    rgb_gt = rgb_pred.copy()
    pred_cam_xy = world(pred_cameras.float())
    gt_cam_xy = world(gt_cameras.float())
    cams_pred = np.tile(np.eye(4, dtype=np.float32), (len(pred_cam_xy), 1, 1))
    cams_gt = cams_pred.copy()
    cams_pred[:, :2, 3] = pred_cam_xy.cpu().numpy()
    cams_gt[:, :2, 3] = gt_cam_xy.cpu().numpy()
    cams_pred[:, 2, 3] = (canonical['cameras'].float() * gravity).sum(-1).cpu().numpy() * float(phi[5].exp() * gsd)
    absolute = sample['absolute_poses'].float()
    cams_gt[:, 2, 3] = (absolute[:, 2, 3] - absolute[0, 2, 3]).cpu().numpy()
    write_ply(out_dir / 'predicted_coloured_cloud.ply', xyz_pred, rgb_pred)
    write_ply(out_dir / 'gt_coloured_cloud.ply', xyz_gt, rgb_gt)
    write_html(out_dir / 'predicted_cloud_and_cameras.html', xyz_pred, rgb_pred, cams_pred,
               max_points=300000, title=f"{sample['sequence']} Terra3R step {step}")
    write_html(out_dir / 'gt_cloud_and_cameras.html', xyz_gt, rgb_gt, cams_gt,
               max_points=300000, title=f"{sample['sequence']} GT")

    result = {'sequence': sample['sequence'], 'frame_ids': sample['frame_ids'].cpu().tolist(),
              'camera_xy_rmse_m': camera_rmse_m, 'point_pixel_mean_error': point_mae_px,
              'point_count_rendered': int(len(xyz_pred)), 'valid_camera_frames': int(cam_valid_np.sum()),
              'checkpoint_step': step, 'point_error_m': point_mae_px * float(gsd),
              'gt_scale_m': gt_scale_m, 'pred_scale_m': float(phi[5].exp() * gsd),
              'point_coverage': metrics['point_inside_dop_fraction'],
              'initial_camera_xy_error_m': metrics['initial_camera_xy_error_m'],
              'refined_camera_xy_error_m': metrics['refined_camera_xy_error_m'], 'sah_scale': float(phi[5].exp()),
              'background': 'full source DOP (trajectory shown in full-DOP coordinates)',
              'files': ['trajectory_pointcloud_on_dop.png', 'predicted_coloured_cloud.ply',
                        'gt_coloured_cloud.ply', 'predicted_cloud_and_cameras.html', 'gt_cloud_and_cameras.html']}
    (out_dir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment', required=True)
    ap.add_argument('--checkpoint', default=None, help='defaults to latest.pt')
    ap.add_argument('--split', default=None, help='defaults to the resolved training split')
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--max-points', type=int, default=40000, help='Displayed points per 2D panel and 320k maximum per 3D cloud')
    ap.add_argument('--indices', type=int, nargs='+', default=[310, 869, 1489, 1676, 1986])
    args = ap.parse_args()
    exp = Path(args.experiment)
    resolved = json.loads((exp / 'resolved_config.json').read_text())
    train_args = resolved['args']
    split_file = Path(args.split or train_args['split'])
    split = json.loads(split_file.read_text())
    dataset = TerraDataset(split['val'], frames=train_args['frames'], stride=train_args['val_stride'],
                           image_size=tuple(train_args['image_size']), crop_max_side=train_args['crop_max_side'],
                           crop_seed=train_args['seed'], **train_args['satellite_crop'])
    checkpoint_path = Path(args.checkpoint or (exp / 'latest.pt'))
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False, mmap=True)
    model = Terra3RNetwork(**resolved.get('model', {}))
    model.load_state_dict(checkpoint['model'], strict=True)
    step = int(checkpoint.get('step', 0))
    del checkpoint
    model.to(args.device).eval()
    out_root = Path(args.out or (exp / f'visual_val_step{step}'))
    rows = []
    for index in args.indices:
        sample = move(dataset[index], args.device)
        label = f"{index:04d}_{Path(sample['sequence']).parent.name}_{Path(sample['sequence']).name}_frame{int(sample['frame_ids'][0])}"
        result = render_one(model, sample, resolved, out_root / label, args.max_points, step)
        result['dataset_index'] = index
        rows.append(result)
        print(json.dumps({'sequence': result['sequence'], 'index': index,
                          'camera_xy_rmse_m': result['camera_xy_rmse_m'],
                          'point_pixel_mean_error': result['point_pixel_mean_error'],
                          'output': str(out_root / label)}, ensure_ascii=False), flush=True)
    (out_root / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
    print(f'Wrote {out_root}', flush=True)


if __name__ == '__main__':
    main()
