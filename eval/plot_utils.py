"""Satellite ablation plots in the original DOP coordinate system."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F

COLORS = {'correct': '#db1676', 'wrong': '#087ac1', 'shuffle': '#ee7800'}


def plot_ablation(dop, bounds, title, gt, rgb, images, results, out):
    """Use identical map and detail extents across all modes and satellite inputs."""
    left, bottom, right, top = bounds
    scale = min(1., 2000 / max(dop.shape[-2:]))
    background = F.interpolate(dop[None], scale_factor=scale, mode='area')[0].movedim(0, -1).mul(255).byte()
    cameras = np.concatenate([gt] + [v['track'] for variants in results.values() for v in variants.values()])
    cameras = cameras[np.isfinite(cameras).all(-1)]
    if len(cameras):
        x, y = (cameras.min(0) + cameras.max(0)) / 2
        r = max(2., np.ptp(cameras, axis=0).max() * .7)

    for mode, variants in results.items():
        fig, axes = plt.subplots(3, 3, figsize=(15, 12), height_ratios=[1, .8, .6], layout='constrained')
        for (name, color), (overview, zoom, tile) in zip(COLORS.items(), axes.T):
            result = variants[name]
            for ax in (overview, zoom):
                ax.imshow(background, extent=(left, right, bottom, top), origin='upper', alpha=.45)
                ax.set_autoscale_on(False)
                ax.plot(*gt.T, '-o', color='black', mec='white', label='GT')
                ax.plot(*result['track'].T, '-o', color=color, mec='white', ms=5, label=name)
                ax.set_axis_off()
            overview.scatter(*result['cloud'].T, c=rgb, s=1.5, linewidths=0)
            zoom.legend(fontsize=8, loc='upper right')
            rmse = result['metrics']['camera_xy_rmse_m']
            mae = result['metrics']['point_pixel_mean_error']
            camera = f'{rmse:.2f} m' if rmse is not None else 'N/A'
            point = f'{mae:.1f} px' if mae is not None else 'N/A'
            overview.set_title(f'{name.title()}\nCamera RMSE {camera}   ·   Point error {point}', color=color)
            m = result['metrics']
            if 'refined_first_camera_xy_error_m' in m:
                zoom.set_title(f"First frame error (m)   ·   Center {m['center_first_camera_xy_error_m']:.1f}"
                               f"   Prior {m['initial_first_camera_xy_error_m']:.1f}"
                               f"   Pred {m['refined_first_camera_xy_error_m']:.1f}", fontsize=10)
            tile.imshow(images[name].movedim(0, -1).clamp(0, 1).cpu().numpy())
            tile.set_axis_off()
            tile.set_title('First satellite crop' if mode != 'offline' else 'Satellite input')
        if len(cameras):
            plt.setp(axes[1], xlim=(x - r, x + r), ylim=(y - r, y + r))
        fig.suptitle(f'{mode.title()}   ·   {title}', weight='bold')
        fig.savefig(out / f'{mode}.png', dpi=160)
        plt.close(fig)
