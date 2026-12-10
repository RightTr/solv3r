"""Incremental global alignment using all observed UAV frames."""
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataclasses import dataclass

import torch

from terra3r.network.cameras import canonicalize_geometry
from eval.alignment import global_alignment


@dataclass
class TerraIncrementalState:
    x0: torch.Tensor
    z: torch.Tensor
    pos: torch.Tensor
    satellite_features: torch.Tensor
    satellite_spatial: torch.Tensor
    satellite_gsd: torch.Tensor
    satellite_origin_xy: torch.Tensor
    satellite_hw: tuple
    canonical_origin: torch.Tensor
    canonical_scale: torch.Tensor
    global_phi: torch.Tensor
    frame_ids: list
    image_size: tuple


class TerraIncrementalAlignment:
    """Infer with six initial frames and up to three additional frames per step.

    Images must be preprocessed like offline inputs and placed on the model's
    device. One satellite crop, effective GSD and origin are fixed for the session.
    All historical UAV tokens remain in the solver, so memory grows with length.
    """

    def __init__(self, model, satellite_image, satellite_gsd, satellite_origin_xy=(0., 0.), bootstrap_calls=16,
                 incremental_calls=8, canonical_options=None,
                 persist_satellite=True):
        self.model = model
        self.satellite_image = satellite_image.detach().clone()
        self.satellite_gsd = torch.as_tensor(satellite_gsd, device=satellite_image.device, dtype=torch.float32).expand(2).clone()
        self.satellite_origin_xy = torch.as_tensor(satellite_origin_xy, device=satellite_image.device, dtype=torch.float32).clone()
        self.bootstrap_calls = bootstrap_calls
        self.incremental_calls = incremental_calls
        self.canonical_options = canonical_options or {}
        self.persist_satellite = persist_satellite
        self.state = None

    def _encode(self, images, first):
        features = self.model.encode_images(images)
        count, _, height, width = images.shape
        # Only the sequence's first image receives the reference camera token.
        tokens = self.model.view_tokens(count if first else count + 1)
        if not first:
            tokens = tokens[1:]
        x0 = torch.cat((tokens, features), dim=1).float()
        pos = self.model.rope_positions(count, height, width, images.device)
        return x0, pos

    @torch.inference_mode()
    def bootstrap(self, images, frame_ids=None):
        """Initialize from six frames and return their globally aligned output."""
        if self.state is not None:
            raise ValueError('This incremental session has already been initialized')
        if images.ndim != 4 or images.shape[0] != 6:
            raise ValueError('Bootstrap requires six images [6, 3, H, W]')
        ids = list(range(6)) if frame_ids is None else list(frame_ids)
        if len(ids) != 6 or len(set(ids)) != 6:
            raise ValueError('Bootstrap requires six distinct frame IDs')
        x0, pos = self._encode(images, first=True)
        encoder = self.model.satellite_encoder
        sat_features = encoder.backbone((self.satellite_image[None] - encoder._mean) / encoder._std)
        satellite = self.model.encode_satellite(self.satellite_image[None], features=sat_features)
        z, geo = self.model.solve(x0, pos, satellite, calls=self.bootstrap_calls,
                                  return_satellite_state=True)
        height, width = images.shape[-2:]
        output = self.model.decode(z, height, width, pos)
        canonical = canonicalize_geometry(output['world_points'], output['pose_enc'], **self.canonical_options)
        self.state = TerraIncrementalState(
            x0=x0.detach(), z=z.detach(), pos=pos.detach(),
            satellite_features=sat_features.detach(), satellite_spatial=geo['satellite_spatial'].detach(),
            satellite_gsd=self.satellite_gsd, satellite_origin_xy=self.satellite_origin_xy,
            satellite_hw=tuple(self.satellite_image.shape[-2:]), canonical_origin=canonical['origin'].detach(),
            canonical_scale=canonical['scale'].detach(), global_phi=geo['phi'].detach(),
            frame_ids=ids, image_size=(height, width),
        )
        return self._global_output(output)

    @torch.inference_mode()
    def add_frames(self, new_images, frame_ids=None):
        """Append one to three new frames, then update all accumulated UAV states."""
        state = self.state
        if state is None:
            raise ValueError('Call bootstrap before adding frames')
        if new_images.ndim != 4 or not 1 <= new_images.shape[0] <= 3:
            raise ValueError('Add one to three images [N, 3, H, W]')
        if tuple(new_images.shape[-2:]) != state.image_size:
            raise ValueError('All UAV images must have the same dimensions')
        count = new_images.shape[0]
        ids = list(range(len(state.frame_ids), len(state.frame_ids) + count)) if frame_ids is None else list(frame_ids)
        if len(ids) != count or len(set(ids)) != count or set(ids).intersection(state.frame_ids):
            raise ValueError('New frame IDs must be unique and match the image count')
        x0_new, pos_new = self._encode(new_images, first=False)
        x0 = torch.cat((state.x0, x0_new), dim=0)
        pos = torch.cat((state.pos, pos_new), dim=0)
        initial_z = torch.cat((state.z, x0_new), dim=0)
        satellite = self.model.encode_satellite(self.satellite_image[None], features=state.satellite_features)
        z, geo = self.model.solve(
            x0, pos, satellite, calls=self.incremental_calls, initial_z=initial_z,
            satellite_spatial=state.satellite_spatial if self.persist_satellite else None,
            return_satellite_state=True,
        )
        state.x0, state.pos, state.z = x0.detach(), pos.detach(), z.detach()
        state.satellite_spatial = geo['satellite_spatial'].detach()
        state.global_phi = geo['phi'].detach()
        state.frame_ids.extend(ids)
        return self.decode_global()

    @torch.inference_mode()
    def decode_global(self):
        """Decode every observed frame and project it with the latest global phi."""
        state = self.state
        if state is None:
            raise ValueError('Call bootstrap before decoding')
        output = self.model.decode(state.z, *state.image_size, state.pos)
        return self._global_output(output)

    def _global_output(self, output):
        state = self.state
        return {'frame_ids': list(state.frame_ids), **global_alignment(
            output, state.canonical_origin, state.canonical_scale, state.global_phi, state.satellite_gsd, state.satellite_origin_xy)}

    def get_state(self):
        return self.state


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
