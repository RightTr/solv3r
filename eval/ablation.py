"""Compare correct, wrong and shuffled satellite inputs across Terra3R inference modes."""
import argparse
import inspect
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader import TerraDataset
from eval.incremental import TerraIncrementalAlignment
from eval.plot_utils import plot_ablation
from eval.streaming import TerraStreamingAlignment, chunk_indices, load_inference_model
from terra3r.network.cameras import canonicalize_geometry
from terra3r.network.sah import project_to_satellite
from train.terra3r_utils import move, predict
from train.validation import first_camera_metrics, satellite_ablation_inputs

MODES = ('offline', 'incremental', 'streaming')


def sliding(model, sample, manager, prior, dataset, index, mode, name, options, calls, updates, tile_history=True):
    """Project every window into the first crop's pixels. Newer overlap predictions win."""
    first = sample['satellite_crop']

    def infer(model, window, steps):
        if name != 'correct' and 'tile_memory' in window:
            # Substitutions are generated per window, so their source pixels can change.
            window['tile_memory'].features.clear()
        if window['satellite_crop'] is first:
            window['satellite'] = sample['satellite']
        elif name != 'correct':
            window['scene'] = sample['scene']
            window['satellite'] = satellite_ablation_inputs(dataset, window, model.patch_size, index)[name]
        return predict(model, window, steps, overlap=2)

    kwargs = dict(initial_crop=first, canonical_options=options, infer=infer, bootstrap_calls=calls,
                  tile_history=tile_history)
    if mode == 'incremental':
        runner = TerraIncrementalAlignment(model, manager, prior, incremental_calls=updates, **kwargs)
    else:
        runner = TerraStreamingAlignment(model, manager, prior, calls=calls, **kwargs)
    cameras = torch.empty_like(sample['satellite_camera_pixels'], dtype=torch.float64)
    points = torch.empty_like(sample['satellite_point_pixels'])
    records = []
    for ids in chunk_indices(len(cameras)):
        frames = slice(ids[0], ids[-1] + 1)
        result = runner.process(sample['rgb'][frames], sample['frame_ids'][frames].tolist(),
                                features=sample['uav_features'][frames])
        records.append(result['record'])
        # Compose in float64 before moving to the GPU to avoid losing precision at large eastings.
        transform = first.global_to_pixel @ result['crop'].pixel_to_global
        for key, target in (('cameras', cameras), ('points', points)):
            pixels = project_to_satellite(result['canonical'][key], result['output']['geo_state']['phi'])
            affine = transform[:2].to(target)
            target[frames] = pixels.to(target) @ affine[:, :2].T + affine[:, 2]
    return cameras, points, records


def evaluate(sample, cameras, points, ids, records):
    gt = sample['satellite_camera_pixels']
    keep = sample['camera_mask'] & torch.isfinite(cameras).all(-1) & torch.isfinite(gt).all(-1)
    delta = (cameras[keep] - gt[keep]) * sample['satellite_gsd']
    errors = (points - sample['satellite_point_pixels']).norm(dim=-1)
    errors = errors[sample['satellite_point_mask'] & torch.isfinite(errors)]
    metrics = dict(camera_xy_rmse_m=float(delta.square().sum(-1).mean().sqrt()) if len(delta) else None,
                   point_pixel_mean_error=float(errors.mean()) if errors.numel() else None)
    metrics.update(first_camera_metrics(sample, sample['alignment_init'][6:8], cameras[0]))
    to_map = sample['satellite_crop'].pixels_to_global
    return dict(metrics=metrics, track=to_map(cameras[keep]).numpy(),
                cloud=to_map(points.reshape(-1, 2)[ids]).numpy(), chunks=records)


@torch.inference_mode()
def render(model, dataset, index, config, args, out):
    sample, manager, prior = dataset.window_with_prior(index, full_map=args.frames > 8)
    sample = move(sample, args.device)
    images = {'correct': sample['satellite'], **satellite_ablation_inputs(dataset, sample, model.patch_size, index)}
    sample['uav_features'] = model.encode_images(sample['rgb'])
    calls, options = config.get('solver_calls', 16), config.get('canonical_options', {})
    ids = sample['satellite_point_mask'].flatten().nonzero().flatten()
    ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(index))[:args.max_points]]
    rgb = sample['rgb'].movedim(1, -1).reshape(-1, 3)[ids].cpu().numpy()
    results = {}
    for mode in args.mode:
        results[mode] = {}
        for name, image in images.items():
            variant = {**sample, 'satellite': image}
            if mode == 'offline':
                pred = predict(model, variant, steps=calls)
                geo = canonicalize_geometry(pred['world_points'], pred['pose_enc'], **options)
                cameras = project_to_satellite(geo['cameras'], pred['geo_state']['phi'])
                points = project_to_satellite(geo['points'], pred['geo_state']['phi'])
                records = []
            else:
                cameras, points, records = sliding(model, variant, manager, prior, dataset, index, mode, name,
                                                   options, calls, args.incremental_calls, not args.no_tile_history)
            results[mode][name] = evaluate(sample, cameras, points, ids, records)

    frames = sample['frame_ids'].tolist()
    title = f"{sample['scene']}/{Path(sample['sequence']).name}   ·   Frames {frames[0]}–{frames[-1]}"
    gt = sample['satellite_crop'].pixels_to_global(sample['satellite_camera_pixels'][sample['camera_mask']])
    directory = out / f'window_{index:05d}'
    directory.mkdir(parents=True, exist_ok=True)
    plot_ablation(manager.image, sample['satellite_dop_bounds'].tolist(), title, gt.numpy(), rgb, images, results, directory)
    print(directory, flush=True)
    return dict(dataset_index=index, sequence=sample['sequence'], frame_ids=frames,
                modes={mode: dict(figure=f'{directory.name}/{mode}.png',
                                  variants={name: item['metrics'] for name, item in variants.items()},
                                  chunks={name: item['chunks'] for name, item in variants.items() if item['chunks']})
                       for mode, variants in results.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--indices', nargs='+', type=int, default=[0])
    parser.add_argument('--max-points', type=int, default=30000)
    parser.add_argument('--mode', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--frames', type=int, help='Frames per sample. Use 14 or 20 to run two or three chunks')
    parser.add_argument('--incremental-calls', type=int, default=8)
    parser.add_argument('--no-tile-history', action='store_true')
    args = parser.parse_args()
    resolved = json.loads((args.experiment / 'resolved_config.json').read_text())
    config = resolved['args']
    paths = json.loads((ROOT / config['split']).read_text())['val']
    if len({Path(p).parent.name for p in paths}) < 2:
        parser.error('Wrong satellite requires at least two validation scenes')
    if args.frames is None:
        args.frames = config['frames']
    if args.frames < 1 or args.max_points < 1 or args.incremental_calls < 1:
        parser.error('frames, max-points and incremental-calls must be positive')
    if set(args.mode) - {'offline'}:
        if args.frames < 8:
            parser.error('sliding modes require at least 8 frames')
        extra = (args.frames - 8) % 6
        if extra:
            args.frames -= extra
            print(f'Using {args.frames} frames in all modes to keep complete 8-frame chunks')
    # Historical experiments may contain retired crop settings.
    saved_crop = config.get('satellite_crop', resolved.get('satellite_crop', {}))
    supported = inspect.signature(TerraDataset).parameters
    crop = {key: value for key, value in saved_crop.items() if key in supported}
    dataset = TerraDataset(paths, frames=args.frames, stride=config['val_stride'], image_size=config['image_size'],
                           crop_max_side=config['crop_max_side'], crop_seed=config['seed'],
                           **crop)
    state = torch.load(args.checkpoint or args.experiment / 'latest.pt', map_location='cpu', weights_only=False, mmap=True)
    model = load_inference_model(state['model'], resolved.get('model', {}))
    step = state.get('step', 0)
    del state
    model.to(args.device).eval()
    out = args.out or args.experiment / f'satellite_ablation_step{step}'
    out.mkdir(parents=True, exist_ok=True)
    rows = [render(model, dataset, i, config, args, out) for i in args.indices]
    summary = dict(checkpoint_step=step, tile_history=bool(model.satellite_encoder.side and not args.no_tile_history),
                   windows=rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
