"""Compare satellite-conditioned and original Solv3R two-pass geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from terra3r.loss import Terra3RLoss
from terra3r.loss.satellite import target_points
from terra3r.network import Terra3RNetwork
from train.train import geometry_metrics, move, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='experiments/terra3r_joint_alignment_stage1/best.pt')
    parser.add_argument('--config', default='train/config/default.json')
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--frame-step', type=int, default=1)
    parser.add_argument('--wrong-dop', required=True)
    parser.add_argument('--calls', type=int, default=16, help='Solver calls in each pass')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', default='experiments/terra3r_joint_alignment_ablation.json')
    args = parser.parse_args()

    from dataloader import TerraDataset
    config = json.loads(Path(args.config).read_text())
    dataset = TerraDataset([args.sequence], frames=args.frames, stride=1, frame_step=args.frame_step,
                           image_size=config['train']['image_size'], crop_max_side=config['train']['crop_max_side'])
    index = next(i for i, (_, ids) in enumerate(dataset.dataset.index) if ids[0] == args.start_frame)
    source = dataset[index]
    height, width = source['satellite'].shape[-2:]
    with Image.open(args.wrong_dop) as image:
        wrong = image.convert('RGB').resize((width, height), Image.Resampling.BILINEAR)
        wrong = torch.from_numpy(np.array(wrong, copy=True)).permute(2, 0, 1).float() / 255
    patches = source['satellite'].unfold(1, 14, 14).unfold(2, 14, 14)
    rows, cols = patches.shape[1:3]
    patches = patches.permute(1, 2, 0, 3, 4).reshape(-1, 3, 14, 14)
    permutation = torch.randperm(len(patches), generator=torch.Generator().manual_seed(42))
    shuffled = patches[permutation].reshape(rows, cols, 3, 14, 14).permute(2, 0, 3, 1, 4).reshape(3, height, width)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    device = torch.device(args.device)
    model = Terra3RNetwork(**config.get('model', {})).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    criterion = Terra3RLoss(**config['stages']['1']['loss'])
    results = {}
    refinements = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for name, image in (('correct', source['satellite']), ('wrong', wrong), ('shuffled', shuffled),
                            ('original', source['satellite'])):
            sample = move({**source, 'satellite': image}, device)
            sample['world_points'], sample['point_mask'] = target_points(sample)
            def metrics_for(output):
                values = criterion(output, None, sample)
                return {**geometry_metrics(output, sample), **{k: float(v) for k, v in values.items()}}
            def record(step, output):
                refinements.append({'joint_call': step, **metrics_for(output)})
            output, _ = predict(model, sample, steps=args.calls, use_satellite=name != 'original',
                                on_refinement=record if name == 'correct' else None)
            metrics = metrics_for(output)
            results[name] = metrics
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'checkpoint': args.checkpoint, 'step': checkpoint['step'],
                                  'sequence': args.sequence, 'frame_ids': source['frame_ids'].tolist(),
                                  'calls_per_pass': args.calls, 'conditions': results,
                                  'refinements': refinements}, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
