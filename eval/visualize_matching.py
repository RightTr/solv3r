"""Render GT satellite-to-UAV patch correspondences for a dataset window."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from dataloader import TerraDataset
from terra3r.loss.matching import matching_labels


def image(tensor):
    return Image.fromarray((tensor.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', default='train/config/movingdrone_tiles_split.json')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--output', default='matching_examples')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--patch-size', type=int, default=14)
    parser.add_argument('--queries', type=int, default=8)
    args = parser.parse_args()
    paths = json.loads(Path(args.split).read_text())['val']
    sample = TerraDataset(paths, frames=args.frames)[args.index]
    patch = args.patch_size
    grid = tuple(n // patch for n in sample['satellite'].shape[-2:])
    labels = matching_labels(sample, patch, grid, patch_start=5, max_queries=args.queries)
    if labels is None:
        raise ValueError('No valid matching patches in this window')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    _, _, h, w = sample['rgb'].shape
    per_view = (h // patch) * (w // patch)
    satellite = image(sample['satellite'])
    for j, cell in enumerate(labels['sat_indices'].tolist()):
        sat = satellite.copy()
        x, y = cell % grid[1], cell // grid[1]
        ImageDraw.Draw(sat).rectangle((x * patch, y * patch, (x + 1) * patch - 1, (y + 1) * patch - 1), outline='red', width=3)
        sat.save(output / f'{j:02d}_satellite.png')
        indices = labels['uav_indices'][labels['positive'][j]].tolist()
        for view in range(len(sample['rgb'])):
            frame = image(sample['rgb'][view])
            draw = ImageDraw.Draw(frame)
            found = False
            for idx in indices:
                if idx // (5 + per_view) != view:
                    continue
                p = idx % (5 + per_view) - 5
                px, py = p % (w // patch), p // (w // patch)
                draw.rectangle((px * patch, py * patch, (px + 1) * patch - 1, (py + 1) * patch - 1), outline='red', width=2)
                found = True
            if found:
                frame.save(output / f'{j:02d}_uav_{view:02d}.png')


if __name__ == '__main__':
    main()
