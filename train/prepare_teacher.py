"""Populate the frozen teacher cache for the configured training and validation windows."""
import argparse
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm

from dataloader import TerraDataset
from solv3r import Solv3R
from .cache import TeacherCache
from .train import teacher_predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='train/config/default.json')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    settings = config['train']
    split = json.loads(Path(config['paths']['split']).read_text())
    checkpoint = config['paths']['checkpoint']
    device = torch.device(args.device)
    cache = TeacherCache(settings['teacher_cache'], checkpoint, 'bf16')
    teacher = None
    for part, stride in (('train', settings['stride']), ('val', config['validation']['val_stride'])):
        dataset = TerraDataset(split[part], frames=settings['frames'], stride=stride,
                               image_size=settings['image_size'], crop_max_side=settings['crop_max_side'])
        for sample in tqdm(dataset, desc=f'Caching {part}'):
            key = cache.key(sample)
            if key.exists():
                continue
            if teacher is None:
                teacher = Solv3R.from_pretrained(checkpoint, device=str(device)).eval()
                teacher.requires_grad_(False)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = teacher_predict(teacher, sample, device, device)
            cache.put(key, output)


if __name__ == '__main__':
    main()
