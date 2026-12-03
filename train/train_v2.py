"""Fine-tune SAH, then jointly train the original Stage 2 parameters."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import train


def freeze_for_sah(model):
    model.requires_grad_(False)
    model.sah.requires_grad_(True)


def sah_train_mode(model):
    model.eval()
    model.sah.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).parent / 'config' / 'v2.json'))
    parser.add_argument('--phase', type=int, choices=(1, 2))
    parser.add_argument('--init', help='initial Stage 2 checkpoint for phase 1')
    parser.add_argument('--resume', help='resume the specified phase')
    args, options = parser.parse_known_args()
    config = json.loads(Path(args.config).read_text())

    if args.phase is None:
        if args.resume:
            parser.error('--resume requires --phase')
        for phase in (1, 2):
            command = [sys.executable, '-m', 'train.train_v2', '--config', args.config,
                       '--phase', str(phase)]
            if phase == 1 and args.init:
                command += ['--init', args.init]
            subprocess.run(command + options, check=True)
        return

    if args.resume and args.init:
        parser.error('--init and --resume cannot be used together')
    if args.phase == 1:
        initial = args.init or config['initial_checkpoint']
    else:
        initial = args.init or str(Path(config['stages']['1']['train']['output']) / 'latest.pt')
    checkpoint_args = ['--resume', args.resume] if args.resume else ['--init', initial]
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], '--config', args.config, '--stage', str(args.phase),
                    *checkpoint_args, *options]
        args_stage_config = train.make_args()
    finally:
        sys.argv = original_argv
    train.main(args_stage_config, model_setup=freeze_for_sah if args.phase == 1 else None,
               train_mode=sah_train_mode if args.phase == 1 else None)


if __name__ == '__main__':
    main()
