"""Run canonical warm-up followed by joint training after validation passes."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def read_phase(path, phase):
    config = json.loads(Path(path).read_text())
    settings = {**config['train'], **config.get('stage2', {})}
    if (settings.get('stage') != 2 or settings.get('alignment_mode') != 'canonical' or
            settings.get('canonical_phase') != phase):
        raise ValueError(f'{path} must configure canonical Stage 2 {phase}')
    return settings


def file_version(path):
    if not path.is_file():
        return None
    info = path.stat()
    return info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size


def gate_warmup(output, steps, solver_calls, threshold, previous_versions):
    report = output / 'val' / f'step_{steps:06d}.json'
    checkpoint = output / 'latest.pt'
    for path in (report, checkpoint):
        if file_version(path) is None or file_version(path) == previous_versions.get(path):
            raise ValueError(f'Warm-up did not produce a fresh {path}')
    validation = json.loads(report.read_text())
    if validation.get('step') != steps:
        raise ValueError('Warm-up validation step does not match the configured final step')
    row = next((row for row in validation.get('results', []) if row.get('solver_calls') == solver_calls), None)
    value = row.get('sat_point_xy') if row else None
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value > threshold:
        raise ValueError(f'Warm-up sat_point_xy={value!r} exceeds threshold {threshold} or is missing')
    print(f'Warm-up passed: sat_point_xy={value:.6f} <= {threshold:.6f}', flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-config', default='train/config/canonical_teacher.json')
    parser.add_argument('--joint-config', default='train/config/canonical_joint.json')
    parser.add_argument('--stage1-checkpoint', help='Override the Stage 1 checkpoint for teacher warm-up')
    parser.add_argument('--max-sat-point-xy', type=float, default=.118)
    args = parser.parse_args()
    if not math.isfinite(args.max_sat_point_xy) or args.max_sat_point_xy < 0:
        parser.error('--max-sat-point-xy must be a finite non-negative number')
    teacher = read_phase(args.teacher_config, 'warmup')
    joint = read_phase(args.joint_config, 'joint')
    teacher_output = (ROOT / teacher['output']).resolve()
    if teacher_output == (ROOT / joint['output']).resolve():
        parser.error('Teacher and joint output directories must differ')
    launcher = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                f"--nproc_per_node={os.environ.get('GPUS', '2')}", '-m', 'train.train_canonical']
    report = teacher_output / 'val' / f"step_{teacher['steps']:06d}.json"
    checkpoint = teacher_output / 'latest.pt'
    previous_versions = {path: file_version(path) for path in (report, checkpoint)}
    warmup_args = ['--config', args.teacher_config]
    if args.stage1_checkpoint:
        warmup_args += ['--stage1-checkpoint', args.stage1_checkpoint]
    subprocess.run([*launcher, *warmup_args], cwd=ROOT, check=True)
    checkpoint = gate_warmup(teacher_output, teacher['steps'], teacher['solver_calls'],
                             args.max_sat_point_xy, previous_versions)
    subprocess.run([*launcher, '--config', args.joint_config, '--canonical-checkpoint', str(checkpoint)],
                   cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
