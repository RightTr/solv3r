"""Canonical SAH teacher warm-up and joint training entry point."""
from copy import deepcopy

import torch


def prepare_model(model, args, configure_stage):
    """Initialize a canonical teacher or student from the appropriate checkpoint."""
    warmup = args.canonical_phase == 'warmup'
    configured = False
    if args.stage1_checkpoint:
        state = torch.load(args.stage1_checkpoint, map_location='cpu', weights_only=False)
        if state.get('architecture') != 'terra_joint_v3' or state.get('stage', 1) != 1:
            raise ValueError('Expected a stage 1 Joint checkpoint')
        model.load_state_dict(state['model'], strict=True)
    if args.canonical_checkpoint:
        state = torch.load(args.canonical_checkpoint, map_location='cpu', weights_only=False)
        old_args = state.get('args', {})
        if (state.get('architecture') != 'terra_joint_v3' or state.get('stage') != 2 or
                old_args.get('alignment_mode') != 'canonical' or old_args.get('canonical_phase') not in ('warmup', 'joint')):
            raise ValueError('Expected a canonical warm-up or joint checkpoint')
        if old_args['canonical_phase'] == 'joint':
            configure_stage(model, args.stage)
            configured = True
        model.load_state_dict(state['model'], strict=True)
    teacher = deepcopy(model.alignment_head).requires_grad_(False).eval() if warmup else None
    if not configured:
        configure_stage(model, args.stage, canonical_warmup=warmup)
    return warmup, teacher


def main():
    from .engine import main as train
    train(expected_mode='canonical')


if __name__ == '__main__':
    main()
