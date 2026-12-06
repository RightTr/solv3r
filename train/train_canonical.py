"""Canonical SAH warm-up and full joint training entry point."""
import torch


def prepare_model(model, args, configure_stage):
    """Initialize Phase A from Stage 1 or Phase B from a Phase A checkpoint."""
    if args.canonical_phase == 'warmup' and args.stage1_checkpoint:
        state = torch.load(args.stage1_checkpoint, map_location='cpu', weights_only=False)
        if state.get('architecture') != 'terra_joint_v3' or state.get('stage', 1) != 1:
            raise ValueError('Expected a Stage 1 Joint checkpoint')
        model.load_state_dict(state['model'], strict=True)
    if args.canonical_phase == 'joint' and args.canonical_checkpoint:
        state = torch.load(args.canonical_checkpoint, map_location='cpu', weights_only=False)
        old_args = state.get('args', {})
        if (state.get('architecture') != 'terra_joint_v3' or state.get('stage') != 2 or
                old_args.get('alignment_mode') != 'canonical' or old_args.get('canonical_phase') != 'warmup' or
                old_args.get('canonical_recipe') != args.canonical_recipe or
                old_args.get('canonical_options') != args.canonical_options):
            raise ValueError('Expected a compatible supervised canonical Phase A checkpoint')
        weights = dict(state['model'])
        # Phase A shares the UAV frame module with the satellite. Build the
        # separate Stage 2 module and initialize it from the actual Phase A weights.
        configure_stage(model, args.stage)
        prefix = 'refiner.satellite_frame.'
        for key in model.state_dict():
            if key.startswith(prefix):
                source = 'block.frame_attn.' + key[len(prefix):]
                weights[key] = weights[source].clone()
        model.load_state_dict(weights, strict=True)
    else:
        configure_stage(model, args.stage, canonical_warmup=args.canonical_phase == 'warmup')


def main():
    from .engine import main as train
    train(expected_mode='canonical')


if __name__ == '__main__':
    main()
