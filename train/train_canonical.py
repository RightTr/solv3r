"""Canonical SAH Phase A training entry point."""
import torch


def prepare_model(model, args, configure_stage):
    """Initialize Phase A directly from Stage 1 and train only the SAH."""
    if args.stage1_checkpoint:
        state = torch.load(args.stage1_checkpoint, map_location='cpu', weights_only=False)
        if state.get('architecture') != 'terra_joint_v3' or state.get('stage', 1) != 1:
            raise ValueError('Expected a Stage 1 Joint checkpoint')
        model.load_state_dict(state['model'], strict=True)
    configure_stage(model, args.stage, canonical_warmup=True)


def main():
    from .engine import main as train
    train(expected_mode='canonical')


if __name__ == '__main__':
    main()
