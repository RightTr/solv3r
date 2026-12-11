"""Continue a joint Terra3R checkpoint with mixed solver-dynamics training."""
from pathlib import Path
import random

import torch

from .train_terra3r import TrainingStep, main


class SolverDynamicsTrainingStep(TrainingStep):
    def __init__(self, model, criterion, config):
        super().__init__(model, criterion)
        self.options = config['solver_dynamics']
        options = self.options
        probabilities = [options['fixed_probability'], options['continuation_probability'],
                         options['reset_probability']]
        if any(p < 0 for p in probabilities) or abs(sum(probabilities) - 1.) > 1e-6:
            raise ValueError('Solver dynamics probabilities must be nonnegative and sum to 1')
        if (options['pre_calls_min'] < 1 or options['pre_calls_max'] < options['pre_calls_min']
                or options['grad_calls'] < 1 or not 0 < options['reset_fraction'] <= 1
                or options['noise_std'] < 0 or not 0 <= options['noise_probability'] <= 1):
            raise ValueError('Invalid solver dynamics rollout settings')
        self.rollout_info = {}

    def solve_states(self, x0, pos, tokens, positions, mask, calls):
        options = self.options
        draw = random.random()
        if draw < options['fixed_probability']:
            self.rollout_info = {'rollout_mode': 'fixed', 'pre_calls': 0, 'grad_calls': calls}
            return super().solve_states(x0, pos, tokens, positions, mask, calls)

        reset = draw >= options['fixed_probability'] + options['continuation_probability']
        pre_calls = random.randint(options['pre_calls_min'], options['pre_calls_max'])
        with torch.no_grad():
            z, satellite = self.model.solve_iterations(x0, pos, tokens, positions, mask, calls=pre_calls)
            if reset:
                views = z.shape[1]
                count = max(1, min(views, round(views * options['reset_fraction'])))
                reset_mask = torch.zeros(z.shape[:2], dtype=torch.bool, device=z.device)
                for batch_index in range(z.shape[0]):
                    reset_mask[batch_index, torch.randperm(views, device=z.device)[:count]] = True
                z = torch.where(reset_mask[..., None, None], x0.detach(), z)
                perturbation = 'reset'
            elif random.random() < options['noise_probability']:
                z = z + torch.randn_like(z) * options['noise_std']
                perturbation = 'noise'
            else:
                perturbation = 'identity'
        self.rollout_info = {'rollout_mode': 'reset' if reset else 'continuation',
                             'perturbation': perturbation, 'pre_calls': pre_calls,
                             'grad_calls': options['grad_calls']}
        # The full satellite state is carried forward; its original input remains
        # tokens so that the refiner keeps injecting the same satellite features.
        return self.model.solve_iterations(x0, pos, satellite.detach(), positions, mask,
                                           calls=options['grad_calls'], initial_z=z.detach(),
                                           satellite0=tokens)


def configure_dynamics(model, config):
    if model.uav_satellite_injection is not None:
        raise ValueError('Solver dynamics experiment requires uav_satellite_injection=false')
    model.requires_grad_(False)
    model.block.requires_grad_(True)
    model.refiner.requires_grad_(True)
    model.alignment_head.requires_grad_(True)
    if model.alignment_head.mode == 'refine4':
        model.alignment_head.norm.requires_grad_(False)
        model.alignment_head.readout.requires_grad_(False)


if __name__ == '__main__':
    main(default_config=str(Path(__file__).parent / 'config' / 'finetune_solver_dynamics.json'),
         training_step_factory=SolverDynamicsTrainingStep, configure_extra=configure_dynamics,
         require_init=True)
