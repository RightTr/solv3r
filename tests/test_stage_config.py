"""Offline smoke checks for the stage configuration and the two-state rollout.

No Solv3R weights or MovingDrone data are required.
Run: python tests/test_stage_config.py (from the package root).
"""
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import ModuleType
import torch

HERE = Path(__file__).resolve().parents[1]


def register(name, **attrs):
    mod = ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    if name in ('solv3r', 'terra3r', 'terra3r.network', 'terra3r.loss'):
        mod.__path__ = []
    sys.modules[name] = mod
    return mod


class DummyCriterion(torch.nn.Module):
    def __init__(self, lambda_match, lambda_geo, lambda_distill, lambda_sat, satellite_weights):
        super().__init__()
        self.args = (lambda_match, lambda_geo, lambda_distill, lambda_sat, satellite_weights)

    def forward(self, student_outputs, teacher_outputs, targets, satellite_state):
        return {'total': torch.tensor(0.), 'matching': torch.tensor(0.),
                'distill': torch.tensor(0.), 'geo_total': torch.tensor(0.),
                'sat_total': torch.tensor(0.)}


register('solv3r', Solv3R=object)
register('solv3r.model', remap_checkpoint=lambda x: x)
register('terra3r')
register('terra3r.loss', Terra3RLoss=DummyCriterion)
register('terra3r.loss.satellite', target_points=lambda s: (None, None))
register('terra3r.network', Terra3RNetwork=object)
register('terra3r.network.sah', satellite_uv_to_xy=lambda uv, bounds: uv)
register('terra3r.network.cameras', pose_enc_to_extri_intri=lambda *a: (None, None))
register('dataloader', TerraDataset=object)
register('train').__path__ = [str(HERE / 'train')]
spec = importlib.util.spec_from_file_location('train.train', HERE/'train'/'train.py')
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
config = json.loads((HERE/'train'/'config'/'default.json').read_text())
for stage in (1,2,3):
    settings = trainer.stage_settings(config, stage)
    criterion = trainer.make_criterion(settings)
    assert isinstance(criterion, DummyCriterion)
    assert settings['differentiable_calls'] == (4 if stage == 1 else 8)
    assert settings['loss']['lambda_match'] > 0
    assert (settings['loss']['lambda_distill'] > 0) == (stage > 1)
    if stage < 3:
        assert all(trainer.sample_pre_calls(settings, t) == 0 for t in (0,.5,1.))
    else:
        random.seed(42)
        assert 0 <= trainer.sample_pre_calls(settings, 0.) <= 8
        assert 16 <= trainer.sample_pre_calls(settings, 1.) <= 40

class TinyTwoState(torch.nn.Module):
    patch_start_idx = 0
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.1))
    def block(self, z, x0, pos, state, grid, patch_start_idx):
        attn = torch.softmax(z @ state['static'].T, -1)
        update = attn @ state['static']
        next_z = z + self.weight * update
        next_mem = state['memory'] + self.weight * attn.T @ z
        return next_z, {**state, 'memory': next_mem, 'attention': attn}

for cp in (False, True):
    model = TinyTwoState()
    x0 = torch.randn(2,4)
    static = torch.randn(3,4,requires_grad=True)
    sat = {'static':static, 'memory':torch.zeros_like(static), 'xy':torch.zeros(3,2)}
    out, state = trainer.rollout(model,x0,torch.zeros(2,2),sat,(1,2),steps=2,pre_steps=2,
                                 perturb=False,use_checkpoint=cp)
    assert state['attention'].requires_grad
    (out.square().mean()+state['memory'].square().mean()).backward()
    assert model.weight.grad is not None and torch.isfinite(model.weight.grad)
    assert static.grad is not None and torch.isfinite(static.grad).all()
print('PASS: stages 1/2/3, checkpointed/uncheckpointed two-state rollout and gradients')
