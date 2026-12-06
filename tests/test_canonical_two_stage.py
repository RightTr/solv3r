import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from train.engine import configure_stage, load_training_state, make_args, prepare_model, save_state
from terra3r.loss import Terra3RLoss
from terra3r.network.block import SolverBlock, JointSolverBlock
from terra3r.network.canonical import canonicalize_geometry
from terra3r.network.sah import SatelliteAlignmentHead

torch.set_num_threads(1)


class Satellite(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(8, 8)
        self.output_projection = nn.Linear(8, 8)
        self.position_projection = nn.Linear(8, 8)
        self.view_token = nn.Parameter(torch.randn(1, 1, 8))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(8, 8)
        self.block = SolverBlock(8, 2)
        self.refiner = JointSolverBlock(self.block)
        self.satellite_encoder = Satellite()
        self.alignment_head = SatelliteAlignmentHead(8)
        self.ray_head = nn.Linear(8, 8)
        self.depth_head = nn.Linear(8, 8)
        self.camera_head = nn.Linear(8, 8)
        with torch.no_grad():
            self.block.g_frame.fill_(1.)
            self.block.g_global.fill_(1.)
            self.refiner.satellite_gates.fill_(1.)


def args(*values):
    with patch.object(sys, 'argv', ['train', *values]):
        return make_args()[0]


def solver(model, stage):
    x = torch.randn(8, 2, 8)
    z = x.clone()
    sat = torch.cat((model.satellite_encoder.view_token,
                     model.satellite_encoder.output_projection(torch.randn(1, 2, 8))), 1)
    sat0 = sat
    calls = []
    for i in range(16):
        labels = {'heads': 2, 'sat_indices': torch.tensor([0, 1]), 'uav_indices': torch.tensor([1, 3, 5]),
                  'positive': torch.tensor([[True, False, True], [False, True, False]]),
                  'sat_grid': (1, 2), 'uav_sat_id': torch.tensor([0, 1, 0]), 'supervise': i == 15}
        z, sat = model.refiner(model.block, z, x, None, sat, sat0, None, stage=stage, matching=labels)
        calls.append(labels)
    pose = torch.zeros(8, 9)
    pose[:, 6] = 1.
    return z, {'world_points': z[:, 1, :3].reshape(8, 1, 1, 3) + 2., 'pose_enc': pose,
               'geo_state': {'phi': model.alignment_head(sat[0, 0]), 'matching': calls}}


class TwoStageTest(unittest.TestCase):
    def setUp(self):
        self.a = args('--stage', '1')
        self.b = args('--stage', '2')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'stage1.pt'
        self.source = Model()
        prepare_model(self.source, self.a, configure_stage)
        torch.save({'architecture': 'terra_joint_v3', 'stage': 1, 'args': vars(self.a),
                    'model': self.source.state_dict()}, self.path)

    def test_configs_mask_and_trainable_modules(self):
        self.assertEqual((self.a.stage, self.a.steps, self.a.alignment_mode), (1, 15000, 'canonical'))
        self.assertEqual((self.b.stage, self.b.steps, self.b.alignment_mode), (2, 3000, 'canonical'))
        self.assertEqual(args('--stage', '2').alignment_mode, 'canonical')
        self.assertTrue(all(p.requires_grad for p in self.source.refiner.qkv_delta.parameters()))
        self.assertTrue(all(p.requires_grad for p in self.source.alignment_head.parameters()))
        self.assertTrue(all(not p.requires_grad for p in self.source.block.parameters()))
        x, sat = torch.randn(8, 2, 8), torch.randn(1, 3, 8)
        z, _ = self.source.refiner(self.source.block, x, x, None, sat, sat, None, stage=1)
        uav = self.source.block._frame(x, x, None).reshape(1, 16, 8)
        uav = self.source.block.global_attn(uav, self.source.block.g_global)
        uav = self.source.block._rescale(uav).reshape_as(x)
        torch.testing.assert_close(z, uav)
        other = sat + torch.randn_like(sat)
        z_masked, _ = self.source.refiner(self.source.block, x, x, None, other, other, None, stage=1)
        z_joint, _ = self.source.refiner(self.source.block, x, x, None, sat, sat, None, stage=2)
        z_joint2, _ = self.source.refiner(self.source.block, x, x, None, other, other, None, stage=2)
        torch.testing.assert_close(z, z_masked)
        self.assertFalse(torch.allclose(z_joint, z_joint2))

    def test_stage2_strict_initialization_and_resume(self):
        self.b.stage1_checkpoint = str(self.path)
        model = Model()
        prepare_model(model, self.b, configure_stage)
        for key, value in self.source.block.frame_attn.state_dict().items():
            torch.testing.assert_close(value, model.refiner.satellite_frame.state_dict()[key])
        self.assertTrue(all(p.requires_grad for p in model.block.frame_attn.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        criterion = Terra3RLoss()
        save_state(Path(self.tmp.name), model, criterion, optimizer, scheduler, 2, self.b)
        state = torch.load(Path(self.tmp.name) / 'latest.pt', weights_only=False)
        copy = Model()
        configure_stage(copy, 2)
        opt = torch.optim.AdamW([p for p in copy.parameters() if p.requires_grad], lr=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        load_training_state(state, copy, criterion, opt, sched, self.b)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, copy.state_dict()[key])
        bad = torch.load(self.path, weights_only=False)
        bad['args']['alignment_mode'] = 'raw'
        torch.save(bad, self.path)
        with self.assertRaises(ValueError):
            prepare_model(Model(), self.b, configure_stage)

    def test_both_stages_forward_backward_and_scale(self):
        self.b.stage1_checkpoint = str(self.path)
        model2 = Model()
        prepare_model(model2, self.b, configure_stage)
        target = {'world_points': torch.ones(8, 1, 1, 3), 'absolute_poses': torch.eye(4).repeat(8, 1, 1),
                  'satellite_bounds': torch.tensor([-10., -10., 10., 10.])}
        for stage, model in ((1, self.source), (2, model2)):
            criterion = Terra3RLoss(lambda_geo=float(stage == 2), monitor_geometry=stage == 1)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
            z, output = solver(model, stage)
            result = canonicalize_geometry(output['world_points'].detach(), output['pose_enc'])
            pose = output['pose_enc'].clone()
            pose[:, :3] *= 2
            scaled = canonicalize_geometry(output['world_points'].detach() * 2, pose)
            torch.testing.assert_close(result['points'], scaled['points'])
            # DVLT is unavailable locally; the geometry surrogate tests solver gradients.
            with patch('terra3r.loss.loss.geometry_loss', return_value={'geo_total': z.square().mean()}):
                losses = criterion(output, target)
            for key in ('total', 'geo_total', 'sat_total', 'match_loss'):
                self.assertTrue(torch.isfinite(losses[key]).item(), key)
            optimizer.zero_grad()
            losses['total'].backward()
            self.assertIsNotNone(model.alignment_head.readout[-1].weight.grad)
            self.assertIsNotNone(model.refiner.qkv_delta.key_value.weight.grad)
            if stage == 2:
                self.assertIsNotNone(model.block.global_attn.norm1.weight.grad)
            optimizer.step()


if __name__ == '__main__':
    unittest.main()
