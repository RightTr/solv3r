import unittest
from copy import deepcopy
import torch
from terra3r.network.block import SolverBlock, JointSolverBlock
from terra3r.loss.matching import matching_loss
from terra3r.network.sah import SatelliteAlignmentHead


class QKVDeltaTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.block = SolverBlock(dim=24, num_heads=4)
        with torch.no_grad():
            self.block.g_frame.fill_(1.)
            self.block.g_global.fill_(1.)
        self.joint = JointSolverBlock(self.block)
        self.x = torch.randn(2, 5, 24)
        self.sat = torch.randn(1, 7, 24)

    def labels(self):
        return {'heads': 2, 'sat_indices': torch.tensor([0, 1]), 'uav_indices': torch.tensor([1, 2, 6]),
                'positive': torch.tensor([[True, False, True], [False, True, False]]),
                'sat_grid': (2, 3), 'uav_sat_id': torch.tensor([0, 1, 0]), 'supervise': True}

    def test_masked_delta_changes_satellite_only_and_receives_gradient(self):
        baseline = deepcopy(self.joint)
        with torch.no_grad():
            self.joint.qkv_delta.query.weight.normal_(0, .1)
            self.joint.qkv_delta.key_value.weight.normal_(0, .1)
        a, sa = baseline(self.block, self.x, self.x, None, self.sat, self.sat, None, stage=1)
        labels = self.labels()
        b, sb = self.joint(self.block, self.x, self.x, None, self.sat, self.sat, None, stage=1, matching=labels)
        torch.testing.assert_close(a, b)
        self.assertFalse(torch.allclose(sa, sb))
        matching_loss(labels, sb[0, 0])['match_loss'].backward()
        self.assertGreater(self.joint.qkv_delta.query.weight.grad.abs().sum().item(), 0.)
        self.assertGreater(self.joint.qkv_delta.key_value.weight.grad.abs().sum().item(), 0.)
        self.assertTrue(all(p.grad is None for p in self.block.parameters()))
        self.assertGreater(labels['su_mass'].item(), 0.)
        self.assertLess(labels['su_mass'].item(), 1.)

    def test_alignment_gradient_and_stage2_unmasked(self):
        head = SatelliteAlignmentHead(24)
        z, sat = self.x, self.sat
        for _ in range(3):
            z, sat = self.joint(self.block, z, self.x, None, sat, self.sat, None, stage=1)
        head(sat[0, 0]).square().sum().backward()
        self.assertGreater(self.joint.qkv_delta.key_value.weight.grad.abs().sum().item(), 0.)
        perturbed = self.sat + torch.randn_like(self.sat)
        masked1, _ = self.joint(self.block, self.x, self.x, None, self.sat, self.sat, None, stage=1)
        masked2, _ = self.joint(self.block, self.x, self.x, None, perturbed, perturbed, None, stage=1)
        joint1, _ = self.joint(self.block, self.x, self.x, None, self.sat, self.sat, None, stage=2)
        joint2, _ = self.joint(self.block, self.x, self.x, None, perturbed, perturbed, None, stage=2)
        torch.testing.assert_close(masked1, masked2)
        self.assertFalse(torch.allclose(joint1, joint2))


if __name__ == '__main__':
    unittest.main()
