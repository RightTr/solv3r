import unittest

import torch

from terra3r.network.block import BiCrossSolverBlock, SolverBlock


class BiCrossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.block = SolverBlock(16, 4)
        with torch.no_grad():
            self.block.g_frame.fill_(0.7)
            self.block.g_global.fill_(0.7)
        self.refiner = BiCrossSolverBlock(self.block, 16, 4)
        self.x = torch.randn(2, 7, 16)
        self.pos = torch.zeros(2, 7, 2)
        self.sat0 = torch.randn(1, 9, 16)
        self.satpos = torch.zeros(1, 9, 2)
        self.alignment = torch.randn(1, 1, 16)

    def test_frozen_uav_matches_original_for_16_calls(self):
        z = expected = self.x.clone()
        sat, alignment = self.sat0.clone(), self.alignment
        for _ in range(16):
            expected = self.block._frame(expected, self.x, self.pos).reshape(1, -1, 16)
            expected = self.block._rescale(self.block.global_attn(expected, self.block.g_global)).reshape_as(z)
            z, sat, alignment = self.refiner(self.block, z, self.x, self.pos, sat, self.sat0,
                                             self.satpos, alignment)
            torch.testing.assert_close(z, expected, atol=0, rtol=0)
        self.assertFalse(self.refiner.uav_scale.requires_grad)

    def test_cross_paths_and_alignment_have_gradients(self):
        z, sat, alignment = self.refiner(self.block, self.x, self.x, self.pos, self.sat0,
                                         self.sat0, self.satpos, self.alignment)
        alignment.square().mean().backward()
        self.assertGreater(self.refiner.satellite_from_uav.attention.in_proj_weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.refiner.alignment_from_scene.attention.in_proj_weight.grad.abs().sum().item(), 0)
        self.assertEqual(self.refiner.uav_from_satellite.attention.in_proj_weight.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(sat).all())
        self.assertTrue(torch.isfinite(z).all())

    def test_satellite_changes_alignment_without_changing_uav(self):
        first = self.refiner(self.block, self.x, self.x, self.pos, self.sat0, self.sat0,
                             self.satpos, self.alignment)
        other = torch.randn_like(self.sat0)
        second = self.refiner(self.block, self.x, self.x, self.pos, other, other,
                              self.satpos, self.alignment)
        torch.testing.assert_close(first[0], second[0], atol=0, rtol=0)
        self.assertFalse(torch.allclose(first[2], second[2]))

    def test_attention_weights_expose_cross_direction(self):
        q, kv = torch.randn(1, 5, 16), torch.randn(1, 9, 16)
        out, weights = self.refiner.uav_from_satellite(q, kv, need_weights=True)
        self.assertEqual(out.shape, (1, 5, 16))
        self.assertEqual(weights.shape, (1, 4, 5, 9))
        torch.testing.assert_close(weights.sum(-1), torch.ones(1, 4, 5))


if __name__ == '__main__':
    unittest.main()
