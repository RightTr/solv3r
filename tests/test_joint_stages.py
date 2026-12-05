import unittest
from unittest.mock import patch
import torch
from terra3r.network.block import SolverBlock, JointSolverBlock
from terra3r.network.layers import Attention


class JointStagesTest(unittest.TestCase):
    def test_masked_solver_matches_original(self):
        torch.manual_seed(7)
        block = SolverBlock(dim=16, num_heads=4)
        with torch.no_grad():
            block.g_frame.normal_(0, .2)
            block.g_global.normal_(0, .2)
        joint = JointSolverBlock(block)
        x = torch.randn(2, 5, 16)
        sat = torch.randn(1, 7, 16)
        state, original, satellite = x.clone(), x.clone(), sat.clone()
        for call in range(16):
            u = block._frame(original, x, None).reshape(1, -1, 16)
            original = block._rescale(block.global_attn(u, block.g_global)).reshape_as(x)
            state, satellite = joint(block, state, x, None, satellite, sat, None)
            if call + 1 in (1, 4, 8, 12, 16):
                torch.testing.assert_close(state, original, rtol=1e-6, atol=1e-6)

    def test_alignment_readout_uses_only_satellite_view(self):
        from terra3r.network.sah import SatelliteAlignmentHead
        head = SatelliteAlignmentHead(16)
        view = torch.randn(16, requires_grad=True)
        phi = head(view)
        self.assertEqual(phi.shape, (8,))
        torch.testing.assert_close(phi[:3].norm(), torch.tensor(1.))
        torch.testing.assert_close(phi[3:5].norm(), torch.tensor(1.))
        phi.sum().backward()
        self.assertGreater(view.grad.abs().sum().item(), 0.)

    def test_open_attention_reads_satellite(self):
        torch.manual_seed(11)
        layer = Attention(16, num_heads=4)
        x = torch.randn(1, 9, 16, requires_grad=True)
        masked = layer(x, uav_tokens=5, mask_sat_view=True)
        stats = {}
        opened = layer(x, uav_tokens=5, mask_sat_view=True, uav_sat_bias=-2., attention_stats=stats)
        self.assertFalse(torch.allclose(masked[:, :5], opened[:, :5]))
        self.assertGreater(stats['uav_sat_mass'].item(), 0)
        opened[:, :5].sum().backward()
        self.assertGreater(x.grad[:, 5:].abs().sum().item(), 0)
        x.grad = None
        layer(x, uav_tokens=5, mask_sat_view=True)[:, :5].sum().backward()
        self.assertEqual(x.grad[:, 5:].abs().sum().item(), 0)


    def test_matching_statistics_do_not_keep_early_attention_gradients(self):
        layer = Attention(16, num_heads=4)
        x = torch.randn(1, 9, 16, requires_grad=True)
        labels = {'heads': 2, 'uav_count': 5, 'sat_indices': torch.tensor([0, 1]),
                  'uav_indices': torch.tensor([1, 2]), 'supervise': False}
        layer(x, uav_tokens=5, matching=labels)
        self.assertFalse(labels['q_sat'].requires_grad)
        self.assertFalse(labels['k_uav'].requires_grad)
        labels['supervise'] = True
        layer(x, uav_tokens=5, matching=labels)
        self.assertTrue(labels['q_sat'].requires_grad)
        self.assertTrue(labels['k_uav'].requires_grad)

    def test_matching_supervises_only_final_call(self):
        from terra3r.loss.loss import Terra3RLoss
        first = torch.tensor(2., requires_grad=True)
        last = torch.tensor(4., requires_grad=True)
        phi = torch.tensor(1., requires_grad=True)
        outputs = {'world_points': phi, 'pose_enc': phi,
                   'geo_state': {'phi': phi, 'matching': [first, last]}}
        def geo(pred, target):
            return {'geo_total': phi * 0}
        def alignment(pred, target, weights):
            return {'sat_total': phi * 0}
        def matching(call, alignment_phi):
            return {name: call if name == 'match_loss' else call.detach() * 0 for name in
                    ('match_loss', 'match_recall1', 'match_recall3', 'match_su_mass', 'match_queries')}
        with patch('terra3r.loss.loss.geometry_loss', geo), \
             patch('terra3r.loss.loss.satellite_loss', alignment), \
             patch('terra3r.loss.loss.matching_loss', matching):
            result = Terra3RLoss(lambda_matching=.05)(outputs, {})
            self.assertAlmostEqual(result['match_loss'].item(), 4.)
            result['total'].backward()
            self.assertIsNone(first.grad)
            self.assertAlmostEqual(last.grad.item(), .05)

    def test_alignment_does_not_change_geometry_and_replay_uses_gt(self):
        from terra3r.loss.loss import Terra3RLoss
        geometry = torch.tensor(2., requires_grad=True)
        phi = torch.tensor(3., requires_grad=True)
        outputs = {'world_points': geometry, 'pose_enc': geometry,
                   'geo_state': {'phi': phi, 'matching': None}}
        def geo(pred, target):
            return {'geo_total': pred['world_points'].square()}
        def alignment(pred, target, weights):
            return {'sat_total': pred['world_points'] * phi + pred['pose_enc']}
        with patch('terra3r.loss.loss.geometry_loss', geo), patch('terra3r.loss.loss.satellite_loss', alignment):
            criterion = Terra3RLoss(lambda_geo=1., lambda_alignment=.2)
            criterion(outputs, {})['total'].backward()
            self.assertAlmostEqual(geometry.grad.item(), 4.)
            self.assertAlmostEqual(phi.grad.item(), .4, places=6)
            geometry.grad = None
            criterion(outputs, {}, replay=True)['total'].backward()
            self.assertAlmostEqual(geometry.grad.item(), 4.)


if __name__ == '__main__':
    unittest.main()
