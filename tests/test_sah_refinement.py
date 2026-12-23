import math
import unittest
from unittest.mock import patch

import torch

from terra3r.loss.satellite import _yaw_target, satellite_loss
from terra3r.network.network import Terra3RNetwork


class SAHRefinementTests(unittest.TestCase):
    def test_view_recurrence_and_spatial_mask(self):
        model = Terra3RNetwork(embed_dim=48, num_heads=4, head_dim=48, head_heads=4,
                               sah_iterations=4, pose_graph=True)
        head = model.alignment_head
        with torch.no_grad():
            head.final_gates.fill_(1.)
            head.delta_head[-1].weight.normal_(std=.001)
        tokens = torch.randn(1, 5, 48, requires_grad=True)
        pos = torch.tensor([[[0, 0], [1, 1], [1, 2], [2, 1], [2, 2]]])
        mask = torch.tensor([[True, True, False, True, True]])
        seen = []
        head.register_forward_hook(lambda _, args, out: seen.append((args, out)))
        geometry = dict(gravity=torch.tensor([0., 0., -1.]), log_scale=torch.ones(1),
                        camera_tokens=torch.randn(2, 48))
        with patch.object(model, 'decode', return_value=geometry), \
             patch.object(model, 'decode_satellite_height', return_value=torch.zeros(1, 28, 28)):
            output = model.decode_aligned(tokens, None, tokens, pos, {'grid_size': (2, 2)},
                                          mask, None, (28, 28))
        state = output['geo_state']
        self.assertEqual(len(seen), 4)
        self.assertEqual(state['sah_history'].shape, (4, 8))
        self.assertTrue(torch.isfinite(state['xy_precision']))
        for i, ((view, spatial, coords, valid, prior), _) in enumerate(seen):
            torch.testing.assert_close(view, seen[i-1][1][2] if i else tokens[:, :1])
            torch.testing.assert_close(spatial, tokens[:, 1:])
            torch.testing.assert_close(coords, pos[:, 1:])
            torch.testing.assert_close(valid, mask[:, 1:])
            if i:
                torch.testing.assert_close(prior, state['sah_history'][i-1])
        seen[0][1][2].retain_grad()
        state['phi'][6:].sum().backward()
        self.assertGreater(seen[0][1][2].grad.norm().item(), 0)
        self.assertEqual(tokens.grad[0, 2].norm().item(), 0)

    def test_yaw_in_rotated_map_and_reconstruction(self):
        pose = torch.zeros(1, 9)
        pose[0, 5:7] = math.sqrt(.5)  # +90 degrees about Z
        gt = torch.diag(torch.tensor([1., -1., -1., 1.]))[None]
        targets = dict(absolute_poses=gt, satellite_axes_xy=torch.tensor([[0., 1.], [1., 0.]]))
        yaw = _yaw_target(dict(pose_enc=pose), targets)
        torch.testing.assert_close(yaw, torch.tensor([1., 0.]))

    def test_direct_losses_and_iteration_weights(self):
        history = torch.tensor([[0., 0., -1., 0., 1., 0., 512., 0.],
                                [0., 0., -1., 1., 0., 0., 0., 0.]], requires_grad=True)
        outputs = dict(geo_state=dict(phi=history[-1], sah_history=history),
                       pose_enc=torch.tensor([[0., 0., 0., 0., 0., 0., 1., 1., 1.]]))
        targets = dict(absolute_poses=torch.eye(4)[None], satellite_axes_xy=torch.diag(torch.tensor([1., -1.])),
                       satellite_camera_pixels=torch.zeros(1, 2), satellite_point_mask=torch.tensor([True]),
                       satellite_point_pixels=torch.zeros(1, 2), satellite_point_height_px=torch.zeros(1))
        canonical = dict(points=torch.zeros(1, 3), cameras=torch.zeros(1, 3))
        losses = satellite_loss(outputs, targets, dict(xy=.5, yaw=.5), canonical=canonical, gamma=.8)
        self.assertAlmostEqual(losses['sat_yaw'].item(), .8 / 1.8)
        self.assertAlmostEqual(losses['sat_xy'].item(), .995 / 2 * .8 / 1.8)
        expected = losses['sat_camera_xy'] + losses['sat_point_3d'] + .5 * (losses['sat_xy'] + losses['sat_yaw'])
        torch.testing.assert_close(losses['sat_total'], expected)
        losses['sat_total'].backward()
        self.assertTrue(torch.isfinite(history.grad).all())
        final = satellite_loss(outputs, targets, dict(xy=.5, yaw=.5), canonical=canonical)
        self.assertEqual(final['sat_total'].item(), 0.)
