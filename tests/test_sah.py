"""Regression tests for single-pass satellite alignment."""
import unittest

import torch
from torch import nn

from terra3r.loss.satellite import satellite_loss
from terra3r.network import Terra3RNetwork
from terra3r.network.heads import alignment_mlp
from terra3r.network.sah import activate_phi, apply_alignment_delta, chunk_axes
from train.terra3r_utils import load_model_weights


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_tilt_across_reference_switch(self):
        initial = activate_phi(torch.tensor([.899, 0., .438, .6, .8, 5., 12., 15.]))
        axes = chunk_axes(initial)
        delta = torch.tensor([0., 0., 0., .01, 0., 0., 0.])
        phi, _ = apply_alignment_delta(initial, axes, torch.tensor(100.), delta)
        self.assertLess(initial[0], .9)
        self.assertGreater(phi[0], .9)
        self.assertLess((chunk_axes(phi) - axes).norm(), .02)

    def test_decode_and_projection_gradients(self):
        model = Terra3RNetwork(embed_dim=48, num_heads=3, head_dim=48, head_heads=3, tile_size=28)
        z = torch.randn(2, 9, 48, requires_grad=True)
        pos = model.rope_positions(2, 28, 28, z.device)
        sat = torch.randn(1, 5, 48, requires_grad=True)
        encoded = dict(anchor_features=torch.randn(1, 4, 48), grid_size=(2, 2))
        mask = torch.tensor([[True, True, True, True, False]])
        prior = torch.tensor([0., 0., -1., .6, .8, 5., 10., 15.])
        agl = torch.tensor(120.)
        args = (z, pos, sat, pos[:1, 4:], encoded, mask, prior, agl, (28, 28))
        out = model.decode_aligned(*args, supervised=True, extra_xy=torch.tensor([[20., 25.]]))
        geo = out['geo_state']
        self.assertEqual(set(geo), {'phi', 'agl_px', 'matching', 'satellite_height'})
        self.assertEqual(geo['matching']['uav'].shape, (2, 4, 48))
        expected = torch.cat((out['gravity'], prior[3:5], out['log_scale'], prior[6:]))
        torch.testing.assert_close(geo['phi'], expected)
        torch.testing.assert_close(geo['agl_px'], agl)
        torch.testing.assert_close(out['extra_xy'], torch.tensor([[20., 25.]]))

        targets = dict(satellite_camera_pixels=torch.randn(2, 2), satellite_gsd=torch.tensor(.2),
                       satellite_point_mask=torch.ones(2, 28, 28, dtype=torch.bool),
                       satellite_point_pixels=torch.randn(2, 28, 28, 2),
                       satellite_point_height_px=torch.randn(2, 28, 28),
                       agl_px=agl, agl_gt_px=torch.tensor(110.),
                       absolute_poses=torch.eye(4)[None], satellite_axes_xy=torch.eye(2))
        loss = satellite_loss(out, targets, canonical=out['canonical'])['sat_total']
        loss.backward()
        head = model.alignment_head.delta_head
        grad = head[-1].weight.grad
        self.assertTrue(grad.isfinite().all())
        self.assertTrue((grad.norm(dim=1) > 0).all())

        # The zero-initialized output layer passes gradients upstream after its first update.
        torch.optim.SGD(head.parameters(), lr=1e-3).step()
        sat.grad = None
        out = model.eval().decode_aligned(*args)
        self.assertNotIn('matching', out['geo_state'])
        satellite_loss(out, targets, canonical=out['canonical'])['sat_total'].backward()
        self.assertTrue(sat.grad.isfinite().all())
        self.assertGreater(sat.grad[:, 0].norm(), 0)
        self.assertGreater(sat.grad[:, 1:].norm(), 0)

    def test_legacy_readouts(self):
        old = nn.Module()
        old.alignment_head = nn.Module()
        old.alignment_head.delta_head = alignment_mlp(48, 3)
        height = old.alignment_head.agl_head = nn.Module()
        height.visual = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 64))
        height.delta = nn.Linear(64, 1)
        for param in old.parameters():
            nn.init.normal_(param, std=.2)
        new = nn.Module()
        new.alignment_head = nn.Module()
        new.alignment_head.delta_head = alignment_mlp(48, 7, hidden=320)
        load_model_weights(new, old.state_dict())
        features = torch.randn(8, 48)
        raw = new.alignment_head.delta_head(features)
        torch.testing.assert_close(raw[:, :3], old.alignment_head.delta_head(features))
        torch.testing.assert_close(raw[:, 3:6], torch.zeros(8, 3))
        torch.testing.assert_close(raw[:, 6:], height.delta(nn.functional.gelu(height.visual(features))))
