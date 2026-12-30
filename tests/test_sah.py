"""Regression tests for single-pass satellite alignment."""
import unittest

import torch

from terra3r.loss.satellite import satellite_loss
from terra3r.network import Terra3RNetwork
from terra3r.network.matching import matching_readout
from terra3r.network.sah import patch_rays


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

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
        kwargs = dict(intrinsics=torch.eye(3), gsd=.2)
        out = model.decode_aligned(*args, **kwargs, supervised=True, extra_xy=torch.tensor([[20., 25.]]))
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
        self.assertEqual(grad.shape[0], 4)
        for geometry_head in (model.alignment_head.gravity_head, model.alignment_head.scale_head):
            geometry_grad = geometry_head[-1].weight.grad
            self.assertTrue(geometry_grad.isfinite().all())
            self.assertGreater(geometry_grad.norm(), 0)
        self.assertTrue(grad.isfinite().all())
        self.assertTrue((grad.norm(dim=1) > 0).all())

        # The zero-initialized output layer passes gradients upstream after its first update.
        torch.optim.SGD(head.parameters(), lr=1e-3).step()
        sat.grad = None
        out = model.eval().decode_aligned(*args, **kwargs)
        self.assertNotIn('matching', out['geo_state'])
        phi = out['geo_state']['phi']
        torch.testing.assert_close(phi[:3], out['gravity'], rtol=0, atol=0)
        torch.testing.assert_close(phi[5:6], out['log_scale'], rtol=0, atol=0)
        satellite_loss(out, targets, canonical=out['canonical'])['sat_total'].backward()
        self.assertTrue(sat.grad.isfinite().all())
        self.assertGreater(sat.grad[:, 0].norm(), 0)
        self.assertGreater(sat.grad[:, 1:].norm(), 0)

    def test_patch_rays(self):
        pos = torch.tensor([[[1, 1], [2, 3]]]).expand(8, -1, -1)
        k = torch.tensor([[28., 0., 6.5], [0., 14., 6.5], [0., 0., 1.]])
        shared = patch_rays(pos, k, 14)
        torch.testing.assert_close(shared[0], torch.tensor([[0., 0.], [1., 1.]]))
        per_frame = k.repeat(8, 1, 1)
        per_frame[-1, 0, 0] *= 2
        rays = patch_rays(pos, per_frame, 14)
        torch.testing.assert_close(rays[:-1], shared[:-1])
        torch.testing.assert_close(rays[-1, 1], torch.tensor([.5, 1.]))

    def test_map_key_mask(self):
        q, k, v = torch.randn(1, 8, 4), torch.randn(1, 3, 4), torch.randn(1, 3, 6)
        mask = torch.tensor([[[False, True, False]]])
        torch.testing.assert_close(matching_readout(q, k, v, mask), v[:, 1:2].expand(-1, 8, -1))
        torch.testing.assert_close(matching_readout(q, k, v, mask & False), torch.zeros(1, 8, 6))

    def test_metric_readout(self):
        model = Terra3RNetwork(embed_dim=48, num_heads=3, head_dim=48, head_heads=3, tile_size=28)
        head = model.alignment_head
        with torch.no_grad():
            head.final_gates.fill_(1.)
            head.delta_head[-1].weight.normal_(std=.02)
        uav = torch.randn(8, 4, 48, requires_grad=True)
        cam = torch.randn(8, 1, 48, requires_grad=True)
        pos = model.rope_positions(8, 28, 28, uav.device)[:, 5:]
        view, spatial = torch.randn(1, 1, 48), torch.randn(1, 2, 48)
        k = torch.tensor([[28., 0., 13.5], [0., 28., 13.5], [0., 0., 1.]])
        encoded = []
        hook = head.map_pe.register_forward_pre_hook(lambda module, args: encoded.append(args[0]))
        outputs = []
        for gsd in (.15, .2, .3):
            # First map patch is 5 m east of the camera. Second is 8.4 m farther.
            origin = torch.tensor([6.5 - 5. / gsd, 6.5])
            prior = torch.cat((torch.tensor([0., 0., -1., 1., 0., 0.]), origin))
            coords = torch.tensor([[[1, 1], [1, 1 + round(8.4 / (14 * gsd))]]])
            xy, yaw, agl, matches, up, log_scale = head(view, spatial, coords, torch.ones(1, 2, dtype=torch.bool),
                prior, torch.tensor(100. / gsd), uav, pos, cam, k,
                gsd=gsd, supervised=True)
            self.assertEqual(matches['uav'].shape, (8, 4, 48))
            self.assertEqual(matches['satellite'].shape, (2, 48))
            torch.testing.assert_close(up.norm(dim=-1), torch.ones(8))
            outputs.append(torch.cat((xy - origin, agl[None], log_scale.exp().flatten())) * gsd)
        hook.remove()
        for local, output in zip(encoded, outputs):
            torch.testing.assert_close(local, torch.tensor([[[.1, 0.], [.268, 0.]]]))
            torch.testing.assert_close(output, outputs[0])
        outputs[0].sum().backward()
        for features in (cam, uav):
            self.assertTrue((features.grad.flatten(1).norm(dim=1) > 0).all())
        for module in (head.ray_pe[0], head.map_pe[0], head.height_pe):
            self.assertGreater(module.weight.grad.norm(), 0)
