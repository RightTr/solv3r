import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch import nn

from terra3r.pose_graph import PoseConfidence, Sim3Graph, Window, graph_loss, observe, _skew
from terra3r.network.sah import SatelliteAlignmentHead, project_to_satellite


def window(start, scale=1.):
    centers = torch.zeros(8, 3, dtype=torch.double)
    centers[:, 0] = torch.arange(8) / scale
    eye = torch.eye(3, dtype=torch.double)
    return Window(centers.new_tensor([start, 0., 0.]), eye, centers.new_tensor(math.log(scale)),
                  centers, eye.expand(8, 3, 3), centers.new_full((8,), math.log(50 / scale)),
                  centers.new_tensor([1., 400.]))


class GraphTests(unittest.TestCase):
    def test_fixed_lag_and_independent_gauges(self):
        graph = Sim3Graph()
        for i, scale in enumerate((1., 3., .5, 2.)):
            raw = window(6*i, scale)
            previous, current = graph.push(raw)
            torch.testing.assert_close(current.xyz, raw.xyz)
            if i:
                torch.testing.assert_close(previous.xyz[-2:], current.xyz[:2])
            else:
                self.assertIsNone(previous)

    def test_all_dofs_and_gradients(self):
        first, other = window(0), window(6)
        head = PoseConfidence(4, 8)
        precision = torch.stack(list(head(torch.randn(8, 4), torch.randn(1, 8)).values())).double()
        torch.testing.assert_close(precision.rsqrt(), precision.new_tensor([.8, .05]))
        perturb = torch.tensor([.3, -.2, 1., .03, -.04, .06, .04], dtype=torch.double, requires_grad=True)
        second = replace(other, translation=other.translation + torch.nn.functional.pad(perturb[:2], (0, 1)),
                         centers=other.centers + other.centers * perturb[2] * .01,
                         rotation=torch.matrix_exp(_skew(perturb[3:6])), log_scale=perturb[6], precision=precision)
        graph = Sim3Graph()
        graph.push(first)
        a, b = graph.push(second)
        for getter in (lambda n: n.xyz, lambda n: n.rotations, lambda n: n.log_ranges + n.log_scale):
            before = getter(first)[-2:] - getter(second)[:2]
            after = getter(a)[-2:] - getter(b)[:2]
            self.assertLess(after.norm(), before.norm())
        torch.testing.assert_close(b.rotation.T @ b.rotation, first.rotation)
        gt = lambda w: torch.cat((w.rotations, w.xyz[..., None]), -1)
        losses = graph_loss([(first, a, gt(first), first.log_scale.exp()),
                             (second, b, gt(other), other.log_scale.exp())])
        sum(losses.values()).backward()
        for grad in (perturb.grad, head.head[-1].bias.grad):
            self.assertTrue(torch.isfinite(grad).all() and (grad.abs() > 0).all())

    def test_precision_controls_correction(self):
        def solve(weights):
            graph = Sim3Graph()
            graph.push(window(0))
            w = window(6)
            raw = replace(w, translation=w.translation + w.translation.new_tensor([1., 0., 1.]),
                          log_scale=w.log_scale + .1, precision=w.precision.new_tensor(weights))
            _, solved = graph.push(raw)
            return (solved.translation - raw.translation).abs(), (solved.log_scale - raw.log_scale).abs()
        low, scale = solve([1., 1.])
        self.assertLess(solve([1e5, 1.])[0][0], low[0])
        self.assertLess(solve([1., 1e5])[1], scale)

    def test_rotated_map(self):
        affine = torch.tensor([[0., .2, 500000.], [.2, 0., 6000000.], [0., 0., 1.]], dtype=torch.double)
        crop = SimpleNamespace(pixel_to_global=affine, gsd=.2)
        phi = torch.tensor([.2, .1, -.8, .6, .8, 3., 45., 36.])
        pose = torch.zeros(8, 9)
        pose[:, 6] = 1
        output = dict(geo_state=dict(phi=phi), pose_enc=pose)
        canonical = dict(cameras=window(0).centers.float(), points=torch.ones(8, 1, 1, 3))
        node = observe(output, crop, canonical)
        expected = project_to_satellite(canonical['cameras'], phi).double() @ affine[:2, :2].T + affine[:2, 2]
        torch.testing.assert_close(node.xyz[:, :2], expected, rtol=0, atol=1e-5)
        self.assertAlmostEqual(float(node.rotation.det()), 1., places=5)
        self.assertEqual(float(node.xyz[0, 2]), 0.)

    def test_relative_climb_and_height_gauge(self):
        graph = Sim3Graph()
        for i in range(4):
            raw = window(6*i)
            raw.centers[:, 2] = torch.arange(8) * .5
            raw.translation[2] = 1000. - i * 37
            previous, current = graph.push(raw)
            expected = torch.arange(8, dtype=torch.double) * .5 + 3*i
            torch.testing.assert_close(current.xyz[:, 2], expected)
            if previous:
                torch.testing.assert_close(previous.xyz[-2:], current.xyz[:2])

    def test_absolute_elevation_does_not_affect_training(self):
        raw = window(0)
        gt = torch.cat((raw.rotations, raw.xyz[..., None]), -1)
        def losses():
            return graph_loss([(raw, raw, gt, raw.log_scale.exp())])
        baseline = losses()
        gt[:, 2, 3] += 1234.
        torch.testing.assert_close(losses(), baseline)
        gt[4:, 2, 3] += 1.
        self.assertGreater(losses()['graph_step'], baseline['graph_step'])

    def test_sah_xy_yaw_only(self):
        class Readout(nn.Module):
            attn = SimpleNamespace(rope=SimpleNamespace())

            def forward(self, tokens, gates, **kwargs):
                return tokens

        head = SatelliteAlignmentHead(8, Readout(), torch.zeros(1), patch_size=14)
        prior = torch.tensor([0., 0., -1., 1., 0., 3., 4., 5.])
        view = torch.randn(1, 1, 8)
        xy, yaw, updated = head(view, torch.randn(1, 2, 8), torch.ones(1, 2, 2), None, prior)
        torch.testing.assert_close(updated, view)
        torch.testing.assert_close(xy[0], prior[6:])
        torch.testing.assert_close(yaw[0], prior[3:5])


if __name__ == '__main__':
    unittest.main()
