import unittest

import torch

from terra3r.pose_graph import PoseConfidence, XYGraph, graph_loss


def solve(xy, motion, anchor):
    graph = XYGraph()
    parts = []
    for observations in zip(xy, motion, anchor):
        prefix, tail = graph.push(*observations)
        parts.append(prefix)
    return torch.cat([*parts, tail])


def reference(xy, motion, anchor):
    """Independent dense least squares over every pair of overlapping windows."""
    rows = torch.eye(14, dtype=xy.dtype)
    chunks = []
    for i in range(len(xy) - 1):
        A = [rows[0:1], rows[6:7], rows.diff(dim=0)]
        b = [xy[i, :1], xy[i+1, :1], xy[i, :7].diff(dim=0), xy[i+1].diff(dim=0)]
        weights = [anchor[i:i+2], motion[i, :6], motion[i+1]]
        if i:
            A.append(rows[:1])
            b.append(chunks[-1][-1:] + xy[i-1, 6:7] - xy[i-1, 5:6])
            weights.append(motion[i-1, 5:6])
        w = torch.cat(weights).sqrt()[:, None]
        result = torch.linalg.lstsq(w * torch.cat(A), w * torch.cat(b)).solution
        chunks.append(result[:6])
    return torch.cat([*chunks, result[6:]])


class GraphTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(32)
        def sample(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.double)
        self.xy = sample(5, 8, 2)
        self.motion = sample(5, 7).exp()
        self.anchor = sample(5).exp()

    def test_fixed_lag(self):
        args = self.xy, self.motion, self.anchor
        actual = solve(*args)
        torch.testing.assert_close(actual, reference(*args))
        for n in range(1, 5):
            prefix = solve(*(a[:n] for a in args))
            stop = 6 * (n - 1)
            torch.testing.assert_close(prefix[:stop], actual[:stop])
        torch.testing.assert_close(solve(*(a[:1] for a in args)), self.xy[0])

    def test_gradient(self):
        args = [a.requires_grad_() for a in (self.xy, self.motion, self.anchor)]
        self.assertTrue(torch.autograd.gradcheck(solve, args, fast_mode=True))
        # A terminal error must propagate to both types of observations at the start.
        for grad in torch.autograd.grad(solve(*args)[-1].sum(), args):
            self.assertGreater(grad[0].norm().item(), 0)

    def test_training_metrics(self):
        track = solve(self.xy, self.motion, self.anchor)
        gt = torch.zeros_like(self.xy)
        losses = graph_loss(self.xy, gt, self.motion, self.anchor)
        torch.testing.assert_close(losses['graph_xy_m'], track.norm(dim=1).mean())
        seam = torch.tensor([6, 12, 18, 24])
        steps = track[seam] - track[seam-1]
        torch.testing.assert_close(losses['graph_seam_rmse_m'], steps.square().sum(-1).mean().sqrt())

    def test_initialization(self):
        head = PoseConfidence(4, 8)
        values = head(torch.rand(8, 4), torch.rand(1, 8))
        ratio = (values['uav_precision'] / values['satellite_precision']).sqrt()
        torch.testing.assert_close(ratio, torch.full((7,), 8.))


if __name__ == '__main__':
    unittest.main()
