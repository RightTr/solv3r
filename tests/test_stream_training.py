import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from terra3r.network.satellite_enc import SatelliteEnc, TileMemory
from terra3r.pose_graph import Window
from terra3r.satellite.initializer import InitialPosePrior
from train.streaming import StreamClip, alignment_prior, _seam_rmse
from train.train_terra3r import make_args, make_loaders, streaming_stage


class StreamingTrainingTests(unittest.TestCase):
    def test_schedule_and_resume(self):
        with patch.object(sys, 'argv', ['train']):
            args, _ = make_args()
        self.assertEqual((args.noise_steps, args.steps, args.stream_windows), (20000, 80000, 5))
        self.assertEqual(args.backprop_mode, 'full')
        self.assertFalse(streaming_stage(args, 19999))
        self.assertTrue(streaming_stage(args, 20000))
        with patch('train.streaming.stream_batches') as batches:
            for completed in (20000, 20017):
                make_loaders(args, completed, 0, 1)
                self.assertEqual(batches.call_args.args[2], completed - 20000)

    def test_seams_exclude_interior_steps(self):
        error = torch.zeros(20, 2)
        error[6:, 0] += 3
        error[12:, 1] += 4
        error[18:, 0] += 100
        self.assertIsNone(_seam_rmse(error[:8]))
        self.assertAlmostEqual(_seam_rmse(error), 12.5 ** .5)

    def test_pose_and_uav_gradients(self):
        t = torch.tensor([1., 2., 30.], dtype=torch.double, requires_grad=True)
        r = torch.eye(3, dtype=torch.double, requires_grad=True)
        centers = torch.zeros(8, 3, dtype=torch.double)
        centers[6, 0] = 1.
        node = Window(t, r, t.new_zeros(()), centers, torch.eye(3, dtype=torch.double).expand(8, 3, 3),
                      t.new_zeros(8), t.new_ones(2))
        prior = InitialPosePrior(t[:2], 0., 0., 0., 10., torch.eye(3))
        crop = SimpleNamespace(global_to_pixel=torch.diag(t.new_tensor([2., -2., 0.])))
        stream = StreamClip(None, crop, prior)
        latent = torch.randn(8, 4, requires_grad=True)
        stream.advance(node, dict(points=-torch.ones(8, 1, 1, 3)), latent, torch.zeros_like(latent), {})
        initial = alignment_prior(stream.current, crop)
        torch.testing.assert_close(initial[6:], torch.tensor([4., -4.]))
        (initial.sum() + stream.offset.sum()).backward()
        torch.testing.assert_close(t.grad, t.new_tensor([2., -2., 0.]))
        self.assertGreater(r.grad.norm(), 0)
        torch.testing.assert_close(latent.grad[-2:], torch.ones_like(latent[-2:]))

    def test_tile_reuse_gradients(self):
        encoder = SatelliteEnc(patch_size=14, embed_dim=48, tile_size=28)
        torch.nn.init.eye_(encoder.history_proj.weight)
        state = torch.randn(1, 5, 48, requires_grad=True)
        encoded = dict(memory=TileMemory(), ids=((0, 0),))
        encoder.remember(encoded, state, torch.ones(1, 5, dtype=torch.bool))
        encoder.restore(encoded, torch.zeros_like(state)).sum().backward()
        torch.testing.assert_close(state.grad, torch.ones_like(state))


if __name__ == '__main__':
    unittest.main()
