"""Check square-normalized alignment for square and rectangular crops."""
import unittest

import torch

from terra3r.network.sah import metric_alignment, metric_scale


class SatelliteScaleTest(unittest.TestCase):
    def test_crop_shapes_and_geometry(self):
        phi = torch.tensor([0., 0., 1., 1., 0., -0.69314718056, .5, .5])
        poses = torch.eye(4)[:3].repeat(2, 1, 1)
        poses[1, :3, 3] = torch.tensor([1., 2., 3.])
        points = torch.tensor([[0., 0., 0.], [1., 2., 3.], [-1., 4., 2.]])
        depth = torch.tensor([1., 2.])
        gsd = torch.tensor([.2, .2], dtype=torch.float64)
        for height, width in ((518, 518), (1036, 518), (518, 1036)):
            with self.subTest(height=height, width=width):
                bounds = torch.tensor([500000., 5000000.,
                                       500000. + (width - 1) * .2,
                                       5000000. + (height - 1) * .2], dtype=torch.float64)
                pixel_scale = phi[5].exp() * (max(height, width) - 1)
                expected_scale = pixel_scale * .2
                result = metric_alignment(depth, points, poses, phi, bounds, gsd, pixel_scale)
                torch.testing.assert_close(result['scale_metric'], expected_scale)
                torch.testing.assert_close(result['metric_depth'], depth * expected_scale)
                # Compare differences, avoiding projected-coordinate float32 rounding.
                torch.testing.assert_close(torch.dist(result['metric_points'][0], result['metric_points'][1]),
                                           torch.dist(points[0], points[1]) * expected_scale, rtol=2e-3, atol=.2)
                torch.testing.assert_close(torch.dist(result['metric_poses'][0, :, 3], result['metric_poses'][1, :, 3]),
                                           torch.dist(poses[0, :, 3], poses[1, :, 3]) * expected_scale,
                                           rtol=2e-3, atol=.2)
                torch.testing.assert_close(result['metric_points'][1], result['metric_poses'][1, :, 3])

    def test_reject_inconsistent_metadata(self):
        scale = torch.tensor(.5)
        pixels = scale * 517
        bounds = torch.tensor([0., 0., 103.4, 103.4], dtype=torch.float64)
        with self.assertRaises(ValueError):
            metric_scale(scale, pixels, bounds, [.2, .3])
        with self.assertRaises(ValueError):
            metric_scale(scale, pixels, bounds, [.1, .1])


if __name__ == '__main__':
    unittest.main()
