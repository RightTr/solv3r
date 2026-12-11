import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from eval.streaming import TerraStreamingAlignment, refresh_due, rotate_alignment
from eval.terra3r_inference import archive_window
from terra3r.network.sah import project_to_satellite


class GaugeTests(unittest.TestCase):
    def test_rotated_projection_and_archive(self):
        angle = .7
        r = torch.tensor([[np.cos(angle), -np.sin(angle), 0],
                          [np.sin(angle), np.cos(angle), 0], [0, 0, 1]], dtype=torch.float32)
        phi = torch.tensor([.2, .3, .9, .8, .6, 1.5, 24., 32.])
        points = torch.randn(50, 3)
        torch.testing.assert_close(project_to_satellite(points, phi),
                                   project_to_satellite(points @ r.T, rotate_alignment(phi, r)), atol=1e-5, rtol=1e-5)
        origin = torch.tensor([2., 3., 4.]); scale = torch.tensor(2.)
        state = SimpleNamespace(canonical_origin=torch.zeros(3), canonical_scale=torch.tensor(1.),
                                output_origin=origin, output_scale=scale, output_rotation=r)
        pose = torch.eye(4).unsqueeze(0); pose[0, :3, 3] = origin + scale * points[0]
        output = {'world_points': (origin + scale * points[:4]).reshape(1, 2, 2, 3), 'pose_enc': torch.zeros(1, 1)}
        with tempfile.TemporaryDirectory() as tmp, patch('eval.terra3r_inference.pose_enc_to_extri_intri', return_value=(pose, None)):
            archive_window(Path(tmp), [0], output, torch.zeros(1, 3, 2, 2), state)
            data = np.load(Path(tmp) / '00000000.npz')
            np.testing.assert_allclose(data['points'], (points[:4] @ r.T).numpy(), atol=1e-6)
            np.testing.assert_allclose(data['pose'][:3, 3], (r @ points[0]).numpy(), atol=1e-6)
            np.testing.assert_allclose(data['pose'][:3, :3], r.numpy(), atol=1e-6)
            # A pre-refresh archive in the bootstrap gauge must match the
            # equivalent points and camera after a gauge change.
            bootstrap = SimpleNamespace(canonical_origin=torch.zeros(3), canonical_scale=torch.tensor(1.))
            bootstrap_pose = pose.clone()
            bootstrap_pose[0, :3, :3] = r
            bootstrap_pose[0, :3, 3] = r @ points[0]
            initial = {'world_points': (points[:4] @ r.T).reshape(1, 2, 2, 3), 'pose_enc': torch.zeros(1, 1)}
            with patch('eval.terra3r_inference.pose_enc_to_extri_intri', return_value=(bootstrap_pose, None)):
                archive_window(Path(tmp), [1], initial, torch.zeros(1, 3, 2, 2), bootstrap)
            before = np.load(Path(tmp) / '00000001.npz')
            np.testing.assert_allclose(data['points'], before['points'], atol=1e-6)
            np.testing.assert_allclose(data['pose'], before['pose'], atol=1e-6)

    def test_frame_boundaries(self):
        for batch in (1, 2, 3):
            processed = checks = 0
            while processed < 24:
                n = min(batch, 24 - processed)
                checks += refresh_due(processed, n, 4)
                processed += n
            self.assertEqual(checks, 6)
        self.assertTrue(TerraStreamingAlignment.__init__.__defaults__[7])


class FakeBlock:
    g_global = torch.ones(1)
    def __init__(self): self.cache_calls = 0
    def _frame(self, z, x, pos): return z
    def global_attn(self, frame, gates): return frame + 1
    def _rescale(self, z): return z
    def cache(self, z, x, pos):
        self.cache_calls += 1
        return {'version': self.cache_calls}
    def forward_cached(self, z, x, pos, cache): return z + .1


class FakeRefiner:
    def __init__(self): self.cache_calls = 0
    def cache(self, block, z):
        self.cache_calls += 1
        return {'version': self.cache_calls}
    def __call__(self, block, z, sat, sat0, pos, **kwargs): return sat + .1


class FakeModel:
    def __init__(self):
        self.block, self.refiner = FakeBlock(), FakeRefiner()
        self.uav_satellite_injection = None
        self.satellite_encoder = SimpleNamespace(
            backbone=lambda x: torch.zeros(1, 1, 3), _mean=0, _std=1,
            view_token=torch.zeros(1, 1, 3))
    def encode_images(self, images): return torch.zeros(len(images), 1, 3)
    def view_tokens(self, n): return torch.zeros(n, 1, 3)
    def rope_positions(self, n, h, w, device): return torch.zeros(n, 2, 2)
    def encode_satellite(self, image, features): return {'features': features[0], 'grid_size': (1, 1)}
    def position_getter(self, batch, h, w, device): return torch.zeros(batch, 1, 2)
    def solve(self, x, pos, satellite, calls, initial_z=None, satellite_spatial=None, **kwargs):
        z = x if initial_z is None else initial_z + 1
        spatial = torch.zeros(1, 1, 3) if satellite_spatial is None else satellite_spatial + 2
        return z, {'satellite_spatial': spatial, 'phi': torch.tensor([0., 0., 1., 1., 0., 1., 0., 0.])}
    def decode(self, z, h, w, pos):
        return {'world_points': torch.ones(len(z), h, w, 3), 'pose_enc': torch.zeros(len(z), 1)}
    def alignment_head(self, sat, pos, **kwargs):
        return torch.tensor([[0., 0., 1., 1., 0., 1., 0., 0.]]), None


class StreamingTests(unittest.TestCase):
    def run_case(self, batch_size, enabled):
        model = FakeModel()
        solver = TerraStreamingAlignment(model, torch.zeros(3, 2, 2), 1., anchors=2, recent=3,
                                         memory=0, calls=1, enable_refresh=enabled, refresh_check=4)
        canonical = {'origin': torch.zeros(3), 'scale': torch.tensor(1.), 'scale_valid': torch.tensor(True)}
        def poses(enc): return torch.eye(4).repeat(len(enc), 1, 1), None
        with patch('eval.streaming.canonicalize_geometry', return_value=canonical), \
             patch('eval.streaming.pose_enc_to_extri_intri', side_effect=poses):
            solver.bootstrap(torch.zeros(2, 3, 2, 2))
            remaining = 8
            while remaining:
                n = min(batch_size, remaining)
                result = solver.add_frames(torch.zeros(n, 3, 2, 2))
                remaining -= n
            self.assertEqual(solver.state.refresh_count, 2 if enabled else 0)
            self.assertEqual(len(solver.state.refresh_checks), 2 if enabled else 0)
            self.assertEqual(model.block.cache_calls, model.refiner.cache_calls)
            self.assertEqual(model.block.cache_calls, solver.state.cache_rebuild_count)
            self.assertEqual(result['new_frames'], n)
            if enabled:
                self.assertTrue(all(row['residual'] > row['threshold'] for row in solver.state.refresh_checks))
                self.assertGreaterEqual(float(solver.state.satellite_spatial[0, 0, 0]), 4.)

    def test_refresh_and_continuation(self):
        for size in (1, 2, 3):
            for enabled in (False, True):
                with self.subTest(size=size, enabled=enabled): self.run_case(size, enabled)


if __name__ == '__main__':
    unittest.main()
