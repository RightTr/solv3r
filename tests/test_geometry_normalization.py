"""Regression checks for pre-normalizing geometry before DVLT losses."""
import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

import torch

from terra3r.loss.geometry import geometry_loss


def make_sample(distance):
    n, h, w = 2, 16, 16
    depth = torch.full((n, h, w), float(distance))
    poses = torch.eye(4).repeat(n, 1, 1)
    poses[1, 0, 3] = distance * .1
    K = torch.tensor([[20., 0., 7.5], [0., 20., 7.5], [0., 0., 1.]]).repeat(n, 1, 1)
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    direction = torch.stack(((x - 7.5) / 20, (y - 7.5) / 20, torch.ones_like(x)), -1).float()
    direction = direction.expand(n, -1, -1, -1)
    origin = poses[:, None, None, :3, 3].expand(n, h, w, 3)
    rays = torch.cat((direction, origin), -1)
    points = origin + direction * depth[..., None]
    pose_enc = torch.cat((poses[:, :3, 3], torch.tensor([0., 0., 0., 1.]).expand(n, -1),
                          torch.full((n, 2), 2 * torch.atan(torch.tensor(h / 40.)).item())), -1)
    outputs = {'world_points': points, 'world_points_conf': torch.ones_like(depth),
               'depth': depth[..., None], 'depth_conf': torch.ones_like(depth),
               'rays': rays, 'pose_enc': pose_enc}
    return outputs, {'depth': depth, 'K': K, 'poses': poses}


def fake_dvlt_modules(captured):
    modules = {name: types.ModuleType(name) for name in (
        'dvlt', 'dvlt.common', 'dvlt.common.constants', 'dvlt.common.rays',
        'dvlt.model_components', 'dvlt.model_components.loss', 'dvlt.model_components.loss.util')}
    class Field:
        IMAGES='images'; DEPTHS='depths'; EXTRINSICS_C2W='poses'; INTRINSICS='intrinsics'
        WORLD_POINTS='points'; WORLD_RAYS='rays'; POINT_MASKS='mask'; IS_SYNTHETIC='synthetic'
    modules['dvlt.common.constants'].DataField = Field
    def rays_fn(poses, K, h, w):
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        pixel = torch.stack((x + .5, y + .5, torch.ones_like(x)), -1).float()
        direction = torch.einsum('bsij,hwj->bshwi', torch.linalg.inv(K), pixel)
        direction = torch.einsum('bsij,bshwj->bshwi', poses[..., :3, :3], direction)
        origin = poses[..., None, None, :3, 3].expand_as(direction)
        return torch.cat((direction, origin), -1)
    modules['dvlt.common.rays'].compute_world_rays = rays_fn
    def scale(points, mask):
        return ((points.norm(dim=-1) * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) + 1e-3)).clamp(1e-3, 1e3)
    modules['dvlt.model_components.loss.util'].compute_normalization_scale = scale
    class MultiTaskLoss:
        def __init__(self, losses, normalize, skip_missing):
            assert not normalize
        def __call__(self, predictions, batch):
            captured.append((predictions, batch))
            value = sum(v.float().mean() for v in predictions.values())
            return value, {k:value for k in ('loss_pmap','loss_depth','loss_ray','loss_cam')}, {}
    loss = modules['dvlt.model_components.loss']
    loss.MultiTaskLoss = MultiTaskLoss
    for name in ('PointLoss', 'DepthLoss', 'RayLoss', 'CameraLoss'):
        setattr(loss, name, object)
    return modules


class NormalizationTest(unittest.TestCase):
    def test_normalized_inputs_and_gradients(self):
        captured = []
        with patch.dict(sys.modules, fake_dvlt_modules(captured)):
            for distance in (10, 100, 400):
                outputs, targets = make_sample(distance)
                outputs['world_points'].requires_grad_()
                geometry_loss(outputs, targets)['geo_total'].backward()
                pred, gt = captured[-1]
                self.assertLess(gt['depths'].max().item(), 2.)
                torch.testing.assert_close(pred['depth'][..., 0], gt['depths'])
                torch.testing.assert_close(pred['world_points'], gt['points'])
                torch.testing.assert_close(pred['rays'], gt['rays'])
                torch.testing.assert_close(pred['pose_enc'][..., :3], gt['poses'][..., :3, 3])
                self.assertTrue(torch.isfinite(outputs['world_points'].grad).all())
                self.assertGreater(outputs['world_points'].grad.abs().sum().item(), 0)

    @unittest.skipUnless(importlib.util.find_spec('dvlt'), 'DVLT is not installed')
    def test_dvlt_oracle_multiple_distances(self):
        from dvlt.model_components.pose_encoding import extri_intri_to_pose_enc
        for distance in (10, 100, 400):
            outputs, targets = make_sample(distance)
            K = targets['K'].clone()
            K[:, 0, 2] += .5
            K[:, 1, 2] += .5
            outputs['pose_enc'] = extri_intri_to_pose_enc(targets['poses'][None], K[None], (16, 16))[0]
            losses = geometry_loss(outputs, targets)
            for key, value in losses.items():
                self.assertLess(abs(float(value)), 1e-4, (distance, key, float(value)))


if __name__ == '__main__':
    unittest.main()
