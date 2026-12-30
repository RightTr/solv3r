"""V25 reverse attention and local fusion checks."""
import math
import unittest

import torch
import torch.nn.functional as F

from terra3r.network.block import GatedAttentionBlock
from terra3r.network.matching import MATCH_TEMPERATURE
from terra3r.network.rope import RotaryPositionEmbedding2D
from terra3r.network.sah import SatelliteAlignmentHead


class MapAttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        block = GatedAttentionBlock(48, 3, rope=RotaryPositionEmbedding2D())
        self.head = SatelliteAlignmentHead(48, block, patch_size=14)
        self.matcher = self.head.matcher
        self.uav = torch.randn(3, 4, 48)
        self.sat = torch.randn(1, 5, 48)
        self.pos = torch.tensor([[[1, 1], [1, 2], [2, 1], [2, 2], [2, 3]]])
        self.mask = torch.tensor([[True, True, False, True, True]])
        self.pe = torch.randn(1, 5, 64)

    def read(self, frames=3):
        return self.matcher(self.uav[:frames], self.sat, torch.zeros(1, 4*frames, 2),
                            self.pos.float(), self.pe, self.mask, self.pos, True)

    def test_explicit_reverse_softmax(self):
        # Rebuild each map independently with one literal null key and a zero value.
        m = self.matcher
        visual, prior, match = self.read()
        q, k = match['uav'], match['satellite']
        sat_v = m.qkv(m.norm(self.sat))[0].chunk(3, -1)[2]
        uav_v = m.uav_value(F.layer_norm(self.uav, (48,)))
        null = F.normalize(m.null_key, dim=0)
        for i in range(3):
            other = torch.arange(3) != i
            keys = torch.cat((q[other].flatten(0, 1), null[None]))
            values = F.pad(uav_v[other].flatten(0, 1), (0, 0, 0, 1))
            scores = k @ keys.T / MATCH_TEMPERATURE
            scores[:, -1] += m.null_bias + math.log(len(keys) - 1)
            enhanced = sat_v + m.reverse_out(scores.softmax(-1) @ values)
            av = (q[i] @ k.T / MATCH_TEMPERATURE).masked_fill(~self.mask, -torch.inf).softmax(-1)
            torch.testing.assert_close(visual[i], av @ torch.cat((enhanced, self.pe[0]), dim=-1))
        self.assertFalse(torch.allclose(prior, visual))
        (visual.square().mean() + prior.square().mean()).backward()
        for p in (m.null_key, m.null_bias, m.uav_value.weight, m.reverse_out.weight, m.qkv.weight):
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.norm(), 0.)

    def test_null_and_mask(self):
        single, _, _ = self.read(1)
        with torch.no_grad():
            self.matcher.null_bias.fill_(40.)
        visual, _, _ = self.read()
        torch.testing.assert_close(single[0], visual[0])
        self.mask.fill_(False)
        for read in self.read()[:2]:
            self.assertEqual(read.count_nonzero(), 0)

    def test_patch_fusion_and_prior(self):
        captured = []
        self.head.fusion.register_forward_pre_hook(
            lambda _, args, kwargs: captured.append((args[0], kwargs['context'])), with_kwargs=True)
        with torch.no_grad():
            self.head.delta_head[-1].weight.normal_(std=.02)
        inputs = [torch.randn(1, 1, 48), self.sat, self.pos, self.mask]
        outputs = []
        for x in (10., 35.):
            prior = torch.tensor([0.,0.,-1.,1.,0.,0.,x,20.])
            outputs.append(self.head(*inputs, prior, torch.tensor(500.), self.uav,
                self.pos[:, :4].expand(3, -1, -1), torch.zeros(3, 1, 48), torch.eye(3),
                gsd=.2, supervised=True))
        self.assertEqual(captured[0][0].shape, (12, 1, 48))
        self.assertEqual(captured[0][1].shape, (12, 2, 48))
        torch.testing.assert_close(captured[0][0], captured[1][0])
        self.assertFalse(torch.allclose(captured[0][1], captured[1][1]))
        for name in ('uav', 'satellite'):
            torch.testing.assert_close(outputs[0][3][name], outputs[1][3][name])
        outputs[0][0].sum().backward()
        for p in (self.head.visual_proj.weight, self.head.prior_proj.weight,
                  self.head.source_type, self.head.fusion.attn.qkv.weight, self.matcher.null_key):
            self.assertGreater(p.grad.norm(), 0.)

    def test_direct_alignment_reads_every_frame(self):
        self.assertFalse(hasattr(self.head, 'temporal'))
        inputs, patches = [], []

        def capture_patches(_, args, output):
            output.retain_grad()
            patches.append(output)

        self.head.fusion.register_forward_hook(capture_patches)
        self.head.delta_head.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        with torch.no_grad():
            self.head.delta_head[-1].weight.normal_(std=.02)
        for x in (10., 35.):
            prior = torch.tensor([0., 0., -1., 1., 0., 0., x, 20.])
            xy, *_ = self.head(torch.zeros(1, 1, 48), self.sat, self.pos, self.mask, prior,
                torch.tensor(500.), self.uav, self.pos[:, :4].expand(3, -1, -1),
                torch.zeros(3, 1, 48), torch.eye(3), gsd=.2)
        torch.testing.assert_close(inputs[0][:48], inputs[1][:48])
        self.assertFalse(torch.allclose(inputs[0][48:], inputs[1][48:]))
        xy.sum().backward()
        grad = patches[-1].grad.reshape(3, -1)
        self.assertTrue(grad.isfinite().all())
        self.assertTrue((grad.norm(dim=1) > 0).all())
        self.assertGreater(self.head.align_pool.qkv.weight.grad.norm(), 0.)

    def test_geometry_uses_spatial_camera_tokens(self):
        captured = {}
        def capture(_, args, output):
            captured['camera'] = output[:, 0].float()

        self.head.spatial_blocks[-1].register_forward_hook(capture)
        prior = torch.tensor([0., 0., -1., 1., 0., 0., 10., 20.])
        *_, up, log_scale = self.head(torch.randn(1, 1, 48), self.sat, self.pos, self.mask, prior,
            torch.tensor(500.), self.uav, self.pos[:, :4].expand(3, -1, -1),
            torch.randn(3, 1, 48), torch.eye(3), gsd=.2)
        torch.testing.assert_close(up, F.normalize(self.head.gravity_head(captured['camera']), dim=-1))
        torch.testing.assert_close(log_scale, self.head.scale_head(captured['camera']) - math.log(.2))
