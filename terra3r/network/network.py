# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: the encoder, view tokens and output heads of DVLT around the Solv3R block; no step schedule,
# training or configuration code.
"""The Solv3R network: image encoder, solver block, output heads."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch import nn

from .block import SolverBlock, SatelliteCrossBlock
from .cameras import pose_enc_to_extri_intri
from .dinov2 import DinoV2Encoder
from .heads import CameraHead, DecoderHead, alignment_mlp
from .layers import recompute
from .matching import SatelliteMatchingHead
from .rope import PositionGetter, RotaryPositionEmbedding2D
from .satellite_enc import SatelliteEnc
from .sah import SatelliteAlignmentHead
from ..pose_graph import PoseConfidence

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


class Terra3RNetwork(nn.Module):
    """UAV views use camera, register and patch tokens; the satellite uses a view token and patches.

    encoder      DINOv2 ViT-B/14 image features (frozen, from DVLT)
    block        the UAV Solv3R block
    refiner      recurrent satellite/UAV cross-adapters after each solver call
    ray_head     dense rays (direction, origin) per pixel     \
    depth_head   dense depth and its confidence per pixel      } output heads (from DVLT)
    camera_head  pose encoding from the camera token          /
    """

    def __init__(self, patch_size=14, embed_dim=768, num_heads=12, num_register_tokens=4, head_dim=384, head_depth=2,
                 head_heads=6, decode_chunk_size=8, tile_size=252, matching_head=False, sah_iterations=1,
                 pose_graph=False, sah_key_rope=True):
        super().__init__()
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.patch_start_idx = 1 + num_register_tokens
        self.decode_chunk_size = decode_chunk_size
        self.encoder = DinoV2Encoder(patch_size=patch_size, embed_dim=embed_dim, num_register_tokens=num_register_tokens)
        self.embed_dim = embed_dim
        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.position_getter = PositionGetter()
        self.camera_token = nn.Parameter(torch.zeros(1, 2, 1, embed_dim))     # [reference view, other views]
        self.register_token = nn.Parameter(torch.zeros(1, 1, num_register_tokens, embed_dim))
        self.block = SolverBlock(embed_dim, num_heads, rope=self.rope)
        self.refiner = SatelliteCrossBlock(self.block)
        head_kw = dict(in_dim=embed_dim, embed_dim=head_dim, depth=head_depth, num_heads=head_heads,
                       patch_size=patch_size, rope=self.rope)
        self.ray_head = DecoderHead(out_dim=6, head_type="linear", **head_kw)
        self.depth_head = DecoderHead(out_dim=2, head_type="conv", **head_kw)
        self.camera_head = CameraHead(head_dim, head_dim, pose_dim=9)
        self.register_buffer("_mean", torch.FloatTensor(_RESNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.FloatTensor(_RESNET_STD).view(1, 3, 1, 1), persistent=False)
        self.encoder.requires_grad_(False)
        self.camera_token.requires_grad_(False)
        self.register_token.requires_grad_(False)
        self.ray_head.requires_grad_(False)
        self.depth_head.requires_grad_(False)
        self.camera_head.requires_grad_(False)
        self.satellite_encoder = SatelliteEnc(patch_size=patch_size, embed_dim=embed_dim,
                                               num_register_tokens=num_register_tokens, tile_size=tile_size)
        self.sah_iterations = sah_iterations
        self.alignment_head = SatelliteAlignmentHead(embed_dim, self.block.frame_attn,
                                                     self.block.g_frame, patch_size=patch_size,
                                                     key_rope=sah_key_rope)
        geometry_dim = 4 * head_dim + 2  # camera and spatial means at two layers, fx/W and fy/H
        self.scale_head = alignment_mlp(geometry_dim, 1, bias=[math.log(256.)])
        self.gravity_head = alignment_mlp(geometry_dim, 3, bias=[0., 0., -1.])
        head_kw['rope'] = None
        self.satellite_height_head = DecoderHead(out_dim=1, head_type="conv", **head_kw)

        self.matching_head = SatelliteMatchingHead(embed_dim) if matching_head else None
        self.confidence = PoseConfidence(head_dim, embed_dim) if pose_graph else None

    # ------------------------------------------------------------------ inputs
    def encode_images(self, images):
        """images (S, 3, H, W) in [0, 1] -> patch features (S, H/14 * W/14, C)."""
        return self.encoder((images - self._mean) / self._std)

    def encode_satellite(self, images, features=None, **kwargs):
        return self.satellite_encoder(images, features=features, **kwargs)

    def view_tokens(self, S):
        """Camera and register tokens (S, 5, C); view 0 is the reference."""
        reg = self.register_token.expand(1, S, -1, -1).reshape(S, self.num_register_tokens, -1)
        cam = torch.cat([self.camera_token[:, 0:1].expand(1, 1, -1, -1),
                         self.camera_token[:, 1:2].expand(1, S - 1, -1, -1)], dim=1).reshape(S, 1, -1)
        return torch.cat([cam, reg], dim=1)

    def rope_positions(self, S, H, W, device):
        """(S, P, 2) patch-grid positions (from 1); the camera and register tokens sit at 0."""
        pos = self.position_getter(S, H // self.patch_size, W // self.patch_size, device) + 1
        special = torch.zeros(S, self.patch_start_idx, 2, device=device, dtype=pos.dtype)
        return torch.cat([special, pos], dim=1)

    def satellite_tokens(self, satellite):
        return self.satellite_encoder.tile_tokens(satellite, self.position_getter)

    def decode_matching(self, z, sat, x0, encoded, coords):
        start = self.patch_start_idx
        descriptors = self.matching_head(z[:, start:], sat[0, 1:], x0[:, start:], encoded['anchor_features'])
        xy = coords[0, 1:].flip(-1).long() - 1
        descriptors['xy'] = xy
        return descriptors

    def solve(self, x0, pos, satellite, image_hw, calls=16,
              initial_z=None, satellite_mask=None, alignment_init=None, return_matches=False):
        """Solve one window, optionally continuing a streaming tile memory."""
        sat0, sat_pos = self.satellite_tokens(satellite)
        encoder = self.satellite_encoder
        if satellite_mask is None:
            satellite_mask = encoder.tile_mask(satellite, None)
        initial = encoder.restore(satellite, sat0)
        z, sat = self.solve_iterations(x0, pos, initial, sat_pos, satellite_mask, calls=calls,
                                       initial_z=initial_z, satellite0=sat0)
        encoder.remember(satellite, sat, satellite_mask)
        output = self.decode_aligned(z, pos, sat, sat_pos, satellite,
                                     satellite_mask, alignment_init, image_hw)
        if return_matches:
            descriptors = self.decode_matching(z, sat, x0, satellite, sat_pos)
            grid = tuple(n // self.patch_size for n in image_hw)
            valid = satellite_mask[0, 1:] if satellite_mask is not None else sat.new_ones(sat.size(1) - 1, dtype=torch.bool)
            output['geo_state']['matches'] = self.matching_head.matches(descriptors, grid, valid, self.patch_size)
        return z, output

    def decode_aligned(self, z, pos, sat, coords, encoded, mask, prior, image_hw, *, cache_depth=False,
                       detach_confidence_inputs=False):
        """Refine XY and yaw against fixed solver tokens, decoding geometry and height once."""
        h, w = (n * self.patch_size for n in encoded['grid_size'])
        if prior is None:
            prior = [0., 0., -1., 1., 0., math.log(256.), (w - 1) / 2, (h - 1) / 2]
        prior = torch.as_tensor(prior, device=z.device, dtype=torch.float32).reshape(8)
        output = self.decode(z, *image_hw, pos, cache_depth=cache_depth)
        # Only the query recurs. Spatial keys/values come from the same solver state.
        view, spatial = sat[:, :1], sat[:, 1:]
        positions = coords[:, 1:]
        valid = mask[:, 1:] if mask is not None else None
        phi = prior
        history = []
        for step in range(self.sah_iterations):
            # Recompute earlier readouts on backward to bound activation memory.
            xy, yaw, view = recompute(self.training and step + 1 < self.sah_iterations,
                                      self.alignment_head, view, spatial, positions, valid, phi)
            phi = torch.cat((output['gravity'], yaw[0], output['log_scale'], xy[0]))
            history.append(phi)
        height = self.decode_satellite_height(sat, coords, encoded, mask)
        output['geo_state'] = dict(phi=phi, alignment_init=prior, satellite_height=height[0])
        if self.confidence is not None:
            camera_tokens = output.pop('camera_tokens')
            if detach_confidence_inputs:
                camera_tokens, view = camera_tokens.detach(), view.detach()
            output['geo_state'].update(self.confidence(camera_tokens, view[:, 0]))
        if len(history) > 1:
            output['geo_state']['sah_history'] = torch.stack(history)
        return output

    def decode_satellite_height(self, satellite, satellite_pos, encoded, mask=None):
        """Tile batches share a single global height transformer and map coordinate frame."""
        patches, pos = satellite[:, 1:], satellite_pos[:, 1:]
        # Keep the DINO skip local to the height decoder.
        patches = patches + encoded['anchor_features'].to(patches) * self.block.target_rms[3].to(patches)
        grid_hw = encoded['grid_size']
        valid = mask[0, 1:] if mask is not None else None
        return self.satellite_height_head.tiled_height(
            patches, pos, valid, grid_hw, self.satellite_encoder.side, self.decode_chunk_size)

    def solve_uav_only(self, x0, pos, calls=16):
        """Run the original solver without a satellite state."""
        return self.solve_iterations(x0, pos, calls=calls)[0]

    def _injections(self, x0, satellite0):
        """Project fixed inputs once per rollout, keeping the satellite gradient connected."""
        norm = self.block.inj_norm
        uav = self.block.inj(norm(x0.flatten(0, 1)))
        sat = None if satellite0 is None else self.refiner.satellite_inj(norm(satellite0))
        return uav, sat

    def solver_step(self, z, x0, pos, satellite0=None, satellite_state=None, satellite_pos=None,
                    satellite_mask=None, metrics=None, injections=None):
        """One shared solver call for offline, training, and full-window streaming.

        Satellite queries read UAV features first, then UAV queries read the
        updated satellite features. Both token states recur across calls.
        """
        block = self.block
        batch, views, patches, dim = z.shape
        uav_inj, sat_inj = injections if injections is not None else self._injections(x0, satellite0)
        frame = block.frame_attn(z.flatten(0, 1) + uav_inj, block.g_frame, pos.flatten(0, 1))
        frame = frame.reshape(batch, views, patches, dim)
        satellite = None
        if satellite0 is not None:
            previous = satellite0 if satellite_state is None else satellite_state
            satellite, frame = self.refiner(block, frame, previous + sat_inj, satellite_pos, satellite_mask, metrics)
        uav = block.global_attn(frame.reshape(batch, views * patches, dim), block.g_global)
        return block._rescale(uav).reshape(batch, views, patches, dim), satellite

    def solve_iterations(self, x0, pos, satellite=None, satellite_pos=None, satellite_mask=None, calls=16,
                         initial_z=None, satellite0=None, cross_metrics=None, cache=None):
        z = x0.clone() if initial_z is None else initial_z.clone()
        single = z.ndim == 3
        if single:
            z, x0, pos = z.unsqueeze(0), x0.unsqueeze(0), pos.unsqueeze(0)
        if satellite0 is None:
            satellite0 = satellite
        injections = self._injections(x0, satellite0) if calls > 0 else None
        for _ in range(calls):
            metrics = {} if satellite0 is not None and cross_metrics is not None else None
            checkpoint, save_attention = cache.policy() if cache is not None else (False, False)
            z, satellite = recompute(checkpoint, self.solver_step,
                                     z, x0, pos, satellite0, satellite, satellite_pos, satellite_mask,
                                     metrics, injections, cache_attention=save_attention)
            if metrics is not None:
                valid = satellite_mask[..., None] if satellite_mask is not None else torch.ones_like(satellite[..., :1])
                metrics['satellite_state_rms'] = ((satellite.float().square() * valid).sum() /
                                                  (valid.sum() * satellite.size(-1))).sqrt().detach()
                metrics['uav_state_rms'] = z.float().square().mean().sqrt().detach()
                cross_metrics.append(metrics)
        return (z[0] if single else z), satellite

    # ------------------------------------------------------------------ outputs
    def decode_geometry(self, features, pose_enc):
        """Aggregate frame predictions in the shared canonical coordinate system."""
        # Unit image dimensions yield fx/W and fy/H directly from the predicted FOVs.
        c2w, intrinsics = pose_enc_to_extri_intri(pose_enc.float(), (1, 1))
        focal = intrinsics.detach()[:, :2, :2].diagonal(dim1=-2, dim2=-1)
        geometry = torch.cat((features.float(), focal), dim=-1)
        log_scale = self.scale_head(geometry).float().mean(0)
        up_camera = F.normalize(self.gravity_head(geometry).float(), dim=-1)
        # Keep the small C2W rotation in FP32 even under autocast.
        up_world = (c2w[:, :3, :3] * up_camera[:, None, :]).sum(-1)
        return F.normalize(up_world.mean(0), dim=-1), log_scale

    def decode(self, z, H, W, pos, *, cache_depth=False):
        """States (S, P, C) -> depth (S, H, W, 1), depth_conf (S, H, W), rays (S, H, W, 6), world_points (S, H, W, 3),
        world_points_conf, pose_enc (S, 9). Decode all views together when retaining depth activations."""
        S = z.shape[0]
        chunk = S if cache_depth else self.decode_chunk_size
        rays, depth, cam_tokens, geometry = [], [], [], []
        for s in range(0, S, chunk):
            f, p = z[s:s + chunk], pos[s:s + chunk]
            ray_out, camera, pooled = self.ray_head(f, H, W, self.patch_start_idx, p, return_geometry=True)
            depth_out, _ = recompute(self.training and not cache_depth, self.depth_head,
                                     f, H, W, self.patch_start_idx, p)
            rays.append(ray_out)
            depth.append(depth_out)
            cam_tokens.append(camera)
            geometry.append(pooled)
        cat = lambda xs: xs[0] if len(xs) == 1 else torch.cat(xs, dim=0)  # noqa: E731
        rays = cat(rays).movedim(1, -1).contiguous().view(S, H, W, 6)
        depth, conf = torch.split(cat(depth).movedim(1, -1).contiguous(), [1, 1], dim=-1)
        depth = torch.exp(depth.clamp(max=15.0)).view(S, H, W, 1)          # bf16-safe ceiling on the exponent
        conf = (torch.exp(conf.squeeze(-1)) + 1.0).view(S, H, W)
        world_points = rays[..., 3:6] + rays[..., :3] * depth
        camera_tokens = cat(cam_tokens)
        pose_enc = self.camera_head(camera_tokens)
        gravity, log_scale = self.decode_geometry(cat(geometry), pose_enc)
        return {
            **({'camera_tokens': camera_tokens} if self.confidence is not None else {}),
            "gravity": gravity, "log_scale": log_scale,
            "world_points": world_points,
            "world_points_conf": conf,
            "depth": depth,
            "depth_conf": conf,
            "rays": rays,
            "pose_enc": pose_enc,
        }
