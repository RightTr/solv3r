# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: the encoder, view tokens and output heads of DVLT around the Solv3R block; no step schedule,
# training or configuration code.
"""The Solv3R network: image encoder, solver block, output heads."""
from __future__ import annotations

import torch
from torch import nn

from .block import SolverBlock, SatelliteCrossBlock
from .dinov2 import DinoV2Encoder
from .heads import CameraHead, DecoderHead
from .layers import recompute
from .rope import PositionGetter, RotaryPositionEmbedding2D
from .satellite_enc import SatelliteEnc
from .sah import SatelliteAlignmentHead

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
                 head_heads=6, decode_chunk_size=8, tile_size=0):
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
        self.refiner = SatelliteCrossBlock(self.block, tile_size // patch_size)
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
        self.alignment_head = SatelliteAlignmentHead(embed_dim, self.block.frame_attn,
                                                     self.block.g_frame, absolute_xy=bool(tile_size))
        if tile_size:
            self.alignment_head.final_frame.attn.rope.sparse = True
            head_kw['rope'] = self.alignment_head.final_frame.attn.rope
        self.satellite_height_head = DecoderHead(out_dim=1, head_type="conv", **head_kw)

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
        """Prepend the view token and reserve RoPE position zero for it."""
        if self.satellite_encoder.side:
            return self.satellite_encoder.tile_tokens(satellite, self.position_getter)
        features = satellite['features']
        tokens = torch.cat((self.satellite_encoder.view_token, features[None]), dim=1)
        pos = self.position_getter(1, *satellite['grid_size'], features.device) + 1
        return tokens, torch.cat((pos.new_zeros(1, 1, 2), pos), dim=1)

    def solve(self, x0, pos, satellite, calls=16,
              initial_z=None, satellite_mask=None, alignment_init=None, schedule=None):
        """Solve one window with recurrent UAV and satellite states."""
        sat0, sat_pos = self.satellite_tokens(satellite)
        encoder = self.satellite_encoder
        if encoder.side and satellite_mask is None:
            satellite_mask = encoder.tile_mask(satellite, None)
        # An all-true mask can prevent SDPA from using its fastest unmasked kernel.
        mask = None if satellite.get('all_tiles_valid') else satellite_mask
        initial = encoder.restore(satellite, sat0) if encoder.side else sat0
        if schedule is None:
            z, sat = self.solve_iterations(x0, pos, initial, sat_pos, mask, calls=calls,
                                           initial_z=initial_z, satellite0=sat0)
        else:
            z, sat = self._masked_solve(x0, pos, sat0, sat_pos, mask, schedule,
                                        x0 if initial_z is None else initial_z, initial)
        if encoder.side:
            encoder.remember(satellite, sat, satellite_mask)
        geo = self.satellite_readout(sat, sat_pos, satellite['grid_size'], mask, alignment_init)
        return z, geo

    def _masked_solve(self, x0, pos, sat0, sat_pos, mask, schedule, z, sat):
        """One differentiable state per original frame and tile, with a fixed reference."""
        encoder = self.satellite_encoder
        uav_inj, sat_inj = self._injections(x0[None], sat0)
        seen, previous = set(), set()
        for steps, frames, tiles in schedule:
            # Gather before both self- and cross-attention. Inactive states
            # cannot affect attention, normalization or the active state scale.
            f = torch.as_tensor(frames, device=x0.device)
            t = encoder.token_indices(tiles, x0.device)
            uav, spatial = z[f][None], sat[:, t]
            active = set(tiles)
            returning = [i for i, key in enumerate(tiles) if key in seen and key not in previous]
            if returning:
                # Only re-entering tiles need the same history adapter as real streaming.
                # The shared view and continuously visible patches stay recurrent.
                idx = encoder.token_indices(returning, x0.device)[1:]
                restored = encoder.with_history(sat0[:, t[idx]], spatial[:, idx])
                spatial = spatial.index_copy(1, idx, restored)
            seen.update(active)
            previous = active
            inputs, positions = x0[f][None], pos[f][None]
            base, coords = sat0[:, t], sat_pos[:, t]
            valid = None if mask is None else mask[:, t]
            injections = uav_inj[f], sat_inj[:, t]
            for _ in range(steps):
                uav, spatial = self._step(uav, inputs, positions, base, spatial, coords, valid,
                                          injections=injections)
            z = z.index_copy(0, f, uav[0])
            sat = sat.index_copy(1, t, spatial)
        return z, sat

    def satellite_readout(self, sat, sat_pos, grid_hw, satellite_mask=None, alignment_init=None):
        """Decode the final alignment and relative height from satellite tokens."""
        grid_h, grid_w = grid_hw
        height, width = grid_h * self.patch_size, grid_w * self.patch_size
        height_map = self.decode_satellite_height(sat, sat_pos, height, width,
                                                  satellite_mask if self.satellite_encoder.side else None)
        phi = self.alignment_head(sat, sat_pos, satellite_mask,
                                  satellite_hw=[(height, width)], alignment_init=alignment_init)
        geo = {'phi': phi[0], 'satellite_height': height_map[0]}
        if alignment_init is not None:
            geo['alignment_init'] = torch.as_tensor(alignment_init, device=phi.device, dtype=torch.float32).reshape(-1, 8)[0]
        return geo

    def decode_satellite_height(self, satellite, satellite_pos, height, width, mask=None):
        """Tile batches share a single global height transformer and map coordinate frame."""
        patches, pos = satellite[:, 1:], satellite_pos[:, 1:]
        if self.satellite_encoder.side:
            grid_hw = height // self.patch_size, width // self.patch_size
            valid = mask[0, 1:] if mask is not None else None
            return self.satellite_height_head.tiled_height(
                patches, pos, valid, grid_hw, self.satellite_encoder.side, self.decode_chunk_size)
        height_map, _ = self.satellite_height_head(patches, height, width, pos=pos)
        return height_map[:, 0]

    def solve_uav_only(self, x0, pos, calls=16):
        """Run the original solver without a satellite state."""
        return self.solve_iterations(x0, pos, calls=calls)[0]

    def _injections(self, x0, satellite0):
        """Project fixed inputs once per rollout, keeping the satellite gradient connected."""
        norm = self.block.inj_norm
        uav = self.block.inj(norm(x0.flatten(0, 1)))
        sat = None if satellite0 is None else self.refiner.satellite_inj(norm(satellite0))
        return uav, sat

    def _step(self, z, x0, pos, base, sat, coords, mask, metrics=None, injections=None):
        enabled = self.training and self.refiner.tiled and metrics is None and sat is not None
        # Small stages save little compute. Large mosaics need the full memory savings.
        tokens = z.size(1) * z.size(2) + sat.size(1) if enabled else 0
        return recompute(enabled, self.solver_step, z, x0, pos, base, sat, coords, mask, metrics, injections,
                         cache_attention=z.is_cuda and 8192 <= tokens <= 12288)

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
                         initial_z=None,
                         satellite0=None, cross_metrics=None):
        z = x0.clone() if initial_z is None else initial_z.clone()
        single = z.ndim == 3
        if single:
            z, x0, pos = z.unsqueeze(0), x0.unsqueeze(0), pos.unsqueeze(0)
        if satellite0 is None:
            satellite0 = satellite
        injections = self._injections(x0, satellite0) if calls > 0 else None
        for _ in range(calls):
            metrics = {} if satellite0 is not None and cross_metrics is not None else None
            z, satellite = self._step(z, x0, pos, satellite0, satellite, satellite_pos,
                                      satellite_mask, metrics, injections)
            if metrics is not None:
                valid = satellite_mask[..., None] if satellite_mask is not None else torch.ones_like(satellite[..., :1])
                metrics['satellite_state_rms'] = ((satellite.float().square() * valid).sum() /
                                                  (valid.sum() * satellite.size(-1))).sqrt().detach()
                metrics['uav_state_rms'] = z.float().square().mean().sqrt().detach()
                cross_metrics.append(metrics)
        return (z[0] if single else z), satellite

    # ------------------------------------------------------------------ outputs
    def decode(self, z, H, W, pos):
        """States (S, P, C) -> depth (S, H, W, 1), depth_conf (S, H, W), rays (S, H, W, 6), world_points (S, H, W, 3),
        world_points_conf, pose_enc (S, 9). The heads run per view, in chunks of decode_chunk_size views."""
        S = z.shape[0]
        rays, depth, cam_tokens = [], [], []
        for s in range(0, S, self.decode_chunk_size):
            f, p = z[s:s + self.decode_chunk_size], pos[s:s + self.decode_chunk_size]
            ray_out, ray_features = self.ray_head(f, H=H, W=W, patch_start_idx=self.patch_start_idx, pos=p)
            depth_out, _ = recompute(self.training and self.refiner.tiled, self.depth_head,
                                     f, H, W, self.patch_start_idx, p)
            rays.append(ray_out)
            depth.append(depth_out)
            cam_tokens.append(ray_features[:, 0])
        cat = lambda xs: xs[0] if len(xs) == 1 else torch.cat(xs, dim=0)  # noqa: E731
        rays = cat(rays).movedim(1, -1).contiguous().view(S, H, W, 6)
        depth, conf = torch.split(cat(depth).movedim(1, -1).contiguous(), [1, 1], dim=-1)
        depth = torch.exp(depth.clamp(max=15.0)).view(S, H, W, 1)          # bf16-safe ceiling on the exponent
        conf = (torch.exp(conf.squeeze(-1)) + 1.0).view(S, H, W)
        world_points = rays[..., 3:6] + rays[..., :3] * depth
        pose_enc = self.camera_head(cat(cam_tokens))
        return {
            "world_points": world_points,
            "world_points_conf": conf,
            "depth": depth,
            "depth_conf": conf,
            "rays": rays,
            "pose_enc": pose_enc,
        }
