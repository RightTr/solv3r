# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: the encoder, view tokens and output heads of DVLT around the Solv3R block; no step schedule,
# training or configuration code.
"""The Solv3R network: image encoder, solver block, output heads."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .block import SolverBlock, SatelliteCrossBlock
from .cameras import canonicalize_geometry, pixel_grid, pose_enc_to_extri_intri
from .dinov2 import DinoV2Encoder
from .heads import CameraHead, DecoderHead
from .layers import PatchEmbed, recompute
from .rope import PositionGetter, RotaryPositionEmbedding2D
from .satellite_enc import SatelliteEnc
from .sah import DecoupledAbsoluteAlignmentHead, recover_origin_xy, satellite_projection


class Terra3RNetwork(nn.Module):
    """Joint UAV and satellite solver with dense geometry and a shared map alignment."""

    def __init__(self, patch_size=14, embed_dim=768, num_heads=12, num_register_tokens=4, head_dim=384, head_depth=2,
                 head_heads=6, decode_chunk_size=4, tile_size=252, relative_height=False):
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
        for module in (self.encoder, self.camera_token, self.register_token,
                       self.ray_head, self.depth_head, self.camera_head):
            module.requires_grad_(False)
        self.satellite_encoder = SatelliteEnc(patch_size=patch_size, embed_dim=embed_dim,
                                               num_register_tokens=num_register_tokens, tile_size=tile_size)
        self.alignment_head = DecoupledAbsoluteAlignmentHead(embed_dim, self.block.frame_attn, patch_size=patch_size, relative_height=relative_height)
        head_kw['rope'] = None
        self.satellite_height_head = DecoderHead(out_dim=1, head_type="conv", **head_kw)

        # Pi3X conditions DINO patch tokens with a zero-initialized projection of camera-plane XY.
        self.ray_embed = PatchEmbed(patch_size=patch_size, in_chans=2, embed_dim=embed_dim)
        nn.init.zeros_(self.ray_embed.proj.weight)
        nn.init.zeros_(self.ray_embed.proj.bias)

    # ------------------------------------------------------------------ inputs
    def encode_images(self, images):
        """images (S, 3, H, W) in [0, 1] -> patch features (S, H/14 * W/14, C)."""
        return self.encoder.encode_rgb(images)

    def uav_tokens(self, images, features, intrinsics):
        """Condition Solver patches without modifying cached frame features."""
        h, w = images.shape[-2:]
        with torch.autocast(device_type=images.device.type, enabled=False):
            pixels = pixel_grid(images[0, 0].float()).reshape(-1, 3).T
            rays = torch.linalg.inv(intrinsics.float())[..., :2, :] @ pixels
        patches = features.float() + self.ray_embed(rays.reshape(-1, 2, h, w))
        return torch.cat((self.view_tokens(len(images)), patches), dim=1)

    def view_tokens(self, S):
        """Camera and register tokens (S, 5, C); view 0 is the reference."""
        reference, other = self.camera_token[0].split(1)
        cameras = torch.cat((reference, other.expand(S - 1, -1, -1)))
        return torch.cat((cameras, self.register_token[0].expand(S, -1, -1)), dim=1)

    def rope_positions(self, S, H, W, device):
        """(S, P, 2) patch-grid positions (from 1); the camera and register tokens sit at 0."""
        pos = self.position_getter(S, H // self.patch_size, W // self.patch_size, device) + 1
        return F.pad(pos, (0, 0, self.patch_start_idx, 0))

    def decode_aligned(self, z, pos, sat, coords, encoded, mask, image_hw, *, intrinsics, gsd, prior=None,
                       supervised=False, canonical_options=None):
        """Read all views in one canonical frame, with the same scale as the losses."""
        output = self.decode(z, *image_hw, pos)
        canonical = canonicalize_geometry(output['world_points'], output['pose_enc'], **(canonical_options or {}))
        output['canonical'] = canonical
        patches, positions, valid = sat[:, 1:], coords[:, 1:], mask[:, 1:]

        with torch.autocast(device_type=z.device.type, enabled=False):
            c2w, _ = pose_enc_to_extri_intri(output['pose_enc'].float())

        result = self.alignment_head(
            sat[:, :1], patches, positions, valid, z[:, self.patch_start_idx:],
            pos[:, self.patch_start_idx:], z[:, :1], intrinsics, gsd=gsd, supervised=supervised, prior=prior)
        center = canonical['points_center'].detach()
        result['points_center'] = center
        up, yaw, log_s = result['up'], result['yaw'], result['log_scale']
        if 'xy_c0' in result:
            origin = result['xy_c0']
            result['xy_center'] = satellite_projection(torch.cat((up, yaw, log_s, origin)))(center)
        else:
            origin = recover_origin_xy(up, yaw, log_s, result['xy_center'], center)
        phi = torch.cat((up, yaw, log_s, origin))
        matching = result['matching']
        # Only for the existing per-frame auxiliary losses. Pose decoding
        # never feeds into the absolute readout.
        with torch.autocast(device_type=z.device.type, enabled=False):
            up_camera = c2w[:, :3, :3].detach().transpose(1, 2) @ phi[:3]
            output.update(gravity=phi[:3], log_scale=phi[5:6], frame_gravity_camera=up_camera,
                          frame_log_scale=phi[5:6].expand(len(z), 1))
        # Only the satellite height decoder uses the local DINO skip.
        patches = patches + encoded['anchor_features'].to(patches) * self.block.target_rms[3].to(patches)
        height = self.satellite_height_head.tiled_height(
            patches, positions, valid[0], encoded['grid_size'], self.satellite_encoder.side, self.decode_chunk_size)
        output['geo_state'] = dict(phi=phi, satellite_height=height[0], decoupled=result)
        if 'agl_px' in result:
            output['geo_state']['agl_px'] = result['agl_px']
        else:
            with torch.autocast(device_type=z.device.type, enabled=False):
                centers = canonical['cameras'].float()
                dz = (centers - centers[:1]) @ up.float()
                output['geo_state']['relative_z_m'] = dz * log_s.exp().reshape(()) * gsd
        if supervised:
            output['geo_state']['matching'] = matching
        return output

    def solver_step(self, z, pos, satellite, satellite_pos, satellite_mask, metrics, uav_inj, sat_inj):
        """One UAV update with bidirectional satellite attention."""
        block = self.block
        batch, views, patches, dim = z.shape
        frame = block.frame_attn(z.flatten(0, 1) + uav_inj, block.g_frame, pos.flatten(0, 1))
        frame = frame.reshape(batch, views, patches, dim)
        satellite, frame = self.refiner(block, frame, satellite + sat_inj, satellite_pos, satellite_mask, metrics)
        uav = block.global_attn(frame.reshape(batch, views * patches, dim), block.g_global)
        return block._rescale(uav).reshape(batch, views, patches, dim), satellite

    def solve(self, x0, pos, encoded, satellite_mask, calls, *, offset=None, cross_metrics=None, cache=None):
        """Inject the same conditioned UAV tokens at each iteration and tile history once."""
        base, satellite_pos = self.satellite_encoder.tile_tokens(encoded, self.position_getter)
        satellite = self.satellite_encoder.restore(encoded, base)
        # Carry only the recurrent residual. Every iteration still injects the original x0.
        z = x0
        if offset is not None:
            z = x0.clone()
            z[:len(offset)] += offset
        z = z.unsqueeze(0)
        pos = pos.unsqueeze(0)
        norm = self.block.inj_norm
        uav_inj = self.block.inj(norm(x0))
        sat_inj = self.refiner.satellite_inj(norm(base))
        for i in range(calls):
            metrics = cross_metrics if i == calls - 1 else None
            checkpoint, save_attention = cache.policy() if cache is not None else (False, False)
            z, satellite = recompute(checkpoint, self.solver_step,
                                     z, pos, satellite, satellite_pos, satellite_mask, metrics,
                                     uav_inj, sat_inj, cache_attention=save_attention)
            if metrics is not None:
                valid = satellite_mask[..., None]
                metrics['satellite_state_rms'] = ((satellite.float().square() * valid).sum() /
                                                  (valid.sum() * satellite.size(-1))).sqrt().detach()
                metrics['uav_state_rms'] = z.float().square().mean().sqrt().detach()
        return z[0], satellite, satellite_pos

    # ------------------------------------------------------------------ outputs
    def decode(self, z, H, W, pos):
        """Decode geometry, including point filtering scores only at inference."""
        S = z.shape[0]
        chunk = self.decode_chunk_size
        def decode_chunk(f, p):
            ray, tokens = self.ray_head(f, H, W, self.patch_start_idx, p)
            depth, _ = recompute(self.training, self.depth_head, f, H, W, self.patch_start_idx, p)
            return ray, depth, tokens[:, 0]

        chunks = (decode_chunk(f, p) for f, p in zip(z.split(chunk), pos.split(chunk)))
        rays, depth, camera_tokens = (xs[0] if len(xs) == 1 else torch.cat(xs) for xs in zip(*chunks))
        rays = rays.movedim(1, -1).contiguous().view(S, H, W, 6)
        depth, conf = depth.movedim(1, -1).contiguous().split(1, dim=-1)
        depth = torch.exp(depth.clamp(max=15.0)).view(S, H, W, 1)          # bf16-safe ceiling on the exponent
        world_points = rays[..., 3:6] + rays[..., :3] * depth
        pose_enc = self.camera_head(camera_tokens)
        output = dict(world_points=world_points, depth=depth, rays=rays, pose_enc=pose_enc)
        if not self.training:
            score = conf.squeeze(-1).exp() + 1.
            output.update(depth_conf=score, world_points_conf=score)
        return output
