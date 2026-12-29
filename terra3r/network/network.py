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
from .cameras import pixel_grid, pose_enc_to_extri_intri
from .dinov2 import DinoV2Encoder
from .heads import CameraHead, DecoderHead, alignment_mlp
from .layers import PatchEmbed, recompute
from .matching import SatelliteMatchingHead
from .rope import PositionGetter, RotaryPositionEmbedding2D
from .satellite_enc import SatelliteEnc
from .sah import SatelliteAlignmentHead


class Terra3RNetwork(nn.Module):
    """Joint UAV and satellite solver with dense geometry and a shared map alignment."""

    def __init__(self, patch_size=14, embed_dim=768, num_heads=12, num_register_tokens=4, head_dim=384, head_depth=2,
                 head_heads=6, decode_chunk_size=8, tile_size=252):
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
        self.alignment_head = SatelliteAlignmentHead(embed_dim, self.block.frame_attn,
                                                     self.block.g_frame, patch_size=patch_size)
        geometry_dim = 4 * head_dim + 2  # camera and spatial means at two layers, fx/W and fy/H
        self.scale_head = alignment_mlp(geometry_dim, 1, bias=[math.log(256.)])
        self.gravity_head = alignment_mlp(geometry_dim, 3, bias=[0., 0., -1.])
        head_kw['rope'] = None
        self.satellite_height_head = DecoderHead(out_dim=1, head_type="conv", **head_kw)

        self.matching_head = SatelliteMatchingHead(embed_dim)
        # Pi3X conditions DINO patch tokens with a zero-initialized projection of camera-plane XY.
        self.ray_embed = PatchEmbed(patch_size=patch_size, in_chans=2, embed_dim=embed_dim)
        nn.init.zeros_(self.ray_embed.proj.weight)
        nn.init.zeros_(self.ray_embed.proj.bias)

    # ------------------------------------------------------------------ inputs
    def encode_images(self, images):
        """images (S, 3, H, W) in [0, 1] -> patch features (S, H/14 * W/14, C)."""
        return self.encoder.encode_rgb(images)

    def uav_tokens(self, images, features, intrinsics=None):
        """Condition only Solver patches. Keep the cached DINO anchors unchanged."""
        patches = features.float()
        if intrinsics is not None:
            h, w = images.shape[-2:]
            # Integer pixel centres match our resized K. A +0.5 grid would also require shifting K.
            with torch.autocast(device_type=images.device.type, enabled=False):
                pixels = pixel_grid(images[0, 0].float()).reshape(-1, 3).T
                rays = torch.linalg.inv(intrinsics.float())[..., :2, :] @ pixels
            patches = patches + self.ray_embed(rays.reshape(-1, 2, h, w))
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

    def decode_matching(self, z, sat, anchors, encoded, coords):
        start = self.patch_start_idx
        descriptors = self.matching_head(z[:, start:], sat[0, 1:], anchors, encoded['anchor_features'])
        descriptors['xy'] = coords[0, 1:].flip(-1).long() - 1
        return descriptors

    def decode_aligned(self, z, pos, sat, coords, encoded, mask, prior, agl_px, image_hw, *, matching,
                       intrinsics=None):
        """Jointly refine XY, yaw and AGL using fixed solver tokens."""
        output = self.decode(z, *image_hw, pos, intrinsics=intrinsics)
        reference_K = intrinsics[0] if intrinsics is not None and intrinsics.ndim == 3 else intrinsics
        patches, positions, valid = sat[:, 1:], coords[:, 1:], mask[:, 1:]
        xy, yaw, agl = self.alignment_head(
            sat[:, :1], patches, positions, valid, prior, output['reference_up'], agl_px,
            output['reference_focal'], image_hw, z[:1, self.patch_start_idx:], pos[:1, self.patch_start_idx:],
            matching=matching, reference_K=reference_K)
        phi = torch.cat((output['gravity'], yaw, output['log_scale'], xy))

        # Only the satellite height decoder uses the local DINO skip.
        patches = patches + encoded['anchor_features'].to(patches) * self.block.target_rms[3].to(patches)
        height = self.satellite_height_head.tiled_height(
            patches, positions, valid[0], encoded['grid_size'], self.satellite_encoder.side, self.decode_chunk_size)
        output['geo_state'] = dict(phi=phi, agl_px=agl, satellite_height=height[0])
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
    def decode_geometry(self, features, pose_enc, image_hw, intrinsics=None):
        """Aggregate frame predictions in the shared canonical coordinate system."""
        if intrinsics is None:
            # Unit image dimensions give normalized fallback focal lengths directly.
            c2w, predicted = pose_enc_to_extri_intri(pose_enc.float(), (1, 1))
            focal = predicted.detach().diagonal(dim1=-2, dim2=-1)[:, :2]
        else:
            c2w, _ = pose_enc_to_extri_intri(pose_enc.float())
            h, w = image_hw
            focal = intrinsics.detach().float().diagonal(dim1=-2, dim2=-1)[..., :2]
            focal = (focal / focal.new_tensor((w, h))).expand(len(features), 2)
        geometry = torch.cat((features.float(), focal), dim=-1)
        frame_log_scale = self.scale_head(geometry).float()
        log_scale = frame_log_scale.mean(0)
        up_camera = F.normalize(self.gravity_head(geometry).float(), dim=-1)
        # Keep the small C2W rotation in FP32 even under autocast.
        up_world = (c2w[:, :3, :3] * up_camera[:, None, :]).sum(-1)
        gravity = F.normalize(up_world.mean(0), dim=-1)
        # SAH projects into the first frame using the shared gravity estimate.
        reference_up = (c2w[0, :3, :3].detach() * gravity.detach()[:, None]).sum(0)
        return {
            "gravity": gravity, "log_scale": log_scale,
            "reference_up": reference_up,
            "reference_focal": focal[0],
            "frame_gravity_camera": up_camera,
            "frame_log_scale": frame_log_scale,
        }

    def decode(self, z, H, W, pos, *, intrinsics=None):
        """Decode geometry, including point filtering scores only at inference."""
        S = z.shape[0]
        chunk = self.decode_chunk_size
        def decode_chunk(f, p):
            ray, camera, pooled = self.ray_head(f, H, W, self.patch_start_idx, p, return_geometry=True)
            depth, _ = recompute(self.training, self.depth_head, f, H, W, self.patch_start_idx, p)
            return ray, depth, camera, pooled

        chunks = (decode_chunk(f, p) for f, p in zip(z.split(chunk), pos.split(chunk)))
        rays, depth, camera_tokens, geometry = (xs[0] if len(xs) == 1 else torch.cat(xs) for xs in zip(*chunks))
        rays = rays.movedim(1, -1).contiguous().view(S, H, W, 6)
        depth, conf = depth.movedim(1, -1).contiguous().split(1, dim=-1)
        depth = torch.exp(depth.clamp(max=15.0)).view(S, H, W, 1)          # bf16-safe ceiling on the exponent
        world_points = rays[..., 3:6] + rays[..., :3] * depth
        pose_enc = self.camera_head(camera_tokens)
        output = dict(self.decode_geometry(geometry, pose_enc, (H, W), intrinsics), world_points=world_points,
                      depth=depth, rays=rays, pose_enc=pose_enc)
        if not self.training:
            score = conf.squeeze(-1).exp() + 1.
            output.update(depth_conf=score, world_points_conf=score)
        return output
