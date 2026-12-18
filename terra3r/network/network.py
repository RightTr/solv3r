# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: the encoder, view tokens and output heads of DVLT around the Solv3R block; no step schedule,
# training or configuration code.
"""The Solv3R network: image encoder, solver block, output heads."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from .block import SolverBlock, SatelliteMatchingBlock
from .dinov2 import DinoV2Encoder
from .heads import CameraHead, DecoderHead
from .rope import PositionGetter, RotaryPositionEmbedding2D
from .satellite_enc import SatelliteEnc
from .sah import SatelliteAlignmentHead
from .matching_head import SatelliteMatchingHead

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
                 head_heads=6, decode_chunk_size=8, matching_head=False):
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
        self.refiner = SatelliteMatchingBlock(self.block)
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
                                               num_register_tokens=num_register_tokens)
        self.alignment_head = SatelliteAlignmentHead(embed_dim, self.refiner.satellite_frame,
                                                     self.refiner.satellite_gates)
        self.satellite_height_head = deepcopy(self.depth_head).requires_grad_(True)
        self.matching_head = SatelliteMatchingHead(embed_dim) if matching_head else None

    # ------------------------------------------------------------------ inputs
    def encode_images(self, images):
        """images (S, 3, H, W) in [0, 1] -> patch features (S, H/14 * W/14, C)."""
        return self.encoder((images - self._mean) / self._std)

    def encode_satellite(self, images, features=None):
        return self.satellite_encoder(images, features=features)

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

    def solve(self, x0, pos, satellite, calls=16,
              initial_z=None, satellite_spatial=None, satellite_mask=None,
              alignment_init=None, previous_view=None, return_satellite_state=False,
              *, satellite_gsd=None, satellite_valid_mask=None):
        """Solve with a recurrent view query and fixed satellite spatial queries.

        ``satellite_spatial`` is accepted only for call-site compatibility and
        ignored. Satellite state recurs within this solve only.
        """
        sat0 = torch.cat((self.satellite_encoder.view_token, satellite['features'].unsqueeze(0)), dim=1)
        sat = sat0
        grid_h, grid_w = satellite['grid_size']
        sat_pos = self.position_getter(1, grid_h, grid_w, x0.device) + 1
        sat_pos = torch.cat((sat_pos.new_zeros(1, 1, 2), sat_pos), dim=1)
        z, sat = self.solve_iterations(x0, pos, sat, sat_pos, satellite_mask, calls=calls,
                                       initial_z=initial_z, satellite0=sat0)
        geo = self.satellite_readout(z, sat, sat0, sat_pos, (grid_h, grid_w),
                                     satellite_mask, alignment_init=alignment_init, previous_view=previous_view,
                                     return_satellite_state=return_satellite_state,
                                     satellite_gsd=satellite_gsd, satellite_valid_mask=satellite_valid_mask)
        return z, geo

    def satellite_readout(self, z, sat, sat0, sat_pos, grid_hw, satellite_mask=None,
                         alignment_init=None, previous_view=None, return_satellite_state=False,
                         *, satellite_gsd=None, satellite_valid_mask=None):
        """Read alignment and optional recurrent state from an existing solver state."""
        grid_h, grid_w = grid_hw
        phi, view, phi_steps = self.alignment_head(sat, sat_pos, satellite_mask,
                                                    satellite_hw=(grid_h * self.patch_size, grid_w * self.patch_size),
                                                    alignment_init=alignment_init, previous_view=previous_view,
                                                    return_steps=True)
        geo = {'phi': phi[0], 'phi_steps': phi_steps[0], 'alignment_view': view[0], 'view_state': view[0]}
        geo.update(self.decode_satellite_dsm(sat, sat_pos, grid_h * self.patch_size, grid_w * self.patch_size,
                                             gsd=satellite_gsd, valid_mask=satellite_valid_mask))
        if alignment_init is not None:
            geo['alignment_init'] = torch.as_tensor(alignment_init, device=phi.device, dtype=torch.float32).reshape(-1, 8)[0]
        if return_satellite_state:
            geo['satellite_spatial'] = sat[:, 1:]
        return geo

    def decode_satellite_dsm(self, satellite, positions, height, width, *, gsd=None, valid_mask=None):
        """Decode metric relative Z and confidence from the final satellite patch grid."""
        decoded, _ = self.satellite_height_head(satellite[:, 1:], H=height, W=width,
                                                 pos=positions[:, 1:])
        depth_signal, logits = decoded[0].float().unbind(0)
        # Preserve the pretrained depth ordering, with height increasing towards the camera.
        height_m = -depth_signal
        if valid_mask is None:
            dsm = height_m - height_m.mean()
        else:
            mean = torch.where(valid_mask, height_m, 0.).sum() / valid_mask.sum().clamp_min(1)
            dsm = height_m - mean
        result = {'satellite_dsm': dsm, 'satellite_dsm_conf_logits': logits,
                  'satellite_dsm_confidence': logits.sigmoid()}
        if gsd is not None:
            y, x = torch.meshgrid(torch.arange(height, device=dsm.device, dtype=dsm.dtype),
                                 torch.arange(width, device=dsm.device, dtype=dsm.dtype), indexing='ij')
            gx, gy = torch.as_tensor(gsd, device=dsm.device, dtype=dsm.dtype).expand(2)
            # Crop-local axes with the image center as the horizontal origin.
            result['satellite_pointmap'] = torch.stack(
                ((x - (width - 1) / 2) * gx, ((height - 1) / 2 - y) * gy, dsm), dim=-1)
        return result

    def matching_output(self, uav, satellite, labels):
        result = {'labels': labels}
        if labels is not None:
            result['output_logits_u2s'] = self.matching_head(
                uav[:, self.patch_start_idx:], satellite[:, 1:], labels)
        return result

    def solve_uav_only(self, x0, pos, calls=16):
        """Run the original solver without a satellite state."""
        return self.solve_iterations(x0, pos, calls=calls)[0]

    def solver_step(self, z, x0, pos, satellite0=None, satellite_state=None, satellite_pos=None,
                    satellite_mask=None, metrics=None):
        """One shared solver call for offline, training, and full-window streaming.

        The view query comes from the current satellite frame output. Spatial
        queries come from the initial map. Both token states recur across calls.
        """
        block = self.block
        batch, views, patches, dim = z.shape
        frame = block._frame(z.flatten(0, 1), x0.flatten(0, 1), pos.flatten(0, 1))
        frame = frame.reshape(batch, views, patches, dim)
        satellite = None
        if satellite0 is not None:
            satellite, frame = self.refiner(
                block, frame, satellite0, satellite_pos, satellite_state,
                satellite_mask, metrics=metrics)
        uav = block.global_attn(frame.reshape(batch, views * patches, dim), block.g_global)
        return block._rescale(uav).reshape(batch, views, patches, dim), satellite

    def solve_iterations(self, x0, pos, satellite=None, satellite_pos=None, satellite_mask=None, calls=16,
                         initial_z=None,
                         satellite0=None, cross_metrics=None):
        z = x0.clone() if initial_z is None else initial_z.clone()
        single = z.ndim == 3
        if single:
            z, x0, pos = z.unsqueeze(0), x0.unsqueeze(0), pos.unsqueeze(0)
        batch, views, patches, dim = z.shape
        if satellite0 is None:
            satellite0 = satellite
        satellite_state = satellite
        for step in range(calls):
            metrics = {} if satellite0 is not None and cross_metrics is not None else None
            z, satellite_state = self.solver_step(z, x0, pos, satellite0, satellite_state,
                                                   satellite_pos, satellite_mask, metrics)
            satellite = satellite_state
            if satellite is not None:
                if metrics is not None:
                    valid = satellite_mask[..., None] if satellite_mask is not None else torch.ones_like(satellite[..., :1])
                    metrics['satellite_state_rms'] = ((satellite.float().square() * valid).sum() /
                                                      (valid.sum() * dim)).sqrt().detach()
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
            depth_out, _ = self.depth_head(f, H=H, W=W, patch_start_idx=self.patch_start_idx, pos=p)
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
