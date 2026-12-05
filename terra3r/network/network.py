# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: the encoder, view tokens and output heads of DVLT around the Solv3R block; no step schedule,
# training or configuration code.
"""The Solv3R network: image encoder, solver block, output heads."""
from __future__ import annotations

import torch
from torch import nn

from .block import SolverBlock, BiCrossSolverBlock
from .dinov2 import DinoV2Encoder
from .heads import CameraHead, DecoderHead
from .rope import PositionGetter, RotaryPositionEmbedding2D
from .satellite_enc import SatelliteEnc
from .sah import AlignmentUpdate, activate_phi

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


class Terra3RNetwork(nn.Module):
    """UAV views use camera, register and patch tokens; the satellite uses a view token and patches.

    encoder      DINOv2 ViT-B/14 image features (frozen, from DVLT)
    block        the frozen UAV Solv3R block
    refiner      the three-stage UAV-satellite solver, shared across solver calls
    ray_head     dense rays (direction, origin) per pixel     \
    depth_head   dense depth and its confidence per pixel      } output heads (frozen, from DVLT)
    camera_head  pose encoding from the camera token          /
    """

    def __init__(self, patch_size=14, embed_dim=768, num_heads=12, num_register_tokens=4, head_dim=384, head_depth=2,
                 head_heads=6, decode_chunk_size=8, solver_type="bicross", bounded_update=0.02,
                 train_uav_scale=True, feedback_warmup_steps=0):
        super().__init__()
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.patch_start_idx = 1 + num_register_tokens
        self.decode_chunk_size = decode_chunk_size
        if feedback_warmup_steps < 0:
            raise ValueError("feedback_warmup_steps must be nonnegative")
        self.feedback_warmup_steps = feedback_warmup_steps

        self.encoder = DinoV2Encoder(patch_size=patch_size, embed_dim=embed_dim, num_register_tokens=num_register_tokens)
        self.embed_dim = embed_dim
        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.position_getter = PositionGetter()
        self.camera_token = nn.Parameter(torch.zeros(1, 2, 1, embed_dim))     # [reference view, other views]
        self.register_token = nn.Parameter(torch.zeros(1, 1, num_register_tokens, embed_dim))
        self.block = SolverBlock(embed_dim, num_heads, rope=self.rope)
        if solver_type != "bicross":
            raise ValueError("Only the bicross solver is supported")
        self.refiner = BiCrossSolverBlock(self.block, embed_dim, num_heads,
                                         bounded_update=bounded_update, train_uav_scale=train_uav_scale)
        self.solver_type = solver_type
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
        self.satellite_encoder = SatelliteEnc(
            patch_size=patch_size, embed_dim=embed_dim, num_register_tokens=num_register_tokens)
        self.alignment_update = AlignmentUpdate(embed_dim)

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

    def solve(self, x0, pos, satellite, calls=16, on_refinement=None, feedback_step=None):
        """Run the solver; feedback_step is the zero-based optimizer step for warmup.

        Feedback diagnostics are detached RMS values before the solver rescale.
        """
        if self.feedback_warmup_steps:
            if feedback_step is None or feedback_step < 0:
                raise ValueError("A nonnegative feedback_step is required when feedback warmup is enabled")
            feedback_weight = min(feedback_step / self.feedback_warmup_steps, 1.0)
        else:
            feedback_weight = 1.0
        z = x0.clone()
        sat0 = torch.cat((self.satellite_encoder.view_token, satellite['features'].unsqueeze(0)), dim=1)
        grid_h, grid_w = satellite['grid_size']
        sat_pos = self.position_getter(1, grid_h, grid_w, z.device) + 1
        sat_pos = torch.cat((sat_pos.new_zeros(1, 1, 2), sat_pos), dim=1)
        sat = sat0
        alignment = self.alignment_update.token
        phi = activate_phi(self.alignment_update.initial_phi)
        phi_steps, feedback_steps = [], []
        if on_refinement is not None:
            on_refinement(0, z, {'phi': phi, 'phi_steps': phi.unsqueeze(0)})
        for step in range(calls):
            z, sat, alignment, feedback = self.refiner(
                self.block, z, x0, pos, sat, sat0, sat_pos, alignment,
                feedback_weight=feedback_weight, return_feedback=True)
            feedback_steps.append(feedback)
            alignment, phi = self.alignment_update(alignment, phi)
            phi_steps.append(phi)
            if on_refinement is not None:
                on_refinement(step + 1, z, {'phi': phi, 'phi_steps': torch.stack(phi_steps),
                                              'feedback': feedback, 'feedback_weight': feedback_weight})
        return z, {'phi': phi, 'phi_steps': torch.stack(phi_steps),
                   'feedback_steps': {key: torch.stack([entry[key] for entry in feedback_steps])
                                      for key in feedback_steps[0]},
                   'feedback_weight': feedback_weight}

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
