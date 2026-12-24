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
from .cameras import camera_ranges, pose_enc_to_extri_intri
from .dinov2 import DinoV2Encoder
from .heads import CameraHead, DecoderHead, alignment_mlp
from .layers import recompute
from .matching import SatelliteMatchingHead
from .rope import PositionGetter, RotaryPositionEmbedding2D
from .satellite_enc import SatelliteEnc
from .sah import SatelliteAlignmentHead, camera_heading, camera_priors, camera_transforms
from ..pose_graph import PoseConfidence

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


class Terra3RNetwork(nn.Module):
    """UAV views use camera, register and patch tokens; the satellite uses view tokens and patches.

    encoder      DINOv2 ViT-B/14 image features (frozen, from DVLT)
    block        the UAV Solv3R block
    refiner      recurrent satellite/UAV cross-adapters after each solver call
    ray_head     dense rays (direction, origin) per pixel     \
    depth_head   dense depth and its confidence per pixel      } output heads (from DVLT)
    camera_head  pose encoding from the camera token          /
    """

    def __init__(self, patch_size=14, embed_dim=768, num_heads=12, num_register_tokens=4, head_dim=384, head_depth=2,
                 head_heads=6, decode_chunk_size=8, tile_size=252, matching_head=False,
                 pose_graph=False, sah_key_rope=True, frame_alignment=False,
                 camera_canonical=None, canonical_options=None):
        super().__init__()
        self.frame_alignment = frame_alignment
        self.camera_canonical = frame_alignment and camera_canonical is not False
        self.canonical_options = canonical_options or {}
        self.pose_graph = pose_graph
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
        for module in (self.encoder, self.camera_token, self.register_token,
                       self.ray_head, self.depth_head, self.camera_head):
            module.requires_grad_(False)
        self.satellite_encoder = SatelliteEnc(patch_size=patch_size, embed_dim=embed_dim,
                                               num_register_tokens=num_register_tokens, tile_size=tile_size)
        self.alignment_head = SatelliteAlignmentHead(embed_dim, self.block.frame_attn,
                                                     self.block.g_frame, patch_size=patch_size,
                                                     key_rope=sah_key_rope)
        geometry_dim = 4 * head_dim + 2  # camera and spatial means at two layers, fx/W and fy/H
        self.scale_head = alignment_mlp(geometry_dim, 1, bias=[math.log(256.)])
        self.gravity_head = alignment_mlp(geometry_dim, 3, bias=[0., 0., -1.])
        head_kw['rope'] = None
        self.satellite_height_head = DecoderHead(out_dim=1, head_type="conv", **head_kw)

        self.matching_head = SatelliteMatchingHead(embed_dim) if matching_head else None
        self.confidence = PoseConfidence(geometry_dim, embed_dim) if pose_graph else None

    # ------------------------------------------------------------------ inputs
    def encode_images(self, images):
        """images (S, 3, H, W) in [0, 1] -> patch features (S, H/14 * W/14, C)."""
        return self.encoder((images - self._mean) / self._std)

    def encode_satellite(self, images, features=None, **kwargs):
        return self.satellite_encoder(images, features=features, **kwargs)

    def view_tokens(self, S):
        """Camera and register tokens (S, 5, C); view 0 is the reference."""
        reference, other = self.camera_token[0].split(1)
        cameras = torch.cat((reference, other.expand(S - 1, -1, -1)))
        return torch.cat((cameras, self.register_token[0].expand(S, -1, -1)), dim=1)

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
              initial_z=None, satellite_mask=None, alignment_init=None, return_matches=False, frame_history=None):
        """Solve one window, optionally continuing a streaming tile memory."""
        satellite['history'] = frame_history
        sat0, sat_pos = self.satellite_tokens(satellite)
        encoder = self.satellite_encoder
        if satellite_mask is None:
            satellite_mask = encoder.tile_mask(satellite, None)
        initial, base, coords, mask = self.solver_tokens(satellite, sat0, sat_pos, satellite_mask, len(x0))
        z, sat = self.solve_iterations(x0, pos, initial, coords, mask, calls=calls,
                                       initial_z=initial_z, satellite0=base)
        sat = self.unpack_views(sat, satellite, len(z))
        encoder.remember(satellite, sat, satellite_mask)
        output = self.decode_aligned(z, pos, sat, sat_pos, satellite,
                                     satellite_mask, alignment_init, image_hw)
        if return_matches:
            descriptors = self.decode_matching(z, sat, x0, satellite, sat_pos)
            grid = tuple(n // self.patch_size for n in image_hw)
            valid = satellite_mask[0, 1:]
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
        valid = mask[:, 1:] if mask is not None else None
        views = encoded.get('views', sat[:, :1])
        if self.camera_canonical:
            # One local unit spans the median distance from this camera to its surface.
            ranges = camera_ranges(output['world_points'], output['pose_enc'][:, :3], **self.canonical_options)
            window_unit = ranges[0].clamp_min(self.canonical_options.get('min_scale', 1e-4))
            ranges = torch.where(ranges > 0, ranges, window_unit)
            ratio = ranges / window_unit
            output['camera_ranges'] = ranges
            window_log_scale = output['frame_log_scale'] - ratio[:, None].log()
            output['log_scale'] = window_log_scale.mean(0)
        priors = camera_priors(output, prior, encoded.get('history')) if self.frame_alignment else prior
        xy, yaw, view = self.alignment_head(views, sat[:, 1:].expand(len(views), -1, -1),
                                             coords[:, 1:], valid, priors)
        height = self.decode_satellite_height(sat, coords, encoded, mask)
        state = output['geo_state'] = dict(alignment_init=prior, satellite_height=height[0])
        if self.frame_alignment:
            frame_phi = torch.cat((output['frame_gravity_camera'], yaw, output['frame_log_scale'], xy), -1)
            with torch.autocast(device_type=z.device.type, enabled=False):
                axes = camera_transforms(frame_phi, output['pose_enc'])
            # Export uses the reference camera's transform in window coordinates.
            phi = torch.cat((axes[0, 2], camera_heading(axes[:1])[0], frame_phi[0, 5:]))
            state.update(phi=phi, frame_phi=frame_phi, frame_axes=axes, frame_priors=priors, views=view[:, 0])
            if self.camera_canonical:
                state.update(camera_range_ratio=ratio, window_log_scale=window_log_scale)
        else:
            state['phi'] = torch.cat((output['gravity'], yaw[0], output['log_scale'], xy[0]))
        if self.confidence is not None:
            geometry = output.pop('geometry_conf_inputs')
            with torch.no_grad():
                scales = state.get('window_log_scale', output['frame_log_scale'])
                tilt = (output['frame_gravity'] - output['gravity']).square().sum(-1, keepdim=True) / 2
                disagreement = torch.cat((tilt, (scales - output['log_scale']).square()), -1)
            if detach_confidence_inputs:
                geometry, view = geometry.detach(), view.detach()
            query = view[:, 0] if self.frame_alignment else view[0, 0]
            state.update(self.confidence(geometry, query, disagreement))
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

    def solver_step(self, z, pos, satellite, satellite_pos, satellite_mask, metrics, uav_inj, sat_inj):
        """One UAV update with optional bidirectional satellite attention."""
        block = self.block
        batch, views, patches, dim = z.shape
        frame = block.frame_attn(z.flatten(0, 1) + uav_inj, block.g_frame, pos.flatten(0, 1))
        frame = frame.reshape(batch, views, patches, dim)
        if satellite is not None:
            state = satellite + sat_inj
            if self.frame_alignment:
                # Bind each recurrent query to its own camera before joint attention.
                camera_tokens = frame[:, :, 0]  # [batch, cameras, channels]
                view_tokens = state[:, :views] + camera_tokens
                state = torch.cat((view_tokens, state[:, views:]), dim=1)
            satellite, frame = self.refiner(block, frame, state, satellite_pos, satellite_mask, metrics,
                                             views=views if self.frame_alignment else 1)
        uav = block.global_attn(frame.reshape(batch, views * patches, dim), block.g_global)
        return block._rescale(uav).reshape(batch, views, patches, dim), satellite

    def solver_tokens(self, encoded, base, coords, mask, count):
        """Prepare the recurrent state once per window. Each tile appears only once."""
        initial = self.satellite_encoder.restore(encoded, base)
        if not self.frame_alignment:
            return initial, base, coords, mask

        def expand_prefix(tensor):
            prefix = tensor[:, :1].expand(-1, count, *tensor.shape[2:])
            return torch.cat((prefix, tensor[:, 1:]), dim=1)

        base = expand_prefix(base)
        history = encoded.get('history')
        if history is None:
            views = base[:, :count]
        else:
            last = history['views'].detach().to(base)
            # Retain cameras 1..S-1 and initialize the incoming camera from S-1.
            views = torch.cat((last[1:], last[-1:]), dim=0)[None]
        initial = torch.cat((views, initial[:, 1:]), dim=1)
        return initial, base, expand_prefix(coords), expand_prefix(mask) if mask is not None else None

    def unpack_views(self, sat, encoded, count):
        # Tile memory and dense heads keep the original one-prefix layout.
        if self.frame_alignment:
            encoded['views'] = sat[0, :count, None]
            return sat[:, count-1:]
        return sat

    def solve_iterations(self, x0, pos, satellite=None, satellite_pos=None, satellite_mask=None, calls=16,
                         initial_z=None, satellite0=None, cross_metrics=None, cache=None):
        z = x0.clone() if initial_z is None else initial_z.clone()
        single = z.ndim == 3
        if single:
            z, x0, pos = z.unsqueeze(0), x0.unsqueeze(0), pos.unsqueeze(0)
        norm = self.block.inj_norm
        uav_inj = self.block.inj(norm(x0.flatten(0, 1)))
        base = satellite if satellite0 is None else satellite0
        sat_inj = self.refiner.satellite_inj(norm(base)) if base is not None else None
        for _ in range(calls):
            metrics = {} if cross_metrics is not None and satellite is not None else None
            checkpoint, save_attention = cache.policy() if cache is not None else (False, False)
            z, satellite = recompute(checkpoint, self.solver_step,
                                     z, pos, satellite, satellite_pos, satellite_mask, metrics,
                                     uav_inj, sat_inj, cache_attention=save_attention)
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
        frame_log_scale = self.scale_head(geometry).float()
        log_scale = frame_log_scale.mean(0)
        up_camera = F.normalize(self.gravity_head(geometry).float(), dim=-1)
        # Keep the small C2W rotation in FP32 even under autocast.
        up_world = (c2w[:, :3, :3] * up_camera[:, None, :]).sum(-1)
        gravity = F.normalize(up_world.mean(0), dim=-1)
        outputs = {
            "gravity": gravity, "log_scale": log_scale,
            "frame_gravity": up_world, "frame_gravity_camera": up_camera,
            "frame_log_scale": frame_log_scale, "frame_scale": frame_log_scale.exp(),
        }
        if self.confidence is not None:
            outputs['geometry_conf_inputs'] = geometry
        return outputs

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
        return {
            **self.decode_geometry(cat(geometry), pose_enc),
            "world_points": world_points,
            "world_points_conf": conf,
            "depth": depth,
            "depth_conf": conf,
            "rays": rays,
            "pose_enc": pose_enc,
        }
