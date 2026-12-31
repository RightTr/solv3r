# Adapted from DVLT (https://github.com/nv-tlabs/dvlt), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
# Modified for Solv3R: only the conversions used at inference.
#
# quat_to_mat is adapted from PyTorch3D (https://github.com/facebookresearch/pytorch3d,
# pytorch3d/transforms/rotation_conversions.py), Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.,
# BSD 3-Clause License (below); DVLT switched it to scalar-last (xyzw) quaternions.
#
# BSD 3-Clause License
#
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its contributors
#   may be used to endorse or promote products derived from this software without
#   specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Camera pose conversion and Terra3R canonical scene normalization."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


# =============================================================================
# Pose encoding: [Tx, Ty, Tz, qx, qy, qz, qw, fov_h, fov_w], principal point at the image centre
# =============================================================================


def quat_to_mat(quaternions: Tensor) -> Tensor:
    """Quaternions (..., 4), scalar-last (xyzw) -> rotation matrices (..., 3, 3)."""
    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    return torch.stack((
        1 - two_s * (j*j + k*k), two_s * (i*j - k*r), two_s * (i*k + j*r),
        two_s * (i*j + k*r), 1 - two_s * (i*i + k*k), two_s * (j*k - i*r),
        two_s * (i*k - j*r), two_s * (j*k + i*r), 1 - two_s * (i*i + j*j),
    ), -1).unflatten(-1, (3, 3))


def to4x4(pose: Tensor) -> Tensor:
    """(..., 3, 4) -> (..., 4, 4) with the homogeneous row [0, 0, 0, 1]."""
    row = pose.new_tensor([0., 0., 0., 1.]).expand(*pose.shape[:-2], 1, 4)
    return torch.cat((pose, row), -2)


_FOV_EPS = 1e-3


def pose_enc_to_extri_intri(pose_encoding: Tensor, images_hw=None):
    """Pose encodings (..., 9) -> extrinsics (..., 3, 4) and, given images_hw = (H, W), intrinsics (..., 3, 3) in pixels.
    Quaternions are normalized; fields of view are clamped to (eps, pi - eps). Runs in float32 (autocast disabled)."""
    with torch.amp.autocast(device_type="cuda", enabled=False):
        translation = pose_encoding[..., :3]
        quat_xyzw = F.normalize(pose_encoding[..., 3:7], dim=-1)
        rotation = quat_to_mat(quat_xyzw)
        extrinsics = torch.cat([rotation, translation.unsqueeze(-1)], dim=-1)
        if images_hw is None or pose_encoding.shape[-1] < 9:
            return extrinsics, None

        fov_h, fov_w = pose_encoding[..., 7:9].clamp(_FOV_EPS, torch.pi - _FOV_EPS).unbind(-1)
        height, width = images_hw
        fx, fy = (.5 * width) / torch.tan(.5 * fov_w), (.5 * height) / torch.tan(.5 * fov_h)
        zero, one = torch.zeros_like(fx), torch.ones_like(fx)
        intrinsics = torch.stack((fx, zero, torch.full_like(fx, .5 * width),
                                  zero, fy, torch.full_like(fy, .5 * height), zero, zero, one), -1)
        return extrinsics, intrinsics.unflatten(-1, (3, 3))


def pixel_grid(depth):
    """Homogeneous pixel centres matching the depth tensor's device and precision."""
    y, x = torch.meshgrid(*(torch.arange(n, device=depth.device, dtype=depth.dtype)
                            for n in depth.shape[-2:]), indexing='ij')
    return torch.stack((x, y, torch.ones_like(x)), -1)


def valid_depth(depth, mask=None):
    valid = torch.isfinite(depth) & (depth > 0)
    return valid if mask is None else valid & mask.bool()


def unproject_depth(depth, intrinsics, valid, pixels):
    """Return camera-space GT and rays in the caller's precision."""
    depth = torch.where(valid, depth, 0.)
    rays = torch.einsum('nij,hwj->nhwi', torch.linalg.inv(intrinsics), pixels).contiguous()
    return rays * depth[..., None], rays, depth


def cameras_from_pose_enc(pose_enc, hw):
    """Pose encoding -> CPU homogeneous camera poses and pixel intrinsics."""
    extrinsics, intrinsics = pose_enc_to_extri_intri(pose_enc[None].detach().float().cpu(), hw)
    return to4x4(extrinsics)[0], intrinsics[0]


def _sample_offsets(points, centers, grid_size):
    height, width = points.shape[1:3]
    rows = torch.linspace(0, height - 1, min(height, grid_size), device=points.device).long()
    cols = torch.linspace(0, width - 1, min(width, grid_size), device=points.device).long()
    return points[:, rows[:, None], cols].float() - centers[:, None, None].float()


def canonicalize_geometry(world_points, pose_enc, grid_size=64, min_scale=1e-4):
    """Normalize around the first camera. Accept C2W centers or pose encodings."""
    points = world_points.float()
    cameras = pose_enc[..., :3].float()
    origin = cameras[0]
    distances = _sample_offsets(points[:1], cameras[:1], grid_size).norm(dim=-1)
    valid = torch.isfinite(distances)
    raw_scale = distances[valid].median() if valid.any() else distances.new_zeros(())
    scale = raw_scale.clamp_min(min_scale)
    norm_points = (points - origin) / scale
    with torch.no_grad():
        samples = _sample_offsets(norm_points, torch.zeros_like(cameras), grid_size).reshape(-1, 3)
        samples = samples[torch.isfinite(samples).all(-1)]
        center = samples.median(dim=0).values if len(samples) else origin.new_zeros(3)
    return {'points': norm_points, 'points_center': center, 'cameras': (cameras - origin) / scale,
            'origin': origin, 'scale': scale, 'raw_scale': raw_scale,
            'scale_valid': raw_scale >= min_scale, 'valid_points': valid.sum(),
            'sampled_points': distances.numel()}
