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

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def to4x4(pose: Tensor) -> Tensor:
    """(..., 3, 4) -> (..., 4, 4) with the homogeneous row [0, 0, 0, 1]."""
    batch_shape = pose.shape[:-2]
    constants = torch.tensor([0.0, 0.0, 0.0, 1.0], device=pose.device, dtype=pose.dtype)
    constants = constants.view(*([1] * len(batch_shape)), 1, 4).expand(*batch_shape, 1, 4)
    return torch.cat([pose, constants], dim=-2)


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

        fov_h = pose_encoding[..., 7].clamp(_FOV_EPS, float(torch.pi) - _FOV_EPS)
        fov_w = pose_encoding[..., 8].clamp(_FOV_EPS, float(torch.pi) - _FOV_EPS)
        height, width = images_hw
        fy = (0.5 * height) / torch.tan(0.5 * fov_h)
        fx = (0.5 * width) / torch.tan(0.5 * fov_w)
        cx = torch.full_like(fx, 0.5 * width)
        cy = torch.full_like(fy, 0.5 * height)
        zero, one = torch.zeros_like(fx), torch.ones_like(fx)
        row0 = torch.stack([fx, zero, cx], dim=-1)
        row1 = torch.stack([zero, fy, cy], dim=-1)
        row2 = torch.stack([zero, zero, one], dim=-1)
        return extrinsics, torch.stack([row0, row1, row2], dim=-2)


def cameras_from_pose_enc(pose_enc, hw):
    """Pose encoding -> CPU homogeneous camera poses and pixel intrinsics."""
    extrinsics, intrinsics = pose_enc_to_extri_intri(pose_enc[None].detach().float().cpu(), hw)
    return to4x4(extrinsics)[0], intrinsics[0]


def _sample_offsets(points, centers, grid_size):
    height, width = points.shape[1:3]
    rows = torch.linspace(0, height - 1, min(height, grid_size), device=points.device).long()
    cols = torch.linspace(0, width - 1, min(width, grid_size), device=points.device).long()
    return points[:, rows[:, None], cols].float() - centers[:, None, None].float()


def camera_ranges(points, centers, grid_size=64, min_scale=1e-4):
    """Median Euclidean range per camera on the window canonical sampling grid.

    Return zero for missing or degenerate views, so GT losses can mask them.
    The inputs may also be camera-local GT points with zero centers.
    """
    samples = _sample_offsets(points, centers, grid_size)
    valid = torch.isfinite(samples).all(-1)
    ranges = torch.where(valid[..., None], samples, 0.).norm(dim=-1)
    median = ranges.masked_fill(~valid, torch.nan).flatten(1).nanmedian(dim=1).values
    return torch.where(torch.isfinite(median) & (median >= min_scale), median, 0.)


def canonicalize_geometry(world_points, pose_enc, grid_size=64, min_scale=1e-4):
    """Normalize around the first camera. Accept C2W centers or pose encodings."""
    points = world_points.float()
    cameras = pose_enc[..., :3].float()
    origin = cameras[0]
    distances = _sample_offsets(points[:1], cameras[:1], grid_size).norm(dim=-1)
    valid = torch.isfinite(distances)
    if not valid.any():
        raise ValueError('Canonical scale requires finite first-view points and camera origin')
    raw_scale = distances[valid].median()
    scale = raw_scale.clamp_min(min_scale)
    return {'points': (points - origin) / scale, 'cameras': (cameras - origin) / scale,
            'origin': origin, 'scale': scale, 'raw_scale': raw_scale,
            'scale_valid': raw_scale >= min_scale, 'valid_points': valid.sum(),
            'sampled_points': distances.numel()}
