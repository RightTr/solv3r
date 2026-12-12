"""MovingDrone dataset for explicit sequence paths, RGB, pose, and geometry."""

import math

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from scipy.spatial.transform import Rotation

from .base import BaseSequenceDataset
from .frame_sampling import MixedFrameSampler


class MovingDroneDataset(BaseSequenceDataset):
    def __init__(self, sequence_paths, output="rgb", dop_year=None,
                 satellite_crop_max_side=1036, satellite_crop_jitter_patches=0,
                 frame_sampling=None, **kwargs):
        if output not in ("rgb", "pose", "geometry", "training"):
            raise ValueError("output must be rgb, pose, geometry, or training")
        self.output = output
        self.dop_year = None if dop_year is None else str(dop_year)
        self.satellite_crop_max_side = int(satellite_crop_max_side)
        self.satellite_crop_jitter_patches = int(satellite_crop_jitter_patches)
        self.scene_cache = {}
        self.paths = [Path(path) for path in sequence_paths]
        super().__init__(self.paths, **kwargs)
        if frame_sampling is not None:
            self.frame_sampler = MixedFrameSampler(self, **frame_sampling)

    def _index_frame_ids(self, sequence, video_frame_count):
        if self.output == "rgb":
            return list(range(video_frame_count))
        return [frame_id for frame_id in sorted(self.load_poses(sequence))
                if 0 <= frame_id < video_frame_count]

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample["sequence"] = str(self.index[index[0] if isinstance(index, tuple) else index][0])
        return sample

    def load_poses(self, sequence):
        cache = self.scene_cache.setdefault(sequence, {})
        if "poses" not in cache:
            with (sequence / "poses.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            poses = {}
            for row in rows:
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :3] = Rotation.from_quat(
                    [float(row[k]) for k in ("qx", "qy", "qz", "qw")]
                ).as_matrix().astype(np.float32)
                pose[:3, 3] = [float(row[k]) for k in ("x", "y", "z")]
                quaternion = np.array([float(row[k]) for k in ("qw", "qx", "qy", "qz")], np.float32)
                poses[int(row["frame_id"])] = (pose, quaternion)
            cache["poses"] = poses
        return cache["poses"]

    def load_depths(self, sequence, frame_id):
        path = sequence / "depth" / f"depth_{frame_id:04d}.png"
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Depth requested but frame is missing: {path}")
        raw = raw.astype(np.float32)
        sidecar = json.loads(path.with_suffix(".json").read_text())
        d_min = float(sidecar.get("depth_min_m", 0.0))
        ray = d_min + raw * ((float(sidecar["depth_max_m"]) - d_min) / 65535.0)
        mask = (raw > 0) & np.isfinite(ray)
        ray[~mask] = 0
        out_h, out_w = self.image_size
        ray = cv2.resize(ray, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(mask.astype(np.uint8), (out_w, out_h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        return torch.from_numpy(ray.copy()), torch.from_numpy(mask)

    def load_images(self, sequence, frame_ids):
        if sequence not in self._captures:
            self._captures[sequence] = [cv2.VideoCapture(str(sequence / "video.mp4")), None]
        height, width = self.image_size
        images = []
        for frame_id in frame_ids:
            capture, last_frame_id = self._captures[sequence]
            if last_frame_id != frame_id:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            self._captures[sequence][1] = frame_id + 1 if ok else None
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            image = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy())
            image = image.permute(2, 0, 1).float() / 255
            images.append(self.transform(image) if self.transform is not None else image)
        return torch.stack(images)

    def load_requested_fields(self, sequence, frame_ids):
        if self.output == "rgb":
            return {}
        poses = self.load_poses(sequence)
        pose_mats, quaternions = [], []
        for frame_id in frame_ids:
            pose, quaternion = poses[frame_id]
            pose_mats.append(torch.from_numpy(pose.copy()))
            quaternions.append(torch.from_numpy(quaternion.copy()))
        pose_mats = torch.stack(pose_mats)
        if self.output == "training":
            out_h, out_w = self.image_size
            K = self.scaled_intrinsics(sequence)
            depth_info = json.loads((sequence / "depth" / "metadata.json").read_text())
            depths = []
            for frame_id in frame_ids:
                raw = cv2.imread(str(sequence / "depth" / f"depth_{frame_id:06d}.png"),
                                 cv2.IMREAD_UNCHANGED)
                depth = raw.astype(np.float32) * float(depth_info["scale_m_per_unit"])
                depth[raw == 0] = 0
                depth = cv2.resize(depth, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                depths.append(torch.from_numpy(depth.copy()))
            depths = torch.stack(depths)
            crop_box, crop_metrics = self.satellite_gt_crop_box(
                sequence, pose_mats, depths, K, return_metrics=True)
            dop = self.load_dop(sequence)
            return {
                "poses": torch.linalg.inv(pose_mats[:1]) @ pose_mats,
                "absolute_poses": pose_mats,
                "depth": depths,
                "K": K.expand(len(frame_ids), -1, -1).clone(),
                "satellite_crop_box": crop_box,
                "satellite_crop_metrics": crop_metrics,
                "satellite_dop_path": dop["dop_path"],
                "satellite_dop_year": dop["dop_year"],
                "satellite_dop_bounds": dop["dop_bounds"],
                "satellite_dop_size_hw": dop["dop_size_hw"],
            }

        values = {
            "pose_c2w": pose_mats,
            "position_xyz": pose_mats[:, :3, 3],
            "quaternion_wxyz": torch.stack(quaternions),
        }
        if self.output == "pose":
            if self.mode == "frame":
                values = {key: value[0] for key, value in values.items()}
            return values

        ray_depths, masks = zip(*(self.load_depths(sequence, frame_id) for frame_id in frame_ids))
        ray_depths, masks = torch.stack(ray_depths), torch.stack(masks)
        K = self.scaled_intrinsics(sequence)

        h, w = self.image_size
        yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                                torch.arange(w, dtype=torch.float32), indexing="ij")
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=0).reshape(3, -1)
        rays = torch.linalg.inv(K) @ pixels
        ray_norm = torch.linalg.vector_norm(rays, dim=0).reshape(h, w)
        z_depths, local_points = [], []
        for ray, mask in zip(ray_depths, masks):
            z = ray / ray_norm
            z[~mask] = 0
            z_depths.append(z)
            local_points.append((rays * z.reshape(1, -1)).T.reshape(h, w, 3))
        z_depths = torch.stack(z_depths)
        local_points = torch.stack(local_points)

        relative_poses = torch.linalg.inv(pose_mats[0]).unsqueeze(0) @ pose_mats
        global_points = torch.stack([
            points @ pose[:3, :3].T + pose[:3, 3]
            for points, pose in zip(local_points, relative_poses)
        ])
        norm_factor = torch.linalg.vector_norm(global_points[masks], dim=-1).mean()
        if not torch.isfinite(norm_factor) or norm_factor <= 0:
            raise ValueError(f"No valid depth points for geometry sample: {sequence}")
        local_points /= norm_factor
        global_points /= norm_factor
        relative_poses[:, :3, 3] /= norm_factor

        dop = self.load_dop(sequence)
        xmin, ymin, xmax, ymax = dop["dop_bounds"].tolist()
        dop_h, dop_w = dop["dop_size_hw"].tolist()
        sx, sy = (dop_w - 1) / (xmax - xmin), (dop_h - 1) / (ymax - ymin)
        world_to_dop = torch.tensor([[sx, 0, -xmin * sx],
                                     [0, -sy, ymax * sy], [0, 0, 1]], dtype=torch.float32)
        values.update(
            depth_ray_m=ray_depths,
            depth_z_m=z_depths,
            K=K.expand(len(frame_ids), -1, -1).clone(),
            valid_mask=masks,
            local_points=local_points,
            global_points=global_points,
            poses=relative_poses,
            gt_norm_factor=norm_factor,
            dop_size_hw=dop["dop_size_hw"],
            world_to_dop=world_to_dop,
        )
        if self.mode == "frame":
            values = {
                key: value if key in ("gt_norm_factor", "dop_size_hw", "world_to_dop") else value[0]
                for key, value in values.items()
            }
        return values

    def satellite_gt_crop_box(self, sequence, poses, depths, intrinsics,
                              return_metrics=False):
        """Bound GT visible 3D points on the original DOP pixel grid."""
        dop = self.load_dop(sequence)
        xmin, ymin, xmax, ymax = dop["dop_bounds"].tolist()
        height, width = dop["dop_size_hw"].tolist()
        step = 8
        yy, xx = torch.meshgrid(
            torch.arange(0, depths.shape[-2], step, dtype=torch.float32),
            torch.arange(0, depths.shape[-1], step, dtype=torch.float32), indexing="ij")
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1).reshape(-1, 3)
        rays = pixels @ torch.linalg.inv(intrinsics).T
        visible = []
        for pose, depth in zip(poses, depths):
            sampled = depth[::step, ::step].reshape(-1)
            valid = torch.isfinite(sampled) & (sampled > 0)
            if valid.any():
                local = rays[valid] * sampled[valid, None]
                visible.append(local @ pose[:3, :3].T + pose[:3, 3])
        depth_sample_count = sum(points.shape[0] for points in visible)
        if visible:
            xy = torch.cat(visible)[:, :2]
        else:
            xy = poses[:, :2, 3]
        pixel_x = (xy[:, 0] - xmin) * ((width - 1) / (xmax - xmin))
        pixel_y = (ymax - xy[:, 1]) * ((height - 1) / (ymax - ymin))
        coords = torch.stack((pixel_x, pixel_y), dim=-1)
        camera_xy = poses[:, :2, 3]
        camera_coords = torch.stack(((camera_xy[:, 0] - xmin) * ((width - 1) / (xmax - xmin)),
                                     (ymax - camera_xy[:, 1]) * ((height - 1) / (ymax - ymin))), dim=-1)
        camera_low, camera_high = camera_coords.amin(0), camera_coords.amax(0)
        low = torch.quantile(coords, .02, dim=0)
        high = torch.quantile(coords, .98, dim=0)
        coverage_low = torch.minimum(low, camera_low)
        coverage_high = torch.maximum(high, camera_high)
        center = ((coverage_low + coverage_high) / 2).tolist()
        span = ((coverage_high - coverage_low) * 1.2).tolist()
        max_side = max(14, self.satellite_crop_max_side // 14 * 14)
        sizes = [min(full // 14 * 14, max(min(518, max_side),
                                        min(max_side, int(extent + 13) // 14 * 14)))
                 for full, extent in zip((width, height), span)]
        if self.satellite_crop_jitter_patches:
            extra = torch.randint(self.satellite_crop_jitter_patches + 1, (2,)).tolist()
            sizes = [min(full // 14 * 14, max_side, size + 14 * patches)
                     for size, patches, full in zip(sizes, extra, (width, height))]
        origins = []
        for middle, size, full in zip(center, sizes, (width, height)):
            origin = round((middle - size / 2) / 14) * 14
            origins.append(max(0, min(origin, full - size)))
        if self.satellite_crop_jitter_patches:
            offsets = torch.randint(-self.satellite_crop_jitter_patches,
                                    self.satellite_crop_jitter_patches + 1, (2,)).tolist()
            for i, (offset, size, full) in enumerate(zip(offsets, sizes, (width, height))):
                # Keep the 2–98% projected footprint within the crop when feasible.
                minimum = max(0, math.ceil(float(high[i]) - size + 1))
                maximum = min(full - size, math.floor(float(low[i])))
                shifted = origins[i] + offset * 14
                if minimum <= maximum:
                    shifted = max(minimum, min(shifted, maximum))
                origins[i] = max(0, min(shifted, full - size))
        for i, (size, full) in enumerate(zip(sizes, (width, height))):
            minimum = max(0, math.ceil(float(camera_high[i]) - size + 1))
            maximum = min(full - size, math.floor(float(camera_low[i])))
            if minimum <= maximum:
                origins[i] = max(minimum, min(origins[i], maximum))
            else:
                middle = float((camera_low[i] + camera_high[i]) / 2)
                origins[i] = max(0, min(round((middle - size / 2) / 14) * 14, full - size))
        left, top = origins
        crop_box = torch.tensor((left, top, left + sizes[0], top + sizes[1]),
                                dtype=torch.long)
        if not return_metrics:
            return crop_box
        inside = ((coords[:, 0] >= crop_box[0]) & (coords[:, 0] < crop_box[2]) &
                  (coords[:, 1] >= crop_box[1]) & (coords[:, 1] < crop_box[3]))
        camera_inside = ((camera_coords[:, 0] >= crop_box[0]) & (camera_coords[:, 0] < crop_box[2]) &
                         (camera_coords[:, 1] >= crop_box[1]) & (camera_coords[:, 1] < crop_box[3]))
        crop_size = torch.tensor(sizes, dtype=torch.float32)
        metrics = {
            "gt_coverage_box_xyxy": torch.stack((low[0], low[1], high[0], high[1])),
            "gt_coverage_size_wh": high - low,
            "crop_size_wh": torch.tensor(sizes, dtype=torch.long),
            "coverage_to_crop_ratio_xy": (high - low) / crop_size,
            "crop_to_dop_ratio_xy": crop_size / torch.tensor((width, height)),
            "crop_to_dop_area_ratio": crop_size.prod() / (width * height),
            "gt_visible_fraction_inside_crop": inside.float().mean(),
            "gt_camera_fraction_inside_crop": camera_inside.float().mean(),
            "gt_depth_sample_count": torch.tensor(depth_sample_count),
        }
        return crop_box, metrics

    def load_dop(self, sequence):
        cache = self.scene_cache.setdefault(sequence, {})
        if "dop" not in cache:
            meta = json.loads((sequence / "meta.json").read_text())
            dops = meta["dops"]
            dop_key = (f"dop_{self.dop_year}" if self.dop_year is not None
                       else sorted(dops)[-1])
            dop = dops[dop_key]
            path = sequence / dop["file"]
            with rasterio.open(path) as image:
                size = torch.tensor([image.height, image.width], dtype=torch.long)
            cache["dop"] = {
                "dop_path": str(path),
                "dop_year": dop_key.removeprefix("dop_"),
                "dop_bounds": torch.tensor(dop["bounds"], dtype=torch.float64),
                "dop_size_hw": size,
            }
        return cache["dop"]

    def load_intrinsics(self, sequence):
        cache = self.scene_cache.setdefault(sequence, {})
        if "intrinsics" not in cache:
            intr = json.loads((sequence / "intrinsics.json").read_text())
            cache["intrinsics"] = (
                int(intr["height"]), int(intr["width"]),
                torch.tensor([[intr["fx"], 0, intr["cx"]],
                              [0, intr["fy"], intr["cy"]], [0, 0, 1]], dtype=torch.float32),
            )
        return cache["intrinsics"]

    def scaled_intrinsics(self, sequence):
        native_h, native_w, raw_K = self.load_intrinsics(sequence)
        out_h, out_w = self.image_size
        sx, sy = out_w / native_w, out_h / native_h
        K = raw_K.clone()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + .5) * sx - .5
        K[1, 2] = (K[1, 2] + .5) * sy - .5
        return K

    def get_scene_metadata(self, scene):
        info = super().get_scene_metadata(scene)
        sequence = Path(info["path"])
        info.update(self.load_dop(sequence))
        return info
