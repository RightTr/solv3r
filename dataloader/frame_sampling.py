"""Training-only mixtures of temporal and depth-verified covisible frames."""
from bisect import bisect_left
from collections import OrderedDict
import json

import cv2
import numpy as np
import torch


def overlap(source, target, tolerance=.05):
    """Fraction of source surface points visible at consistent target Z-depth."""
    points, _, _, _ = source
    _, depth, intrinsics, pose = target
    if not len(points):
        return 0.
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    projected = local @ intrinsics.T
    uv = (projected[:, :2] / projected[:, 2:].clamp_min(1e-6)).round().long()
    height, width = depth.shape
    inside = ((local[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
              & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    uv = uv[inside]
    observed = depth[uv[:, 1], uv[:, 0]]
    consistent = (observed > 0) & ((local[inside, 2] - observed).abs() <= tolerance * observed)
    return consistent.sum().item() / len(points)


class MixedFrameSampler:
    def __init__(self, dataset, weights=(.4, .4, .2), stride_range=(2, 8),
                 min_overlap=.1, min_gap=16, candidates=12):
        self.dataset = dataset
        self.weights = torch.tensor(weights, dtype=torch.float32)
        self.stride_range = stride_range
        self.min_overlap = min_overlap
        self.min_gap = min_gap
        self.candidates = candidates
        self.geometry = OrderedDict()
        self.sequences = {}

    def _sequence(self, sequence):
        if sequence not in self.sequences:
            ids = self.dataset.sequence_frame_ids[sequence]
            poses = self.dataset.load_poses(sequence)
            centers = torch.from_numpy(np.stack([poses[i][0][:3, 3] for i in ids]))
            intrinsics = self.dataset.scaled_intrinsics(sequence).clone()
            height, width = self.dataset.image_size
            intrinsics[0] *= 32 / width
            intrinsics[1] *= 18 / height
            intrinsics[0, 2] += .5 * (32 / width - 1)
            intrinsics[1, 2] += .5 * (18 / height - 1)
            metadata = json.loads((sequence / 'depth' / 'metadata.json').read_text())
            self.sequences[sequence] = (centers, intrinsics, float(metadata['scale_m_per_unit']))
        return self.sequences[sequence]

    def _geometry(self, sequence, frame):
        key = (sequence, frame)
        if key not in self.geometry:
            centers, intrinsics, scale = self._sequence(sequence)
            raw = cv2.imread(str(sequence / 'depth' / f'depth_{frame:06d}.png'), cv2.IMREAD_UNCHANGED)
            depth = torch.from_numpy(cv2.resize(raw, (32, 18), interpolation=cv2.INTER_NEAREST_EXACT).astype(np.float32)) * scale
            yy, xx = torch.meshgrid(torch.arange(18), torch.arange(32), indexing='ij')
            pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1).float()
            local = (pixels @ torch.linalg.inv(intrinsics).T) * depth[..., None]
            pose = torch.from_numpy(self.dataset.load_poses(sequence)[frame][0]).clone()
            # A sequence-local origin preserves precision with large map coordinates.
            pose[:3, 3] -= centers[0]
            pose = pose.float()
            points = local[torch.isfinite(depth) & (depth > 0)] @ pose[:3, :3].T + pose[:3, 3]
            self.geometry[key] = (points, depth, intrinsics, pose)
            if len(self.geometry) > 128:
                self.geometry.popitem(last=False)
        self.geometry.move_to_end(key)
        return self.geometry[key]

    def _temporal(self, ids, start, count, step):
        # Keep the anchor first, including near the end of a sequence.
        forward = list(range(start + step, len(ids), step))
        backward = list(range(start - step, -1, -step))
        positions = (forward + backward)[:count - 1]
        if len(positions) < count - 1:
            positions += [i for i in range(len(ids)) if i != start and i not in positions][:count - 1 - len(positions)]
        return [ids[start]] + [ids[i] for i in positions]

    @staticmethod
    def _result(frames, requested, overlaps=()):
        actual = requested
        if requested == 'covisible':
            actual = ('covisible' if len(overlaps) >= min(2, len(frames) - 1)
                      else 'mixed' if overlaps else 'interval')
        return frames, {'requested_mode': requested, 'actual_mode': actual,
                        'num_covisible_frames': len(overlaps),
                        'mean_overlap': sum(overlaps) / len(overlaps) if overlaps else 0.,
                        'temporal_span': max(frames) - min(frames)}

    def __call__(self, sequence, anchor, count):
        ids = self.dataset.sequence_frame_ids[sequence]
        start = bisect_left(ids, anchor)
        mode = torch.multinomial(self.weights, 1).item()
        if mode == 0:
            return self._result(self._temporal(ids, start, count, 1), 'consecutive')
        step = torch.randint(self.stride_range[0], self.stride_range[1] + 1, ()).item()
        temporal = self._temporal(ids, start, count, step)
        if mode == 1:
            return self._result(temporal, 'interval')
        centers, _, _ = self._sequence(sequence)
        distance = (centers - centers[start]).square().sum(-1)
        distant = (torch.tensor(ids) - anchor).abs() >= max(self.min_gap, (count - 1) * self.stride_range[1])
        candidates = distant.nonzero().flatten()
        pool_size = min(len(candidates), 4 * self.candidates)
        pool = candidates[distance[candidates].topk(pool_size, largest=False).indices]
        pool = pool[torch.randperm(len(pool))[:self.candidates]]
        reference = self._geometry(sequence, anchor)
        selected = [anchor]
        overlaps = []
        for index in pool.tolist():
            frame = ids[index]
            geometry = self._geometry(sequence, frame)
            score = min(overlap(reference, geometry), overlap(geometry, reference))
            if score >= self.min_overlap:
                selected.append(frame)
                overlaps.append(score)
            if len(selected) == count:
                break
        selected += [frame for frame in temporal if frame not in selected][:count - len(selected)]
        return self._result(selected, 'covisible', overlaps)
