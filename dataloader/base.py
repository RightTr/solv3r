"""Shared video indexing and decoding for sequence datasets."""

from itertools import groupby
from pathlib import Path
from random import Random

import cv2
import torch
from torch.utils.data import Dataset


class BaseSequenceDataset(Dataset):
    def __init__(self, sequence_paths, mode="window", window_size=8, stride=4,
                 frame_step=1, image_size=(280, 504), frame_range=None, transform=None):
        self.mode = mode
        self.image_size = tuple(image_size)
        self.transform = transform
        self._captures = {}
        self.sequence_fps = {}
        self.frame_runs = {}
        self.index = []
        self.indices_by_scene = {}

        for sequence in sequence_paths:
            sequence = Path(sequence)
            scene = sequence.parent.name
            video_path = sequence / "video.mp4"
            capture = cv2.VideoCapture(str(video_path))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            self.sequence_fps[sequence] = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            ids = self._index_frame_ids(sequence, frame_count)
            if frame_range is not None:
                start, stop = frame_range
                ids = [frame_id for frame_id in ids if start <= frame_id < stop]
            if not ids:
                continue
            # Contiguous intervals keep sampled images and pose labels on the same timeline.
            runs = self.frame_runs[sequence] = []
            for _, group in groupby(enumerate(ids), lambda p: p[1] - p[0]):
                run = list(group)
                runs.append((run[0][1], len(run)))
            entries = self._make_entries(sequence, ids, mode, window_size, stride, frame_step)
            self.indices_by_scene.setdefault(scene, []).extend(
                range(len(self.index), len(self.index) + len(entries))
            )
            self.index.extend(entries)

    @staticmethod
    def _make_entries(sequence, frame_ids, mode, window_size, stride, frame_step):
        if mode == "frame":
            return [(sequence, (frame_id,)) for frame_id in frame_ids]
        available = set(frame_ids)
        windows = (tuple(range(start, start + window_size * frame_step, frame_step))
                   for start in frame_ids[::stride])
        return [(sequence, ids) for ids in windows if available.issuperset(ids)]

    def __len__(self):
        return len(self.index)

    def get_scene_metadata(self, scene):
        sequence, _ = self.index[self.indices_by_scene[scene][0]]
        return {"name": scene, "path": str(sequence), "variant": sequence.name}

    def training_frames(self, sequence, count, seed, max_step, first=None):
        """Draw a uniform feasible step, then a uniform start over valid runs."""
        rng = Random(f'frames:{seed}')
        runs = self.frame_runs[sequence]
        if first is not None:
            # A balanced request already selected the first frame. Randomize
            # the stride without moving that frame or crossing a sequence gap.
            end = next(start + n for start, n in runs if start <= first < start + n)
            limit = min(max_step, (end - first - 1) // (count - 1))
            step = rng.randint(1, limit)
            return range(first, first + count * step, step)
        limit = (max(length for _, length in runs) - 1) // (count - 1)
        step = rng.randint(1, min(max_step, limit))
        span = (count - 1) * step
        choices = [max(0, length - span) for _, length in runs]
        start, length = rng.choices(runs, weights=choices)[0]
        first = start + rng.randrange(length - span)
        return range(first, first + span + 1, step)

    def __getitem__(self, index):
        index, count, *sampling = index if isinstance(index, tuple) else (index, None)
        sequence, ids = self.index[index]
        frame_ids = self.training_frames(sequence, count, *sampling) if sampling else ids[:count]
        fps = self.sequence_fps[sequence]

        sample = {
            "frame_ids": torch.tensor(frame_ids, dtype=torch.long),
            "timestamps": torch.tensor([frame_id / fps for frame_id in frame_ids], dtype=torch.float64),
            "sequence": str(sequence),
            "scene": sequence.parent.name,
            "variant": sequence.name,
        }
        # One crop for the whole clip, before Stage 2 splits it into overlapping windows.
        crop = self.training_crop(sampling[0]) if sampling else None
        sample["rgb"] = self.load_images(sequence, frame_ids, crop=crop)
        sample.update(self.load_requested_fields(sequence, frame_ids, crop=crop))

        if self.mode == "frame":
            for field in ("rgb", "frame_ids", "timestamps"):
                sample[field] = sample[field][0]
        return sample

    def close(self):
        for capture, _ in self._captures.values():
            capture.release()
        self._captures.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_captures"] = {}
        return state
