"""Deterministic wrong-DOP images for validation."""

from torch.utils.data import Subset


class WrongSatellite:
    def __init__(self, dataset):
        self.dataset = dataset
        base = dataset.dataset if isinstance(dataset, Subset) else dataset
        indices = dataset.indices if isinstance(dataset, Subset) else range(len(dataset))
        windows = base.dataset
        self.candidates = []
        seen = set()
        for subset_index, index in enumerate(indices):
            sequence = windows.index[index][0]
            path = windows.load_dop(sequence)['dop_path']
            if path not in seen:
                seen.add(path)
                self.candidates.append((path, subset_index))
                if len(self.candidates) == 2:
                    break
        self.images = {}

    def image(self, dop_path):
        for path, index in self.candidates:
            if path != dop_path:
                if path not in self.images:
                    self.images[path] = self.dataset[index]['satellite']
                return self.images[path]
        return None
