"""Select a deterministic satellite crop from another DOP for validation."""
from torch.utils.data import Subset


class WrongSatellite:
    def __init__(self, dataset):
        base = dataset.dataset if isinstance(dataset, Subset) else dataset
        self.dataset = base
        windows = base.dataset
        self.candidates = []
        seen = set()
        for index in range(len(base)):
            sequence = windows.index[index][0]
            path = windows.load_dop(sequence)['dop_path']
            if path not in seen:
                seen.add(path)
                self.candidates.append((path, index))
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
