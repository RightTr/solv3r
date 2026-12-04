"""On-disk cache for frozen teacher and encoder outputs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch


class TeacherCache:
    def __init__(self, directory, checkpoint, precision):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with open(checkpoint, 'rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        root = Path(__file__).resolve().parent.parent
        for source in sorted((root / 'solv3r').rglob('*.py')):
            digest.update(source.read_bytes())
        for name in ('dataloader/base.py', 'dataloader/movingdrone.py', 'dataloader/dataset.py'):
            digest.update((root / name).read_bytes())
        self.version = f'cache-v4:32:{torch.__version__}:{precision}:{digest.hexdigest()}'

    def key(self, sample, kind='uav'):
        sequence = Path(sample['sequence'])
        source = sequence / 'video.mp4' if kind == 'uav' else Path(sample['satellite_dop_path'])
        stat = source.stat()
        metadata = {'kind': kind, 'path': str(source.resolve()), 'size': stat.st_size,
                    'mtime_ns': stat.st_mtime_ns, 'version': self.version}
        if kind == 'uav':
            metadata.update(frames=sample['frame_ids'].tolist(), shape=list(sample['rgb'].shape))
        else:
            metadata.update(crop=sample['satellite_crop_box'].tolist(), shape=list(sample['satellite'].shape))
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        return self.directory / f'{kind}-{key}.pt'

    def get(self, path, device):
        if path.exists():
            return {k: v.to(device, non_blocking=True) for k, v in
                    torch.load(path, map_location='cpu', weights_only=True).items()}
        return None

    def put(self, path, output):
        self._save(path, {k: output[k].detach().cpu() for k in ('depth', 'rays', 'pose_enc')})

    def _save(self, path, data):
        with tempfile.NamedTemporaryFile(dir=self.directory, suffix='.tmp', delete=False) as handle:
            temporary = handle.name
        try:
            torch.save(data, temporary)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)



class FeatureCache(TeacherCache):
    def bind(self, model):
        digest = hashlib.sha256(self.version.encode())
        for name, tensor in model.state_dict().items():
            if name.startswith(('encoder.', 'satellite_encoder.backbone.')):
                digest.update(name.encode())
                digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
        for name in ('terra3r/network/dinov2.py', 'terra3r/network/layers.py',
                     'terra3r/network/network.py', 'terra3r/network/satellite_enc.py'):
            digest.update((Path(__file__).resolve().parent.parent / name).read_bytes())
        self.version = digest.hexdigest()

    def get(self, path, device):
        if path.exists():
            return torch.load(path, map_location='cpu', weights_only=True).to(device, non_blocking=True)
        return None

    def put(self, path, output):
        self._save(path, output.detach().cpu())
