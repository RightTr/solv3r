"""Offline Terra3R global alignment for a fixed set of UAV images."""
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataclasses import dataclass

import torch

from terra3r.network.cameras import canonicalize_geometry
from eval.alignment import global_alignment


@dataclass
class TerraOfflineState:
    canonical_origin: torch.Tensor
    canonical_scale: torch.Tensor
    global_phi: torch.Tensor
    satellite_gsd: torch.Tensor
    satellite_origin_xy: torch.Tensor
    satellite_hw: tuple


class TerraOfflineAlignment:
    """Solve all frames together using one fixed satellite crop and alignment."""

    def __init__(self, model, satellite_image, satellite_gsd, satellite_origin_xy=(0., 0.), calls=16, canonical_options=None):
        self.model = model
        self.satellite_image = satellite_image
        self.satellite_gsd = torch.as_tensor(satellite_gsd, device=satellite_image.device, dtype=torch.float32).expand(2)
        self.satellite_origin_xy = torch.as_tensor(satellite_origin_xy, device=satellite_image.device, dtype=torch.float64)
        self.calls = calls
        self.canonical_options = canonical_options or {}
        self.state = None

    @torch.inference_mode()
    def predict(self, images):
        """Return decoded geometry and its projection onto the satellite crop."""
        model = self.model
        _, _, height, width = images.shape
        features = model.encode_images(images)
        x0 = torch.cat((model.view_tokens(len(images)), features), dim=1).float()
        pos = model.rope_positions(len(images), height, width, images.device)
        satellite = model.encode_satellite(self.satellite_image[None])
        _, output = model.solve(x0, pos, satellite, (height, width), calls=self.calls)
        geo = output['geo_state']
        canonical = canonicalize_geometry(output['world_points'], output['pose_enc'], **self.canonical_options)
        self.state = TerraOfflineState(canonical['origin'], canonical['scale'], geo['phi'], self.satellite_gsd,
                                       self.satellite_origin_xy, tuple(self.satellite_image.shape[-2:]))
        return global_alignment(output, canonical['origin'], canonical['scale'], geo['phi'], self.satellite_gsd, self.satellite_origin_xy)
