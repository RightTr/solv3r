"""Frozen satellite features and fixed-grid satellite token layout."""
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
import torch.nn.functional as F

from .dinov2 import DinoV2Encoder


def _grid(h, w, side):
    return ceil(h / side), ceil(w / side)


class TileMemory:
    """Cache DINO features across flights and hidden states within one flight."""
    def __init__(self, device='cpu', directory=None, history=True):
        self.device, self.directory, self.history = device, directory, history
        self.features, self.hidden = {}, {}
        self.view = None
        self.encoded_last = 0
        if directory:
            directory.mkdir(parents=True, exist_ok=True)

    def gather(self, ids, slots, encode, device):
        self.encoded_last = 0
        for key, slot in zip(ids, slots, strict=True):
            if key in self.features:
                continue
            path = self.directory and self.directory / f'{key[0]}_{key[1]}.pt'
            if path and path.is_file():
                self.features[key] = torch.load(path, map_location=self.device, weights_only=True)
                continue
            self.features[key] = encode(slot).to(self.device, copy=True)
            self.encoded_last += 1
            if path:
                with NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                    torch.save(self.features[key], tmp)
                Path(tmp.name).replace(path)
        return torch.stack([self.features[key] for key in ids]).to(device)


class SatelliteEnc(nn.Module):
    def __init__(self, patch_size=14, embed_dim=768, num_register_tokens=4, tile_size=252):
        super().__init__()
        self.patch_size, self.tile_size = patch_size, tile_size
        self.side = tile_size // patch_size
        self.tile_length = self.side ** 2
        self.backbone = DinoV2Encoder(patch_size=patch_size, embed_dim=embed_dim,
                                      num_register_tokens=num_register_tokens)
        self.backbone.requires_grad_(False)
        self.output_projection = nn.Linear(embed_dim, embed_dim)
        nn.init.eye_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.view_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.history_proj = nn.Linear(embed_dim, embed_dim)
        nn.init.zeros_(self.history_proj.weight)
        nn.init.zeros_(self.history_proj.bias)
        self.register_buffer("_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    @torch.no_grad()
    def features(self, images, ids, slots, memory, context=None):
        def encode(rgb, origins=None):
            return self.backbone((rgb - self._mean) / self._std, origins=origins)

        n = self.tile_size
        h, w = images.shape[-2:]
        if context is None:
            # Standalone rasters have no imagery beyond their outer edges.
            context = F.pad(images[0], (n, n + (-w % n), n, n + (-h % n)))
        windows = context.unfold(1, 3*n, n).unfold(2, 3*n, n).permute(1, 2, 0, 3, 4)
        side = self.side

        cols = windows.size(1)
        indices = torch.as_tensor(slots, device=context.device)
        rc = torch.stack((indices // cols, indices % cols), -1)
        tile_rc = torch.as_tensor(ids, device=context.device) if len(ids) else rc
        origins = (tile_rc - 1) * n  # Top-left pixel of each 3×3 window in the fixed grid.

        def centres(i):
            r, c = rc[i].unbind(-1)
            grid = encode(windows[r, c], origins[i]).unflatten(1, (3*side, 3*side))
            return grid[:, side:2*side, side:2*side].flatten(1, 2).contiguous()

        if memory is not None:
            return memory.gather(ids, range(len(ids)), lambda i: centres(slice(i, i+1))[0], images.device)
        return torch.cat([centres(slice(i, i+2)) for i in range(0, len(slots), 2)])

    def forward(self, images, features=None, *, ids=(), slots=None, memory=None, context=None):
        h, w = images.shape[-2:]
        if slots is None:
            rows, cols = _grid(h, w, self.tile_size)
            slots = range(rows * cols)
        if features is None:
            features = self.features(images, ids, slots, memory, context)
        static = self.output_projection(features)
        return dict(features=static, anchor_features=features.flatten(0, 1), grid_size=(h // self.patch_size, w // self.patch_size),
                    ids=ids, memory=memory, slots=list(slots))

    def tile_tokens(self, encoded, position_getter):
        features, side = encoded['features'], self.side
        rows, cols = _grid(*encoded['grid_size'], side)
        tokens = torch.cat((self.view_token, features.flatten(0, 1)[None]), 1)
        # One view at (0, 0), followed by spatial patches in mosaic coordinates.
        origins = position_getter(1, rows, cols, features.device)[0, encoded['slots'], None] * side
        local = position_getter(1, side, side, features.device) + 1
        patches = (origins + local).flatten(0, 1)[None]
        return tokens, torch.cat((patches.new_zeros(1, 1, 2), patches), 1)

    def prior_pe(self, encoded, prior):
        """Encode position and the directed local axis in the same grid as DINO."""
        p, n = self.patch_size, self.tile_size
        centre = prior[6:8].flip(0)
        if len(encoded['ids']):
            cols = ceil(encoded['grid_size'][1] / self.side)
            offset = centre.new_tensor(encoded['ids'][0]) - centre.new_tensor(divmod(encoded['slots'][0], cols))
            centre = centre + offset * n
        # A centred difference samples the PE along the prior yaw in image axes.
        step = prior[3:5].flip(0) * p
        points = torch.stack((centre, centre + step, centre - step))
        location, plus, minus = self.backbone.absolute_pe(points - (p - 1) / 2, p).unbind(0)
        return (location + (plus - minus) / 2)[None]

    def tile_mask(self, encoded, mask):
        h, w = encoded['grid_size']
        s = self.side
        if mask is None:
            mask = torch.ones(h * w, dtype=torch.bool, device=encoded['features'].device)
        valid = F.pad(mask.bool().reshape(h, w), (0, -w % s, 0, -h % s))
        patches = valid.unfold(0, s, s).unfold(1, s, s).reshape(-1, s * s)[encoded['slots']]
        return torch.cat((patches.new_ones(1), patches.flatten()))[None]

    def token_indices(self, tiles, device):
        """Include the shared view exactly once, even for non-contiguous tiles."""
        starts = torch.as_tensor(tiles, device=device, dtype=torch.long) * self.tile_length + 1
        patches = starts[:, None] + torch.arange(self.tile_length, device=device)
        return torch.cat((starts.new_zeros(1), patches.flatten()))

    def with_history(self, current, history):
        if hasattr(self, 'history_fusion'):  # Legacy inference checkpoints only.
            return self.history_fusion(torch.cat((current, history), dim=-1)).to(current)
        return current + self.history_proj(history).to(current)

    def restore(self, encoded, base):
        """Inject history once, leaving the solver's static features intact."""
        memory, ids = encoded['memory'], encoded['ids']
        if memory is None or memory.view is None:
            return base
        hits = [i for i, key in enumerate(ids) if key in memory.hidden]
        indices = self.token_indices(hits, base.device)
        history = torch.cat([memory.view] + [memory.hidden[ids[i]] for i in hits])[None].to(base)
        result = base.clone()
        result[:, indices] = self.with_history(base[:, indices], history)
        return result

    def remember(self, encoded, state, mask):
        memory = encoded['memory']
        if memory is None or not memory.history:
            return
        valid = mask[0, 1:].view(-1, self.tile_length).any(1).tolist()
        state = state[0].detach().to(memory.device)
        memory.view = state[:1].clone()
        tiles = state[1:].unflatten(0, (-1, self.tile_length))
        memory.hidden.update({key: tile.clone() for key, tile, keep in zip(encoded['ids'], tiles, valid) if keep})
