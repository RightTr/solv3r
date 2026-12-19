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
    def __init__(self, patch_size=14, embed_dim=768, num_register_tokens=4, tile_size=0):
        super().__init__()
        self.patch_size, self.tile_size = patch_size, tile_size
        self.side = tile_size // patch_size
        self.tile_length = self.side ** 2 + 1
        self.backbone = DinoV2Encoder(patch_size=patch_size, embed_dim=embed_dim,
                                      num_register_tokens=num_register_tokens)
        self.backbone.requires_grad_(False)
        self.output_projection = nn.Linear(embed_dim, embed_dim)
        nn.init.eye_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.view_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if tile_size:
            self.history_proj = nn.Linear(embed_dim, embed_dim)
            nn.init.zeros_(self.history_proj.weight)
            nn.init.zeros_(self.history_proj.bias)
        self.register_buffer("_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    @torch.no_grad()
    def features(self, images, ids, slots, memory):
        def encode(rgb):
            return self.backbone((rgb - self._mean) / self._std)

        n = self.tile_size
        if not n:
            return encode(images)
        h, w = images.shape[-2:]
        image = images[0]
        if h % n or w % n:
            image = F.pad(image, (0, -w % n, 0, -h % n))
        tiles = image.unfold(1, n, n).unfold(2, n, n)

        def encode_tile(slot):
            row, col = divmod(slot, tiles.size(2))
            return encode(tiles[:, row, col].unsqueeze(0))[0]

        if memory is None:
            return torch.stack([encode_tile(slot) for slot in slots])
        return memory.gather(ids, slots, encode_tile, images.device)

    def forward(self, images, features=None, *, ids=(), slots=None, memory=None):
        h, w = images.shape[-2:]
        if self.side and slots is None:
            rows, cols = _grid(h, w, self.tile_size)
            slots = range(rows * cols)
        if features is None:
            features = self.features(images, ids, slots, memory)
        static = self.output_projection(features if self.side else features[0])
        return dict(features=static, grid_size=(h // self.patch_size, w // self.patch_size),
                    ids=ids, memory=memory, slots=list(slots) if self.side else None)

    def tile_tokens(self, encoded, position_getter):
        features, side = encoded['features'], self.side
        rows, cols = _grid(*encoded['grid_size'], side)
        tokens = torch.cat((self.view_token.expand(len(features), -1, -1), features), 1)
        # Tile views sit at their origins. Patches share the mosaic coordinate system.
        origins = position_getter(1, rows, cols, features.device)[0, encoded['slots'], None] * side
        local = position_getter(1, side, side, features.device) + 1
        positions = torch.cat((origins, origins + local), 1)
        return tokens.flatten(0, 1)[None], positions.flatten(0, 1)[None]

    def tile_mask(self, encoded, mask):
        h, w = encoded['grid_size']
        s = self.side
        if mask is None:
            mask = torch.ones(h * w, dtype=torch.bool, device=encoded['features'].device)
        valid = F.pad(mask.bool().reshape(h, w), (0, -w % s, 0, -h % s))
        patches = valid.unfold(0, s, s).unfold(1, s, s).reshape(-1, s * s)[encoded['slots']]
        return torch.cat((patches.any(1, keepdim=True), patches), 1).reshape(1, -1)

    def with_history(self, current, history):
        if hasattr(self, 'history_fusion'):  # Legacy inference checkpoints only.
            return self.history_fusion(torch.cat((current, history), dim=-1)).to(current)
        return current + self.history_proj(history).to(current)

    def restore(self, encoded, base):
        """Inject history once, leaving the solver's static features intact."""
        memory, ids = encoded['memory'], encoded['ids']
        hidden = memory.hidden if memory else {}
        hits = [i for i, key in enumerate(ids) if key in hidden]
        if not hits:
            return base
        tiles = base[0].unflatten(0, (-1, self.tile_length)).clone()
        history = torch.stack([hidden[ids[i]] for i in hits]).to(tiles)
        tiles[hits] = self.with_history(tiles[hits], history)
        return tiles.reshape_as(base)

    def remember(self, encoded, state, mask):
        memory = encoded['memory']
        if memory is None or not memory.history:
            return
        valid = mask[0, ::self.tile_length].tolist()
        tiles = state[0].detach().unflatten(0, (-1, self.tile_length)).to(memory.device)
        memory.hidden.update({key: tile.clone() for key, tile, keep in zip(encoded['ids'], tiles, valid) if keep})

    def readout(self, tokens, positions, mask, grid, decode_height):
        """Pool tile views for SAH and scatter heights back into the mosaic."""
        n, length = self.tile_size, self.tile_length
        tiles = tokens[0].unflatten(0, (-1, length))
        pos = positions[0].unflatten(0, (-1, length))
        keep = mask[0].unflatten(0, (-1, length))
        view = tiles[:, 0].mean(0, keepdim=True)
        packed = torch.cat((view, tiles[:, 1:].flatten(0, 1)))[None]
        spatial = torch.cat((pos.new_zeros(1, 2), pos[:, 1:].flatten(0, 1)))[None]
        valid = torch.cat((keep.new_ones(1), keep[:, 1:].flatten()))[None]

        heights = decode_height(tiles, pos - pos[:, :1], n, n)
        rows, cols = _grid(*grid, self.side)
        y, x = (pos[:, 0] // self.side).unbind(-1)
        raster = heights.new_zeros(rows * cols, n, n).index_copy(0, y * cols + x, heights)
        mosaic = raster.view(rows, cols, n, n).transpose(1, 2).reshape(rows * n, cols * n)
        h, w = grid
        return packed, spatial, valid, mosaic[:h*self.patch_size, :w*self.patch_size]
