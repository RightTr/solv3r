"""Select sparse, observed upper surfaces in satellite image cells."""
import math
import torch


def surface_samples(pixels, heights, valid, image_hw, cell_size=14, min_points=5,
                    upper_quantile=.8, max_samples=1024, max_upper_spread=3.,
                    layer_gap=3.):
    """Return a real observed UV/Z per reliable cell, with Z in meters.

    Coordinates are edge-based. Reject cells with a large height gap separating
    two substantial populations or a dispersed upper tail. These heuristics
    cannot guarantee the true top surface under occlusion.
    """
    if cell_size < 1 or min_points < 1 or max_samples < 1 or not 0 <= upper_quantile < 1:
        raise ValueError('Invalid DSM sampling parameters')
    h, w = image_hw
    uv, z = pixels.reshape(-1, 2).float(), heights.reshape(-1).float()
    mask = (valid.reshape(-1).bool() & torch.isfinite(uv).all(-1) & torch.isfinite(z)
            & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h))
    uv, z = uv[mask], z[mask]
    cells = (uv / cell_size).floor().long()
    ids = cells[:, 1] * math.ceil(w / cell_size) + cells[:, 0]
    order = ids.argsort(stable=True)
    ids, uv, z = ids[order], uv[order], z[order]
    _, counts = ids.unique_consecutive(return_counts=True)
    selected = []
    start = 0
    for count in counts.tolist():
        end = start + count
        if count >= min_points:
            values, indices = z[start:end].sort()
            # Avoid treating the roof/ground mixture as a single reliable surface.
            margin = max(1, math.ceil(count * .2))
            gaps = values[1:] - values[:-1]
            mixed = (gaps[margin - 1:count - margin] > layer_gap).any()
            upper = values[int((count - 1) * upper_quantile):]
            if not mixed and upper[-1] - upper[0] <= max_upper_spread:
                median = upper.median()
                idx = indices[(values - median).abs().argmin()] + start
                selected.append(idx)
        start = end
    if selected:
        idx = torch.stack(selected)
        if len(idx) > max_samples:
            idx = idx[torch.linspace(0, len(idx) - 1, max_samples, device=idx.device).long()]
        return uv[idx], z[idx]
    return uv.new_empty((0, 2)), z.new_empty((0,))
