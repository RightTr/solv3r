"""Visibility schedules for one joint UAV and map solve."""
import math
import random
from typing import NamedTuple


class Visibility(NamedTuple):
    calls: int
    frames: list[int]
    tiles: list[int]


def visibility_probabilities(progress, mask_prob, curriculum=None):
    """Linearly interpolate the four sampling probabilities by optimizer progress."""
    final = dict(offline=1 - mask_prob, streaming=mask_prob / 2,
                 incremental=mask_prob / 4, random=mask_prob / 4)
    if not curriculum or not mask_prob or progress >= curriculum['transition_end']:
        return final
    start, end = curriculum['hold_until'], curriculum['transition_end']
    initial = curriculum['initial']
    fraction = max(0., (progress - start) / (end - start))
    return {mode: initial[mode] + fraction * (target - initial[mode]) for mode, target in final.items()}


def visibility_schedule(views, tile_ids, calls, mode, rng=random):
    """Keep frame and tile indices in the original chunk's coordinate system."""
    count = len(tile_ids)
    if calls < 2 or views < 4 or mode == 'offline':
        return 'offline', None

    # Reserve two returning frames between neighboring temporal windows.
    stages = min(calls, views - 2, rng.randint(3, 5))

    # Sweep across the actual grid in an arbitrary direction, without pose labels.
    angle = rng.uniform(0, math.tau)
    dy, dx = math.sin(angle), math.cos(angle)
    order = sorted(range(count), key=lambda i: dy * tile_ids[i][0] + dx * tile_ids[i][1])
    frames = list(range(views))
    if mode == 'random':
        rng.shuffle(order)
        frames[1:] = rng.sample(frames[1:], views - 1)

    schedule = []
    for i in range(stages):
        start = (views - 2) * i // stages
        end = (views - 2) * (i + 1) // stages + 2
        left = count * i // stages
        right = math.ceil(count * (i + 1) / stages)
        if mode == 'incremental':
            active, tiles = frames[:end], order[:right]
        elif mode == 'streaming':
            # Keep spatial overlap as well as the two shared UAV frames.
            active = frames[start:end]
            tiles = order[left:right + max(1, count // (2 * stages))]
            if i == stages - 1 and rng.random() < .5:
                # Revisit the initial area to train the inference history projection.
                tiles = list(set(tiles).union(schedule[0].tiles))
        else:
            # Disjoint mandatory groups ensure every token is updated. Extra
            # observations can disappear and return in arbitrary order.
            active = frames[start:end]
            tiles = order[left:right]
            active += [j for j in frames if j not in active and rng.random() < .35]
            tiles += [j for j in order if j not in tiles and rng.random() < .35]
            if count > 1 and stages >= 3:
                # Include a genuine disappearance and return even on a two-tile map.
                if i == stages - 1 and order[0] not in tiles:
                    tiles.append(order[0])
                elif 0 < i < stages - 1:
                    tiles = [j for j in tiles if j != order[0]] or [order[1]]
        steps = calls * (i + 1) // stages - calls * i // stages
        schedule.append(Visibility(steps, sorted(active), sorted(tiles)))
    return mode, schedule
