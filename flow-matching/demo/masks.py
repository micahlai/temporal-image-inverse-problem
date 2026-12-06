"""Sensor masks in H,W,T order; True means observed."""

import math
import numpy as np


def perlin(height, width, rng):
    cell = max(2, min(height, width) // 4)
    y, x = np.indices((height, width)) / cell
    iy, ix = y.astype(int), x.astype(int)
    dy, dx = y - iy, x - ix
    angle = rng.uniform(0, 2 * np.pi, (iy.max() + 2, ix.max() + 2))
    gx, gy = np.cos(angle), np.sin(angle)

    def dot(i, j):
        return gx[iy + i, ix + j] * (dx - j) + gy[iy + i, ix + j] * (dy - i)

    def fade(t):
        return t**3 * (10 - 15 * t + 6 * t * t)

    u, v = fade(dx), fade(dy)
    return (1 - v) * ((1 - u) * dot(0, 0) + u * dot(0, 1)) + v * (
        (1 - u) * dot(1, 0) + u * dot(1, 1)
    )


def make_mask(shape, kind, percent, changing, box, seed):
    h, w, _, frames = shape
    count = round(h * w * percent / 100)
    if kind == "box":
        if box:
            x0, y0, x1, y1 = box
            left, top = int(x0 * w), int(y0 * h)
            right, bottom = math.ceil(x1 * w), math.ceil(y1 * h)
        else:
            # Scale both dimensions equally to preserve the frame's aspect ratio.
            ratio = math.sqrt(percent / 100)
            width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
            left, top = (w - width) // 2, (h - height) // 2
            right, bottom = left + width, top + height
        keep = np.ones((h, w, 1), dtype=bool)
        keep[top:bottom, left:right] = False
    else:
        keep = np.ones((frames if changing else 1, h * w), dtype=bool)
        rng = np.random.default_rng(seed)
        for frame in keep:
            score = rng.random((h, w)) if kind == "noise" else perlin(h, w, rng)
            frame[np.argsort(score, axis=None, kind="stable")[:count]] = False
        keep = keep.reshape(-1, h, w).transpose(1, 2, 0)
    if not keep.any() or keep.all():
        raise ValueError(
            "This mask size leaves no missing or no observed pixels. Adjust the percentage."
        )
    return keep


def drop_frames(keep, frames, percent, seed):
    """Keep timeline indices intact so the convolution still spans missing frames."""
    if frames < 2:
        raise ValueError("Random frame removal requires at least two input frames.")
    count = min(frames - 1, max(1, round(frames * percent / 100)))
    rng = np.random.default_rng([seed, 1])
    removed = np.sort(rng.choice(frames, count, replace=False))
    combined = np.broadcast_to(keep, (*keep.shape[:2], frames)).copy()
    combined[:, :, removed] = False
    return combined, removed
