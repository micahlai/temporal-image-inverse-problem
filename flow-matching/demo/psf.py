"""Rasterize a centered, unit-sum shutter in width, height, time order."""

import numpy as np


def generate_psf(shape, width, height, time, center=0):
    if time < 0:
        raise ValueError("Time width must be nonnegative.")
    time = max(1, time)
    sizes = (width, height, time)
    if shape not in {"box", "cylinder", "sphere"} or any(
        n < 1 or n > 256 for n in sizes
    ):
        raise ValueError("Choose a preset and integer dimensions from 1 to 256.")
    # Convolution indexes lag zero at length // 2. Encode the shift in
    # the array itself so every existing forward operator reads it correctly.
    first = center - time // 2
    last = first + time - 1
    length = max(1, -2 * first, 2 * last + 1)
    if length > 256:
        raise ValueError("The shutter must fit between lags -128 and +127.")
    kernel = np.ones(sizes, dtype=np.float32)
    if shape != "box":
        x, y, t = np.ogrid[:width, :height, :time]
        radius = ((2 * x + 1 - width) / width) ** 2 + (
            (2 * y + 1 - height) / height
        ) ** 2
        if shape == "sphere":
            radius = radius + ((2 * t + 1 - time) / time) ** 2
        kernel[:] = radius <= 1 + 1e-12
    kernel /= kernel.sum(dtype=np.float64)
    start = length // 2 + first
    return np.pad(kernel, ((0, 0), (0, 0), (start, length - start - time)))
