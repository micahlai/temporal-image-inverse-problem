"""A single RGB observation in the reference image's [-1, 1] units."""

import torch


def block_average(image: torch.Tensor, factor: int = 12) -> torch.Tensor:
    """Map [1, 3, H, W] to [1, 3, H/factor, W/factor]. Preserve gradients."""
    if image.ndim != 4 or image.shape[:2] != (1, 3):
        raise ValueError("Expected one RGB image in BCHW order")
    if factor < 1 or any(size % factor for size in image.shape[-2:]):
        raise ValueError("Both spatial dimensions must be divisible by factor")
    # Exercise 1: pool each channel independently with stride equal to kernel size.
    raise NotImplementedError("Exercise 1: implement block_average")


def observe(reference, generator, noise_std=0.03):
    clean = block_average(reference)
    noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
    return clean + noise_std * noise.to(clean.device)
