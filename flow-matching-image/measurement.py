"""A single RGB observation in the reference image's [-1, 1] units."""

import math

import torch


def block_average(image: torch.Tensor, factor: int = 12) -> torch.Tensor:
    """Map [1, 3, H, W] to [1, 3, H/factor, W/factor]. Preserve gradients."""
    if image.ndim != 4 or image.shape[:2] != (1, 3):
        raise ValueError("Expected one RGB image in BCHW order")
    if factor < 1 or any(size % factor for size in image.shape[-2:]):
        raise ValueError("Both spatial dimensions must be divisible by factor")
    return torch.nn.functional.avg_pool2d(image, kernel_size=factor, stride=factor)


def observe(reference, generator, noise_std=0.03):
    clean = block_average(reference)
    noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
    return clean + noise_std * noise.to(clean.device)


def prepare_observation(reference, task="inpainting", missing_percent=50, noise_std=0.03):
    """Return y and the exact forward operator. Mask seed 1 and noise seed 0."""
    generator = torch.Generator().manual_seed(0)
    if task == "pooling":
        return observe(reference, generator, noise_std), block_average
    if task not in ("inpainting", "center-box") or not 0 <= missing_percent <= 100:
        raise ValueError("Choose a supported operator and a missing percentage from 0 to 100.")

    height, width = reference.shape[-2:]
    count = height * width
    keep = torch.ones(height, width, dtype=torch.bool)
    if task == "center-box":
        scale = math.sqrt(missing_percent / 100)
        box_height, box_width = round(height * scale), round(width * scale)
        top, left = (height - box_height) // 2, (width - box_width) // 2
        keep[top:top + box_height, left:left + box_width] = False
    else:
        missing = round(count * missing_percent / 100)
        order = torch.randperm(count, generator=torch.Generator().manual_seed(1))
        keep.view(-1)[order[:missing]] = False
    keep = keep.reshape(1, 1, height, width).to(reference.device)

    def masked(image):
        return image * keep.to(image.device)

    noise = torch.randn(reference.shape, generator=generator, dtype=reference.dtype)
    return masked(reference + noise_std * noise.to(reference.device)), masked
