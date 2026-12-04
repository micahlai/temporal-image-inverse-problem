"""Latent FlowDPS for a zero-extended RGB video, in B,C,T,H,W order."""
from contextlib import nullcontext
import math

import torch


class VideoBlur:
    """FFT linear convolution with a shared T,H,W kernel centered at size//2."""

    def __init__(self, kernel, shape):
        if kernel.ndim != 3 or min(kernel.shape) < 1 or not kernel.isfinite().all():
            raise ValueError("Expected a finite, nonempty T,H,W kernel")
        self.shape = tuple(shape)
        # A singleton temporal kernel requires only per-frame spatial FFTs.
        n = 2 if kernel.shape[0] == 1 else 3
        self.axes = tuple(range(-n, 0))
        sizes = kernel.shape[-n:]
        self.fft_shape = tuple(a + b - 1 for a, b in zip(shape[-n:], sizes))
        self.crop = tuple(slice(k // 2, k // 2 + a) for a, k in zip(shape[-n:], sizes))
        self.spectrum = torch.fft.rfftn(kernel, s=self.fft_shape, dim=self.axes)

    def __call__(self, video):
        if video.shape[-3:] != self.shape:
            raise ValueError("Video dimensions differ from the operator grid")
        spectrum = torch.fft.rfftn(video.contiguous(), s=self.fft_shape, dim=self.axes)
        full = torch.fft.irfftn(spectrum * self.spectrum, s=self.fft_shape, dim=self.axes)
        return full[(..., *self.crop)]


def reconstruct(prior, measurement, blur, *, steps, corrections, step_size, seed):
    """Algorithm 1, with gradient steps on the decoded measurement residual."""
    t, h, w = measurement.shape[-3:]
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def noise(shape):
        return torch.randn(shape, generator=generator).to(measurement.device)

    def decode(z):
        return prior.decode(z)[:, :, :t, :h, :w]

    # Wan decodes 4k+1 frames and uses 2x2 transformer patches of 8x8 VAE cells.
    z = noise((1, 16, math.ceil((t - 1) / 4) + 1, 2 * math.ceil(h / 16), 2 * math.ceil(w / 16)))
    grid = torch.linspace(1, 0, steps + 1, dtype=torch.float64)
    shift = prior.shift
    sigmas = (shift * grid / (1 + (shift - 1) * grid)).tolist()
    history = []
    for i, (sigma, following) in enumerate(zip(sigmas, sigmas[1:]), 1):
        with torch.no_grad():
            velocity = prior.velocity(z, sigma)
            clean = z - sigma * velocity
            endpoint = z + (1 - sigma) * velocity
        corrected = clean
        losses = []
        for _ in range(corrections):
            corrected = corrected.detach().requires_grad_(True)
            offload = torch.autograd.graph.save_on_cpu if measurement.is_cuda else nullcontext
            with offload():
                residual = blur(decode(corrected)) - measurement
            # Same minimizers as squared least squares, with norm-scaled steps.
            loss = torch.linalg.vector_norm(residual)
            grad, = torch.autograd.grad(loss, corrected)
            losses.append(loss.item() / math.sqrt(measurement.numel()))
            corrected = corrected.detach() - step_size * grad
        if not all(map(math.isfinite, losses)) or not corrected.isfinite().all():
            raise FloatingPointError(f"Nonfinite data correction at step {i}")
        clean = clean.lerp(corrected, sigma)
        refreshed = math.sqrt(following) * endpoint + math.sqrt(1 - following) * noise(z.shape)
        z = clean.lerp(refreshed, following)
        history.append(dict(step=i, sigma=sigma, correction_rmse=losses))
        print(f"Step {i}/{steps}, measurement RMSE before last correction {losses[-1]:.6g}", flush=True)
    with torch.no_grad():
        return decode(z), history
