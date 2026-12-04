"""Latent FlowDPS for a zero-extended RGB video, in B,C,T,H,W order."""
from contextlib import nullcontext
import math

import psutil
import torch


class VideoBlur:
    """FFT linear convolution with a shared T,H,W kernel centered at size//2."""

    def __init__(self, kernel, shape, keep=None):
        self.keep = keep
        if kernel.ndim != 3 or min(kernel.shape) < 1 or not kernel.isfinite().all():
            raise ValueError("Expected a finite, nonempty T,H,W kernel")
        self.shape = tuple(shape)
        self.kernel = kernel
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
        cropped = full[(..., *self.crop)]
        return cropped if self.keep is None else cropped * self.keep

    def observed_count(self, video):
        if self.keep is None:
            return video.numel()
        return self.keep.expand_as(video).sum().item()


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
    observed_count = blur.observed_count(measurement)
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
            losses.append(loss.item() / math.sqrt(observed_count))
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


def refine_measurement(prediction, measurement, blur, weight, max_steps=40):
    """Solve a pixel-space least-squares correction anchored to the Wan prediction.

    A weak first-difference penalty suppresses unsupported texture. The adjoint
    includes the same zero boundaries and crop as the forward convolution.
    """
    if weight == 0:
        return prediction
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Consistency weight must be finite and nonnegative")

    def adjoint(residual):
        with torch.enable_grad():
            probe = torch.zeros_like(prediction, requires_grad=True)
            return torch.autograd.grad(blur(probe), probe, residual)[0]

    def laplacian(video):
        # Neumann boundaries on all three axes. A small identity term keeps
        # low-frequency content tied to the Wan sample in unobserved regions.
        result = torch.zeros_like(video)
        for axis in (-1, -2, -3):
            length = video.size(axis) - 1
            diff = video.diff(dim=axis)
            result.narrow(axis, 0, length).sub_(diff)
            result.narrow(axis, 1, length).add_(diff)
        return result

    residual = adjoint(measurement - blur(prediction)) - weight * laplacian(prediction)
    direction = residual
    energy = residual.square().sum()
    threshold = energy * 1e-10
    delta = torch.zeros_like(prediction)
    for _ in range(max_steps):
        if energy <= threshold:
            break
        normal = adjoint(blur(direction)) + weight * (laplacian(direction) + 0.1 * direction)
        alpha = energy / (direction * normal).sum()
        delta = delta + alpha * direction
        residual = residual - alpha * normal
        next_energy = residual.square().sum()
        direction = residual + (next_energy / energy) * direction
        energy = next_energy
    return (prediction + delta).clamp(0, 1)


def iterative_noiseless_ridge(prediction, measurement, blur, weight, max_steps=2000):
    """Solve the same weak-ridge normal equations without a dense matrix."""
    device = prediction.device if prediction.is_cuda else torch.device("cpu")
    prior = prediction.to(device, torch.float64)
    keep = None if blur.keep is None else blur.keep.to(device)
    op = VideoBlur(blur.kernel.to(device, torch.float64), blur.shape, keep)
    ridge = weight * 1e-9 * op.kernel.abs().sum().square()
    if ridge == 0:
        return prediction
    # The gradient of the linear observation map gives the cropped adjoint.
    with torch.enable_grad():
        probe = torch.zeros_like(prior, requires_grad=True)
        projected = op(probe)

    def adjoint(value):
        return torch.autograd.grad(projected, probe, value, retain_graph=True)[0]

    residual = adjoint(measurement.to(prior) - op(prior))
    direction = residual
    energy = residual.square().sum()
    tolerance = energy * 1e-16
    estimate = prior.clone()
    for _ in range(max_steps):
        if energy <= tolerance:
            break
        normal = adjoint(op(direction)) + ridge * direction
        alpha = energy / (normal * direction).sum()
        estimate = estimate + alpha * direction
        residual = residual - alpha * normal
        next_energy = residual.square().sum()
        direction = residual + (next_energy / energy) * direction
        energy = next_energy
    return estimate.clamp(0, 1).to(prediction)


def correct_output(prediction, measurement, blur, weight, noise_std=None):
    """Fit noiseless observations tightly and regularize uncertain measurements."""
    _, height, width = blur.shape
    pixels = height * width
    if blur.keep is not None and weight > 0 and noise_std == 0:
        # The masked system has unconstrained directions. Start from the Wan-guided
        # interpolation so holes retain that estimate while CG fits observed data.
        initial = refine_measurement(prediction, measurement, blur, weight)
        result = iterative_noiseless_ridge(initial, measurement, blur, weight, max_steps=500)
        return result, "noiseless_masked_ridge_cg"
    if weight == 0 or noise_std != 0 or blur.kernel.shape[0] != 1:
        return refine_measurement(prediction, measurement, blur, weight), (
            "regularized_cg" if weight else "disabled")

    # All channels and frames share the same matrix. Build in row blocks to
    # avoid allocating full index grids; MPS needs CPU for float64 algebra.
    device = measurement.device if measurement.is_cuda else torch.device("cpu")
    required_bytes = 5 * pixels**2 * 8 + 8 * prediction.numel() * 8
    if device.type == "cuda":
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info(device)[0] < required_bytes:
            device = torch.device("cpu")
    if device.type == "cpu" and required_bytes > 0.8 * psutil.virtual_memory().available:
        return iterative_noiseless_ridge(prediction, measurement, blur, weight), "noiseless_spatial_ridge_cg"
    kernel = blur.kernel[0].to(device, torch.float64)
    kh, kw = kernel.shape
    indices = torch.arange(pixels, device=device)
    rows, cols = indices // width, indices % width
    matrix = kernel.new_empty(pixels, pixels)
    for start in range(0, pixels, 128):
        block = slice(start, start + 128)
        ky = rows[block, None] - rows + kh // 2
        kx = cols[block, None] - cols + kw // 2
        valid = (ky >= 0) & (ky < kh) & (kx >= 0) & (kx < kw)
        matrix[block] = kernel[ky.clamp(0, kh - 1), kx.clamp(0, kw - 1)] * valid

    prior = prediction.to(device, torch.float64).reshape(-1, pixels).T.contiguous()
    target = measurement.to(device, torch.float64).reshape(-1, pixels).T
    # Penalize only the deviation from Wan, very weakly at the precision
    # floor of a float32 synthetic measurement. Preserve PSF gain scaling.
    ridge = weight * 1e-9 * kernel.abs().sum().square()
    if ridge == 0:
        return prediction, "zero_operator"
    normal = matrix.T @ matrix
    normal.diagonal().add_(ridge)
    rhs = matrix.T @ (target - matrix @ prior)
    del matrix
    factor = torch.linalg.cholesky(normal)
    delta = torch.cholesky_solve(rhs, factor)
    result = (prior + delta).T.reshape_as(prediction).clamp(0, 1)
    return result.to(prediction), "noiseless_spatial_ridge"
