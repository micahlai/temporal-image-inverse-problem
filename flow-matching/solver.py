"""Latent FlowDPS for a zero-extended RGB video, in B,C,T,H,W order."""
from contextlib import nullcontext
import math

from scipy.fft import next_fast_len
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
        self.fft_shape = tuple(next_fast_len(a + b - 1) for a, b in zip(shape[-n:], sizes))
        self.crop = tuple(slice(k // 2, k // 2 + a) for a, k in zip(shape[-n:], sizes))
        self.spectrum = torch.fft.rfftn(kernel, s=self.fft_shape, dim=self.axes)

    def __call__(self, video):
        if video.shape[-3:] != self.shape:
            raise ValueError("Video dimensions differ from the operator grid")
        spectrum = torch.fft.rfftn(video.contiguous(), s=self.fft_shape, dim=self.axes)
        full = torch.fft.irfftn(spectrum * self.spectrum, s=self.fft_shape, dim=self.axes)
        cropped = full[(..., *self.crop)]
        return cropped if self.keep is None else cropped * self.keep

    def adjoint(self, residual):
        # Undo masking and cropping before applying the conjugate spectrum.
        if self.keep is not None:
            residual = residual * self.keep
        padded = residual.new_zeros((*residual.shape[:-len(self.axes)], *self.fft_shape))
        padded[(..., *self.crop)] = residual
        spectrum = torch.fft.rfftn(padded, dim=self.axes)
        full = torch.fft.irfftn(spectrum * self.spectrum.conj(), s=self.fft_shape, dim=self.axes)
        return full[..., :self.shape[0], :self.shape[1], :self.shape[2]]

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

    residual = blur.adjoint(measurement - blur(prediction)) - weight * laplacian(prediction)
    direction = residual
    energy = residual.square().sum()
    threshold = energy * 1e-10
    delta = torch.zeros_like(prediction)
    for _ in range(max_steps):
        if energy <= threshold:
            break
        normal = blur.adjoint(blur(direction)) + weight * (laplacian(direction) + 0.1 * direction)
        alpha = energy / (direction * normal).sum()
        delta = delta + alpha * direction
        residual = residual - alpha * normal
        next_energy = residual.square().sum()
        direction = residual + (next_energy / energy) * direction
        energy = next_energy
    return (prediction + delta).clamp(0, 1)


def temporal_inverse(measurement, kernel, anchor=None):
    """Resolve the temporal null space using an anchor or minimum second differences."""
    device = measurement.device if measurement.is_cuda else torch.device("cpu")
    taps = kernel[:, 0, 0].to(device, torch.float64)
    frames = measurement.shape[2]
    times = torch.arange(frames, device=device)
    indices = times[:, None] - times[None, :] + taps.numel() // 2
    valid = (indices >= 0) & (indices < taps.numel())
    matrix = taps[indices.clamp(0, taps.numel() - 1)] * valid
    u, singular, vh = torch.linalg.svd(matrix)
    rank = int((singular > singular[0] * frames * torch.finfo(matrix.dtype).eps).sum())
    if rank == 0:
        raise ValueError("Temporal kernel has no support on this clip")
    # Each row is a single pixel/channel history. Factor the shutter only once.
    traces = measurement.movedim(2, -1).reshape(-1, frames).to(matrix)
    solution = ((traces @ u[:, :rank]) / singular[:rank]) @ vh[:rank]
    null = vh[rank:].T
    if rank < frames:
        if anchor is not None:
            prior = anchor.movedim(2, -1).reshape(-1, frames).to(matrix)
            coefficients = (prior - solution) @ null
        elif frames >= 3:
            curvature = null.diff(n=2, dim=0)
            # Absolute tolerance suppresses roundoff when a null vector is affine.
            inverse = torch.linalg.pinv(curvature, atol=1e-12)
            coefficients = -solution.diff(n=2, dim=1) @ inverse.T
        else:
            coefficients = solution.new_zeros((len(solution), frames - rank))
        solution += coefficients @ null.T
    video = solution.reshape(measurement.movedim(2, -1).shape).movedim(-1, 2)
    return video.clamp(0, 1).to(measurement), rank


def correct_output(prediction, measurement, blur, weight, noise_std=None, max_steps=2000, stats=None):
    """Fit observed data with a noise-scaled ridge around the Wan-guided estimate."""
    if weight == 0:
        return prediction, "disabled"
    if max_steps < 1:
        raise ValueError("The final CG iteration limit must be positive")
    if noise_std is not None and (not math.isfinite(noise_std) or noise_std < 0):
        raise ValueError("Noise standard deviation must be finite and nonnegative")

    # Interpolate missing regions before tightening the fit. This also preserves
    # the previous conservative correction for captures with unknown noise.
    initial = refine_measurement(prediction, measurement, blur, weight)
    if noise_std is None:
        return initial, "regularized_cg"

    device = prediction.device if prediction.is_cuda else torch.device("cpu")
    keep = None if blur.keep is None else blur.keep.to(device)
    op = VideoBlur(blur.kernel.to(device, torch.float64), blur.shape, keep)
    gain = op.kernel.abs().sum().item()
    if gain == 0:
        return prediction, "zero_operator"
    # For a Gaussian anchor, ridge = measurement variance / prior variance.
    # Use a nominal 0.2 intensity uncertainty at the default weight and a
    # gain-scaled floor for finite-precision synthetic measurements.
    ridge = weight * 1e-9 * gain**2 + (weight / 0.01) * (noise_std / 0.2)**2
    estimate = initial.to(device, torch.float64).clone()
    residual = op.adjoint(measurement.to(estimate) - op(estimate))
    direction = residual.clone()
    energy = residual.square().sum()
    tolerance = energy * 1e-16
    iterations = 0
    while iterations < max_steps and energy > tolerance:
        projected = op(direction)
        normal = op.adjoint(projected) + ridge * direction
        alpha = energy / (projected.square().sum() + ridge * direction.square().sum())
        estimate.add_(alpha * direction)
        residual.sub_(alpha * normal)
        next_energy = residual.square().sum()
        direction = residual + (next_energy / energy) * direction
        energy = next_energy
        iterations += 1
        if iterations == 1 or iterations % 100 == 0:
            print(f"Final CG {iterations}/{max_steps}", flush=True)
    if stats is not None:
        stats.update(cg_iterations=iterations, ridge=ridge)
    return estimate.clamp(0, 1).to(prediction), "ridge_cg"
