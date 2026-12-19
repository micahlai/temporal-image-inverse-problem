"""Latent FlowDPS. Only the inner loop needs a gradient graph."""

import math

import torch


def endpoints(z, velocity, sigma):
    """Return the estimated clean and noise endpoints, in that order."""
    return z - sigma * velocity, z + (1 - sigma) * velocity


@torch.enable_grad()
def fit_measurement(clean, y, operator, decode, steps=3, step_size=15.0):
    """Return the refined latent and the residual norms before each update."""
    u = clean.detach().clone()
    norms = []
    for _ in range(steps):
        u.requires_grad_(True)
        residual = operator(decode(u)) - y
        loss = torch.linalg.vector_norm(residual)
        norms.append(loss.item())
        gradient, = torch.autograd.grad(loss, u)
        u = (u - step_size * gradient).detach()
    return u, norms


def advance(clean, refined, noise, fresh_noise, sigma, next_sigma):
    """Blend the clean estimates, refresh noise, and move to next_sigma."""
    guided = (1 - sigma) * clean + sigma * refined
    refreshed = math.sqrt(next_sigma) * noise + math.sqrt(1 - next_sigma) * fresh_noise
    return (1 - next_sigma) * guided + next_sigma * refreshed


@torch.no_grad()
def reconstruct(model, y, operator, latent_shape, schedule, seed):
    """schedule yields (transformer timestep, current sigma, next sigma)."""
    generator = torch.Generator().manual_seed(seed)

    def draw_noise():
        return torch.randn(latent_shape, generator=generator).to(y.device)

    z = draw_noise()
    history = []
    for timestep, sigma, next_sigma in schedule:
        velocity = model.velocity(z, timestep)
        clean, noise = endpoints(z, velocity, sigma)
        refined, norms = fit_measurement(clean, y, operator, model.decode)
        history.append(norms)
        z = advance(clean, refined, noise, draw_noise(), sigma, next_sigma)
    return model.decode(z), history
