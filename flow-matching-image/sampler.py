"""Latent FlowDPS. Only the inner loop needs a gradient graph."""

import torch


def endpoints(z, velocity, sigma):
    """Return the estimated clean and noise endpoints, in that order."""
    # Exercise 2: noise - clean = velocity and (1-sigma)*clean + sigma*noise = z.
    raise NotImplementedError("Exercise 2: implement endpoints")


@torch.enable_grad()
def fit_measurement(clean, y, operator, decode, steps=3, step_size=15.0):
    """Return the refined latent and the residual norms before each update."""
    u = clean.detach().clone()
    norms = []
    for _ in range(steps):
        # Exercise 3: make u a gradient leaf, decode it, and form the residual.
        # Append its flattened L2 norm as a Python float. Use torch.autograd.grad
        # to update u by gradient descent, then detach before the next iteration.
        raise NotImplementedError("Exercise 3: implement one measurement update")
    return u, norms


def advance(clean, refined, noise, fresh_noise, sigma, next_sigma):
    """Blend the clean estimates, refresh noise, and move to next_sigma."""
    # Exercise 4: see README section 3, steps 3–5. Keep sigma and next_sigma distinct.
    raise NotImplementedError("Exercise 4: implement advance")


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
