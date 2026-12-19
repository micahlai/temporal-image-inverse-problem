"""Analytic flow for a Gaussian 64 x 64 latent decoded by bicubic interpolation."""

import torch
from torch.nn.functional import interpolate


class SmoothPrior:
    def latent_shape(self, height, width):
        return (1, 3, height // 12, width // 12)

    def schedule(self, steps):
        sigmas = torch.linspace(1, 0, steps + 1)
        sigmas = (4 * sigmas / (1 + 3 * sigmas)).tolist()
        return zip(sigmas[:-1], sigmas[:-1], sigmas[1:])

    def velocity(self, z, sigma):
        # E[noise - clean | z] for independent standard Gaussian endpoints.
        variance = sigma ** 2 + (1 - sigma) ** 2
        return z * ((2 * sigma - 1) / variance)

    def decode(self, z):
        return interpolate(z, scale_factor=12, mode="bicubic", align_corners=False)
