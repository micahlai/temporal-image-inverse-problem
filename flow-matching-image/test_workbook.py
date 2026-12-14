"""Milestones that pass as you fill in the four exercises."""

import unittest

import torch

from measurement import block_average
from sampler import advance, endpoints, fit_measurement, reconstruct


class Workbook(unittest.TestCase):
    def test_1_pool(self):
        image = torch.zeros(1, 3, 24, 24)
        image[:, 1, :12, 12:] = 0.75
        expected = torch.zeros(1, 3, 2, 2)
        expected[:, 1, 0, 1] = 0.75
        torch.testing.assert_close(block_average(image), expected)

    def test_2_endpoints(self):
        z, v = torch.tensor([1., -2.]), torch.tensor([3., 4.])
        c, n = endpoints(z, v, 0.8)
        torch.testing.assert_close(0.2 * c + 0.8 * n, z)
        torch.testing.assert_close(0.7 * c + 0.3 * n, z + (0.3 - 0.8) * v)

    def test_3_correction(self):
        # D(u) = 2u and A(x) = x/4. For positive u and y=0 the derivative is 1/2.
        clean = torch.tensor([3.])
        with torch.no_grad():
            result, norms = fit_measurement(clean, torch.zeros_like(clean),
                                            lambda x: x / 4, lambda u: 2 * u,
                                            steps=2, step_size=1)
        torch.testing.assert_close(result, torch.tensor([2.]))
        self.assertEqual(norms, [1.5, 1.25])
        self.assertEqual(clean.item(), 3.)
        self.assertFalse(result.requires_grad)

    def test_4_advance(self):
        c, u, n, fresh = torch.eye(4)
        z = advance(c, u, n, fresh, 0.75, 0.25)
        torch.testing.assert_close(z, torch.tensor([0.1875, 0.5625, 0.125, 0.25 * 0.75**0.5]))
        for sample in (fresh, -fresh):
            torch.testing.assert_close(advance(c, u, n, sample, 0.75, 0.), 0.25*c + 0.75*u)

    def test_5_reconstruct(self):
        class IdentityModel:
            decode = staticmethod(lambda z: z)
            velocity = staticmethod(lambda z, time: torch.zeros_like(z))

        # One full-size observation per channel for each aligned bright block.
        shape = (1, 3, 24, 24)
        seed = 7
        initial = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
        target = torch.ones(1, 3, 2, 2)
        image, history = reconstruct(IdentityModel(), target, block_average, shape,
                                     [(1000, 1., 0.)], seed)
        self.assertEqual(len(history[0]), 3)
        self.assertLess((block_average(image) - target).norm(),
                        (block_average(initial) - target).norm())


if __name__ == "__main__":
    unittest.main()
