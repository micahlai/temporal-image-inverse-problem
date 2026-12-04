"""Run with python -m unittest test_solver."""
import unittest
from unittest.mock import patch

import torch

from solver import VideoBlur, reconstruct, correct_output


class BlurTest(unittest.TestCase):
    def test_low_memory_noiseless_solver_matches_dense(self):
        torch.manual_seed(32)
        reference = torch.rand(1, 3, 4, 7, 8)
        prior = torch.zeros_like(reference)
        blur = VideoBlur(torch.tensor([[[0.65, 0.35]]]), reference.shape[-3:])
        measurement = blur(reference)
        with patch("solver.psutil.virtual_memory") as memory:
            memory.return_value.available = 2**30
            direct, _ = correct_output(prior, measurement, blur, 0.01, 0)
            memory.return_value.available = 1
            iterative, method = correct_output(prior, measurement, blur, 0.01, 0)
        self.assertEqual(method, "noiseless_spatial_ridge_cg")
        torch.testing.assert_close(iterative, direct, atol=1e-6, rtol=1e-5)

    def test_zero_boundary_forward_and_gradient(self):
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        torch.manual_seed(47)
        for dims in [(1, 4, 3), (2, 3, 4)]:
            with self.subTest(kernel=dims):
                k = torch.randn(dims, device=device)
                x = torch.randn(1, 3, 5, 6, 7, device=device, requires_grad=True)
                y = VideoBlur(k, x.shape[-3:])(x)
                # Independent direct convolution and adjoint, including even origins.
                padding = []
                for size in reversed(dims):
                    padding.extend([size - 1 - size // 2, size // 2])
                source = torch.nn.functional.pad(x.cpu(), padding)
                weights = k.cpu().flip((0, 1, 2)).expand(3, 1, *dims)
                direct = torch.nn.functional.conv3d(source, weights, groups=3)
                torch.testing.assert_close(y.cpu(), direct, atol=2e-5, rtol=2e-5)
                probe = torch.randn_like(y)
                expected, = torch.autograd.grad((direct * probe.cpu()).sum(), x)
                actual, = torch.autograd.grad((y * probe).sum(), x)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


class SamplerTest(unittest.TestCase):
    def test_two_step_flow_and_cropped_measurement_gradient(self):
        class ToyPrior:
            shift = 1

            def velocity(self, z, sigma):
                return torch.full_like(z, 0.25)

            def decode(self, z):
                return z[:, :3]

        # One observed voxel, with extra latent cells outside the field of view.
        y = torch.ones(1, 3, 1, 1, 1)
        blur = VideoBlur(torch.ones(1, 1, 1), y.shape[-3:])
        result, _ = reconstruct(ToyPrior(), y, blur, steps=2, corrections=1, step_size=0.1, seed=7)
        rng = torch.Generator().manual_seed(7)

        def draw():
            return torch.randn((1, 16, 1, 2, 2), generator=rng)[:, :3, :, :1, :1]

        z = draw()
        for sigma, following in [(1, 0.5), (0.5, 0)]:
            clean = z - 0.25 * sigma
            residual = clean - y
            clean = clean - sigma * 0.1 * residual / residual.norm()
            noise = following**0.5 * (z + (1 - sigma) * 0.25) + (1 - following)**0.5 * draw()
            z = (1 - following) * clean + following * noise
        torch.testing.assert_close(result, z)


if __name__ == "__main__":
    unittest.main()
