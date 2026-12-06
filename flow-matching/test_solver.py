"""Run with python -m unittest test_solver."""
import unittest


import torch

from solver import VideoBlur, reconstruct, correct_output, refine_measurement, temporal_inverse


class TemporalTest(unittest.TestCase):
    def test_rank_deficient_shutter(self):
        kernel = torch.ones(9, 1, 1, dtype=torch.float64) / 9
        op = VideoBlur(kernel, (89, 1, 2))
        ramp = torch.linspace(.2, .8, 89, dtype=torch.float64).view(1, 1, 89, 1, 1)
        clean = torch.cat([ramp, 1 - ramp], dim=-1)
        y = op(clean)
        smooth, rank = temporal_inverse(y, kernel)
        self.assertEqual(rank, 88)
        torch.testing.assert_close(smooth, clean)
        prior = torch.rand_like(clean) * .4 + .3
        guided, _ = temporal_inverse(op(prior), kernel, prior)
        torch.testing.assert_close(guided, prior)

    def test_even_asymmetric_shutter(self):
        kernel = torch.tensor([.2, .8]).view(2, 1, 1)
        op = VideoBlur(kernel, (8, 2, 3))
        clean = torch.rand(1, 3, 8, 2, 3)
        result, rank = temporal_inverse(op(clean), kernel)
        self.assertEqual(rank, 8)
        torch.testing.assert_close(result, clean)


class BlurTest(unittest.TestCase):
    def test_general_solver_matches_dense_ridge(self):
        torch.manual_seed(32)
        shape = (3, 4, 5)
        kernel = torch.rand(2, 2, 3, dtype=torch.float64)
        kernel /= kernel.sum()
        keep = torch.rand(shape) > .2
        op = VideoBlur(kernel, shape, keep)
        prior = torch.rand(1, 1, *shape, dtype=torch.float64)
        y = op(torch.rand_like(prior))
        anchor = refine_measurement(prior, y, op, .01)
        stats = {}
        result, method = correct_output(prior, y, op, .01, .02, stats=stats)
        self.assertEqual(method, "ridge_cg")
        self.assertAlmostEqual(stats["ridge"], .01 + 1e-11)
        eye = torch.eye(y.numel(), dtype=y.dtype)
        matrix = op(eye.reshape(-1, 1, *shape)).flatten(1).T
        expected = torch.linalg.solve(matrix.T @ matrix + stats["ridge"] * eye,
                                      matrix.T @ y.flatten() + stats["ridge"] * anchor.flatten())
        torch.testing.assert_close(result.flatten(), expected.clamp(0, 1), atol=1e-6, rtol=1e-5)
        correct_output(prior, y, op, .01, 0, max_steps=2, stats=stats)
        self.assertEqual(stats["cg_iterations"], 2)
        self.assertAlmostEqual(stats["ridge"], 1e-11, places=14)

    def test_zero_boundary_forward_and_gradient(self):
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        torch.manual_seed(47)
        for dims in [(1, 4, 3), (2, 3, 4)]:
            with self.subTest(kernel=dims):
                k = torch.randn(dims, device=device)
                x = torch.randn(1, 3, 5, 6, 7, device=device, requires_grad=True)
                blur = VideoBlur(k, x.shape[-3:])
                y = blur(x)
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
                torch.testing.assert_close(blur.adjoint(probe), expected, atol=2e-5, rtol=2e-5)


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
