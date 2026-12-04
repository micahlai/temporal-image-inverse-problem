"""Regression tests for the saved observation operator used by the demo."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from demo.app import synthesize
from demo.masks import make_mask
from solver import VideoBlur, correct_output


class MaskTest(unittest.TestCase):
    def test_generators(self):
        shape = (31, 52, 3, 4)
        for kind in ("perlin", "noise"):
            fixed = make_mask(shape, kind, 90, False, None, 13)
            varying = make_mask(shape, kind, 90, True, None, 13)
            np.testing.assert_array_equal(fixed[..., 0], varying[..., 0])
            self.assertFalse(np.array_equal(varying[..., 0], varying[..., 1]))
            np.testing.assert_equal((~varying).sum((0, 1)), round(31 * 52 * 0.9))
        box = make_mask((20, 40, 3, 2), "box", 25, False, None, 13)
        self.assertEqual((~box).sum(), 200)
        self.assertFalse(box[5:15, 10:30].any())

    def test_saved_composite_operator_and_adjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            # Even asymmetric kernel with temporal mixing tests crop and orientation.
            np.save(
                folder / "kernel.npy",
                np.arange(1, 13, dtype=np.float32).reshape(2, 3, 2) / 78,
            )
            options = dict(
                kind="box", percent=25, changing=False, box=[0, 0, 0.5, 0.5], seed=7
            )
            synthesize(folder, 3, 32, 0, options)
            with np.load(folder / "input.npz") as data:
                x, y = [
                    torch.from_numpy(data[k].transpose(2, 3, 0, 1).copy())[None]
                    for k in ("reference", "measurement")
                ]
                keep = torch.from_numpy(data["keep_mask"].transpose(2, 0, 1))
                kernel = torch.from_numpy(data["psf"].transpose(2, 1, 0))
        self.assertFalse(keep[0, 0, 0])
        self.assertTrue(keep[0, -1, -1])
        op = VideoBlur(kernel, x.shape[-3:], keep)
        torch.testing.assert_close(op(x), y, atol=2e-6, rtol=1e-5)
        probe = x.detach().requires_grad_()
        # A residual confined to missing entries contributes zero gradient.
        (grad,) = torch.autograd.grad(op(probe), probe, (~keep).expand_as(x).float())
        self.assertEqual(grad.abs().max().item(), 0)
        result, method = correct_output(torch.zeros_like(x), y, op, 0.01, 0)
        self.assertEqual(method, "noiseless_masked_ridge_cg")
        self.assertLess((op(result) - y).norm(), 0.01 * y.norm())

    def test_varying_mask_preserves_holes_and_ignores_missing_values(self):
        keep = torch.tensor([[[True, False]], [[False, True]]])
        op = VideoBlur(torch.ones(1, 1, 1), (2, 1, 2), keep)
        prior = torch.full((1, 3, 2, 1, 2), 0.4)
        y = op(torch.full_like(prior, 0.7))
        smooth, method = correct_output(prior, y, op, 0.01, 0.01)
        self.assertEqual(method, "regularized_cg")
        result, _ = correct_output(prior, y + (~keep).float(), op, 0.01, 0)
        torch.testing.assert_close(op(result), y)
        torch.testing.assert_close(result * ~keep, smooth * ~keep)
        disabled, method = correct_output(prior, y, op, 0, 0)
        self.assertEqual(method, "disabled")
        torch.testing.assert_close(disabled, prior)
