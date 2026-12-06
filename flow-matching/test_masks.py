"""Regression tests for the saved observation operator used by the demo."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from demo.app import app, synthesize
from demo.masks import make_mask
from demo.psf import generate_psf
from solver import VideoBlur, correct_output


class MaskTest(unittest.TestCase):
    def test_export_and_combined_frame_mask(self):
        client = app.test_client()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for shape in ("box", "cylinder", "sphere"):
                response = client.get(
                    f"/api/psf.npz?shape={shape}&width=7&height=5&time=3"
                )
                self.assertEqual(response.status_code, 200)
                (folder / "kernel.npy").write_bytes(response.data)
                response.close()
                with np.load(folder / "kernel.npy") as data:
                    kernel = data["psf"]
                self.assertEqual(kernel.shape, (7, 5, 3))
                self.assertAlmostEqual(float(kernel.sum()), 1, places=6)
                np.testing.assert_array_equal(kernel, kernel[::-1, ::-1, ::-1])
            options = dict(
                kind="noise",
                percent=25,
                changing=False,
                box=None,
                seed=2,
                frame_percent=40,
            )
            synthesize(folder, 5, 32, 0, options)
            with np.load(folder / "input.npz") as data:
                keep = data["keep_mask"]
                removed = data["removed_frames"]
                self.assertEqual(len(removed), 2)
                self.assertEqual(keep.shape[-1], 5)
                np.testing.assert_array_equal(
                    np.flatnonzero(~keep.any((0, 1))), removed
                )
                self.assertFalse(data["measurement"][..., removed].any())
                self.assertAlmostEqual(keep.mean(), 0.45, places=2)
                np.testing.assert_array_equal(data["psf"], kernel)

    def test_signed_lags_and_zero_width(self):
        clip = torch.arange(7, dtype=torch.float32).view(1, 1, 7, 1, 1)
        for center in (-2, 0, 2):
            kernel = generate_psf("box", 1, 1, 0, center)
            op = VideoBlur(torch.from_numpy(kernel.T.copy()), (7, 1, 1))
            expected = torch.roll(clip, center, dims=2)
            if center < 0:
                expected[:, :, center:] = 0
            elif center > 0:
                expected[:, :, :center] = 0
            torch.testing.assert_close(op(clip), expected)
        for center in (-2, 2):
            taps = generate_psf("box", 1, 1, 5, center).ravel()
            np.testing.assert_array_equal(np.flatnonzero(taps) - len(taps)//2, np.arange(center-2, center+3))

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
        self.assertEqual(method, "ridge_cg")
        self.assertLess((op(result) - y).norm(), 0.01 * y.norm())

    def test_varying_mask_preserves_holes_and_ignores_missing_values(self):
        keep = torch.tensor([[[True, False]], [[False, True]]])
        op = VideoBlur(torch.ones(1, 1, 1), (2, 1, 2), keep)
        prior = torch.full((1, 3, 2, 1, 2), 0.4)
        y = op(torch.full_like(prior, 0.7))
        smooth, method = correct_output(prior, y, op, 0.01, 0.01)
        self.assertEqual(method, "ridge_cg")
        result, _ = correct_output(prior, y + (~keep).float(), op, 0.01, 0)
        torch.testing.assert_close(op(result), y)
        torch.testing.assert_close(result * ~keep, smooth * ~keep)
        disabled, method = correct_output(prior, y, op, 0, 0)
        self.assertEqual(method, "disabled")
        torch.testing.assert_close(disabled, prior)
