"""Reconstruct a measured video with Wan and latent FlowDPS."""
import argparse
import json
import math
import time
import sys
from pathlib import Path

import numpy as np
import torch

from solver import VideoBlur, reconstruct, correct_output
from wan import DEFAULT_MODEL, WanPrior

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "torch-implementation"))
sys.path.append(str(HERE / "shared"))
from video_io import read_video, write_video


def main(argv=None, get_prior=WanPrior):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Repository dataset.npz (H,W,C,T) or measured RGB MP4")
    parser.add_argument("--kernel", type=Path, help="Override PSF with a W,H,T .npy kernel")
    parser.add_argument("--model", type=Path, default=(HERE / "model" if (HERE / "model/model_index.json").is_file() else DEFAULT_MODEL))
    parser.add_argument("--output", type=Path, default=Path("results/wan"))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--corrections", type=int, default=3)
    parser.add_argument("--step-size", type=float, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--guidance", type=float, default=2)
    parser.add_argument("--consistency-weight", type=float, default=0.01,
                        help="Final spatial/temporal smoothness weight (Wan anchor = 0.1 times weight, 0 disables refinement)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.consistency_weight) or args.consistency_weight < 0:
        parser.error("Consistency weight must be finite and nonnegative")
    if min(args.steps, args.corrections) < 1 or not math.isfinite(args.step_size) or args.step_size <= 0:
        parser.error("Steps, corrections, and step size must be positive and finite")
    if not math.isfinite(args.guidance):
        parser.error("Guidance must be finite")
    device = "cuda" if torch.cuda.is_available() else "mps"
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("A CUDA or Apple MPS GPU is required")
    print(f"Reconstructing on {device}", flush=True)
    keep = None
    mask_options = None
    noise_std = None
    if args.input.suffix.lower() == ".mp4":
        if args.kernel is None:
            parser.error("Measured MP4 input requires --kernel")
        measurement, fps, _ = read_video(args.input)
        reference = None
    else:
        with np.load(args.input, allow_pickle=False) as data:
            measurement = data["measurement"]
            if "keep_mask" in data:
                keep = data["keep_mask"]
                mask_options = json.loads(str(data["mask_options"])) if "mask_options" in data else {}
            reference = data["reference"] if "reference" in data else None
            fps = float(data["fps"])
            if "noise_std" in data and args.kernel is None:
                noise_std = float(data["noise_std"])
            if args.kernel is None:
                kernel = data["psf"]
    if args.kernel is not None:
        kernel = np.load(args.kernel, allow_pickle=False)
    if measurement.ndim != 4 or measurement.shape[2] != 3 or min(measurement.shape) < 1:
        parser.error("Expected a nonempty H,W,3,T measurement")
    if not np.isrealobj(measurement) or not np.isfinite(measurement).all() or not math.isfinite(fps) or fps <= 0:
        parser.error("Invalid measurement or frame rate")
    if reference is not None and (reference.shape != measurement.shape or not np.isfinite(reference).all()):
        parser.error("Reference must match measurement shape and be finite")
    if kernel.ndim not in (2, 3) or not np.isrealobj(kernel):
        parser.error("Expected an H,W spatial PSF or a W,H,T volume")
    kernel = kernel[None] if kernel.ndim == 2 else kernel.transpose(2, 1, 0)
    y = torch.from_numpy(measurement.transpose(2, 3, 0, 1).copy()).unsqueeze(0).to(device, torch.float32)
    if keep is not None:
        h, w, _, t = measurement.shape
        if keep.dtype != np.bool_ or keep.shape not in ((h,w,1), (h,w,t)) or not keep.any():
            parser.error("Expected a nonempty boolean H,W,1 or H,W,T observation mask")
        keep = torch.from_numpy(keep.transpose(2,0,1).copy()).to(device)
        y = y * keep
    blur = VideoBlur(torch.tensor(kernel.copy(), device=device, dtype=torch.float32), y.shape[-3:], keep)
    started = time.perf_counter()
    prior = get_prior(args.model, args.prompt, args.guidance)
    if y.is_cuda:
        torch.cuda.synchronize()
    loaded = time.perf_counter()
    x, history = reconstruct(prior, y, blur, steps=args.steps, corrections=args.corrections,
                             step_size=args.step_size, seed=args.seed)
    observed = blur.observed_count(y)
    sampler_rmse = ((blur(x) - y).square().sum() / observed).sqrt().item()
    sampled = time.perf_counter()
    del prior
    x, correction = correct_output(x, y, blur, args.consistency_weight, noise_std)
    result = x[0].permute(2, 3, 0, 1).contiguous().cpu().numpy()
    rmse = ((blur(x) - y).square().sum() / observed).sqrt().item()
    if not math.isfinite(rmse):
        raise FloatingPointError("Nonfinite final residual")
    timings = dict(model_load=loaded - started, sampling=sampled - loaded,
                   correction=time.perf_counter() - sampled)
    report = dict(vars(args), timings_seconds=timings, device=device, shape=list(result.shape), fps=fps,
                  correction=correction, noise_std=noise_std, measurement_rmse=rmse, sampler_measurement_rmse=sampler_rmse, history=history)
    if keep is not None:
        report.update(mask=mask_options, missing_percent=100 * (1 - observed / y.numel()),
                      forward_operator="mask_after_convolution")
    if reference is not None:
        for name, video in [("measurement", measurement), ("reconstruction", result)]:
            mse = np.mean(np.square(video - reference, dtype=np.float64))
            report[name + "_psnr_db"] = float(-10 * np.log10(mse)) if mse else "Infinity"
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "reconstructed.npy", result)
    write_video(args.output / "reconstructed.mp4", result, fps)
    (args.output / "metrics.json").write_text(json.dumps(report, default=str, indent=2, allow_nan=False))
    print(f"Saved {args.output}, final measurement RMSE {rmse:.6g}")


if __name__ == "__main__":
    main()
