"""Generate a noisy observation, reconstruct from it, then score the result."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from measurement import prepare_observation
from sampler import reconstruct


def read_reference(path):
    with Image.open(path) as source:
        if source.size != (768, 768):
            raise ValueError("Supply a 768 x 768 reference image")
        rgb = np.array(source.convert("RGB"))
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1


DEFAULT_MODEL = "stabilityai/stable-diffusion-3-medium-diffusers"


def preview(tensor):
    rgb = ((tensor[0].permute(1, 2, 0).cpu() + 1) * 127.5).round().clamp(0, 255).byte()
    return Image.fromarray(rgb.numpy())


def run(reference, prior, checkpoint, device, seed, steps, task="inpainting", missing_percent=50):
    if not 1 <= steps <= 100:
        raise ValueError("Choose 1 to 100 sampling steps")
    y, operator = prepare_observation(reference, task, missing_percent)
    if prior == "sd3":
        from sd3 import SD3
        model = SD3(checkpoint, device)
    elif prior == "smooth":
        from smooth_prior import SmoothPrior
        model = SmoothPrior()
    else:
        raise ValueError("Unknown prior")

    image, history = reconstruct(model, y.to(device), operator,
                                 model.latent_shape(768, 768), model.schedule(steps), seed)
    image = image.cpu()
    residual = operator(image) - y
    observed_count = operator(torch.ones_like(image)).sum().item()
    rmse = (residual.square().sum().item() / observed_count) ** 0.5 if observed_count else None
    mse = (image - reference).square().mean().item()
    if not ((rmse is None or math.isfinite(rmse)) and math.isfinite(mse)):
        raise RuntimeError("Sampling produced nonfinite values. Try running on CPU.")
    metrics = dict(prior=prior, task=task,
                   model=checkpoint if prior == "sd3" else "smooth", seed=seed,
                   steps=steps, device=device, measurement_seed=0,
                   inner_l2_before_updates=history, measurement_rmse=rmse,
                   reference_psnr_db=10 * math.log10(4 / mse) if mse else "infinity")
    if task in ("inpainting", "center-box"):
        metrics["missing_percent"] = missing_percent
    if task == "inpainting":
        metrics["mask_seed"] = 1
    return y, image, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--prior", choices=["sd3", "smooth"], default="sd3")
    parser.add_argument("--task", choices=["inpainting", "center-box", "pooling"], default="inpainting")
    parser.add_argument("--missing-percent", type=float, default=50)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--output", default=Path("results/image"), type=Path)
    args = parser.parse_args()

    reference = read_reference(args.image)
    y, image, metrics = run(reference, args.prior, args.model,
                            args.device, args.seed, args.steps, args.task, args.missing_percent)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"measurement": y, "reconstruction": image}, args.output / "tensors.pt")
    preview(image).save(args.output / "reconstruction.png")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Measurement RMSE {metrics['measurement_rmse']}   Reference PSNR {metrics['reference_psnr_db']} dB")


if __name__ == "__main__":
    main()
