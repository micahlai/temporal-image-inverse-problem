"""Generate a noisy observation, reconstruct from it, then score the result."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from measurement import block_average, observe
from sampler import reconstruct


def read_reference(path):
    with Image.open(path) as source:
        if source.size != (768, 768):
            raise ValueError("Supply a 768 x 768 reference image")
        rgb = np.array(source.convert("RGB"))
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", default="stabilityai/stable-diffusion-3-medium-diffusers")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--output", default=Path("results/image"), type=Path)
    args = parser.parse_args()

    reference = read_reference(args.image)
    y = observe(reference, torch.Generator().manual_seed(0))
    from sd3 import SD3

    model = SD3(args.model, args.prompt, args.device)
    image, history = reconstruct(model, y.to(args.device), block_average,
                                 model.latent_shape(768, 768), model.schedule(28), args.seed)
    image = image.cpu()
    rmse = (block_average(image) - y).square().mean().sqrt().item()
    mse = (image - reference).square().mean().item()
    psnr = 10 * math.log10(4 / mse) if mse else float("inf")

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"measurement": y, "reconstruction": image}, args.output / "tensors.pt")
    rgb = ((image[0].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).byte()
    Image.fromarray(rgb.numpy()).save(args.output / "reconstruction.png")
    metrics = dict(prompt=args.prompt, model=args.model, seed=args.seed, measurement_seed=0,
                   inner_l2_before_updates=history, measurement_rmse=rmse,
                   reference_psnr_db=psnr if mse else "infinity")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Measurement RMSE {rmse:.5f}   Reference PSNR {psnr:.2f} dB")


if __name__ == "__main__":
    main()
