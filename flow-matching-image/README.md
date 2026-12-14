# Build FlowDPS for a single image

Start with one 768 × 768 RGB image and a 64 × 64 measurement made by averaging 12 × 12 blocks. Your first milestone is to reconstruct a 768 × 768 image whose block averages agree with the observation. Many high-resolution images have the same block averages. The pretrained Stable Diffusion 3.0 Medium model supplies a prior over the missing detail. You write the measurement operator, the latent optimization and the sampling loop yourself. There is no training stage. [FlowDPS, §§3–4 and Algorithm 1](https://arxiv.org/pdf/2503.08136)

## Work through the Python scaffold

Run from `flow-matching-image/`. The four numbered exercises raise `NotImplementedError` until you implement them. The CPU checks need only PyTorch. In this checkout you can use `../flow-matching/.venv/bin/python` in place of `python`.

| Implement in order | Run this check |
|---|---|
| `measurement.py` → `block_average` | `python -m unittest test_workbook.Workbook.test_1_pool` |
| `sampler.py` → `endpoints` | `python -m unittest test_workbook.Workbook.test_2_endpoints` |
| `sampler.py` → `fit_measurement` | `python -m unittest test_workbook.Workbook.test_3_correction` |
| `sampler.py` → `advance` | `python -m unittest test_workbook.Workbook.test_4_advance` |

Then run `python -m unittest -v test_workbook`. The fifth check runs the full sampler with an identity decoder on a 24 × 24 image. Trace the same calls in `sd3.py` to see where the learned velocity and decoder enter.

For the full experiment, install the dependencies in your virtual environment and use an SD3 Medium checkpoint you have access to. Pass a local Diffusers snapshot with `--model` or authenticate to Hugging Face for the default checkpoint. Choose `--device mps` for Apple Silicon or `--device cuda` for NVIDIA.

```sh
python -m pip install -r requirements.txt
python experiment.py reference.png --prompt "a portrait in soft daylight" --device cuda
```

Supply a 768 × 768 image. The driver fixes the observation seed at 0 so you can vary the sampling seed while using the same measurement. In `results/image/`, inspect the PNG preview, the raw BCHW tensors in `tensors.pt`, and the inner residuals, measurement RMSE and reference PSNR in `metrics.json`. Use `--output` to keep separate runs.

## 1. Define the experiment before loading the model

Write a differentiable function `A(image)` using PyTorch tensor operations. For average pooling, use kernel size and stride 12 on a batch shaped (1, 3, 768, 768). Make the measurement once as **y = A(reference) + 0.03 ξ**, with independent standard normal noise ξ in measurement space. Keep y in floating point, including samples outside the display range. Save the reference separately for scoring. The solver should accept y, A, the desired output dimensions, a prompt and a random seed. It never needs the reference.

Use one documented intensity convention throughout. A practical choice is RGB in [−1, 1] for the reference and raw VAE decoder output, with 0.03 expressed in those units. The paper gives the noise standard deviation without specifying the intensity convention. A factor-of-two range change affects both the noise level and the gradient. Convert to display RGB only when exporting images.

| Task in §4.2 | What A does | Measurement at 768 × 768 |
|---|---|---|
| Average-pool super-resolution | Average nonoverlapping 12 × 12 blocks | 64 × 64 RGB |
| Bicubic super-resolution | Resize down by 12 with bicubic interpolation | 64 × 64 RGB |
| Gaussian deblurring | Convolve each channel with a normalized 61 × 61 Gaussian, standard deviation 3 pixels | 768 × 768 RGB |
| Motion deblurring | Convolve each channel with a normalized 61 × 61 motion kernel, intensity 0.5 | 768 × 768 RGB |

Add the other operators after pooling works. Record bicubic antialiasing, coordinate alignment, blur boundary handling and the motion kernel generator. Intensity 0.5 alone does not uniquely define a trajectory. Save the actual kernel and reuse it for simulation and reconstruction. A constant image should survive each normalized operator in the interior.

## 2. Give the solver two model operations

Load the pretrained SD3.0 Medium transformer, its matching text encoders, tokenizer set and VAE. Put the modules in evaluation mode and freeze their weights. For a Diffusers implementation the upstream checkpoint is [stabilityai/stable-diffusion-3-medium-diffusers](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers).

- **Velocity** takes the noisy latent, model timestep and cached conditioning, and returns a tensor of the same shape. Use SD3's prompt encoder once for the empty and positive prompt, retaining both token embeddings and pooled projections. Evaluate both conditions at the same latent and time. Combine their predictions as v = v_empty + 2(v_prompt − v_empty). This operation can run with gradients disabled.
- **Decode** maps a clean estimate in transformer latent coordinates to RGB. With the Diffusers SD3 VAE, pass latent / scaling_factor + shift_factor to the decoder, reading both constants from the checkpoint configuration. Keep this path differentiable during data consistency. Image postprocessing, clipping, conversion to PIL and quantization belong outside the loss.

For the main experiments the paper uses category-specific face prompts for FFHQ and AFHQ, and extracts DIV2K prompts from degraded measurements with DAPE. For the first pooling experiment, supply a short manual prompt and record it. To compare DIV2K results with the paper, implement the measurement-derived conditioning as a separate preprocessing step.

## 3. Write one FlowDPS step

Use the SD3 flow-matching Euler timestep schedule with shift 4.0 and 28 model evaluation timesteps. Initialize z with independent standard normal entries in transformer latent coordinates. At 768 × 768 the SD3 Medium latent is (1, 16, 96, 96). For each model timestep read two adjacent schedule entries, **s** for the current noise level and **r** for the next, with the last r equal to zero. Pass the scheduler's matching model timestep to the transformer. The following equations use normalized sigmas in [0, 1].

1. **Split the current latent.** Evaluate guided velocity v once. Estimate the clean endpoint as c = z − s v and the noise endpoint as n = z + (1 − s)v. Both estimates come from the same unmodified z. Their interpolation (1 − s)c + s n must recover z.
2. **Fit the clean endpoint to y.** Start a fresh optimization variable u at a detached copy of c. Decode u, apply A, and compute the residual A(decode(u)) − y. Take three gradient descent steps of size 15 with respect to u. Recompute the decode, residual and gradient after each update that precedes another step. Detach between updates. This requires gradients through the decoder and A, while transformer predictions and model parameters stay fixed.
3. **Blend the correction.** Set c_guided = (1 − s)c + s u. The optimizer's correction receives greater weight early in the trajectory.
4. **Refresh the noise endpoint.** Draw a fresh independent standard normal tensor ε with the shape of z. Set n_new = √r n + √(1 − r) ε. Use the next sigma here. The square roots keep the sum of squared noise coefficients equal to one.
5. **Advance once.** Set z = (1 − r)c_guided + r n_new. This assignment completes the outer step. Applying a scheduler Euler update afterward would advance twice. When r = 0 the output is exactly c_guided. Decode that final latent to obtain the reconstruction.

**Choosing the scalar loss matters.** For a literal reading of Algorithm 1, line 7, start with the Euclidean norm of the flattened residual for one image. Equation 37 derives the Gaussian negative log likelihood using the squared norm divided by twice the noise variance. These objectives share a minimizer, but their gradients have different magnitudes. Three finite steps at learning rate 15 make that distinction observable. Record the exact reduction you use and log the norm before and after each inner step. A pixelwise mean-squared loss silently introduces a measurement-size-dependent scale. [Algorithm 1, Eq. 37 and appendix §8](https://arxiv.org/pdf/2503.08136)

## 4. Check the implementation in stages

| Check | Expected observation |
|---|---|
| Pool a hand-made image with one bright 12 × 12 block aligned to the pooling grid | Exactly one measurement pixel per affected channel has that block's value. |
| Use arbitrary tensors for z and v, bypass the correction, and retain the original noise endpoint | The outer update equals z + (r − s)v. This catches sign errors before loading SD3. |
| Set r to zero and change the random seed for that step | The output is identical. |
| At a fixed clean latent, compare an autograd directional derivative of the loss with a centered finite difference | The sign and magnitude should agree within numerical precision. Use float32 and probe several perturbation sizes. |
| Reconstruct the noisy pooled measurement with a fixed seed | Log the measurement residual at each inner step and inspect A(reconstruction) beside y. Also inspect the full reconstruction beside the held-out reference. A small residual alone cannot validate fine detail. |

Keep the first run to four pieces: an operator, an SD3 adapter exposing velocity and decode, a sampler that accepts those operations, and an experiment driver that generates y and scores the result. This division lets you verify the sampler algebra with small tensors and isolate model integration errors later. For a larger reproduction, the paper reports PSNR, SSIM, LPIPS and FID on 1,000 AFHQ images, 1,000 FFHQ images and 800 DIV2K images. Reserve FID for a collection of reconstructions. [Experimental setup and Table 1](https://arxiv.org/pdf/2503.08136)
