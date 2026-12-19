# Build FlowDPS for a single image

Reconstruct a 768 × 768 RGB image from randomly retained pixels. FlowDPS combines a flow prior with a measurement correction at each sampling step. The default observation hides 50% of pixel locations. Block-average super-resolution is also available. [FlowDPS](https://arxiv.org/abs/2503.08136)

## Run the local app

From `flow-matching-image/`, run the following in a Python virtual environment.

```sh
python -m pip install -r requirements.txt
python webapp.py
```

Open [the local imaging lab](http://127.0.0.1:8767). Run the included Bloom sample or upload a photo. The app center-crops uploads to 768 × 768. Select **Centered box inpainting** to hide a square in the middle of the image. Set **Pixels hidden** from 0% to 100% and run the reconstruction. The reference, measurement and result appear side by side. RMSE uses observed channel values and PSNR uses the full held-out reference. At 100% hidden, the prior supplies the entire reconstruction and measurement RMSE is undefined.

The default **Smooth Gaussian** prior runs offline on CPU. Its analytic velocity and bicubic decoder give a smooth baseline through the same FlowDPS loop. Choose **Stable Diffusion 3 Medium** for a learned image prior guided by the observation. This requires Hugging Face access to the checkpoint and sufficient memory. You can point the server to a downloaded Diffusers snapshot with `FLOWDPS_MODEL=/path/to/snapshot python webapp.py`. SD3 uses CUDA, MPS or CPU according to availability.

## Command line

```sh
python experiment.py static/bloom.jpg --prior smooth
python experiment.py reference.png --task center-box --missing-percent 25 --device cuda
python -m unittest -v test_workbook
```

The CLI expects a 768 × 768 image and defaults to SD3. It saves raw tensors, a reconstruction PNG and metrics in `results/image/`. The measurement seed is fixed at 0. Use `--seed` to change the sampled reconstruction and `--output` to keep separate runs.

## 1. Define the experiment before loading the model

For inpainting the forward operator is **A(x) = M ⊙ x**. A fixed random permutation (seed 1) hides the requested percentage of pixel locations, rounded to the nearest pixel. For `--task center-box`, the requested percentage controls the box area. At 25% on a 768 × 768 image, the centered square is 384 × 384. Side lengths are rounded to whole pixels. Both masks are shared across RGB channels. The observation is **y = M ⊙ (reference + 0.03 ξ)**. Applying the same mask to every decoded prediction makes the loss independent of the missing pixels. Numerical zeros display as mid-gray in the measurement preview.

With `--task pooling`, the operator averages nonoverlapping 12 × 12 blocks and adds noise on the resulting 64 × 64 grid.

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

- **Velocity** takes the current latent and model timestep. Encode the empty string once with SD3’s text encoders to obtain the token embeddings and pooled projection the transformer expects. Use one velocity prediction per step with these fixed embeddings. The observation enters the sampler through the decoder and measurement loss.
- **Decode** maps a clean estimate in transformer latent coordinates to RGB. With the Diffusers SD3 VAE, pass latent / scaling_factor + shift_factor to the decoder, reading both constants from the checkpoint configuration. Keep this path differentiable during data consistency. Image postprocessing, clipping, conversion to PIL and quantization belong outside the loss.

The published benchmarks use text conditioning and a classifier-free guidance scale of 2. This app implements the prompt-free case of Algorithm 1, where both conditions equal the empty embedding and the guidance difference is zero. [FlowDPS §4.1 and Algorithm 1](https://arxiv.org/html/2503.08136v1)

## 3. Write one FlowDPS step

Use the SD3 flow-matching Euler timestep schedule with shift 4.0 and 28 model evaluation timesteps. Initialize z with independent standard normal entries in transformer latent coordinates. At 768 × 768 the SD3 Medium latent is (1, 16, 96, 96). For each model timestep read two adjacent schedule entries, **s** for the current noise level and **r** for the next, with the last r equal to zero. Pass the scheduler's matching model timestep to the transformer. The following equations use normalized sigmas in [0, 1].

1. **Split the current latent.** Evaluate the empty-conditioned velocity v once. Estimate the clean endpoint as c = z − s v and the noise endpoint as n = z + (1 − s)v. Both estimates come from the same unmodified z. Their interpolation (1 − s)c + s n must recover z.
2. **Fit the clean endpoint to y.** Start a fresh optimization variable u at a detached copy of c. Decode u, apply A, and compute the residual A(decode(u)) − y. Take three gradient descent steps of size 15 with respect to u. Recompute the decode, residual and gradient after each update that precedes another step. Detach between updates. This requires gradients through the decoder and A, while transformer predictions and model parameters stay fixed.
3. **Blend the correction.** Set c_guided = (1 − s)c + s u. The optimizer's correction receives greater weight early in the trajectory.
4. **Refresh the noise endpoint.** Draw a fresh independent standard normal tensor ε with the shape of z. Set n_new = √r n + √(1 − r) ε. Use the next sigma here. The square roots keep the sum of squared noise coefficients equal to one.
5. **Advance once.** Set z = (1 − r)c_guided + r n_new. This assignment completes the outer step. Applying a scheduler Euler update afterward would advance twice. When r = 0 the output is exactly c_guided. Decode that final latent to obtain the reconstruction.

**Choosing the scalar loss matters.** The implemented inner loss is the Euclidean norm of the flattened measurement residual. Equation 37 derives the Gaussian negative log likelihood using the squared norm divided by twice the noise variance. These objectives share a minimizer, but their gradients have different magnitudes. Three finite steps at learning rate 15 make that distinction observable. Record the exact reduction you use and log the norm before and after each inner step. A pixelwise mean-squared loss silently introduces a measurement-size-dependent scale. [Algorithm 1, Eq. 37 and appendix §8](https://arxiv.org/pdf/2503.08136)

## 4. Check the implementation in stages

| Check | Expected observation |
|---|---|
| Pool a hand-made image with one bright 12 × 12 block aligned to the pooling grid | Exactly one measurement pixel per affected channel has that block's value. |
| Use arbitrary tensors for z and v, bypass the correction, and retain the original noise endpoint | The outer update equals z + (r − s)v. This catches sign errors before loading SD3. |
| Set r to zero and change the random seed for that step | The output is identical. |
| At a fixed clean latent, compare an autograd directional derivative of the loss with a centered finite difference | The sign and magnitude should agree within numerical precision. Use float32 and probe several perturbation sizes. |
| Reconstruct the noisy pooled measurement with a fixed seed | Log the measurement residual at each inner step and inspect A(reconstruction) beside y. Also inspect the full reconstruction beside the held-out reference. A small residual alone cannot validate fine detail. |

Keep the first run to four pieces: an operator, an SD3 adapter exposing velocity and decode, a sampler that accepts those operations, and an experiment driver that generates y and scores the result. This division lets you verify the sampler algebra with small tensors and isolate model integration errors later. For a larger reproduction, the paper reports PSNR, SSIM, LPIPS and FID on 1,000 AFHQ images, 1,000 FFHQ images and 800 DIV2K images. Reserve FID for a collection of reconstructions. [Experimental setup and Table 1](https://arxiv.org/pdf/2503.08136)
