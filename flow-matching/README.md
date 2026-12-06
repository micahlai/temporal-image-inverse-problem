# Video deconvolution with Wan and FlowDPS

## Windows RTX 4060

On the SSH host, the project is self-contained under `D:\micah\flow-matching`. In PowerShell:

```powershell
cd D:\micah\flow-matching
.\.venv\Scripts\python.exe -m unittest test_solver
.\.venv\Scripts\python.exe main.py --input data/dataset.npz --steps 8 --corrections 2 --output results/smol_noise
```

CUDA is selected automatically. The program reads the local Diffusers snapshot from `model`. To recreate the environment with Python 3.13, create `.venv`, install `torch==2.10.0` from the PyTorch cu128 wheel index, then install `requirements.txt`. The text encoder runs once on CPU so that it fits in system RAM. The transformer, VAE and blur run on the GPU. Autograd can store saved tensors in host memory during measurement correction.

## Apple Silicon

Run from this directory on a Mac with MPS-enabled PyTorch. The local environment on this device is ready at `.venv/bin/python`. To recreate it in a fresh checkout, use Python 3.11 and install `requirements.txt` in a virtual environment.

```sh
.venv/bin/python main.py \
  --input ../og-cpu-implementation/data/smol_noise/dataset.npz \
  --steps 8 --corrections 2 --output results/smol_noise
```

The default model is the local Hugging Face cache for Wan-AI/Wan2.1-T2V-1.3B-Diffusers. Use `--model` to select a particular snapshot. All components load offline. An empty prompt uses the learned empty-text embedding. Set `--prompt` and `--guidance` for classifier-free guidance.

## Measurement and kernel

NPZ inputs contain a floating-point `measurement` in repository order (height, width, RGB channel, frame), scalar `fps`, and `psf`. Intensities use the repository's unit-range signal scale. Signed and out-of-range noisy measurements are preserved. An optional aligned `reference` supplies end-of-run PSNR. A measured MP4 can also be supplied with a kernel at its decoded resolution.

```sh
.venv/bin/python main.py --input measured.mp4 --kernel kernel.npy --output results/experiment
```

A **3D PSF on disk uses (width, height, time)**. A **2D PSF uses (height, width)** for compatibility with existing datasets. Both the NPZ field and the optional NPY override follow these conventions. The operator applies the same kernel to each RGB channel. It performs linear convolution with zero extension on every axis and takes the same-size crop starting at each kernel dimension divided by two (rounded down). Supply the calibrated kernel in measurement-grid units with its intended gain. Changing the kernel assumes the measurements were acquired with that kernel.

## Sampling

Each Wan velocity prediction yields a clean latent estimate and a noise endpoint. Inner gradient steps refine the clean latent through Wan's differentiable decoder and the 3D measurement operator. The correction is blended with weight sigma. The next noise endpoint mixes predicted and fresh noise with weights sqrt(next sigma) and sqrt(1 − next sigma). The solver follows Algorithm 1 with Wan's checkpoint flow shift of 3. [FlowDPS paper](https://arxiv.org/html/2503.08136v1#S3.SS4)

The inner loop minimizes the Euclidean measurement residual, whose minimizers coincide with the squared residual in Algorithm 1. Its gradient magnitude and the effect of `--step-size` depend on clip content, dimensions, and PSF gain. `--corrections` sets inner gradient steps per velocity prediction. The default is three. `--steps` sets the number of velocity predictions with an empty prompt. The transformer and VAE run in bfloat16 on the GPU. Endpoint arithmetic, residuals and FFTs use float32. The solver samples a single joint latent volume, rounds model dimensions up to Wan's patch and causal-frame grid, then crops decoded predictions to the observed grid **before** applying the blur. For clips requiring more than four latent frames, gradient checkpointing recomputes causal decoder chunks during the backward pass. It preserves the shared temporal state and gradients across chunks. GPU memory usage grows with clip size.

## Results and checks

Each output directory contains the reconstructed float32 array in input layout, an MP4 preview at the source frame rate, and `metrics.json` with sampler settings, per-correction measurement RMSE, final measurement RMSE, and PSNR when a reference is available. The MP4 is a lossy preview. Metrics use the numerical arrays. The sampler uses the measurement and PSF for guidance.

```sh
.venv/bin/python -m unittest test_solver
```

## Local web demo

Start the loopback app on the Mac from the repository root.

```sh
flow-matching/.venv/bin/python -m pip install -r flow-matching/demo/requirements.txt
flow-matching/.venv/bin/python flow-matching/demo/app.py
```

Open [Video Deconvolution](http://127.0.0.1:8766/). Upload a clean MP4 and a PSF NPY or NPZ, or leave either field empty to use its repository sample. The demo uses the first requested frames and downsizes proportionally to the selected longest side. Supply the PSF for that processed grid. Kernel coefficients are used as supplied. Noise variance is specified in squared unit-range intensities. After blur, independent zero-mean Gaussian samples with that variance are added using a fixed seed. A variance of zero disables noise. The Active jobs panel lists running jobs from all tabs on this demo server and links to each progress view.

The standalone [3D PSF generator](http://127.0.0.1:8766/psf) exports a normalized box, cylinder or sphere as an NPZ with a `psf` array in width, height, time order. Size each axis independently. The cylinder extends along time. Unequal sphere dimensions produce an ellipsoid. A width of zero selects one time slice. With center zero this applies only spatial blur. For N active slices the first lag is center − floor(N/2). A negative lag uses a future frame, making the shutter noncausal. For example, width 5 and center +2 use the current frame and four past frames. The exported array includes zero padding so its middle index represents lag zero.

**Remove random frames** hides whole measurements after convolution and combines with any spatial mask. The saved `removed_frames` indices are zero-based. The clip retains its original length and frame rate. Positive percentages round to the nearest whole frame, with at least one frame removed and one retained.

**Inpainting.** Select Random pixels, Perlin noise, or Box and enter the percentage of pixels to hide. For a box, entering a percentage centers it, or you can drag a rectangle on the first frame. Masks are shared across RGB channels and frames by default. Random and Perlin masks can also vary by frame. Select **Skip blur** to test pure inpainting.

The capture applies the PSF, adds measurement noise, and discards masked samples. Each masked job saves the PSF and exact boolean `keep_mask` in `input.npz` on both hosts. Its axes are height, width, time, with a singleton time axis for a fixed mask. True marks an observed pixel. Download the bundle from the result page or pass it directly to `main.py --input`. The solver reports measurement RMSE on observed samples and reconstruction PSNR over the whole clean clip.

The Mac synthesizes the measurement and sends the numerical experiment dataset, including the reference for PSNR, to `micah@100.71.247.112` using the user's existing SSH configuration. The Windows host runs the solver from `D:\micah\flow-matching`. The connection indicator verifies SSH, the model entry point and the detected GPU. The progress bar counts completed sampling steps once Wan starts iterating. Setup and transfer time depend on the remote machine.

The preview shows the clean reference, synthetic measurement and reconstruction. The original measurement values are kept for reconstruction and PSNR, including values outside the preview's display range. Local files are saved under `flow-matching/results/demo/`. Remote jobs use separate folders under `D:\micah\flow-matching\results\demo`. Each job runs in a separate local worker that holds the SSH connection and saves its progress to disk. Restarting the web server restores links to active and previous jobs. The server handles one reconstruction at a time. Web jobs reuse a Windows worker that keeps the transformer, VAE and empty-prompt embedding on the GPU between runs, including across web server restarts. Select **Unload Wan** while the worker is idle to release the model. The next job loads it again. Direct CLI runs still release the model on exit.

### Temporal shutter reconstruction

The web selector and CLI flag `--temporal-solver` accept four modes. The CLI flag overrides the choice saved in the job NPZ.

- `auto` uses minimum acceleration for unmasked, known-noiseless 1 × 1 × T shutters with T > 1 and correction enabled. Otherwise it uses the standard pipeline.
- `acceleration` skips Wan. It fits the shutter measurements by pseudoinverse, then minimizes squared second differences of each pixel’s brightness in the temporal null space.
- `wan` runs the standard reconstruction and keeps its component in the temporal null space. The measurements determine the other components.
- `standard` runs the existing Wan pipeline.

Both temporal modes use the same zero padding and centered crop as synthesis, then clip RGB to [0,1]. Metrics report the shutter rank and actual sampling step count. The two modes agree for full-rank shutters.

### Final measurement correction

The standard Wan path finishes all latent sampling steps and decodes the video.
A separate pixel-space solve then uses the same forward operator A for spatial,
temporal and full 3D convolution, including any observation mask. Its adjoint
applies the mask, reverses the crop and correlates with the kernel.

First, up to 40 iterations form a Wan-guided anchor by fitting the data with
spatial and temporal first-difference smoothing. This interpolates missing regions.
For known noise levels, the final solve minimizes

`||Ax - y||² + ridge ||x - anchor||²`

in float64, then clips to the RGB range. No clean reference enters either solve.
Set **Final CG iteration limit** in Advanced settings or use `--cg-iterations`
(default 2000). The solver can converge earlier. Metrics record the actual
iteration count and ridge coefficient under `correction_stats`.

At the default consistency weight of 0.01, ridge is
`1e-11 * sum(abs(kernel))² + noise_variance / 0.2²`.
The 0.2 anchor uncertainty is a heuristic in unit-range intensity. Changing the
consistency weight scales both terms proportionally. Unknown noise levels
retain the conservative anchor. A consistency weight of zero disables correction.
The specialized temporal modes bypass the final ridge solve.
