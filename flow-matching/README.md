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

Open [Video Deconvolution](http://127.0.0.1:8766/). Upload a clean MP4 and a PSF NPY, or leave either field empty to use its repository sample. The demo uses the first requested frames and downsizes proportionally to the selected longest side. Supply the PSF for that processed grid. Kernel coefficients are used as supplied. Noise is optional and uses a fixed seed.

The Mac synthesizes the measurement and sends the numerical experiment dataset, including the reference for PSNR, to `micah@100.71.247.112` using the user's existing SSH configuration. The Windows host runs the solver from `D:\micah\flow-matching`. The connection indicator verifies SSH, the model entry point and the detected GPU. The progress bar counts completed sampling steps once Wan starts iterating. Setup and transfer time depend on the remote machine.

The preview shows the clean reference, synthetic measurement and reconstruction. The original measurement values are kept for reconstruction and PSNR, including values outside the preview's display range. Local files are saved under `flow-matching/results/demo/`. Remote jobs use separate folders under `D:\micah\flow-matching\results\demo`. A running job can be followed after refreshing the browser tab while the server stays running. The server handles one reconstruction at a time.
