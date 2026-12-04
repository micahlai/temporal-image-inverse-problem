"""Loopback web UI for local measurement synthesis and remote Wan inference."""
import argparse
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import subprocess
from threading import Lock, Thread
from uuid import uuid4

from flask import Flask, abort, jsonify, request, send_from_directory
import imageio.v2 as imageio
import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(HERE / "static"))
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024**2
app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
HOST = os.environ.get("FLOW_SSH_HOST", "micah@100.71.247.112")
REMOTE = "D:/micah/flow-matching"
OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o",
           "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
RUNS = HERE.parent / "results" / "demo"
SAMPLE = HERE.parents[1] / "og-cpu-implementation/data/pure_conv/dataset.npz"
FILES = {"clean.mp4", "measurement.mp4", "reconstructed.mp4", "reconstructed.npy", "metrics.json"}
JOB = re.compile(r"[a-f0-9]{32}")
STEP = re.compile(r"Step (\d+)/(\d+), measurement RMSE before last correction ([\d.eE+-]+)")
jobs = {}
lock = Lock()


def command(program, *args):
    return subprocess.run([program, *OPTIONS, *args], capture_output=True, text=True, timeout=120)


def checked(program, *args):
    result = command(program, *args)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()[-1800:] or f"{program} failed")
    return result.stdout.strip()


def update(job, **values):
    with lock:
        jobs[job].update(values)


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/ssh")
def ssh_status():
    probe = (f"Set-Location {REMOTE}; "
             "if (!(Test-Path .venv/Scripts/python.exe) -or !(Test-Path model/model_index.json)) "
             "{Write-Output 'Model or environment missing'; exit 2}; "
             "nvidia-smi --query-gpu=name --format=csv,noheader; exit $LASTEXITCODE")
    try:
        result = command("ssh", HOST, probe)
        return jsonify(connected=result.returncode in (0, 2), ready=result.returncode == 0,
                       host=HOST, detail=(result.stdout.strip() or result.stderr.strip())[-350:])
    except (OSError, subprocess.TimeoutExpired) as error:
        return jsonify(connected=False, ready=False, host=HOST, detail=str(error))


def load_kernel(path):
    kernel = np.load(path, allow_pickle=False)
    if not isinstance(kernel, np.ndarray):
        kernel.close()
        raise ValueError("Upload the PSF as a NumPy .npy array.")
    return kernel


def write_preview(path, video, fps):
    height, width = video.shape[:2]
    padding = ((0, height % 2), (0, width % 2), (0, 0))
    with imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p",
                            macro_block_size=1, ffmpeg_log_level="error",
                            output_params=["-movflags", "+faststart"]) as writer:
        for frame in np.moveaxis(video, -1, 0):
            rgb = np.rint(frame.clip(0, 1) * 255).astype(np.uint8)
            writer.append_data(np.pad(rgb, padding, mode="edge"))


def resize_frame(frame, side):
    picture = Image.fromarray(frame)
    picture.thumbnail((side, side), Image.Resampling.LANCZOS)
    return np.asarray(picture)


def synthesize(folder, frame_count, side, noise):
    if (folder / "source.mp4").exists():
        with imageio.get_reader(folder / "source.mp4", format="FFMPEG") as reader:
            fps = float(reader.get_meta_data()["fps"])
            frames = [resize_frame(frame, side) for frame in islice(reader, frame_count)]
        if not frames or not math.isfinite(fps) or fps <= 0:
            raise ValueError("The clean video needs at least one RGB frame and a positive frame rate.")
        clean = np.stack(frames, axis=-1).astype(np.float32) / 255
    else:
        with np.load(SAMPLE, allow_pickle=False) as sample:
            clean, fps = sample["reference"][..., :frame_count], float(sample["fps"])
        if max(clean.shape[:2]) > side:
            frames = [resize_frame(np.rint(frame * 255).astype(np.uint8), side)
                      for frame in np.moveaxis(clean, -1, 0)]
            clean = np.stack(frames, axis=-1) / 255
        clean = clean.astype(np.float32)
    if (folder / "kernel.npy").exists():
        kernel = load_kernel(folder / "kernel.npy")
    else:
        with np.load(SAMPLE, allow_pickle=False) as sample:
            kernel = sample["psf"]
    if (kernel.ndim not in (2, 3) or not kernel.size or not np.isrealobj(kernel)
            or any(size > 256 for size in kernel.shape) or not np.isfinite(kernel).all()):
        raise ValueError("PSF must be a finite H × W or W × H × T array, up to 256 per axis.")
    kernel = kernel.astype(np.float32)
    if not np.isfinite(kernel).all():
        raise ValueError("PSF coefficients exceed float32 range.")
    volume = kernel[:, :, None] if kernel.ndim == 2 else kernel.transpose(1, 0, 2)
    fft_shape = tuple(a + b - 1 for a, b in zip(
        (clean.shape[0], clean.shape[1], clean.shape[3]), volume.shape))
    if math.prod(fft_shape) > 16_000_000:
        raise ValueError("This clip and PSF produce a large convolution grid. Reduce the clip dimensions or kernel support.")
    # FFT crop matches VideoBlur's floor-centered origin for even kernels.
    full = fftconvolve(clean, volume[:, :, None, :], axes=(0, 1, 3))
    h, w, t = (size // 2 for size in volume.shape)
    measurement = full[h:h + clean.shape[0], w:w + clean.shape[1], :, t:t + clean.shape[3]].copy()
    if noise:
        measurement += noise * np.random.default_rng(42).standard_normal(clean.shape, dtype=np.float32)
    if not np.isfinite(measurement).all():
        raise ValueError("The PSF produced a nonfinite measurement.")
    np.savez(folder / "input.npz", measurement=measurement, reference=clean, psf=kernel, fps=fps, noise_std=noise)
    write_preview(folder / "clean.mp4", clean, fps)
    write_preview(folder / "measurement.mp4", measurement, fps)


def run_job(job, settings):
    folder = RUNS / job
    remote_job = f"results/demo/{job}"
    frames, side, steps, corrections, rate, noise = settings
    try:
        synthesize(folder, frames, side, noise)
        update(job, phase="Uploading measurement")
        checked("ssh", HOST, f"Set-Location {REMOTE}; New-Item -ErrorAction Stop -ItemType Directory -Force {remote_job} | Out-Null")
        checked("scp", str(folder / "input.npz"), f"{HOST}:{REMOTE}/{remote_job}/input.npz")
        update(job, phase="Loading Wan on the GPU")
        invoke = (f"Set-Location {REMOTE}; & ./.venv/Scripts/python.exe -u main.py "
                  f"--input {remote_job}/input.npz --model model --output {remote_job}/output "
                  f"--steps {steps} --corrections {corrections} --step-size {rate}; exit $LASTEXITCODE")
        with (folder / "ssh.log").open("w") as log, subprocess.Popen(
            ["ssh", *OPTIONS, HOST, invoke], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
        ) as process:
            tail = []
            for line in process.stdout:
                log.write(line)
                log.flush()
                tail = (tail + [line.strip()])[-12:]
                if match := STEP.search(line):
                    update(job, phase="Reconstructing", step=int(match[1]), rmse=float(match[3]))
            if process.wait():
                raise RuntimeError("\n".join(tail)[-2100:])
        update(job, phase="Downloading results")
        checked("scp", "-r", f"{HOST}:{REMOTE}/{remote_job}/output", str(folder))
        metrics = json.loads((folder / "output/metrics.json").read_text())
        reconstructed = np.load(folder / "output/reconstructed.npy", allow_pickle=False)
        write_preview(folder / "reconstructed.mp4", reconstructed, metrics["fps"])
        update(job, state="done", phase="Complete", metrics=metrics)
    except Exception as error:
        app.logger.exception("Job %s failed", job)
        update(job, state="error", phase="Reconstruction stopped", error=str(error))


@app.post("/api/jobs")
def create_job():
    if request.headers.get("X-Flow-Demo") != "1":
        abort(403)
    try:
        values = [int(request.form.get(key, default)) for key, default in
                  [("frames", 9), ("side", 160), ("steps", 8), ("corrections", 2)]]
        for value, (lower, upper) in zip(values, [(1, 89), (16, 256), (1, 100), (1, 8)]):
            if not lower <= value <= upper:
                raise ValueError
        rate = float(request.form.get("rate", 30))
        noise = float(request.form.get("noise", 0))
        if not (0 < rate <= 300 and 0 <= noise <= 1):
            raise ValueError
    except ValueError:
        return jsonify(error="Check the sampling and clip settings."), 400
    job = uuid4().hex
    with lock:
        if any(item["state"] == "running" for item in jobs.values()):
            return jsonify(error="A GPU job is already running."), 409
        jobs[job] = dict(state="running", phase="Preparing synthetic measurement", step=0,
                         steps=values[2], rmse=None)
    try:
        folder = RUNS / job
        folder.mkdir(parents=True)
        for field, filename in [("clean", "source.mp4"), ("psf", "kernel.npy")]:
            upload = request.files.get(field)
            if upload and upload.filename:
                upload.save(folder / filename)
        Thread(target=run_job, args=(job, (*values, rate, noise)), daemon=True).start()
    except Exception:
        update(job, state="error", phase="Upload failed")
        raise
    return jsonify(id=job), 202


@app.get("/api/jobs/<job>")
def job_status(job):
    with lock:
        state = jobs.get(job)
        if state is not None:
            return jsonify(state)
    if JOB.fullmatch(job):
        path = RUNS / job / "output" / "metrics.json"
        if path.is_file():
            metrics = json.loads(path.read_text())
            return jsonify(state="done", phase="Complete", metrics=metrics,
                           step=metrics["steps"], steps=metrics["steps"])
    abort(404)


@app.get("/runs/<job>/<filename>")
def artifact(job, filename):
    if not JOB.fullmatch(job) or filename not in FILES:
        abort(404)
    folder = RUNS / job
    if (filename not in {"clean.mp4", "measurement.mp4"}
            and (request.args.get("download") == "1" or not (folder / filename).is_file())):
        folder /= "output"
    return send_from_directory(folder, filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    app.run(host="127.0.0.1", port=parser.parse_args().port, threaded=True)
