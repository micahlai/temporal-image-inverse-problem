"""Loopback web UI for local measurement synthesis and remote Wan inference."""
import argparse
from io import BytesIO
import fcntl
import sys
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import subprocess
from threading import Lock
from uuid import uuid4

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
import imageio.v2 as imageio
import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

if __package__:
    from .masks import make_mask, drop_frames
    from .psf import generate_psf
else:
    from masks import make_mask, drop_frames
    from psf import generate_psf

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
FILES = {"input.npz", "clean.mp4", "measurement.mp4", "reconstructed.mp4", "reconstructed.npy", "metrics.json"}
JOB = re.compile(r"[a-f0-9]{32}")
STEP = re.compile(r"Step (\d+)/(\d+), measurement RMSE before last correction ([\d.eE+-]+)")
lock = Lock()


def command(program, *args):
    return subprocess.run([program, *OPTIONS, *args], capture_output=True, text=True, timeout=120)


def checked(program, *args):
    result = command(program, *args)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()[-1800:] or f"{program} failed")
    return result.stdout.strip()


def update(job, **values):
    path = RUNS / job / "status.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    state.update(values)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state))
    temp.replace(path)


def saved_status(folder):
    path = folder / "status.json"
    if path.is_file():
        state = json.loads(path.read_text())
        if state["state"] != "running":
            return state
        with (folder / "worker.lock").open("a") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return state
    metrics_path = folder / "output/metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        return dict(state="done", phase="Complete", metrics=metrics,
                    step=metrics["steps"], steps=metrics["steps"])
    return dict(state="error", phase="Interrupted", step=0, steps=0,
                error="The worker stopped before saving a result.")


def saved_jobs():
    folders = sorted((p for p in RUNS.glob("*") if JOB.fullmatch(p.name) and p.is_dir()),
                     key=lambda p: p.stat().st_birthtime, reverse=True)
    for folder in folders:
        state = saved_status(folder)
        yield dict(id=folder.name, **{k: state[k] for k in ("state", "phase", "step", "steps")})


def launch_worker(job, settings):
    folder = RUNS / job
    with (folder / "worker.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        update(job, state="running", phase="Preparing synthetic measurement", step=0,
               steps=settings[2], rmse=None, settings=settings)
        with (folder / "worker.log").open("a") as log:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", job],
                             pass_fds=(lease.fileno(),), start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/sample-frame")
def sample_frame():
    with np.load(SAMPLE, allow_pickle=False) as data:
        rgb = np.rint(data["reference"][..., 0].clip(0, 1) * 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    buffer.seek(0)
    return send_file(buffer, mimetype="image/png")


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


@app.route("/api/wan", methods=["GET", "POST"])
def wan_status():
    action = "unload" if request.method == "POST" else "status"
    if action == "unload" and not request.is_json:
        abort(415)
    try:
        output = checked("ssh", HOST, f"Set-Location {REMOTE}; & ./.venv/Scripts/python.exe resident.py {action}; exit $LASTEXITCODE")
        result = json.loads(output)
        return jsonify(result), 409 if "error" in result else 200
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        return jsonify(error=str(error)), 409 if "reconstruction is active" in str(error) else 503


@app.get("/psf")
def psf_editor():
    return app.send_static_file("psf.html")


@app.get("/api/psf.npz")
def export_psf():
    try:
        shape = request.args["shape"]
        sizes = [int(request.args[key]) for key in ("width", "height", "time")]
        center = int(request.args.get("center", 0))
        kernel = generate_psf(shape, *sizes, center=center)
    except (KeyError, ValueError) as error:
        return jsonify(error=str(error)), 400
    buffer = BytesIO()
    np.savez_compressed(buffer, psf=kernel, axes="WHT", preset=shape, center_frame=center,
                        time_width=sizes[2], lags=np.arange(kernel.shape[2]) - kernel.shape[2] // 2)
    buffer.seek(0)
    filename = f"{shape}-{'x'.join(map(str, sizes))}-center{center:+d}.npz"
    return send_file(buffer, mimetype="application/octet-stream", as_attachment=True, download_name=filename)


def load_kernel(path):
    kernel = np.load(path, allow_pickle=False)
    if isinstance(kernel, np.lib.npyio.NpzFile):
        with kernel as archive:
            if "psf" not in archive:
                raise ValueError("The NPZ must contain a psf array.")
            return archive["psf"]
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


def synthesize(folder, frame_count, side, noise_variance, options=None):
    options = options or {}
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
    if options.get("identity"):
        kernel = np.ones((1, 1), dtype=np.float32)
    elif (folder / "kernel.npy").exists():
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
    noise_std = math.sqrt(noise_variance)
    if noise_std:
        measurement += noise_std * np.random.default_rng(42).standard_normal(clean.shape, dtype=np.float32)
    if not np.isfinite(measurement).all():
        raise ValueError("The PSF produced a nonfinite measurement.")
    mode = options.get("temporal_solver", "auto")
    frame_percent = options.get("frame_percent", 0)
    if mode in ("wan", "acceleration") and (volume.shape[:2] != (1, 1) or volume.shape[2] < 2
            or noise_variance or frame_percent or options.get("kind", "none") != "none"):
        raise ValueError("Choose an unmasked 1 × 1 × T shutter with zero noise, or select Automatic.")
    operator = dict(temporal_solver=mode, cg_iterations=options.get("cg_iterations", 2000))
    if options.get("kind", "none") != "none" or frame_percent:
        keep = np.ones((*clean.shape[:2], 1), dtype=bool)
        if options["kind"] != "none":
            keep = make_mask(clean.shape, options["kind"], options["percent"], options["changing"],
                             options["box"], options["seed"])
        if frame_percent:
            keep, removed = drop_frames(keep, clean.shape[-1], frame_percent, options["seed"])
            options = dict(options, removed_frames=removed.tolist())
            operator["removed_frames"] = removed
        measurement *= keep[:, :, None, :]
        operator.update(keep_mask=keep, mask_options=json.dumps(options))
    np.savez(folder / "input.npz", **operator, measurement=measurement, reference=clean, psf=kernel, fps=fps,
             noise_std=noise_std, noise_variance=noise_variance)
    write_preview(folder / "clean.mp4", clean, fps)
    write_preview(folder / "measurement.mp4", measurement, fps)


def run_job(job, settings):
    folder = RUNS / job
    remote_job = f"results/demo/{job}"
    frames, side, steps, corrections, rate, noise_variance, *options = settings
    try:
        if not (folder / "input.npz").is_file():
            synthesize(folder, frames, side, noise_variance, *options)
        update(job, phase="Uploading measurement")
        checked("ssh", HOST, f"Set-Location {REMOTE}; New-Item -ErrorAction Stop -ItemType Directory -Force {remote_job} | Out-Null")
        checked("scp", str(folder / "input.npz"), f"{HOST}:{REMOTE}/{remote_job}/input.npz")
        update(job, phase="Connecting to GPU worker")
        invoke = (f"Set-Location {REMOTE}; & ./.venv/Scripts/python.exe -u resident.py run "
                  f"--job {job} "
                  f"--steps {steps} --corrections {corrections} --rate {rate}; exit $LASTEXITCODE")
        with (folder / "ssh.log").open("a") as log, subprocess.Popen(
            ["ssh", *OPTIONS, HOST, invoke], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
        ) as process:
            tail = []
            for line in process.stdout:
                log.write(line)
                log.flush()
                tail = (tail + [line.strip()])[-12:]
                if line.strip() in {"Solving temporal shutter", "Waiting for GPU worker", "Loading Wan on the GPU", "Reusing resident Wan"}:
                    update(job, phase=line.strip())
                if line.startswith("Final CG "):
                    update(job, phase=line.strip())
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


@app.get("/api/jobs")
def active_jobs():
    with lock:
        return jsonify([job for job in saved_jobs() if job["state"] == "running"])


@app.get("/api/jobs/recent")
def recent_jobs():
    with lock:
        return jsonify(list(saved_jobs()))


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
        if "noise_variance" in request.form:
            variance = float(request.form["noise_variance"])
        else:
            # Older clients send the standard deviation in the noise field.
            std = float(request.form.get("noise", 0))
            if not 0 <= std <= 1:
                raise ValueError
            variance = std * std
        if not (0 < rate <= 300 and 0 <= variance <= 1):
            raise ValueError
    except ValueError:
        return jsonify(error="Check the sampling and clip settings."), 400
    try:
        kind = request.form.get("mask", "none")
        percent = float(request.form.get("percent", 90))
        box = json.loads(request.form.get("box") or "null") if kind == "box" else None
        if kind not in {"none", "noise", "perlin", "box"} or not 0 < percent < 100:
            raise ValueError
        if box is not None:
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError
        mode = request.form.get("temporal_solver", "auto")
        if mode not in {"auto", "acceleration", "wan", "standard"}:
            return jsonify(error="Unknown temporal solver"), 400
        frame_percent = float(request.form.get("frame_percent", 0))
        if not 0 <= frame_percent < 100 or (frame_percent and values[0] < 2):
            return jsonify(error="Frame removal needs at least two frames and a percentage below 100."), 400
        iterations = int(request.form.get("cg_iterations", 2000))
        if not 1 <= iterations <= 10000:
            return jsonify(error="Choose 1 to 10000 final CG iterations."), 400
        options = dict(cg_iterations=iterations, frame_percent=frame_percent, temporal_solver=mode, kind=kind, percent=percent, changing=request.form.get("changing") == "on",
                       box=box, seed=int.from_bytes(os.urandom(4), "big"), identity=request.form.get("identity") == "on")
    except (TypeError, ValueError):
        return jsonify(error="Check mask type, missing percentage and box coordinates."), 400
    job = uuid4().hex
    with lock:
        if any(item["state"] == "running" for item in saved_jobs()):
            return jsonify(error="A GPU job is already running."), 409
        folder = RUNS / job
        folder.mkdir(parents=True)
        try:
            for field, filename in [("clean", "source.mp4"), ("psf", "kernel.npy")]:
                upload = request.files.get(field)
                if upload and upload.filename:
                    upload.save(folder / filename)
            launch_worker(job, [*values, rate, variance, options])
        except Exception:
            update(job, state="error", phase="Launch failed", step=0, steps=values[2],
                   error="The server could not launch the worker.")
            raise
    return jsonify(id=job), 202


@app.get("/api/jobs/<job>")
def job_status(job):
    if JOB.fullmatch(job) and (RUNS / job).is_dir():
        return jsonify(saved_status(RUNS / job))
    abort(404)


@app.get("/runs/<job>/<filename>")
def artifact(job, filename):
    if not JOB.fullmatch(job) or filename not in FILES:
        abort(404)
    folder = RUNS / job
    if (filename not in {"clean.mp4", "measurement.mp4", "input.npz"}
            and (request.args.get("download") == "1" or not (folder / filename).is_file())):
        folder /= "output"
    return send_from_directory(folder, filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        settings = json.loads((RUNS / args.worker / "status.json").read_text())["settings"]
        run_job(args.worker, settings)
    else:
        app.run(host="127.0.0.1", port=args.port, threaded=True)
