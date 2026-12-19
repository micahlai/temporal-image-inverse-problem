"""Loopback image reconstruction app. Run with python webapp.py."""

import base64
import io
import os
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, render_template, request
from huggingface_hub.errors import GatedRepoError
from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np
import torch

from measurement import prepare_observation
from experiment import DEFAULT_MODEL, preview, run

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
busy = Lock()


def png_url(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return render_template("index.html")


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Choose an image smaller than 16 MB."), 413


@app.post("/observation")
@app.post("/reconstruct")
def reconstruct_image():
    if request.headers.get("X-FlowDPS") != "1":
        return jsonify(error="Use the local reconstruction form."), 403
    sampling = request.path == "/reconstruct"
    if sampling and not busy.acquire(blocking=False):
        return jsonify(error="A reconstruction is running. Try again when it finishes."), 409
    try:
        prior = request.form.get("prior", "smooth")
        seed = int(request.form.get("seed", 42))
        steps = int(request.form.get("steps", 28))
        if not 0 <= seed <= 2**32 - 1:
            raise ValueError("Choose a seed between 0 and 4294967295.")
        upload = request.files.get("image")
        path = upload.stream if upload else Path(app.static_folder) / "bloom.jpg"
        with Image.open(path) as src:
            if src.width * src.height > 32_000_000:
                raise ValueError("Choose an image smaller than 32 megapixels.")
            rgb = ImageOps.fit(ImageOps.exif_transpose(src).convert("RGB"),
                               (768, 768), method=Image.Resampling.LANCZOS)
        ref = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float() / 127.5 - 1
        task = request.form.get("task", "inpainting")
        missing_percent = float(request.form.get("missing_percent", 50))
        if not sampling:
            y, _ = prepare_observation(ref, task, missing_percent)
            return jsonify(reference=png_url(rgb), measurement=png_url(preview(y)))
        device = "cpu"
        if prior == "sd3":
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        y, image, metrics = run(ref, prior,
                                os.getenv("FLOWDPS_MODEL", DEFAULT_MODEL), device, seed, steps, task, missing_percent)
        return jsonify(measurement=png_url(preview(y)), reconstruction=png_url(preview(image)),
                       reference=png_url(rgb), metrics=metrics)
    except (UnidentifiedImageError, Image.DecompressionBombError):
        return jsonify(error="Choose a readable RGB image such as PNG or JPEG."), 400
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception as exc:
        app.logger.exception("Reconstruction failed")
        if isinstance(exc, GatedRepoError) or prior == "sd3" and isinstance(exc, OSError):
            return jsonify(error="Could not load SD3. Check checkpoint access, Hugging Face login, or FLOWDPS_MODEL on the server."), 503
        return jsonify(error=f"Reconstruction failed. {str(exc)[:300]}"), 500
    finally:
        if sampling:
            busy.release()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "8767")), threaded=True)
