"""Offline Wan2.1-T2V-1.3B prior on CUDA or Apple MPS."""
import gc
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, UMT5EncoderModel


DEFAULT_MODEL = Path.home() / ".cache/huggingface/hub/models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers"


def snapshot(root):
    if (root / "model_index.json").is_file():
        return root
    ref = root / "refs/main"
    if ref.is_file():
        return root / "snapshots" / ref.read_text().strip()
    candidates = list((root / "snapshots").glob("*/model_index.json"))
    if len(candidates) != 1:
        raise ValueError("Supply the local Wan Diffusers snapshot directory with --model")
    return candidates[0].parent


class WanPrior:
    def __init__(self, root, prompt, guidance):
        path = snapshot(root)
        self.guidance = guidance
        self.dtype = torch.bfloat16
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps")
        text_device = torch.device("cpu") if self.device.type == "cuda" else self.device
        config = json.loads((path / "scheduler/scheduler_config.json").read_text())
        self.shift = config["flow_shift"]
        self.train_steps = config["num_train_timesteps"]
        tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
        encoder = UMT5EncoderModel.from_pretrained(path / "text_encoder", dtype=self.dtype,
                                                   local_files_only=True).eval().to(text_device)
        prompts = [prompt, ""] if guidance != 1 and prompt else [prompt]
        self.context = []
        with torch.no_grad():
            for text in prompts:
                tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                embedding = encoder(**tokens.to(text_device)).last_hidden_state.to(self.device)
                self.context.append(torch.nn.functional.pad(embedding, (0, 0, 0, 512 - embedding.shape[1])))
        del encoder
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        self.transformer = WanTransformer3DModel.from_pretrained(
            path / "transformer", torch_dtype=self.dtype, local_files_only=True
        ).eval().requires_grad_(False).to(self.device)
        self.vae = AutoencoderKLWan.from_pretrained(
            path / "vae", torch_dtype=self.dtype, local_files_only=True
        ).eval().requires_grad_(False).to(self.device)
        self.mean = torch.tensor(self.vae.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.vae.config.latents_std, device=self.device).view_as(self.mean)

    def velocity(self, z, sigma):
        t = torch.tensor([sigma * self.train_steps], device=self.device)
        pred = [self.transformer(z.to(self.dtype), t, ctx, return_dict=False)[0].float()
                for ctx in self.context]
        if len(pred) == 2:
            return pred[1] + self.guidance * (pred[0] - pred[1])
        return pred[0]

    def _decode_chunk(self, frame, first, *previous):
        # Each replay owns its mutable Wan cache. Gradients cross chunk boundaries.
        cache = list(previous)
        rgb = self.vae.decoder(frame, feat_cache=cache, feat_idx=[0], first_chunk=first)
        return (rgb, *cache)

    def decode(self, z):
        latent = (z * self.std + self.mean).to(self.dtype)
        if torch.is_grad_enabled() and latent.shape[2] > 4:
            # Match AutoencoderKLWan._decode, checkpointing each causal chunk
            # so an entire recording's decoder activations need not stay live.
            features = self.vae.post_quant_conv(latent)
            cache = [None] * self.vae._cached_conv_counts["decoder"]
            frames = []
            for i, frame in enumerate(features.split(1, dim=2)):
                rgb_chunk, *cache = checkpoint(self._decode_chunk, frame, i == 0, *cache,
                                               use_reentrant=False, preserve_rng_state=False)
                frames.append(rgb_chunk)
            rgb = torch.cat(frames, dim=2).clamp(-1, 1)
        else:
            rgb = self.vae.decode(latent, return_dict=False)[0]
        return (rgb.float() + 1) * 0.5
