"""Frozen SD3 Medium adapter. Cache the empty-text embedding once per experiment."""

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, StableDiffusion3Pipeline


class SD3:
    @torch.no_grad()
    def __init__(self, checkpoint, device):
        dtype = torch.float32 if device == "cpu" else torch.float16
        pipe = StableDiffusion3Pipeline.from_pretrained(checkpoint, torch_dtype=dtype)
        pipe.to(device)
        for module in pipe.components.values():
            if isinstance(module, torch.nn.Module):
                module.eval().requires_grad_(False)

        self.tokens, _, self.pooled, _ = pipe.encode_prompt(
            prompt="", prompt_2=None, prompt_3=None,
            do_classifier_free_guidance=False, device=device,
        )
        self.transformer = pipe.transformer
        self.vae = pipe.vae
        self.scale = pipe.vae_scale_factor
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config, shift=4.0
        )

    def schedule(self, steps):
        self.scheduler.set_timesteps(steps)
        sigmas = self.scheduler.sigmas.tolist()
        return zip(self.scheduler.timesteps, sigmas[:-1], sigmas[1:])

    def latent_shape(self, height, width):
        return (1, self.transformer.config.in_channels, height // self.scale, width // self.scale)

    @torch.no_grad()
    def velocity(self, z, timestep):
        return self.transformer(
            hidden_states=z.to(self.transformer.dtype),
            timestep=timestep.to(z.device).expand(z.shape[0]),
            encoder_hidden_states=self.tokens, pooled_projections=self.pooled,
        ).sample.float()

    def decode(self, z):
        config = self.vae.config
        raw = z / config.scaling_factor + config.shift_factor
        return self.vae.decode(raw.to(self.vae.dtype)).sample.float()
