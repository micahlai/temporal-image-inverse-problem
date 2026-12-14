"""Frozen SD3 Medium adapter. The prompt is encoded once per experiment."""

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, StableDiffusion3Pipeline


class SD3:
    @torch.no_grad()
    def __init__(self, checkpoint, prompt, device):
        dtype = torch.float32 if device == "cpu" else torch.float16
        pipe = StableDiffusion3Pipeline.from_pretrained(checkpoint, torch_dtype=dtype)
        pipe.to(device)
        for module in pipe.components.values():
            if isinstance(module, torch.nn.Module):
                module.eval().requires_grad_(False)

        pos, neg, pooled_pos, pooled_neg = pipe.encode_prompt(
            prompt=prompt, prompt_2=None, prompt_3=None, negative_prompt="", device=device
        )
        self.tokens = torch.cat((neg, pos))
        self.pooled = torch.cat((pooled_neg, pooled_pos))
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
        batch = torch.cat((z, z)).to(self.transformer.dtype)
        output = self.transformer(
            hidden_states=batch, timestep=timestep.to(z.device).expand(2),
            encoder_hidden_states=self.tokens, pooled_projections=self.pooled,
        ).sample.float()
        empty, positive = output.chunk(2)
        return empty + 2.0 * (positive - empty)

    def decode(self, z):
        config = self.vae.config
        raw = z / config.scaling_factor + config.shift_factor
        return self.vae.decode(raw.to(self.vae.dtype)).sample.float()
