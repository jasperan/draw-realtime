"""Single-frame image-to-image engine behind the live canvas.

StreamDiffusion's denoising batch interleaves the steps of consecutive frames.
That maximises throughput on a steady video stream, but every output belongs to
an *earlier* input and the first outputs come from an empty buffer. A drawing
surface needs the opposite: one frame in, the finished picture of that frame
out. `LiveEngine` runs all denoising steps for a frame before returning it, on
the U-Net, text encoder and tiny VAE that StreamDiffusion has already loaded.
"""

from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.config import MEDIUMS
from app.live import SIZE_STEP, LiveParams, timesteps_for

_PROMPT_CACHE_SIZE = 32
# Standard deviation of the pixel noise at grain 1, on the VAE's -1..1 scale.
_MAX_GRAIN = 0.2
_LUMA = (0.299, 0.587, 0.114)


class LiveEngine:
    """Runs whole-frame img2img on an already loaded StreamDiffusion stream."""

    def __init__(self, stream):
        self._stream = stream
        self._device = stream.device
        self._dtype = stream.dtype
        self._alphas_cumprod = stream.scheduler.alphas_cumprod.to(self._device, torch.float32)
        self._embeds: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._noise: tuple[tuple, torch.Tensor] | None = None
        self._grain: tuple[tuple, torch.Tensor] | None = None

    def _encode(self, prompt: str) -> torch.Tensor:
        return self._stream.pipe.encode_prompt(
            prompt=prompt,
            device=self._device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )[0]

    def _embed(self, params: LiveParams) -> torch.Tensor:
        subject = params.prompt.strip() or "a picture"
        key = (subject, params.medium)
        cached = self._embeds.get(key)
        if cached is not None:
            self._embeds.move_to_end(key)
            return cached

        if params.medium is None:
            embeds = self._encode(subject)
        else:
            medium = MEDIUMS[params.medium]
            embeds = self._encode(medium.describe(subject))
            if medium.emphasis != 1.0:
                # Distilled models have no guidance scale to turn up. Moving the
                # embedding further from the bare subject does the same job.
                plain = self._encode(subject)
                pushed = plain + medium.emphasis * (embeds - plain)
                embeds = pushed * (embeds.float().norm() / pushed.float().norm())
        self._embeds[key] = embeds.to(self._dtype)
        if len(self._embeds) > _PROMPT_CACHE_SIZE:
            self._embeds.popitem(last=False)
        return self._embeds[key]

    def _noise_for(self, seed: int, steps: int, height: int, width: int) -> torch.Tensor:
        """Noise fixed by the seed, so an unchanged input gives an unchanged picture."""
        key = (seed, steps, height, width)
        if self._noise is None or self._noise[0] != key:
            generator = torch.Generator().manual_seed(seed)
            noise = torch.randn((steps, 1, 4, height // 8, width // 8), generator=generator)
            self._noise = (key, noise.to(self._device, self._dtype))
        return self._noise[1]

    def _grain_for(self, seed: int, size: int, height: int, width: int) -> torch.Tensor:
        """Unit-variance texture whose blotches are about `size` pixels wide."""
        key = (seed, size, height, width)
        if self._grain is None or self._grain[0] != key:
            generator = torch.Generator().manual_seed(seed)
            grain = torch.randn((1, 3, height // size, width // size), generator=generator)
            if size > 1:
                grain = F.interpolate(grain, (height, width), mode="bicubic", align_corners=False)
                grain /= grain.std()
            self._grain = (key, grain.to(self._device, self._dtype))
        return self._grain[1]

    def _prepare(self, image: Image.Image, params: LiveParams) -> torch.Tensor:
        """The input as the medium's paper would take it, on the VAE's -1..1 scale."""
        pixels = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).to(self._device)
        pixels = pixels.permute(2, 0, 1).unsqueeze(0).to(self._dtype) / 255.0
        medium = MEDIUMS[params.medium] if params.medium else None
        if medium:
            if medium.saturation != 1.0:
                luma = (pixels * pixels.new_tensor(_LUMA).view(1, 3, 1, 1)).sum(1, keepdim=True)
                pixels = luma + (pixels - luma) * medium.saturation
            pixels = ((pixels - 0.5) * medium.contrast + 0.5) * medium.exposure
        pixels = pixels * 2.0 - 1.0
        if params.grain:
            size = medium.grain_size if medium else 1
            grain = self._grain_for(params.seed, size, image.height, image.width)
            pixels = pixels + params.grain * _MAX_GRAIN * grain
        return pixels.clamp(-1.0, 1.0)

    @torch.inference_mode()
    def render(self, image: Image.Image, params: LiveParams) -> Image.Image:
        """Redraw `image` as `params.prompt`. Width and height must be multiples of 64."""
        width, height = image.size
        if width % SIZE_STEP or height % SIZE_STEP:
            raise ValueError(f"Frame size must be a multiple of {SIZE_STEP}: {width}x{height}")

        vae = self._stream.vae
        encoded = vae.encode(self._prepare(image, params))
        latents = encoded.latents if hasattr(encoded, "latents") else encoded.latent_dist.mode()
        clean = latents * vae.config.scaling_factor

        embeds = self._embed(params)
        noise = self._noise_for(params.seed, params.steps, height, width)
        for step, timestep in enumerate(timesteps_for(params.strength, params.steps)):
            alpha = self._alphas_cumprod[timestep]
            signal, sigma = alpha.sqrt().to(self._dtype), (1 - alpha).sqrt().to(self._dtype)
            noisy = signal * clean + sigma * noise[step]
            predicted = self._stream.unet(
                noisy,
                torch.full((1,), timestep, device=self._device, dtype=torch.long),
                encoder_hidden_states=embeds,
                return_dict=False,
            )[0]
            clean = (noisy - sigma * predicted) / signal

        decoded = vae.decode(clean / vae.config.scaling_factor, return_dict=False)[0]
        out = ((decoded[0].float() + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
        return Image.fromarray(out.permute(1, 2, 0).cpu().numpy())
