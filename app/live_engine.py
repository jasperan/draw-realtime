"""Single-frame image-to-image engine behind the live canvas.

StreamDiffusion's denoising batch interleaves the steps of consecutive frames.
That maximises throughput on a steady video stream, but every output belongs to
an *earlier* input and the first outputs come from an empty buffer. A drawing
surface needs the opposite: one frame in, the finished picture of that frame
out. `LiveEngine` runs all denoising steps for a frame before returning it, on
the U-Net, text encoder and tiny VAE that StreamDiffusion has already loaded.
"""

import logging
from collections import OrderedDict
from contextlib import contextmanager, suppress

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.config import MEDIUMS
from app.live import SIZE_STEP, LiveParams, timesteps_for

logger = logging.getLogger(__name__)

_PROMPT_CACHE_SIZE = 32
# Standard deviation of the pixel noise at grain 1, on the VAE's -1..1 scale.
_MAX_GRAIN = 0.2
_LUMA = (0.299, 0.587, 0.114)


@contextmanager
def _recording(graph: torch.cuda.CUDAGraph, device: torch.device, pool):
    """`torch.cuda.graph`, leaving nothing behind when CUDA rejects the recording.

    PyTorch would keep the recording stream selected, and its allocator and random
    generator would still believe they are recording: every later empty_cache(),
    torch.randn(device="cuda") and replay of an older graph would raise.
    """
    generator = torch.cuda.default_generators[device.index]
    state = generator.graphsafe_get_state()
    generator.graphsafe_set_state(generator.clone_state())  # The recording gets its own.
    try:
        with torch.cuda.stream(torch.cuda.current_stream()):
            # Other threads may use CUDA meanwhile, only this one is recorded.
            with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
                yield
    except BaseException:
        with suppress(RuntimeError):  # Raises if CUDA did accept the recording.
            torch._C._cuda_endAllocateCurrentStreamToPool(device.index, pool)
        raise
    finally:
        generator.graphsafe_set_state(state)


class _UNetGraph:
    """The U-Net at one latent size, recorded as a CUDA graph.

    Python needs longer to launch the U-Net's kernels than the GPU needs to run
    them. A replay launches all of them with one call.
    """

    def __init__(self, unet, pool, noisy: torch.Tensor, embeds: torch.Tensor):
        # The graph reads its inputs from these addresses on every replay.
        self._noisy = noisy.clone(memory_format=torch.channels_last)
        self._timestep = torch.zeros((1,), device=noisy.device, dtype=torch.long)
        self._embeds = embeds.clone()

        def run() -> torch.Tensor:
            return unet(self._noisy, self._timestep, encoder_hidden_states=self._embeds, return_dict=False)[0]

        run()  # Whatever is set up on first use must not end up in the recording.
        self._graph = torch.cuda.CUDAGraph()
        with _recording(self._graph, noisy.device, pool):
            self._predicted = run()

    def __call__(self, noisy: torch.Tensor, timestep: int, embeds: torch.Tensor) -> torch.Tensor:
        """The prediction, valid until any graph of the same pool is replayed."""
        self._noisy.copy_(noisy)
        self._timestep.fill_(timestep)
        self._embeds.copy_(embeds)
        self._graph.replay()
        return self._predicted


class LiveEngine:
    """Runs whole-frame img2img on an already loaded StreamDiffusion stream.

    Not thread-safe: callers hold the GPU lock, from whichever thread they are on.
    Dropping the engine frees its CUDA graphs.
    """

    def __init__(self, stream):
        self._stream = stream
        if isinstance(stream.unet, torch.nn.Module):
            # The layout convolutions run fastest in. In place, so it costs no memory.
            stream.unet.to(memory_format=torch.channels_last)
        self._device = stream.device
        self._dtype = stream.dtype
        self._alphas_cumprod = stream.scheduler.alphas_cumprod.to(self._device, torch.float32)
        self._embeds: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._noise: tuple[tuple, torch.Tensor] | None = None
        self._grain: tuple[tuple, torch.Tensor] | None = None
        # One graph per latent size, None where recording failed. They share one
        # memory pool, which is safe because they never run at the same time.
        self._graphs: dict[torch.Size, _UNetGraph | None] = {}
        self._graph_pool = None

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

    def _graph_for(self, noisy: torch.Tensor, embeds: torch.Tensor) -> _UNetGraph | None:
        """The graph for this latent size, recorded on first use."""
        if not noisy.is_cuda:
            return None
        if noisy.shape not in self._graphs:
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
            try:
                graph = _UNetGraph(self._stream.unet, self._graph_pool, noisy, embeds)
            except RuntimeError:
                logger.warning("No CUDA graph for latents %s", tuple(noisy.shape), exc_info=True)
                graph = None
                self._graph_pool = None  # PyTorch refuses a pool whose only graph is gone.
            self._graphs[noisy.shape] = graph
        return self._graphs[noisy.shape]

    def _predict(self, noisy: torch.Tensor, timestep: int, embeds: torch.Tensor) -> torch.Tensor:
        """The noise the U-Net sees in `noisy`. Use it before the next call overwrites it."""
        graph = self._graph_for(noisy, embeds)
        if graph is not None:
            return graph(noisy, timestep, embeds)
        return self._stream.unet(
            noisy,
            torch.full((1,), timestep, device=self._device, dtype=torch.long),
            encoder_hidden_states=embeds,
            return_dict=False,
        )[0]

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
            predicted = self._predict(noisy, timestep, embeds)
            clean = (noisy - sigma * predicted) / signal

        decoded = vae.decode(clean / vae.config.scaling_factor, return_dict=False)[0]
        out = ((decoded[0].float() + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
        return Image.fromarray(out.permute(1, 2, 0).cpu().numpy())
