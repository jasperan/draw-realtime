"""StreamDiffusion pipeline wrapper with model switching support.

Supports:
- StreamDiffusion models (SD-Turbo, SD 1.5 + LCM)
- Diffusers models (Hyper-SDXL)
- FLUX models (FLUX.2 Klein)
- 1.58-bit quantized models (BitNet-style PTQ)
- MonarchRT models (real-time video generation via Monarch attention DiT)
"""

import sys
import gc
import importlib.util
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from math import ceil
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Dict, Any, Literal
from PIL import Image

# Loading 4-bit weights leaves holes in the memory that rendering cannot use
# otherwise. Read by torch when it first touches the GPU.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from huggingface_hub import constants as hub_constants
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file

from app.startup_hygiene import install_warning_filters, normalize_hf_telemetry_env

normalize_hf_telemetry_env()
install_warning_filters()

# The vendored StreamDiffusion: `streamdiffusion` lives in src/, the wrapper in utils/.
_VENDOR_DIR = Path(__file__).resolve().parent.parent / "StreamDiffusion"
sys.path[:0] = [str(_VENDOR_DIR), str(_VENDOR_DIR / "src")]

import utils.wrapper as stream_wrapper
from utils.wrapper import StreamDiffusionWrapper
from app.availability import describe_models, unavailable_reason
from app.config import (
    MODELS,
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_NEGATIVE_PROMPT,
    config,
)
from app.gpu import gpu_lock
from app.live import clip_grid
from app.live_engine import LiveEngine

# Quantization support
from app.quantization import BitLinear, TernaryLinear
from app.quantization.utils import (
    load_quantized_model,
    get_model_size_mb,
    get_module,
    replace_module,
)


# Noise-schedule indices of the two StreamDiffusion denoising steps.
_T_INDEX_LIST = [35, 45]
_FRAME_SEED = 2
_SDXL_STRENGTH = 0.5
# Models whose published fp16 files equal their fp32 files rounded to fp16, bit
# for bit, so loading them directly cannot change a picture.
_FP16_MODELS = {"stabilityai/sd-turbo"}


def _acceleration() -> str:
    """The configured backend, or the best one whose package is installed."""
    if config.acceleration == "tensorrt" and importlib.util.find_spec("tensorrt"):
        return "tensorrt"
    if config.acceleration != "none" and importlib.util.find_spec("xformers"):
        return "xformers"
    return "none"  # PyTorch's own scaled_dot_product_attention


def _load_file_threaded(path: str, device: str) -> Dict[str, torch.Tensor]:
    """`load_file`, without one CPU core's copying speed as the limit."""
    with safe_open(path, "pt", device=device) as f, ThreadPoolExecutor(8) as pool:
        names = list(f.keys())
        return dict(zip(names, pool.map(f.get_tensor, names)))


@contextmanager
def _hub(offline: bool):
    """Whether Hugging Face libraries may use the network, for the duration of a load."""
    before = hub_constants.HF_HUB_OFFLINE
    hub_constants.HF_HUB_OFFLINE = before or offline
    try:
        yield
    finally:
        hub_constants.HF_HUB_OFFLINE = before


def _download_fp16(model_id: str) -> None:
    """Fetch what `_cached_fp16_pipe` reads, half the size of the default files."""
    snapshot_download(
        model_id,
        allow_patterns=["*.json", "*.txt", "unet/*.fp16.safetensors", "text_encoder/*.fp16.safetensors"],
    )
    snapshot_download(
        "madebyollin/taesd", allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"]
    )


def _cached_fp16_pipe(model_id: str, device: str):
    """Load a model's cached fp16 files and the tiny VAE straight onto the GPU.

    Returns None when they are not all in the cache. `device_map="cuda"` would do
    the same in one call, but makes transformers query the Hub over 100 times.
    """
    from accelerate import init_empty_weights
    from diffusers import AutoencoderTiny, StableDiffusionPipeline, UNet2DConditionModel
    from huggingface_hub import hf_hub_download
    from transformers import CLIPTextConfig, CLIPTextModel

    try:
        unet_file, text_file = (
            hf_hub_download(model_id, name, local_files_only=True)
            for name in (
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "text_encoder/model.fp16.safetensors",
            )
        )
        snapshot = Path(unet_file).parent.parent
        # Published as fp32 only. Rounding it on the GPU avoids a slow pass on a busy CPU.
        vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", local_files_only=True)
        vae.to(device).to(torch.float16)
        # Buffers stay real: CLIP's position ids are computed, not in the file.
        with init_empty_weights(include_buffers=False):
            unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(snapshot / "unet"))
            text_encoder = CLIPTextModel(CLIPTextConfig.from_pretrained(snapshot / "text_encoder"))

        unet.load_state_dict(_load_file_threaded(unet_file, device), assign=True)
        text_weights = _load_file_threaded(text_file, device)
        if not hasattr(text_encoder, "text_model"):  # Newer transformers dropped this level
            text_weights = {k.removeprefix("text_model."): v for k, v in text_weights.items()}
        text_encoder.load_state_dict(text_weights, assign=True)

        return StableDiffusionPipeline.from_pretrained(
            snapshot, unet=unet.eval(), text_encoder=text_encoder.eval(), vae=vae
        ).to(device)
    except OSError as e:  # Hugging Face raises this for any file missing from the cache
        print(f"No complete fp16 copy of {model_id} in the cache, loading fp32: {e}")
        return None


class Pipeline:
    """Manages StreamDiffusion and Diffusers pipelines with model switching."""

    # Which instance attribute holds the active pipe for each pipeline_type.
    # Single source of truth for cleanup, already-loaded check, and dispatch.
    _PIPE_ATTR: Dict[str, str] = {
        "streamdiffusion": "stream",
        "streamdiffusion-quantized": "stream",
        "diffusers": "diffusers_pipe",
        "flux": "flux_pipe",
        "flux-quantized": "flux_pipe",
        "flux-4bit": "flux_pipe",
        "monarchrt": "monarchrt_pipe",
    }

    def __init__(
        self,
        model_key: str = DEFAULT_MODEL,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.device = device
        self.dtype = dtype
        self.current_model_key: Optional[str] = None
        self.current_pipeline_type: Optional[str] = None
        self.stream: Optional[StreamDiffusionWrapper] = None  # For StreamDiffusion
        self.diffusers_pipe: Optional[Any] = None  # For Diffusers AutoPipeline
        self.flux_pipe: Optional[Any] = None  # For FLUX.2 Klein pipeline
        self.monarchrt_pipe: Optional[Any] = None  # For MonarchRT pipeline
        self._flux_prompt: Optional[tuple[str, torch.Tensor]] = None
        self.live_engine: Optional[LiveEngine] = None  # Set while a live-capable model is loaded
        # A live model kept on the GPU next to the loaded one: key, stream, engine
        self._parked: Optional[tuple[str, StreamDiffusionWrapper, LiveEngine]] = None
        self.load_error: Optional[str] = None  # Why the last load_model() failed
        self.current_prompt = DEFAULT_PROMPT
        self.current_negative_prompt = DEFAULT_NEGATIVE_PROMPT

        # Load initial model
        self.load_model(model_key)

    def load_model(self, model_key: str) -> bool:
        """Load a model by its key. Returns True if successful."""
        if model_key not in MODELS:
            print(f"Unknown model: {model_key}")
            return False

        model_config = MODELS[model_key]

        # Already loaded? Check via the attr table.
        if model_key == self.current_model_key:
            attr = self._PIPE_ATTR.get(model_config.pipeline_type)
            if attr and getattr(self, attr, None) is not None:
                print(f"Model {model_key} already loaded")
                return True

        self.load_error = unavailable_reason(model_key)
        if self.load_error:
            print(f"Cannot load {model_key}: {self.load_error}")
            return False

        returning = self._parked if self._parked and self._parked[0] == model_key else None
        if returning:
            self._parked = None
        self._cleanup(park_for=model_config)
        if returning:
            _, self.stream, self.live_engine = returning
            self._streamdiffusion_set_prompt(self.current_prompt)
            self._loaded(model_key)
            return True

        print(f"Loading {model_config.name}")
        # Files that are on this disk need no network, which may be slow or silent.
        # Missing ones fail quickly here and are then looked up online.
        offline = True
        while (outcome := self._try_load(model_config, offline)) != "loaded":
            if outcome == "no memory" and self._parked:
                self.unpark()
            elif outcome == "failed" and offline and not hub_constants.HF_HUB_OFFLINE:
                offline = False
            else:
                return False
        self._loaded(model_key)
        return True

    def _loaded(self, model_key: str) -> None:
        self.load_error = None
        self.current_model_key = model_key
        self.current_pipeline_type = MODELS[model_key].pipeline_type
        print(f"{MODELS[model_key].name} loaded")

    def _try_load(self, model_config, offline: bool) -> Literal["loaded", "no memory", "failed"]:
        loaders = {
            "streamdiffusion": self._load_streamdiffusion_model,
            "streamdiffusion-quantized": self._load_quantized_model,
            "diffusers": self._load_diffusers_model,
            "flux": self._load_flux_model,
            "flux-quantized": self._load_flux_quantized_model,
            "flux-4bit": self._load_flux_4bit_model,
            "monarchrt": self._load_monarchrt_model,
        }
        try:
            with _hub(offline):
                loaders[model_config.pipeline_type](model_config)
            return "loaded"
        # The vendored StreamDiffusion wrapper calls exit() when a download fails.
        except (Exception, SystemExit) as e:
            traceback.print_exc()
            reason = str(e) if isinstance(e, Exception) else ""
            self.load_error = reason.splitlines()[0] if reason else "The weights could not be loaded"
            self._cleanup()
            return "no memory" if isinstance(e, torch.cuda.OutOfMemoryError) else "failed"

    def live_engine_for(self, model_key: str) -> Optional[LiveEngine]:
        """The engine of a live model that is on the GPU, loaded or parked."""
        if model_key == self.current_model_key:
            return self.live_engine
        if self._parked and self._parked[0] == model_key:
            return self._parked[2]
        return None

    def unpark(self) -> None:
        """Free the memory of the parked model."""
        if self._parked is None:
            return
        key, stream, _ = self._parked
        del _
        self._parked = None
        print(f"{MODELS[key].name} leaves the GPU, there is no room for two models")
        self._dispose_stream(stream)
        del stream
        self._free_memory()

    def _fits_beside(self, model_config) -> bool:
        """Whether there is room for a model next to what is on the GPU now."""
        if model_config.vram_gb is None or not torch.cuda.is_available():
            return False
        unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return torch.cuda.mem_get_info()[0] + unused >= model_config.vram_gb * 1024**3

    def _cleanup(self, park_for=None):
        """Free the GPU of the loaded model, before `park_for` is loaded.

        A live model stays if the next one fits beside it. The canvas can then go on
        while the other model works, and coming back to it takes no time.
        """
        if park_for is not None and self.live_engine is not None:
            live = (self.current_model_key, self.stream, self.live_engine)
            if self._fits_beside(park_for):
                self.unpark()
                self._parked = live
                self.stream = None
            del live
        self.current_model_key = None
        self.current_pipeline_type = None
        self.live_engine = None
        self._flux_prompt = None
        for attr, dispose in (("stream", self._dispose_stream), ("monarchrt_pipe", self._dispose_monarchrt)):
            if getattr(self, attr) is not None:
                with suppress(Exception):
                    dispose(getattr(self, attr))
        # Swapping two live models leaves nothing behind. A load that failed may have.
        drops = any((self.stream, self.diffusers_pipe, self.flux_pipe, self.monarchrt_pipe))
        self.stream = self.diffusers_pipe = self.flux_pipe = self.monarchrt_pipe = None
        if drops or park_for is None:
            self._free_memory()
        if park_for is not None and self._parked is not None and not self._fits_beside(park_for):
            self.unpark()

    @staticmethod
    def _free_memory():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _dispose_stream(stream):
        # StreamDiffusion may hold internal references.
        if hasattr(stream, "stream") and stream.stream is not None:
            del stream.stream

    @staticmethod
    def _dispose_monarchrt(pipe):
        pipe.cleanup()

    def _load_monarchrt_model(self, model_config) -> None:
        """Load a MonarchRT text-to-video model."""
        from app.monarchrt_pipeline import MonarchRTPipeline

        root = Path(__file__).parent.parent
        self.monarchrt_pipe = MonarchRTPipeline(device=self.device)
        checkpoint = str(root / model_config.monarchrt_checkpoint)
        if model_config.monarchrt_mode == "causal":
            loaded = self.monarchrt_pipe.load_causal_model(
                config_path=str(root / model_config.monarchrt_config),
                checkpoint_path=checkpoint,
            )
        else:
            loaded = self.monarchrt_pipe.load_bidirectional_model(
                model_name=model_config.monarchrt_model_name,
                checkpoint_dir=checkpoint,
            )
        if not loaded:
            raise RuntimeError("MonarchRT could not load its checkpoint, see the log above")

    def generate_video(
        self,
        prompt: str,
        num_frames: int = 21,
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: int = -1,
    ) -> Optional[list]:
        """Generate a complete video from a text prompt (MonarchRT only).

        Returns:
            List of PIL Images (one per frame), or None on failure.
        """
        if self.current_pipeline_type != "monarchrt" or self.monarchrt_pipe is None:
            print("generate_video() requires a loaded MonarchRT model")
            return None

        model_config = MODELS.get(self.current_model_key)
        out_w = width or (model_config.width if model_config else 832)
        out_h = height or (model_config.height if model_config else 480)
        steps = model_config.num_inference_steps if model_config else 4
        guidance = model_config.guidance_scale if model_config and model_config.guidance_scale else 3.0

        return self.monarchrt_pipe.generate_video(
            prompt=prompt,
            num_frames=num_frames,
            width=out_w,
            height=out_h,
            seed=seed,
            guidance_scale=guidance,
            num_inference_steps=steps,
            negative_prompt=self.current_negative_prompt,
        )

    def _load_diffusers_model(self, model_config) -> None:
        """Load SDXL with a one-step LoRA fused in."""
        from diffusers import AutoPipelineForImage2Image, LCMScheduler

        self.diffusers_pipe = AutoPipelineForImage2Image.from_pretrained(
            model_config.id,
            torch_dtype=self.dtype,
            variant="fp16",
        ).to(self.device)
        if model_config.lora_id:
            self.diffusers_pipe.load_lora_weights(
                model_config.lora_id, weight_name="Hyper-SDXL-1step-lora.safetensors"
            )
            self.diffusers_pipe.fuse_lora()
            # The one-step LoRA was trained for this scheduler.
            self.diffusers_pipe.scheduler = LCMScheduler.from_config(self.diffusers_pipe.scheduler.config)
        self.diffusers_pipe.set_progress_bar_config(disable=True)

    def _load_flux_model(self, model_config) -> None:
        """Load FLUX.2 klein in full precision."""
        from diffusers import Flux2KleinPipeline

        self.flux_pipe = Flux2KleinPipeline.from_pretrained(
            model_config.id,
            torch_dtype=torch.bfloat16,  # FLUX requires bfloat16
        ).to(self.device)
        self.flux_pipe.set_progress_bar_config(disable=True)

    def _load_flux_quantized_model(self, model_config) -> None:
        """Load FLUX.2 klein and swap in the ternary transformer layers."""
        path = Path(__file__).parent.parent / model_config.quantized_path
        quant_config = json.loads((path / "config.json").read_text())
        weights = path / "transformer_quantized.safetensors"
        if weights.exists():
            state_dict = load_file(str(weights))
        else:
            state_dict = torch.load(path / "transformer_quantized.pt", map_location="cpu")

        self._load_flux_model(model_config)
        transformer = self.flux_pipe.transformer
        for layer_name in quant_config.get("layer_names", []):
            original = get_module(transformer, layer_name)
            has_bias = original.bias is not None
            bit_linear = BitLinear(
                in_features=original.in_features,
                out_features=original.out_features,
                bias=has_bias,
                device="cpu",
                dtype=torch.bfloat16,
            )
            bit_linear.weight_ternary = state_dict[f"{layer_name}.weight_ternary"]
            bit_linear.weight_scale = state_dict[f"{layer_name}.weight_scale"]
            if has_bias and f"{layer_name}.bias" in state_dict:
                bit_linear.bias = torch.nn.Parameter(state_dict[f"{layer_name}.bias"])
            replace_module(transformer, layer_name, bit_linear.to(self.device))

        if model_config.use_ternary_linear:
            self._convert_bitlinear_to_ternary(transformer)
        if model_config.use_torch_compile:
            self.flux_pipe.transformer = torch.compile(transformer, mode="reduce-overhead")

    def _load_flux_4bit_model(self, model_config) -> None:
        """Load FLUX.2 klein with its transformer and text encoder in 4-bit NF4."""
        import diffusers
        import transformers

        nf4 = dict(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        transformer = diffusers.Flux2Transformer2DModel.from_pretrained(
            model_config.id,
            subfolder="transformer",
            quantization_config=diffusers.BitsAndBytesConfig(**nf4),
            torch_dtype=torch.bfloat16,
        )
        # Left in bfloat16 the text encoder alone would take 8 GB.
        text_encoder = transformers.Qwen3ForCausalLM.from_pretrained(
            model_config.id,
            subfolder="text_encoder",
            quantization_config=transformers.BitsAndBytesConfig(**nf4),
            dtype=torch.bfloat16,
            device_map={"": self.device},
        )
        self.flux_pipe = diffusers.Flux2KleinPipeline.from_pretrained(
            model_config.id,
            transformer=transformer,
            text_encoder=text_encoder,
            torch_dtype=torch.bfloat16,
        )
        self.flux_pipe.vae.to(self.device)
        self.flux_pipe.set_progress_bar_config(disable=True)
        # Quantizing shard by shard leaves gigabytes reserved that rendering can use.
        torch.cuda.empty_cache()

    def _flux_embeds(self) -> torch.Tensor:
        """The prompt through FLUX's 4B text encoder, once per prompt instead of per frame."""
        if self._flux_prompt is None or self._flux_prompt[0] != self.current_prompt:
            embeds, _ = self.flux_pipe.encode_prompt(self.current_prompt)
            self._flux_prompt = (self.current_prompt, embeds)
        return self._flux_prompt[1]

    def _convert_bitlinear_to_ternary(self, model: torch.nn.Module) -> int:
        """Convert all BitLinear layers to TernaryLinear for faster inference.

        TernaryLinear uses cached weights (pre-unpacked and scaled) which
        enables fast cuBLAS matmul instead of on-the-fly dequantization.

        Returns:
            Number of layers converted
        """
        converted = 0
        for name, module in list(model.named_modules()):
            if isinstance(module, BitLinear):
                # Convert to TernaryLinear with cached weights
                ternary = TernaryLinear.from_bitlinear(
                    module,
                    use_triton=False,  # Use cached cuBLAS mode
                    cache_weights=True,
                )
                replace_module(model, name, ternary)
                converted += 1

        return converted

    def _build_streamdiffusion_wrapper(
        self,
        model_id: str,
        use_lcm_lora: bool,
        acceleration: str,
        engine_dir: Optional[str],
    ) -> StreamDiffusionWrapper:
        """Build a StreamDiffusionWrapper with a given acceleration backend.

        engine_dir is only passed when using TensorRT (the xformers path
        doesn't need a compiled engine cache).
        """
        kwargs: Dict[str, Any] = dict(
            model_id_or_path=model_id,
            t_index_list=_T_INDEX_LIST,
            frame_buffer_size=1,
            width=config.width,
            height=config.height,
            use_tiny_vae=config.use_tiny_vae,
            warmup=10,
            acceleration=acceleration,
            do_add_noise=False,
            mode="img2img",
            output_type="pil",
            use_denoising_batch=True,
            cfg_type="none",
            use_lcm_lora=use_lcm_lora,
            use_safety_checker=False,
            device=self.device,
            dtype=self.dtype,
        )
        if engine_dir is not None:
            kwargs["engine_dir"] = engine_dir

        pipe = None
        if (
            model_id in _FP16_MODELS
            and self.dtype == torch.float16
            and config.use_tiny_vae
            and acceleration != "tensorrt"  # Untested with its compiler
        ):
            pipe = _cached_fp16_pipe(model_id, self.device)
            if pipe is None and not hub_constants.HF_HUB_OFFLINE:
                _download_fp16(model_id)
                pipe = _cached_fp16_pipe(model_id, self.device)
        if pipe is None:
            return StreamDiffusionWrapper(**kwargs)

        kwargs["use_tiny_vae"] = False  # The pipe has it already
        # The wrapper takes no ready-made pipe, so hand it over where it would load one.
        loader = stream_wrapper.StableDiffusionPipeline
        stream_wrapper.StableDiffusionPipeline = SimpleNamespace(from_pretrained=lambda _model_id: pipe)
        try:
            return StreamDiffusionWrapper(**kwargs)
        finally:
            stream_wrapper.StableDiffusionPipeline = loader

    def _prepare_stream(self):
        """Run the default prepare() call on the active stream."""
        self.stream.prepare(
            prompt=self.current_prompt,
            negative_prompt=self.current_negative_prompt,
            num_inference_steps=50,
            guidance_scale=1.2,
        )

    def _load_streamdiffusion_model(self, model_config) -> None:
        """Load a StreamDiffusion model, falling back when TensorRT cannot compile it."""

        def build(backend: str) -> None:
            self.stream = self._build_streamdiffusion_wrapper(
                model_config.id,
                model_config.use_lcm_lora,
                backend,
                config.engines_dir if backend == "tensorrt" else None,
            )
            self._prepare_stream()

        backend = _acceleration()
        if backend == "tensorrt":
            try:
                # Engines are compiled for the two-step batch at one fixed size, so
                # there is no live engine on this path.
                build("tensorrt")
                return
            except Exception:
                traceback.print_exc()
                print("TensorRT failed, using xformers")
                backend = "xformers"
        build(backend)
        self.live_engine = LiveEngine(self.stream.stream)

    def _load_quantized_model(self, model_config) -> None:
        """Load a StreamDiffusion model and swap in its ternary U-Net."""
        base = MODELS[model_config.base_model]
        # TensorRT cannot compile the custom layers.
        self.stream = self._build_streamdiffusion_wrapper(
            base.id, base.use_lcm_lora, "xformers", engine_dir=None
        )
        unet = self.stream.stream.unet
        path = Path(__file__).parent.parent / model_config.quantized_path
        load_quantized_model(unet, str(path), device=self.device)
        print(f"Quantized U-Net size: {get_model_size_mb(unet):.2f} MB")
        self._prepare_stream()

    def update_prompt(self, prompt: str, negative_prompt: Optional[str] = None):
        """Update the generation prompt.

        Diffusers-style pipes don't need a separate prompt update — the
        prompt is passed at inference time. Only StreamDiffusion needs
        to push the new prompt into its internal scheduler state.
        """
        if prompt != self.current_prompt:
            self.current_prompt = prompt
            if self.stream is not None:
                self._streamdiffusion_set_prompt(prompt)

        if negative_prompt and negative_prompt != self.current_negative_prompt:
            self.current_negative_prompt = negative_prompt

    def _streamdiffusion_set_prompt(self, prompt: str):
        """Push a prompt into StreamDiffusion's internal scheduler.

        The upstream StreamDiffusionWrapper doesn't expose update_prompt,
        so we have to reach through `.stream` to the underlying
        StreamDiffusion object. This helper is the single place that
        coupling lives — if the wrapper ever adds a surface method, only
        this function needs to change.
        """
        self.stream.stream.update_prompt(prompt)

    @property
    def frame_lag(self) -> int:
        """How many frames behind its input `predict()` answers.

        StreamDiffusion denoises consecutive frames as one batch, so a frame
        leaves the model one call later per extra denoising step.
        """
        return len(_T_INDEX_LIST) - 1 if self.stream is not None else 0

    def get_output_resolution(self) -> tuple[int, int]:
        """Get the output resolution for the currently loaded model."""
        if self.current_model_key and self.current_model_key in MODELS:
            model_config = MODELS[self.current_model_key]
            w = model_config.width or config.width
            h = model_config.height or config.height
            return (w, h)
        return (config.width, config.height)

    def predict(self, image: Image.Image) -> Image.Image:
        """Redraw one frame with the loaded model. Raises when the model fails."""
        try:
            return self._predict(image)
        except torch.cuda.OutOfMemoryError:
            if self._parked is None:
                raise
        self.unpark()  # The clip matters more than an undisturbed canvas
        return self._predict(image)

    # The vendored wrapper turns gradients off, but only in the thread that imports it.
    # With them on, FLUX's text encoder keeps GBs of intermediate results per prompt.
    @torch.no_grad()
    def _predict(self, image: Image.Image) -> Image.Image:
        if self.stream is not None:
            return self.stream(image=self.stream.preprocess_image(image))

        # These pipelines take any size, so render in the input's own shape.
        size = clip_grid(*image.size)
        # The same noise for every frame, or the video boils.
        shared = dict(image=image.convert("RGB").resize(size), generator=self._frame_generator())
        if self.flux_pipe is not None:
            model = MODELS[self.current_model_key]
            return self.flux_pipe(
                prompt_embeds=self._flux_embeds(),
                width=size[0],
                height=size[1],
                guidance_scale=model.guidance_scale,
                num_inference_steps=model.num_inference_steps,
                callback_on_step_end=self._between_steps,
                **shared,
            ).images[0]
        if self.diffusers_pipe is not None:
            return self.diffusers_pipe(
                prompt=self.current_prompt,
                negative_prompt=self.current_negative_prompt,
                # Diffusers skips the share of steps that `strength` leaves out.
                num_inference_steps=ceil(MODELS[self.current_model_key].num_inference_steps / _SDXL_STRENGTH),
                strength=_SDXL_STRENGTH,
                guidance_scale=0.0,  # 1-step models (Hyper-SDXL) need CFG=0
                **shared,
            ).images[0]
        raise RuntimeError(self.load_error or "No model is loaded")

    @staticmethod
    def _between_steps(_pipe, _step, _timestep, _tensors) -> dict:
        """A FLUX frame takes seconds. Let the live canvas in more often than that."""
        gpu_lock.pause()
        return {}

    def _frame_generator(self) -> torch.Generator:
        return torch.Generator(self.device).manual_seed(_FRAME_SEED)

    def get_available_models(self) -> Dict[str, dict]:
        """Describe every configured model, including why some are unavailable."""
        return describe_models()

    def get_current_model(self) -> Optional[str]:
        """Get the currently loaded model key."""
        return self.current_model_key
