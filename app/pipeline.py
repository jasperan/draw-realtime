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
import threading
import traceback
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from typing import Optional, Dict, Any
from PIL import Image

# Loading 4-bit weights leaves holes in the memory that rendering cannot use
# otherwise. Read by torch when it first touches the GPU.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from safetensors.torch import load_file

from app.startup_hygiene import install_warning_filters, normalize_hf_telemetry_env

normalize_hf_telemetry_env()
install_warning_filters()

# The vendored StreamDiffusion: `streamdiffusion` lives in src/, the wrapper in utils/.
_VENDOR_DIR = Path(__file__).resolve().parent.parent / "StreamDiffusion"
sys.path[:0] = [str(_VENDOR_DIR), str(_VENDOR_DIR / "src")]

from utils.wrapper import StreamDiffusionWrapper
from app.availability import describe_models, unavailable_reason
from app.config import (
    MODELS,
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_NEGATIVE_PROMPT,
    config,
)
from app.live import LiveEngine, clip_grid

# Quantization support
from app.quantization import BitLinear, TernaryLinear
from app.quantization.utils import (
    load_quantized_model,
    get_model_size_mb,
    get_module,
    replace_module,
)


class GpuBusy(Exception):
    """Somebody else holds the model. `holder` says who."""

    def __init__(self, holder: str | None):
        super().__init__(holder)
        self.holder = holder


class GpuLock:
    """Serialises everything that loads or runs a model, and knows who has it."""

    def __init__(self):
        self._lock = threading.Lock()
        self.holder: str | None = None

    @contextmanager
    def hold(self, holder: str, timeout: float = -1):
        if not self._lock.acquire(timeout=timeout):
            raise GpuBusy(self.holder)
        self.holder = holder
        try:
            yield
        finally:
            self.holder = None
            self._lock.release()


# One model is loaded at a time, and a job must not have it swapped mid-clip.
gpu_lock = GpuLock()


# Noise-schedule indices of the two StreamDiffusion denoising steps.
_T_INDEX_LIST = [35, 45]
_FRAME_SEED = 2
_SDXL_STRENGTH = 0.5


def _acceleration() -> str:
    """The configured backend, or the best one whose package is installed."""
    if config.acceleration == "tensorrt" and importlib.util.find_spec("tensorrt"):
        return "tensorrt"
    if config.acceleration != "none" and importlib.util.find_spec("xformers"):
        return "xformers"
    return "none"  # PyTorch's own scaled_dot_product_attention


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

        self._cleanup()
        print(f"Loading {model_config.name}")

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
            loaders[model_config.pipeline_type](model_config)
        # The vendored StreamDiffusion wrapper calls exit() when a download fails.
        except (Exception, SystemExit) as e:
            traceback.print_exc()
            reason = str(e) if isinstance(e, Exception) else ""
            self.load_error = reason.splitlines()[0] if reason else "The weights could not be loaded"
            self._cleanup()
            return False

        self.current_model_key = model_key
        self.current_pipeline_type = model_config.pipeline_type
        print(f"{model_config.name} loaded")
        return True

    def _cleanup(self):
        """Clean up any loaded models and free GPU memory."""
        self.current_model_key = None
        self.current_pipeline_type = None
        self.live_engine = None
        self._flux_prompt = None
        disposers = {
            "stream": self._dispose_stream,
            "diffusers_pipe": self._dispose_diffusers_like,
            "flux_pipe": self._dispose_diffusers_like,
            "monarchrt_pipe": self._dispose_monarchrt,
        }
        for attr, dispose in disposers.items():
            pipe = getattr(self, attr, None)
            if pipe is None:
                continue
            try:
                dispose(pipe)
            except Exception:
                pass
            setattr(self, attr, None)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _dispose_stream(stream):
        # StreamDiffusion may hold internal references.
        if hasattr(stream, "stream") and stream.stream is not None:
            del stream.stream

    @staticmethod
    def _dispose_diffusers_like(pipe):
        # Move components to CPU so GPU VRAM is released on del.
        if hasattr(pipe, "components"):
            for component in pipe.components.values():
                if hasattr(component, "to"):
                    component.to("cpu")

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
        return StreamDiffusionWrapper(**kwargs)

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

    def _frame_generator(self) -> torch.Generator:
        return torch.Generator(self.device).manual_seed(_FRAME_SEED)

    def get_available_models(self) -> Dict[str, dict]:
        """Describe every configured model, including why some are unavailable."""
        return describe_models()

    def get_current_model(self) -> Optional[str]:
        """Get the currently loaded model key."""
        return self.current_model_key


# Global pipeline instance
_pipeline: Optional[Pipeline] = None
_pipeline_init_lock = threading.Lock()


def get_pipeline(first_model: str = DEFAULT_MODEL) -> Pipeline:
    """The global pipeline. The first call creates it with `first_model` loaded."""
    global _pipeline
    with _pipeline_init_lock:
        if _pipeline is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _pipeline = Pipeline(first_model, device=device)
        return _pipeline


def loaded_pipeline() -> Optional[Pipeline]:
    """The pipeline if it already exists. Never loads a model."""
    return _pipeline
