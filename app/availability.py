"""Which models this machine can actually run, and what is missing for the rest.

Used by `cli.py --list-models`, so nothing here may import torch or diffusers.
"""

from importlib import metadata, util
from pathlib import Path
from typing import Optional

from app.config import MODELS, ModelConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# First diffusers release with Flux2KleinPipeline.
_FLUX2_KLEIN_DIFFUSERS = (0, 37)

_LIVE_PIPELINE_TYPE = "streamdiffusion"


def _diffusers_version() -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in metadata.version("diffusers").split(".")[:2])
    except (metadata.PackageNotFoundError, ValueError):
        return (0, 0)


def _missing_weights(model: ModelConfig) -> Optional[str]:
    if (PROJECT_ROOT / model.quantized_path).exists():
        return None
    script = "quantize_flux.py" if model.pipeline_type == "flux-quantized" else "quantize_model.py"
    if not (PROJECT_ROOT / "scripts" / script).exists():
        return f"No weights in {model.quantized_path}"
    return f"Run scripts/{script} --model {model.base_model} first"


def unavailable_reason(model_key: str) -> Optional[str]:
    """Why `model_key` cannot be loaded here, or None if it can."""
    model = MODELS[model_key]
    kind = model.pipeline_type

    if kind.startswith("flux") and _diffusers_version() < _FLUX2_KLEIN_DIFFUSERS:
        return "Needs diffusers 0.37 or newer"
    if kind == "flux-4bit" and util.find_spec("bitsandbytes") is None:
        return "Needs bitsandbytes"
    if model.quantized_path:
        return _missing_weights(model)
    if kind == "monarchrt":
        if not (PROJECT_ROOT / "MonarchRT" / "wan").is_dir() and util.find_spec("monarch_rt") is None:
            return "MonarchRT is not installed"
        if model.monarchrt_checkpoint and not (PROJECT_ROOT / model.monarchrt_checkpoint).exists():
            return f"No checkpoint at {model.monarchrt_checkpoint}"
    return None


def is_live(key: str) -> bool:
    """Whether the model can drive the live canvas and follow strength."""
    return MODELS[key].pipeline_type == _LIVE_PIPELINE_TYPE


def describe_models() -> dict[str, dict]:
    """Model menu for the API: label, what it is for, and why it may be off."""
    return {
        key: {
            "name": model.name,
            "description": model.description,
            "task": "text-to-video" if model.is_text_to_video else "video-to-video",
            "live": is_live(key),
            "unavailable": unavailable_reason(key),
        }
        for key, model in MODELS.items()
    }
