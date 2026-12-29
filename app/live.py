"""Settings and sizes of a live frame.

The server needs these before the model's libraries are loaded, so nothing here may
import torch. The engine itself is in app/live_engine.py.
"""

from pydantic import BaseModel, Field, field_validator

from app.config import MEDIUMS

# Noise level the strength slider spans. Below 250 a distilled model returns the
# input almost unchanged; 999 ignores it.
_MIN_TIMESTEP = 250
_MAX_TIMESTEP = 999

# Sizes the U-Net accepts without cropping: latents are 1/8 scale and the U-Net
# halves them three times.
SIZE_STEP = 64
_TARGET_AREA = 512 * 512


class LiveParams(BaseModel):
    """Everything about a live frame except its pixels."""

    prompt: str = Field(default="", max_length=1000, description="What the picture shows")
    medium: str | None = Field(default=None, description="A key of MEDIUMS, or None for the prompt alone")
    strength: float = Field(default=0.5, ge=0.0, le=1.0, description="0 keeps the input, 1 ignores it")
    steps: int = Field(default=2, ge=1, le=4)
    seed: int = Field(default=2, ge=0, le=2**32 - 1)
    grain: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Texture added to the input. Flat fills give the model nothing to elaborate on",
    )

    @field_validator("medium")
    @classmethod
    def _known_medium(cls, value: str | None) -> str | None:
        if value is not None and value not in MEDIUMS:
            raise ValueError(f"unknown medium, use one of {', '.join(MEDIUMS)}")
        return value


def fit_size(width: int, height: int, longest: float = 2.0) -> tuple[int, int]:
    """Nearest size to `width`x`height`'s shape with about 512x512 pixels.

    Models trained at 512 repeat themselves on very long shapes, so sides stop at
    a ratio of `longest`.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame size: {width}x{height}")
    aspect = min(longest, max(1 / longest, width / height))
    out_w = round((_TARGET_AREA * aspect) ** 0.5 / SIZE_STEP) * SIZE_STEP
    out_h = round((_TARGET_AREA / aspect) ** 0.5 / SIZE_STEP) * SIZE_STEP
    return out_w, out_h


def clip_grid(width: int, height: int) -> tuple[int, int]:
    """The size a clip is rendered at.

    The U-Net only takes multiples of 64. Clips are squeezed the last few percent
    into such a frame and stretched back afterwards, so nothing is cropped. Wide
    screens and tall phones keep their shape here, where a crop is no way out.
    """
    return fit_size(width, height, longest=3.0)


def output_size(width: int, height: int) -> tuple[int, int]:
    """`width`x`height`'s exact shape, at the scale of `clip_grid`."""
    grid_w, grid_h = clip_grid(width, height)
    scale = (grid_w * grid_h / (width * height)) ** 0.5
    # H.264 needs even sides.
    return round(width * scale / 2) * 2, round(height * scale / 2) * 2


def timesteps_for(strength: float, steps: int) -> list[int]:
    """Evenly spaced noise levels from the strength's start down towards zero."""
    start = _MIN_TIMESTEP + strength * (_MAX_TIMESTEP - _MIN_TIMESTEP)
    return [round(start * (1 - i / steps)) for i in range(steps)]
