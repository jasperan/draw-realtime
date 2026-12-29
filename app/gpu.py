"""Who has the GPU, and the one pipeline that runs on it.

Importing torch, diffusers and StreamDiffusion takes longer than everything else the
server does before it can answer. They are imported when the pipeline is created, so
nothing here may import them at the top.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Optional

from app.config import DEFAULT_MODEL

if TYPE_CHECKING:
    from app.pipeline import Pipeline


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


_pipeline: Optional[Pipeline] = None
_pipeline_init_lock = threading.Lock()
_import_error: Optional[str] = None


def get_pipeline(first_model: str = DEFAULT_MODEL) -> Pipeline:
    """The global pipeline. The first call creates it with `first_model` loaded.

    Raises RuntimeError when the libraries behind it cannot be imported.
    """
    global _pipeline, _import_error
    with _pipeline_init_lock:
        if _pipeline is None:
            try:
                # First, because it configures torch before anything uses it.
                from app.pipeline import Pipeline

                import torch
            except Exception as e:
                _import_error = f"Could not load the model libraries: {e}"
                raise RuntimeError(_import_error) from e
            _import_error = None
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _pipeline = Pipeline(first_model, device=device)
        return _pipeline


def loaded_pipeline() -> Optional[Pipeline]:
    """The pipeline if it already exists. Never loads a model."""
    return _pipeline


def import_error() -> Optional[str]:
    """Why there is no pipeline and will not be one, if that is so."""
    return _import_error
