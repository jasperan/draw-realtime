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
    """Serialises everything that loads or runs a model, and knows who has it.

    A job holds it from its first frame to its last, so that nobody swaps the model
    in between. A job that calls `pause()` between two frames can hold it with
    `shares=True`. Whoever needs the same model for a moment then uses `visit()`
    instead of waiting for the end of the job.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.holder: str | None = None
        self.shares = False
        # The rest is about visits, and only touched while holding `_visits`.
        self._visits = threading.Condition()
        self._waiting = 0
        self._open = False  # The holder is paused until one visitor has been in
        self._inside = False

    @contextmanager
    def hold(self, holder: str, timeout: float = -1, shares: bool = False):
        if not self._lock.acquire(timeout=timeout):
            raise GpuBusy(self.holder)
        self.holder, self.shares = holder, shares
        try:
            yield
        finally:
            with self._visits:
                self.holder, self.shares = None, False
                self._visits.notify_all()
            self._lock.release()

    def pause(self) -> None:
        """For the holder, between two frames: let one visitor in, if any waits."""
        with self._visits:
            if self._waiting:
                self._open = True
                self._visits.notify_all()
                self._visits.wait_for(lambda: not self._open)

    @contextmanager
    def visit(self, timeout: float):
        """Use the holder's model during its next pause."""
        with self._visits:
            self._waiting += 1
            try:
                self._visits.wait_for(lambda: (self._open and not self._inside) or not self.shares, timeout)
            finally:
                self._waiting -= 1
            if not self._open or self._inside:
                raise GpuBusy(self.holder)
            self._inside = True
        try:
            yield
        finally:
            with self._visits:
                self._open = self._inside = False
                self._visits.notify_all()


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
            if torch.cuda.is_available():
                _pipeline = Pipeline(first_model)
            else:  # Processors are several times slower at half precision.
                _pipeline = Pipeline(first_model, device="cpu", dtype=torch.float32)
        return _pipeline


def loaded_pipeline() -> Optional[Pipeline]:
    """The pipeline if it already exists. Never loads a model."""
    return _pipeline


def import_error() -> Optional[str]:
    """Why there is no pipeline and will not be one, if that is so."""
    return _import_error
