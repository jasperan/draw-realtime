"""WebSocket protocol of the live canvas.

Client to server
    text    JSON settings: any of `model` and the `LiveParams` fields
    binary  uint32 LE frame id, then an encoded image (JPEG, WebP or PNG)

Server to client
    text    {"type": "status", "state": "loading" | "ready" | "busy" | "error", ...}
    binary  uint32 LE frame id, float32 LE milliseconds on the GPU, then a JPEG

Every frame that is not replaced by a newer one gets exactly one answer: its
picture, or an "error" status with its id in `frame`.

The last status is repeated every few seconds. A page that hears nothing at all
while it waits for a picture has lost its connection.

Only the newest frame is ever waiting. When the GPU is slower than the hand,
frames are skipped instead of queued, so the picture never trails the drawing by
more than the frame being rendered.
"""

import asyncio
import io
import logging
import struct
import time
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import ValidationError

from app.config import DEFAULT_MODEL, MODELS
from app.gpu import GpuBusy, get_pipeline, gpu_lock, loaded_pipeline
from app.live import LiveParams, fit_size

logger = logging.getLogger(__name__)

_FRAME_ID = struct.Struct("<I")
_RESULT_HEADER = struct.Struct("<If")
_MAX_FRAME_SIDE = 4096
_JPEG_QUALITY = 92
_LOCK_WAIT_SECONDS = 0.25
# Longer than a job needs from one pause to the next, FLUX on a busy GPU included.
_VISIT_WAIT_SECONDS = 10.0
_WATCH_SECONDS = 1.0
# The page gives up after 15 silent seconds, see frontend/src/lib/live.ts.
_BEAT_SECONDS = 5.0
# The shapes of the page's canvas, the first one being the one it opens with.
_SHEET_SIZES = ((512, 512), (640, 448), (448, 640))
# How the live canvas signs the GPU lock.
LIVE = "live"


class LiveSettings(LiveParams):
    model: str = DEFAULT_MODEL


class ModelUnavailable(Exception):
    """The requested model cannot drive the live canvas."""


def _is_loaded(model_key: str) -> bool:
    pipeline = loaded_pipeline()
    return pipeline is not None and (
        pipeline.get_current_model() == model_key or pipeline.live_engine_for(model_key) is not None
    )


def _can_visit(model_key: str) -> bool:
    """Whether a job is running that lets this canvas render between its frames."""
    pipeline = loaded_pipeline()
    return gpu_lock.shares and pipeline is not None and pipeline.live_engine_for(model_key) is not None


def _with_live_engine(model_key: str, use):
    """Run `use(engine)` while holding the GPU, loading `model_key` if needed."""
    pipeline = get_pipeline()
    if _can_visit(model_key):
        with gpu_lock.visit(_VISIT_WAIT_SECONDS):
            engine = pipeline.live_engine_for(model_key)
            if engine is None:  # Another job began during the wait
                raise GpuBusy(gpu_lock.holder)
            try:
                return use(engine)
            except RuntimeError as e:
                if engine is pipeline.live_engine or "out of memory" not in str(e):
                    raise
            # Too little memory for two models after all. Wait for the job instead.
            del engine
            pipeline.unpark()
            raise GpuBusy(gpu_lock.holder)
    with gpu_lock.hold(LIVE, timeout=_LOCK_WAIT_SECONDS):
        if model_key not in MODELS:
            raise ModelUnavailable(f"Unknown model: {model_key}")
        if pipeline.get_current_model() != model_key and not pipeline.load_model(model_key):
            raise ModelUnavailable(pipeline.load_error)
        if pipeline.live_engine is None:
            raise ModelUnavailable(
                f"{MODELS[model_key].name} cannot run live here. Use SD-Turbo without TensorRT"
            )
        return use(pipeline.live_engine)


def warm_up() -> None:
    """Render once in every sheet shape. The first picture in a shape takes several
    times as long as the next, which nobody should have to wait for."""
    pipeline = loaded_pipeline()
    if pipeline is None or pipeline.device != "cuda":
        return
    for index, size in enumerate(_SHEET_SIZES):
        # Somebody who already draws is served first, and only needs their own shape.
        if index and LiveSession.connected:
            return
        blank = Image.new("RGB", size)
        try:
            _with_live_engine(DEFAULT_MODEL, lambda engine: engine.render(blank, LiveParams()))
        except (GpuBusy, ModelUnavailable):
            return


def _render_jpeg(settings: LiveSettings, encoded: bytes) -> tuple[bytes, float]:
    image = Image.open(io.BytesIO(encoded))
    if max(image.size) > _MAX_FRAME_SIDE:
        raise ValueError(f"Frame is larger than {_MAX_FRAME_SIDE} pixels")
    image = ImageOps.fit(image.convert("RGB"), fit_size(*image.size))

    def render(engine) -> tuple[Image.Image, float]:
        started = time.perf_counter()
        output = engine.render(image, settings)
        return output, (time.perf_counter() - started) * 1000

    output, gpu_ms = _with_live_engine(settings.model, render)
    buffer = io.BytesIO()
    output.save(buffer, "JPEG", quality=_JPEG_QUALITY, subsampling=0)
    return buffer.getvalue(), gpu_ms


class LiveSession:
    """One connected canvas."""

    connected = 0

    def __init__(self, websocket: WebSocket):
        self._socket = websocket
        self._settings = LiveSettings()
        self._frame: Optional[tuple[int, bytes]] = None
        self._wake = asyncio.Event()
        self._status: Optional[dict] = None

    async def run(self) -> None:
        await self._socket.accept()
        LiveSession.connected += 1
        tasks = [asyncio.create_task(self._render_loop()), asyncio.create_task(self._beat())]
        try:
            await self._receive_loop()
        except WebSocketDisconnect:
            pass
        finally:
            LiveSession.connected -= 1
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _beat(self) -> None:
        while True:
            await asyncio.sleep(_BEAT_SECONDS)
            if self._status is not None:
                await self._socket.send_json(self._status)

    async def _receive_loop(self) -> None:
        while True:
            message = await self._socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("text") is not None:
                await self._update_settings(message["text"])
            elif len(message.get("bytes") or b"") > _FRAME_ID.size:
                data = message["bytes"]
                self._frame = (_FRAME_ID.unpack_from(data)[0], data[_FRAME_ID.size :])
                self._wake.set()

    async def _update_settings(self, text: str) -> None:
        try:
            changes = LiveSettings.model_validate_json(text).model_dump(exclude_unset=True)
        except ValidationError as e:
            first = e.errors()[0]
            field = ".".join(str(part) for part in first["loc"])
            self._status = None
            await self._send_status("error", detail=f"{field}: {first['msg']}" if field else first["msg"])
            return
        self._settings = self._settings.model_copy(update=changes)
        self._wake.set()

    async def _send_status(self, state: str, **extra) -> None:
        status = {"type": "status", "state": state, **extra}
        if status != self._status:
            self._status = status
            await self._socket.send_json(status)

    async def _send_ready_or_busy(self) -> None:
        """Say what the GPU is doing. Another canvas is not worth a message."""
        if gpu_lock.holder in (None, LIVE) or _can_visit(self._settings.model):
            await self._send_status("ready", model=self._model_name)
        else:
            await self._send_status("busy", doing=gpu_lock.holder)

    @property
    def _model_name(self) -> str:
        model = MODELS.get(self._settings.model)
        return model.name if model else self._settings.model

    async def _render_loop(self) -> None:
        checked_model = None
        while True:
            settings = self._settings
            frame, self._frame = self._frame, None
            problem = None
            try:
                if frame is not None or checked_model != settings.model:
                    if gpu_lock.holder in (None, LIVE) and not _is_loaded(settings.model):
                        await self._send_status("loading", model=self._model_name)
                if frame is not None:
                    # Loads the model too. Loading it in a separate hold would let a
                    # canvas on another model swap it out before this frame is drawn.
                    jpeg, gpu_ms = await asyncio.to_thread(_render_jpeg, settings, frame[1])
                    await self._socket.send_bytes(_RESULT_HEADER.pack(frame[0], gpu_ms) + jpeg)
                elif checked_model != settings.model:
                    await asyncio.to_thread(_with_live_engine, settings.model, lambda engine: None)
                checked_model = settings.model
                await self._send_ready_or_busy()
            except GpuBusy as e:
                if e.holder not in (None, LIVE):
                    await self._send_status("busy", doing=e.holder)
                self._frame = self._frame or frame
                continue
            except ModelUnavailable as e:
                problem = str(e)
                checked_model = settings.model
            except (
                ValueError,
                OSError,
                UnidentifiedImageError,
                Image.DecompressionBombError,
            ) as e:
                problem = f"Could not read the frame: {e}"
            except (WebSocketDisconnect, RuntimeError) as e:
                if self._socket.client_state.name != "CONNECTED":
                    return
                # CUDA errors, out of memory included, are RuntimeErrors.
                logger.exception("Live render failed")
                problem = str(e).splitlines()[0]
            if problem is not None:
                # Never deduplicated: the client waits for an answer to this frame.
                self._status = None
                await self._send_status("error", detail=problem, frame=frame[0] if frame else None)
            await self._rest(watch=problem is None)

    async def _rest(self, watch: bool) -> None:
        """Wait for a frame or new settings, reporting meanwhile who uses the GPU."""
        while self._frame is None:
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), _WATCH_SECONDS)
                return
            except TimeoutError:
                if watch:
                    await self._send_ready_or_busy()
