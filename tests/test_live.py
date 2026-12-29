"""The live engine on CPU with stand-in networks, and its WebSocket protocol."""

import io
import json
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from app.config import DEFAULT_MODEL
from app.live import LiveParams, clip_grid, fit_size, output_size, timesteps_for
from app.live_engine import LiveEngine
from app.live_session import LiveSession, warm_up

FRAME_ID = struct.Struct("<I")


class _PixelVae:
    """Latents are the image at 1/8 scale, so decoding shows what went in."""

    config = SimpleNamespace(scaling_factor=1.0)

    def encode(self, pixels):
        small = torch.nn.functional.avg_pool2d(pixels, 8)
        return SimpleNamespace(latents=torch.cat([small, small[:, :1]], dim=1))

    def decode(self, latents, return_dict):
        return (torch.nn.functional.interpolate(latents[:, :3], scale_factor=8),)


def _engine() -> LiveEngine:
    def unet(noisy, timestep, encoder_hidden_states, return_dict):
        # Leans on the text, so a different prompt gives a different picture.
        return (noisy * 0.1 + encoder_hidden_states.mean(),)

    def encode_prompt(prompt, **_):
        values = torch.tensor([float(sum(map(ord, prompt)) % 97) / 97, 0.5, 0.25])
        return (values.view(1, 3, 1), None)

    return LiveEngine(
        SimpleNamespace(
            device="cpu",
            dtype=torch.float32,
            scheduler=SimpleNamespace(alphas_cumprod=torch.linspace(0.999, 0.01, 1000)),
            pipe=SimpleNamespace(encode_prompt=encode_prompt),
            vae=_PixelVae(),
            unet=unet,
        )
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ((512, 512), (512, 512)),
        ((1920, 1080), (704, 384)),
        ((1080, 1920), (384, 704)),
        ((640, 448), (640, 448)),
        ((448, 640), (448, 640)),
        ((4000, 500), (704, 384)),
    ],
)
def test_fit_size_keeps_shape_in_steps_the_unet_accepts(source, expected):
    assert fit_size(*source) == expected


@pytest.mark.parametrize(
    "source", [(1920, 1080), (832, 480), (1080, 1920), (2560, 1080), (886, 1920), (500, 333)]
)
def test_clips_keep_their_exact_shape(source):
    width, height = output_size(*source)
    assert width % 2 == height % 2 == 0
    assert width / height == pytest.approx(source[0] / source[1], rel=0.005)
    # What the model sees is close to it, and rendering it again changes nothing.
    grid = clip_grid(*source)
    assert grid[0] / grid[1] == pytest.approx(source[0] / source[1], rel=0.12)
    assert clip_grid(*grid) == clip_grid(width, height) == grid


def test_fit_size_rejects_empty_frames():
    with pytest.raises(ValueError):
        fit_size(0, 100)


def test_timesteps_descend_from_the_chosen_strength():
    assert timesteps_for(1.0, 1) == [999]
    assert timesteps_for(0.0, 2) == [250, 125]
    assert timesteps_for(0.5, 4)[0] < timesteps_for(0.9, 4)[0]


def test_same_seed_repeats_the_picture_and_another_changes_it():
    engine, frame = _engine(), Image.new("RGB", (128, 64), (200, 120, 40))
    params = LiveParams(prompt="a hill", grain=0.5)

    first = engine.render(frame, params)
    other_seed = engine.render(frame, params.model_copy(update={"seed": 9}))
    again = engine.render(frame, params)

    assert first.size == (128, 64)
    assert first.tobytes() == again.tobytes()
    assert first.tobytes() != other_seed.tobytes()


def test_pencil_takes_the_colour_out_of_the_drawing():
    engine, frame = _engine(), Image.new("RGB", (64, 64), (220, 30, 30))

    def spread(medium):
        prepared = engine._prepare(frame, LiveParams(prompt="a cup", medium=medium))
        return float(prepared.amax(1).sub(prepared.amin(1)).max())

    assert spread("photo") > 0.5
    assert spread("pencil") < 0.01


def test_unusable_frame_size_is_reported():
    with pytest.raises(ValueError, match="multiple of 64"):
        _engine().render(Image.new("RGB", (100, 100)), LiveParams())


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------


class _Engine:
    """Paints a frame in the colour its prompt names."""

    def __init__(self):
        self.hold = threading.Event()
        self.hold.set()
        self.started = threading.Event()

    def render(self, image, params):
        self.started.set()
        self.hold.wait(5)
        if params.prompt == "explode":
            raise RuntimeError("CUDA out of memory")
        return Image.new("RGB", image.size, params.prompt or "black")


class _Pipeline:
    def __init__(self):
        self.live_engine = _Engine()
        self.load_error = None
        self.model = "sd-turbo"

    def get_current_model(self):
        return self.model

    def live_engine_for(self, key):
        return self.live_engine if key == self.model else None

    def load_model(self, key):
        self.load_error = "No weights"
        return False


@pytest.fixture
def pipeline():
    return _Pipeline()


@pytest.fixture
def socket(pipeline):
    from fastapi.testclient import TestClient

    from app.main import App

    with (
        patch("app.live_session.get_pipeline", return_value=pipeline),
        patch("app.live_session.loaded_pipeline", return_value=pipeline),
    ):
        client = TestClient(App().app, base_url="http://localhost")
        with client.websocket_connect("/ws/live", headers={"host": "localhost"}) as ws:
            yield ws


def _frame(frame_id: int, size=(512, 512)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, "PNG")
    return FRAME_ID.pack(frame_id) + buffer.getvalue()


def _next(ws, kind: str):
    """The next message of a kind: decoded JSON for text, raw bytes for frames."""
    while True:
        message = ws.receive()
        if message["type"] == "websocket.close":
            raise AssertionError("socket closed")
        if kind == "bytes" and '"error"' in (message.get("text") or ""):
            raise AssertionError(message["text"])
        if message.get(kind) is not None:
            return json.loads(message["text"]) if kind == "text" else message["bytes"]


def _status(ws, state: str) -> dict:
    while (status := _next(ws, "text"))["state"] != state:
        pass
    return status


def test_answers_a_frame_with_its_own_id_and_settings(socket):
    socket.send_text(json.dumps({"prompt": "red"}))
    socket.send_bytes(_frame(41, (1920, 1080)))

    answer = _next(socket, "bytes")

    assert FRAME_ID.unpack_from(answer)[0] == 41
    picture = Image.open(io.BytesIO(answer[8:]))
    assert picture.size == (704, 384)
    red, green, _ = picture.getpixel((10, 10))
    assert red > 200 and green < 50


def test_a_wide_frame_is_cropped_not_squeezed(socket, pipeline):
    """A circle in a 1080p frame stays round."""
    pipeline.live_engine.render = lambda image, params: image
    wide = Image.new("RGB", (1920, 1080))
    ImageDraw.Draw(wide).ellipse([760, 340, 1160, 740], fill="white")
    buffer = io.BytesIO()
    wide.save(buffer, "PNG")
    socket.send_bytes(FRAME_ID.pack(1) + buffer.getvalue())

    seen = np.asarray(Image.open(io.BytesIO(_next(socket, "bytes")[8:])).convert("L")) > 127

    assert abs(int(seen.any(0).sum()) - int(seen.any(1).sum())) <= 2


def test_frames_that_arrive_during_a_render_are_replaced_not_queued(socket, pipeline):
    _status(socket, "ready")
    engine = pipeline.live_engine
    engine.hold.clear()
    socket.send_bytes(_frame(1))
    assert engine.started.wait(5)
    for frame_id in range(2, 9):
        socket.send_bytes(_frame(frame_id))
    # A settings error is answered by the receiving side, which proves that all
    # frames sent before it have arrived.
    socket.send_text('{"steps": 99}')
    _status(socket, "error")
    engine.hold.set()

    answered = [FRAME_ID.unpack_from(_next(socket, "bytes"))[0] for _ in range(2)]

    assert answered == [1, 8]


@pytest.mark.parametrize(
    ("bad", "complaint"),
    [
        (lambda ws: ws.send_text('{"strength": 7}'), "strength"),
        (lambda ws: ws.send_text('{"medium": "crayon"}'), "crayon|unknown medium"),
        (lambda ws: ws.send_text("not json"), "JSON"),
        (lambda ws: ws.send_bytes(FRAME_ID.pack(1) + b"not an image"), "Could not read"),
        (lambda ws: ws.send_bytes(_frame(1, (5000, 8))), "larger than"),
    ],
)
def test_bad_input_is_explained_and_the_session_survives(socket, bad, complaint):
    import re

    bad(socket)
    assert re.search(complaint, _status(socket, "error")["detail"])

    socket.send_bytes(_frame(5))
    assert FRAME_ID.unpack_from(_next(socket, "bytes"))[0] == 5


def test_every_failing_frame_is_answered_and_the_session_goes_on(socket):
    """The page waits for an answer, so a repeated error must be sent again."""
    socket.send_text('{"prompt": "explode"}')
    for frame_id in (1, 2, 3):
        socket.send_bytes(_frame(frame_id))
        answer = _status(socket, "error")
        assert answer["frame"] == frame_id
        assert "out of memory" in answer["detail"]

    socket.send_text('{"prompt": "blue"}')
    socket.send_bytes(_frame(2))
    assert FRAME_ID.unpack_from(_next(socket, "bytes"))[0] == 2


def test_says_busy_while_a_clip_holds_the_model_then_catches_up(socket):
    from app.gpu import gpu_lock

    _status(socket, "ready")
    with gpu_lock.hold("clip"):
        socket.send_bytes(_frame(3))
        assert _status(socket, "busy")["doing"] == "clip"
    assert FRAME_ID.unpack_from(_next(socket, "bytes"))[0] == 3


def test_a_waiting_canvas_hears_when_a_clip_starts_and_ends(socket):
    from app.gpu import gpu_lock

    _status(socket, "ready")
    with gpu_lock.hold("styles"):
        assert _status(socket, "busy")["doing"] == "styles"
    _status(socket, "ready")


def test_loading_is_only_announced_when_something_loads(socket):
    assert _next(socket, "text")["state"] == "ready"


def test_model_that_cannot_load_gives_the_reason(socket):
    socket.send_text('{"model": "sd15-lcm"}')
    assert _status(socket, "error")["detail"] == "No weights"


def test_foreign_page_cannot_open_the_canvas(pipeline):
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from app.main import App

    client = TestClient(App().app, base_url="http://localhost")
    for headers in (
        {"host": "localhost", "origin": "https://evil.example"},
        {"host": "attacker.example"},
    ):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/live", headers=headers):
                pass


def test_canvas_renders_between_the_frames_of_a_clip(socket):
    """Only for a job that lets others in, and only with the model it has loaded."""
    from app.gpu import gpu_lock

    _status(socket, "ready")
    with gpu_lock.hold("clip", shares=True):
        for frame_id in (1, 2, 3):
            socket.send_bytes(_frame(frame_id))
            deadline = time.monotonic() + 10
            while not gpu_lock._waiting and time.monotonic() < deadline:
                time.sleep(0.005)
            gpu_lock.pause()
            assert FRAME_ID.unpack_from(_next(socket, "bytes"))[0] == frame_id

        socket.send_text('{"model": "sd15-lcm"}')
        assert _status(socket, "busy")["doing"] == "clip"


def test_a_job_never_waits_for_a_visitor_who_left():
    from app.gpu import GpuBusy, GpuLock

    lock = GpuLock()
    with lock.hold("clip", shares=True):
        lock.pause()  # Nobody there
        with pytest.raises(GpuBusy), lock.visit(timeout=0.01):
            pass
        lock.pause()  # Came and gave up

        failed = threading.Event()

        def fail():
            try:
                with lock.visit(timeout=10):
                    raise MemoryError
            except MemoryError:
                failed.set()

        visitor = threading.Thread(target=fail)
        visitor.start()
        while not lock._waiting:
            time.sleep(0.001)
        lock.pause()  # Returns although the visit went wrong
        assert failed.wait(5)
        visitor.join()


def test_visitors_take_turns_and_the_end_of_the_job_sends_them_off():
    from app.gpu import GpuBusy, GpuLock

    lock, inside, most, visits, turned_away = GpuLock(), 0, 0, [], []

    def visitor(name):
        nonlocal inside, most
        try:
            with lock.visit(timeout=30):
                inside += 1
                most = max(most, inside)
                time.sleep(0.005)
                inside -= 1
                visits.append(name)
        except GpuBusy:
            turned_away.append(name)

    threads = [threading.Thread(target=visitor, args=(name,)) for name in range(5)]
    with lock.hold("clip", shares=True):
        for thread in threads:
            thread.start()
        while lock._waiting < 5:
            time.sleep(0.001)
        for _ in range(3):
            lock.pause()
    for thread in threads:
        thread.join(5)

    assert (len(visits), len(turned_away), most) == (3, 2, 1)


def test_the_last_status_is_repeated(monkeypatch, request):
    """The page takes silence for a lost connection."""
    monkeypatch.setattr("app.live_session._BEAT_SECONDS", 0.05)
    socket = request.getfixturevalue("socket")
    assert _status(socket, "ready") == _status(socket, "ready")


def test_warm_up_leaves_the_gpu_to_somebody_who_draws(monkeypatch):
    sizes = []

    class Engine:
        def render(self, image, params):
            sizes.append(image.size)

    pipeline = SimpleNamespace(
        device="cuda",
        live_engine=Engine(),
        get_current_model=lambda: DEFAULT_MODEL,
        live_engine_for=lambda key: None,
    )
    monkeypatch.setattr("app.live_session.loaded_pipeline", lambda: pipeline)
    monkeypatch.setattr("app.live_session.get_pipeline", lambda: pipeline)

    warm_up()
    assert sizes == [(512, 512), (640, 448), (448, 640)]

    sizes.clear()
    monkeypatch.setattr(LiveSession, "connected", 1)
    warm_up()
    assert sizes == [(512, 512)]
