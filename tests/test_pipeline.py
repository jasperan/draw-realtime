"""Tests for app/pipeline.py - model switching logic (all GPU ops mocked)."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import torch
from huggingface_hub import constants as hub_constants
from PIL import Image

# conftest.py already mocks sys.modules for utils.wrapper and streamdiffusion
from app.config import MODELS
from app.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Helper to create Pipeline instance without loading a real model
# ---------------------------------------------------------------------------


def _make_bare_pipeline():
    """Create a Pipeline instance with __init__ skipped."""
    from app.pipeline import Pipeline

    p = Pipeline.__new__(Pipeline)
    p.device = "cpu"
    p.dtype = torch.float16
    p.current_model_key = None
    p.current_pipeline_type = None
    p.stream = None
    p.diffusers_pipe = None
    p.flux_pipe = None
    p.monarchrt_pipe = None
    p.current_prompt = "test prompt"
    p.current_negative_prompt = "bad"
    p.load_error = None
    p._flux_prompt = None
    p.live_engine = None
    p._parked = None
    return p


# ---------------------------------------------------------------------------
# Pipeline class tests (mocked model loading)
# ---------------------------------------------------------------------------


class TestPipelineModelSwitching:
    """Test model loading/switching logic without real models."""

    def test_unknown_model_returns_false(self):
        """load_model returns False for unknown model key."""
        p = _make_bare_pipeline()
        result = p.load_model("nonexistent-model")
        assert result is False

    def test_get_available_models(self):
        """get_available_models returns dict of model keys to descriptions."""
        p = _make_bare_pipeline()
        result = p.get_available_models()
        assert isinstance(result, dict)
        assert "sd-turbo" in result

    def test_get_current_model_initially_none(self):
        """get_current_model returns None when nothing is loaded."""
        p = _make_bare_pipeline()
        assert p.get_current_model() is None

    def test_get_output_resolution_default(self):
        """get_output_resolution returns config default when no model loaded."""
        p = _make_bare_pipeline()
        w, h = p.get_output_resolution()
        assert w > 0
        assert h > 0

    def test_get_output_resolution_flux_model(self):
        """get_output_resolution uses model-specific resolution for FLUX."""
        p = _make_bare_pipeline()
        p.current_model_key = "flux2-klein"
        w, h = p.get_output_resolution()
        assert w == 512
        assert h == 512


class TestPipelineUpdatePrompt:
    """Test prompt update logic."""

    def test_update_prompt_changes_current(self):
        p = _make_bare_pipeline()
        p.update_prompt("new prompt")
        assert p.current_prompt == "new prompt"

    def test_update_prompt_noop_same_prompt(self):
        p = _make_bare_pipeline()
        p.update_prompt("test prompt")  # same as initial
        assert p.current_prompt == "test prompt"

    def test_update_negative_prompt(self):
        p = _make_bare_pipeline()
        p.update_prompt("new", negative_prompt="new negative")
        assert p.current_negative_prompt == "new negative"

    def test_update_prompt_calls_stream(self):
        p = _make_bare_pipeline()
        mock_stream = MagicMock()
        p.stream = mock_stream
        p.update_prompt("updated prompt")
        mock_stream.stream.update_prompt.assert_called_once_with("updated prompt")


class TestPipelinePredict:
    """Test predict logic with mocked pipelines."""

    def test_predict_without_a_model_says_why(self):
        p = _make_bare_pipeline()
        p.load_error = "No weights"
        with pytest.raises(RuntimeError, match="No weights"):
            p.predict(Image.new("RGB", (64, 64)))

    def test_predict_with_diffusers_pipe(self):
        p = _make_bare_pipeline()
        p.current_pipeline_type = "diffusers"
        p.current_model_key = "hyper-sdxl"

        mock_pipe = MagicMock()
        output_img = Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8))
        mock_pipe.return_value.images = [output_img]
        p.diffusers_pipe = mock_pipe

        img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        result = p.predict(img)
        assert result is output_img

    def test_predict_passes_model_errors_on(self):
        """Swallowed errors once turned into videos with frames missing."""
        p = _make_bare_pipeline()
        p.current_model_key = "hyper-sdxl"
        p.diffusers_pipe = MagicMock(side_effect=RuntimeError("GPU OOM"))
        with pytest.raises(RuntimeError, match="GPU OOM"):
            p.predict(Image.new("RGB", (64, 64)))

    def test_flux_reads_each_prompt_once(self):
        p = _make_bare_pipeline()
        p.current_model_key = "flux2-klein"
        p.flux_pipe = MagicMock()
        p.flux_pipe.encode_prompt.return_value = ("embeds", None)
        frame = Image.new("RGB", (64, 64))

        p.current_prompt = "a dog"
        p.predict(frame)
        p.predict(frame)
        assert p.flux_pipe.encode_prompt.call_count == 1
        p.current_prompt = "a cat"
        p.predict(frame)
        assert p.flux_pipe.encode_prompt.call_count == 2


class TestPipelineCleanup:
    """Test _cleanup method."""

    def test_cleanup_sets_references_to_none(self):
        with patch("torch.cuda.empty_cache"):
            p = _make_bare_pipeline()
            p.stream = MagicMock()
            p.diffusers_pipe = MagicMock()
            p.flux_pipe = MagicMock()

            p._cleanup()

            assert p.stream is None
            assert p.diffusers_pipe is None
            assert p.flux_pipe is None


# ---------------------------------------------------------------------------
# A live model next to a job's model, and where weights come from
# ---------------------------------------------------------------------------


class _Gpu:
    """Loads pretend models of a few GB onto a pretend GPU."""

    def __init__(self, monkeypatch, pipeline, room_gb):
        self.pipeline, self.room, self.loads, self.on_gpu = pipeline, room_gb, [], {}
        self.cached = set(MODELS)
        monkeypatch.setattr("app.pipeline.unavailable_reason", lambda key: None)
        monkeypatch.setattr(
            Pipeline, "_fits_beside", lambda _self, model: self.free() >= (model.vram_gb or 99)
        )
        monkeypatch.setattr(
            Pipeline, "_dispose_stream", staticmethod(lambda stream: self.on_gpu.pop(stream.key))
        )
        monkeypatch.setattr(Pipeline, "_streamdiffusion_set_prompt", lambda _self, prompt: None)
        monkeypatch.setattr(pipeline, "_load_streamdiffusion_model", self._live, raising=False)
        monkeypatch.setattr(pipeline, "_load_flux_4bit_model", self._flux, raising=False)

    def free(self):
        return self.room - sum(self.on_gpu.values())

    def _load(self, model, size):
        key = next(key for key, value in MODELS.items() if value is model)
        self.loads.append((key, "cache" if hub_constants.HF_HUB_OFFLINE else "online"))
        if key not in self.cached and hub_constants.HF_HUB_OFFLINE:
            raise OSError("not in the cache")
        if self.free() < size:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return key

    def _live(self, model):
        key = self._load(model, 3)
        self.on_gpu[key] = 3
        self.pipeline.stream = SimpleNamespace(key=key)
        self.pipeline.live_engine = f"engine of {key}"

    def _flux(self, model):
        self._load(model, self.flux_needs)
        self.pipeline.flux_pipe = object()

    flux_needs = 7


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    return _make_bare_pipeline()


def test_live_model_stays_next_to_a_model_that_fits(monkeypatch, pipeline):
    gpu = _Gpu(monkeypatch, pipeline, room_gb=12)
    pipeline.load_model("sd-turbo")

    assert pipeline.load_model("flux-klein-4bit")
    assert pipeline.get_current_model() == "flux-klein-4bit"
    assert pipeline.live_engine is None
    assert pipeline.live_engine_for("sd-turbo") == "engine of sd-turbo"
    assert pipeline.live_engine_for("sd15-lcm") is None

    assert pipeline.load_model("sd-turbo")
    assert pipeline.live_engine == "engine of sd-turbo"
    assert pipeline.flux_pipe is None and pipeline._parked is None
    assert [key for key, _ in gpu.loads] == ["sd-turbo", "flux-klein-4bit"]


def test_live_model_makes_room_when_both_do_not_fit(monkeypatch, pipeline):
    gpu = _Gpu(monkeypatch, pipeline, room_gb=8)
    pipeline.load_model("sd-turbo")

    assert pipeline.load_model("flux-klein-4bit")
    assert pipeline.live_engine_for("sd-turbo") is None
    assert gpu.on_gpu == {}


def test_live_model_makes_room_when_the_estimate_was_wrong(monkeypatch, pipeline):
    gpu = _Gpu(monkeypatch, pipeline, room_gb=12)
    gpu.flux_needs = 11
    pipeline.load_model("sd-turbo")

    assert pipeline.load_model("flux-klein-4bit")
    assert pipeline.live_engine_for("sd-turbo") is None
    assert gpu.loads[1:] == [("flux-klein-4bit", "cache")] * 2


def test_a_frame_that_runs_out_of_memory_is_rendered_without_the_live_model(monkeypatch, pipeline):
    gpu = _Gpu(monkeypatch, pipeline, room_gb=12)
    pipeline.load_model("sd-turbo")
    pipeline.load_model("flux-klein-4bit")

    def predict(image):
        if gpu.on_gpu:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return image

    monkeypatch.setattr(pipeline, "_predict", predict, raising=False)
    assert pipeline.predict("frame") == "frame"

    monkeypatch.setattr(gpu, "on_gpu", {"something else": 1})
    with pytest.raises(torch.cuda.OutOfMemoryError):
        pipeline.predict("frame")


def test_network_is_only_used_for_what_is_not_on_this_disk(monkeypatch, pipeline):
    gpu = _Gpu(monkeypatch, pipeline, room_gb=12)
    pipeline.load_model("sd-turbo")
    assert gpu.loads == [("sd-turbo", "cache")]

    gpu.cached.remove("sd15-lcm")
    assert pipeline.load_model("sd15-lcm")
    assert gpu.loads[1:] == [("sd15-lcm", "cache"), ("sd15-lcm", "online")]
    assert pipeline.load_error is None
    assert hub_constants.HF_HUB_OFFLINE is False


def test_a_model_that_cannot_load_gives_up_after_the_network(monkeypatch, pipeline):
    gpu = _Gpu(monkeypatch, pipeline, room_gb=5)
    assert not pipeline.load_model("flux-klein-4bit")
    assert "out of memory" in pipeline.load_error
    assert gpu.loads == [("flux-klein-4bit", "cache")]


def test_flux_keeps_no_gradients_in_a_worker_thread(pipeline):
    weights = torch.ones(2, requires_grad=True)
    pipeline.current_model_key = "flux-klein-4bit"
    pipeline.flux_pipe = MagicMock()
    pipeline.flux_pipe.encode_prompt.side_effect = lambda prompt: (weights * 2, None)

    with ThreadPoolExecutor(1) as worker:
        worker.submit(pipeline.predict, Image.new("RGB", (64, 64))).result()

    assert not pipeline.flux_pipe.call_args.kwargs["prompt_embeds"].requires_grad
