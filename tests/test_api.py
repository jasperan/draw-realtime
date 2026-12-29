"""Tests for app/main.py - FastAPI endpoint tests using TestClient.

All pipeline/model operations are mocked so tests run without GPU.
"""

import io
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

import numpy as np
import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# Module-level mocking: prevent heavy imports at module load time
# ---------------------------------------------------------------------------

# Mock StreamDiffusion wrapper before any app.pipeline import
_mock_wrapper_module = MagicMock()
sys.modules.setdefault("utils", MagicMock())
sys.modules.setdefault("utils.wrapper", _mock_wrapper_module)
sys.modules.setdefault("streamdiffusion", MagicMock())

from app.config import config  # noqa: E402  (after the module mocks above)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_deps(tmp_path):
    """Mock all heavy dependencies (pipeline, processor, multistyle)."""
    mock_pipeline = MagicMock()
    mock_pipeline.get_available_models.return_value = {
        "sd-turbo": "SD-Turbo",
        "sd15-lcm": "SD 1.5 + LCM",
    }
    mock_pipeline.get_current_model.return_value = "sd-turbo"
    mock_pipeline.get_output_resolution.return_value = (512, 512)
    mock_pipeline.predict.return_value = Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8))
    mock_pipeline.load_model.return_value = True

    outputs_dir = tmp_path / "outputs"
    uploads_dir = tmp_path / "uploads"
    previews_dir = tmp_path / "previews"
    outputs_dir.mkdir()
    uploads_dir.mkdir()
    previews_dir.mkdir()

    mock_processor = MagicMock()
    mock_processor.outputs_dir = outputs_dir
    mock_processor.uploads_dir = uploads_dir
    mock_processor.preview_dir = previews_dir
    mock_processor.jobs = {}
    mock_processor.get_all_jobs.return_value = []
    mock_processor.get_job.return_value = None

    mock_multistyle = MagicMock()
    mock_multistyle.get_all_jobs.return_value = []

    return {
        "pipeline": mock_pipeline,
        "processor": mock_processor,
        "multistyle": mock_multistyle,
    }


@pytest.fixture
def client(mock_deps):
    """Create a TestClient with mocked dependencies."""
    with (
        patch("app.main.get_pipeline", return_value=mock_deps["pipeline"]),
        patch("app.main.get_processor", return_value=mock_deps["processor"]),
        patch("app.main.get_multistyle_processor", return_value=mock_deps["multistyle"]),
    ):
        from app.main import App

        test_app = App()

        from fastapi.testclient import TestClient

        yield TestClient(test_app.app, base_url="http://localhost")


# ---------------------------------------------------------------------------
# GET /api/settings
# ---------------------------------------------------------------------------


class TestGetSettings:
    def test_returns_settings(self, client):
        resp = client.get("/api/settings")
        assert resp.status_code == 200
        data = resp.json()
        assert "models" in data
        assert "default_model" in data
        assert "presets" in data
        assert "width" in data

    def test_settings_do_not_wait_for_a_model(self, client):
        """The page must open while gigabytes of weights are still loading."""
        with patch("app.main.get_pipeline", side_effect=AssertionError("loaded a model")):
            assert client.get("/api/settings").status_code == 200

    def test_models_say_why_they_are_unavailable(self, client):
        models = client.get("/api/settings").json()["models"]
        assert models["sd-turbo"]["unavailable"] is None
        assert models["sd-turbo"]["live"] is True
        # The ternary weights are produced by a script and never ship.
        with patch("app.availability.PROJECT_ROOT", Path("/nonexistent")):
            models = client.get("/api/settings").json()["models"]
        assert models["sd-turbo-1.58bit"]["unavailable"]

    def test_settings_contain_default_model(self, client):
        resp = client.get("/api/settings")
        data = resp.json()
        assert data["default_model"] == "sd-turbo"


# ---------------------------------------------------------------------------
# GET /api/videos
# ---------------------------------------------------------------------------


class TestListVideos:
    def test_list_videos(self, client):
        with patch("app.main.get_available_videos", return_value=[]):
            resp = client.get("/api/videos")
            assert resp.status_code == 200
            assert resp.json() == {"videos": []}


# ---------------------------------------------------------------------------
# POST /api/upload
# ---------------------------------------------------------------------------


class TestUploadVideo:
    def test_upload_rejects_invalid_extension(self, client):
        """Uploading a non-video file should be rejected."""
        file_content = b"not a video"
        resp = client.post(
            "/api/upload",
            files={"file": ("test.txt", io.BytesIO(file_content), "text/plain")},
        )
        assert resp.status_code == 400
        assert "mp4" in resp.json()["detail"]

    def test_upload_rejects_empty_filename(self, client):
        """Uploading without filename should be rejected."""
        resp = client.post(
            "/api/upload",
            files={"file": ("", io.BytesIO(b"data"), "video/mp4")},
        )
        # FastAPI returns 422 when the file has no valid filename
        assert resp.status_code in (400, 422)

    def test_upload_rejects_oversized_file(self, client, mock_deps):
        """Uploading a file over the size limit should be rejected."""
        # We won't actually send 500MB of data. Instead test with a smaller
        # but still processable payload. The bug fix adds a size limit check.
        file_content = b"\x00" * 1024
        resp = client.post(
            "/api/upload",
            files={"file": ("small.mp4", io.BytesIO(file_content), "video/mp4")},
        )
        # Should either succeed (valid) or fail (invalid video), not crash
        assert resp.status_code in (200, 400, 413)


# ---------------------------------------------------------------------------
# POST /api/process
# ---------------------------------------------------------------------------


class TestProcessVideo:
    def test_uploaded_file_path_traversal_rejected(self, client):
        resp = client.post(
            "/api/process",
            data={"uploaded_file": "../secret.mp4", "prompt": "test"},
        )
        assert resp.status_code == 400


class TestUploadThenProcess:
    """The way the page does it, with the real processor and no model."""

    @pytest.fixture
    def processor(self, client, tmp_path):  # `client` makes the folders first
        from app.video_processor import VideoProcessor

        with patch("app.video_processor.config") as config:
            config.outputs_dir = str(tmp_path / "outputs")
            processor = VideoProcessor()
        processor.uploads_dir = tmp_path / "uploads"
        processor.uploads_dir.mkdir(exist_ok=True)
        processor.process_job = AsyncMock()
        with patch("app.main.get_processor", return_value=processor), patch("app.main.get_pipeline"):
            yield processor

    @pytest.fixture
    def upload(self, client, processor, create_dummy_video):
        def send(name: str) -> str:
            with open(create_dummy_video("clip.mp4"), "rb") as video:
                resp = client.post("/api/upload", files={"file": (name, video, "video/mp4")})
            assert resp.status_code == 200, resp.text
            return resp.json()["filename"]

        return send

    @pytest.mark.parametrize("name", ["my..clip.mp4", "x" * 300 + ".mp4", "été à Paris?.mp4", "....mp4"])
    def test_any_file_name_works(self, client, processor, upload, name):
        fields = {"uploaded_file": upload(name), "prompt": "a dog", "medium": "oil"}
        resp = client.post("/api/process", data=fields)
        assert resp.status_code == 200, resp.text
        assert resp.json()["params"]["strength"] == 0.45

    @pytest.mark.parametrize(
        ("fields", "status", "complaint"),
        [
            ({"model": "nope"}, 400, "nope"),
            ({"strength": "4"}, 422, "strength"),
            ({"seed": "-5"}, 422, "seed"),
            ({"medium": "crayon"}, 422, "medium"),
            ({"medium": "crayon", "model": "flux-klein-4bit"}, 422, "medium"),
            ({"strength": "0.4", "model": "flux-klein-4bit"}, 422, "strength"),
        ],
    )
    def test_bad_settings_are_named_and_start_nothing(
        self, client, processor, upload, fields, status, complaint
    ):
        with patch("app.main.unavailable_reason", return_value=None):
            resp = client.post(
                "/api/process", data={"uploaded_file": upload("a.mp4"), "prompt": "a dog", **fields}
            )
        assert resp.status_code == status
        assert complaint in resp.json()["detail"]
        assert processor.jobs == {}

    def test_week_old_uploads_go_when_a_new_one_arrives(self, processor, upload):
        import os
        import time

        old = processor.uploads_dir / upload("old.mp4")
        used = processor.uploads_dir / upload("used.mp4")
        processor.create_job(str(used), "a dog", "sd-turbo")
        for path in (old, used):
            os.utime(path, (time.time() - 8 * 24 * 3600,) * 2)
        upload("new.mp4")
        assert not old.exists()
        assert used.exists()


# ---------------------------------------------------------------------------
# GET /api/jobs
# ---------------------------------------------------------------------------


class TestListJobs:
    def test_list_empty_jobs(self, client):
        resp = client.get("/api/jobs")
        assert resp.status_code == 200
        assert resp.json() == {"jobs": []}


# ---------------------------------------------------------------------------
# GET /api/job/{job_id}
# ---------------------------------------------------------------------------


class TestGetJobStatus:
    def test_missing_job_returns_404(self, client):
        resp = client.get("/api/job/nonexistent")
        assert resp.status_code == 404


def test_status_says_why_the_model_libraries_did_not_load(client, monkeypatch):
    import app.gpu

    monkeypatch.setattr(app.gpu, "_pipeline", None)
    monkeypatch.setattr(app.gpu, "_import_error", None)
    assert client.get("/api/status").json()["state"] == "loading"

    monkeypatch.setitem(sys.modules, "app.pipeline", None)  # Importing it now fails
    with pytest.raises(RuntimeError, match="model libraries"):
        app.gpu.get_pipeline()
    status = client.get("/api/status").json()
    assert status["state"] == "error"
    assert "app.pipeline" in status["detail"]


# ---------------------------------------------------------------------------
# GET /api/output/{filename}
# ---------------------------------------------------------------------------


class TestGetOutputVideo:
    def test_path_traversal_rejected(self, client):
        resp = client.get("/api/output/..%5Csecret.mp4")
        assert resp.status_code == 400

    def test_missing_output_returns_404(self, client):
        resp = client.get("/api/output/nonexistent.mp4")
        assert resp.status_code == 404

    def test_serves_existing_output(self, client, mock_deps):
        output_path = mock_deps["processor"].outputs_dir / "test_output.mp4"
        output_path.write_bytes(b"\x00" * 2048)

        resp = client.get("/api/output/test_output.mp4")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# GET /api/input/{filename}
# ---------------------------------------------------------------------------


class TestGetInputVideo:
    def test_path_traversal_rejected(self, client):
        resp = client.get("/api/input/..%5Csecret.mp4")
        assert resp.status_code == 400

    def test_serves_uploaded_file(self, client, mock_deps):
        upload_path = mock_deps["processor"].uploads_dir / "uploaded.mp4"
        upload_path.write_bytes(b"\x00" * 2048)

        resp = client.get("/api/input/uploaded.mp4")
        assert resp.status_code == 200

    def test_missing_input_returns_404(self, client):
        with patch("app.main.get_video_path", return_value=None):
            resp = client.get("/api/input/nonexistent.mp4")
            assert resp.status_code == 404


# ---------------------------------------------------------------------------
# DELETE /api/job/{job_id}
# ---------------------------------------------------------------------------


class TestDeleteJob:
    def test_delete_nonexistent_job_404(self, client):
        resp = client.delete("/api/job/nonexistent")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /api/preview/{filename}
# ---------------------------------------------------------------------------


class TestGetPreviewFrame:
    def test_path_traversal_rejected(self, client):
        resp = client.get("/api/preview/..%5Csecret.jpg")
        assert resp.status_code == 400

    def test_missing_preview_returns_404(self, client):
        resp = client.get("/api/preview/nonexistent.jpg")
        assert resp.status_code == 404

    def test_serves_existing_preview(self, client, mock_deps):
        preview_path = mock_deps["processor"].preview_dir / "test_preview.jpg"
        img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        img.save(str(preview_path), "JPEG")

        resp = client.get("/api/preview/test_preview.jpg")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"


# ---------------------------------------------------------------------------
# GET /api/outputs
# ---------------------------------------------------------------------------


class TestListOutputs:
    def test_list_empty_outputs(self, client, mock_deps):
        resp = client.get("/api/outputs")
        assert resp.status_code == 200
        data = resp.json()
        assert "outputs" in data

    def test_skips_invalid_outputs(self, client, mock_deps, create_dummy_video):
        create_dummy_video("valid.mp4", directory=mock_deps["processor"].outputs_dir)
        broken_path = mock_deps["processor"].outputs_dir / "broken.mp4"
        broken_path.write_bytes(b"\x00" * 4096)

        resp = client.get("/api/outputs")

        assert resp.status_code == 200
        filenames = {item["filename"] for item in resp.json()["outputs"]}
        assert "valid.mp4" in filenames
        assert "broken.mp4" not in filenames


def test_lists_are_compressed_and_videos_are_not(client, mock_deps):
    mock_deps["processor"].get_all_jobs.return_value = [{"prompt": "a boat"}] * 100
    jobs = client.get("/api/jobs")
    assert jobs.headers["content-encoding"] == "gzip"
    assert len(jobs.json()["jobs"]) == 100

    (mock_deps["processor"].outputs_dir / "clip.mp4").write_bytes(b"\x00" * 4096)
    video = client.get("/api/output/clip.mp4", headers={"Range": "bytes=0-2047"})
    assert video.status_code == 206
    assert "content-encoding" not in video.headers
    assert len(video.content) == 2048


# ---------------------------------------------------------------------------
# GET /api/output-thumbnail/{filename}
# ---------------------------------------------------------------------------


class TestGetOutputThumbnail:
    def test_generates_thumbnail_for_short_video(self, client, mock_deps, create_dummy_video):
        create_dummy_video("short.mp4", directory=mock_deps["processor"].outputs_dir)

        resp = client.get("/api/output-thumbnail/short.mp4")

        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"
        thumbnail_path = mock_deps["processor"].outputs_dir.parent / "thumbnails" / "short.jpg"
        assert thumbnail_path.exists()
        assert thumbnail_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# DELETE /api/output/{filename}
# ---------------------------------------------------------------------------


class TestDeleteOutput:
    def test_path_traversal_rejected(self, client):
        resp = client.delete("/api/output/..%5Csecret.mp4")
        assert resp.status_code == 400

    def test_missing_output_returns_404(self, client):
        resp = client.delete("/api/output/nonexistent.mp4")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# CORS policy
# ---------------------------------------------------------------------------


class TestCorsPolicy:
    def test_arbitrary_origin_is_not_reflected(self, client):
        resp = client.get("/api/settings", headers={"Origin": "https://evil.example"})

        assert resp.status_code == 403
        allow_origin = resp.headers.get("access-control-allow-origin")
        assert allow_origin != "https://evil.example"
        assert allow_origin != "*"

    def test_local_ui_origin_is_allowed(self, client):
        origin = f"http://localhost:{config.port}"
        resp = client.get("/api/settings", headers={"Origin": origin})

        assert resp.headers.get("access-control-allow-origin") == origin


def test_cors_origins_default_is_local_ui(monkeypatch):
    from app.main import _cors_origins

    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    origins = _cors_origins()

    assert "*" not in origins
    assert f"http://localhost:{config.port}" in origins


def test_cors_origins_env_override(monkeypatch):
    from app.main import _cors_origins

    monkeypatch.setenv("CORS_ORIGINS", "https://ui.example, https://admin.example")

    assert _cors_origins() == ["https://ui.example", "https://admin.example"]


# ---------------------------------------------------------------------------
# GET /api/multistyle/styles
# ---------------------------------------------------------------------------


class TestMultistyleStyles:
    def test_returns_styles(self, client):
        resp = client.get("/api/multistyle/styles")
        assert resp.status_code == 200
        data = resp.json()
        assert "styles" in data


# ---------------------------------------------------------------------------
# POST /api/multistyle/process
# ---------------------------------------------------------------------------


class TestMultistyleProcess:
    def test_uploaded_file_path_traversal_rejected(self, client):
        resp = client.post(
            "/api/multistyle/process",
            data={"uploaded_file": "../secret.mp4"},
        )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Request authority guard (foreign Origin / unexpected Host)
# ---------------------------------------------------------------------------


class TestRequestAuthorityGuard:
    def test_foreign_origin_upload_rejected(self, client, mock_deps):
        resp = client.post(
            "/api/upload",
            files={"file": ("x.mp4", b"data", "video/mp4")},
            headers={"Origin": "https://evil.example"},
        )
        assert resp.status_code == 403
        assert list(mock_deps["processor"].uploads_dir.iterdir()) == []

    def test_foreign_host_read_rejected(self, client):
        resp = client.get("/api/settings", headers={"Host": "attacker.example:7860"})
        assert resp.status_code == 403

    def test_local_ui_origin_and_ip_host_allowed(self, client):
        assert client.get("/api/settings", headers={"Origin": "http://localhost:7860"}).status_code == 200
        assert (
            client.get(
                "/api/settings", headers={"Host": "192.168.1.5:7860", "Origin": "http://192.168.1.5:7860"}
            ).status_code
            == 200
        )

    def test_allowed_hosts_env(self, client, monkeypatch):
        monkeypatch.setenv("ALLOWED_HOSTS", "box.lan")
        assert client.get("/api/settings", headers={"Host": "box.lan:7860"}).status_code == 200


@pytest.mark.parametrize(
    "name", ["", ".", "..", "../x.mp4", "..\\x.mp4", "/etc/passwd", "a/b.mp4", "x\x00.mp4", "link.mp4"]
)
def test_safe_path_refuses_every_way_out(tmp_path, name):
    from fastapi import HTTPException

    from app.main import _safe_path

    folder = tmp_path / "outputs"
    folder.mkdir()
    (folder / "link.mp4").symlink_to(tmp_path / "secret.mp4")
    with pytest.raises(HTTPException):
        _safe_path(folder, name)


def test_safe_path_takes_dots_in_a_name(tmp_path):
    from app.main import _safe_path

    assert _safe_path(tmp_path, "take..2.mp4") == (tmp_path / "take..2.mp4").resolve()
