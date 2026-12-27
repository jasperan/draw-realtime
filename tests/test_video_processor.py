"""Tests for app/video_processor.py - job management and processing logic."""

import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# JobStatus enum
# ---------------------------------------------------------------------------


class TestJobStatus:
    def test_status_values(self):
        from app.video_processor import JobStatus

        assert JobStatus.PENDING == "pending"
        assert JobStatus.PROCESSING == "processing"
        assert JobStatus.COMPLETED == "completed"
        assert JobStatus.FAILED == "failed"


# ---------------------------------------------------------------------------
# ProcessingJob
# ---------------------------------------------------------------------------


class TestProcessingJob:
    def test_to_dict(self):
        from app.video_processor import ProcessingJob

        job = ProcessingJob(
            job_id="abc123",
            input_path="/videos/in.mp4",
            output_path="/outputs/out.mp4",
            prompt="test prompt",
            model="sd-turbo",
            total_frames=100,
        )
        d = job.to_dict()
        assert d["job_id"] == "abc123"
        assert d["status"] == "pending"
        assert d["total_frames"] == 100
        assert d["input_path"] == "in.mp4"
        assert d["output_filename"] == "out.mp4"

    def test_default_values(self):
        from app.video_processor import ProcessingJob, JobStatus

        job = ProcessingJob(
            job_id="x",
            input_path="in.mp4",
            output_path="out.mp4",
            prompt="p",
            model="m",
        )
        assert job.status == JobStatus.PENDING
        assert job.progress == 0.0
        assert job.error is None
        assert job.created_at > 0


# ---------------------------------------------------------------------------
# VideoProcessor
# ---------------------------------------------------------------------------


class TestVideoProcessor:
    @pytest.fixture
    def processor(self, tmp_path):
        """Create a VideoProcessor with temp directories."""
        from app.video_processor import VideoProcessor

        with patch("app.video_processor.config") as mock_config:
            mock_config.outputs_dir = str(tmp_path / "outputs")
            p = VideoProcessor()
            # Override directories to use tmp_path
            p.outputs_dir = tmp_path / "outputs"
            p.uploads_dir = tmp_path / "uploads"
            p.preview_dir = tmp_path / "previews"
            p.outputs_dir.mkdir(exist_ok=True)
            p.uploads_dir.mkdir(exist_ok=True)
            p.preview_dir.mkdir(exist_ok=True)
            return p

    def test_create_job(self, processor, create_dummy_video):
        """create_job creates a valid ProcessingJob."""
        video = create_dummy_video("input.mp4")

        job = processor.create_job(
            input_path=str(video),
            prompt="test",
            model="sd-turbo",
        )
        assert job.job_id in processor.jobs
        assert job.total_frames > 0
        assert job.prompt == "test"
        assert job.model == "sd-turbo"

    def test_create_job_invalid_video(self, processor, tmp_path):
        """create_job raises ValueError for invalid video."""
        bad_path = tmp_path / "bad.mp4"
        bad_path.write_bytes(b"not a video")

        with pytest.raises(ValueError, match="Cannot open video"):
            processor.create_job(
                input_path=str(bad_path),
                prompt="test",
                model="sd-turbo",
            )

    def test_get_job(self, processor, create_dummy_video):
        """get_job returns existing job or None."""
        video = create_dummy_video("input.mp4")
        job = processor.create_job(str(video), "test", "sd-turbo")

        assert processor.get_job(job.job_id) is job
        assert processor.get_job("nonexistent") is None

    def test_get_all_jobs(self, processor, create_dummy_video):
        """get_all_jobs returns list of dicts."""
        video = create_dummy_video("input.mp4")
        processor.create_job(str(video), "test1", "sd-turbo")
        processor.create_job(str(video), "test2", "sd-turbo")

        jobs = processor.get_all_jobs()
        assert len(jobs) == 2
        assert all(isinstance(j, dict) for j in jobs)

    def test_cleanup_old_jobs(self, processor, create_dummy_video):
        """cleanup_old_jobs removes old completed/failed jobs."""
        from app.video_processor import JobStatus

        video = create_dummy_video("input.mp4")
        job = processor.create_job(str(video), "old", "sd-turbo")

        # Simulate completed job
        job.status = JobStatus.COMPLETED
        job.completed_at = time.time() - 25 * 3600  # 25 hours ago

        processor.cleanup_old_jobs(max_age_hours=24)
        assert processor.get_job(job.job_id) is None

    def test_cleanup_keeps_recent_jobs(self, processor, create_dummy_video):
        """cleanup_old_jobs keeps recent completed jobs."""
        from app.video_processor import JobStatus

        video = create_dummy_video("input.mp4")
        job = processor.create_job(str(video), "recent", "sd-turbo")

        job.status = JobStatus.COMPLETED
        job.completed_at = time.time() - 1 * 3600  # 1 hour ago

        processor.cleanup_old_jobs(max_age_hours=24)
        assert processor.get_job(job.job_id) is not None

    def test_cleanup_ignores_processing_jobs(self, processor, create_dummy_video):
        """cleanup_old_jobs doesn't remove in-progress jobs."""
        from app.video_processor import JobStatus

        video = create_dummy_video("input.mp4")
        job = processor.create_job(str(video), "processing", "sd-turbo")
        job.status = JobStatus.PROCESSING

        processor.cleanup_old_jobs(max_age_hours=0)
        assert processor.get_job(job.job_id) is not None


# ---------------------------------------------------------------------------
# get_processor singleton
# ---------------------------------------------------------------------------


def test_get_processor_singleton():
    """get_processor returns the same instance."""
    from app.video_processor import get_processor
    import app.video_processor as vp

    # Reset global state
    vp._processor = None

    with patch("app.video_processor.config") as mock_config:
        mock_config.outputs_dir = "/tmp/test_outputs"
        p1 = get_processor()
        p2 = get_processor()
        assert p1 is p2

    # Clean up
    vp._processor = None


# ---------------------------------------------------------------------------
# Worker failure semantics
# ---------------------------------------------------------------------------


class _FakePipeline:
    """Minimal pipeline double, which can be told to fail."""

    frame_lag = 0
    live_engine = None

    def __init__(self, load_ok=True, predict_ok=True):
        self.load_ok = load_ok
        self.predict_ok = predict_ok
        self.current_pipeline_type = "stream"

    def get_current_model(self):
        return "other-model"

    def load_model(self, key):
        return self.load_ok

    def update_prompt(self, prompt):
        self.prompt = prompt

    def get_output_resolution(self):
        return (64, 64)

    def predict(self, image):
        if not self.predict_ok:
            raise RuntimeError("the model failed")
        return image


class TestWorkerFailures:
    @pytest.fixture
    def processor(self, tmp_path):
        from app.video_processor import VideoProcessor

        with patch("app.video_processor.config") as mock_config:
            mock_config.outputs_dir = str(tmp_path / "outputs")
            p = VideoProcessor()
        p.outputs_dir = tmp_path / "outputs"
        p.uploads_dir = tmp_path / "uploads"
        p.preview_dir = tmp_path / "previews"
        for d in (p.outputs_dir, p.uploads_dir, p.preview_dir):
            d.mkdir(exist_ok=True)
        return p

    def test_job_fails_when_every_frame_prediction_fails(self, processor, create_dummy_video):
        """A model that fails must FAIL the job, not 'complete' an empty video."""
        from app.video_processor import JobStatus

        video = create_dummy_video("in.mp4")
        job = processor.create_job(str(video), "p", "sd-turbo")
        ok = processor.run_job(job, _FakePipeline(predict_ok=False))

        assert ok is False
        assert job.status == JobStatus.FAILED
        assert job.error == "the model failed"
        assert not Path(job.output_path).exists()

    def test_job_fails_when_model_load_fails(self, processor, create_dummy_video):
        from app.video_processor import JobStatus

        video = create_dummy_video("in.mp4")
        job = processor.create_job(str(video), "p", "sd-turbo")
        ok = processor.run_job(job, _FakePipeline(load_ok=False))

        assert ok is False
        assert job.status == JobStatus.FAILED
        assert "Failed to load model" in job.error


class _LaggingPipeline(_FakePipeline):
    """Like StreamDiffusion: answers one frame late, starting with junk."""

    frame_lag = 1

    def __init__(self):
        super().__init__()
        self.buffer = Image.new("RGB", (64, 64), "magenta")

    def predict(self, image):
        image, self.buffer = self.buffer, image
        return image


class TestEngineParams:
    def test_any_dial_reaches_the_engine(self):
        from app.video_processor import engine_params

        assert engine_params("sd-turbo", "a dog") is None
        assert engine_params("sd-turbo", "a dog", "oil").medium == "oil"
        assert engine_params("sd-turbo", "a dog", seed=7).seed == 7

    @pytest.mark.parametrize("dial", ["strength", "steps", "seed", "grain"])
    def test_a_dial_without_effect_is_refused(self, dial):
        from app.video_processor import engine_params

        with pytest.raises(ValueError, match=dial):
            engine_params("flux2-klein", "a dog", **{dial: 1})


class TestClipJobs:
    @pytest.fixture
    def processor(self, tmp_path):
        from app.video_processor import VideoProcessor

        with patch("app.video_processor.config") as mock_config:
            mock_config.outputs_dir = str(tmp_path / "outputs")
            p = VideoProcessor()
        p.preview_dir = tmp_path / "previews"
        p.preview_dir.mkdir()
        return p

    def test_render_starts_on_the_first_frame_and_keeps_them_all(self, processor, create_dummy_video):
        from app.clip import read_frames

        job = processor.create_job(str(create_dummy_video("in.mp4")), "p", "sd-turbo")
        assert processor.run_job(job, _LaggingPipeline())

        frames = list(read_frames(job.output_path))
        assert len(frames) == job.total_frames == job.current_frame == 10
        red, green, blue = np.asarray(frames[0]).reshape(-1, 3).mean(0)
        assert not (red > 200 and green < 60 and blue > 200), "the junk buffer reached the video"

    def test_params_go_to_the_live_engine_in_the_clips_own_shape(self, processor, tmp_path):
        import cv2

        from app.clip import read_frames
        from app.library import read_note

        clip = tmp_path / "wide.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
        for _ in range(3):
            writer.write(np.zeros((180, 320, 3), np.uint8))
        writer.release()

        seen = []

        class Engine:
            def render(self, image, params):
                seen.append((image.size, params.medium))
                return image

        pipeline = _FakePipeline()
        pipeline.live_engine = Engine()
        job = processor.create_job(str(clip), "a dog", "sd-turbo", "oil")
        assert processor.run_job(job, pipeline)
        assert seen == [((704, 384), "oil")] * 3
        assert next(iter(read_frames(job.output_path))).size == (694, 390)
        assert read_note(Path(job.output_path)) == {
            "source": "wide",
            "prompt": "a dog",
            "medium": "oil",
            "model": "sd-turbo",
            "strength": 0.45,
            "grain": 0.35,
            "steps": 2,
            "seed": 2,
        }

    def test_a_medium_becomes_words_for_other_models(self, processor, create_dummy_video):
        job = processor.create_job(str(create_dummy_video("in.mp4")), "a dog", "flux2-klein", "pencil")
        pipeline = _FakePipeline()
        assert processor.run_job(job, pipeline), job.error
        assert "pencil" in pipeline.prompt and "a dog" in pipeline.prompt

    def test_one_failed_frame_fails_the_job(self, processor, create_dummy_video):
        """A video with holes would run out of step with its sound."""
        job = processor.create_job(str(create_dummy_video("in.mp4")), "p", "sd-turbo")
        pipeline = _FakePipeline()
        calls = []

        def predict(image):
            calls.append(image)
            if len(calls) == 6:
                raise RuntimeError("CUDA out of memory")
            return image

        pipeline.predict = predict
        assert not processor.run_job(job, pipeline)
        assert (job.status, job.error) == ("failed", "CUDA out of memory")
        assert list(processor.outputs_dir.iterdir()) == []

    def test_a_stop_during_the_final_encode_leaves_no_file(self, processor, create_dummy_video):
        from app.clip import ClipWriter

        job = processor.create_job(str(create_dummy_video("in.mp4")), "p", "sd-turbo")
        close = ClipWriter.close

        def close_while_user_stops(writer):
            job.cancel_requested = True
            close(writer)

        with patch.object(ClipWriter, "close", close_while_user_stops):
            assert not processor.run_job(job, _FakePipeline())
        assert job.status == "cancelled"
        assert list(processor.outputs_dir.iterdir()) == []

    def test_text_to_video_keeps_the_models_size(self, processor):
        from app.clip import read_frames

        class Generator(_FakePipeline):
            def get_output_resolution(self):
                return (832, 480)

            def generate_video(self, **_):
                return [Image.new("RGB", (832, 480))] * 3

        job = processor.create_generate_job("a cat", "monarchrt-wan", num_frames=3)
        assert processor.run_generate_job(job, Generator()), job.error
        assert [frame.size for frame in read_frames(job.output_path)] == [(832, 480)] * 3

    def test_deleting_a_running_job_stops_it_and_leaves_no_files(self, processor, create_dummy_video):
        from app.video_processor import JobStatus

        job = processor.create_job(str(create_dummy_video("in.mp4")), "p", "sd-turbo")
        pipeline = _FakePipeline(predict_ok=True)
        rendered = []

        def predict(image):
            rendered.append(image)
            if len(rendered) == 3:
                processor.delete_job(job.job_id)
            return image

        pipeline.predict = predict
        assert not processor.run_job(job, pipeline)
        assert job.status == JobStatus.CANCELLED
        assert len(rendered) < 10
        assert list(processor.outputs_dir.iterdir()) == []
        assert list(processor.preview_dir.iterdir()) == []


class TestMultiStyleFailures:
    @pytest.fixture
    def ms(self, tmp_path):
        from app.multistyle import MultiStyleProcessor

        with patch("app.multistyle.config") as mock_config:
            mock_config.outputs_dir = str(tmp_path / "outputs")
            return MultiStyleProcessor()

    def test_invalid_video_leaves_no_job_dir(self, ms, tmp_path):
        bad = tmp_path / "bad.mp4"
        bad.write_bytes(b"not a video")
        with pytest.raises(ValueError):
            ms.create_job(str(bad))
        assert list(ms.outputs_dir.iterdir()) == []

    def test_failing_style_raises_and_removes_output(self, ms, create_dummy_video):
        video = create_dummy_video("in.mp4")
        job = ms.create_job(str(video))
        pipe = _FakePipeline(predict_ok=False)
        pipe.current_pipeline_type = "flux"
        with pytest.raises(RuntimeError, match="the model failed"):
            ms.generate_style_video(job, pipe, "slug", "desc", 0)
        assert list(Path(job.output_dir).iterdir()) == []

    def test_a_description_from_the_user_is_not_replaced(self, ms, create_dummy_video):
        job = ms.create_job(str(create_dummy_video("in.mp4")))
        job.description = "two dogs on a beach"
        pipe = _FakePipeline(predict_ok=True)
        pipe.current_pipeline_type = "flux"
        with patch.object(ms, "analyze_video_with_llava") as analyze:
            assert ms.run_job(job, pipe), job.error
        analyze.assert_not_called()
        assert job.description == "two dogs on a beach"
        assert Path(job.grid_output).stat().st_size > 0

    def test_stopping_keeps_finished_styles_and_drops_the_open_one(self, ms, create_dummy_video):
        job = ms.create_job(str(create_dummy_video("in.mp4")))
        job.description = "a dog"
        pipe = _FakePipeline(predict_ok=True)
        pipe.current_pipeline_type = "flux"
        rendered = []

        def predict(image):
            rendered.append(image)
            if len(rendered) == 13:  # Third frame of the second style
                job.cancel_requested = True
            return image

        pipe.predict = predict
        assert not ms.run_job(job, pipe), job.error
        assert job.status == "cancelled"
        assert len(rendered) == 13
        oil = f"in_oil-painting_{job.job_id}.mp4"
        assert sorted(p.name for p in ms.outputs_dir.iterdir()) == [oil, f"{oil}.json"]

    def test_unreachable_llava_stops_before_anything_is_painted(self, ms, create_dummy_video):
        """Five videos of "a video scene" are twenty minutes of GPU time for nothing."""
        job = ms.create_job(str(create_dummy_video("in.mp4")))
        pipe = _FakePipeline()
        with patch("app.multistyle._ollama_generate", return_value=None):
            assert not ms.run_job(job, pipe)
        assert "describe the clip yourself" in job.error
        assert job.completed_outputs == []

    def test_results_appear_in_the_library_with_a_note(self, ms, create_dummy_video):
        from app.library import read_note

        job = ms.create_job(str(create_dummy_video("0a1b2c3d_dog.mp4")))
        job.description = "a dog"
        pipe = _FakePipeline()
        pipe.current_pipeline_type = "flux"
        assert ms.run_job(job, pipe), job.error

        grid = ms.outputs_dir / f"dog_five-styles_{job.job_id}.mp4"
        assert read_note(grid)["style"] == "five styles"
        assert len(list(ms.outputs_dir.glob("dog_*.mp4"))) == 6

    def test_flux_load_failure_raises(self, ms, create_dummy_video):
        video = create_dummy_video("in.mp4")
        job = ms.create_job(str(video))
        pipe = _FakePipeline(load_ok=False)
        with pytest.raises(ValueError, match="Failed to load FLUX.2"):
            ms.generate_style_video(job, pipe, "slug", "desc", 0)
