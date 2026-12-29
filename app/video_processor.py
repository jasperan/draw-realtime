"""Video-to-video batch processor using StreamDiffusion."""

import asyncio
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional, Dict
from PIL import Image

from app.clip import ClipWriter, probe_clip, read_frames, render_aligned
from app.availability import is_live
from app.config import MEDIUMS, MODELS, config
from app.gpu import gpu_lock
from app.library import clip_title, write_note
from app.live import LiveParams, clip_grid, output_size

logger = logging.getLogger(__name__)

# How often the live preview pair on disk is refreshed during a render.
_PREVIEW_INTERVAL_SECONDS = 0.5

# Where a clip starts to look painted while the picture still holds together from
# frame to frame.
CLIP_LOOK = {"strength": 0.45, "grain": 0.35}


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_FINISHED = (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)


class JobCancelled(Exception):
    """Raised inside a worker when its job was cancelled."""


# Jobs run one at a time anyway, since each holds the GPU. On asyncio's shared pool
# every queued job would block a thread that live tabs and requests need.
_job_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")


async def run_in_job_worker(body: Callable[..., bool], *args) -> bool:
    """Run a blocking job body after the jobs queued before it."""
    return await asyncio.get_running_loop().run_in_executor(_job_worker, body, *args)


def _remove_paths(*paths: str) -> None:
    """Best-effort cleanup for generated files and temp outputs."""
    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError:
            pass


@dataclass
class ProcessingJob:
    """Represents a video processing job."""

    job_id: str
    input_path: str
    output_path: str
    prompt: str
    model: str
    # Settings for the whole-frame engine. None renders through StreamDiffusion's
    # own two-step stream.
    params: Optional[LiveParams] = None
    medium: Optional[str] = None
    seed: int = -1  # Text-to-video only
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0
    current_frame: int = 0
    total_frames: int = 0
    fps: float = 30.0
    size: tuple[int, int] = (512, 512)  # Output size, in the shape of the input
    processing_fps: float = 0.0  # Actual processing speed
    eta_seconds: float = 0.0  # Estimated time remaining
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    # For real-time preview
    preview_frame_path: Optional[str] = None  # Path to latest output frame image
    input_frame_path: Optional[str] = None  # Path to corresponding input frame
    cancel_requested: bool = False

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "input_path": os.path.basename(self.input_path),
            "output_filename": os.path.basename(self.output_path),
            "prompt": self.prompt,
            "model": self.model,
            "medium": self.medium,
            "params": self.params.model_dump(exclude={"prompt"}) if self.params else None,
            "status": self.status.value,
            "progress": round(self.progress, 2),
            "current_frame": self.current_frame,
            "total_frames": self.total_frames,
            "fps": self.fps,
            "processing_fps": round(self.processing_fps, 1),
            "eta_seconds": round(self.eta_seconds, 0),
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "preview_frame": self.preview_frame_path,
            "input_frame": self.input_frame_path,
        }


def engine_params(
    model: str, prompt: str, medium: str | None = None, **dials: float | int | None
) -> LiveParams | None:
    """Settings for the whole-frame engine, or None if the clip does not need it.

    `dials` are LiveParams fields, None where the user said nothing. Raises
    ValueError for a setting that would have no effect.
    """
    dials = {name: value for name, value in dials.items() if value is not None}
    if medium is not None and medium not in MEDIUMS:
        raise ValueError(f"Unknown medium, use one of {', '.join(MEDIUMS)}")
    if is_live(model):
        if medium is None and not dials:
            return None
        return LiveParams(prompt=prompt, medium=medium, **{**CLIP_LOOK, **dials})
    if dials:
        raise ValueError(f"{MODELS[model].name} has no {next(iter(dials))} setting")
    return None


class VideoProcessor:
    """Processes videos through StreamDiffusion pipeline."""

    def __init__(self):
        self.jobs: Dict[str, ProcessingJob] = {}
        self.outputs_dir = Path(config.outputs_dir)
        self.uploads_dir = Path("uploads")
        self.preview_dir = Path("previews")  # For real-time frame previews
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)

    def delete_job(self, job_id: str) -> bool:
        """Forget a job, stopping it first if it is running. Returns True if it existed."""
        job = self.jobs.pop(job_id, None)
        if job is None:
            return False
        job.cancel_requested = True
        return True

    def create_job(
        self,
        input_path: str,
        prompt: str,
        model: str,
        medium: Optional[str] = None,
        **dials: float | int | None,
    ) -> ProcessingJob:
        """Create a new processing job. For `dials` see engine_params()."""
        params = engine_params(model, prompt, medium, **dials)
        self.cleanup_old_jobs()  # Opportunistic trim to bound memory growth.
        job_id = str(uuid.uuid4())[:8]
        output_path = str(self.outputs_dir / f"{clip_title(input_path)}_{medium or model}_{job_id}.mp4")

        clip = probe_clip(input_path)
        if Path(input_path).parent == self.uploads_dir:
            Path(input_path).touch()  # Still in use, see expire_uploads()
        job = ProcessingJob(
            job_id=job_id,
            input_path=input_path,
            output_path=output_path,
            prompt=prompt,
            model=model,
            params=params,
            total_frames=clip.frames,
            fps=clip.fps,
            size=output_size(clip.width, clip.height),
            medium=medium,
        )

        self.jobs[job_id] = job
        return job

    def create_generate_job(
        self,
        prompt: str,
        model: str,
        num_frames: int = 21,
        fps: float = 16.0,
        seed: int = -1,
    ) -> ProcessingJob:
        """Create a text-to-video generation job (MonarchRT).

        Unlike create_job(), this does not require an input video.
        """
        self.cleanup_old_jobs()
        job_id = str(uuid.uuid4())[:8]

        output_filename = f"generated_{job_id}_output.mp4"
        output_path = str(self.outputs_dir / output_filename)

        job = ProcessingJob(
            job_id=job_id,
            input_path="",  # No input for text-to-video
            output_path=output_path,
            prompt=prompt,
            model=model,
            total_frames=num_frames,
            fps=fps,
            seed=seed,
        )

        self.jobs[job_id] = job
        return job

    async def process_generate_job(self, job_id: str, pipeline) -> bool:
        """Async entry point for a MonarchRT text-to-video job.

        Runs the blocking body (CUDA inference, cv2, ffmpeg) on the job
        worker so the FastAPI event loop stays responsive for status
        polling and new uploads while a job is in flight.
        """
        job = self.jobs.get(job_id)
        if not job:
            return False
        return await run_in_job_worker(self.run_generate_job, job, pipeline)

    def run_generate_job(self, job: "ProcessingJob", pipeline) -> bool:
        """Blocking body of process_generate_job. Runs in a worker thread.

        Holds the GPU for the entire run so concurrent jobs can't
        swap the loaded model out from under us.
        """
        writer = None
        with gpu_lock.hold("text"):
            try:
                self._begin(job, pipeline)
                pipeline.update_prompt(job.prompt)
                size = pipeline.get_output_resolution()
                job.progress = 5.0

                frames = pipeline.generate_video(
                    prompt=job.prompt,
                    num_frames=job.total_frames,
                    width=size[0],
                    height=size[1],
                    seed=job.seed,
                )
                if not frames:
                    raise ValueError("MonarchRT generation returned no frames")

                job.total_frames = len(frames)
                writer = ClipWriter(job.output_path, size, job.fps)
                for index, frame in enumerate(frames, 1):
                    if job.cancel_requested:
                        raise JobCancelled
                    writer.write(frame)
                    job.current_frame = index
                    job.progress = 80.0 + 20.0 * index / len(frames)
                writer.close()
                if job.cancel_requested:  # Stopped while ffmpeg finished the file
                    _remove_paths(job.output_path)
                    raise JobCancelled
                self._save_preview(job, None, frames[-1])
                return self._complete(job)
            except Exception as e:
                if writer is not None:
                    writer.abort()
                return self._fail_job(job, e, "MonarchRT generation error")

    async def process_job(self, job_id: str, pipeline) -> bool:
        """Async entry point for a video-to-video job.

        The blocking per-frame work (cv2 reads, model inference, preview
        writes, ffmpeg re-encode) runs on the job worker so the event
        loop stays free to serve /api/job/* polling while a job is running.
        """
        job = self.jobs.get(job_id)
        if not job:
            return False
        return await run_in_job_worker(self.run_job, job, pipeline)

    def run_job(self, job: "ProcessingJob", pipeline) -> bool:
        """Blocking body of process_job. Runs in a worker thread.

        Holds the GPU for the whole run so a concurrent job can't
        swap the loaded model between frames. Between two frames, a live
        canvas that uses the same model gets its turn.
        """
        writer = None
        with gpu_lock.hold("clip", shares=True):
            try:
                self._begin(job, pipeline)
                writer = self._render_clip(job, pipeline)
                writer.close()
                if job.cancel_requested:  # Stopped while ffmpeg finished the file
                    _remove_paths(job.output_path)
                    raise JobCancelled
                return self._complete(job)
            except Exception as e:
                if writer is not None:
                    writer.abort()
                return self._fail_job(job, e, "Processing error")

    def _render_clip(self, job: "ProcessingJob", pipeline) -> Optional[ClipWriter]:
        """Render every frame of the job's clip and return the open writer."""
        grid = clip_grid(*job.size)
        frames = (frame.resize(grid, Image.Resampling.LANCZOS) for frame in read_frames(job.input_path))
        if job.params is not None:
            engine = pipeline.live_engine
            if engine is None:
                raise ValueError("Media and strength need ACCELERATION=xformers")
            pairs = render_aligned(frames, lambda frame: engine.render(frame, job.params))
        else:
            subject = job.prompt
            pipeline.update_prompt(MEDIUMS[job.medium].describe(subject) if job.medium else subject)
            pairs = render_aligned(frames, pipeline.predict, pipeline.frame_lag)

        writer = ClipWriter(job.output_path, job.size, job.fps, audio_from=job.input_path)
        try:
            started = last_preview = time.monotonic()
            for index, (source, output) in enumerate(pairs, 1):
                if job.cancel_requested:
                    raise JobCancelled
                writer.write(output)
                gpu_lock.pause()

                now = time.monotonic()
                job.current_frame = index
                # Frame counts from some containers are estimates or zero.
                job.total_frames = max(job.total_frames, index)
                job.progress = 100.0 * index / job.total_frames
                job.processing_fps = index / max(now - started, 1e-6)
                job.eta_seconds = (job.total_frames - index) / job.processing_fps
                if index == 1 or now - last_preview >= _PREVIEW_INTERVAL_SECONDS:
                    self._save_preview(job, source.resize(job.size), output.resize(job.size))
                    last_preview = now
        except BaseException:
            writer.abort()
            raise
        return writer

    def _begin(self, job: "ProcessingJob", pipeline) -> None:
        """Mark the job running and make sure its model is loaded."""
        if job.cancel_requested:
            raise JobCancelled
        job.status = JobStatus.PROCESSING
        job.started_at = time.time()
        if job.model != pipeline.get_current_model() and not pipeline.load_model(job.model):
            reason = getattr(pipeline, "load_error", None)
            raise ValueError(f"Failed to load model {job.model}" + (f": {reason}" if reason else ""))

    def _save_preview(self, job: "ProcessingJob", source: Optional[Image.Image], output: Image.Image) -> None:
        """Replace the job's preview images. Atomic, so readers never see half a JPEG."""

        def save(image: Image.Image, kind: str) -> str:
            name = f"{job.job_id}_{kind}.jpg"
            temporary = self.preview_dir / f".{name}"
            image.save(temporary, "JPEG", quality=88)
            temporary.replace(self.preview_dir / name)
            return name

        if source is not None:
            job.input_frame_path = save(source, "input")
        job.preview_frame_path = save(output, "output")

    @staticmethod
    def _complete(job: "ProcessingJob") -> bool:
        job.progress = 100.0
        job.eta_seconds = 0.0
        job.completed_at = time.time()
        job.status = JobStatus.COMPLETED
        dials = job.params.model_dump(include={"strength", "steps", "grain", "seed"}) if job.params else {}
        write_note(
            job.output_path,
            source=clip_title(job.input_path) if job.input_path else None,
            prompt=job.prompt,
            medium=job.medium,
            model=job.model,
            **dials,
        )
        return True

    def _fail_job(self, job: "ProcessingJob", error: Exception, message: str) -> bool:
        """Record why a job stopped and remove what it wrote."""
        job.completed_at = time.time()
        if isinstance(error, JobCancelled):
            job.status = JobStatus.CANCELLED
            _remove_paths(
                str(self.preview_dir / f"{job.job_id}_input.jpg"),
                str(self.preview_dir / f"{job.job_id}_output.jpg"),
            )
            return False
        job.status = JobStatus.FAILED
        job.error = str(error)
        logger.error("%s for job %s", message, job.job_id, exc_info=error)
        return False

    def get_job(self, job_id: str) -> Optional[ProcessingJob]:
        """Get a job by ID."""
        return self.jobs.get(job_id)

    def get_all_jobs(self) -> list:
        """Get all jobs."""
        return [job.to_dict() for job in self.jobs.values()]

    def cleanup_old_jobs(self, max_age_hours: int = 24):
        """Remove old completed/failed jobs."""
        now = time.time()
        max_age_seconds = max_age_hours * 3600

        to_remove = []
        for job_id, job in self.jobs.items():
            if job.status in _FINISHED:
                if job.completed_at and (now - job.completed_at) > max_age_seconds:
                    to_remove.append(job_id)

        for job_id in to_remove:
            del self.jobs[job_id]


# Global processor instance
_processor: Optional[VideoProcessor] = None


def get_processor() -> VideoProcessor:
    """Get or create the global processor instance."""
    global _processor
    if _processor is None:
        _processor = VideoProcessor()
    return _processor
