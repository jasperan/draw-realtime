"""Multi-style FLUX video generator with LLaVA preprocessing."""

import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional, Dict, List
import cv2
from PIL import Image

from app.clip import ClipWriter, open_clip, probe_clip, read_frames, render_aligned
from app.config import MODELS, config
from app.gpu import gpu_lock
from app.library import clip_title, write_note
from app.live import clip_grid, output_size
from app.video_processor import JobCancelled, run_in_job_worker

_FLUX_PIPELINE_TYPES = {"flux", "flux-quantized", "flux-4bit"}

# Full-precision FLUX.2 klein with its text encoder, plus room to work.
_FULL_FLUX_BYTES = 18 * 1024**3


def flux_model_that_fits() -> str:
    """Full precision when the GPU has room for it, otherwise the 4-bit build."""
    import torch

    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < _FULL_FLUX_BYTES:
        return "flux-klein-4bit"
    return "flux2-klein"


# Ollama HTTP API. The CLI doesn't accept image attachments — the old
# `ollama run llava` + `[img]...[/img]` stdin trick was a no-op that
# silently fell back to the "A video scene" default on every call.
_ollama_host = os.getenv("OLLAMA_HOST") or "localhost:11434"  # Ollama's own variable has no scheme
OLLAMA_BASE_URL = (_ollama_host if "://" in _ollama_host else f"http://{_ollama_host}").rstrip("/")


def _ollama_generate(
    model: str,
    prompt: str,
    images: Optional[List[str]] = None,
    timeout: int = 60,
) -> Optional[str]:
    """POST to Ollama's /api/generate and return the text response.

    Returns None on any transport, HTTP, or decode failure (callers then
    fall back to text-only handling).
    """
    payload: Dict = {"model": model, "prompt": prompt, "stream": False}
    if images:
        payload["images"] = images
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, OSError) as e:
        print(f"Ollama API error ({model}): {e}")
        return None
    text = (data.get("response") or "").strip()
    return text or None


class MultiStyleStatus(str, Enum):
    PENDING = "pending"
    ANALYZING = "analyzing"  # LLaVA phase
    GENERATING = "generating"  # FLUX phase
    CREATING_GRID = "creating_grid"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# The 5 painting styles
STYLES = [
    ("oil-painting", "oil painting with rich textures and classic brushstrokes"),
    ("watercolor", "soft flowing watercolor painting"),
    ("impressionist", "impressionist style with visible brushstrokes like Monet"),
    ("pop-art", "bold pop art style with vibrant colors like Warhol"),
    ("ukiyo-e", "ukiyo-e Japanese woodblock print style"),
]


@dataclass
class MultiStyleJob:
    """Represents a multi-style video processing job."""

    job_id: str
    input_path: str
    output_dir: str
    status: MultiStyleStatus = MultiStyleStatus.PENDING
    description: str = ""  # LLaVA description
    current_style_index: int = 0
    current_style_name: str = ""
    style_progress: float = 0.0  # Progress within current style (0-100)
    overall_progress: float = 0.0  # Overall progress (0-100)
    completed_outputs: List[str] = field(default_factory=list)
    grid_output: Optional[str] = None
    error: Optional[str] = None
    cancel_requested: bool = False
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    fps: float = 30.0
    total_frames: int = 0
    size: tuple[int, int] = (512, 512)  # Output size, in the shape of the input

    def path_for(self, name: str) -> str:
        return str(Path(self.output_dir) / f"{clip_title(self.input_path)}_{name}_{self.job_id}.mp4")

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "input_path": os.path.basename(self.input_path),
            "status": self.status.value,
            "description": self.description,
            "current_style_index": self.current_style_index,
            "current_style_name": self.current_style_name,
            "style_progress": round(self.style_progress, 2),
            "overall_progress": round(self.overall_progress, 2),
            "completed_outputs": [os.path.basename(path) for path in self.completed_outputs],
            "grid_output": self.grid_output and os.path.basename(self.grid_output),
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "total_styles": len(STYLES),
        }


class MultiStyleProcessor:
    """Processes videos through LLaVA + FLUX multi-style pipeline."""

    def __init__(self):
        self.jobs: Dict[str, MultiStyleJob] = {}
        self.outputs_dir = Path(config.outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def create_job(self, input_path: str) -> MultiStyleJob:
        """Create a new multi-style processing job."""
        job_id = str(uuid.uuid4())[:8]

        clip = probe_clip(input_path)
        job = MultiStyleJob(
            job_id=job_id,
            input_path=input_path,
            output_dir=str(self.outputs_dir),
            fps=clip.fps,
            total_frames=clip.frames,
            size=output_size(clip.width, clip.height),
        )

        self.jobs[job_id] = job
        return job

    def _sample_frames(self, video_path: str, num_frames: int = 5) -> List[Image.Image]:
        """Sample evenly-spaced frames from a video."""
        cap = open_clip(video_path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < num_frames:
            num_frames = max(1, total_frames)

        # Calculate frame indices to sample
        indices = (
            [int(i * (total_frames - 1) / (num_frames - 1)) for i in range(num_frames)]
            if num_frames > 1
            else [total_frames // 2]
        )

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))

        cap.release()
        return frames

    def _image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string."""
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def analyze_video_with_llava(self, video_path: str) -> str:
        """Analyze video frames with LLaVA via Ollama's HTTP API."""
        frames = self._sample_frames(video_path, num_frames=5)

        prompt = (
            "Describe what you see in this image in one sentence. "
            "Focus on the main subject, action, and setting."
        )

        descriptions: List[str] = []
        for i, frame in enumerate(frames):
            frame_resized = frame.copy()
            frame_resized.thumbnail((512, 512))  # smaller = faster
            img_base64 = self._image_to_base64(frame_resized)

            description = _ollama_generate("llava", prompt, images=[img_base64], timeout=60)
            if description:
                descriptions.append(description)
            else:
                print(f"LLaVA returned no description for frame {i}")

        if not descriptions:
            raise ValueError(
                f"LLaVA could not describe the clip. Is Ollama running at {OLLAMA_BASE_URL} with the llava "
                "model? You can also describe the clip yourself"
            )
        if len(descriptions) == 1:
            return descriptions[0]

        # Use a text model to merge frame descriptions into a single line.
        combined_prompt = (
            "Combine these frame descriptions into one coherent sentence "
            "describing the video:\n"
            + "\n".join(f"- {d}" for d in descriptions)
            + "\n\nProvide only the combined description, no other text."
        )
        merged = _ollama_generate("llama3.2", combined_prompt, timeout=30)
        if merged:
            return merged

        # Fallback: pick the middle frame's description.
        return descriptions[len(descriptions) // 2]

    def _build_prompt(self, description: str, style_desc: str) -> str:
        """Build the FLUX prompt from description and style."""
        return f"{description}, detailed, vibrant colors, {style_desc}"

    def generate_style_video(
        self,
        job: MultiStyleJob,
        pipeline,
        style_slug: str,
        style_desc: str,
        style_index: int,
        on_frame: Optional[Callable[[], None]] = None,
    ) -> str:
        """Generate a single style variant of the video. Blocking — called
        from the worker thread inside process_job."""
        job.current_style_index = style_index
        job.current_style_name = style_slug
        job.style_progress = 0.0

        prompt = self._build_prompt(job.description, style_desc)
        print(f"[{style_index + 1}/{len(STYLES)}] Generating {style_slug}: {prompt[:60]}...")

        if pipeline.current_pipeline_type not in _FLUX_PIPELINE_TYPES:
            model = flux_model_that_fits()
            if not pipeline.load_model(model):
                reason = getattr(pipeline, "load_error", None) or "see the server log"
                raise ValueError(f"Failed to load {MODELS[model].name}: {reason}")

        pipeline.update_prompt(prompt)

        output_path = job.path_for(style_slug)
        writer = ClipWriter(output_path, job.size, job.fps, audio_from=job.input_path)
        try:
            grid = clip_grid(*job.size)
            frames = (frame.resize(grid, Image.Resampling.LANCZOS) for frame in read_frames(job.input_path))
            pairs = render_aligned(frames, pipeline.predict)
            for index, (_, output) in enumerate(pairs, 1):
                if job.cancel_requested:
                    raise JobCancelled
                writer.write(output)
                job.total_frames = max(job.total_frames, index)
                job.style_progress = 100.0 * index / job.total_frames
                job.overall_progress = (style_index * 100 + job.style_progress) / len(STYLES)
                if on_frame is not None:
                    on_frame()
            writer.close()
        except BaseException:
            writer.abort()
            raise
        self._note(job, output_path, style_slug.replace("-", " "), pipeline.get_current_model())
        return output_path

    def create_comparison_grid(self, job: MultiStyleJob) -> Optional[str]:
        """Create a 2x3 comparison grid video using FFmpeg."""
        if len(job.completed_outputs) < len(STYLES):
            return None

        job.status = MultiStyleStatus.CREATING_GRID

        grid_output = job.path_for("five-styles")

        # Build FFmpeg filter for 2x3 grid
        # Layout: [0][1][2] / [3][4][original]
        inputs = []
        for i, path in enumerate(job.completed_outputs):
            inputs.extend(["-i", path])
        inputs.extend(["-i", job.input_path])  # Original as 6th

        # Scale all inputs to same size and create grid
        filter_complex = []
        for i in range(6):
            filter_complex.append(f"[{i}:v]scale={job.size[0]}:{job.size[1]},setsar=1[v{i}]")

        # Stack into 2x3 grid
        filter_complex.append(
            "[v0][v1][v2]hstack=inputs=3[top];"
            "[v3][v4][v5]hstack=inputs=3[bottom];"
            "[top][bottom]vstack=inputs=2[out]"
        )

        filter_str = ";".join(filter_complex)

        cmd = [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            filter_str,
            "-map",
            "[out]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            grid_output,
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            return grid_output
        else:
            print(f"FFmpeg grid error: {result.stderr}")
            return None

    async def process_job(self, job_id: str, pipeline) -> bool:
        """Async entry point. Dispatches the blocking body to the job
        worker so the event loop stays responsive to status polling."""
        job = self.jobs.get(job_id)
        if not job:
            return False
        return await run_in_job_worker(self.run_job, job, pipeline)

    def run_job(self, job: MultiStyleJob, pipeline) -> bool:
        """Blocking body of process_job. Runs in a worker thread, holds
        the GPU for the entire run so concurrent video-to-video
        jobs can't swap the FLUX model out mid-stream."""
        job.started_at = time.time()

        with gpu_lock.hold("styles"):
            try:
                if job.cancel_requested:
                    raise JobCancelled
                # Phase 1: Describe the video, unless the user already did.
                if not job.description:
                    job.status = MultiStyleStatus.ANALYZING
                    print("Analyzing video with LLaVA...")
                    job.description = self.analyze_video_with_llava(job.input_path)
                print(f"Description: {job.description}")

                # Phase 2: Render every style.
                job.status = MultiStyleStatus.GENERATING
                for i, (style_slug, style_desc) in enumerate(STYLES):
                    output_path = self.generate_style_video(job, pipeline, style_slug, style_desc, i)
                    job.completed_outputs.append(output_path)
                    print(f"  Completed: {os.path.basename(output_path)}")

                # Phase 3: Build the comparison grid.
                grid_path = self.create_comparison_grid(job)
                if grid_path:
                    job.grid_output = grid_path
                    self._note(job, grid_path, "five styles", pipeline.get_current_model())
                    print(f"Grid created: {os.path.basename(grid_path)}")

                job.status = MultiStyleStatus.COMPLETED
                job.completed_at = time.time()
                job.overall_progress = 100.0
                return True

            except JobCancelled:
                job.status = MultiStyleStatus.CANCELLED
                job.completed_at = time.time()
                return False

            except Exception as e:
                job.status = MultiStyleStatus.FAILED
                job.error = str(e)
                job.completed_at = time.time()
                print(f"Multi-style processing error: {e}")
                import traceback

                traceback.print_exc()
                return False

    @staticmethod
    def _note(job: MultiStyleJob, path: str, style: str, model: str) -> None:
        write_note(path, source=clip_title(job.input_path), prompt=job.description, style=style, model=model)

    def get_job(self, job_id: str) -> Optional[MultiStyleJob]:
        """Get a job by ID."""
        return self.jobs.get(job_id)

    def get_all_jobs(self) -> list:
        """Get all jobs."""
        return [job.to_dict() for job in self.jobs.values()]


# Global processor instance
_multistyle_processor: Optional[MultiStyleProcessor] = None


def get_multistyle_processor() -> MultiStyleProcessor:
    """Get or create the global multi-style processor instance."""
    global _multistyle_processor
    if _multistyle_processor is None:
        _multistyle_processor = MultiStyleProcessor()
    return _multistyle_processor
