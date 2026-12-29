"""draw-realtime server: live canvas, clip rendering and the web UI."""

import asyncio
import json
import ipaddress
import logging
import mimetypes
import os
import subprocess
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Form, WebSocket
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from app.availability import describe_models, unavailable_reason
from app.clip import probe_clip
from app.config import (
    DEFAULT_MODEL,
    DEFAULT_PRESET,
    DEFAULT_PROMPT,
    MEDIUMS,
    MODELS,
    PROMPT_PRESETS,
    config,
)
from app.gpu import get_pipeline, gpu_lock, import_error, loaded_pipeline
from app.library import VIDEO_EXTENSIONS, expire_uploads, probe_cache, read_note, remove_note, slug
from app.live_session import LiveSession, warm_up
from app.video_source import get_available_videos, get_video_path
from app.video_processor import get_processor
from app.multistyle import get_multistyle_processor, STYLES as MULTISTYLE_STYLES

# Fix mime type on Windows
mimetypes.add_type("application/javascript", ".js")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Upload stream chunk size: 1 MB. Small enough to bail fast on oversize uploads,
# large enough not to dominate per-request latency.
_UPLOAD_CHUNK_SIZE = 1024 * 1024
MAX_UPLOAD_SIZE = 500 * 1024 * 1024  # 500 MB


def _safe_path(base_dir: Path, filename: str) -> Path:
    """Validate `filename` and return its absolute path under `base_dir`.

    Rejects path separators, the parent folder and NUL bytes up front
    (cheap check that matches existing test expectations), then verifies
    the resolved path is actually contained in base_dir (defense against
    symlink tricks and edge-case OS quirks).
    """
    if filename in ("", ".", "..") or "/" in filename or "\\" in filename or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    try:
        base_resolved = Path(base_dir).resolve()
        candidate = (base_resolved / filename).resolve()
        candidate.relative_to(base_resolved)
    except (ValueError, OSError, RuntimeError):
        raise HTTPException(status_code=400, detail="Invalid filename")
    return candidate


def _cors_origins() -> list[str]:
    """Return the browser origins allowed to call the API.

    Defaults to the local UI origins, which is what the shipped frontend
    uses (it is mounted on this app and the Vite dev server proxies /api).
    Deployments that serve the UI from another origin must list it in the
    comma-separated CORS_ORIGINS environment variable.
    """
    configured = os.getenv("CORS_ORIGINS", "").strip()
    if configured:
        return [origin.strip() for origin in configured.split(",") if origin.strip()]
    return [f"http://localhost:{config.port}", f"http://127.0.0.1:{config.port}"]


def _allowed_hostnames() -> set[str]:
    """Hostnames a request may address: localhost plus ALLOWED_HOSTS entries.

    IP literals are always accepted (DNS rebinding needs a DNS name).
    """
    extra = os.getenv("ALLOWED_HOSTS", "")
    return {"localhost"} | {h.strip().lower() for h in extra.split(",") if h.strip()}


def _host_allowed(host_header: str) -> bool:
    try:
        hostname = urlsplit(f"//{host_header}").hostname
    except ValueError:
        return False
    if not hostname:
        return False
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return hostname.lower() in _allowed_hostnames()


def _origin_allowed(origin: str, host_header: str, allowed_origins: list[str]) -> bool:
    """Allow configured UI origins and the service's own origin (same-origin UI)."""
    if origin in allowed_origins:
        return True
    return urlsplit(origin).netloc.lower() == host_header.lower() and bool(host_header)


def _remove_if_exists(path: Path | str) -> None:
    """Best-effort removal for files that may already be gone."""
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _resolve_input_video_path(
    processor,
    *,
    uploaded_file: Optional[str],
    video_name: Optional[str],
) -> str:
    """Resolve the selected input video from uploads or the server library."""
    if uploaded_file:
        upload_path = _safe_path(processor.uploads_dir, uploaded_file)
        if not upload_path.exists():
            raise HTTPException(status_code=404, detail="Uploaded file not found")
        return str(upload_path)

    if video_name:
        input_path = get_video_path(video_name)
        if not input_path:
            raise HTTPException(status_code=404, detail="Video not found")
        return input_path

    raise HTTPException(status_code=400, detail="No video specified")


def _probe_video_metadata(video_path: Path) -> Optional[dict]:
    """Return basic metadata for a valid video, or None for corrupt files."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None

    if result.returncode != 0 or not result.stdout.strip():
        return None

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None

    streams = payload.get("streams") or []
    if not streams:
        return None

    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    duration_raw = (payload.get("format") or {}).get("duration")

    if width <= 0 or height <= 0:
        return None

    try:
        duration = float(duration_raw) if duration_raw is not None else 0.0
    except (TypeError, ValueError):
        duration = 0.0

    return {"width": width, "height": height, "duration": duration}


def _generate_video_thumbnail(video_path: Path, thumbnail_path: Path) -> bool:
    """Generate a thumbnail from the first usable frame of a video."""
    # Under a name of its own until it is complete, because a visitor may ask for the
    # same thumbnail meanwhile.
    partial = thumbnail_path.with_name(f".{uuid.uuid4().hex}.jpg")
    try:
        for filters in ("thumbnail,scale=320:-1", "scale=320:-1"):
            command = ["ffmpeg", "-y", "-i", str(video_path), "-vf", filters, "-frames:v", "1", str(partial)]
            try:
                result = subprocess.run(command, capture_output=True, timeout=10)
            except Exception:
                continue
            if result.returncode == 0 and partial.exists() and partial.stat().st_size > 0:
                partial.replace(thumbnail_path)
                return True
        return False
    finally:
        _remove_if_exists(partial)


def _thumbnail_for(video_path: Path) -> Optional[Path]:
    """The thumbnail of an output, made if it is missing or older than the video."""
    thumbnails_dir = video_path.parent.parent / "thumbnails"
    thumbnails_dir.mkdir(exist_ok=True)
    thumbnail_path = thumbnails_dir / f"{video_path.stem}.jpg"
    try:
        if thumbnail_path.stat().st_mtime >= video_path.stat().st_mtime:
            return thumbnail_path
    except FileNotFoundError:
        pass
    return thumbnail_path if _generate_video_thumbnail(video_path, thumbnail_path) else None


def _prepare_thumbnails(job) -> None:
    """Make the thumbnails of a finished job before somebody opens the library."""
    outputs = [job.output_path] if hasattr(job, "output_path") else [*job.completed_outputs, job.grid_output]
    for output in outputs:
        if output and Path(output).exists():
            _thumbnail_for(Path(output))


# Request/Response models
class SettingsResponse(BaseModel):
    """API settings response."""

    models: dict
    default_model: str
    default_prompt: str
    presets: dict
    default_preset: str
    width: int
    height: int
    mediums: dict


def _runnable_model(model: str) -> None:
    """Reject unknown models and ones this machine cannot load, with the reason."""
    if model not in MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model}")
    reason = unavailable_reason(model)
    if reason:
        raise HTTPException(status_code=503, detail=f"{MODELS[model].name} is not available: {reason}")


@asynccontextmanager
async def _preload_model(_app: FastAPI):
    """Load the default model in the background so the UI is up immediately."""

    def load() -> None:
        try:
            get_pipeline()
        except RuntimeError:
            logger.exception("The server runs without a model")
            return
        try:
            warm_up()
        except RuntimeError:  # CUDA errors. The canvas reports its own.
            logger.exception("The first picture will take longer")

    loading = asyncio.create_task(asyncio.to_thread(load))
    yield
    loading.cancel()


class _CompressText(GZipMiddleware):
    """gzip for lists, scripts and styles.

    Videos and pictures pass untouched: they would not get smaller, and players ask
    for byte ranges of the file as it is.
    """

    _LISTS = {"/api/outputs", "/api/videos", "/api/jobs", "/api/multistyle/jobs", "/api/settings"}

    async def __call__(self, scope, receive, send) -> None:
        path = scope.get("path", "")
        if path in self._LISTS or (path.startswith("/assets/") and path.endswith((".js", ".css"))):
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)


class App:
    """Main application class."""

    def __init__(self):
        self.app = FastAPI(title="draw-realtime", lifespan=_preload_model)
        self._setup_middleware()
        self._setup_routes()
        self._setup_static()

    def _setup_middleware(self):
        """Configure compression, CORS and the check of who is asking."""
        self.app.add_middleware(_CompressText, compresslevel=6)

        # This API is unauthenticated and can spawn ffmpeg/CUDA jobs, so it
        # must not be readable by arbitrary web pages: a wildcard origin
        # (or wildcard + credentials, which browsers only tolerate by
        # echoing the request origin) would hand any visited site the full
        # job/upload/delete API. See _cors_origins for the allowlist.
        allowed_origins = _cors_origins()
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # CORS only gates what a browser may *read*; simple cross-site POSTs
        # still execute and a DNS-rebinding page is same-origin. Reject, before
        # routing, requests with a foreign Origin or an unexpected Host name.
        # Registered after CORS so it runs first.
        @self.app.middleware("http")
        async def _request_authority_guard(request, call_next):
            host_header = request.headers.get("host", "")
            if not _host_allowed(host_header):
                return JSONResponse({"detail": "Unexpected Host"}, status_code=403)
            origin = request.headers.get("origin")
            if origin is not None and not _origin_allowed(origin, host_header, allowed_origins):
                return JSONResponse({"detail": "Cross-origin request rejected"}, status_code=403)
            return await call_next(request)

    def _setup_routes(self):
        """Set up API routes."""

        @self.app.get("/api/settings")
        async def get_settings() -> SettingsResponse:
            """Models, styles and defaults. Answers without waiting for a model to load."""
            return SettingsResponse(
                models=describe_models(),
                default_model=DEFAULT_MODEL,
                default_prompt=DEFAULT_PROMPT,
                presets={key: preset.model_dump() for key, preset in PROMPT_PRESETS.items()},
                default_preset=DEFAULT_PRESET,
                width=config.width,
                height=config.height,
                mediums={key: medium.name for key, medium in MEDIUMS.items()},
            )

        @self.app.get("/api/status")
        async def get_status():
            """What the GPU is doing right now."""
            pipeline = loaded_pipeline()
            model = pipeline.get_current_model() if pipeline else None
            busy = gpu_lock.holder is not None
            if pipeline is None:
                state = "error" if import_error() else "loading"
            elif model is None and not busy:
                state = "error"
            else:
                state = "busy" if busy else "ready"
            return JSONResponse(
                {
                    "state": state,
                    "model": model,
                    "detail": pipeline.load_error if pipeline else import_error(),
                }
            )

        @self.app.websocket("/ws/live")
        async def live(websocket: WebSocket):
            """Live canvas. See app/live_session.py for the protocol."""
            # HTTP middleware does not see WebSocket handshakes, and browsers
            # let any page open one, so apply the same Host and Origin rules.
            host_header = websocket.headers.get("host", "")
            origin = websocket.headers.get("origin")
            if not _host_allowed(host_header) or (
                origin is not None and not _origin_allowed(origin, host_header, _cors_origins())
            ):
                await websocket.close(code=1008)
                return
            await LiveSession(websocket).run()

        @self.app.get("/api/videos")
        def list_videos():
            """List available server-side videos."""
            return JSONResponse({"videos": get_available_videos()})

        @self.app.post("/api/upload")
        async def upload_video(file: UploadFile = File(...)):
            """Upload a video file for processing."""
            processor = get_processor()

            # Validate file type
            if not file.filename:
                raise HTTPException(status_code=400, detail="No filename provided")

            ext = Path(file.filename).suffix.lower()
            if ext not in VIDEO_EXTENSIONS:
                allowed = ", ".join(e[1:] for e in VIDEO_EXTENSIONS)
                raise HTTPException(status_code=400, detail=f"Not a video this app reads. Use {allowed}")

            # Files are read and written on other threads, or every open canvas stands still.
            in_use = {job.input_path for job in processor.jobs.values()}
            await asyncio.to_thread(expire_uploads, processor.uploads_dir, in_use)

            # The prefix keeps two uploads of the same name apart.
            safe_filename = f"{str(uuid.uuid4())[:8]}_{slug(file.filename)}{ext}"
            upload_path = processor.uploads_dir / safe_filename

            # Stream to disk in chunks and bail as soon as we exceed the size
            # limit. Previous implementation wrote the full upload first and
            # then checked the size, which let attackers fill the disk.
            bytes_written = 0
            try:
                try:
                    with open(upload_path, "wb") as buffer:
                        while True:
                            chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                            if not chunk:
                                break
                            bytes_written += len(chunk)
                            if bytes_written > MAX_UPLOAD_SIZE:
                                raise HTTPException(
                                    status_code=413,
                                    detail=(
                                        f"File too large. Maximum: {MAX_UPLOAD_SIZE // (1024 * 1024)} MB"
                                    ),
                                )
                            await asyncio.to_thread(buffer.write, chunk)
                finally:
                    await file.close()
            except HTTPException:
                _remove_if_exists(upload_path)
                raise

            try:
                clip = await asyncio.to_thread(probe_clip, str(upload_path))
            except ValueError:
                _remove_if_exists(upload_path)
                raise HTTPException(status_code=400, detail="Could not read video file")

            return JSONResponse(
                {
                    "filename": safe_filename,
                    "original_name": file.filename,
                    "path": str(upload_path),
                    "duration": round(clip.seconds, 1),
                    "fps": round(clip.fps, 1),
                    "width": clip.width,
                    "height": clip.height,
                    "frames": clip.frames,
                }
            )

        @self.app.post("/api/process")
        async def process_video(
            background_tasks: BackgroundTasks,
            video_name: str = Form(None),
            uploaded_file: str = Form(None),
            prompt: str = Form(DEFAULT_PROMPT),
            model: str = Form(DEFAULT_MODEL),
            medium: Optional[str] = Form(None),
            strength: Optional[float] = Form(None),
            steps: Optional[int] = Form(None),
            seed: Optional[int] = Form(None),
            grain: Optional[float] = Form(None),
        ):
            """Start rendering a clip.

            `medium` works with every model. `strength`, `steps`, `seed` and `grain`
            need one that can drive the live canvas. With none of them the clip goes
            through the model's own video stream.
            """
            processor = get_processor()
            _runnable_model(model)
            input_path = _resolve_input_video_path(
                processor,
                uploaded_file=uploaded_file,
                video_name=video_name,
            )
            try:
                job = processor.create_job(
                    input_path, prompt, model, medium, strength=strength, steps=steps, seed=seed, grain=grain
                )
            except ValidationError as e:
                error = e.errors()[0]
                raise HTTPException(status_code=422, detail=f"{error['loc'][0]}: {error['msg']}")
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e))

            pipeline = await asyncio.to_thread(get_pipeline)
            background_tasks.add_task(processor.process_job, job.job_id, pipeline)
            background_tasks.add_task(_prepare_thumbnails, job)

            return JSONResponse(job.to_dict())

        @self.app.post("/api/generate")
        async def generate_video(
            background_tasks: BackgroundTasks,
            prompt: str = Form(...),
            model: str = Form("monarchrt-sf"),
            num_frames: int = Form(21),
            seed: int = Form(-1),
        ):
            """Generate a video from text using MonarchRT.

            This endpoint creates videos from text prompts without requiring
            an input video. Only works with MonarchRT models.
            """
            processor = get_processor()
            model_config = MODELS.get(model)
            if model_config is not None and model_config.pipeline_type != "monarchrt":
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{model}' is not a MonarchRT model. Use /api/process for video-to-video.",
                )

            _runnable_model(model)
            if not 1 <= num_frames <= 321:
                raise HTTPException(status_code=422, detail="num_frames must be between 1 and 321")

            # Create generation job (no input video)
            fps = 16.0 if model_config.monarchrt_mode == "causal" else 24.0
            job = processor.create_generate_job(
                prompt=prompt,
                model=model,
                num_frames=num_frames,
                fps=fps,
                seed=seed,
            )

            pipeline = await asyncio.to_thread(get_pipeline)
            background_tasks.add_task(processor.process_generate_job, job.job_id, pipeline)
            background_tasks.add_task(_prepare_thumbnails, job)

            return JSONResponse(job.to_dict())

        @self.app.get("/api/job/{job_id}")
        async def get_job_status(job_id: str):
            """Get the status of a processing job."""
            processor = get_processor()
            job = processor.get_job(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            return JSONResponse(job.to_dict())

        @self.app.get("/api/jobs")
        async def list_jobs():
            """List all processing jobs."""
            processor = get_processor()
            return JSONResponse({"jobs": processor.get_all_jobs()})

        @self.app.get("/api/output/{filename}")
        async def get_output_video(filename: str):
            """Serve a processed output video."""
            processor = get_processor()
            output_path = _safe_path(processor.outputs_dir, filename)
            if not output_path.exists():
                raise HTTPException(status_code=404, detail="Output not found")

            return FileResponse(
                path=str(output_path),
                media_type="video/mp4",
                filename=filename,
            )

        @self.app.get("/api/input/{filename}")
        async def get_input_video(filename: str):
            """Serve an input video (from uploads or videos dir)."""
            processor = get_processor()
            upload_path = _safe_path(processor.uploads_dir, filename)
            if upload_path.exists():
                return FileResponse(
                    path=str(upload_path),
                    media_type="video/mp4",
                    filename=filename,
                )

            # Check videos dir (get_video_path already validates containment).
            video_path = get_video_path(filename)
            if video_path:
                return FileResponse(
                    path=video_path,
                    media_type="video/mp4",
                    filename=filename,
                )

            raise HTTPException(status_code=404, detail="Video not found")

        @self.app.delete("/api/job/{job_id}")
        async def delete_job(job_id: str):
            """Delete a job and its output file, stopping it if it is running."""
            processor = get_processor()
            job = processor.get_job(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")

            processor.delete_job(job_id)

            # Best-effort cleanup of files on disk. Missing files are fine.
            for path in (
                job.output_path,
                str(processor.preview_dir / f"{job_id}_input.jpg"),
                str(processor.preview_dir / f"{job_id}_output.jpg"),
            ):
                _remove_if_exists(path)
            remove_note(Path(job.output_path))

            return JSONResponse({"status": "deleted"})

        @self.app.get("/api/preview/{filename}")
        async def get_preview_frame(filename: str):
            """Serve a preview frame image for real-time visualization."""
            processor = get_processor()
            preview_path = _safe_path(processor.preview_dir, filename)
            if not preview_path.exists():
                raise HTTPException(status_code=404, detail="Preview not found")

            # Read file into memory to avoid Content-Length mismatch when
            # the file is being concurrently rewritten by the worker.
            try:
                with open(preview_path, "rb") as f:
                    content = f.read()
            except OSError:
                raise HTTPException(status_code=404, detail="Preview not found")

            return Response(
                content=content,
                media_type="image/jpeg",
                headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
            )

        @self.app.get("/api/outputs")
        def list_outputs():
            """List all output videos with metadata."""
            processor = get_processor()
            outputs_dir = processor.outputs_dir
            thumbnails_dir = outputs_dir.parent / "thumbnails"
            thumbnails_dir.mkdir(exist_ok=True)

            files = list(outputs_dir.glob("*.mp4"))
            probed = probe_cache(outputs_dir, _probe_video_metadata).read(files)

            outputs = []
            for filepath in files:
                try:
                    stat = filepath.stat()
                    size_bytes = stat.st_size

                    # Skip tiny/corrupted files
                    if size_bytes < 1000:
                        continue

                    metadata = probed.get(filepath)
                    if metadata is None:
                        continue

                    # Format size
                    if size_bytes >= 1024 * 1024:
                        size_human = f"{size_bytes / (1024 * 1024):.1f} MB"
                    else:
                        size_human = f"{size_bytes / 1024:.1f} KB"

                    outputs.append(
                        {
                            "filename": filepath.name,
                            "size_bytes": size_bytes,
                            "size_human": size_human,
                            "duration": round(metadata["duration"], 2),
                            "width": metadata["width"],
                            "height": metadata["height"],
                            "created_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                            "thumbnail": f"/api/output-thumbnail/{filepath.name}",
                            "made_with": read_note(filepath),
                        }
                    )
                except Exception as e:
                    logger.warning(f"Error reading output file {filepath}: {e}")
                    continue

            # Sort by creation date (newest first)
            outputs.sort(key=lambda x: x["created_at"], reverse=True)
            return JSONResponse({"outputs": outputs})

        @self.app.get("/api/output-thumbnail/{filename}")
        def get_output_thumbnail(filename: str):
            """Get or generate a thumbnail for an output video."""
            processor = get_processor()
            video_path = _safe_path(processor.outputs_dir, filename)
            if not video_path.exists():
                raise HTTPException(status_code=404, detail="Video not found")

            thumbnail_path = _thumbnail_for(video_path)
            if thumbnail_path is None:
                raise HTTPException(status_code=404, detail="Thumbnail not found")

            return FileResponse(
                path=str(thumbnail_path),
                media_type="image/jpeg",
                filename=thumbnail_path.name,
            )

        @self.app.delete("/api/output/{filename}")
        async def delete_output(filename: str):
            """Delete an output video file."""
            processor = get_processor()
            video_path = _safe_path(processor.outputs_dir, filename)
            if not video_path.exists():
                raise HTTPException(status_code=404, detail="Output not found")

            os.remove(video_path)
            remove_note(video_path)

            thumbnails_dir = processor.outputs_dir.parent / "thumbnails"
            thumbnail_name = filename.rsplit(".", 1)[0] + ".jpg"
            thumbnail_path = thumbnails_dir / thumbnail_name
            _remove_if_exists(thumbnail_path)

            return JSONResponse({"status": "deleted", "filename": filename})

        # ============ Multi-Style API Endpoints ============

        @self.app.get("/api/multistyle/styles")
        async def get_multistyle_styles():
            """Get available multi-style painting styles."""
            return JSONResponse(
                {"styles": [{"slug": slug, "description": desc} for slug, desc in MULTISTYLE_STYLES]}
            )

        @self.app.post("/api/multistyle/process")
        async def process_multistyle(
            background_tasks: BackgroundTasks,
            video_name: str = Form(None),
            uploaded_file: str = Form(None),
            custom_description: str = Form(None),
        ):
            """Start multi-style video processing with LLaVA + FLUX."""
            processor = get_processor()
            multistyle = get_multistyle_processor()

            input_path = _resolve_input_video_path(
                processor,
                uploaded_file=uploaded_file,
                video_name=video_name,
            )

            _runnable_model("flux2-klein")
            try:
                job = multistyle.create_job(input_path)
                if custom_description:
                    job.description = custom_description
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

            pipeline = await asyncio.to_thread(get_pipeline)
            background_tasks.add_task(multistyle.process_job, job.job_id, pipeline)
            background_tasks.add_task(_prepare_thumbnails, job)

            return JSONResponse(job.to_dict())

        @self.app.get("/api/multistyle/job/{job_id}")
        async def get_multistyle_job_status(job_id: str):
            """Get the status of a multi-style processing job."""
            multistyle = get_multistyle_processor()
            job = multistyle.get_job(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            return JSONResponse(job.to_dict())

        @self.app.delete("/api/multistyle/job/{job_id}")
        async def stop_multistyle_job(job_id: str):
            """Stop a multi-style job. Styles that are finished are kept."""
            job = get_multistyle_processor().get_job(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            job.cancel_requested = True
            return JSONResponse({"status": "stopping"})

        @self.app.get("/api/multistyle/jobs")
        async def list_multistyle_jobs():
            """List all multi-style processing jobs."""
            multistyle = get_multistyle_processor()
            return JSONResponse({"jobs": multistyle.get_all_jobs()})

    def _setup_static(self):
        """Set up static file serving."""
        frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend", "build")

        if os.path.exists(frontend_dir):
            self.app.mount("/", _Frontend(directory=frontend_dir, html=True), name="static")
        else:
            # Fallback: serve a simple HTML page
            @self.app.get("/")
            async def index():
                return JSONResponse(
                    {
                        "message": "draw-realtime API",
                        "docs": "/docs",
                        "note": "Frontend not built. Run 'npm run build' in frontend directory.",
                    }
                )


class _Frontend(StaticFiles):
    """The built UI. File names under assets/ change with their content, the page's name does not."""

    def file_response(self, full_path, *args, **kwargs):
        response = super().file_response(full_path, *args, **kwargs)
        hashed = Path(full_path).parent.name == "assets"
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if hashed else "no-cache"
        return response


# Create application instance
app_instance = App()
app = app_instance.app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=config.host,
        port=config.port,
        reload=config.reload,
    )
