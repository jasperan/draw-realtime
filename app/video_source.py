"""The videos folder: clips the user put on the server by hand."""

from typing import List, Optional
from pathlib import Path

from app.clip import probe_clip
from app.config import config
from app.library import VIDEO_EXTENSIONS


def get_available_videos() -> List[dict]:
    """Get list of available video files in the videos directory."""
    videos_dir = Path(config.videos_dir)

    if not videos_dir.exists():
        videos_dir.mkdir(parents=True, exist_ok=True)
        return []

    videos = []

    for f in sorted(videos_dir.iterdir()):
        if not f.is_file() or f.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        metadata = _read_video_metadata(f)
        if metadata:
            videos.append(metadata)

    return videos


def _read_video_metadata(video_path: Path) -> Optional[dict]:
    """Return listing metadata for a readable video, otherwise None."""
    try:
        clip = probe_clip(str(video_path))
    except ValueError:
        return None
    return {
        "name": video_path.name,
        "path": str(video_path),
        "duration": round(clip.seconds, 1),
        "fps": round(clip.fps, 1),
    }


def get_video_path(filename: str) -> Optional[str]:
    """Get full path for a video file, validating it exists."""
    videos_dir = Path(config.videos_dir)
    video_path = videos_dir / filename

    # Security: ensure path is within videos directory
    try:
        video_path = video_path.resolve()
        videos_dir = videos_dir.resolve()
        video_path.relative_to(videos_dir)
    except (ValueError, OSError, RuntimeError):
        return None

    if video_path.exists() and video_path.is_file():
        return str(video_path)

    return None
