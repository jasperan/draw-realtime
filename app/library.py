"""Files the app writes: names people can read, and a note of how each was made."""

import json
import logging
import re
import time
from pathlib import Path

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi")
_UPLOAD_LIFETIME_SECONDS = 7 * 24 * 3600
_UPLOAD_PREFIX = re.compile(r"^[0-9a-f]{8}_")


def slug(name: str) -> str:
    """A file name without its extension, safe on any system and in any URL."""
    return re.sub(r"[^\w-]+", "-", Path(name).stem).strip("-")[:60] or "clip"


def clip_title(path: str) -> str:
    """What the user called a clip, without the prefix that uploads get."""
    return _UPLOAD_PREFIX.sub("", Path(path).stem)


def _note(video: Path) -> Path:
    return video.with_name(f"{video.name}.json")


def write_note(video: str | Path, **facts) -> None:
    """Remember how `video` was made. Settings nobody chose are left out."""
    facts = {key: value for key, value in facts.items() if value is not None}
    try:
        _note(Path(video)).write_text(json.dumps(facts, ensure_ascii=False, indent=1))
    except OSError as e:  # The video is what matters
        logger.warning("Could not write the note for %s: %s", video, e)


def read_note(video: Path) -> dict | None:
    try:
        return json.loads(_note(video).read_text())
    except (OSError, ValueError):
        return None


def remove_note(video: Path) -> None:
    _note(video).unlink(missing_ok=True)


def expire_uploads(folder: Path, in_use: set[str]) -> None:
    """Remove uploads nobody has rendered from for a week. Rendering touches them."""
    oldest = time.time() - _UPLOAD_LIFETIME_SECONDS
    for path in folder.iterdir():
        if path.is_file() and str(path) not in in_use and path.stat().st_mtime < oldest:
            path.unlink(missing_ok=True)
