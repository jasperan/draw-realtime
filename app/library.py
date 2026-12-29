"""Files the app writes: names people can read, and a note of how each was made."""

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = (".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi")
_UPLOAD_LIFETIME_SECONDS = 7 * 24 * 3600
_UPLOAD_PREFIX = re.compile(r"^[0-9a-f]{8}_")
_PROBES_AT_ONCE = 8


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


class ProbeCache:
    """What a look inside each video of a folder found, kept until the file changes.

    Opening a video takes tens of milliseconds, too long to do for a whole folder on
    every visit. The answers are also on disk, so a restart does not ask again.
    """

    def __init__(self, folder: Path, probe: Callable[[Path], dict | None]):
        self._probe = probe
        self._store = folder / ".probes.json"
        self._lock = threading.Lock()
        try:
            self._known: dict[str, dict] = json.loads(self._store.read_text())
        except (OSError, ValueError):
            self._known = {}

    def read(self, videos: Iterable[Path]) -> dict[Path, dict]:
        """Facts for every video that can be read. The others are left out."""
        # A second visitor waits for the first one's answers instead of repeating them.
        with self._lock:
            found: dict[Path, dict] = {}
            unknown: list[tuple[Path, list[int]]] = []
            for video in videos:
                try:
                    stat = video.stat()
                except OSError:  # Deleted meanwhile
                    continue
                stamp = [stat.st_mtime_ns, stat.st_size]
                entry = self._known.get(video.name)
                if entry and entry["stamp"] == stamp:
                    found[video] = entry
                else:
                    unknown.append((video, stamp))

            if unknown:
                with ThreadPoolExecutor(_PROBES_AT_ONCE) as pool:
                    answers = pool.map(self._probe, [video for video, _ in unknown])
                    for (video, stamp), facts in zip(unknown, answers):
                        if facts is not None:
                            found[video] = {"stamp": stamp, "facts": facts}

            known = {video.name: entry for video, entry in found.items()}
            if known != self._known:
                self._known = known
                self._save()
            return {video: entry["facts"] for video, entry in found.items()}

    def _save(self) -> None:
        temporary = self._store.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(self._known))
            temporary.replace(self._store)
        except OSError as e:  # A read-only folder. Memory still has the answers
            logger.warning("Could not write %s: %s", self._store, e)


@lru_cache(maxsize=None)
def probe_cache(folder: Path, probe: Callable[[Path], dict | None]) -> ProbeCache:
    """The one cache for `folder`."""
    return ProbeCache(folder, probe)
