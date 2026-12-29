"""Reading clips frame by frame and writing H.264 files, shared by server and CLI."""

import subprocess
import tempfile
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, Optional

import cv2
from PIL import Image


class ClipInfo(NamedTuple):
    width: int
    height: int
    fps: float
    frames: int  # As the container claims, which can be an estimate or zero

    @property
    def seconds(self) -> float:
        return self.frames / self.fps


_RESIZERS = 4


def open_clip(path: str) -> cv2.VideoCapture:
    """Open a video so that phone clips come out the way up they were filmed."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    # Phones store portrait video sideways with a note to rotate it. Whether
    # OpenCV honours the note by default depends on how it was built.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def probe_clip(path: str) -> ClipInfo:
    cap = open_clip(path)
    try:
        return ClipInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
            frames=max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))),
        )
    finally:
        cap.release()


def read_frames(path: str) -> Iterator[Image.Image]:
    """Yield every frame of a video as an RGB image."""
    cap = open_clip(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def read_frames_at(path: str, size: tuple[int, int]) -> Iterator[Image.Image]:
    """Yield every frame resized. Shrinking a 4K frame takes longer than rendering it,
    so a few are prepared at once."""
    with ThreadPoolExecutor(_RESIZERS) as pool:
        coming = deque()
        for frame in read_frames(path):
            coming.append(pool.submit(frame.resize, size, Image.Resampling.LANCZOS))
            if len(coming) > _RESIZERS:
                yield coming.popleft().result()
        while coming:
            yield coming.popleft().result()


def render_aligned(
    frames: Iterable[Image.Image],
    predict: Callable[[Image.Image], Image.Image],
    lag: int = 0,
) -> Iterator[tuple[Image.Image, Image.Image]]:
    """Yield (input, output) pairs where the output was made from that input.

    A model with `lag` n returns the picture for frame i on call i + n: its first
    n results come from whatever was in its buffer, and the last n inputs are
    still inside it when the clip ends. Drop the former, and repeat the final
    frame to push out the latter.
    """
    pending: deque[Image.Image] = deque()
    frame = None
    for frame in frames:
        pending.append(frame)
        output = predict(frame)
        if len(pending) > lag:
            yield pending.popleft(), output

    if frame is None:
        return
    for _ in range(lag - len(pending)):  # clip shorter than the lag
        predict(frame)
    while pending:
        output = predict(frame)
        yield pending.popleft(), output


class ClipWriter:
    """Encodes frames straight to H.264, copying the audio of `audio_from`.

    The file appears at `path` only once `close()` succeeds, so a failed render
    never leaves a truncated video behind.
    """

    def __init__(
        self,
        path: str,
        size: tuple[int, int],
        fps: float,
        audio_from: Optional[str] = None,
    ):
        self.path = Path(path)
        self.frames_written = 0
        self._size = size
        self._partial = self.path.with_name(f".{self.path.name}.partial")
        self._log = tempfile.TemporaryFile()
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{size[0]}x{size[1]}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if audio_from:
            command += [
                "-i",
                audio_from,
                "-map",
                "0:v",
                "-map",
                "1:a?",
                "-c:a",
                "aac",
            ]
        command += [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(self._partial),
        ]
        # In its own session, so Ctrl+C reaches the renderer and not ffmpeg. The
        # renderer then decides what happens to the file.
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=self._log, start_new_session=True
        )

    def write(self, frame: Image.Image) -> None:
        if frame.size != self._size:
            frame = frame.resize(self._size, Image.Resampling.LANCZOS)
        try:
            self._process.stdin.write(frame.convert("RGB").tobytes())
        except BrokenPipeError:
            raise RuntimeError(f"ffmpeg stopped early: {self._error()}") from None
        self.frames_written += 1

    def close(self) -> None:
        """Finish the file and move it into place."""
        if not self.frames_written:
            self.abort()
            raise ValueError("The clip has no frames")
        self._process.stdin.close()
        if self._process.wait() != 0:
            error = self._error()
            self.abort()
            raise RuntimeError(f"ffmpeg could not encode the video: {error}")
        self._log.close()
        self._partial.replace(self.path)

    def abort(self) -> None:
        """Stop encoding and remove the partial file."""
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._log.close()
        self._partial.unlink(missing_ok=True)

    def _error(self) -> str:
        self._process.wait()
        self._log.seek(0)
        return self._log.read().decode(errors="replace").strip()[-500:] or "no message"
