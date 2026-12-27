"""Frame alignment and encoding, with real ffmpeg on tiny videos."""

import subprocess

import pytest
from PIL import Image

from app.clip import ClipWriter, probe_clip, read_frames, render_aligned


def _streams(path) -> dict[str, int]:
    """Decoded packets per stream type."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-show_entries", "stream=codec_type,nb_read_packets"]
        + ["-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {kind: int(count) for kind, count in (line.split(",")[:2] for line in out.split())}


@pytest.mark.parametrize("lag", [0, 1, 3])
@pytest.mark.parametrize("count", [1, 2, 5])
def test_outputs_line_up_with_their_inputs(lag, count):
    """StreamDiffusion answers `lag` frames late and starts from a junk buffer."""
    buffer = ["junk"] * lag

    def predict(frame):
        buffer.append(f"picture of {frame}")
        return buffer.pop(0)

    pairs = list(render_aligned(range(count), predict, lag))

    assert pairs == [(i, f"picture of {i}") for i in range(count)]


def test_empty_clip_renders_nothing():
    assert list(render_aligned([], lambda frame: frame, lag=2)) == []


def test_writer_keeps_every_frame_and_the_sound(tmp_path):
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=128x64:rate=10:duration=1"]
        + ["-f", "lavfi", "-i", "sine=duration=0.5", "-c:a", "aac", str(source)],
        check=True,
    )

    writer = ClipWriter(str(output), (128, 64), 10, audio_from=str(source))
    for frame in read_frames(str(source)):
        writer.write(frame)
    writer.close()

    streams = _streams(output)
    # The half second of sound must not cut the full second of video.
    assert streams["video"] == 10
    assert streams["audio"] > 0


def test_phone_clips_come_out_upright(tmp_path):
    """Phones store portrait video sideways and leave a note to turn it."""
    stored, filmed = tmp_path / "stored.mp4", tmp_path / "filmed.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x64:rate=10:duration=0.3",
            str(stored),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(stored), "-c", "copy", str(filmed)],
        check=True,
    )

    assert probe_clip(str(filmed))[:2] == (64, 128)
    assert next(read_frames(str(filmed))).size == (64, 128)


def test_writer_accepts_a_silent_source(tmp_path, create_dummy_video):
    output = tmp_path / "out.mp4"
    writer = ClipWriter(str(output), (64, 64), 30, audio_from=str(create_dummy_video()))
    writer.write(Image.new("RGB", (64, 64)))
    writer.close()
    assert _streams(output) == {"video": 1}


def test_aborted_and_failed_renders_leave_no_file(tmp_path):
    writer = ClipWriter(str(tmp_path / "aborted.mp4"), (64, 64), 30)
    writer.write(Image.new("RGB", (64, 64)))
    writer.abort()

    # H.264 with 4:2:0 chroma needs even sides, so ffmpeg refuses this one.
    failing = ClipWriter(str(tmp_path / "failed.mp4"), (63, 63), 30)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        for _ in range(500):
            failing.write(Image.new("RGB", (63, 63)))
        failing.close()
    failing.abort()

    assert list(tmp_path.iterdir()) == []
