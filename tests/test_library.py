"""Tests for app/library.py."""

import os

import pytest

from app.library import ProbeCache


@pytest.fixture
def folder(tmp_path):
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).write_bytes(name.encode())
    return tmp_path


class Probe:
    """Counts what it is asked. Files that hold "broken" cannot be read."""

    def __init__(self):
        self.asked = []

    def __call__(self, video):
        self.asked.append(video.name)
        content = video.read_text()
        return None if content == "broken" else {"content": content}


def read(cache, folder):
    return {video.name: facts["content"] for video, facts in cache.read(folder.glob("*.mp4")).items()}


def test_probes_each_file_once_even_across_a_restart(folder):
    probe = Probe()
    expected = {"a.mp4": "a.mp4", "b.mp4": "b.mp4"}

    cache = ProbeCache(folder, probe)
    assert read(cache, folder) == expected
    assert read(cache, folder) == expected
    assert read(ProbeCache(folder, probe), folder) == expected

    assert sorted(probe.asked) == ["a.mp4", "b.mp4"]


def test_probes_only_what_was_replaced_or_added(folder):
    probe = Probe()
    cache = ProbeCache(folder, probe)
    read(cache, folder)
    probe.asked.clear()

    # Same length as before, so only the time tells.
    (folder / "a.mp4").write_text("A.mp4")
    os.utime(folder / "a.mp4", ns=(1, 1))
    (folder / "b.mp4").unlink()
    (folder / "c.mp4").write_text("new")

    assert read(cache, folder) == {"a.mp4": "A.mp4", "c.mp4": "new"}
    assert sorted(probe.asked) == ["a.mp4", "c.mp4"]


def test_asks_again_about_a_file_that_could_not_be_read(folder):
    probe = Probe()
    cache = ProbeCache(folder, probe)
    (folder / "a.mp4").write_text("broken")

    assert read(cache, folder) == {"b.mp4": "b.mp4"}
    assert read(cache, folder) == {"b.mp4": "b.mp4"}
    assert probe.asked.count("a.mp4") == 2
    assert probe.asked.count("b.mp4") == 1


def test_damaged_or_unwritable_store_only_costs_time(folder):
    (folder / ".probes.json").write_text('{"a.mp4": {"sta')
    assert len(read(ProbeCache(folder, Probe()), folder)) == 2

    (folder / ".probes.json").unlink()
    (folder / ".probes.tmp").mkdir()  # Writing there now fails
    probe = Probe()
    cache = ProbeCache(folder, probe)
    read(cache, folder)
    assert len(read(cache, folder)) == 2
    assert len(probe.asked) == 2
