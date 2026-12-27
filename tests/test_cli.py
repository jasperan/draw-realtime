"""How the command line is read. Rendering itself is covered by the job tests."""

import signal
import subprocess
import sys
from pathlib import Path

import pytest

import cli


def test_a_bare_video_name_renders_it():
    args = cli.parse_args(["input.mp4", "-s", "anime-ghibli"])
    assert (args.command, args.input, args.style) == ("clip", "input.mp4", "anime-ghibli")


def test_listing_flags_need_no_input():
    assert cli.parse_args(["--list-models"]).list_models


@pytest.mark.parametrize("command", ["generate", "multistyle"])
def test_other_commands_are_not_mistaken_for_videos(command):
    assert cli.parse_args([command, "a cat"]).command == command


@pytest.mark.parametrize(
    "argv",
    [
        ["notes.txt"],
        ["in.mp4", "--strength", "3"],
        ["in.mp4", "--medium", "wax"],
        ["in.mp4", "--medium", "oil", "--style", "watercolor"],
    ],
)
def test_mistakes_stop_before_any_model_loads(argv):
    with pytest.raises(SystemExit) as stopped:
        cli.parse_args(argv)
    assert stopped.value.code == 2


def test_medium_needs_words(capsys, tmp_path):
    clip = tmp_path / "in.mp4"
    clip.touch()
    with pytest.raises(SystemExit):
        cli.clip_command(cli.parse_args([str(clip), "--medium", "oil"]))
    assert "--prompt" in capsys.readouterr().out


def test_ctrl_c_waits_until_the_render_has_cleaned_up(tmp_path):
    """Leaving earlier kills the encoder mid-file and strands a partial video."""
    script = tmp_path / "render.py"
    script.write_text(
        "import sys, time\n"
        f"sys.path.insert(0, {str(Path(cli.__file__).parent)!r})\n"
        "import cli\n"
        "class Job: cancel_requested = False; error = None\n"
        "def run():\n"
        "    print('rendering', flush=True)\n"
        "    while not Job.cancel_requested: time.sleep(0.05)\n"
        "    time.sleep(0.3)\n"
        f"    open({str(tmp_path / 'cleaned')!r}, 'w').close()\n"
        "    return False\n"
        "cli.run_with_progress('clip', Job, run, lambda: 0)\n"
    )
    process = subprocess.Popen(
        [sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    while b"rendering" not in process.stdout.readline():
        pass
    process.send_signal(signal.SIGINT)
    process.wait(timeout=20)
    assert (tmp_path / "cleaned").exists()
