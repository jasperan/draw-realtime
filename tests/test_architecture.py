"""Contracts other code relies on that no feature test covers.

Each check runs in a fresh interpreter: conftest stubs StreamDiffusion and other tests import
torch, so an in-process check could not see an import-time violation.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _python(code: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_import_does_not_load_the_gpu_stack():
    """`cli.py --list-*` runs without a GPU, so the pipeline and its imports load lazily."""
    proc = _python(
        "import json, sys, cli\n"
        "heavy = ['torch', 'diffusers', 'streamdiffusion', 'app.pipeline', 'app.video_processor',"
        " 'app.multistyle']\n"
        "print(json.dumps([m for m in heavy if m in sys.modules]))"
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == []


def test_server_import_does_not_load_the_gpu_stack():
    """The page and the API answer while torch and diffusers are still being imported."""
    proc = _python(
        "import json, sys, app.main\n"
        "heavy = ['torch', 'diffusers', 'transformers', 'streamdiffusion', 'app.pipeline']\n"
        "print(json.dumps([m for m in heavy if m in sys.modules]))"
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.splitlines()[-1]) == []


def test_server_settings_come_from_environment():
    """HOST, PORT, VIDEOS_DIR, ENGINES_DIR and DEBUG are how operators configure the server."""
    proc = _python(
        "from app.config import config; print(config.model_dump_json())",
        HOST="0.0.0.0",
        PORT="9001",
        VIDEOS_DIR="clips",
        ENGINES_DIR="trt",
        DEBUG="true",
    )
    assert proc.returncode == 0, proc.stderr
    cfg = json.loads(proc.stdout)
    assert (cfg["host"], cfg["port"], cfg["videos_dir"], cfg["engines_dir"], cfg["debug"]) == (
        "0.0.0.0",
        9001,
        "clips",
        "trt",
        True,
    )
