#!/usr/bin/env python3
"""Render clips from the command line, with the same engines as the web UI.

python cli.py input.mp4 -p "a red fox in a meadow" --medium oil
python cli.py input.mp4 -s anime-ghibli
python cli.py generate "a cat playing in a garden"
python cli.py multistyle input.mp4
python cli.py --list-models
"""

import argparse
import os
import signal
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from pydantic import ValidationError
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn
from rich.table import Table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.availability import describe_models
from app.config import DEFAULT_MODEL, DEFAULT_PRESET, MEDIUMS, MODELS, PROMPT_PRESETS
from app.library import VIDEO_EXTENSIONS
from app.video_source import get_available_videos, get_video_path

COMMANDS = ("clip", "generate", "multistyle")

console = Console()


def fail(message: str) -> None:
    console.print(f"[red]{message}[/red]", highlight=False)
    sys.exit(1)


def list_models() -> None:
    table = Table(box=None, show_header=False, padding=(0, 2, 1, 0))
    table.add_column(no_wrap=True)
    for key, model in describe_models().items():
        name = f"{key} (default)" if key == DEFAULT_MODEL else key
        missing = f"\n[yellow]{model['unavailable']}[/yellow]" if model["unavailable"] else ""
        table.add_row(name, f"{model['name']}\n{model['description']}{missing}")
    console.print(table)


def list_styles() -> None:
    table = Table("Medium", "Name", title="Mediums, for --medium with --prompt")
    for key, medium in MEDIUMS.items():
        table.add_row(key, medium.name)
    console.print(table)
    table = Table("Style", "Description", title="Prompt presets, for --style")
    for key, preset in PROMPT_PRESETS.items():
        name = f"{key} (default)" if key == DEFAULT_PRESET else key
        table.add_row(name, preset.description)
    console.print(table)


def list_videos() -> None:
    videos = get_available_videos()
    if not videos:
        console.print("No videos in the videos folder")
        return
    table = Table("Name", "Seconds", "Frames per second", title="Videos")
    for video in videos:
        table.add_row(video["name"], str(video["duration"]), str(video["fps"]))
    console.print(table)


def find_input(name: str) -> str:
    """A path on disk, or the name of a file in the videos folder."""
    path = name if os.path.isfile(name) else get_video_path(name)
    if not path:
        fail(f"Video not found: {name}")
    return path


def require_gpu() -> None:
    if not shutil.which("ffmpeg"):
        fail("ffmpeg is not on your PATH")
    import torch

    if not torch.cuda.is_available():
        fail("No CUDA GPU found. Rendering needs an NVIDIA GPU")


def run_with_progress(label: str, job, run: Callable[[], bool], percent: Callable[[], float]) -> bool:
    """Run a job in a thread and show its progress. Ctrl+C stops it cleanly."""
    outcome = [False]
    done = threading.Event()
    interrupted = threading.Event()

    def stop(*_) -> None:
        # A second Ctrl+C exits at once.
        signal.signal(signal.SIGINT, previous)
        interrupted.set()
        job.cancel_requested = True

    def work() -> None:
        try:
            outcome[0] = run()
        finally:
            done.set()

    columns = (TextColumn("{task.description}"), BarColumn(), TaskProgressColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task(label, total=100)
        # A handler rather than `except KeyboardInterrupt`, which could be raised
        # before the `try` is reached and leave a half-written file behind.
        previous = signal.signal(signal.SIGINT, stop)
        try:
            threading.Thread(target=work, daemon=True).start()
            while not done.wait(0.2):
                if interrupted.is_set():
                    progress.update(task, description="Stopping when the model returns")
                progress.update(task, completed=percent())
            progress.update(task, completed=percent())
        finally:
            signal.signal(signal.SIGINT, previous)
    if interrupted.is_set():
        raise KeyboardInterrupt
    if not outcome[0]:
        console.print(f"[red]{job.error or 'Stopped'}[/red]")
    return outcome[0]


def report(path: str, frames: int, seconds: float) -> None:
    size = os.path.getsize(path) / (1024 * 1024)
    console.print(f"{path}  {frames} frames in {seconds:.1f} s ({frames / seconds:.1f} fps), {size:.1f} MB")


def render_clip(source: str, args: argparse.Namespace) -> bool:
    from app.pipeline import get_pipeline
    from app.video_processor import get_processor

    processor = get_processor()
    try:
        job = processor.create_job(
            source,
            args.prompt or PROMPT_PRESETS[args.style].prompt,
            args.model,
            args.medium,
            strength=args.strength,
            steps=args.steps,
            seed=args.seed,
            grain=args.grain,
        )
    except ValidationError as e:
        fail(f"{e.errors()[0]['loc'][0]}: {e.errors()[0]['msg']}")
    if args.output:
        job.output_path = args.output
    else:
        look = args.medium or (args.model if args.prompt else args.style)
        job.output_path = str(processor.outputs_dir / f"{Path(source).stem}_{look}.mp4")
    Path(job.output_path).parent.mkdir(parents=True, exist_ok=True)

    with console.status(f"Loading {MODELS[args.model].name}"):
        pipeline = get_pipeline(args.model)
    started = time.monotonic()
    if not run_with_progress(
        Path(source).name, job, lambda: processor.run_job(job, pipeline), lambda: job.progress
    ):
        return False
    report(job.output_path, job.current_frame, time.monotonic() - started)
    return True


def clip_command(args: argparse.Namespace) -> bool:
    if args.list_models or args.list_styles or args.list_videos:
        for wanted, show in (
            (args.list_models, list_models),
            (args.list_styles, list_styles),
            (args.list_videos, list_videos),
        ):
            if wanted:
                show()
        return True

    if args.process_all:
        sources = [get_video_path(video["name"]) for video in get_available_videos()]
        if not sources:
            fail("No videos in the videos folder")
    elif args.input:
        sources = [find_input(args.input)]
    else:
        fail("Name a video to render. See --help")
    if args.output and len(sources) > 1:
        fail("--output names one file, so it cannot be used with --process-all")
    if (args.medium or args.strength is not None) and not args.prompt:
        fail('Say what the clip shows with --prompt, for example --prompt "a dog in a meadow"')

    require_gpu()
    return all([render_clip(source, args) for source in sources])


def generate_command(args: argparse.Namespace) -> bool:
    reason = describe_models()[args.model]["unavailable"]
    if reason:
        fail(f"{MODELS[args.model].name} is not available: {reason}")
    require_gpu()
    from app.pipeline import get_pipeline
    from app.video_processor import get_processor

    processor = get_processor()
    fps = 16.0 if MODELS[args.model].monarchrt_mode == "causal" else 24.0
    job = processor.create_generate_job(args.prompt, args.model, args.frames, fps, args.seed)
    if args.output:
        job.output_path = args.output
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with console.status(f"Loading {MODELS[args.model].name}"):
        pipeline = get_pipeline(args.model)
    started = time.monotonic()
    if not run_with_progress(
        "Generating", job, lambda: processor.run_generate_job(job, pipeline), lambda: job.progress
    ):
        return False
    report(job.output_path, job.current_frame, time.monotonic() - started)
    return True


def multistyle_command(args: argparse.Namespace) -> bool:
    source = find_input(args.input)
    reason = describe_models()["flux2-klein"]["unavailable"]
    if reason:
        fail(f"Five styles needs FLUX.2 klein. {reason}")
    require_gpu()
    from app.multistyle import flux_model_that_fits, get_multistyle_processor
    from app.pipeline import get_pipeline

    processor = get_multistyle_processor()
    job = processor.create_job(source)
    if args.description:
        job.description = args.description
    else:
        with console.status("Asking LLaVA what the clip shows"):
            job.description = processor.analyze_video_with_llava(source)
        console.print(job.description)
    if args.output_dir:
        job.output_dir = args.output_dir
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model = flux_model_that_fits()
    with console.status(f"Loading {MODELS[model].name}"):
        pipeline = get_pipeline(model)
    if not run_with_progress(
        "Five styles", job, lambda: processor.run_job(job, pipeline), lambda: job.overall_progress
    ):
        return False
    for path in [*job.completed_outputs, job.grid_output]:
        if path:
            console.print(path)
    return True


def fraction(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Redraw clips with a diffusion model on your own GPU.",
        epilog="`cli.py input.mp4 ...` is short for `cli.py clip input.mp4 ...`",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="{clip,generate,multistyle}")

    clip = commands.add_parser("clip", help="redraw a video, the default command")
    clip.add_argument("input", nargs="?", help="video file, or a name from the videos folder")
    clip.add_argument("-o", "--output", help="output file (default: outputs/<input>_<medium or style>.mp4)")
    clip.add_argument("-p", "--prompt", help="what the clip shows")
    clip.add_argument(
        "-m",
        "--model",
        choices=MODELS,
        default=DEFAULT_MODEL,
        metavar="MODEL",
        help=f"see --list-models (default: {DEFAULT_MODEL})",
    )
    look = clip.add_mutually_exclusive_group()
    look.add_argument(
        "--medium", choices=MEDIUMS, metavar="MEDIUM", help="redraw in a medium, see --list-styles"
    )
    look.add_argument(
        "-s",
        "--style",
        choices=PROMPT_PRESETS,
        default=DEFAULT_PRESET,
        metavar="STYLE",
        help=f"prompt preset, used without --prompt (default: {DEFAULT_PRESET})",
    )
    clip.add_argument(
        "--strength", type=fraction, metavar="0-1", help="0 keeps the clip, 1 ignores it (default: 0.45)"
    )
    clip.add_argument("--steps", type=int, choices=range(1, 5), help="denoising passes (default: 2)")
    clip.add_argument(
        "--grain", type=fraction, metavar="0-1", help="texture added to the input (default: 0.35)"
    )
    clip.add_argument("--seed", type=int, help="another number, another picture (default: 2)")
    clip.add_argument("--process-all", action="store_true", help="render every file in the videos folder")
    clip.add_argument("--list-models", action="store_true")
    clip.add_argument("--list-styles", action="store_true")
    clip.add_argument("--list-videos", action="store_true")
    clip.set_defaults(run=clip_command)

    generate = commands.add_parser("generate", help="make a video from text with MonarchRT")
    generate.add_argument("prompt")
    generate.add_argument("-o", "--output", help="output file (default: outputs/generated_<id>_output.mp4)")
    generate.add_argument("-m", "--model", choices=("monarchrt-sf", "monarchrt-wan"), default="monarchrt-sf")
    generate.add_argument("--frames", type=int, default=21)
    generate.add_argument("--seed", type=int, default=-1, help="-1 picks one at random")
    generate.set_defaults(run=generate_command)

    multistyle = commands.add_parser("multistyle", help="paint one clip in five styles with FLUX.2 klein")
    multistyle.add_argument("input", help="video file, or a name from the videos folder")
    multistyle.add_argument("-o", "--output-dir", help="default: outputs")
    multistyle.add_argument("-d", "--description", help="what the clip shows, instead of asking LLaVA")
    multistyle.set_defaults(run=multistyle_command)
    return parser


def parse_args(argv: list[str]) -> argparse.Namespace:
    # `cli.py input.mp4` predates the clip command and stays the short form.
    if argv and argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        argv = ["clip", *argv]
    parser = build_parser()
    args = parser.parse_args(argv or ["--help"])
    if args.command == "clip" and args.input and Path(args.input).suffix.lower() not in VIDEO_EXTENSIONS:
        parser.error(f"{args.input} is not a video. Use one of {', '.join(sorted(VIDEO_EXTENSIONS))}")
    return args


def main() -> None:
    args = parse_args(sys.argv[1:])
    try:
        sys.exit(0 if args.run(args) else 1)
    except ValueError as e:  # A file that is not really a video
        fail(str(e))
    except KeyboardInterrupt:
        console.print("Stopped")
        sys.exit(130)


if __name__ == "__main__":
    main()
