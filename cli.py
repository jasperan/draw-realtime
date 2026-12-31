#!/usr/bin/env python3
"""Compatibility entry point for running the CLI from a checkout."""

from app.cli import clip_command as clip_command
from app.cli import main
from app.cli import parse_args as parse_args
from app.cli import run_with_progress as run_with_progress

if __name__ == "__main__":
    main()
