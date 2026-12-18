"""The `em` program, called from Python."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


class EmError(RuntimeError):
    """`em` said no. The message is the engine's own."""


def binary() -> Path:
    """Where the `em` program is.

    Looked for in this order: the EM_BIN environment variable, `em` on the
    PATH, then `target/release/em` in the working folder or any folder above
    it, and above this file.
    """
    named = os.environ.get("EM_BIN")
    if named:
        return Path(named)
    found = shutil.which("em")
    if found:
        return Path(found)
    for start in (Path.cwd(), Path(__file__).resolve()):
        for folder in (start, *start.parents):
            candidate = folder / "target" / "release" / "em"
            if candidate.is_file():
                return candidate
    raise EmError("the em program was not found. Build it with `cargo build --release` in the project, or set EM_BIN to its path")


def project(path: Path | str | None = None) -> Path:
    """The project folder: the nearest folder at or above `path` (or the
    working folder) that holds `configs/`. Commands run from there, because
    the engine writes paths relative to it."""
    start = Path(path).resolve() if path is not None else Path.cwd()
    for folder in (start, *start.parents):
        if (folder / "configs").is_dir():
            return folder
    return Path.cwd()


def cli(*args, cwd: Path | str | None = None):
    """Run `em ARGS --json --quiet` and return its reply.

        cli("status", "runs/forage-small-1f12917cc988")
        cli("learners", "runs/demo.sweep.json")
        cli("fisher", "25/80", "33/80")["p_two_sided"]

    Raises EmError with the engine's message if the command fails.
    """
    command = [str(binary()), *[str(a) for a in args], "--json", "--quiet"]
    done = subprocess.run(command, cwd=str(cwd) if cwd is not None else None, capture_output=True, text=True)
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise EmError((done.stderr or done.stdout).strip() or f"em {args[0]} gave no reply") from None
    if isinstance(reply, dict) and set(reply) == {"error"}:
        raise EmError(reply["error"])
    return reply
