"""Evolving Minds from Python.

Three things, in order of how often they are needed.

    Recording   one generation, tick by tick: senses, brain activity,
                actions and weights of every creature, as NumPy arrays
    Run, Sweep  what is on disk: seeds, checkpoints, per-generation logs
    cli         any `em` command, with its reply as a Python value

The engine itself is the `em` program. This package reads what it wrote
and calls it. It does not simulate anything.
"""

from .cli import EmError, binary, cli
from .recording import Recording, squash
from .run import Run, Sweep, record

__all__ = ["Recording", "Run", "Sweep", "record", "squash", "cli", "binary", "EmError"]
__version__ = "0.1.0"
