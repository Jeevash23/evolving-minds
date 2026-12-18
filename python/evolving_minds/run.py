"""Runs and sweeps on disk."""

from __future__ import annotations

import json
from pathlib import Path

from .cli import EmError, cli, project
from .recording import Recording


def record(run_dir: Path | str, seed: int | None = None, checkpoint: int | None = None, lesion: str = "none", weights_every: int = 100, out: Path | str | None = None) -> Recording:
    """Live one generation again with `em record` and open the result.

    `checkpoint` is the generation to live, which must have a checkpoint.
    None is the latest. `lesion` is "none", "plasticity" or the name of a
    group of units to silence. Without `out` the recording is kept inside
    the run, under `seed-NNN/recordings/`. Recording again writes the same
    bytes, so it is safe to call this every time.
    """
    run_dir = Path(run_dir).resolve()
    args = ["record", run_dir]
    if seed is not None:
        args += ["--seed", seed]
    if checkpoint is not None:
        args += ["--checkpoint", checkpoint]
    if lesion != "none":
        args += ["--lesion", lesion]
    if weights_every != 100:
        args += ["--weights-every", weights_every]
    if out is not None:
        args += ["--out", Path(out).resolve()]
    reply = cli(*args, cwd=project(run_dir))
    return Recording(reply["out"])


class Run:
    """A run folder: `runs/<name>-<hash12>/`."""

    def __init__(self, path: Path | str):
        self.path = Path(path).resolve()
        manifest = self.path / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"{self.path} is not a run folder: it has no manifest.json")
        self.manifest: dict = json.loads(manifest.read_text())
        self.name: str = self.manifest["name"]
        self.seeds: list[int] = self.manifest["seeds"]
        self.generations: int = self.manifest["generations"]
        self.config_hash: str = self.manifest["config_hash"]
        self.engine_version: str = self.manifest["engine_version"]

    def __repr__(self) -> str:
        return f"Run({self.name}, {len(self.seeds)} seeds, {self.generations} generations)"

    def _em(self, *args):
        return cli(*args, cwd=project(self.path))

    @property
    def config_text(self) -> str:
        """The frozen config, as the YAML the run was made from."""
        return (self.path / "config.yaml").read_text()

    def seed_dir(self, seed: int) -> Path:
        return self.path / f"seed-{seed:03d}"

    def checkpoints(self, seed: int | None = None) -> list[int]:
        """Generations that have a checkpoint, and so can be recorded."""
        seed = self.seeds[0] if seed is None else seed
        files = sorted((self.seed_dir(seed) / "checkpoints").glob("gen-*.ckpt"))
        return [int(f.stem.split("-")[1]) for f in files]

    def status(self) -> dict:
        """Progress of every seed."""
        return self._em("status", self.path)

    def series(self, column: str = "learning_index_mean") -> dict[int, list]:
        """One logged measure, generation by generation, for every seed.
        Needs nothing but the engine."""
        reply = self._em("series", self.path, "--col", column)
        return {int(seed): values for seed, values in reply["seeds"].items()}

    def table(self, seed: int | None = None):
        """The whole per-generation log of one seed as a pandas table.
        Needs `pip install evolving-minds[tables]`."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("Run.table needs pandas and pyarrow: pip install 'evolving-minds[tables]'. Run.series(column) works without them") from None
        seed = self.seeds[0] if seed is None else seed
        return pd.read_parquet(self.seed_dir(seed) / "generations.parquet")

    def record(self, seed: int | None = None, checkpoint: int | None = None, lesion: str = "none", weights_every: int = 100, out: Path | str | None = None) -> Recording:
        """One generation of this run as arrays. See `evolving_minds.record`."""
        return record(self.path, seed, checkpoint, lesion, weights_every, out)

    def recordings(self, seed: int | None = None) -> list[Recording]:
        """Recordings already kept inside this run."""
        seeds = self.seeds if seed is None else [seed]
        found = [p.parent for s in seeds for p in sorted((self.seed_dir(s) / "recordings").glob("*/layout.json"))]
        return [Recording(p) for p in found]

    def learners(self, home: bool = False, verdict: str | None = None) -> dict:
        """Learners among the seeds, from the index each seed logged. With
        `home`, also the home test of every final population (slower). The
        home counts lead with the stricter verdict on choosing by cue, and
        `verdict="old"` leads with the old one. Both are always in the reply."""
        return self._em("learners", self.path, *(["--home"] if home else []), *_verdict(verdict))

    def home(self, seed: int | None = None, checkpoint: int | None = None, verdict: str | None = None, predators: bool = False) -> dict:
        """The home test of one seed: one more life in its own world, intact
        and with plasticity off. `reply["verdict"]["headline"]` is the lead
        verdict on choosing by cue, the stricter one unless `verdict="old"`.
        With `predators` the run's own predators are in the test lives, as
        they were at the checkpoint."""
        args = ["probe", "home", self.path, *_verdict(verdict), *(["--predators"] if predators else [])]
        if seed is not None:
            args += ["--seed", seed]
        if checkpoint is not None:
            args += ["--checkpoint", checkpoint]
        return self._em(*args)

    def niches(self, seed: int | None = None, checkpoint: int | None = None, lives: int | None = None) -> dict:
        """In which worlds each living creature can make a living (`em
        niches`). For an ecological run with food regions the reply also
        sorts the creatures by the region they were in."""
        args = ["niches", self.path]
        for flag, value in (("--seed", seed), ("--checkpoint", checkpoint), ("--lives", lives)):
            if value is not None:
                args += [flag, value]
        return self._em(*args)

    def openness(self, seed: int | None = None, window: int | None = None, relive: bool = False) -> dict:
        """Open-endedness measures read back from what the run saved (`em
        openness`): the lines that last, the depth of the common ancestor,
        change between checkpoints and the share of the brain in use."""
        args = ["openness", self.path]
        for flag, value in (("--seed", seed), ("--window", window)):
            if value is not None:
                args += [flag, value]
        return self._em(*args, *(["--relive"] if relive else []))

    def relive(self, seed: int | None = None, threads: int | None = None) -> dict:
        """Live seeds that kept no lineage again, once, and store who
        descends from whom beside the run (`em relive`). `openness` then
        reads it with no reliving. Takes about as long as the seeds took
        to run. Seeds that already have a lineage are passed over."""
        args = ["relive", self.path]
        for flag, value in (("--seed", seed), ("--threads", threads)):
            if value is not None:
                args += [flag, value]
        return self._em(*args)

    def score(self, seed: int | None = None, predators: bool = False) -> dict:
        """The learning probe on the latest checkpoint of one seed. With
        `predators` the run's predators are in the probe's arena."""
        args = ["probe", "score", self.path, *(["--predators"] if predators else [])]
        return self._em(*args, *(["--seed", seed] if seed is not None else []))

    def lesions(self, seed: int | None = None) -> dict:
        """The learning probe again with each part of the brain switched off."""
        return self._em("probe", "lesion", self.path, *(["--seed", seed] if seed is not None else []))


class Sweep:
    """A sweep, from its manifest `runs/NAME.sweep.json`."""

    def __init__(self, path: Path | str):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"{self.path} is not a sweep manifest. They are written as runs/NAME.sweep.json")
        data = json.loads(self.path.read_text())
        self.name: str = data["name"]
        self.seeds: int = data["seeds"]
        #: One entry per cell: its settings and the folder of its run.
        self.cells: list[dict] = [{"index": c["index"], "name": c["name"], "settings": c["settings"], "run_dir": self.path.parent / Path(c["run_dir"]).name} for c in data["cells"]]

    def __repr__(self) -> str:
        return f"Sweep({self.name}, {len(self.cells)} cells, {self.seeds} seeds each)"

    def runs(self) -> list[Run]:
        """The cells that are on disk, as runs, in the sweep's order."""
        return [Run(c["run_dir"]) for c in self.cells if (c["run_dir"] / "manifest.json").is_file()]

    def run(self, **settings) -> Run:
        """The cell with these settings, by the last part of each setting's
        name: `sweep.run(fixity=0.5, reliability=1.0)`."""
        def fits(cell: dict) -> bool:
            short = {k.rsplit(".", 1)[-1]: v for k, v in cell["settings"].items()}
            return all(k in short and _same(short[k], v) for k, v in settings.items())

        found = [c for c in self.cells if fits(c)]
        if len(found) != 1:
            raise EmError(f"{len(found)} cells of {self.name} have {settings}. Its settings are {sorted({k.rsplit('.', 1)[-1] for c in self.cells for k in c['settings']})}")
        return Run(found[0]["run_dir"])

    def report(self) -> dict:
        """One row per cell: medians over seeds of what each run logged."""
        return cli("report", self.path, cwd=project(self.path))

    def relive(self, seeds: int | None = None, threads: int | None = None) -> dict:
        """`Run.relive` for the seeds of every cell. With `seeds`, only
        seeds 0 up to that number of each cell."""
        args = ["relive", self.path]
        for flag, value in (("--seeds", seeds), ("--threads", threads)):
            if value is not None:
                args += [flag, value]
        return cli(*args, cwd=project(self.path))

    def learners(self, home: bool = False, verdict: str | None = None) -> dict:
        """Learners in every cell. With `home`, also the home test of every
        final population, which takes minutes for a large sweep. The home
        counts lead with the stricter verdict, or the old one with
        `verdict="old"`."""
        return cli("learners", self.path, *(["--home"] if home else []), *_verdict(verdict), cwd=project(self.path))

    def converge(self, out: Path | str | None = None, summary: bool = True, verdict: str | None = None, source: Path | str | None = None) -> dict:
        """The seeds of each cell as replays of one world (`em converge`),
        compared by the stricter verdict on choosing by cue unless
        `verdict="old"`. With `source`, a saved full reply is compared
        again without measuring."""
        args = ["converge"] + (["--from", Path(source).resolve()] if source is not None else [self.path])
        if out is not None:
            args += ["--out", Path(out).resolve()]
        return cli(*args, *(["--summary"] if summary else []), *_verdict(verdict), cwd=project(self.path))


def _verdict(verdict: str | None) -> list:
    """The arguments that choose the lead verdict on choosing by cue."""
    if verdict is None:
        return []
    if verdict not in ("strict", "old"):
        raise EmError(f"verdict must be 'strict' or 'old', not {verdict!r}")
    return ["--verdict", verdict]


def _same(text: str, value) -> bool:
    """Does a setting written in a sweep file equal a Python value?"""
    try:
        return float(text) == float(value)
    except (TypeError, ValueError):
        return str(text) == str(value)
