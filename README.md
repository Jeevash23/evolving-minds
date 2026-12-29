<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/wordmark-dark.png">
    <img src="docs/brand/wordmark-light.png" alt="Evolving Minds" width="420">
  </picture>
</h1>

An artificial life engine for asking when minds evolve. Creatures with different kinds of brain live, eat, learn and die in a 2D world, and every population is scored on the same battery of ability tests. Energy is the only currency. Every run is byte-reproducible from its config and seed, on any machine and any number of threads.

![The instrument. One generation of one run, with a creature chosen and its brain open beside the world.](docs/screenshots/instrument.png)

It is three programs and a Python package.

- **`em`**, the engine and its command line. Runs, sweeps, probes, lesions and analysis. Every command can answer in JSON, and `em mcp` serves the same commands to AI agents as MCP tools.
- **`em-view`**, the app. A list of runs, curves across generations, a sweep on a grid, family trees, and an instrument for watching one generation tick by tick, with brains you can lesion while it runs.
- **`python/`**, a small package that opens runs and recordings as NumPy arrays.

## What is in it

| Part | What there is |
| --- | --- |
| Bodies | Point creatures with vision rays, two nostrils, and inside senses of energy, taste and damage. They turn, move and bite. Every action costs energy |
| Brains | Reflex, recurrent, plastic (Hebbian learning within a life), insect-style (a mushroom-body circuit with a reward unit), and two brains whose number of units is inherited and can grow. Your own brain can be added without changing the engine |
| Genomes | Direct, or compressed and grown into a full brain. Genes can switch off, so brains can shrink |
| Evolution | Generational, with a fitness of energy gathered, or ecological, with births and deaths inside the world and no fitness function at all |
| Worlds | Up to four food types with cues that can lie, a good food that changes between or within lives, heritable diets, food regions with barriers, hidden food, invisible walls, pockets of walls, and nests to bring food home to |
| Predators | Scripted, bred between generations, or living in the world with energy, brains and offspring of their own |
| Ability tests | Learning, memory, reversal, detour, homing and a short-term memory of where food was. Each runs in a separate arena with no effect on survival, and the newer ones are built so a brain with no memory scores exactly zero |
| Analysis | Learners per cell of a sweep, a home test in the creature's own world, lesions, open-endedness from the lineage, how alike the replays of one world ended, niches and diets, Fisher and rank tests, and figures drawn straight from the logs |
| Outputs | Parquet logs per generation, the full lineage, checkpoints, replays, and recordings of one generation as NumPy arrays |

The science behind each part is in [docs/MODEL.md](docs/MODEL.md). Why it is built this way is in [docs/DESIGN.md](docs/DESIGN.md).

## Build

You need a stable Rust toolchain.

```sh
git clone https://github.com/Jeevash23/evolving-minds
cd evolving-minds
cargo build --release
```

This gives `target/release/em` and `target/release/em-view`. The CPU is the reference backend and is used unless you ask for another. The GPU backend is optional and runs through Vulkan, so it needs a Vulkan-capable card and is not available on a Mac. `em gpu` says whether it found one.

`scripts/install.sh` copies both programs to `~/.local/opt/evolving-minds`, or to a folder you name. Point a launcher or an MCP client there, and it still works when `target/` is cleaned. Run it again after each build.

For x86_64 Linux there is also a ready-built archive on the [releases page](https://github.com/Jeevash23/evolving-minds/releases), with both programs, the example configs and the docs. Run `em selfcheck` from it to confirm it gives the reference bytes on your machine.

## A first run

```sh
target/release/em sweep configs/demo.sweep.yaml
```

That is a small grid of four worlds, two brains by two kinds of world, with four seeds each. It takes a few seconds on a laptop. Then look at it.

```sh
target/release/em report runs/demo.sweep.json    # one row per cell
target/release/em-view                           # the app opens on the list of runs
```

In the app, press `g` on the sweep for its grid, Enter on a run for its curves, and click a curve to open that generation in the instrument. In the instrument, Space plays, the arrow keys step, and a click picks a creature. Press `?` on any screen for its keys. Everything on the list, the curves, the grid and the configs can be reached with the arrow keys as well.

[docs/EXAMPLES.md](docs/EXAMPLES.md) has a set of experiments to try next, from evolving foraging out of random brains to worlds where several ways of life can live side by side.

## The app

| Screen | Key | What it shows |
| --- | --- | --- |
| Runs | F1 | Every run with its progress. Rename, note, pin, search, and trash with undo |
| Run | F2 | Curves across generations for every seed, the config as it was frozen, and how long lines of descent last |
| Instrument | F3 | One generation. Click a curve, or press F3 for the final population. The world in 2D or 3D, the chosen creature's senses, energy, brain activity and genome, and how well everyone picks the good food as the life goes on. Knock out a unit, drop food, branch from any tick. Every intervention is logged and can be replayed |
| Lineage | F4 | The family tree of the last generation, back to the common ancestor |
| New run | F5 | Pick a config, set seeds and threads, start it in the background or watch one world live |
| Sweep grid | `g` | A sweep over its axes, with learners, learning index, foraging or progress in every tile, the same over the generations (`t`), which parts of the brain each seed needs, and a Fisher test between any two tiles |

F6 switches between light and dark. The app can also draw any screen to a PNG without opening a window, which is how it is tested.

```sh
target/release/em-view --run runs/<run> --seed 0 --screen lineage --screenshot tree.png
target/release/em-view <replay.emr> --do "goto 150; select best; unit 1 3; knockout" --screenshot shot.png
```

| | |
| --- | --- |
| ![The curves of one run.](docs/screenshots/overview.png) | ![A sweep on its grid.](docs/screenshots/grid.png) |
| ![The world in 3D, with predators.](docs/screenshots/world-3d.png) | ![The app in its dark theme.](docs/screenshots/instrument-dark.png) |

## The command line

Every command takes `--json` and then prints exactly one JSON document on stdout. The full reference, written so a script or an agent can drive everything, is [AGENTS.md](AGENTS.md).

```sh
em run CONFIG.yaml --seeds 4            # run an experiment
em resume RUN_DIR                       # carry on after an interruption
em report RUN_DIR                       # a summary read back from the logs
em series RUN_DIR --col foraging        # one logged measure, per generation and seed
em sweep SWEEP.yaml                     # every cell and seed of a grid
em learners runs/NAME.sweep.json --home # learners per cell, with the home test
em probe score RUN_DIR --probe memory   # the ability tests on a saved population
em probe train CONFIG.yaml --probe detour2 --arch recurrent   # train a brain on a test directly
em probe lesion RUN_DIR --seed 0        # switch off each part of the brain and test again
em openness RUN_DIR --seed 0            # open-endedness measures from the lineage
em record RUN_DIR --seed 0              # one generation as NumPy arrays
em figures FIGURES.yaml                 # every figure of a write-up, as SVG with its numbers as CSV
em bench                                # creature-steps per second
```

## Python

```sh
pip install -e python
```

```python
import evolving_minds as em

run = em.Run("runs/forage-small-<hash>")
rec = run.record(seed=0, checkpoint=40)   # calls em record and opens the arrays
rec.group("hidden")                        # brain activity, [ticks, creatures, units]
em.cli("fisher", "25/80", "33/80")         # any em command, with its reply as a Python value
```

It needs only NumPy. See [python/README.md](python/README.md).

## A brain of your own

A brain is a layout and three functions. [docs/ADDING-A-BRAIN.md](docs/ADDING-A-BRAIN.md) walks through a complete one, [crates/cli/examples/own_brain.rs](crates/cli/examples/own_brain.rs), which is registered from outside the engine and then works in every command, in sweeps and in the app.

## Same bytes everywhere

The engine does its arithmetic in a fixed order with its own maths functions, and draws every random number from a key made of the config's hash and the seed. So the same config, engine version and seed give the same bytes, whatever the machine or thread count. A run resumed from a checkpoint matches one that was never stopped.

```sh
cargo test --release
em selfcheck --against results/determinism/golden.json
em selfcheck --as sim-2 --against results/determinism/golden-sim-2.json
```

The tests check energy balance on every tick, identical reruns on any thread count, resume equality and probe calibration. The two selfchecks compare a set of small runs with reference bytes, the second as an older engine version would have written them. [CONTRIBUTING.md](CONTRIBUTING.md) says how to change the engine without breaking either.

## Licence

The code is under the MIT licence, in [LICENSE](LICENSE). The fonts built into the app are under the SIL Open Font License, in [crates/viewer/fonts](crates/viewer/fonts).
