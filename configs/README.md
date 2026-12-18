# Configs

Example experiments. A plain file is one run and a `.sweep.yaml` file is a grid of runs over a base config. Each file starts with a few lines on what it turns on and what to read afterwards. `docs/EXAMPLES.md` walks through most of them.

The cost is wall-clock time on four threads of a laptop processor (`--threads 4`), for every seed the file names. Times marked estimated were worked out from a shorter run of the same file. Runs that keep a full lineage, replays and checkpoints take room on disk, from about 20 MB for `forage-small.yaml` to about 230 MB for each cell of `barrier.sweep.yaml`.

| File | What it is | Cost |
| --- | --- | --- |
| `forage-small.yaml` | Random recurrent brains that become foragers by selection alone. The engine's smoke test | 5 seconds |
| `four-foods.yaml` | Reflex brains in a world with four food types, one of them good | 1 second |
| `demo.sweep.yaml` | Reflex against recurrent brains, where the good food stays and where it changes | 3 seconds |
| `compressed.sweep.yaml` | Direct against compressed genomes in the world of `forage-small.yaml` | 4 seconds |
| `insect-live.yaml` | Insect-style brains, to watch live with `em-view --live` | 3 seconds |
| `learning-small.yaml` | A small cell of the learning grid with plastic brains | 51 seconds |
| `learning-grid-v1.yaml` | One cell of the learning grid, and the config `em bench` uses when given none | About 10 minutes, estimated |
| `learning-grid.sweep.yaml` | When does learning evolve? 108 cells over fixity, reliability, brain cost and brain | About 35 hours, estimated |
| `change-base.yaml` | Base of `change.sweep.yaml`, insect-style brains where the good food never changes | About 20 minutes, estimated |
| `change.sweep.yaml` | Change of the good food between lives against change inside a life | About 6 hours, estimated |
| `probes-v2.yaml` | The ability battery on a population evolving in the plain foraging world | 1 second |
| `ability-train.yaml` | Settings for `em probe train`, which trains brains directly on the probes | 2 seconds for 20 generations of training, 70 seconds as a run |
| `memory-world.yaml` | Food seen for 20 ticks and hidden for 40, in turns | 53 seconds |
| `memory-held-world.yaml` | Food shown for 2 ticks and hidden for 8, with creatures held still while it is shown | 37 seconds |
| `side-probe.yaml` | The held memory world, scored on the side probe that matches it | 30 seconds |
| `detour-world.yaml` | Walls that cannot be seen, laid out afresh every generation | 90 seconds |
| `pocket-world.yaml` | Every food item in a pocket of walls with one side open | 49 seconds |
| `homing-world.yaml` | A bite counts only once the creature is back where its life started | 52 seconds |
| `homing-clear-world.yaml` | Four nests with no food near them | 17 seconds |
| `predators.yaml` | Scripted predators that a group of prey can confuse | 14 seconds |
| `predators.sweep.yaml` | No predators, predators that cannot be confused, and predators that can. Its manifest is `runs/swarm.sweep.json` | 39 seconds |
| `coevolve.sweep.yaml` | Scripted predators against predators that are bred between generations | 26 seconds |
| `living-predators.yaml` | Predators that live, breed and starve in an ecological world | About 80 seconds, estimated |
| `ecology-small.yaml` | Ecological mode, with births and deaths in the world and no fitness function | 4 seconds |
| `regions-base.yaml` | Base of `regions.sweep.yaml`, an ecological world where a wrong bite costs 1.0 | About 15 seconds, estimated |
| `regions.sweep.yaml` | One food region against two | 28 seconds |
| `diet-base.yaml` | Base of `diet.sweep.yaml`, a heritable diet over two food types | About 20 seconds, estimated |
| `diet.sweep.yaml` | A heritable diet against one good food for everyone, at two costs of a wrong bite | 79 seconds |
| `diet-three.yaml` | A heritable diet over three food types growing mixed together | 103 seconds |
| `diet-four.yaml` | The same with four food types | 107 seconds |
| `diet-world-base.yaml` | Base of `diet-world.sweep.yaml`, a diet in two food regions that each have a good food as well | About 35 seconds, estimated |
| `diet-world.sweep.yaml` | The same crossed with a barrier between the halves and with good foods that swap | 139 seconds |
| `barrier-base.yaml` | Base of `barrier.sweep.yaml`, two food regions where food grows back in its own half | About 35 seconds, estimated |
| `barrier.sweep.yaml` | A barrier between the two regions, from open to closed | 172 seconds |
| `grow-base.yaml` | Base of `grow.sweep.yaml`, a recurrent brain whose number of units is inherited | About 20 seconds, estimated |
| `grow.sweep.yaml` | A brain that can grow, at three levels of brain cost | 59 seconds |
| `grow-plastic-base.yaml` | Base of `grow-plastic.sweep.yaml`, a plastic brain that can grow | About 13 minutes, estimated |
| `grow-plastic.sweep.yaml` | A plastic brain that can grow, in two worlds at three levels of brain cost | About 80 minutes, estimated |

Some files keep `probe: { version: 1 }`, the first learning probe, so that they give the same runs as before. A new config that leaves `version` out gets the second learning probe. `learning-grid-v1.yaml` is built into `em` as its default config and `forage-small.yaml` is used by the engine's tests, so change their values only together with the code that reads them.
