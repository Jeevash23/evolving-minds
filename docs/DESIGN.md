# Design

Why the engine is built the way it is. The model it simulates is in `docs/MODEL.md`. How to change it is in `CONTRIBUTING.md`.

The engine is an instrument. A result read off it has to be one that anyone can get again, so most choices below serve one promise. The same config, seed and simulation number give the same bytes in every output file, on any thread count and on any machine. That holds on the cpu backend, which is the reference.

## Shape of the project

| Crate | What it is |
| --- | --- |
| `crates/engine` | The simulation as a library. World, bodies, brains, evolution, probes, runs, sweeps and storage |
| `crates/cli` | `em`, the command line, as a library with a short program in front of it. It also serves the MCP tools and runs the selfcheck |
| `crates/gpu` | The graphics-card backend for brain steps |
| `crates/viewer` | `em-view`, the app |

The engine is a library, so the command line, the app and the tests all run exactly the same simulation code. The command line is a library too. A program that registers a brain of its own and then calls `em_cli::run()` is a complete `em` with one more brain (`docs/ADDING-A-BRAIN.md`).

The workspace has one optimised profile for builds, tests and benches. Tests run in release, so the target folder holds a single set of artefacts.

## Exact reproducibility

**Keyed, stateless randomness.** Every random number is a pure function of a key. The root key of a run comes from the config hash and the seed, and every other key is derived from it by purpose and index, such as the generation, the creature or the food item (`crates/engine/src/key.rs`). There is no generator state, so nothing about randomness needs saving in a checkpoint and the order in which threads run cannot change a draw. The numbers of the purposes are part of the file format. Changing one changes every run.

**No `rand` crate.** A dependency update must never be able to change an old run.

**Own maths in `detmath.rs`.** IEEE 754 fixes addition, subtraction, multiplication, division and square root bit for bit, and nothing else. A platform's `sin`, `ln`, `exp` or `tanh` can differ between machines and library versions. So the engine builds the few functions it needs from those five operations. The activation every brain uses, `squash`, is a rational approximation of tanh that needs no library call, stays in [-1, 1] and compiles to SIMD.

**No float reordering.** Rust never fuses or reorders float operations on its own, so a sum added in a fixed order gives the same bits on every machine. Brains loop over inputs in index order and never hand a sum to threads. Weights are stored column by column, so a matrix times a vector becomes a sum of scaled columns. The compiler turns that into SIMD without reordering any addition. Columns of inputs that are zero are skipped, which is exact.

**Native instructions are safe.** `.cargo/config.toml` builds with `target-cpu=native`, which turns on AVX2 where the machine has it. That changes speed only. A binary built this way may not start on an older processor, so `scripts/release.sh` builds releases for x86-64-v3 and checks that they give the reference bytes.

**Heading as a unit vector.** Turning is a small rotation with a polynomial sine and cosine, then a renormalisation. There is no angle to wrap.

**Integer energy.** Energy is held in whole micro-units in `i64`. Integer books balance exactly, so the energy gate is an equality test and not a tolerance.

**Fixed rules for ties.** When two creatures bite the same item, the lower slot eats first. Slots are reshuffled by breeding every generation.

**Seeds are the unit of parallel work.** A seed never shares state with another seed, so the thread count cannot change any output.

**No clock in the outputs.** No timestamp, host name or hash map ordering gets into any file. Wall-clock times live only in `progress.json`, which is not one of the reproducible outputs.

**Resuming gives the same bytes.** Parquet files cannot be appended to, so each generation's rows go to an append-only journal and the Parquet files are rewritten from it at every checkpoint. A checkpoint records how many journal rows existed. Resuming cuts the journal back to that point, which is what makes a resumed run byte-identical to one that was never stopped. The compact lineage works the same way without a journal.

**Checkpoints hold genomes, not brain states.** Checkpoints of a run with generations fall on generation boundaries, where a brain state is exactly `develop(genome, key)`. An ecological checkpoint holds the whole world and every brain state, because there is no clean slate to rebuild from.

**Replays are a recipe plus a proof.** A replay holds the config, what the generation started from and one hash of the world for every tick. The app lives the generation again with the engine and checks every tick against the hashes. A replay is small and a mismatch cannot pass unseen. A checkpoint has no hashes. The app can live one again too, and then it holds the survivors, bites and foraging of the whole life against the log, bit for bit, and always says that what it shows is relived.

**Recordings are lived again, not logged.** `em record` lives a generation again from its checkpoint and compares survivors, bites and foraging with the run's log, bit for bit. It refuses to write a recording that differs. A run stays as fast and as small as it was, and any checkpoint can be recorded later, with or without a lesion.

**Probes cannot touch a run.** A probe has its own arena, its own brain states and its own branch of the key tree. It reads genomes and writes scores. A gate test checks that a run with probes evolves exactly as the same run without them.

## Frozen and hashed configs

One YAML file describes one experiment. It is parsed with unknown fields refused, validated, and written out again in a canonical form whose field order is fixed by the code. Comments, spacing and key order in the YAML file therefore do not change it. The SHA-256 of that canonical form is the config hash.

The hash names the run folder, `runs/<name>-<hash12>/`, and is the root of every random draw. Any change to any setting gives a new hash, a new folder and new random numbers. That includes settings that only add a log column, so a config with such a setting is the same world with other draws. It is the price of keeping every setting of a run in one frozen file.

A run folder is never renamed, because resuming, sweeps and the app find a run by that name. A display name, a note and a pin live in `label.json` beside it, outside the reproducible outputs.

**Options at their default are left out of the frozen form.** Every option added to the engine is off by default and has a `skip_serializing_if` that leaves it out of the canonical form at that default. A config written before the option existed therefore has the hash it always had, and its runs still open and resume. The GPU backend follows the same rule. `brain.backend` is left out when it is `cpu`.

**Defaults for new runs are set before the config is read.** A default that should change for new runs cannot change in the struct, or the frozen configs of old runs would silently mean something else under the same hash. So `Config::load_new`, used for every new run, fills such a default into the raw YAML, and `Config::load`, used for run folders, does not. The one such default today is the learning probe. A new config that runs it and does not say which version gets version 2. A frozen config that leaves it out means version 1.

## Simulation numbers

`ENGINE_VERSION` in `crates/engine/src/config.rs` ends in a simulation number, such as `sim-18`. It is written into every checkpoint and replay. `SIM` is the current number and `OLDEST_SIM` the oldest whose runs this build still gives byte for byte.

The number goes up whenever a change could alter the arithmetic of any simulation. Because every option is off by default and left out of the frozen config, a config that asks for no newer option still gives the bytes of the older number. So a build reads the runs, checkpoints and replays of every number from `OLDEST_SIM` up to its own, and refuses anything else rather than silently giving different results. A run carried on by a newer build is stamped with the newer number. Its numbers are the same as an uninterrupted run's, and its files differ only in the stamp.

`em selfcheck --as sim-2` proves this on every build. It stamps its files as sim-2, runs the cases of the sim-2 reference and compares every file with `results/determinism/golden-sim-2.json`.

## The energy gate

Energy is the only currency, so a leak in the books would be a free lunch that evolution finds. Every tick keeps a ledger, and the gate test checks that the energy gained equals the energy spent plus the change in energy stored, on every tick, as an exact integer equality. Every mode and option keeps the gate. Reproduction moves energy from parent to child and creates none. Newcomers' energy is booked as arriving, and energy that leaves the world with a creature that dies of age or is caught is booked as lost.

## Data layout and speed

**Structure of arrays.** Creatures and food are a few dense arrays. Dead creatures keep their slot and leave the `live` list the tick walks, so slot i is creature i for the whole generation. There are no alive masks and no padding.

**No allocation in the tick.** Every buffer is made once per run.

**A uniform grid over food.** It is rebuilt only when food changes, so a creature looks at the nearby cells and not at every item. Items in reach are gathered into a small buffer and processed eight rays at a time with no data-dependent branch.

**Brains work on batches.** `develop`, `step` and `cost` take flat arrays with one row per creature, and a brain state is one flat row of `f32`. Checkpoints, knockouts, recordings and the app's brain view then work for every architecture with no special code, and a backend can step a batch on threads or on a graphics card without the world changing.

**Each brain publishes a layout.** It names the groups of units and the weight matrices. That is how brain cost counts synapses, how a unit is knocked out (a gain of zero), and how the app shows what drives a neuron.

**Brain cost is charged from structure.** It is worked out once after development and again after an intervention, because structure does not change within a life.

**Fleets and sweeps.** A fleet steps many worlds together and hands all their brains to one backend call. A sweep file expands to ordinary runs, each with its own frozen config and hash, and the whole grid goes to the runner at once. Plain loops stand in for scans and keys for a framework's random state. Evolution needs no gradients, so there is no autodiff.

**The bench times what a run pays for.** It times whole generations, with drawing genomes and developing brains, and keeps every creature alive, so a world costs population times ticks.

## The cpu reference and the GPU backend

The GPU code is a crate of its own, so the engine stays free of GPU dependencies and remains the bit-exact reference. It uses wgpu compute shaders, which reach the card through Vulkan with no CUDA toolkit to install.

Only the brain step moves to the card. Sensing and settling stay on the CPU threads, where the food grid and the energy books live. `develop` stays on the CPU and the developed rows are uploaded once per generation, so the card needs one shader per architecture. Each shader mirrors the CPU step on the same layout, so one step from the same state can be compared value by value.

On the card, brain state is stored by columns, value k of every creature together, so neighbouring shader threads read neighbouring memory. Rows are turned into columns on the card as they are loaded. A GPU fleet runs as two halves, half a tick apart, so the card steps the brains of one half while the processor moves the worlds of the other. Every world still sees exactly the same steps. `EM_FLEET_HALVES=1` turns the split off. The shaders are compiled without wgpu's added bounds checks, because every index stays inside its buffer and every loop has a fixed length. `EM_GPU_CHECKS=1` puts them back.

A graphics driver is free to fuse or reorder float operations, so GPU results are close to the CPU's but not bit-identical, and can differ between cards. That is why `brain.backend` is part of the config. A GPU run must not share a hash with a CPU run. New options are refused on the GPU backend until they have been compared there (`Config::cpu_only`).

## Lean dependencies

| Crate | Depends on |
| --- | --- |
| engine | `serde`, `serde_yaml`, `serde_json`, `sha2`, and `parquet` without arrow, Snappy compressed |
| cli | The engine and the GPU crate |
| gpu | `wgpu`, `pollster`, `bytemuck` |
| viewer | `miniquad`, `fontdue`, `font8x8`, `png` |

There is no `rand`, `rayon` or `clap`. Arguments are parsed by hand. The Parquet writer is pure Rust with fixed settings, so it gives the same bytes every time and builds quickly. It stays at version 55, because version 60 writes different bytes and the check against the sim-2 reference fails with it. A recording is written as `.npy`, a short header and raw little-endian values, so the engine writes it with no new dependency and any language reads it.

The app draws with miniquad on the GPU through OpenGL. The same draw list is rasterised on the CPU for `--screenshot`, so a screenshot needs no display and matches the window.

## Logs that grow with options

A new measure is logged only by runs that ask for it. Optional columns go in `GenRow::extra`, and `store::GenLayout` says which a config writes. A run that does not ask for an option has the columns, journal and bytes it always had.

A new version of a probe is a probe of its own, such as `detour2` beside `detour`. A config that lists the first version means what it always meant. The first learning probe is kept unchanged in the engine for the same reason, so every number made with it can be reproduced.

## The selfcheck

`em selfcheck` runs a fixed set of small runs, one case for each brain, mode, probe and option, and hashes every file they write. With `--against FILE` it compares those hashes with a reference kept in the repository and fails with exit code 1 if any file differs.

| File | What it is |
| --- | --- |
| `results/determinism/golden.json` | The reference of the current simulation number |
| `results/determinism/golden-sim-2.json` | The reference of sim-2. It is never written again |

The first ten cases in `crates/cli/src/selfcheck.rs` are the cases of the sim-2 reference and never change. Later cases are added after them, one for each option. The CI workflow runs both checks on x86_64 Linux, ARM Linux and an ARM Mac. The release script runs both on the release build before it packs anything. Passing the check on another machine shows that a run there is the same run.

## Adding an option safely

1. Make it off by default, and leave it out of the frozen config at that default with `skip_serializing_if`.
2. Validate it in `Config::validate`, and refuse it with any setting it cannot be combined with. If it has not been compared on the GPU backend, add it to `Config::cpu_only`.
3. Take any randomness it needs from a key with a purpose of its own, so it cannot move another draw.
4. Use only `detmath.rs` for maths, and add sums in a fixed order.
5. If it logs a measure, add an optional column that only runs asking for it write.
6. Add a gate test that checks the energy books, a rerun and a resume with the option on, and that configs without it keep their hash.
7. Raise `ENGINE_VERSION` and `SIM`, add a selfcheck case that turns the option on, and write a new `golden.json`. `golden-sim-2.json` must still pass.

## Thresholds fixed in advance

A number that decides a verdict is set by a rule written before the data it is read from is looked at. The home test's stricter line for choosing by cue is an example. A reflex brain cannot learn, yet some evolved reflex populations reach an approach share above 0.5 by reacting to the taste of the last bite. The rule took the seventh largest worst approach share among 240 evolved reflex populations of worlds where the good food changes, rounded up to two decimal places, so that at most 1 in 40 of them passes. That gave 0.6 (`CUE_SHARE_STRICT` in `crates/cli/src/learners.rs`). The line of 0.5 is still computed and reported beside it, so a result made with it can be checked against its own numbers. Neither line proves that a population learns. The stricter one only removes what a brain with no memory was seen to reach.

## For agents and the app

**Every command speaks JSON.** With `--json` a command prints exactly one JSON document on stdout, errors included, so a program never has to parse prose.

**The MCP server runs the command line.** `em mcp` starts its own executable again for each tool call, so the tools can never drift from what a person gets on the command line. Long work starts in the background and returns at once, and the agent polls.

**Nothing is deleted by accident.** Trashing a run is a move to `runs/.trash/` and can be undone. Only `em trash --empty yes` deletes, and no MCP tool does, so an agent can tidy up and a person decides what is lost.

**The app is a lens.** It never edits a config, because experiments are files under version control. It reads run folders on a second thread so the window never waits for a disk, and starts runs as background jobs that outlive the window. Every key in the instrument is also a command, so `--do` and the command palette can script it. Interventions are stamped with their tick and logged, so a branch is reproducible from the replay plus the log.
