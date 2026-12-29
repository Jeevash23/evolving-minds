# For agents

How an AI agent (or any script) drives Evolving Minds with no person at the screen. Everything here works headless.

## Ground rules

- The model the engine simulates is in `docs/MODEL.md`. The reasons behind the engine's design are in `docs/DESIGN.md`. How to change the engine safely is in `CONTRIBUTING.md`.
- Numbers you report must come from saved outputs, such as a run's Parquet logs read through `em report` or `em series`, or a `--json` reply. Never from memory.
- Any change to simulation arithmetic must bump `ENGINE_VERSION` and `SIM` in `crates/engine/src/config.rs`. Never call platform maths functions (`sin`, `ln`, `tanh`) in the engine. Use `detmath.rs`.
- Every new option is off by default and left out of the frozen config at its default, so old configs keep their hash and old runs still open. A build reads the runs of every simulation number from sim-2 up to its own. Before and after an engine change, run both selfchecks in the table below and compare the hashes of everything in `configs/`.
- New configs get learning-v2 when they leave `probe.version` out. A config that says `probe: { version: 1 }` keeps the first learning probe, so the result it was written for still reproduces. Never remove that line from such a config.
- Build with `cargo build --release`. Run the gates with `cargo test --release`. They must stay green.

## The CLI: `target/release/em`

Every command takes `--json` and then prints exactly one JSON document on stdout. Progress goes to stderr. `--quiet` silences it. On failure the JSON is `{"error": "..."}` and the exit code is 1. An option the command does not have, or one with its value left out, is refused and nothing is run. `em --version` gives the version of the program and of the simulation.

| Task | Command |
| --- | --- |
| Check a config and get its hash | `em config CONFIG.yaml --json` |
| Run an experiment | `em run CONFIG.yaml --seeds N --out runs --json` |
| Run part of one, as if interrupted | `em run CONFIG.yaml --stop-at GEN --json` |
| Carry on an unfinished run | `em resume RUN_DIR --json` |
| Progress of a run | `em status RUN_DIR --json` |
| Summary read back from the logs | `em report RUN_DIR --json`. A seed whose log is damaged is listed under `seeds_unreadable`, here and in `em learners`. The field is there only when a log cannot be read, and `em series`, `em run`, `em resume` and `em sweep` give it too. A finished seed whose log cannot be read is not counted as complete. The log has no checksums, so damage that only changes a number is not seen |
| Expand a grid without running it | `em sweep SWEEP.yaml --dry-run --json` |
| Run a grid | `em sweep SWEEP.yaml --seeds N --json` |
| One row per cell of a grid | `em report runs/NAME.sweep.json --json` |
| Throughput | `em bench --worlds 1,64,1024 --json` |
| Is there a usable GPU | `em gpu --json` |
| Run on the GPU | add `--backend gpu` to `run`, `sweep` or `bench` |
| Calibrate the learning probe | `em probe calibrate CONFIG.yaml --json` (exit code 1 if not calibrated) |
| Train a brain directly on the probe | `em probe train CONFIG.yaml --arch plastic --generations 200 --json` |
| Train a brain directly on another probe of the battery | `em probe train CONFIG.yaml --probe detour --arch recurrent --generations 200 --json`. `--probe` takes `learning` (the default), `memory`, `reversal`, `detour`, `homing`, `detour2`, `homing2` or `side`. The fitness is each creature's own score on that probe, and each row of the reply has the battery's `score` of the population with that probe's controls |
| Train on reversal by the index alone | `em probe train CONFIG.yaml --probe reversal --fitness index --json`. Without `--fitness` a creature is selected on the smaller of its reversal index and its score before the swap, and the reply has `"fitness": "learned-then-reversed"`. With `--fitness index` it is selected on the index alone, the older rule, and the reply has the shape that rule gives |
| Train a brain on several probes at once | `em probe train CONFIG.yaml --probe learning,memory,reversal,detour2,homing2 --arch recurrent --generations 400 --json`. Any list of two or more. Every creature is probed on each probe named in every generation and selected on the smallest of its scores. `--combine mean` selects on their mean and `--combine rank` on the smallest of its ranks in the generation |
| Probe the latest checkpoint of a run | `em probe score RUN_DIR --seed K --json`, and `--checkpoint GEN` for an earlier one |
| Probes of the battery on every creature of a checkpoint, whether or not the run listed them | `em probe score RUN_DIR --seed K --probe memory,side --json`, and `--checkpoint GEN` for an earlier one. `--checkpoint 0` is the population the run started from, which for a run seeded with `genome.init_from` is the saved population itself. `--probe` takes a list of `memory`, `reversal`, `detour`, `homing`, `detour2`, `homing2` and `side`. It reads the runs of older simulation numbers too |
| One logged measure, per generation and seed | `em series RUN_DIR --col learning_index_mean --json` |
| The same with each seed's mean over its last 100 generations | `em series RUN_DIR --col population --last 100 --json` |
| Find where an ability lives in the brain | `em probe lesion RUN_DIR --seed K --json` |
| Test whether a population learns in its own world | `em probe home RUN_DIR --seed K --json`. The verdict leads with `chooses_by_cue_strict` (share above 0.6, set by a reflex control), which is the headline, and has `chooses_by_cue` (share above 0.5, the old verdict) beside it |
| The same with the run's own predators in the test lives, as they were at the checkpoint | `em probe home RUN_DIR --seed K --predators --json`. Also on `em probe score`, `em learners` and `em converge` |
| The same, and any command below that counts choosers, leading with the old verdict | add `--verdict old` to `em probe home`, `em learners --home`, `em converge` or `em figures` |
| The same probes from a brain that has lived, not a newborn | add `--lived` to `em probe score --probe`, `em probe train --probe` or `em probe calibrate`. In a run it is `probe.lived: true` |
| The same probes from a brain of an age drawn afresh for each trial | add `--varied-age 100` to the same three commands. In a run it is `probe.varied_age: 100` |
| A saved population read at one age | `em probe score RUN_DIR --seed K --probe memory --age 400 --json`. Every trial starts from a brain exactly that many ticks old. `--age 0` is a newborn |
| Battery probes on a population kept by `em probe train --save` | `em probe score CONFIG.yaml --genomes FILE.bin --probe memory,side --json`, with `--arch NAME` for another brain than the config's, and `--lived`, `--varied-age N` or `--age N`. The food shown is type 0, as in training |
| A saved population with plasticity switched off, a lesion reading | `em probe score RUN_DIR --probe memory --age 400 --plasticity-off life --json`, or `--plasticity-off trials`. `life` sets the learning rates to zero in the life before the trials and puts them back for the trials. `trials` sets them to zero in the trials only |
| One probe by two starts in one training | `em probe train CONFIG.yaml --probe memory,memory@lived --json`. A probe of the battery in a list takes `@newborn`, `@lived` or `@varied` |
| Score a population on the first learning probe (the default is the second) | `em probe score RUN_DIR --seed K --probe-version 1 --json` |
| Count learners per cell of a sweep | `em learners runs/NAME.sweep.json --json` |
| The same, with the home test and the probe on every final population | `em learners runs/NAME.sweep.json --home --score 2 --json`. Each cell has both chooser counts, `chooses_by_cue_strict` and `chooses_by_cue`, and a `headline` block by the lead verdict |
| Compare two counts | `em fisher 25/80 33/80 --json` |
| Rank correlation of two lists, such as cell scores of two brains | `em rank 0,3,2,15 0,5,1,29 --json` |
| Home test of an earlier population, or with cues that lie | `em probe home RUN_DIR --seed K --checkpoint GEN --cue-reliability 0.75 --json` |
| Learners at every checkpoint, and how each seed's verdict moves | `em learners runs/NAME.sweep.json --home --at all --json` |
| Time the brain step alone on the graphics card | `em gpu --bench --json` |
| Name, annotate or pin a run | `em label RUN_DIR --name TEXT --note TEXT --pin true --json` |
| Move a run to the trash, list it, put it back | `em trash RUN_DIR`, `em trash --list`, `em restore NAME` |
| Check that this build gives the reference bytes | `em selfcheck --against results/determinism/golden.json --json` (exit code 1 if any file differs) |
| Check that old runs are still reproduced | `em selfcheck --as sim-2 --against results/determinism/golden-sim-2.json --json` |
| Draw every figure and table of a write-up from the logs | `em figures FIGURES.yaml --json` |
| Record one generation for analysis elsewhere | `em record RUN_DIR --seed K --checkpoint GEN --json` |
| The same with plasticity off, or with a group of units silenced | `em record RUN_DIR --lesion plasticity --json` |
| Move every cell of a sweep to the trash, put them back | `em trash runs/NAME.sweep.json`, `em restore runs/NAME.sweep.json` |
| Open-endedness measures of a run, from its lineage, checkpoints and log | `em openness RUN_DIR --seed K --window W --json` |
| The same for a run that kept the compact lineage only (`log.compact_lineage: true`) | `em openness RUN_DIR --seed K --json`, with nothing to add |
| The same for a run that kept no lineage at all, by living the seed again | `em openness RUN_DIR --seed K --relive --json` |
| Live the seeds of an old run or sweep again once and store their lineage, so `em openness` is fast from then on | `em relive runs/NAME.sweep.json --threads N --out FILE.json --json` |
| The same for an ecological run that is still going or was stopped | `em openness RUN_DIR --json`, read as it stood at its latest checkpoint |
| The same for seeds 0 to 7 of every cell of a sweep, one row per seed and per cell | `em openness runs/NAME.sweep.json --seeds 8 --relive --window 10 --json` |
| The seeds of a cell as replays, with the behaviour, parts needed and born wiring of every final population compared | `em converge runs/NAME.sweep.json --out FILE.json --json` |
| Compare again from a saved reply, on some cells only, and leave the wiring maps out of the new reply | `em converge --from FILE.json --only "world.fixity=0.75\|0.5" --summary --json` |
| Each population beside the same seed in another saved reply, such as one from an earlier checkpoint | `em converge --from FILE.json --against EARLIER.json --summary --json` |
| The home test with each group of units inside the brain silenced as well | `em probe home RUN_DIR --seed K --parts --json` |
| In which worlds each living creature can make a living | `em niches RUN_DIR --seed K --checkpoint GEN --json` |
| The same for a run with food regions, with the creatures sorted by the region they were in | `em niches RUN_DIR --json` on a run whose config has `world.regions: 2` |
| The spread of diets in a population | `em niches RUN_DIR --json` on a run whose config has `genome.diet: true`. With three or four food types `diets` is given type by type |
| Whether each line of descent has a way of its own | `em niches RUN_DIR --lines 400 --json` on an ecological run that kept a lineage, full or compact |
| The diet of a run through time | `em series RUN_DIR --col diet_mean --json`, and `--col diet_spread` |
| The same with three or four food types | `em series RUN_DIR --col diet_share_0 --json`, up to `diet_share_3`, and `--col diet_spread` |
| Crossings between food regions through time, in a run with `world.barrier_leak` or `log.region_crossings` | `em series RUN_DIR --col region_crossings --json`, and `--col region_held` |
| The controls of the detour and homing probes through time, in a run with `log.probe_controls: true` | `em series RUN_DIR --col detour_open_success_mean --json`, and `--col detour_efficiency_mean`, `homing_success_mean`, `homing_outbound_mean` |

A run folder is `runs/<name>-<hash12>/`. It holds `config.yaml` (frozen), `manifest.json`, and for each seed `generations.parquet`, `lineage.parquet`, `checkpoints/`, `replays/` and `progress.json`. A config with `log.compact_lineage: true` also writes `lineage.compact`, which holds who descends from whom and nothing else. A large sweep can set `log.lineage: false` with it and still be read by `em openness`. A run without it gets the same from `em relive`, which lives each seed again once, holds it to every saved checkpoint and writes `lineage.relived` into the seed's folder. It changes no file the run wrote.

A sweep's manifest names the folder each cell was written to. A command given the manifest looks for a run of that name beside the manifest first, so a sweep that was copied or moved with its manifest is read where it is now. Only `progress.json` contains wall-clock values. Everything else is byte-reproducible.

Long runs belong in a background job so they survive your session. On Linux with systemd a user unit does that, with a memory limit and a name to stop it by.

```sh
systemd-run --user --unit=em-run-NAME -p MemoryMax=8G -- target/release/em run CONFIG.yaml --quiet
systemctl --user stop em-run-NAME        # stop it. em resume carries on from the last checkpoint
```

## As MCP tools: `em mcp`

`em mcp` is a Model Context Protocol server on stdin and stdout. An agent that speaks MCP gets the engine as 30 tools and needs no shell.

The repository's `.mcp.json` registers it for clients that read that file when a session is opened in this folder. For any other client, the command is `target/release/em mcp`, started in the project folder.

| Tool | What it does |
| --- | --- |
| `list_runs`, `list_configs` | What is on disk |
| `check_config` | Validate a config and return its hash |
| `start_run`, `start_sweep` | Start work in the background and return at once with a job name. Where there is no systemd user session the job is an ordinary process, and the reply has its number under `process` |
| `run_status`, `report` | Progress, and summaries read back from the saved logs |
| `stop_job`, `resume_run` | Stop a background job, or carry on an unfinished run |
| `plan_sweep` | Expand a sweep into its cells without running it |
| `probe_calibrate`, `probe_train`, `probe_score`, `probe_lesion`, `probe_home` | The probes, and lesions of the brain. `probe_score` takes `probe` with a list of battery probes, such as `memory,side`, to run them on a checkpoint in place of the learning probe, and `checkpoint`. `probe_score`, `probe_train` and `probe_calibrate` take `lived` for a lived start and `varied_age` for a start of varied age. `probe_score` takes `age`, `plasticity_off`, and `genomes` with a config file in `run_dir`. `probe_train` takes `probe` to train on memory, reversal, detour, homing, detour2, homing2 or side in place of learning, and `fitness` for the rule of reversal. With a list of probes in `probe` it trains on all of them at once, and `combine` takes `min`, `mean` or `rank` |
| `learners` | Learners per cell of a sweep, optionally with the home test and probe scores |
| `selfcheck` | Whether this build writes the same bytes as a saved reference |
| `figures` | Every figure and table a YAML file lists, drawn from the saved logs as SVG with the numbers as CSV |
| `relive` | Live seeds that kept no lineage again once, in the background, and store their lineage beside the run for `openness` |
| `converge` | The seeds of a cell as replays of one world. What each final population does, which parts of its brain it needs, and how it is wired at birth, compared inside each cell and between cells |
| `niches` | In which worlds each living creature of a checkpoint can make a living, and how many such ways are present |
| `openness` | Open-endedness measures read back from a run. Lineages that last, how evenly they share the future, the depth of the common ancestor, change and novelty between checkpoints, brain structure in use |
| `record` | One generation lived again, with senses, brain activity, actions and weights of every creature written as NumPy arrays |
| `label_run`, `trash_run`, `list_trash`, `restore_run` | Name, pin, trash and restore runs. `trash_run` and `restore_run` also take `runs/NAME.sweep.json` for a whole sweep. Nothing is deleted |
| `bench`, `gpu` | Throughput and the graphics card |
| `screenshot` | Draw any app screen to a PNG and return its path |

Long work never blocks a tool call. Start it, then poll `run_status` or `report`.

## Looking at things: `target/release/em-view`

The app draws any screen to a PNG with no window. Read the PNG to see what a person would see. `--sweep NAME` opens the grid of `runs/NAME.sweep.json`, so `em sweep configs/demo.sweep.yaml` gives the `demo` used below.

```sh
em-view --screenshot out.png                                   # list of runs
em-view --run RUN_DIR --seed 0 --screenshot out.png            # curves across generations
em-view --run RUN_DIR --seed 0 --screen lineage --screenshot out.png
em-view --run RUN_DIR --seed 0 --checkpoint last --screenshot out.png --do "goto 200; select best"   # the final population, lived again
em-view --screen launch --screenshot out.png                   # configs and sweeps
em-view --sweep demo --screenshot out.png                      # a sweep on a grid over its axes
em-view --runs /tmp/em-runs --sweep demo --screenshot out.png  # the same for runs kept in another folder
em-view --sweep demo --converge FILE.json --keys 5 --screenshot out.png   # how alike the seeds of each cell ended
em-view --sweep demo --keys "3 t" --hover 470,300 --screenshot out.png   # foraging of every cell over the generations, read at one of them
em-view --live CONFIG.yaml --screenshot out.png --do "goto 120; select best"   # a world watched live
em-view --sweep demo --keys c --click "436,248 654,336" --screenshot out.png   # two tiles compared
em-view REPLAY.emr --screenshot out.png --do "goto 150; select best; view follow"
```

`em-view` refuses an option it does not have, an option with no value and a word that is neither an option nor a replay file, and exits with code 1. A mistyped command therefore never opens a window. `--run RUN_DIR` opens a run wherever it is. Without `--runs` the app then lists the folder that run is in. The list shows one folder at a time, with the folders in it and how many runs each holds, and names those that are links to somewhere that is gone. `--sweep NAME` is refused when that folder has no such sweep.

`--theme light|dark`, `--size WxH`, `--hover X,Y` and `--sidebar folded` shape the picture. `--screen` takes `runs`, `run` (the Overview), `instrument`, `lineage` or `launch`. `--keys "down enter"` presses keys before the picture is taken, by name (`enter`, `esc`, `up`, `down`, `left`, `right`, `pgup`, `pgdn`, `space`, `delete`, `backspace`) or as text, and `--click "X,Y X,Y"` clicks points, in that order. With `--hover` the picture shows the tooltip of that point. Points are in pixels of the picture.

The sweep grid shows learners, mean learning index, foraging or progress for every cell. Its foraging is the mean of each seed's last five generations. The list of runs and the seeds of the Overview show the foraging of the last generation alone, so the two numbers differ. The keys 1 to 4 or `m` choose which. `t` draws learners and the learning index, or foraging, over the generations in every tile. The line is the median of the seeds and the band holds their middle half, and all tiles share one scale. The large number of the learning index and of foraging is a mean of the seeds, and can stand far from the median when a few seeds learn and most do not. In a cell that is not finished the line is of fewer seeds towards its end, and the tooltip says of how many. It describes the seeds of the sweep and is not a test between cells. A click on a dot of a tile opens the run at that seed. The keys 5, 6 and 7 show how alike the seeds of each cell ended, in behaviour, in the parts of the brain they need and in born wiring. The behaviour tile leads with how many seeds choose by the stricter verdict, and has the share of pairs that agree and the old count under it. `v`, or `em-view --verdict old`, leads with the old one. On the parts measure a click on a tile, or Enter, lists the seeds of that cell. Each row has the share of approaches to good food and the net bites with the brain whole and with each part silenced. A filled box is a part the seed needs, by the rules of `em converge` and the lead verdict, and the line on top counts the seeds that need each part. Each number comes from one set of test lives, so read a value close to a line with care. Those three are read from an `em converge` reply, looked for as `runs/NAME.converge.json` or given with `--converge FILE`. Make one with `em converge runs/NAME.sweep.json --summary --out runs/NAME.converge.json`.

The Overview of a run has an openness panel, two curves that come from `em openness` and not from the log. They are the lines that last and the depth of the common ancestor. It is drawn for a run that kept a lineage, full or compact. The app runs the `em` beside it for this.

`--checkpoint GEN` opens the population of a checkpoint in the instrument and lives that generation again, and `last` is the latest one, which for a finished run is its final population. `--run RUN_DIR --screen instrument` opens the latest generation the run kept, in a replay or a checkpoint. The status line of a life from a checkpoint begins with "Relived". "Matches the log" means that survivors, bites and foraging are the run's own to the last bit. "Not in the log" means that there is nothing to check against, because the run ended before that generation was lived. A run made on a graphics card is not checked.

The lowest lane of the instrument's timeline shows choice within a life. The strong line is the share of good ones among everyone's bites over the last twentieth of the life (10 to 100 ticks). It starts again where the good food changes, and has a gap where fewer than ten bites were taken. The thin line is the share of the food there now that is good, counted in bites, which is where a population that takes whatever comes would be. It is a description of one life and not a test. The share rises when creatures learn, and also when those that choose badly die, so read it beside the lane of the living and the bites of single creatures. Food that is hard to reach or was just eaten also moves both lines. In a world of diets there is no thin line, because each creature has its own good food. The bites of the chosen creature are dots, good ones above and bad ones below. For a verdict on learning use the probe and `em probe home`.

A predator can be clicked like a creature, in the flat view and in 3D. A click on a predator chooses it over a dead creature under it, over a creature farther from the mouse, and whenever the mouse is well inside its body. The inspector then shows who it is, how many it has caught, its energy and age where predators live in the world, what its rays see, and the activity of its brain where it has one.

In the instrument, a world with food regions has its ground tinted by the cue that pays in each region, and food that pays where it lies has a ring. A creature with a diet shows it in the inspector as a bar split between the two cue colours. `c` starts a comparison. Two clicked tiles are then tested against each other with the same Fisher exact test as `em fisher`. The test counts learners, except on the behaviour measure (key 5), where it counts the populations that choose by cue by the lead verdict, which is what those tiles show. A line beside the measures that does not fit can be read whole by resting the mouse on it.

`--do` runs instrument commands in order, separated by semicolons. The same commands are in the app's palette.

| Command | Effect |
| --- | --- |
| `goto TICK` | Move to a tick |
| `select SLOT`, `select best`, `select none` | Choose a creature |
| `select predator SLOT`, `select predator best` | Choose a predator. The inspector then shows its energy, its catches, what it sees and its brain |
| `unit GROUP INDEX` | Choose a brain unit (group 0 is the senses) |
| `knockout`, `restore` | Silence or restore the chosen unit from this tick on |
| `food CUE X Y` | Drop food |
| `view world`, `view follow`, `view ride` | Show the whole world, follow the chosen creature, or ride along with it heading up |
| `zoom TIMES` | Magnify the world view |
| `clear` | Remove all interventions |
| `next` | In live mode, breed and start the next generation |

Interventions are logged as JSON lines. `em-view REPLAY.emr --interventions LOG.jsonl` re-applies a log, so a branch is reproducible from the replay plus the log.

Every call of `em-view` without `--screenshot`, `--icon` or `--help` opens a window. An agent with no display should always pass `--screenshot`, and drive the screen with `--keys`, `--click` and `--do` as above. An agent that does need the live window should open it on a virtual display of its own, not on the screen of a person who is working.

## Figures

`em figures FILE.yaml` draws every figure and table the file lists and writes them beside it, or into the folder named by `out`. Each figure is an SVG with a CSV of exactly the numbers drawn. Paths in the file are read from the project folder, like every other path.

This file draws the demo sweep of `em sweep configs/demo.sweep.yaml` three ways, and one run of `em run configs/forage-small.yaml` as curves.

```yaml
out: figures
figures:
  - { name: demo-foraging, kind: grid, sweep: runs/demo.sweep.json, measure: foraging }   # or learners, index
  - { name: demo-curves, kind: curves, sweep: runs/demo.sweep.json, column: foraging }
  - { name: demo-table, kind: table, sweep: runs/demo.sweep.json }
  - { name: one-run, kind: curves, run: runs/forage-small-1f12917cc988, column: foraging }
```

The home test is not in a run's logs. A grid with `measure: choosers` is drawn from a saved reply of `em learners --home`, named with `learners:`, as in `{ name: demo-choosers, kind: grid, sweep: runs/demo.sweep.json, measure: choosers, learners: demo-home.json }`. The tile shows the count by the stricter verdict with the old count beside it, and a table given `learners:` gets both counts as columns. `verdict: old` at the top of the file, or `em figures FILE --verdict old`, leads with the old verdict.

A grid shows a sweep over its axes with one tile for each cell and a dot for each seed. Curves show a thin line for each seed and a dark line for their mean, with one panel for each cell of a sweep on a shared scale. The same logs give the same bytes, so a figure in a write-up can be checked by drawing it again.

## Replays compared: `em converge`

The seeds of a sweep cell are replays of evolution in one world. `em converge` measures every final population and compares the populations of a cell.

- **Behaviour.** The home test as it stands. A chooser is a population that chooses by cue, by the stricter verdict unless `--verdict old` is given. A cell gives `choosers`, by the lead, and `choosers_strict` and `choosers_old` beside it. In the list of populations `chooser`, `choosing_signature` and `solution` hold the old verdict, and the same names ending in `_strict` hold the stricter one, so a saved reply can be compared again by either verdict with `--from`.
- **Parts needed.** The same lives with plasticity off and with each group of units inside the brain silenced. The choosing signature of a chooser is the set of lesions under which it stops choosing by cue. The eating signature is the set that leaves less than half of the net bites. The learning probe is scored under the same lesions.
- **Born wiring.** The product of the born weights along each path from the senses to the actions, averaged over the creatures. It does not change when hidden units are reordered or their signs flipped, so seeds are compared without matching units. The distance between two populations is the smallest over the two symmetries of the world, a swap of the cues and a swap of left and right.
- **Convergence index.** 1 minus the mean wiring distance of a set of pairs over the mean distance between single creatures of generation 0 of the same seeds. 1 is the same wiring and 0 is no closer than random starts.
- **The same seed at another time.** With `--against EARLIER.json` each population is laid beside the population of the same seed in another saved reply. Measured at an earlier checkpoint, that is the same line of descent some generations before. The index divides by the mean distance between random starts of different seeds, so it shows how far a line moves in that time on the scale the replays are compared on.

Measuring is the slow part, so save the reply with `--out` and compare again with `--from FILE --only SETTING=V|V`. The full reply holds every population's wiring maps and runs to megabytes, so keep it out of git, for example under `runs/`, and add `--summary` for a small reply to keep with a write-up. The reply defines every measure under `definitions`. It works on runs with generations only.

`em niches RUN_DIR` asks a different question of one population. Every living creature gets test lives with each food type good and no births. A creature makes a living in a world when it ends with at least its starting energy. The reply gives the share of creatures that live on one cue only, on both or on neither.

With `--lines W` on an ecological run, every living creature is also traced to its ancestor that was alive W epochs before. A line is everyone who shares one such ancestor, so the lines are the persistent creatures of `em openness` at that window. The reply sets the lines beside the kinds. It gives how many lines there are, the kinds, mean diet and regions of each line that holds a tenth of the creatures, the chance that two creatures share a kind inside a line and between lines, and `each_line_its_own_way`, which is true when two lines live on different food types. A window longer than the time lines of one way take to merge leaves about one line for each way.

## Tests with the run's predators

`em probe home`, `em probe score`, `em learners` and `em converge` take `--predators`. Without it they behave as they do with no predators in the test, so a saved verdict does not move.

| Run | Without `--predators` | With it |
| --- | --- | --- |
| Scripted predators | They are in every home life already. The probe's arena has none | The home lives are the same. The probe's arena has them |
| Predators bred between generations (`predators.evolved`) | The home lives have predators with the random genomes of generation 0. The arena has none | The predators have the genomes the checkpoint holds. A home life of a generation the run lived is then that generation, bite for bite |
| Predators that live in the world (`predators.living`) | The home test starts a fresh world from the saved genomes | Each test life is the epoch after the checkpoint, lived from the saved world with its predators, their energy and their brains |

In the probe's arena the predators are the run's own, at the number that keeps the home world's for the arena's area, up to 1,024. The reply gives `in_arena`, `for_home_density` and how many creatures were `caught`. Only the second learning probe has an arena they can be in. With predators a brain with no memory no longer scores exactly zero on the probe, because predators carry what happened in the pairing rounds over to the test.

## Options for divergence

These options let one population split into several ways of making a living, let the good food change in two separate ways, put predators into the world as creatures of their own, and let a brain change its size. They are off unless a config asks for them. A config that leaves them out has the hash it always had and gives the same bytes.

### Food regions and barriers

| Setting | What it does |
| --- | --- |
| `world.regions: 2` | Cuts the world into upright strips of equal width. The scheduled good food type pays in the first strip and the next type in the second, so with two regions cue 0 pays in one half and cue 1 in the other. Works in both modes. No creature can sense where it is. The cpu backend only |
| `world.regrow_in_region: true` | With food regions, an eaten item regrows in the region it was eaten in, at a new place in that strip. The number of items of each food type in each region then stays what it was when the food was laid out. Without it an eaten item regrows anywhere in the world, and each food type drains into the region where it does not pay. Needs `world.regions` above 1. Works in both modes. The cpu backend only, as regions are |
| `world.barrier_leak: 0.01` | A barrier between food regions. A move that would take a creature into another region goes through with this chance. Otherwise the creature is held. It keeps its place across the world, still turns and moves along the barrier, and pays for the move. Every boundary has the barrier, the edge where the world wraps round included, so a world with two regions has two barriers. A child is born on its parent's side, and in a run with generations it starts its life in the region its parent ended in. At 0 no creature and no line of descent changes region. The chance is drawn for every move that would cross, from the engine's keyed generator, so a creature that keeps pushing gets a new draw each tick and crossings fall more slowly than the leak. Predators are not held. Senses are not blocked, so a creature sees and smells food across the barrier and can bite an item in reach on the other side. Newcomers and the creatures of generation 0 start anywhere. Needs `world.regions` above 1. At 1, the default, there is no barrier and the config has the hash it always had. Works in both modes, with `world.regrow_in_region` and with `genome.diet`. The cpu backend only, as regions are |
| `log.region_crossings: true` | For a run with regions and no barrier. Logs `region_crossings` and `region_held` as a run with a barrier does, so the open cell of a sweep over the leak has its crossings too. It changes nothing in the world. Needs `world.regions` above 1 |

`configs/regions.sweep.yaml` is the ecological world of `regions-base.yaml` with one region and with two. For an ecological run with regions, `em niches` gives test lives in worlds with one region each, then sorts the creatures by the region they were in and reports the share of specialists found where their cue pays (`by_region`). A recording's `layout.json` names the good type of each region, and `rec.food_good` in Python gives the type that pays where each food item lies.

A run with a barrier logs `region_crossings` and `region_held` for every generation or epoch. The first is the moves that took a creature into another region and the second is the moves the barrier held back. Read them with `em series RUN_DIR --col region_crossings --last 100 --json`. Crossings over crossings plus held is the share of attempts that went through, and it comes out at the leak. Held over the population times `lifetime_ticks` is the share of all moves spent pushing at the barrier. A child born beside its parent is not a move and is not counted. `configs/barrier.sweep.yaml` crosses five leaks, from open to closed, in one world with two regions.

### Diets

| Setting | What it does |
| --- | --- |
| `genome.diet: true` | One more gene, the last of the genome, sets the share of each of the two food types a creature can digest. The shares add up to one. A bite of a type gives `world.bite_energy` times the creature's share of it and costs `world.bad_bite_energy` times the rest, so what a food pays depends on who eats it and the world has no good food type. `world.bad_bite_energy` sets how hard the trade-off is. Refuses `world.fixity`, `world.reliability`, `world.cue_reliability`, `world.regions` and `world.switch_every` away from their defaults unless `world.good_with_diet` is set. The cpu backend only |
| `genome.diet: true` with `world.food_types: 3` or `4` | A diet over three or four food types. The last genes of the genome are one diet gene for each food type, in the order of the types. Each gene is divided by 3 and added to the even share, and the shares are the nearest point to that where no share is negative and they add up to one. Equal genes are an even diet, and a gene 3 above every other is a diet of that type alone. A bite pays as with two types, `world.bite_energy` times the share of its type less `world.bad_bite_energy` times the rest. The diet genes mutate with `genome.mutation_sigma` like every gene, and a birth moves a share by about that over 3. The gene of a type with no share can lie up to 1.0 below the point where the share would come back, so a line on one food alone keeps children on that food. `genome.zero_rate` leaves these genes alone. Works in both modes and with `world.good_with_diet`. Two food types keep their one gene, their hash and their bytes. The cpu backend only |
| `world.good_with_diet: true` | With `genome.diet`, keeps the world's good food as well. A bite of the food type that is good where and when it is taken pays by the eater's diet, and a bite of any other type is a bad bite for everyone. With it a diet can be used with regions, fixity, reliability, the two change settings, `switch_every` and `cue_reliability`. The cpu backend only |

`configs/diet.sweep.yaml` crosses the diet with the hardness of the trade-off, in an ecological world. `configs/diet-world.sweep.yaml` puts a diet in two food regions and crosses a barrier between them with good foods that stay or swap. A run with a diet logs `diet_mean` and `diet_spread` for every generation or epoch. `em niches` on such a run gives test lives in worlds where one food type grows alone, and adds the spread of diets (`diets`) and the mean diet of each kind (`diet_by_kind`). In Python, `rec.diet` is the diet of every creature of a recording.

With three or four food types a run logs `diet_share_0` to `diet_share_3`, one for each of its food types, in place of `diet_mean`. Each is the mean share of that type over the creatures and they add up to one. `diet_spread` is then the root of half the mean squared distance between a creature's shares and the mean shares. With two types that is the standard deviation of one share, so the column means the same at every number of types. It is 0.5 for two pure specialists in equal numbers, 0.577 for three and 0.612 for four. `em niches` gives `diets` type by type, with `mean_share`, `sd_share`, `histograms`, `specialists_on` and `all_specialists_present`, and `diet_by_kind` and each line of `--lines` give `mean_shares`. The reply defines them under `diets_over_more_types`. In Python `rec.diet` is `[creatures, types]`, and `Recording.diet_shares(genes)` gives the shares of any diet genes, such as those of `rec.births["genome"][:, -types:]`. `configs/diet-three.yaml` and `configs/diet-four.yaml` are one mixed region with three and with four foods.

### Change between lives and within a life

| Setting | What it does |
| --- | --- |
| `world.change_between: 0.25` | The chance that the good food at the start of a life differs from the good food at the end of the life before. Nothing changes inside a life because of it |
| `world.change_within: 0.25` | The chance that the good food changes inside a life, at the end of its early part (`world.early_fraction`). It does not move what the next life starts on, which is whatever this life ended on unless `change_between` says otherwise |
| `world.ramp_start: 1000` | A ramp of the bad bite that starts late. The cost of a wrong bite stays at `world.bad_bite_energy` until this generation or epoch, moves in a straight line to `world.bad_bite_energy_final` over the next `world.ramp_generations`, and holds there. With `ramp_generations: 1` it is a step. `em niches`, the home test, the probes and `em record` take the cost of the checkpoint's generation from the same rule, and `em niches` gives it for each seed as `bad_bite_energy`. Needs `world.ramp_generations` above 0. At 0, the default, the ramp starts at once |

The two change settings replace `world.fixity` and `world.reliability`, which must then stay at 1.0. `world.reliability` changes the good food inside a life as well as the cue a creature meets early, so it cannot tell the two kinds of change apart. These two settings can. A sweep can cross them, as `configs/change.sweep.yaml` does in a world like that of the learning grid. They work on both backends, because they only choose the good food of each generation. `em probe home --switch` and `em learners --home --switch` weigh the usual life by one minus `change_within` in such a run, where they would use the reliability.

### Predators that live in the world

| Setting | What it does |
| --- | --- |
| `predators: { count: 16, living: { slots: 96, architecture: reflex } }` | Predators that live in the world, in ecological mode with `body.social_vision`. Each has energy of its own, gains `catch_energy` from a catch, pays `basal_per_tick` and `move_per_tick`, starves at zero, dies of age, and has a child at `reproduce_at`. Its genome is its own and its brain can be another architecture than the prey's. `living: {}` takes every default |

A run with predators that live in the world logs `predators_alive`, `predator_births`, `predator_deaths` and `predator_mean_energy` for every epoch, and keeps their lineage in `predators.compact` in each seed folder. `em openness` reports the same lineage measures for them under `predators` in each seed, and `em record` writes what each predator sensed, chose and held in its brain, with its energy, identity and births. `configs/living-predators.yaml` is a starting point.

### Brains that grow

| Setting | What it does |
| --- | --- |
| `brain: { architecture: grow, max_hidden: 16, start_hidden: 2 }` with `genome.structure_rate: 0.05` | A recurrent brain whose number of units is inherited. A creature of generation 0 has `start_hidden` units and none can have more than `max_hidden`. At a birth, with chance `structure_rate`, a unit is switched on with fresh weights, or a unit is copied with its weights, or a unit is removed. A unit that exists is charged for where the brain has a cost. Direct genomes and the cpu backend only |
| `genome: { structure_on_rate: 0.02, structure_copy_rate: 0.02, structure_remove_rate: 0.01 }` | A chance of its own for each of the three structural mutations, in place of `structure_rate`. A birth carries at most one, so the three must not add up to more than 1. Giving them together with `structure_rate` is refused |
| `brain: { architecture: grow-plastic, max_hidden: 16, start_hidden: 2 }` with either kind of rate | A plastic brain whose number of units is inherited. A unit that does not exist has no weights and no learning rates, so a life cannot learn it into being. A copied unit reads and learns what the original does and sends nothing until a mutation gives it something to send, so a copy changes nothing in the life it appears in. Direct genomes and the cpu backend only |

A run with the `grow` or `grow-plastic` brain logs `units_mean` and `units_max` for every generation, and `em openness` gives them under `complexity`. `configs/grow.sweep.yaml` crosses `grow` with three levels of brain cost. `configs/grow-plastic.sweep.yaml` crosses `grow-plastic` with the same costs in a world where the good food changes and one where it does not.

## Worlds that ask for an ability

Options that each make one ability pay in a creature's own life. They are off unless a config asks for them, work in both modes and run on the cpu backend only. What each world asks of a creature is in `docs/MODEL.md`.

| Setting | What it does |
| --- | --- |
| `world.food_shown_ticks: 20` with `world.food_hidden_ticks: 40` | A memory world. All food is seen and smelt for the first number of ticks and hidden from both for the second, in turns, on the clock of the generation or epoch. Hidden food stays where it is and can be bitten. One setting without the other is refused. `configs/memory-world.yaml` |
| `world.walls: 64` | A detour world. That many walls that cannot be seen are laid out afresh for every generation or epoch, each upright or level, with its middle anywhere. A move that would cross one is held. The creature stays where it was, has still turned and paid for the move, and feels a bump through the damage sense. Senses are not blocked and predators are not held. The log has `wall_bumps`, the moves held in each generation or epoch. `configs/detour-world.yaml` |
| `world.wall_length: 4.0` | How long each wall is. 4 by default, the length of the detour probe's wall. Needs `world.walls` above 0 and must be below half the shorter side of the world |
| `world.nest_radius: 3.0` | A homing world. The energy of a bite is held by the creature and becomes its own only when it is within this distance of where it started its life or was born. Nothing marks that place. A wrong bite costs at once, a bite is still tasted where it is taken, and what a creature holds is lost with it and at the end of a life in a run with generations. `foraging` counts what came home, and the log has `nest_banked_share`, the energy brought home over the energy bitten. `configs/homing-world.yaml` |
| `world.held_ticks: 2` | In a memory world. No creature turns or moves for that many ticks from the start of every turn of shown and hidden food. With the value of `world.food_shown_ticks` creatures are held exactly while food is shown, as the memory probe holds them, and with more they are held on into the dark. A creature that is held can still bite and pays nothing for moving. The way it faces can then not stand in for a memory. Must be below the sum of the shown and the hidden ticks. `configs/memory-held-world.yaml` |
| `world.pockets: true` | A detour world of pockets. Every food item lies in the middle of a pocket of walls of its own, a square `world.wall_length` across with one side open. An eaten item grows back somewhere else and its pocket goes with it, so there is no place worth waiting at. The open side is drawn when the item grows, and for every item again at the start of an epoch. No two pockets overlap, so the food items must leave room. Four times the food count times the square of the pocket's width may be at most four fifths of the world. The log has `wall_bumps`. Refuses `world.walls`, `world.regions` above 1 and `world.nest_sites`. `configs/pocket-world.yaml` |
| `world.pocket_hand: true` | With `world.pockets`. Each pocket is four walls set like the blades of a pinwheel, each the barrier of the detour probe, 0.625 wall lengths from the food and reaching a quarter of its length to one side and three quarters to the other. From any side the short way round is to the same hand. The hand is the same for every pocket of a generation or epoch and is drawn afresh for the next, so it can be found in a life and not inherited. A pinwheel is one and a half wall lengths across |
| `world.nest_sites: 4` | In a homing world. That many nests are laid out for a generation, or once for an ecological run, and every creature has one of them as its home. In a run with generations a creature starts its life within one unit of its nest, and the creatures are shared out over the nests by slot. A newborn or newcomer of an ecological run has the nest nearest to where it appears. Needs `world.nest_radius` and one region |
| `world.nest_clear: 4.0` | With `world.nest_sites`. No food grows within that distance of a nest, so every bite is taken at least that far from home, and with a clear distance above the nest radius `nest_bitten_near_share` is zero. The ground round all nests together must be at most half the world. `configs/homing-clear-world.yaml` |

The home test, `em niches` and `em record` live the run's own world, so they have its hidden food, walls, nests, held ticks, pockets and laid-out nests. The arena of the learning probe has none of them. A recording of such a run names the settings under `world` in `layout.json`, with the walls of its generation, and a homing world adds the arrays `carried` and `nest`. A pocket world gives the walls as they stood at the first tick, three or four for each food item in the order of the items, with `pocket_hand` and the `hand` of the generation. A pocket goes with its item when the item grows back, and that is not recorded. A world with laid-out nests adds `nest_sites`. In Python `rec.food_hidden` says for each tick whether food was hidden, `rec.walls` gives the two ends of each wall, and `rec.carried` and `rec.nest` open the two arrays.

A world can fail to move its probe for reasons the world cannot rule out. In the memory world a creature that has turned towards food and keeps going reaches it with no memory in its brain. In the detour world a creature that turns away at a bump finds other food. Read the matching probe, and with `log.probe_controls: true` its controls, before reading a world's foraging as the ability. For a memory world with `world.held_ticks` the matching probe is `side`, below, and not `memory`. The memory probe shows food for longer and waits longer, so it can miss a memory that lasts a few ticks.

## Probe controls in the log

A run that lists the detour or the homing probe logs one score for each, `detour_success_mean` and `homing_index_mean`. With `log.probe_controls: true` it also logs the controls the battery works out beside them. The setting is off by default and left out of the frozen config, so a config without it has the hash it always had and writes the files it always did. It changes nothing in the world or in any probe. A config with it has a hash of its own, and the hash seeds a run, so it is the same world with other draws.

| Column | Probe | What it is |
| --- | --- | --- |
| `detour_open_success_mean` | detour | The share of creatures that reach the same food with no barrier in the way. Detour success over this is how much of its reach a population keeps when the barrier is there |
| `detour_efficiency_mean` | detour | The shortest way round over the distance travelled, over the trials with a barrier that reached the food. Empty in a generation where no creature reached it |
| `homing_success_mean` | homing | The share of trials that end within one unit of the start |
| `homing_outbound_mean` | homing | The share of trials in which the creature reached both foods and so had a way home to find. A homing index near zero with this near zero is a creature that never left |

Each is the mean over the creatures probed, in the generations the battery runs (`probe.every_generations`), and empty in the others. A run that lists one of the two probes gets that probe's two columns. The setting is refused in a run that lists neither.

`em probe train --probe NAME` trains on one probe of the battery as `em probe train` does on the learning probe. A creature is selected on its own memory index, reversal score, detour success, homing index, detour-v2 index, homing-v2 index or side index. Detour efficiency breaks ties for detour and ending back at the start breaks them for homing, each at a thousandth of its size. The reversal score is the smaller of the reversal index and the score before the swap, so a creature is selected only when it learns the first lesson and then undoes it. `--fitness index` selects on the index alone, the older rule. A brain can pass that rule by holding the first lesson the wrong way round, so it is kept to compare with earlier training. Every creature is probed in every generation. `--save FILE` keeps the trained population, best first, as with the learning probe. `--probe-version` is for the learning probe and is refused with another. `--fitness` is for reversal and is refused with another.

## The second detour and homing probes

`probes: [detour2, homing2]` asks for detour-v2 and homing-v2. They are probes of their own, so a config can list them beside `detour` and `homing` or without them, and no config that lists the first versions changes. A reflex brain, which has no memory, can be trained to score well on detour success and on the homing index of the first versions. On the second versions a brain with no memory scores exactly zero, whatever it is trained to do, because each is scored against a control in which the same behaviour cancels. How each is built is in `docs/MODEL.md`.

| Column | Probe | What it is |
| --- | --- | --- |
| `detour2_index_mean` | detour2 | With each of the two barriers of the detour probe the creature has a first trial to find the way round and three more, with its brain not reset. In a later trial it scores +1 when it first comes to the line of the barrier beyond the nearer end, where the way is open, and -1 when it comes to it as far out on the other side. A trial counts only when the creature reached the food in it and in the same trial with the other barrier. The index is the mean over the six later trials. 1 is a creature that goes round the open end to the food without touching the barrier first |
| `detour2_found_mean` | detour2 | The share of first trials in which the creature reached the food |
| `detour2_success_mean` | detour2 | The share of later trials in which it did |
| `homing2_index_mean` | homing2 | The creature goes out over three foods in eight ways and has 40 ticks to get back. The index is the share of the way home it covers, less the share the same moves cover towards the homes of its other trials, over what a perfect homer would have left, times the share of trials in which it reached all three foods. One path whatever the trial gives exactly zero and ending at the start every time gives 1 |
| `homing2_share_mean` | homing2 | The plain share of the way home, as the homing index of the first version has it. A brain with no memory can score on it |
| `homing2_success_mean` | homing2 | The share of trials that end within one unit of the start |
| `homing2_outbound_mean` | homing2 | The share of trials in which the creature reached all three foods |

A run that lists a probe logs all its columns, in the generations the battery runs. `em probe calibrate` reports both under `battery2`, with a hand-coded agent that must score 1, random agents that must sit at zero and reflex brains that must score exactly zero. `em probe train --probe detour2` and `--probe homing2` train on them.

## A probe for where the food was

`probes: [side]` asks for side-v1. It is a probe of its own, off unless a config lists it, so no config that lists `memory` changes. It asks what a memory world with `world.held_ticks` asks, where the food was a few ticks ago. The memory probe asks the same of one long showing and long waits, so it can stay at zero in populations that pass such a world.

The creature is held still. A food is shown to one side for 2 ticks and hidden. After a delay the creature is released for 8 moves with nothing in view. After each move it scores +1 when it is nearer to where the food was than to the same point mirrored across the line it faced, and -1 when it is nearer to the mirrored point. Every trial is summed with its mirror image, so a brain with no memory scores exactly zero, whatever it does.

| Column | What it is |
| --- | --- |
| `side_index_mean` | The mean of the score over the four delays, two sides and two places the food is shown at |
| `side_delay_1_mean`, `side_delay_3_mean`, `side_delay_5_mean`, `side_delay_9_mean` | The same at each delay. A delay is the ticks from the last sight of the food to the first move. A world that shows food for S ticks and holds for H asks for a delay of H - S + 1, so the worlds held for 2, 4 and 6 with food shown for 2 ask for 1, 3 and 5 |
| `side_other_mean` | The same score with a food type that is not the good one. A control |
| `side_moved_mean` | The share of trials in which the creature ended away from where it started. An index near zero with this near zero is a creature that stood still |

- **Read the delay the world asks for, not the index alone.** A population of a world held for 6 can score at a delay of 5 and below zero at a delay of 1, so the mean over the delays can hide what it has.
- **The food shown is the good food.** In a run's log and in `em probe score` the probe shows the food type that is good in that generation, after the early part of the life. In `em probe train` and `em probe calibrate` it shows type 0.
- **No trial starts from a newborn brain.** The creature first lives ten turns of shown and hidden food in the arena, with nothing to eat. Every trial starts from its brain as that life left it. Without this the probe does not see the memory of a plastic brain, which is in weights that change in life.
- **On a population that already exists.** `em probe score RUN_DIR --seed K --probe side,memory --json` runs it on every creature of the latest checkpoint, and `--checkpoint GEN` on an earlier one. The run need not have listed the probe.

`em probe calibrate` reports it under `side`, with a hand-coded agent that must score 1 at every delay, random agents that must sit at zero and reflex brains that must score exactly zero. `em probe train --probe side` trains on it, alone or in a list. `configs/side-probe.yaml` is the held memory world with the probe listed.

## A lived start for the other probes

Memory, reversal, detour, homing, detour2 and homing2 start every trial, or every schedule of trials, from a newborn brain. A brain whose memory is in weights that change in life is not that brain. `probe.lived: true` gives these six the short life the side probe has. The creature first lives ten turns of shown and hidden food in the arena, with nothing to eat, and wherever one of the six would start from birth it starts from the brain as that life left it. Off by default and left out of the frozen config, so a config without it has the hash and the bytes it always had.

| Where | How |
| --- | --- |
| In a run's battery | `probe: { lived: true }` in the config. Refused when none of the six is in `probes`. The columns keep their names, so a run says which start it used in its config and nowhere else |
| On a saved population | `em probe score RUN_DIR --seed K --probe memory,reversal --lived --json`. Without `--lived` it is the newborn start, so one checkpoint can be read both ways. The reply has `"lived": true` |
| In training | `em probe train CONFIG.yaml --probe detour2 --lived --json`, alone or in a list. The population is drawn as without it. The reply has `"lived": true` |
| In calibration | `em probe calibrate CONFIG.yaml --lived --json`. The reply has a block `lived_start` |

- **A brain with no memory scores the same by both starts, to the bit.** A reflex brain has nothing a life can change. So the exact zero of memory, reversal, detour2 and homing2 holds with a lived start, and calibration shows it.
- **The hand-coded agents are not the test with a lived start.** They keep state from birth, such as a count of their own steps, and the short life is in it. With `--lived` the detourer no longer passes detour-v2. The block `lived_start` gives what must hold, every reflex brain at exactly zero and random agents at chance.
- **The side probe always has the life and the learning probes never do.** `--lived` and `probe.lived` change neither.
- **Read a homing score with a lived start with care.** Home in the homing probes is where the trial starts. A newborn was born there. A creature that has lived was put there, and nothing marks the place.

## A start of varied age, and a start for each probe

A probe that always starts from one state can be passed by a brain that is fitted to that state. A brain trained from birth can lose an ability after a few ticks awake, and one trained with the fixed life of `probe.lived` can lose it when read from birth. `probe.varied_age: 100` asks for an ability that holds at any age.

Before its trials every creature lives a life in the arena, food shown for 2 ticks and hidden for 8 at a place drawn for each showing, with nothing to eat. Each trial starts from its brain as it was at an age drawn afresh. In one run of the battery the ages are zero, a newborn, and seven drawn between 1 tick and the bound. A creature gets one of the eight for each trial. Trials that are scored against one another, such as the two sides of the memory probe or the two schedules of reversal, get the same one, so the score is still about the cue and not about the age. The ages are drawn again for every generation.

| Where | How |
| --- | --- |
| In a run's battery | `probe: { varied_age: 100 }`. It is for all seven battery probes, the side probe included. Not together with `probe.lived`. Refused when no battery probe is in `probes` |
| On a saved population | `em probe score RUN_DIR --probe memory --varied-age 100 --json`. The reply names the ages drawn under `ages` |
| At one age | `em probe score RUN_DIR --probe memory --age 400 --json`. The same kind of life, stopped at exactly that age. Use it to read a population at ages it was and was not trained on |
| In training | `em probe train CONFIG.yaml --probe detour2 --varied-age 100 --json`. The population is drawn as without it |
| In calibration | `em probe calibrate CONFIG.yaml --varied-age 100 --json`. The reply has a block `varied_start` |

- **A brain with no memory scores the same at every age, to the bit.** So every exact zero holds, and calibration shows it for all seven probes.
- **An age of zero is a newborn.** `--age 0` gives the six older probes the score they have from birth. It gives the side probe another score than its usual one, because the side probe as it stands has its short life.
- **A start of its own for a probe in a list.** `em probe train --probe memory,memory@lived,memory@varied` probes every creature on memory three ways and selects on the three scores by the same `--combine` rules. A name with no `@` has the start the command and the config give. The learning probe has one start. `side` and `side@lived` are the same thing. The reply names each probe's start under `starts`. In a row, `score` is the battery's score for the probes with the usual start and `score_by_start` has one entry for each other start. `@varied` takes its bound from `--varied-age` or the config, and 100 when neither gives one.
- **A population in a file.** `em probe score CONFIG.yaml --genomes FILE.bin --probe LIST` reads a population kept by `em probe train --save` with no run in between. Without `--genomes` it is the population a run of that config would start from. A population in a file has no world, so it is shown food type 0, in the side probe and in the life before the trials, as `em probe train` shows it. A run folder is read with the run's own good food, as its log has it.
- **Plasticity off, a lesion reading.** `--plasticity-off life` and `--plasticity-off trials` on `em probe score --probe`, with any start. `life` needs a life to switch it off in, so a start other than from birth, or the side probe in the list. A brain with no learning rates, reflex or recurrent, scores the same with either, to the bit. A plastic brain aged with plasticity off scores what its newborn scores, and with plasticity off in the trials it scores exactly zero on the probes that give a brain with no memory zero, since its weights are all the memory it has. The insect-style brain has a state as well, so there the reading tells the two apart. The reply has `plasticity_off`, and `plastic` says whether the brain has learning rates at all. It is on `em probe score` only and changes nothing a run writes.

## Training on several probes at once

`em probe train CONFIG.yaml --probe A,B,...` trains one population on every probe in the list. The list takes `learning`, `memory`, `reversal`, `detour`, `homing`, `detour2`, `homing2` and `side`, two or more, each once. A single name gives the reply of the training on that one probe, byte for byte.

A creature's score on a probe is what the training on that probe alone selects on, with the same term to break ties. Reversal is scored by learned-then-reversed unless `--fitness index` is given. `--probe-version` chooses the learning probe when `learning` is in the list. `--combine` says how the scores become one fitness.

| Rule | A creature is selected on |
| --- | --- |
| `--combine min`, the default | The smallest of its scores, each on its own scale. The mean of its scores breaks ties at a thousandth of its size, so the first gain on any probe is selected while the smallest is still zero |
| `--combine mean` | The mean of its scores, each on its own scale |
| `--combine rank` | The smallest of its ranks. On each probe the creatures of the generation are ranked from 0, the lowest score, to 1, the highest, and creatures with the same score share the middle of their places. The mean of its ranks breaks ties. No scale of a probe enters, so a probe with a low ceiling weighs as much as one with a high ceiling |

The reply names the list under `probes` and the rule under `combine`. Each row has these.

| Field | What it is |
| --- | --- |
| `fitness` | Best, mean and median over the creatures of what they were ranked on, without the terms that break ties |
| `smallest`, `average` | The same of the smallest and of the mean of a creature's scores, whatever the rule. Use these to lay runs by different rules side by side |
| `own` | One entry for each probe named, in the order named. The best, mean and median of the single creatures' scores on it, and `of_first`, the score of the creature ranked first |
| `score` | The battery's score of the whole population with the controls of each probe, as in the training on one probe. Empty for the probes not named |
| `learning` | The learning probe's score of the population, when `learning` is in the list |

`--save FILE` keeps the trained population, best first by the combined fitness. With `rank` the fitness of a row is a rank between 0 and 1 and says nothing about how good the population is, so read `smallest` and `own` there.

## More measures in the log

Each is off by default and left out of the frozen config. A config with one has a hash of its own, and the hash seeds a run, so it is the same world with other draws. None changes anything in the world or in a probe.

| Setting | Column | What it is |
| --- | --- | --- |
| `log.reversal_before_swap: true` | `reversal_before_swap_mean` | With the reversal probe. The preference for the good cue at the first test, before anything has changed. A population that reverses has this above zero. A reversal index with this below zero is a population that holds the first lesson the wrong way round |
| `log.hidden_bites: true` | `food_hidden_bites_share` | In a memory world. The bites taken while food was hidden over all bites of the generation or epoch, good and bad. With bites spread evenly over time it equals the share of ticks with food hidden |
| `log.nest_near_bites: true` | `nest_bitten_near_share` | In a homing world. The energy of the bites taken within the nest radius over the energy bitten. `nest_banked_share` less this is the energy brought home from outside. A creature that never leaves has the two equal |

Each setting is refused in a run it says nothing about.

## Recordings and Python

`em record RUN_DIR` lives one generation again from a checkpoint and writes it to `RUN_DIR/seed-NNN/recordings/gen-GGGGGG/`, or to `--out DIR`. The folder holds one `.npy` file for each array and a `layout.json` that names every axis and column. Time is the first axis and the creature the second.

| Array | Shape | What it is |
| --- | --- | --- |
| `obs` | ticks, creatures, senses | What each creature sensed. Names are in `obs_names` |
| `units` | ticks, creatures, units | Activity inside the brain. `groups` says where each group sits |
| `act` | ticks, creatures, 3 | Turn, thrust, bite |
| `energy`, `pos`, `heading`, `alive` | ticks, creatures | The body when it sensed |
| `bites` | ticks, creatures, 2 | Good and bad bites taken in that tick |
| `state0` | creatures, state | Every weight and parameter at birth. `matrices` says where each matrix sits |
| `weights` | snapshots, creatures, weights | The weights that change in life, at the ticks in `weight_ticks` |
| `food_pos`, `food_type`, `food_left` | ticks, food items | Where each food item is, its type, and its bites left |
| `pred_pos`, `pred_rest` | ticks, predators | Only with predators |
| `pred_obs`, `pred_act`, `pred_units` | ticks, predators, senses or 3 or units | Only for predators with brains. `layout.json` describes their brain under `predator_brain` |
| `pred_state0`, `pred_genomes` | predators, state or genes | The same |
| `pred_alive`, `pred_energy`, `pred_id`, `pred_birth_*` | ticks, predator slots, and births | Only where predators live in the world. The second axis is then a slot, as for the prey of an ecological run |
| `id`, `birth_*` | ticks, slots and births | Only for an ecological run, where the second axis is a slot and creatures are born during the epoch |

The life is the run's own generation. If the run logged it, the recording is checked against the log and `matches_log` is true. A lesioned life, and the population after the last generation, have no log to match.

From Python, with `python/` on the path or installed with `pip install -e python`.

```python
import evolving_minds as em

run = em.Run("runs/learning-small-0f850978b0a9")   # em run configs/learning-small.yaml, a plastic brain
rec = run.record(seed=2, checkpoint=100)          # calls em record, opens the arrays as memory maps
rec.group("hidden")                               # [ticks, creatures, 16]
rec.matrix("obs>hidden")                          # [creatures, to, from] at birth
rec.weights("hidden>act")                         # [snapshots, creatures, to, from]
cut = run.record(seed=2, checkpoint=100, lesion="plasticity")
em.Sweep("runs/demo.sweep.json").run(fixity=0.5, architecture="recurrent").series("foraging")
em.cli("fisher", "25/80", "33/80")                # any em command, reply as a Python value
```

`python/examples/bites_and_weights.py RUN_DIR` is a worked example. The package finds `em` through `EM_BIN`, the PATH, or `target/release/em` above the working folder. Its tests are `python -m pytest python/tests`.

## A brain of your own

The engine has six brains. Reflex, recurrent, plastic and insect-style are built into the engine. `grow` and `grow-plastic` are added through the same registry a brain of your own uses. `em bench --arch all` and `configs/learning-grid.sweep.yaml` use the first four.

`em_engine::brain::register(NAME, factory)` adds a brain without changing the engine, and `em_cli::run()` is the whole command line as a function. A program that calls the first and then the second is a full `em` with one more brain. `crates/cli/examples/own_brain.rs` is a complete example and `docs/ADDING-A-BRAIN.md` explains it.

```sh
cargo run --release --example own_brain -- run crates/cli/examples/own-brain.yaml --seeds 4 --json
```

The plain `em` and the app's New run screen refuse a config that names a brain they do not have. The app opens the runs such a program wrote like any others.

A brain can also be an existing brain with one part taken out. Build the parent through `brain::build`, let it develop, then change the developed state through its public layout, such as a matrix set to zero, the learning rates set to zero or a group's gain set to zero. `docs/ADDING-A-BRAIN.md` says what to check before trusting such a brain.

## Checking a build

`em selfcheck --against results/determinism/golden.json` runs small runs that cover every brain, both modes, predators, the compressed genome, genes that switch off, every probe and every later option, and compares every file they write with the reference in the repository. It fails with exit code 1 if any file differs. Run it after changing the engine, on a new machine, and on a release build. Passing it on another machine shows that a run there is the same run.

After a change to the simulation, do three things in this order. Run `em selfcheck --as sim-2 --against results/determinism/golden-sim-2.json`, which must still pass, because the change is off by default. Raise `ENGINE_VERSION` and `SIM`, and add a small case that turns the new option on to `CASES` in `crates/cli/src/selfcheck.rs`. Then write a new reference with `em selfcheck --out results/determinism/golden.json`. Never change the first ten cases or `golden-sim-2.json`. They are the proof that runs made with older simulation numbers still reproduce.

`.github/workflows/determinism.yml` runs both checks on x86_64 Linux, ARM Linux and an ARM Mac whenever the repository is pushed to GitHub. `scripts/release.sh` builds for other people's machines, runs the check, and packs `dist/evolving-minds-VERSION-linux-x86_64.tar.gz`.

## Run housekeeping

A run folder is never renamed, because its name carries the config hash. A display name, a note and a pin live in `label.json` inside it. Trashing moves the folder to `runs/.trash/` and can be undone. Only `em trash --empty yes` deletes, and no MCP tool does, so an agent cannot delete a run for good.

## Not possible yet

- From the plain CLI, background jobs are started and stopped with `systemd-run` and `systemctl --user stop em-run-NAME`. The MCP tools and the app do this for you. They start a job as a systemd user unit with an 8 GB memory limit, named `em-run-` with the name of the run folder and a tag of its whole path, so runs of the same name in two folders have two jobs. The reply of `start_run` and the others gives the name under `job`, and `stop_job` takes it. Where there is no systemd they start it as a plain child process, and `stop_job` cannot stop it.
- The Python package in `python/` reads runs and recordings and calls the CLI. It does not simulate, and there are no bindings into the engine itself.
- The app's screens have no automated tests. Check them by screenshot.
