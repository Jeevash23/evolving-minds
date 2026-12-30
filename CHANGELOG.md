# Changelog

## 0.1.1, 30 December 2026

The simulation is unchanged and writes the same bytes as 0.1.0. Runs made with 0.1.0 open and resume here, and the other way round.

**Read this if you used 0.1.0 with predators.** When predators evolve or live in the world, going back in time in the instrument showed another life than the one before. Numbers read off that screen should be read again. The logs were not affected.

**Command line.**
- `em` refuses an option the command does not have, and an option whose value is missing. Before, it ignored them and ran something else. `em learners --score` takes the probe versions 1 and 2 only.
- `em --version`.
- `em resume` refuses a run folder that was copied or renamed. Before, it wrote into the folder with the original name and said it was done.
- `em probe score --checkpoint` is honoured by the learning probe, with and without `--predators`. Before, it took the latest checkpoint whatever was asked for.
- `em report` and `em learners` name each seed whose log cannot be read, and list it under `seeds_unreadable`. Before, the seed was left out without a word.
- `em report --json` always answers in JSON. Before, some kinds of damage in a log ended the program with signal 6. The log has no checksums, so damage that only changes a number is still not seen.
- `em series` names a seed whose log cannot be read. `em run`, `em resume` and `em sweep` name it too, and do not count a finished seed as complete when its log cannot be read.
- A config is refused when a number in it is not finite, when a cost or a mutation size is below zero, when `probe.sample` is 0 with the learning probe on, or when its name cannot name a folder.
- `em mcp` and the app start background jobs where systemd is installed but has no user session, as an ordinary process, and say so.
- The name of a background job ends in a tag of the whole path of its run. Before, it was the name of the folder only, so with two runs of the same name in different folders Stop could stop the wrong one.
- `em record` holds every bite of an ecological run. Before, a creature that bit, died and was replaced within one tick lost that bite, about 1 in 5,000.

**App.**
- In an ecological run the instrument lists the last bite of a creature that is replaced in the same tick. Before, that bite was missing from its line.
- The family tree of an ecological run is built from births, deaths and parents. Before, the app read the log as if it had generations, and drew a wrong tree with a wrong common ancestor. The common ancestor and the counts are checked against `em openness`.
- The Lineage screen says so when a run was set to keep no full lineage. Before, it said that the file was still to come.
- Once a population has one common ancestor, its family tree is coloured by the branches that parted next. Before, it was all one colour. No lineage is coloured near red any more, because red marks what is chosen.
- Small grey text in the light theme is darker. It now has a contrast of at least 4.5 to 1 on every ground.
- With predators that evolve, or live in the world, going back in time in the instrument showed another life than the one before. A replay then said that it had diverged at tick 2. The brains of the predators are now taken back as well.
- The instrument opens any checkpoint and lives that generation again, so the final evolved population can be watched. The status line says that it is relived, and whether its survivors, bites and foraging are those in the log of the run. The generation after the last is in no log, and it says that too. Checkpoints are marked under the curves beside the replays, a click opens the nearest of either, and the Instrument button opens the latest. `em-view --run RUN --checkpoint GEN` does the same.
- The timeline of the instrument shows how food is chosen as a life goes on. A new lane has the share of good ones among everyone's bites, beside the share of the food there that is good, which is where a creature that takes whatever comes would be. The bites of the chosen creature are marked one by one. The share of everyone rises when creatures learn and also when bad choosers die, which the lane of the living and the single creature tell apart.
- Opening a replay or a checkpoint writes nothing beside the run. The log of interventions begins with the first one. Before, looking was enough to make the file.
- The Instrument button opens the run that is open. Before, it went on showing the last run looked at.
- On the grid of a sweep, `t` or the button "Over generations" draws the learning index or the foraging of every cell over the generations, as the median of its seeds and the band of their middle half, all on one scale. The mouse reads all cells at the same generation, with how many seeds that is of, and a cell that has not come so far gives no value.
- On the grid's measure of parts, a click on a cell lists its seeds with each part of the brain silenced, from the reply of `em converge`, whose generation it names. Seeds that need the same parts stand together, and the top line counts how many need each part. Before, a cell showed one percentage.
- On the grid a click on a dot opens the run at that seed.
- The grid shows foraging for runs that have no learning probe. Before, it said that they were not probed. A tile names the seeds whose log cannot be read.
- The curves of the Overview draw the lowest and the highest measured value in every column of pixels, so no peak is lost. Before, a long run was drawn from every n-th generation, and most values of a probe that is measured now and then were skipped. The readout names the generation a value was measured in.
- With more than eight seeds the Overview draws their median inside a band that holds the middle half of them, and a paler one that holds them all. A single seed is drawn when it is chosen or pointed at.
- The numbers of the value axis stand beside the curves, and counts are whole numbers. A click on the title of a plot shows it large. On a finished run the bars of the seed list show each seed's foraging.
- New run lists every config, in a list of its own that scrolls, with a search. The up and down keys choose a config, `w` watches it live and Enter starts it. The wheel moves the panel under the mouse.
- The list of runs says which folder it shows. Folders of more runs, such as studies, are listed with the number of runs in them and open with a click, and the path above the list leads back up. A link to a folder that is not there, such as one on a drive that is not plugged in, says so.
- The app shows what it has read as soon as it has it, and says what it is reading. Before, a finished run could say that it was starting. `em-view --sweep` refuses a name that is no sweep, and names those there are.
- Foraging says over which generations it is taken. The list of runs and the seeds of the Overview show the last generation, and the grid of a sweep the mean of the last five.
- The Overview names a seed whose log cannot be read.
- In an ecological world the instrument names the parent and the siblings of a creature. Before, it called every creature a founder.
- Food is drawn from the first tick of a life. Before, all of it grew in over the first eight ticks.
- Nothing is cut off at 1440 pixels. The explanation of a sweep measure and the result of a comparison have lines of their own, long tooltips wrap, and the `em converge` command the grid asks for can be copied with a button.
- The arrow keys move over the seeds of a run and the tiles of a sweep. Enter opens or chooses, and Space picks a tile for comparing. `?` shows its card in the instrument too.
- The tile for alike behaviour leads with how many seeds choose, and is bare when none do. Before, it led with the agreement, which is 100% when every seed fails. The line a seed has to pass is marked on the dots.
- The squares beside a sweep in the list of runs go in the order of its cells and are shaded from zero to the best cell, with the range beside them. Before, each strip was stretched from its own lowest cell to its highest.
- The sidebar folds below 1100 pixels, plots go in one column where two do not fit, and the tabs of the grid wrap.

## 0.1.0, 19 December 2026

The first public release. The engine writes simulation version `sim-18` and reads runs of every version from `sim-2` on.

**Engine.**
- A 2D world of point creatures with vision rays, smell and inside senses of energy, taste and damage, in which energy is the only currency and every tick balances.
- Six brains. Reflex, recurrent, plastic, insect-style, and `grow` and `grow-plastic`, whose number of units is inherited. More can be registered from outside the engine.
- Direct and compressed genomes, genes that switch off, and structural mutations that add, copy or remove units.
- Generational and ecological modes. Predators that are scripted, bred between generations or living in the world.
- World options for changing food, lying cues, heritable diets over up to four food types, food regions with barriers, hidden food, invisible walls, pockets of walls and nests.
- A battery of ability tests in a separate arena. Learning in two versions, memory, reversal, detour and homing in two versions, and a test of where food was. Starts from birth, after a short life, or at an age drawn afresh.
- Byte-identical results on any machine and any number of threads, and resume equality, checked by `em selfcheck` against reference files.
- A CPU backend, which is the reference, and a GPU backend on wgpu for large brains.

**Command line.**
- `em` runs, resumes, sweeps and benchmarks, and answers every command in JSON.
- Probing, training on probes and lesions. Learners per cell, the home test, open-endedness, convergence between replays, niches, recordings as NumPy arrays, and figures drawn from the logs.
- `em mcp` serves the commands to AI agents as MCP tools.

**App.**
- `em-view` lists runs, draws their curves, lays a sweep out on a grid, draws family trees, and opens any replay in an instrument with live lesions, dropped food and branching.
- A new look for the release. Paper and ink, one red mark for the thing under study, and fonts built into the binary, so the app looks the same everywhere.
- Every screen can be drawn to a PNG with no window.

**Python.** A package that reads runs, sweeps and recordings and calls the command line. It needs only NumPy.
