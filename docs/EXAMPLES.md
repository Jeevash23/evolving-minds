# Things to try

Short experiments for someone who has just built the engine and wants to see what it is for. Each section asks one question, gives the commands, says how long they took and what to open afterwards.

**Times.** Every time below is wall-clock on four threads of a laptop processor (an Intel Core 5 210H), for every seed the config names unless the section says otherwise. A time marked estimated was worked out from a shorter run of the same config, not measured end to end. Your times will differ with your machine.

**Results.** Where a section says what came out, that is what the run timed for this page gave, with the number of seeds and generations it had. Nothing here has been repeated or tested for significance, so read it as what to expect to see, not as a finding.

**Commands.** They are written as `em` and `em-view`. After `cargo build --release` these are `target/release/em` and `target/release/em-view`, so put `target/release` on your PATH or write the full path. Run them from the project folder. Runs are written to `runs/`, in a folder named after the config and the first twelve characters of its hash, such as `runs/forage-small-1f12917cc988`. `em run` prints that name. Below it is written with a star, `runs/forage-small-*`, which the shell fills in while you have one run of that config. `--threads 4` matches the times here. Leave it out and the engine uses every core. Every command also takes `--json` and then prints one JSON document, which is the easiest way to read a result from a script.

`configs/README.md` lists every config with its cost.

## Foraging from random brains

Does selection alone turn random brains into foragers? Creatures start with random recurrent brains in a world with two food types, one good and one bad. The good one never changes. Each generation the creatures that gathered the most energy have the children.

```sh
em run configs/forage-small.yaml --threads 4
em report runs/forage-small-*
em series runs/forage-small-* --col foraging --last 5
em-view --run runs/forage-small-*
```

**Time.** 5 seconds for 20 seeds of 40 generations.

**What to look at.** `em report` gives foraging, the mean net energy a creature gets from food, over the first and the last five generations of every seed. In the run timed here all 20 seeds improved, from 5.1 to 11.9 on average. `em-view --run` opens the curves of every seed. Click a curve to open the nearest replay in the instrument and watch the creatures.

## Comparing brains on a grid

A sweep runs one config over a grid of settings, and each cell is an ordinary run. `demo.sweep.yaml` crosses reflex and recurrent brains with a world where the good food never changes and one where it changes between generations half the time.

```sh
em sweep configs/demo.sweep.yaml --threads 4
em report runs/demo.sweep.json
em-view --sweep demo
```

**Time.** 3 seconds for 4 cells of 4 seeds.

**What to look at.** `em report` gives one row per cell, each the median over seeds. `em-view --sweep demo` shows the grid. Keys 1 to 4 switch the tiles between learners, learning index, foraging and progress, and Compare tests two tiles against each other. In the run timed here both brains foraged at about 12 where the good food stayed. Where it changed, reflex brains foraged at 1.1 and recurrent ones at -0.2, and no seed counted as a learner.

To draw the same sweep for a write-up, save this as `demo-figures.yaml` in the project folder.

```yaml
out: figures/demo
figures:
  - { name: demo-foraging, kind: curves, sweep: runs/demo.sweep.json, column: foraging }
  - { name: demo-learners, kind: grid, sweep: runs/demo.sweep.json, measure: learners }
  - { name: demo-table, kind: table, sweep: runs/demo.sweep.json }
```

`em figures demo-figures.yaml` then writes each figure as an SVG with a CSV of exactly the numbers drawn, and the table as Markdown and CSV. The same logs always give the same bytes.

## Does learning evolve?

Learning should pay when what is good changes from one generation to the next, so an inborn preference goes stale, but early life still tells a creature what is good now. `learning-small.yaml` is that corner of the grid with plastic brains, whose weights change during a life.

```sh
em run configs/learning-small.yaml --threads 4
em learners runs/learning-small-*
em probe home runs/learning-small-* --seed 0
```

**Time.** 51 seconds for 8 seeds of 120 generations.

**What to look at.** `em learners` counts the seeds whose learning index, from the learning probe the run logged, ends above 0.1. `em probe home` lives one more life in the population's own world, with plasticity on and with it off, and gives a verdict, `chooses_by_cue_strict` and `learns_at_home`. In the run timed here none of the 8 seeds counted as a learner and seed 0 did not choose by cue at home. Treat this file as a place to start. More generations, a larger population or another brain are the obvious things to change.

The whole first experiment is one file. It crosses how often the good food stays the same, how well early life predicts later life, brain cost and all four original brains, 108 cells of 20 seeds of 500 generations.

```sh
em sweep configs/learning-grid.sweep.yaml --dry-run
em sweep configs/learning-grid.sweep.yaml --threads 4
em learners runs/learning-grid.sweep.json --home
```

**Time.** `--dry-run` lists the cells and the creature-steps without running anything. The full sweep is about 35 hours, estimated from five generations of each brain, with the plastic brain about four times slower than the recurrent one. One cell, `learning-grid-v1.yaml` with 20 seeds, is about 10 minutes, estimated. `change.sweep.yaml` asks the same question with change between lives and change inside a life as two separate settings, 9 cells of 40 seeds of 1,000 generations, about 6 hours, estimated.

## The ability battery

The engine scores populations on tests that are run in an arena of their own and do not touch survival. They are learning, memory, reversal, detour and homing, the second versions of detour and homing, and side, which asks where food was a few ticks ago. The newer ones, detour2, homing2 and side, are scored against a control so that a brain with no memory scores exactly zero.

```sh
em run configs/probes-v2.yaml --threads 4
em series runs/probes-v2-* --col detour2_index_mean
em series runs/probes-v2-* --col memory_index_mean --last 20
em probe score runs/probes-v2-* --seed 0 --probe memory,side
em probe calibrate configs/probes-v2.yaml
```

**Time.** 1 second for 2 seeds of 60 generations. `em probe score` takes well under a second. `em probe calibrate` takes 12 seconds.

**What to look at.** A run that lists a probe logs its score every few generations, so `em series` reads it like any other measure. `em probe score` runs probes on every creature of a saved checkpoint, whether or not the run listed them. `em probe calibrate` checks the battery itself, with a hand-coded agent that must score 1, random agents, and reflex brains that must score exactly zero where a brain with no memory should. It says `"pass": true` when every check holds. In the run timed here, in a world that asks for no memory, detour2 and homing2 stayed at exactly zero in both seeds and memory stayed close to zero.

## Training a brain directly on a probe

`em probe train` skips the world and selects creatures on their score on one probe, or on several at once. It shows what a brain can reach on a test when nothing else is asked of it.

```sh
em probe train configs/ability-train.yaml --probe memory --arch recurrent --generations 20
em probe train configs/ability-train.yaml --probe memory,reversal,detour2 --arch recurrent --generations 50
em probe train configs/ability-train.yaml --probe memory --arch recurrent --generations 20 --save runs/memory.bin
em probe score configs/ability-train.yaml --genomes runs/memory.bin --arch recurrent --probe memory,side
```

**Time.** 2 seconds for 20 generations on one probe, 8 seconds for 50 generations on three. The default of 200 generations on three probes is about 35 seconds, estimated.

**What to look at.** The reply has one row per generation with the best, mean and median score. With several probes a creature is selected on the smallest of its scores, and `--combine mean` or `--combine rank` change that. In the run timed here 20 generations on the memory probe took the population's mean memory index from about 0 to 0.81. The saved population then scored about zero on the side probe, so what it was trained for did not carry over to the other test.

## A memory world

In `memory-world.yaml` all food is seen and smelt for 20 ticks and hidden for 40, in turns. Hidden food stays where it was and can still be bitten. `memory-held-world.yaml` shows food for 2 ticks and hides it for 8, and holds every creature still while it is shown. `side-probe.yaml` is that held world scored on the side probe, which asks the same thing as the world.

```sh
em run configs/memory-world.yaml --threads 4
em report runs/memory-world-*
em series runs/memory-world-* --col memory_index_mean --last 30
em run configs/side-probe.yaml --threads 4
em series runs/side-probe-* --col side_delay_1_mean --last 30
em series runs/side-probe-* --col side_other_mean --last 30
```

**Time.** `memory-world.yaml` 53 seconds, `memory-held-world.yaml` 37 seconds and `side-probe.yaml` 30 seconds, each for 3 seeds of 300 generations.

**What to look at.** Foraging in such a world is not the same as memory, because a creature that turned towards food before it vanished reaches it by carrying on. Read the matching probe beside it. In the run timed here foraging in `memory-world.yaml` rose from 37 in the first five generations to 59 in the last five, while the memory index stayed at zero. In `side-probe.yaml` the side index at a delay of 1 tick was 0.42 over the last 30 generations (0.36 to 0.52 across the three seeds). Its control with the other food stayed near zero, and so did the memory probe.

## A detour world

In `detour-world.yaml` 64 walls that cannot be seen are laid out afresh every generation. A move into a wall is held and felt as a bump, while food behind it is still seen. In `pocket-world.yaml` every food item sits in a pocket of walls with one side open, and the pocket moves with the food when it grows back.

```sh
em run configs/detour-world.yaml --threads 4
em series runs/detour-world-* --col detour_success_mean --last 30
em series runs/detour-world-* --col detour_open_success_mean --last 30
em series runs/detour-world-* --col wall_bumps
em run configs/pocket-world.yaml --threads 4
em series runs/pocket-world-* --col detour2_index_mean
```

**Time.** `detour-world.yaml` 90 seconds and `pocket-world.yaml` 49 seconds, each for 3 seeds of 300 generations.

**What to look at.** The detour probe puts a barrier between a creature and food. Its control, `detour_open_success_mean`, is the same trial with no barrier, so success with the barrier over success without it says how much reach a population keeps. In the run timed here that was 0.23 against 0.41 over the last 30 generations. In `pocket-world.yaml` foraging rose from 4 to 26 while the detour2 index stayed at exactly zero in all three seeds.

## A homing world

In `homing-world.yaml` the energy of a bite is held and becomes the creature's own only when it is back within 3 units of where its life started. Nothing marks that place. `homing-clear-world.yaml` lays out four nests with no food near them, so every bite has to be carried home.

```sh
em run configs/homing-world.yaml --threads 4
em series runs/homing-world-* --col nest_banked_share --last 30
em series runs/homing-world-* --col homing_index_mean --last 30
em series runs/homing-world-* --col homing_outbound_mean --last 30
em run configs/homing-clear-world.yaml --threads 4
```

**Time.** `homing-world.yaml` 52 seconds and `homing-clear-world.yaml` 17 seconds, each for 3 seeds of 300 generations.

**What to look at.** `nest_banked_share` is the energy brought home over the energy bitten. In the run timed here it was 0.69 over the last 30 generations of `homing-world.yaml`. The homing probe's index stayed near zero, and its control `homing_outbound_mean` was 0.02. That is the share of trials in which a creature reached both foods and so had a way home to find, so in the probe they seldom got that far. In `homing-clear-world.yaml` foraging improved in 1 of the 3 seeds, so that world is hard at these settings.

## Predators

`predators.yaml` has six scripted predators that hunt creatures able to see each other. With `confusion` above 0 a strike is less likely to succeed when other creatures crowd the target. `predators.sweep.yaml` asks whether that makes swarming evolve, and `coevolve.sweep.yaml` gives the predators brains that are bred between generations. In `living-predators.yaml` predators live in an ecological world with energy, births, deaths and brains of their own.

```sh
em run configs/predators.yaml --threads 4
em series runs/predators-* --col neighbours
em sweep configs/predators.sweep.yaml --threads 4
em report runs/swarm.sweep.json
em sweep configs/coevolve.sweep.yaml --threads 4
em report runs/coevolve.sweep.json
em run configs/living-predators.yaml --threads 4
em series runs/living-predators-* --col predators_alive
em probe home runs/predators-* --seed 0 --predators
```

**Time.** `predators.yaml` 14 seconds for 6 seeds of 150 generations. The swarm sweep 39 seconds for 3 cells of 6 seeds. The coevolve sweep 26 seconds for 2 cells of 6 seeds. `living-predators.yaml` took 27 seconds for 4 of its 12 seeds, so about 80 seconds for all of them, estimated.

**What to look at.** `caught` and `neighbours`, the mean number of other creatures close by, are logged every generation. Note that the swarm sweep is named `swarm`, so its manifest is `runs/swarm.sweep.json`. In the run timed here the neighbours count was 1.47 with no predators, 0.76 with predators that cannot be confused and 0.84 with predators that can, so in 150 generations the count gave no sign of swarming. Bred predators caught about 69 creatures a generation against about 105 for scripted ones. In `living-predators.yaml` two of the four seeds ended with all 96 predator slots full and the prey held at their floor, while the other two kept about 50 predators beside 160 to 180 prey.

## An ecological world

In ecological mode there are no generations and no fitness function. A creature with enough energy has a child nearby, and one that runs out of energy or grows old dies. The population is whatever the world can feed. When it falls below an eighth of the slots, newcomers with random genomes are added. A "generation" in the logs is an epoch of 400 ticks.

```sh
em run configs/ecology-small.yaml --threads 4
em series runs/ecology-small-* --col population
em niches runs/ecology-small-* --seed 0
em openness runs/ecology-small-* --seed 0
```

**Time.** 4 seconds for 4 seeds of 150 epochs.

**What to look at.** In the run timed here the population fell from about 250 to between 32 and 45 by the third epoch, 32 being the floor, and climbed back to between 120 and 129 by the end. `em niches` gives every living creature test lives in worlds where each food type is the good one, and reports which it can live on. In seed 0, 93 per cent could live on food 0 alone and the rest on neither.

## Diets and regions, several ways of life

Can more than one way to make a living hold in one world? There are two routes in the engine. With `world.regions: 2` the good food differs between the two halves of the world. With `genome.diet: true` every creature carries a gene that sets how much of each food type it can digest, so what a food pays depends on who eats it.

```sh
em sweep configs/regions.sweep.yaml --threads 4
em niches runs/regions-regions_2-* --seed 0
em sweep configs/diet-world.sweep.yaml --threads 4
em niches runs/diet-world-barrier_leak_1.0-fixity_1.0-*
em sweep configs/diet.sweep.yaml --threads 4
em niches runs/diet-diet_true-bad_bite_energy_1.0-*
em series runs/diet-diet_true-bad_bite_energy_1.0-* --col diet_spread --last 50
em run configs/diet-three.yaml --threads 4
em niches runs/diet-three-* --lines 400
em sweep configs/barrier.sweep.yaml --threads 4
em series runs/barrier-barrier_leak_0.01-* --col region_crossings --last 100
```

**Time.** The regions sweep 28 seconds for 2 cells of 12 seeds. The diet sweep 79 seconds for 4 cells of 12 seeds. `diet-world.sweep.yaml` 139 seconds for 4 cells of 12 seeds. `diet-three.yaml` 103 seconds and `diet-four.yaml` 107 seconds, each for 12 seeds of 600 epochs. The barrier sweep 172 seconds for 5 cells of 12 seeds.

**What to look at.** `em niches` reports the kinds of creature present, `ways_present` and, with a diet, the spread of diets. `--lines W` traces every creature back W epochs and says whether each line of descent has a way of its own. `diet_spread` is 0.5 for two pure specialists in equal numbers and 0 for one diet.

- **Diets.** In the run timed here, with a diet and a wrong bite costing 1.0, 10 of the 12 seeds ended with specialists on both foods side by side and a diet spread near 0.49. With a wrong bite costing 2.5, 10 of 12 kept one diet. With three foods, every seed held two or three ways of life and 6 of 12 held all three. `--lines 400` found `each_line_its_own_way` true in every seed, so the main lines of descent lived on different foods. With four foods, 7 of 12 seeds held two or more ways of life and 1 held all four.
- **Regions.** With one region the population held between 120 and 136 creatures over the last 50 epochs, and every seed ended living on one food. With two regions it held between 71 and 88, and 9 of 12 seeds kept two or more ways of life. 6 of them had specialists on both foods side by side. In the others most creatures could live on either food. Eaten food grows back anywhere in this world, so each food drifts into the half where it does not pay, which is why two regions hold fewer creatures.
- **Barriers.** `barrier-base.yaml` has two regions with a wrong bite of 1.0, and food grows back in the half it was eaten in. Over the last 100 epochs creatures crossed between the halves 582 times an epoch with no barrier, 155 at a leak of 0.1, 41 at 0.01, 10 at 0.001 and never when closed. Specialists on both foods lived side by side in all 12 seeds with no barrier, with 76 to 87 per cent of them in the half where their food pays. With the barrier closed they did so in 11 of 12 seeds, every one in its own half.
- **Diet with a good food as well.** In `diet-world.sweep.yaml` a creature needs both the food that pays in its half and the gut for it. Every seed of every cell held more than 120 creatures. With the halves open and the good foods fixed, specialists on both foods lived side by side in 10 of 12 seeds. A barrier between the halves cut that to 6 of 12, good foods that swap between epochs half the time also cut it to 6 of 12, and the two together to 3 of 12. The seeds that lost one way of life ended on a single diet. With the barrier, 82 to 93 per cent of the specialists of a steady world lived in the half where their food pays, against 69 to 78 per cent with the halves open.

## Brains that grow

With `brain.architecture: grow` the number of hidden units is inherited. A creature of the first generation has 2, and at a birth a unit may be switched on, copied or removed. `grow.sweep.yaml` charges energy for each neuron and synapse at three levels. `grow-plastic.sweep.yaml` does the same with a plastic brain in a world where learning should pay and one where it should not.

```sh
em sweep configs/grow.sweep.yaml --threads 4
em series runs/grow-cost_0-* --col units_mean --last 30
em series runs/grow-cost_2-* --col units_mean --last 30
em openness runs/grow-cost_0-* --seed 0
```

**Time.** The grow sweep 59 seconds for 3 cells of 12 seeds of 300 generations. The grow-plastic sweep, 6 cells of 12 seeds of 1,000 generations, is about 80 minutes, estimated from its first 20 generations, and longer if the brains grow.

**What to look at.** `units_mean` is the mean number of hidden units, and `em openness` gives the same under `complexity`. In the run timed here, over the last 30 generations, brains with no cost had grown from 2 to 6.9 units on average (4.2 to 9.9 across seeds), at the low cost to 3.3 and at the high cost they shrank to 1.5. Foraging was about 27 in all three cells.

## Open-endedness

`em openness` reads a run's lineage, checkpoints and log and reports how many lines of descent last a window of W steps and how evenly they share the future, how far back the common ancestor of the population is, how much the population changes between checkpoints, and how much of the brain is in use.

```sh
em openness runs/ecology-small-* --seed 0 --window 15
em openness runs/compress.sweep.json --seeds 2
em openness runs/homing-clear-world-* --seed 0 --relive
em relive runs/memory-held-world-* --threads 4
```

**Time.** Under a second for a run that kept its lineage. `--relive` lived seed 0 of `homing-clear-world.yaml` again in 11 seconds. `em relive` stored the lineage of all three seeds of `memory-held-world.yaml` in 33 seconds.

**What to look at.** The reply defines every measure under `definitions`. A run that kept no lineage (`log.lineage: false`) can be read with `--relive`, which lives the seed again once, or with `em relive`, which does that for every seed of a run or sweep and stores the result, so later calls are fast. A run with `log.compact_lineage: true` keeps who descends from whom and nothing else, which is all `em openness` needs. In the app the Overview of a run draws the lasting lines and the depth of the common ancestor beside the logged curves.

## Use it for your own question

**A new config.** Copy the config closest to your question, give it a new `name`, which names its run folders, and change what you need. `em config` checks it and prints it with every default filled in, and its hash. Every option is off unless a config asks for it, so a small file says only what is different. `--stop-at GEN` runs part of an experiment and `em resume` carries it on, with the same bytes as a run that was never stopped.

```sh
cp configs/forage-small.yaml configs/mine.yaml      # then edit name: mine, and the rest
em config configs/mine.yaml
em run configs/mine.yaml --seeds 2 --stop-at 15
em status runs/mine-*
em resume runs/mine-*
```

**A sweep over two settings.** A sweep file names a base config, the number of seeds and the settings to vary. `axes` crosses every value with every other. `zip` moves several settings together, one cell for each position in the lists.

```yaml
name: mine
base: mine.yaml
seeds: 8
axes:
  world.fixity: [1.0, 0.75, 0.5]
  brain.architecture: [recurrent, plastic]
```

`em sweep configs/mine.sweep.yaml --dry-run` lists the cells and the creature-steps before you spend anything. `em report runs/mine.sweep.json`, `em learners runs/mine.sweep.json` and `em-view --sweep mine` then read it.

**A brain of your own.** `docs/ADDING-A-BRAIN.md` walks through `crates/cli/examples/own_brain.rs`, a leaky recurrent network added without changing the engine. The example program is the whole `em` command line with one more brain in it.

```sh
cargo run --release --example own_brain -- run crates/cli/examples/own-brain.yaml --seeds 4
```

Building the example took 11 seconds once the engine was built, and the run 1.4 seconds.

**From Python.** `em record` lives one generation again from a checkpoint and writes what every creature sensed, did and held in its brain, tick by tick, as NumPy arrays. The package in `python/` opens them.

```sh
pip install -e python
```

```python
import evolving_minds as em

run = em.Run("runs/learning-small-0f850978b0a9")
rec = run.record(seed=0, checkpoint=100)
rec.matches_log            # True when the life equals what the run logged
rec.obs.shape              # (600, 256, 20), ticks, creatures, senses
rec.units.shape            # (600, 256, 16), brain activity
em.cli("fisher", "25/80", "33/80")
```

Recording that generation took half a second and wrote 34 MB. `python/README.md` lists every array.
