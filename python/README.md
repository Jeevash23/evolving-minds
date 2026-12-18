# Evolving Minds from Python

This package reads what the engine wrote and calls the engine's command line. It does not simulate anything, so results are always the engine's own.

```sh
cargo build --release          # the engine, once
pip install -e python          # this package. Add [tables] for pandas tables of the logs
```

It needs `numpy`. It finds the `em` program through the `EM_BIN` environment variable, the PATH, or `target/release/em` in a folder above the one you are working in.

## One generation as arrays

```python
import evolving_minds as em

run = em.Run("runs/learning-small-0f850978b0a9")
run.checkpoints()                      # generations that can be recorded
rec = run.record(seed=2, checkpoint=100)
print(rec.describe())
```

The run is what `em run configs/learning-small.yaml` writes, a small population of plastic brains. Its folder name ends in the config's hash, which `em config configs/learning-small.yaml` prints.

`run.record` calls `em record`, which lives that generation again from its checkpoint and writes it as NumPy files. The life is the run's own. `rec.matches_log` is `True` when it equals what the run logged for that generation.

| Attribute | Shape | What it is |
| --- | --- | --- |
| `rec.obs` | ticks, creatures, senses | What each creature sensed. `rec.obs_names` names the senses, `rec.sense("taste")` picks one |
| `rec.units` | ticks, creatures, units | Activity inside the brain. `rec.group("hidden")` picks one group |
| `rec.act` | ticks, creatures, 3 | Turn, thrust, bite |
| `rec.energy`, `rec.pos`, `rec.heading` | ticks, creatures | The body when it sensed |
| `rec.alive` | ticks, creatures | True while the creature lives. Rows of a dead creature mean nothing |
| `rec.bites` | ticks, creatures, 2 | Good and bad bites taken in that tick |
| `rec.matrix(name)` | creatures, to, from | A weight matrix at birth. `rec.matrices` lists them |
| `rec.weights(name)` | snapshots, creatures, to, from | A matrix that changes in life, at the ticks in `rec.weight_ticks` |
| `rec.genomes`, `rec.state0` | creatures, genes or state | The genome, and the whole developed brain at birth |
| `rec.food_pos`, `rec.food_type`, `rec.food_left` | ticks, food items | Where each food item is, its type, and its bites left |
| `rec.pred_pos`, `rec.pred_rest` | ticks, predators | Only in a world with predators |
| `rec.pred_obs`, `rec.pred_act`, `rec.pred_units`, `rec.pred_state0`, `rec.pred_genomes` | as for the creatures | Only for predators with brains. `rec.layout["predator_brain"]` describes their brain |
| `rec.pred_alive`, `rec.pred_energy`, `rec.pred_id`, `rec.pred_births` | ticks, predator slots | Only where predators live in the world (`rec.predators_live`) |
| `rec.regions`, `rec.region_of(x)`, `rec.food_good` | ticks, food items | Food regions. `food_good` is the food type that pays where each item lies |
| `rec.diet`, `rec.diet_share(gene)` | creatures | With a heritable diet (`rec.has_diet`), the share of food type 0 each creature can digest |

Arrays are memory maps, so a recording opens at once and only what you use is read. A recording of 256 creatures for 1,600 ticks is about 115 MB.

An ecological run has no generations, so `record` gives one epoch. The second axis is then a slot, which is used again after a death.

```python
rec.id                                 # [ticks, slots] who is in each slot, -1 if empty
born = rec.births                      # tick, slot, id, parent, state and genome of every newborn
ticks, slot = rec.life(int(born["id"][0]))
rec.units[ticks, slot]                 # that creature's activity over its recorded life
```

A lesioned life is one more argument.

```python
cut = run.record(seed=2, checkpoint=100, lesion="plasticity")   # or the name of a group, such as "hidden"
```

## Runs, sweeps and everything else

```python
run.series("learning_index_mean")      # one logged measure, per seed and generation
run.series("diet_spread")              # also diet_mean, units_mean, predators_alive, where a run logs them
run.niches(seed=0, lives=4)            # in which worlds each creature can make a living, with diets and regions
run.openness(seed=0, window=10)        # lasting lines and the common ancestor, also for the predators
run.table(seed=0)                      # the whole log of a seed as a pandas table
run.home(seed=2)                       # the home test
sweep = em.Sweep("runs/demo.sweep.json")              # from em sweep configs/demo.sweep.yaml
sweep.run(fixity=0.5, architecture="recurrent")        # a cell by its settings
sweep.learners()                       # learners in every cell
em.cli("fisher", "25/80", "33/80")     # any em command, with its reply as a Python value
```

## An example

```sh
python python/examples/bites_and_weights.py runs/learning-small-0f850978b0a9 --seed 2 --checkpoint 100
```

It lives that generation again intact and with plasticity off, and prints four things from the arrays. They are how the share of good bites changes from the first half of life to the second, how far the weights that change in life move from birth, whether creatures that took more bad bites changed their weights more, and which units answer most to a bad bite.

## Reading a recording without this package

A recording is a folder of `.npy` files and a `layout.json`. `numpy.load` reads the arrays, and so does any language with an `.npy` reader. The layout names every array, its shape, the senses, the groups of units and where each weight matrix sits. A matrix is stored column by column, so the weights leaving one source unit sit together.

```python
import json, numpy as np
layout = json.load(open("recording/layout.json"))
units = np.load("recording/units.npy", mmap_mode="r")
```

## Tests

```sh
python -m pytest python/tests
```

They make small runs with the engine and check the package against them. One of them works every action of a reflex brain out again from the recorded senses and weights.
