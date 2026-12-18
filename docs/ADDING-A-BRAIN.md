# Adding a brain of your own

The engine knows a brain only through one small interface. A brain you write against it runs in every part of the system, in evolution, sweeps, the probes, lesions, recordings, the Python package and the app's brain view. You do not change the engine to add one.

A complete example is `crates/cli/examples/own_brain.rs`, a leaky recurrent network in about 150 lines. Run it with

```sh
cargo run --release --example own_brain -- run crates/cli/examples/own-brain.yaml --seeds 4
```

That program is the whole `em` command line with one more brain in it. Every command in `AGENTS.md` works.

## The interface

```rust
pub trait Brain: Send + Sync {
    fn layout(&self) -> &Layout;
    fn develop(&self, genomes: &[f32], keys: &[Key], states: &mut [f32]);
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]);
}
```

Everything is a flat array with one fixed-width row for each creature.

| Array | Row holds | Who writes it |
| --- | --- | --- |
| `genomes` | The genes of one creature, `layout.genome_len` numbers | Evolution |
| `states` | Everything the brain keeps, such as weights, parameters and activity. `layout.state_len` numbers | `develop` at birth, `step` during life |
| `obs` | What the creature senses this tick, `layout.obs` numbers | The world |
| `act` | Turn, thrust and bite, each between -1 and 1 | `step` |

`develop` turns each genome into a starting state. `step` reads the senses of the creatures listed in `live`, updates their states and writes their actions. No reward is passed in. A brain that learns has to work out what was good from its own senses, which include energy, its change, taste and damage.

## The layout

The layout says what is where in a state row. It is the only thing the rest of the system knows about your brain, and each part you declare buys something.

| You declare | You get |
| --- | --- |
| A group of units with where its activity sits | The app shows it, `em record` writes it, the Python package returns it by name |
| Where the group's gain sits (activity is multiplied by it) | Knockouts in the instrument, and `--lesion GROUP` |
| A weight matrix with its shape and the groups it joins | Brain cost counts its synapses, the app draws the wiring, `rec.matrix(name)` returns it |
| `plastic: true` on a matrix, or a per-synapse rate | Its weights are recorded through life, as `rec.weights(name)` |
| `rates`, where learning rates sit | The plasticity lesion, which the home test uses |

Group 0 is the senses and the last group is the action. A matrix is stored column by column, so the weights leaving one source unit sit together.

## Rules that keep runs exact

A run of this engine gives the same bytes on any machine. A brain keeps that promise by following four rules.

1. **Use the engine's maths, not the platform's.** `em_engine::detmath` has `squash`, `sin_cos` and `ln`. The standard library's `tanh`, `exp` and `sin` differ between machines.
2. **Take randomness only from the keys.** `develop` is given one key for each creature. `key.derive(n).f32()` is a number between 0 and 1 that is the same on every run. `step` has no randomness.
3. **Add sums in a fixed order.** Loop over inputs in index order. Do not hand a sum to threads.
4. **Keep a creature's row to itself.** `step` for creature i reads and writes row i only, so the engine can split a batch across threads or a graphics card.

Brain cost charges for synapses that are not exactly zero. If `develop` sets weights below `brain.prune_below` to zero, cost and the mutation that switches genes off can shrink your brain.

## A brain whose structure is inherited

Three more functions of the interface have defaults that do nothing, and most brains leave them alone. A brain whose structure is part of the genome, such as which units exist, overrides them.

```rust
fn seed_genome(&self, genome: &mut [f32]) {}
fn restructure(&self, cfg: &GenomeCfg, key: Key, parent: &[f32], child: &mut [f32]) {}
fn units(&self, state: &[f32]) -> Option<u32> { None }
```

| Function | When the engine calls it | What it is for |
| --- | --- | --- |
| `seed_genome` | On every random genome of generation 0, and on every newcomer | Set the genes that must not be random, such as which units a brain starts with |
| `restructure` | At every birth, after the child's genes have had their noise | Change the structure the child inherits. `key` is the birth's own, so the change is the same on every run. `cfg.structure_rate` is the config's rate, or `cfg.structure_on_rate`, `structure_copy_rate` and `structure_remove_rate` where each kind has its own. `brain::grow::kind(cfg, key)` draws which kind a birth carries from either |
| `units` | When a generation is logged | The number of units this brain has |

The `grow` brain in `crates/engine/src/brain/grow.rs` is the worked example. It is added through `register` like a brain from outside, it wraps the recurrent brain for its step, and it keeps a mask of units in fixed-shape arrays, so runs stay exact. A unit that does not exist has a gain of zero and every weight to and from it develops to zero, which is what makes brain cost follow the number of units.

`grow-plastic` in `crates/engine/src/brain/grow_plastic.rs` is a second example. It wraps the plastic brain in the same way and reads every offset it needs from that brain's own layout, so the plastic brain is not changed. A unit that does not exist there has no learning rates either, or the rule would bring its synapses back during life.

## Giving it a name

```rust
use em_engine::brain::{self, Brain};

fn main() {
    brain::register("leaky", Arc::new(|cfg, obs| Box::new(Leaky::new(obs, cfg.brain.max_hidden, cfg.brain.prune_below)) as Box<dyn Brain>)).unwrap();
    em_cli::run();
}
```

`register` adds the brain under a name before any config is read. `em_cli::run()` is then the command line. A config says `brain: { architecture: leaky }`. Your program needs `em-engine` and `em-cli` as dependencies, by path or from the repository.

The plain `em` program and the app's New run screen do not know your brain, so they refuse a config that names it. Start runs with your own program. The app opens the runs it wrote like any others.

## Checking it

`crates/cli/tests/own_brain.rs` holds the example to the standard of the built-in brains, and is a template for yours.

- Energy gained equals energy spent plus energy stored, on every tick.
- The same config and seed give identical bytes on one thread and on three.
- A run stopped and resumed matches one that was not.
- A recording equals the run's own log, and a silenced group is silent.

Then calibrate the probes in your world and see what your brain can be trained to do.

```sh
cargo run --release --example own_brain -- probe calibrate crates/cli/examples/own-brain.yaml
cargo run --release --example own_brain -- probe train crates/cli/examples/own-brain.yaml --arch leaky --generations 200
```

## What is not there yet

- A brain added this way runs on the CPU. The graphics-card step exists for the recurrent, plastic and insect-style brains only, and each has a hand-written shader.
- The fair-comparison rules in `docs/MODEL.md` are yours to keep. Give the brains you compare the same number of genes or the same number of units, and say which.

## A brain that is another brain with a part taken out

An ablation is a brain of its own. Build an existing brain through `brain::build`, let it develop a creature's brain as it always does, and then change the developed state through the public layout. A matrix can be set to zero, the learning rates can be set to zero, or a group's gain can be set to zero. Pass every other call on to the parent. The genome and its length stay the parent's, so the genes of the part that is gone are still inherited and mutated and nothing reads them.

The engine makes every brain through `develop`, at the start of a generation, at a birth in an ecological run, and for every probe trial and recording. So a part taken out there is out of every brain the engine makes. Check these before you trust such a brain.

- **Nothing in a step writes to what was taken out.** A matrix that the parent's learning rule changes in life comes back unless its learning rates are zero too.
- **Pruning cannot undo it.** `brain.prune_below` is applied when a brain develops and at no other time, so take the part out after the parent's `develop` has run.
- **The rest of the state is the parent's to the bit.** Develop your brain beside its parent from the same genomes and keys and compare the two rows outside the part. Then step both on noise for a while and check that the part, the learning rates and the gains are as they were made.
- **Brain cost changes.** A weight of zero is not a synapse in use and a unit with a gain of zero is not a neuron in use. With `brain.cost_per_neuron` or `brain.cost_per_synapse` above zero the ablated brain pays less, or more if it fills in wiring the parent left empty. Match the cost some other way if a comparison needs it.
- **The app and the lesion readings change a developed brain on purpose.** Restoring a unit in the instrument switches a silenced unit back on for that viewing, and `--plasticity-off life` gives a brain back the learning rates it developed with.
