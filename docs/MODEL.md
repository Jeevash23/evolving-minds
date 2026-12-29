# The model

What Evolving Minds simulates, and how it measures what evolves. Read this to decide whether the engine fits a question you have. Commands and options are in `AGENTS.md`. The reasons behind the engine's design are in `docs/DESIGN.md`.

## What the engine asks

Which abilities come from the world a creature evolves in, and which depend on how its brain is built?

Creatures with different brain architectures evolve in a 2D world under pressures a config sets. Every run can be scored on the same fixed set of ability tests, the probes. A result is meant to count only if it holds across brain architectures, worlds and random seeds, so the engine makes it cheap to run the same grid on every brain and every seed.

The engine evolves learners as well as fixed behaviour. A genome can encode a learning rule, a wiring plan and a reward circuit, and the behaviour is then acquired during life. No reward is passed to a brain from outside. A brain that learns has to work out what was good from its own senses.

Intelligence has no agreed definition, so the engine never measures it. Every claim it supports is about one named ability with its own test, such as learning, memory, reversal, detour-taking or homing.

## The world

A world is a flat rectangle that wraps at the edges, 64 by 64 units by default. A torus has no walls or corners to exploit.

Food items are discs of radius 0.5. Each holds 4 bites. A used-up item waits 100 ticks and then regrows somewhere else, so total supply stays bounded and no creature can camp on one spot. Each item has a food type, two types by default and up to four, and the type is its cue. A creature sees the cue from a distance and learns what the food is worth only by biting it.

In any generation one food type is good and the others are bad. A bite of good food gives 2.5 energy and a bite of bad food costs 2.5. Which type is good, and how often that changes, is what the world settings control.

| Setting | What it changes |
| --- | --- |
| `world.fixity` | The chance that the good food stays the same from one generation to the next |
| `world.reliability` | The chance that the early part of a life (`world.early_fraction`, a quarter by default) has the same good food as the rest |
| `world.cue_reliability` | The share of food items that pay what their cue says. The rest pay the opposite, fixed for each item when it grows. Nothing changes inside a life |
| `world.switch_every` | The good food moves on to the next type every so many ticks |
| `world.change_between`, `world.change_within` | Change between lives and change within a life, as two settings that do not touch each other. They replace fixity and reliability |
| `world.bad_bite_energy_final`, `world.ramp_generations`, `world.ramp_start` | A bad bite that grows more costly over the generations, so foraging can evolve before discrimination is demanded |
| `world.regions` | Upright strips where different food types pay, so several ways to make a living exist side by side |
| `world.barrier_leak` | A barrier between regions that a move crosses only with this chance |

Fixity and reliability follow the model of Stephens (1991), in which learning pays when the world changes between generations but stays regular within a life. Cue reliability follows the cue reliability of Dunlap and Stephens (2009). `world.reliability` changes the good food inside a life and also what a newborn meets against what its parents last ate. The two change settings separate those two kinds of change.

## Bodies and senses

A creature is a point with a heading. It has no mass, size or collisions. Every creature has the same body, in the home world and in every probe arena, so a probe never fails because the body was unfamiliar.

The observation vector a brain receives each tick is laid out as below. With the defaults (7 rays, 2 food types, no social vision) it has 20 values.

| Part | Values | What each holds |
| --- | --- | --- |
| Vision | rays × food types | Each ray reports the nearest food disc it passes through, within the sense range of 6 units. The value is 1 at contact falling to 0 at the range, written in the slot of that food's type. The other types on that ray read 0, because the nearest food hides what is behind it |
| Smell | 2 | Left and right nostrils. Each sums a smooth kernel over food in range and ignores the cue, so the difference gives a gradient and only vision can tell good food from bad |
| Energy | 1 | Energy as a share of twice the starting energy, capped at 2 |
| Change in energy | 1 | The change since the last tick, in units of one good bite, clamped to plus or minus 2 |
| Taste | 1 | A good bite this tick |
| Damage | 1 | A bad bite, or a bump against a wall that cannot be seen |
| Others (with `body.social_vision`) | rays | Nearness of the nearest other creature on each ray |
| Predators (with `body.social_vision`) | rays | Nearness of the nearest predator on each ray |

The rays are spread evenly over a 120 degree field of view. `body.taste_decay` lets taste and damage fade over several ticks in place of one-tick pulses.

A brain writes three actions, each between -1 and 1. Turn rotates the heading by up to 0.5 radians. Thrust, clamped to 0 to 1, moves the creature forward by up to 0.5 units. Bite takes one bite of a food item in reach when it is above zero.

## Energy

Energy is the only currency. Food adds it. Living, moving and thinking spend it, and in ecological mode so does having a child. A creature with no energy dies.

| Flow | Default |
| --- | --- |
| Starting energy | 30 |
| Cost of living | 0.02 a tick |
| Cost of moving | 0.01 a tick at full thrust, in proportion to thrust |
| Brain cost | `brain.cost_per_neuron` for each unit in use and `brain.cost_per_synapse` for each non-zero weight, each tick. Zero by default |
| Good bite | +2.5 |
| Bad bite | -2.5 |

A synapse is in use when its weight, or for a plastic synapse its learning rate, is not zero. A unit is in use when a synapse in use reaches it, it reaches something through one, and its gain is not zero. A synapse that develops to exactly zero is not charged. So a brain cost can shrink a brain, through `brain.prune_below` and through the mutation that switches genes off (`genome.zero_rate`).

The books balance exactly. Energy is held in whole micro-units, and on every tick the energy gained equals the energy spent plus the change in energy stored, in the creatures and anywhere else the world holds it. This is checked as an equality, not within a tolerance.

## One tick

1. **Sense.** Every living creature's observation is built.
2. **Think.** Every brain is stepped in one batched call.
3. **Eat.** A creature that bites takes one bite of the food in reach that it sensed this tick. When two creatures bite the same item the lower slot eats first.
4. **Move.** Each creature turns and moves. Walls and barriers can hold a move.
5. **Settle.** Costs are charged and creatures with no energy die.
6. **Predators.** Predators hunt, where there are any.
7. **Regrow.** Used-up food whose wait is over grows again somewhere new.

In ecological mode births and deaths follow, after the tick.

## Two selection modes

**Generational mode.** Every creature lives one life of fixed length (`lifetime_ticks`) in a shared world. Creatures are then ranked by their energy at the end of life. Among the dead, a later death ranks higher, so there is a gradient before anyone survives. The top share (`selection.parent_fraction`, 0.2 by default) breeds. Each child has one parent, a copy of its genome with Gaussian noise (`genome.mutation_sigma`) added to every gene, and starts with the fixed starting energy. There is no crossover, so lineage is a tree. Elites, copied unchanged, are off by default. This mode is for controlled grids.

**Ecological mode.** There is no fitness function. A creature with at least `ecology.reproduce_at` energy has a child nearby and pays it `ecology.child_energy`, so reproduction moves energy and creates none. A creature dies when its energy runs out or when it reaches `ecology.max_age`, two lifetimes by default. The population is whatever the world can feed, up to the number of slots (`population`). When it falls below a floor (an eighth of the slots by default), newcomers with random genomes arrive, so a run cannot die out, and their energy is booked as arriving. The run is cut into epochs of `lifetime_ticks` ticks for logs and checkpoints, and `generations` counts epochs. This mode is for coevolution and for populations that split into several ways of life.

Both modes share the same world and the same tick. A seed never shares anything with another seed.

## Genomes

A genome is one flat vector of numbers for each creature. Its length is set by the brain and the encoding.

| Encoding or option | What it does |
| --- | --- |
| Direct (`genome.encoding: direct`) | One gene for each weight, bias or rule parameter of the brain |
| Compressed (`genome.encoding: compressed`) | A short genome of `genome.compressed_size` genes, 64 by default, expanded into the full genome by a fixed random linear map. The map is the same for every creature and every run, so it is part of the body plan. It wraps any brain but the two that grow |
| `genome.zero_rate` | The chance for each gene at each birth that it is switched off, to exactly zero, or back on. A gene that is off takes no noise. One that is switched on is drawn afresh as in generation 0. With a direct genome this lets a brain lose and regain synapses |
| `genome.diet` | One diet gene, or one for each food type with three or four, at the end of the genome. It sets the share of each food type a creature can digest. A bite then pays by the eater's diet, so what a food is worth depends on who eats it |
| `genome.structure_rate` | For a brain that can grow, the chance at each birth of switching a unit on, copying one or removing one |
| `genome.init_from` | Start generation 0 from a population saved by `em probe train --save` in place of random genomes |

## Brains

### The shared interface

The engine knows a brain only through one interface. `develop` turns each genome into a starting state, `step` reads the senses of the living creatures and writes their actions, and `layout` says what is where in a state row. Every array is flat, with one fixed-width row for each creature, so a whole population is stepped in one call, on CPU threads or on a graphics card.

```rust
pub trait Brain: Send + Sync {
    fn layout(&self) -> &Layout;
    fn develop(&self, genomes: &[f32], keys: &[Key], states: &mut [f32]);
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]);
}
```

No reward is passed in. The layout names the groups of units and the weight matrices. That is how brain cost counts synapses, how a unit is knocked out, how the app draws the wiring and how a recording names its arrays. Every brain uses the same activation, a rational approximation of tanh that stays in [-1, 1]. `docs/ADDING-A-BRAIN.md` shows how to add a brain without changing the engine.

### The six brains

| Brain | Where memory lives | What the genome gives | Role |
| --- | --- | --- | --- |
| `reflex` | Nowhere. One matrix from senses to actions | Weights | The control. It must score exactly zero on every probe built to give a brain with no memory zero |
| `recurrent` | In activity. One hidden layer that feeds itself | Weights | The standard baseline. A recurrent network can run a learning procedure in its activity (Wang et al. 2016) |
| `plastic` | In weights that a local Hebbian rule changes during life. Feedforward, so nothing is held in activity | A starting weight and its own rule coefficients A, B, C, D and a learning rate for each synapse | The direct route to learning in life (Najarro and Risi 2020). Weights are clipped to [-4, 4] |
| `insect` | In one plastic layer and a small recurrent state | Wiring statistics, the learning rule and the reward circuit | A brain with built-in parts, after the insect mushroom body and central complex |
| `grow` | As `recurrent` | As `recurrent`, plus a mask gene for each unit | A recurrent brain whose number of units is inherited and changed by structural mutations |
| `grow-plastic` | As `plastic` | As `plastic`, plus a mask gene for each unit | A plastic brain whose number of units is inherited |

`brain.max_hidden` sets the size, 32 units by default. The Hebbian rule of the plastic brain changes the weight from unit `pre` to unit `post` by `eta * (A * pre * post + B * pre + C * post + D)`.

**The insect-style brain.** Senses feed three parts in parallel. A reflex path from the senses, the state and the valence units to the actions is innate. A state module of `max_hidden / 4` recurrent units keeps a short trace of recent events. An association layer of `2 * max_hidden` units spreads the senses over many units of which few are active. The genome does not list that wiring. It gives how densely and how strongly each kind of sense connects, and `develop` draws the actual wiring from the creature's own key. The association layer feeds two valence units, and only those weights change in life. A small reward circuit reads the inside senses and gates when they change. The layout follows the mushroom body (Modi et al. 2020) and the central complex (Stone et al. 2017).

**Brains that grow.** `grow` and `grow-plastic` keep fixed-shape arrays of `max_hidden` units with a mask. A unit that does not exist has a gain of zero and every weight to and from it develops to zero, so brain cost follows the units that exist. A copied unit reads what the original reads and shares its output with it, so a copy changes nothing in the life it appears in and is then free to change.

### Hand-coded agents

Four agents implement the same interface and are used only to calibrate probes. `oracle` steers by what it sees and remembers which cue paid. `random` acts at random. `homer` adds up its own turns and steps to find its way back. `detourer` remembers which way round a barrier was open. They use the same body, senses and actions as every evolved brain.

## Worlds that ask for an ability

Some options make one ability pay in a creature's own life, so evolution can select for it directly.

| World | Option | What it asks for |
| --- | --- | --- |
| Memory | `world.food_shown_ticks` with `world.food_hidden_ticks` | All food is seen and smelt for a while, then hidden from both, in turns. Hidden food stays where it is and can still be bitten. A creature that remembers where food was can eat in the dark |
| Held memory | `world.held_ticks` in a memory world | No creature turns or moves at the start of each turn of food. The way a creature faces then cannot stand in for a memory of where the food was |
| Detour | `world.walls` | Walls that cannot be seen hold any move that would cross them. A bump is felt through the damage sense |
| Pockets | `world.pockets`, `world.pocket_hand` | Every food item sits in a pocket of walls with one open side. With `pocket_hand` the short way round is to the same hand for a whole generation, so it can be found in a life and not inherited |
| Homing | `world.nest_radius` | The energy of a bite becomes the creature's own only when it is back near where it started its life. Nothing marks that place |
| Laid-out nests | `world.nest_sites`, `world.nest_clear` | Nests shared by many creatures, with no food near them, so every bite is taken away from home |

A world can be passed for reasons the world cannot rule out. In the memory world a creature that turned towards food and keeps going reaches it with no memory. In the detour world a creature that turns away at a bump finds other food. So read the matching probe before reading a world's foraging as the ability.

## Predators

| Kind | Setting | What it is |
| --- | --- | --- |
| Scripted | `predators.count` | Each predator chases the nearest creature it can see and strikes when close. A strike succeeds with chance 1 / (1 + `confusion` × other creatures close to the target), so a group can confuse a predator, as in Olson et al. (2013) |
| Bred | `predators.evolved` | Predators get brains of the prey's architecture and the ones that catch most are bred between generations, so prey and predators evolve against each other |
| Living | `predators.living` | In ecological mode. A second population in the same world, with its own energy, starvation, age, births from what it catches, genome and brain, which can be another architecture than the prey's |

With `body.social_vision` prey see predators on rays of their own. Bred and living predators see prey on the rays where creatures see each other, so they need `body.social_vision`. The energy of living predators is in the same books as the prey's.

## The test battery

Probes are short tests run in an arena of their own. A probe reads genomes and writes scores. It has its own brain states and its own random keys, and nothing it does reaches the home world, so creatures cannot be selected to pass it. A run lists the probes it wants in `probes` and scores a sample of each generation on them (`probe.sample` creatures every `probe.every_generations` generations). The same probes can be run on any saved population with `em probe score`, and a brain can be trained on any of them directly with `em probe train`.

Three rules keep the probes honest.

1. **The same body.** A probe uses the body, senses and actions of the home world. The second learning probe's arena is a real world, so every energy rule is the home world's own by construction.
2. **Calibration.** Each probe has a hand-coded agent that should pass and a random agent that should sit at chance. `em probe calibrate` checks both.
3. **A control that cancels.** Where it can be done, a probe is scored against a mirror or a matched trial in which the same behaviour gives the opposite score. A brain with no memory then scores exactly zero, not zero within rounding, and calibration checks that every reflex brain does.

| Probe | What the creature meets | Score |
| --- | --- | --- |
| `learning`, version 2 (learning-v2) | Two cues left and right. The creature finds and bites food over four pairing rounds in which one cue pays, with a fresh body each round. Then a test with nothing paid out | The learning index, the chance of choosing a cue when it was good less the chance when it was bad. A brain with no memory scores exactly zero |
| `learning`, version 1 (learning-v1) | The creature is held still and fed food of one cue on a fixed schedule, then tested with both cues | The same index, from food delivered rather than found. Kept so that configs that say `probe: { version: 1 }` reproduce |
| `memory` | A food is shown to one side while the creature is held still, then hidden. After a delay of 4, 16 or 48 ticks it is released with nothing in view | Whether it goes to where the food was, against its mirror image |
| `reversal` | One cue is paired with good food and the other with bad, then the two swap, with four tests after the swap and the brain not reset | How far it prefers the new good cue, against the mirror schedule. Training selects on the smaller of this and the score before the swap, so a creature must learn the first lesson and then undo it |
| `detour` | Food in view straight ahead, behind a barrier that cannot be seen | The share of trials that reach the food, and the shortest way round over the distance travelled |
| `homing` | The creature goes out to one food and then a second, then has a fixed time to get back to where it started. Nothing marks the place | One minus the distance from the start at the end over the distance when the food vanished |
| `detour2` (detour-v2) | The two barriers of the detour probe, each four trials in a row with the brain not reset | +1 for coming to the barrier's line beyond the open end in a later trial and -1 for as far out on the other side. A brain with no memory scores exactly zero |
| `homing2` (homing-v2) | Out over three foods in eight ways, then 40 ticks to get back | The share of the way home covered, less the share the same moves cover towards the homes of the other trials. A brain with no memory scores exactly zero |
| `side` (side-v1) | Held still, a food shown to one side for 2 ticks and hidden, then 8 moves with nothing in view after a delay of 1, 3, 5 or 9 ticks | +1 after each move nearer where the food was than its mirror point, -1 when nearer the mirror. Summed with the mirror trial, so a brain with no memory scores exactly zero |

The first detour and homing probes have no exact zero. A brain with no memory can get round a barrier by reacting to the bump, and can be trained to come back towards its start along a fixed path. Their controls, such as the share that reach the food with no barrier and the share of trials in which the creature went out at all, can be logged beside them (`log.probe_controls`). The second versions were built to close those gaps.

Homing is tested as triangle completion, the classic test of path integration in ants and bees. The two legs turn the same way or opposite ways, so the straight way home is not the way the creature came, and a creature that only turns round and walks back misses. A brain that keeps count of its own turns and steps can find it.

### Where a trial starts

A brain whose memory is in weights that change in life is not the brain it was at birth. So a probe can start each trial from one of three states.

| Start | Setting | Brain at the start of each trial |
| --- | --- | --- |
| Newborn | The default | Freshly developed from the genome |
| Lived | `probe.lived` | As a short life in the arena left it, ten turns of food shown and hidden with nothing to eat. The side probe starts this way unless it has a varied age |
| Varied age | `probe.varied_age: N` | As such a life left it at an age drawn afresh, between 0 and N ticks, so an ability has to hold at any age to score |

A brain with no memory scores the same from every start, to the bit, so every exact zero holds. The learning probes always start from a newborn.

### The home test

A probe asks a question in an arena. The home test asks whether a population uses the cue in its own world. `em probe home` gives a saved population one more life in its run's world for each food type being the good one, intact and again with plasticity off. Its measure is the share of approaches in the second half of life that go to good food, in the worse of those worlds. A population chooses by cue when that share is above 0.6. A reflex brain cannot learn, yet some reflex populations pass a line of 0.5 by reacting to the taste of the last bite, so 0.6 was set from evolved reflex populations by a rule fixed in advance. The older line of 0.5 is still reported beside it.

## Measures

**Logged every generation or epoch.** Each seed's `generations.parquet` has one row for each generation or epoch, with the population, survivors, mean and largest energy, foraging (net energy from food for each creature), good and bad bites, good bites early and late in life, energy gained and spent, the share of neurons and synapses in use at birth, every probe score the run asked for, catches by predators and how clumped the survivors are. Options add their own columns, such as the diet, the number of units of a brain that grows or crossings between regions. A run that does not ask for an option has none of its columns.

In an ecological run the two bite columns count only the creatures that hold a slot at the end of the epoch, so the bites of those that died and were replaced are missing. Without a diet or a nest `foraging` is worked out from the same counts and is too low in the same way. Energy gained is complete, and `em record` holds every bite.

**Learners.** A seed counts as a learner when the mean of its logged learning index over the last tenth of its probed generations is above 0.1. `em learners` counts learners in every cell of a sweep.

**Lesions.** `em probe lesion` silences each group of units in turn and probes again, to find where an ability lives. `--plasticity-off` sets the learning rates to zero in the life before the trials or in the trials. A brain with no learning rates scores the same either way, to the bit.

**Kinds and lines.** `em niches` gives every living creature test lives in which one food type at a time is good. A creature makes a living in a world when it ends with at least its starting energy, so each creature has a kind, the food types it can live on. In an ecological run every creature can also be traced to its ancestor some epochs back, and the lines of descent laid beside the kinds.

**Open-endedness.** `em openness` reads a run's lineage, checkpoints and log. It counts the lineages that last a window of W steps and how evenly they share the population W steps later, as an effective number. It also gives how far back the most recent common ancestor was born, change and novelty between checkpoints from whole genomes, and the share of the brain in use. It keeps the persistence filter of the MODES toolbox (Dolson et al. 2019) and measures the rest on what a run saved. Every child that is not an elite has a genome never seen before, so the published genotype counts add little here. They are still reported, as `genotype_modes`.

**Convergence.** `em converge` treats the seeds of a sweep cell as replays of evolution in one world. It compares their final populations by behaviour in the home test, by the parts of the brain each needs, and by born wiring. Wiring is compared as the product of born weights along each path from senses to actions, which does not depend on the order or sign of hidden units.

## Fair comparisons between brains

A difference between two brains may come from size, tuning or evolvability and not from what the brain can do. These rules are not enforced by the engine. They are what a comparison should keep.

1. **Match the budget.** Give every brain the same energy, population, generations and lifetime, and report genome lengths and unit counts beside the result.
2. **Match the effort.** Give each architecture the same small tuning budget and say what it was.
3. **Separate "cannot evolve it" from "cannot do it".** Train each brain directly on each probe with `em probe train` as an upper bound. An ability that can be trained but does not evolve is a result about evolvability.
4. **Judge on the probes and the home test.** Survival in the home world alone says little about an ability.
5. **Take parts out one at a time.** Use lesions, plasticity off, or a brain registered as another brain with one part removed (`docs/ADDING-A-BRAIN.md`).

## What gets saved

| Output | One for each | Contents |
| --- | --- | --- |
| `config.yaml` | Run | The frozen config. Its hash names the run folder, `runs/<name>-<hash12>/` |
| `manifest.json` | Run | Name, config hash, engine version, seeds and generations |
| `generations.parquet` | Seed | One row per generation or epoch, as above |
| `lineage.parquet` | Seed | Every creature with its id, parent, generation, birth and death ticks, genome hash and final energy |
| `lineage.compact` | Seed | With `log.compact_lineage`, who descends from whom and nothing else, about a byte for each creature |
| `checkpoints/` | Every `log.checkpoint_every` generations | Every genome, enough to resume. An ecological checkpoint holds the whole world and every brain state |
| `replays/` | Every `log.replay_every` generations | The genomes a generation started from and one hash of the world for each tick. The app lives the generation again and checks every tick against the hashes |
| `progress.json` | Seed | Progress and wall-clock times. The only file that is not reproducible |
| `recordings/` | On request | `em record` lives one generation again and writes senses, brain activity, actions and weights as NumPy arrays |

On the cpu backend the same config, seed and simulation number give the same bytes in every file but `progress.json`, on any thread count and on any machine the selfcheck passes on. The GPU backend gives results close to these but not bit-identical.

## What is not built

- **Held-out worlds.** The battery runs in its own arenas. There is no set of held-out home worlds that every probe is repeated in.
- **Generations to an ability.** No command reports the first generation at which a population passes a probe. The per-generation scores to work it out are in the log.
- **Physics.** Creatures are points. There are no bodies, collisions or rigid-body dynamics.
- **Signals.** Creatures cannot send signals to each other.
- **A world creatures can change.** Creatures cannot build, move or mark anything. Only their bites change the world.

## Glossary

| Term | Meaning |
| --- | --- |
| Battery | The set of probes a run or a command scores |
| Brain architecture | The fixed design of a brain, which parts exist and how signals flow between them |
| Chooser | A population that chooses by cue in the home test |
| Config hash | The SHA-256 of the frozen config. It names the run and seeds every random draw |
| Cue | The food type a creature can see from a distance |
| Epoch | A stretch of `lifetime_ticks` ticks of an ecological run, used for logs and checkpoints |
| Exact zero | The score a brain with no memory gets on a probe scored against a control that cancels |
| Fixity | How often the good food stays the same from one generation to the next |
| Genome encoding | How a genome describes a brain, directly or compressed |
| Good food | The food type that gives energy in a generation, or in a region |
| Hebbian rule | A local learning rule. A connection changes according to the activity of the two units it joins |
| Home test | One more life in the run's own world, to see whether a population uses the cue there |
| Kind | The food types a creature can live on alone |
| Learner | A seed whose logged learning index ends above 0.1 |
| Lesion or knockout | Silencing a unit, a group of units or plasticity to see what changes |
| Line | Every creature that shares one ancestor alive a set number of epochs before |
| Plasticity | Change in connection weights during a creature's life |
| Probe | A short test of one ability, run in its own arena, with no effect on survival |
| Reliability | How well the early part of a life predicts the good food of the rest |
| Simulation number | The `sim-N` in the engine version. It changes when the arithmetic of a simulation does |
| Slot | A place in the population arrays. In generational mode slot i is creature i for the whole generation |

## Related work

These are the works parts of the engine follow most directly.

- Dolson, E. L., Vostinar, A. E., Wiser, M. J. and Ofria, C. (2019). The MODES toolbox: measurements of open-ended dynamics in evolving systems. *Artificial Life*, 25(1), 50–73.
- Dunlap, A. S. and Stephens, D. W. (2009). Components of change in the evolution of learning and unlearned preference. *Proceedings of the Royal Society B*, 276(1670), 3201–3208.
- Modi, M. N., Shuai, Y. and Turner, G. C. (2020). The *Drosophila* mushroom body: from architecture to algorithm in a learning circuit. *Annual Review of Neuroscience*, 43, 465–484.
- Najarro, E. and Risi, S. (2020). Meta-learning through Hebbian plasticity in random networks. *Advances in Neural Information Processing Systems*, 33.
- Olson, R. S., Hintze, A., Dyer, F. C., Knoester, D. B. and Adami, C. (2013). Predator confusion is sufficient to evolve swarming behaviour. *Journal of the Royal Society Interface*, 10(85), 20130305.
- Stephens, D. W. (1991). Change, regularity, and value in the evolution of animal learning. *Behavioral Ecology*, 2(1), 77–89.
- Stone, T., Webb, B., Adden, A., Weddig, N. B., Honkanen, A., Templin, R., Wcislo, W., Scimeca, L., Warrant, E. and Heinze, S. (2017). An anatomically constrained model for path integration in the bee brain. *Current Biology*, 27(20), 3069–3085.
- Voudouris, K., Alhas, I., Schellaert, W., Crosby, M., Holmes, J., Burden, J., Chaubey, N., Donnelly, N., Patel, M., Halina, M., Hernández-Orallo, J. and Cheke, L. G. (2023). The Animal-AI Environment: a virtual laboratory for comparative cognition and artificial intelligence research. arXiv:2312.11414.
- Wang, J. X., Kurth-Nelson, Z., Tirumala, D., Soyer, H., Leibo, J. Z., Munos, R., Blundell, C., Kumaran, D. and Botvinick, M. (2016). Learning to reinforcement learn. arXiv:1611.05763.
