//! One YAML file describes one experiment. It is parsed, checked, frozen and
//! hashed. The hash (with the seed) is the root of all randomness.

use crate::key::Key;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Bumped whenever a change to the engine would alter the results of an
/// existing config. Stored in every checkpoint and replay.
pub const ENGINE_VERSION: &str = "em-engine 0.1.0 sim-18";

/// The first part of `ENGINE_VERSION`. It names the engine whose files these
/// are and not the release, so a release that leaves the simulation alone
/// writes the same bytes and reads and resumes the runs of the one before.
const ENGINE: &str = "em-engine 0.1.0";

/// The simulation number in `ENGINE_VERSION`, and the oldest one whose runs
/// this build still gives byte for byte. Every option added since then is
/// off by default and left out of the frozen config, so a config written
/// for an older number means the same run here. `em selfcheck --as sim-2`
/// checks that against the reference of that number on every build.
pub const SIM: u32 = 18;
pub const OLDEST_SIM: u32 = 2;

static WRITE_AS: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

/// The version written into new files. It is `ENGINE_VERSION` unless
/// `write_as` set an older one for this process.
pub fn version() -> String {
    WRITE_AS.read().unwrap().clone().unwrap_or_else(|| ENGINE_VERSION.to_string())
}

/// Stamp new files with an older simulation number, such as "sim-2". Only
/// `em selfcheck --as` uses it, to show that this build still writes the
/// bytes of that number when no newer option is asked for.
pub fn write_as(sim: &str) -> Result<(), String> {
    let full = format!("{ENGINE} {sim}");
    if !reads(&full) {
        return Err(format!("cannot write as '{sim}'. This build reproduces sim-{OLDEST_SIM} to sim-{SIM}"));
    }
    *WRITE_AS.write().unwrap() = Some(full);
    Ok(())
}

/// The simulation number written into new files: `SIM`, or the older
/// number `write_as` set.
pub fn sim_now() -> u32 {
    version().rsplit("sim-").next().and_then(|n| n.parse().ok()).unwrap_or(SIM)
}

/// Whether a file stamped with this version can be read here: the same
/// engine, with a simulation number from `OLDEST_SIM` up to `SIM`.
pub fn reads(version: &str) -> bool {
    version.strip_prefix(ENGINE).and_then(|v| v.strip_prefix(" sim-")).and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| (OLDEST_SIM..=SIM).contains(&n))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub name: String,
    #[serde(default = "d_mode")]
    pub mode: String,
    #[serde(default = "d_seeds")]
    pub seeds: u32,
    #[serde(default)]
    pub world: WorldCfg,
    #[serde(default)]
    pub body: BodyCfg,
    #[serde(default)]
    pub energy: EnergyCfg,
    pub population: usize,
    pub lifetime_ticks: u32,
    pub generations: u32,
    pub brain: BrainCfg,
    #[serde(default)]
    pub genome: GenomeCfg,
    #[serde(default)]
    pub selection: SelectionCfg,
    /// Settings of ecological mode. Left out of the frozen form at their
    /// defaults, so configs written before the mode existed keep their hash.
    #[serde(default, skip_serializing_if = "is_default_ecology")]
    pub ecology: EcologyCfg,
    /// Predators. Left out of the frozen form when there are none.
    #[serde(default, skip_serializing_if = "no_predators")]
    pub predators: PredatorCfg,
    #[serde(default)]
    pub probes: Vec<String>,
    #[serde(default)]
    pub probe: ProbeCfg,
    #[serde(default)]
    pub log: LogCfg,
}

fn d_mode() -> String {
    "generational".into()
}
fn d_seeds() -> u32 {
    1
}

macro_rules! cfg_struct {
    ($name:ident { $($(#[$m:meta])* $f:ident : $t:ty = $d:expr),* $(,)? }) => {
        #[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
        #[serde(deny_unknown_fields, default)]
        pub struct $name { $($(#[$m])* pub $f: $t),* }
        impl Default for $name {
            fn default() -> Self { Self { $($f: $d),* } }
        }
    };
}

cfg_struct!(WorldCfg {
    /// Width and height. The world wraps at the edges.
    size: [f32; 2] = [64.0, 64.0],
    food_types: usize = 2,
    food_count: usize = 256,
    /// Bites a food item holds before it is used up.
    food_bites: u8 = 4,
    /// Energy gained per bite of the good type.
    bite_energy: f64 = 2.5,
    /// Energy lost per bite of a bad type.
    bad_bite_energy: f64 = 2.5,
    /// Ticks before a used-up item regrows somewhere else.
    regrow_ticks: u32 = 100,
    /// Chance the good food stays the same next generation.
    fixity: f64 = 1.0,
    /// Chance early experience matches later payoff.
    reliability: f64 = 1.0,
    /// Share of the lifetime that counts as early experience.
    early_fraction: f64 = 0.25,
    /// Change within a lifetime: every this many ticks the good food moves
    /// on to the next type. 0 means it never does. Left out of the frozen
    /// form when 0, so configs written before it existed keep their hash.
    #[serde(skip_serializing_if = "is_zero")]
    switch_every: u32 = 0,
    /// A world that gets harder: over the first `ramp_generations`
    /// generations the cost of a bad bite moves in a straight line from
    /// `bad_bite_energy` to `bad_bite_energy_final`. Off when
    /// `ramp_generations` is 0, and then left out of the frozen form.
    #[serde(skip_serializing_if = "is_zero_f64")]
    bad_bite_energy_final: f64 = 0.0,
    #[serde(skip_serializing_if = "is_zero")]
    ramp_generations: u32 = 0,
    /// A ramp that starts late. The cost of a bad bite stays at
    /// `bad_bite_energy` until this generation or epoch, moves to
    /// `bad_bite_energy_final` over the next `ramp_generations`, and holds
    /// there. With `ramp_generations: 1` the cost steps from one value to
    /// the other between two generations. Needs `ramp_generations` above
    /// 0. Left out of the frozen form at 0, where the ramp starts at once
    /// as it always did.
    #[serde(skip_serializing_if = "is_zero")]
    ramp_start: u32 = 0,
    /// Chance that a food item pays what its cue says. Below 1, some items
    /// that look good are bad and some that look bad are good, fixed for
    /// each item when it grows. Nothing changes inside a life. This is the
    /// cue reliability of Dunlap and Stephens (2009). Left out of the
    /// frozen form at 1.
    #[serde(skip_serializing_if = "is_one_f64")]
    cue_reliability: f64 = 1.0,
    /// Food regions. The world is cut into this many upright strips of
    /// equal width, and the good food type depends on the strip a food
    /// item lies in: the scheduled good type in the first strip, the next
    /// type in the second, and so on. With 2, cue 0 pays in one half of
    /// the world and cue 1 in the other, so two ways to make a living
    /// exist side by side. Left out of the frozen form at 1.
    #[serde(skip_serializing_if = "is_one_usize")]
    regions: usize = 1,
    /// Change between generations and change inside a life, as two
    /// settings that do not touch each other. `change_between` is the
    /// chance that the good food at the start of a life differs from the
    /// good food at the end of the life before. `change_within` is the
    /// chance that the good food changes inside a life, at the end of its
    /// early part (`early_fraction`). With either above 0 they replace
    /// `fixity` and `reliability`, which must then be left at 1.0. In an
    /// ecological run a generation is an epoch. Left out of the frozen
    /// form at 0.
    #[serde(skip_serializing_if = "is_zero_f64")]
    change_between: f64 = 0.0,
    #[serde(skip_serializing_if = "is_zero_f64")]
    change_within: f64 = 0.0,
    /// With `genome.diet`: the world's good food still counts. A bite of
    /// the food type that is good where and when it is taken pays by the
    /// eater's diet. A bite of any other type is a bad bite for every
    /// creature. So the world says where and when a type is food, and the
    /// diet says who can use it. With this on, a diet can be used with
    /// regions and with a good food that changes. Off, a diet means every
    /// food type is food everywhere, as it did before the setting existed.
    /// Left out of the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    good_with_diet: bool = false,
    /// With food regions (`regions` above 1): an eaten item regrows in the
    /// region it was eaten in, at a new place in that strip. Its type is
    /// fixed, as always. Without this an eaten item regrows anywhere in
    /// the world. Creatures eat a type where it pays and leave it where it
    /// does not, so every type then drains into the regions where it is
    /// bad and stands there uneaten. With this on, the number of items of
    /// each type in each region stays what it was when the food was first
    /// laid out. Works in both modes. Left out of the frozen form when
    /// false.
    #[serde(skip_serializing_if = "is_false")]
    regrow_in_region: bool = false,
    /// A barrier between food regions that leaks. A creature whose move
    /// would take it from one region into another crosses with this
    /// chance. Otherwise it is held: it keeps its place across the world,
    /// still moves along the barrier, and pays for the move it tried.
    /// Every boundary between two regions has the barrier, and so has the
    /// edge where the world wraps round, which is the boundary between
    /// the last region and the first. A child is born on its parent's
    /// side. So at 0 no creature and no line of descent ever changes
    /// region. The chance is drawn for every move that would cross, so a
    /// creature that keeps pushing gets a new draw each tick. Predators
    /// are not held. Needs `regions` above 1. Left out of the frozen form
    /// at 1, where there is no barrier.
    #[serde(skip_serializing_if = "is_one_f64")]
    barrier_leak: f64 = 1.0,
    /// A memory world. All food is seen and smelt for `food_shown_ticks`,
    /// then hidden from both for `food_hidden_ticks`, in turns, on the
    /// clock of the generation or epoch. Hidden food is where it was and
    /// can be bitten. Both are 0 by default, which is food that is always
    /// shown, and both are left out of the frozen form at 0.
    #[serde(skip_serializing_if = "is_zero")]
    food_shown_ticks: u32 = 0,
    #[serde(skip_serializing_if = "is_zero")]
    food_hidden_ticks: u32 = 0,
    /// A detour world. This many wall segments that cannot be seen are
    /// laid out afresh for every generation or epoch, each upright or
    /// level and `wall_length` long. A move that would cross one is held:
    /// the creature stays where it was, has still turned and paid for the
    /// move, and feels a bump through the damage sense. Senses are not
    /// blocked. Left out of the frozen form at 0.
    #[serde(skip_serializing_if = "is_zero_usize")]
    walls: usize = 0,
    #[serde(skip_serializing_if = "is_four_f32")]
    wall_length: f32 = 4.0,
    /// A homing world. The energy of a bite is held by the creature and
    /// joins its own only when it is within this distance of where it was
    /// born or started its life. Nothing marks that place. Held energy is
    /// lost with the creature, and at the end of a life in a run with
    /// generations. Left out of the frozen form at 0, where a bite pays
    /// at once.
    #[serde(skip_serializing_if = "is_zero_f32")]
    nest_radius: f32 = 0.0,
    /// In a memory world: no creature turns or moves for this many ticks
    /// from the start of every turn of shown and hidden food. With the
    /// value of `food_shown_ticks` creatures are held exactly while food
    /// is shown, as the memory probe holds them, and with more they are
    /// held on into the dark. A creature that is held can still bite. The
    /// way it faces can then no longer stand in for a memory. Left out of
    /// the frozen form at 0.
    #[serde(skip_serializing_if = "is_zero")]
    held_ticks: u32 = 0,
    /// A detour world of pockets. Every food item lies in the middle of
    /// a pocket of walls of its own, `wall_length` across, a square with
    /// one side open. An eaten item grows back somewhere else and its
    /// pocket goes with it, so no place is worth waiting at. The open
    /// side is drawn when the item grows, and afresh for every item at
    /// the start of an epoch. Left out of the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    pockets: bool = false,
    /// With `pockets`: each pocket is four walls set like the blades of a
    /// pinwheel, each the barrier of the detour probe. From any side the
    /// short way round is to the same hand, the left or the right, and
    /// the hand is drawn afresh for every generation or epoch. Left out
    /// of the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    pocket_hand: bool = false,
    /// In a homing world: this many nests are laid out for a generation
    /// or a run, and every creature has one of them as its home. In a run
    /// with generations it starts its life there. Left out of the frozen
    /// form at 0, where each creature's home is where it happens to start.
    #[serde(skip_serializing_if = "is_zero_usize")]
    nest_sites: usize = 0,
    /// With `nest_sites`: no food grows within this distance of a nest,
    /// so every bite is at least that far from home. Left out of the
    /// frozen form at 0.
    #[serde(skip_serializing_if = "is_zero_f32")]
    nest_clear: f32 = 0.0,
});
fn is_one_usize(v: &usize) -> bool {
    *v == 1
}
fn is_four_f32(v: &f32) -> bool {
    *v == 4.0
}
fn is_one_f64(v: &f64) -> bool {
    *v == 1.0
}
fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}
fn is_zero(v: &u32) -> bool {
    *v == 0
}

cfg_struct!(BodyCfg {
    rays: usize = 7,
    fov_deg: f64 = 120.0,
    /// Reach of both vision and smell.
    sense_range: f32 = 6.0,
    food_radius: f32 = 0.5,
    eat_radius: f32 = 0.6,
    /// Distance per tick at full thrust.
    max_speed: f32 = 0.5,
    /// Radians per tick at full turn.
    max_turn: f32 = 0.5,
    /// How long a taste lingers. 0 makes taste and damage one-tick pulses.
    /// With 0.9 each fades by a tenth per tick, like an aftertaste. Left
    /// out of the frozen form when 0, so older configs keep their hash.
    #[serde(skip_serializing_if = "is_zero_f32")]
    taste_decay: f32 = 0.0,
    /// Let creatures see each other and predators: two more values per
    /// vision ray. Left out of the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    social_vision: bool = false,
});
fn is_false(v: &bool) -> bool {
    !*v
}
fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

cfg_struct!(EnergyCfg {
    start: f64 = 30.0,
    basal_per_tick: f64 = 0.02,
    move_per_tick: f64 = 0.01,
});

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BrainCfg {
    pub architecture: String,
    #[serde(default = "d_hidden")]
    pub max_hidden: usize,
    #[serde(default)]
    pub cost_per_neuron: f64,
    #[serde(default)]
    pub cost_per_synapse: f64,
    /// Weights smaller than this develop to exactly zero. A zero synapse is
    /// not charged, which is how brain cost can shrink a brain.
    #[serde(default)]
    pub prune_below: f32,
    /// Where brains are stepped: "cpu" (the bit-exact reference) or "gpu".
    /// Left out of the frozen form when it is "cpu", so older configs keep
    /// their hash.
    #[serde(default = "d_backend", skip_serializing_if = "is_cpu")]
    pub backend: String,
    /// For a brain whose number of units is inherited (`grow`): how many
    /// units a creature of generation 0 has. 0 means a quarter of
    /// `max_hidden`, and at least one. Left out of the frozen form at 0.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub start_hidden: usize,
}
fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}
fn d_backend() -> String {
    "cpu".into()
}
fn is_cpu(b: &String) -> bool {
    b == "cpu"
}
fn d_hidden() -> usize {
    32
}

cfg_struct!(GenomeCfg {
    encoding: String = "direct".into(),
    mutation_sigma: f32 = 0.02,
    /// Standard deviation of the random genomes of generation 0.
    init_sigma: f32 = 0.5,
    /// Start generation 0 from the genomes in this file instead of random
    /// ones (written by `em probe train --save`). Slot i takes genome
    /// i modulo the number in the file. Left out of the frozen form when
    /// empty, so older configs keep their hash.
    #[serde(skip_serializing_if = "String::is_empty")]
    init_from: String = String::new(),
    /// Genes in a compressed genome. Used only when `encoding` is
    /// "compressed". Left out of the frozen form at its default of 64.
    #[serde(skip_serializing_if = "is_64")]
    compressed_size: usize = 64,
    /// Chance, for each gene at each birth, that the gene is switched off
    /// or back on. A gene that is off is exactly zero and takes no noise,
    /// so it stays off until it is switched on again, when it is drawn
    /// afresh as in generation 0. With a direct genome a weight that is
    /// off is a synapse the brain does not pay for, which is how brain
    /// cost can shrink a brain. Left out of the frozen form at 0, so older
    /// configs keep their hash, and at 0 no gene is ever touched.
    #[serde(skip_serializing_if = "is_zero_f32")]
    zero_rate: f32 = 0.0,
    /// A heritable diet. One more gene, the last of the genome, sets how
    /// much of each of the two food types a creature can digest. With
    /// three or four food types there is one gene for each type, the last
    /// genes of the genome (`brain::diet::shares`). The
    /// shares add up to one, so being good at one type costs the other. A
    /// bite of a type then gives `world.bite_energy` times the creature's
    /// share of it and costs `world.bad_bite_energy` times the rest, so
    /// what a food pays depends on who eats it and not on the world. The
    /// good food type has moved from the world into the genome, and two
    /// ways to make a living can exist in one place. Left out of the
    /// frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    diet: bool = false,
    /// For a brain whose number of units is inherited (`grow`): the chance,
    /// at each birth, of one structural mutation. It is then one of three
    /// with equal chance. A unit that does not exist is switched on with
    /// fresh weights, a unit that exists is copied into one that does not,
    /// or a unit that exists is removed. Left out of the frozen form at 0,
    /// where a brain keeps the units it started with.
    #[serde(skip_serializing_if = "is_zero_f32")]
    structure_rate: f32 = 0.0,
    /// The same three structural mutations with a chance each, in place of
    /// `structure_rate`. At each birth a brain that can grow has this
    /// chance of switching on a unit that does not exist, with fresh
    /// weights. A birth carries at most one structural mutation, so the
    /// three chances must not add up to more than 1. Left out of the
    /// frozen form at 0.
    #[serde(skip_serializing_if = "is_zero_f32")]
    structure_on_rate: f32 = 0.0,
    /// The chance, at each birth, of copying a unit that exists into one
    /// that does not. Left out of the frozen form at 0.
    #[serde(skip_serializing_if = "is_zero_f32")]
    structure_copy_rate: f32 = 0.0,
    /// The chance, at each birth, of removing a unit that exists. Left out
    /// of the frozen form at 0.
    #[serde(skip_serializing_if = "is_zero_f32")]
    structure_remove_rate: f32 = 0.0,
});
impl GenomeCfg {
    /// Whether the three structural mutations have a rate each.
    pub fn separate_structure(&self) -> bool {
        self.structure_on_rate > 0.0 || self.structure_copy_rate > 0.0 || self.structure_remove_rate > 0.0
    }
}
fn is_64(v: &usize) -> bool {
    *v == 64
}

cfg_struct!(SelectionCfg {
    /// Share of the population that breeds.
    parent_fraction: f64 = 0.2,
    /// Best creatures copied unchanged into the next generation.
    elites: usize = 0,
});

cfg_struct!(EcologyCfg {
    /// A creature with at least this much energy has a child.
    reproduce_at: f64 = 60.0,
    /// Energy the child starts with. The parent pays exactly this.
    child_energy: f64 = 30.0,
    /// A creature dies of age after this many ticks. 0 means two lifetimes.
    max_age: u32 = 0,
    /// If fewer creatures than this are alive, newcomers with random
    /// genomes arrive to make up the number. 0 means an eighth of the slots.
    min_population: usize = 0,
});
fn is_default_ecology(e: &EcologyCfg) -> bool {
    *e == EcologyCfg::default()
}

cfg_struct!(PredatorLifeCfg {
    /// Slots for predators: the most that can be alive at once. 0 means
    /// four times `predators.count`, which is how many there are at first.
    slots: usize = 0,
    /// The brain of a predator. An empty name means the architecture of
    /// the prey, and 0 hidden units means as many as the prey have.
    architecture: String = String::new(),
    max_hidden: usize = 0,
    /// Energy of a predator of the first epoch, and of a newcomer.
    start_energy: f64 = 30.0,
    /// Energy a predator gains from a catch. It is the same for every
    /// catch. What the prey held leaves the world, as it always did.
    catch_energy: f64 = 20.0,
    /// What living and moving cost a predator on every tick.
    basal_per_tick: f64 = 0.05,
    move_per_tick: f64 = 0.01,
    /// A predator with at least this much energy has a child, which starts
    /// with `child_energy`. The parent pays exactly that.
    reproduce_at: f64 = 60.0,
    child_energy: f64 = 30.0,
    /// A predator dies of age after this many ticks. 0 means the rule the
    /// prey have, `ecology.max_age`.
    max_age: u32 = 0,
    /// If fewer predators than this are alive, newcomers with random
    /// genomes arrive to make up the number, so a run cannot lose its
    /// predators for good. 0 means a quarter of `predators.count`, and at
    /// least one.
    min_alive: usize = 0,
});

cfg_struct!(PredatorCfg {
    /// How many predators hunt in the world. They are scripted, not evolved:
    /// each chases the nearest creature it can see and strikes when close.
    count: usize = 0,
    speed: f32 = 0.6,
    range: f32 = 8.0,
    /// How easily a group confuses a predator. A strike succeeds with
    /// chance 1 / (1 + confusion x other creatures close to the target).
    /// 0 means a predator is never confused.
    confusion: f64 = 0.0,
    /// Ticks a predator rests after a kill, and after a miss.
    rest_after_kill: u32 = 20,
    rest_after_miss: u32 = 4,
    /// Give predators brains of their own, of the same architecture as the
    /// prey, and breed the ones that catch most. Prey and predators then
    /// evolve against each other. Needs body.social_vision.
    #[serde(skip_serializing_if = "is_false")]
    evolved: bool = false,
    /// Predators that live in the world, in ecological mode. Each has
    /// energy of its own, which a catch adds to and living takes from. It
    /// starves at zero, dies of age, and has a child when it has gathered
    /// enough. Each has a genome of its own, mutated at birth, and a brain
    /// whose architecture can differ from the prey's. Nobody ranks or
    /// breeds them. `living: {}` turns it on with every default. It needs
    /// `mode: ecological` and `body.social_vision`. Left out of the frozen
    /// form when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    living: Option<PredatorLifeCfg> = None,
});
fn no_predators(p: &PredatorCfg) -> bool {
    p.count == 0
}

cfg_struct!(ProbeCfg {
    /// A lived start for memory, reversal, detour, homing and the second
    /// detour and homing probes. Before its trials a creature lives the
    /// short life the side probe gives it, ten turns of shown and hidden
    /// food in the arena with nothing to eat, and every place where one of
    /// these probes would start from a newborn brain it starts from the
    /// brain as that life left it. A brain whose memory is in weights that
    /// change in life is then not read as a newborn. A brain with no
    /// memory scores what it scores without it. The side probe always has
    /// this life and the learning probes never do. Left out of the frozen
    /// form when false.
    #[serde(skip_serializing_if = "is_false")]
    lived: bool = false,
    /// A start of varied age for every probe of the battery, the side
    /// probe included. Above zero, a creature lives a life in the arena
    /// before its trials and each trial, or each set of trials that are
    /// scored against one another, starts from its brain as it was at an
    /// age drawn afresh between zero, a newborn, and this many ticks. So
    /// an ability has to hold at every age to score, and no one history
    /// can be fitted. A brain with no memory scores what it scores
    /// without it. Not together with `lived`. Left out of the frozen form
    /// at zero.
    #[serde(skip_serializing_if = "is_zero")]
    varied_age: u32 = 0,
    /// Creatures probed each time. The last `sample` slots are used.
    sample: usize = 128,
    /// Run the probes every this many generations.
    every_generations: u32 = 1,
    /// Which learning probe to run: 1 is learning-v1, where food is
    /// delivered to a creature held still, and 2 is learning-v2, where the
    /// creature finds and bites the food itself. Left out of the frozen form
    /// at 1, so configs written before version 2 keep their hash. A missing
    /// value means 1 in a run folder, but a new run gets 2 (`load_new`).
    #[serde(skip_serializing_if = "is_one_u32")]
    version: u32 = 1,
});
fn is_one_u32(v: &u32) -> bool {
    *v == 1
}

cfg_struct!(LogCfg {
    every_generations: u32 = 1,
    checkpoint_every: u32 = 25,
    /// 0 turns replays off.
    replay_every: u32 = 50,
    lineage: bool = true,
    /// Keep a compact lineage, `lineage.compact` in each seed folder: who
    /// descends from whom and nothing else. It holds one byte for each
    /// creature of a run with generations (its parent's slot), and a few
    /// bytes for each birth and each death of an ecological run.
    /// That is all `em openness` needs, so a large sweep can turn
    /// `lineage` off and this on. Left out of the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    compact_lineage: bool = false,
    /// With food regions: log `region_crossings` and `region_held` for
    /// every generation or epoch, the moves that took a creature into
    /// another region and the moves the barrier held back. A run with
    /// `world.barrier_leak` below 1 logs both without being asked. This
    /// setting is for a run without a barrier, so that a sweep over the
    /// leak has the crossings of its open cell too. It changes nothing in
    /// the world. Left out of the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    region_crossings: bool = false,
    /// With the detour or the homing probe: log the controls the battery
    /// works out beside each score. For detour they are
    /// `detour_open_success_mean`, the share of creatures that reach the
    /// food with no barrier, and `detour_efficiency_mean`, the shortest
    /// way round over the distance travelled, over the trials that reached
    /// the food. For homing they are `homing_success_mean`, the share of
    /// trials that end back at the start, and `homing_outbound_mean`, the
    /// share of trials in which the creature reached both foods and so
    /// had a way home to find. It changes nothing in the world or in any
    /// probe. Left out of the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    probe_controls: bool = false,
    /// With the reversal probe: log `reversal_before_swap_mean`, the
    /// preference for the good cue at the first test, before anything has
    /// changed. A population that reverses has learned the first lesson,
    /// so this is above zero. A population that holds the first lesson
    /// the wrong way round passes the reversal index with this below
    /// zero. It changes nothing in the world or in any probe. Left out of
    /// the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    reversal_before_swap: bool = false,
    /// In a memory world (`world.food_hidden_ticks`): log
    /// `food_hidden_bites_share`, the bites taken while food was hidden
    /// over all bites of the generation or epoch. It changes nothing in
    /// the world. Left out of the frozen form when false.
    #[serde(skip_serializing_if = "is_false")]
    hidden_bites: bool = false,
    /// In a homing world (`world.nest_radius`): log
    /// `nest_bitten_near_share`, the energy of the bites taken within the
    /// nest radius over the energy bitten in the generation or epoch. It
    /// changes nothing in the world. Left out of the frozen form when
    /// false.
    #[serde(skip_serializing_if = "is_false")]
    nest_near_bites: bool = false,
});

pub const ARCHITECTURES: [&str; 4] = ["reflex", "recurrent", "plastic", "insect"];
pub const GPU_ARCHITECTURES: [&str; 3] = ["recurrent", "plastic", "insect"];
pub const CALIBRATION_AGENTS: [&str; 4] = ["oracle", "random", "homer", "detourer"];
/// `detour2` and `homing2` are detour-v2 and homing-v2. They are probes of
/// their own beside the first versions, so a run can list both, and no
/// config that lists `detour` or `homing` changes.
/// The probes `probe.lived` gives a lived start to.
pub const LIVED_PROBES: [&str; 6] = ["memory", "reversal", "detour", "homing", "detour2", "homing2"];
/// `side` is side-v1, where the food was over a few ticks.
pub const PROBES: [&str; 8] = ["learning", "memory", "reversal", "detour", "homing", "detour2", "homing2", "side"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigHash(pub [u8; 32]);

impl ConfigHash {
    pub fn hex(&self) -> String {
        self.0.iter().map(|b| format!("{b:02x}")).collect()
    }
    pub fn short(&self) -> String {
        self.hex()[..12].to_string()
    }
    pub fn key(&self) -> Key {
        Key(u64::from_le_bytes(self.0[..8].try_into().unwrap()))
    }
}

impl Config {
    pub fn from_yaml(text: &str) -> Result<Config, String> {
        let c: Config = serde_yaml::from_str(text).map_err(|e| format!("config: {e}"))?;
        c.validate()?;
        Ok(c)
    }

    pub fn load(path: &std::path::Path) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_yaml(&text)
    }

    /// A config for a new run. Same as `from_yaml`, except that a config
    /// which runs the learning probe and does not say which version gets
    /// learning-v2. `from_yaml` and `load` keep the old meaning (version 1),
    /// because that is what a frozen config.yaml in an old run folder means.
    pub fn from_yaml_new(text: &str) -> Result<Config, String> {
        let mut v: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| format!("config: {e}"))?;
        Self::new_run_defaults(&mut v);
        let c: Config = serde_yaml::from_value(v).map_err(|e| format!("config: {e}"))?;
        c.validate()?;
        Ok(c)
    }

    /// `from_yaml_new` for a file.
    pub fn load_new(path: &std::path::Path) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_yaml_new(&text)
    }

    /// Defaults that apply to new runs only, set on the raw YAML before it
    /// is read. Today there is one: the learning probe is version 2 unless
    /// the file says `probe: { version: 1 }`.
    pub fn new_run_defaults(v: &mut serde_yaml::Value) {
        use serde_yaml::Value as V;
        let Some(root) = v.as_mapping_mut() else { return };
        let learning = root.get(V::from("probes")).and_then(V::as_sequence).is_some_and(|p| p.iter().any(|x| x.as_str() == Some("learning")));
        if !learning {
            return;
        }
        let probe = root.entry(V::from("probe")).or_insert_with(|| V::Mapping(Default::default()));
        if probe.is_null() {
            *probe = V::Mapping(Default::default());
        }
        if let Some(m) = probe.as_mapping_mut() {
            m.entry(V::from("version")).or_insert(V::from(2u32));
        }
    }

    /// The frozen form. Field order is fixed by the struct, so the same
    /// settings always give the same bytes, whatever the YAML looked like.
    pub fn canonical(&self) -> String {
        serde_json::to_string(self).expect("config serialises")
    }

    pub fn to_yaml(&self) -> String {
        serde_yaml::to_string(self).expect("config serialises")
    }

    pub fn hash(&self) -> ConfigHash {
        let mut h = Sha256::new();
        h.update(self.canonical().as_bytes());
        ConfigHash(h.finalize().into())
    }

    /// Root key of one run: config hash, then seed.
    pub fn root_key(&self, seed: u32) -> Key {
        self.hash().key().derive(crate::key::tag::SEED).derive(seed as u64)
    }

    pub fn validate(&self) -> Result<(), String> {
        let e = |m: String| Err(format!("config: {m}"));
        self.numbers()?;
        if self.name.trim().is_empty() || self.name.contains(['/', '\\']) || self.name.contains("..") {
            return e(format!("name '{}' cannot name a folder. Give a name that is not empty and holds no slash and no two dots in a row", self.name));
        }
        if self.probe.sample == 0 && self.wants_probe("learning") {
            return e("probe.sample must be at least 1 with learning in probes. It is how many creatures are probed".into());
        }
        if self.mode != "generational" && self.mode != "ecological" {
            return e(format!("unknown mode '{}' (generational or ecological)", self.mode));
        }
        if self.predators.evolved && (!self.body.social_vision || self.predators.count == 0 || self.brain.backend == "gpu") {
            return e("predators.evolved needs predators.count above 0, body.social_vision true and the cpu backend".into());
        }
        if let Some(l) = &self.predators.living {
            if !self.ecological() || !self.body.social_vision || self.predators.count == 0 {
                return e("predators.living needs mode ecological, predators.count above 0 and body.social_vision true".into());
            }
            if l.child_energy > l.reproduce_at || l.child_energy <= 0.0 || l.start_energy <= 0.0 {
                return e("predators.living: child_energy must be above 0 and not above reproduce_at, and start_energy above 0".into());
            }
            if l.slots != 0 && l.slots < self.predators.count {
                return e("predators.living.slots must be at least predators.count".into());
            }
            let a = l.architecture.as_str();
            if !a.is_empty() && !ARCHITECTURES.contains(&a) && !crate::brain::registered().iter().any(|n| n == a) {
                return e(format!("unknown predators.living.architecture '{a}'"));
            }
            if l.max_hidden > 128 {
                return e("predators.living.max_hidden must be at most 128".into());
            }
        }
        if self.ecological() && self.brain.backend == "gpu" {
            return e("ecological mode runs on the cpu backend only".into());
        }
        if self.ecological() && self.ecology.child_energy > self.ecology.reproduce_at {
            return e("ecology.child_energy must not exceed ecology.reproduce_at".into());
        }
        if self.genome.encoding != "direct" && self.genome.encoding != "compressed" {
            return e(format!("unknown genome.encoding '{}' (direct or compressed)", self.genome.encoding));
        }
        if !(0.0..=1.0).contains(&self.genome.zero_rate) {
            return e("genome.zero_rate must be from 0 to 1".into());
        }
        if !(0.0..=1.0).contains(&self.genome.structure_rate) {
            return e("genome.structure_rate must be from 0 to 1".into());
        }
        let grows = crate::brain::grow::grows;
        let pred_grows = self.predators.living.as_ref().is_some_and(|l| grows(&l.architecture));
        if self.genome.structure_rate > 0.0 && !grows(&self.brain.architecture) && !pred_grows {
            return e("genome.structure_rate needs brain.architecture grow or grow-plastic, the brains whose number of units is inherited".into());
        }
        let g = &self.genome;
        let separate = [("on", g.structure_on_rate), ("copy", g.structure_copy_rate), ("remove", g.structure_remove_rate)];
        for (name, rate) in separate {
            if !(0.0..=1.0).contains(&rate) {
                return e(format!("genome.structure_{name}_rate must be from 0 to 1"));
            }
        }
        if g.separate_structure() {
            if g.structure_rate > 0.0 {
                return e("give genome.structure_rate, one chance shared by the three structural mutations, or genome.structure_on_rate, structure_copy_rate and structure_remove_rate, a chance each. Not both".into());
            }
            if !grows(&self.brain.architecture) && !pred_grows {
                return e("genome.structure_on_rate, structure_copy_rate and structure_remove_rate need brain.architecture grow or grow-plastic, the brains whose number of units is inherited".into());
            }
            if g.structure_on_rate as f64 + g.structure_copy_rate as f64 + g.structure_remove_rate as f64 > 1.0 {
                return e("genome.structure_on_rate, structure_copy_rate and structure_remove_rate must not add up to more than 1, because a birth carries at most one structural mutation".into());
            }
        }
        if (grows(&self.brain.architecture) || pred_grows) && self.genome.encoding != "direct" {
            return e("the grow brain needs genome.encoding direct. Its genome says which units exist, which a compressed genome cannot".into());
        }
        if self.brain.start_hidden > self.brain.max_hidden {
            return e("brain.start_hidden must not be above brain.max_hidden".into());
        }
        if self.genome.zero_rate > 0.0 && self.genome.encoding != "direct" {
            return e("genome.zero_rate needs genome.encoding direct. A gene of a compressed genome is not a synapse, so switching it off does not make the brain smaller".into());
        }
        let a = self.brain.architecture.as_str();
        let own = crate::brain::registered();
        if !ARCHITECTURES.contains(&a) && !CALIBRATION_AGENTS.contains(&a) && !own.iter().any(|n| n == a) {
            let mut known: Vec<&str> = ARCHITECTURES.to_vec();
            known.extend(own.iter().map(String::as_str));
            return e(format!("unknown brain.architecture '{a}' (this program has {})", known.join(", ")));
        }
        match self.brain.backend.as_str() {
            "cpu" => {}
            "gpu" if GPU_ARCHITECTURES.contains(&a) => {}
            "gpu" => return e(format!("brain.backend gpu supports only {}", GPU_ARCHITECTURES.join(", "))),
            other => return e(format!("unknown brain.backend '{other}' (cpu or gpu)")),
        }
        for p in &self.probes {
            if !PROBES.contains(&p.as_str()) {
                return e(format!("probe '{p}' is not in this version ({})", PROBES.join(", ")));
            }
        }
        if self.population < 2 || self.lifetime_ticks == 0 {
            return e("population must be at least 2 and lifetime_ticks at least 1".into());
        }
        if self.world.food_types < 2 || self.world.food_types > 4 {
            return e("world.food_types must be 2 to 4".into());
        }
        if self.body.rays == 0 || self.body.rays > crate::body::MAX_RAYS {
            return e(format!("body.rays must be 1 to {}", crate::body::MAX_RAYS));
        }
        if self.body.fov_deg <= 0.0 || self.body.fov_deg > 180.0 {
            return e("body.fov_deg must be in (0, 180]".into());
        }
        if !(0.0..1.0).contains(&self.body.taste_decay) {
            return e("body.taste_decay must be in [0, 1)".into());
        }
        if self.body.max_turn > 1.0 {
            return e("body.max_turn must be at most 1 radian per tick".into());
        }
        if self.world.size[0] < self.body.sense_range || self.world.size[1] < self.body.sense_range {
            return e("world.size must be at least body.sense_range".into());
        }
        if self.brain.max_hidden == 0 || self.brain.max_hidden > 128 {
            return e("brain.max_hidden must be 1 to 128".into());
        }
        if !(0.0..=1.0).contains(&self.world.fixity) || !(0.0..=1.0).contains(&self.world.reliability) {
            return e("world.fixity and world.reliability must be in [0, 1]".into());
        }
        if !(1..=2).contains(&self.probe.version) {
            return e("probe.version must be 1 or 2".into());
        }
        if !(0.0..=1.0).contains(&self.world.cue_reliability) {
            return e("world.cue_reliability must be in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.world.change_between) || !(0.0..=1.0).contains(&self.world.change_within) {
            return e("world.change_between and world.change_within must be in [0, 1]".into());
        }
        if self.two_rates() && (self.world.fixity != 1.0 || self.world.reliability != 1.0) {
            return e("world.change_between and world.change_within replace world.fixity and world.reliability. Leave those two at 1.0, or use them and leave the new two at 0".into());
        }
        if self.genome.diet {
            let w = &self.world;
            if !w.good_with_diet && (w.regions != 1 || w.fixity != 1.0 || w.reliability != 1.0 || w.switch_every != 0 || w.cue_reliability != 1.0 || self.two_rates()) {
                return e("with genome.diet a bite pays by the diet of the creature that eats it, and the world has no good food type. world.fixity, world.reliability and world.cue_reliability must be 1.0, world.regions 1, and world.switch_every, world.change_between and world.change_within 0, because they would have nothing to act on. To keep the world's good food as well, so that a bite pays by the diet only where and when its type is the good one, set world.good_with_diet: true".into());
            }
        } else if self.world.good_with_diet {
            return e("world.good_with_diet needs genome.diet. Without a diet the world's good food always counts".into());
        }
        if self.world.regrow_in_region && self.world.regions <= 1 {
            return e("world.regrow_in_region needs world.regions above 1. With one region the whole world is the region, and food regrows anywhere in it already".into());
        }
        if !(0.0..=1.0).contains(&self.world.barrier_leak) {
            return e("world.barrier_leak must be from 0 to 1. It is the chance that a move across a boundary between two regions goes through".into());
        }
        if self.world.barrier_leak < 1.0 && self.world.regions <= 1 {
            return e("world.barrier_leak needs world.regions above 1. The barrier stands on the boundaries between regions, and one region has none".into());
        }
        if self.log.region_crossings && self.world.regions <= 1 {
            return e("log.region_crossings needs world.regions above 1. With one region there is no boundary to cross".into());
        }
        {
            let w = &self.world;
            let short = w.size[0].min(w.size[1]);
            if (w.food_shown_ticks == 0) != (w.food_hidden_ticks == 0) {
                return e("world.food_shown_ticks and world.food_hidden_ticks go together. Food is shown for the one and hidden for the other, in turns. Set both, or leave both at 0 for food that is always shown".into());
            }
            if w.walls > 4096 {
                return e("world.walls must be at most 4096".into());
            }
            if w.walls > 0 && !(w.wall_length > 0.0 && w.wall_length < 0.5 * short) {
                return e("world.wall_length must be above 0 and below half the shorter side of the world".into());
            }
            if w.walls == 0 && !w.pockets && w.wall_length != 4.0 {
                return e("world.wall_length needs world.walls above 0 or world.pockets. It is the length of each wall".into());
            }
            if w.held_ticks > 0 && (w.food_hidden_ticks == 0 || w.held_ticks >= w.food_shown_ticks + w.food_hidden_ticks) {
                return e("world.held_ticks needs a memory world (world.food_shown_ticks and world.food_hidden_ticks) and must be below their sum, so creatures can move in every turn".into());
            }
            if w.pocket_hand && !w.pockets {
                return e("world.pocket_hand needs world.pockets. It sets the shape of the pockets".into());
            }
            if w.pockets {
                if w.walls > 0 || w.regions > 1 || w.nest_sites > 0 {
                    return e("world.pockets cannot be used with world.walls, world.regions above 1 or world.nest_sites. All its walls are the pockets, and the food lies in them".into());
                }
                // No two pockets may overlap, so the middle of one keeps
                // a pocket's width from the middle of every other. That
                // ground, for all of them, must leave a fifth of the world.
                let need = w.food_count as f32 * 4.0 * self.pocket_span() * self.pocket_span();
                if !(w.wall_length > 0.0 && w.food_count <= 1024 && need <= 0.8 * w.size[0] * w.size[1]) {
                    return e(format!("world.pockets: {} food items with pockets {} across keep {} of ground clear of each other and the world has {}, of which four fifths can be used. Use fewer food items, shorter walls or a larger world", w.food_count, self.pocket_span(), need, w.size[0] * w.size[1]));
                }
            }
            if w.nest_sites > 0 && (w.nest_radius == 0.0 || w.regions > 1 || w.nest_sites > 64) {
                return e("world.nest_sites needs world.nest_radius above 0 and one region, and must be at most 64".into());
            }
            if w.nest_clear != 0.0 {
                let taken = w.nest_sites as f32 * 3.1416 * w.nest_clear * w.nest_clear;
                if w.nest_sites == 0 || !(w.nest_clear > 0.0 && taken <= 0.5 * w.size[0] * w.size[1]) {
                    return e("world.nest_clear needs world.nest_sites above 0, must be above 0, and the ground round all nests together must be at most half the world, so food has room to grow".into());
                }
            }
            if !(w.nest_radius >= 0.0 && w.nest_radius < 0.5 * short) {
                return e("world.nest_radius must be from 0 to below half the shorter side of the world. At 0 a bite pays at once".into());
            }
        }
        if self.probe.lived && !LIVED_PROBES.iter().any(|p| self.wants_probe(p)) {
            return e(format!("probe.lived gives a lived start to {}, and none of them is in probes. The side probe always has one and the learning probes never do", LIVED_PROBES.join(", ")));
        }
        if self.probe.varied_age > 0 {
            if self.probe.lived {
                return e("probe.varied_age and probe.lived are two starts for the same trials. Give one".into());
            }
            if !(LIVED_PROBES.iter().any(|p| self.wants_probe(p)) || self.wants_probe("side")) {
                return e(format!("probe.varied_age gives a start of varied age to {} and side, and none of them is in probes", LIVED_PROBES.join(", ")));
            }
            if self.probe.varied_age > 100_000 {
                return e("probe.varied_age is a number of ticks, at most 100000".into());
            }
        }
        if self.log.probe_controls && !(self.wants_probe("detour") || self.wants_probe("homing")) {
            return e("log.probe_controls needs detour or homing in probes. It logs the controls of those two probes, and the others have none".into());
        }
        if self.log.reversal_before_swap && !self.wants_probe("reversal") {
            return e("log.reversal_before_swap needs reversal in probes. It logs the score of that probe before the swap".into());
        }
        if self.log.hidden_bites && self.world.food_hidden_ticks == 0 {
            return e("log.hidden_bites needs world.food_shown_ticks and world.food_hidden_ticks. It logs the share of bites taken while food is hidden".into());
        }
        if self.log.nest_near_bites && self.world.nest_radius == 0.0 {
            return e("log.nest_near_bites needs world.nest_radius above 0. It logs the share of the energy bitten that was bitten within the nest radius".into());
        }
        if self.world.ramp_start > 0 && self.world.ramp_generations == 0 {
            return e("world.ramp_start needs world.ramp_generations above 0. It says when the ramp begins, and ramp_generations how long it takes. Use ramp_generations: 1 for a step".into());
        }
        if self.world.regions == 0 || self.world.regions > self.world.food_types {
            return e("world.regions must be from 1 to world.food_types, so that every region has a good food type of its own".into());
        }
        if self.brain.backend == "gpu" {
            if let Some(what) = self.cpu_only() {
                return e(format!("{what} runs on the cpu backend only. The gpu backend has not been checked with it"));
            }
        }
        if self.selection.elites >= self.population {
            return e("selection.elites must be below population".into());
        }
        if self.probe.every_generations == 0 || self.log.every_generations != 1 {
            return e("probe.every_generations must be at least 1 and log.every_generations must be 1".into());
        }
        Ok(())
    }

    /// Refuse numbers that no world can have: any setting that is not a
    /// finite number, and a cost or a spread below zero. Such a run would go
    /// to its end and log numbers that mean nothing.
    fn numbers(&self) -> Result<(), String> {
        fn odd(path: &str, v: &serde_yaml::Value) -> Option<String> {
            use serde_yaml::Value as V;
            match v {
                V::Number(n) => (!n.as_f64().is_some_and(f64::is_finite)).then(|| path.to_string()),
                V::Sequence(list) => list.iter().find_map(|x| odd(path, x)),
                V::Mapping(m) => m.iter().find_map(|(k, x)| odd(&[path, k.as_str().unwrap_or("")].join(if path.is_empty() { "" } else { "." }), x)),
                _ => None,
            }
        }
        let all = serde_yaml::to_value(self).map_err(|x| format!("config: {x}"))?;
        if let Some(path) = odd("", &all) {
            return Err(format!("config: {path} must be a finite number"));
        }
        let living = self.predators.living.as_ref();
        for (path, v) in [
            ("energy.basal_per_tick", self.energy.basal_per_tick),
            ("energy.move_per_tick", self.energy.move_per_tick),
            ("brain.cost_per_neuron", self.brain.cost_per_neuron),
            ("brain.cost_per_synapse", self.brain.cost_per_synapse),
            ("genome.mutation_sigma", self.genome.mutation_sigma as f64),
            ("genome.init_sigma", self.genome.init_sigma as f64),
            ("predators.living.basal_per_tick", living.map_or(0.0, |l| l.basal_per_tick)),
            ("predators.living.move_per_tick", living.map_or(0.0, |l| l.move_per_tick)),
        ] {
            if v < 0.0 {
                return Err(format!("config: {path} must not be below 0"));
            }
        }
        Ok(())
    }

    /// The first setting of this config that the gpu backend does not
    /// support, if any. Options added after the gpu backend was checked
    /// against the cpu are listed here until they are checked too.
    pub fn cpu_only(&self) -> Option<&'static str> {
        if self.world.regions > 1 {
            return Some("world.regions above 1");
        }
        if self.genome.diet {
            return Some("genome.diet");
        }
        if self.world.food_hidden_ticks > 0 {
            return Some("world.food_hidden_ticks");
        }
        if self.world.walls > 0 {
            return Some("world.walls");
        }
        if self.world.nest_radius > 0.0 {
            return Some("world.nest_radius");
        }
        if self.world.pockets {
            return Some("world.pockets");
        }
        None
    }

    /// How far across a pocket of `world.pockets` is: the wall length for
    /// a square with one side open, and one and a half for a pinwheel.
    pub fn pocket_span(&self) -> f32 {
        self.world.wall_length * if self.world.pocket_hand { 1.5 } else { 1.0 }
    }

    /// Slots for predators: `predators.count`, or with predators that live
    /// in the world the most that can be alive at once.
    pub fn pred_slots(&self) -> usize {
        match &self.predators.living {
            Some(l) if l.slots > 0 => l.slots,
            Some(_) => 4 * self.predators.count,
            None => self.predators.count,
        }
    }

    /// The config a predator's brain is built from. It is this config
    /// unless predators live in the world and name a brain of their own.
    /// A predator has no diet gene.
    pub fn pred_brain_cfg(&self) -> Config {
        let mut c = self.clone();
        c.genome.diet = false;
        if let Some(l) = &self.predators.living {
            if !l.architecture.is_empty() {
                c.brain.architecture = l.architecture.clone();
            }
            if l.max_hidden > 0 {
                c.brain.max_hidden = l.max_hidden;
            }
        }
        c
    }

    /// Whether the good food follows `world.change_between` and
    /// `world.change_within` instead of fixity and reliability.
    pub fn two_rates(&self) -> bool {
        self.world.change_between > 0.0 || self.world.change_within > 0.0
    }

    /// The chance that a life has the same good food from start to end
    /// (leaving `switch_every` aside). It is the reliability, or one minus
    /// `change_within` where that is in use.
    pub fn steady_life(&self) -> f64 {
        if self.two_rates() { 1.0 - self.world.change_within } else { self.world.reliability }
    }

    pub fn ecological(&self) -> bool {
        self.mode == "ecological"
    }

    /// What a bad bite costs in a generation, in energy units. It moves in
    /// a straight line while the world is getting harder: from generation
    /// `ramp_start` on, over `ramp_generations`.
    pub fn bad_bite_at(&self, gen: u32) -> f64 {
        let w = &self.world;
        if w.ramp_generations == 0 {
            return w.bad_bite_energy;
        }
        let f = (gen.saturating_sub(w.ramp_start) as f64 / w.ramp_generations as f64).min(1.0);
        w.bad_bite_energy + (w.bad_bite_energy_final - w.bad_bite_energy) * f
    }

    /// Whether a barrier stands between the food regions
    /// (`world.barrier_leak` below 1).
    /// The diet genes at the end of a creature's genome: none without
    /// `genome.diet`, one for two food types, one for each type above that.
    pub fn diet_genes(&self) -> usize {
        if self.genome.diet { crate::brain::diet::genes(self.world.food_types) } else { 0 }
    }

    pub fn barrier(&self) -> bool {
        self.world.regions > 1 && self.world.barrier_leak < 1.0
    }

    /// Whether this run counts the moves from one region into another and
    /// logs them: with a barrier always, and without one where
    /// `log.region_crossings` asks for it.
    pub fn counts_crossings(&self) -> bool {
        self.world.regions > 1 && (self.world.barrier_leak < 1.0 || self.log.region_crossings)
    }
    pub fn probe_sample(&self) -> usize {
        self.probe.sample.min(self.population)
    }
    pub fn wants_probe(&self, name: &str) -> bool {
        self.probes.iter().any(|p| p == name)
    }
}

/// Energy is counted in whole micro-units so the books balance exactly.
pub const MICRO: f64 = 1_000_000.0;
pub fn micro(x: f64) -> i64 {
    (x * MICRO).round() as i64
}
