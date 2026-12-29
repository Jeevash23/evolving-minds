//! One run: a population evolving over generations in one world.
//!
//! Generational mode. Every creature lives one fixed-length life in the
//! shared world, then the creatures that ended with most energy breed.

use crate::brain::{self, Brain, Structure};
use crate::config::{micro, Config, ConfigHash, MICRO};
use crate::key::{hash_f32, tag, Key};
use crate::probe::{Learning, ProbeScore};
use crate::world::{World, ALIVE};
use std::sync::Arc;

/// One row of generations.parquet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenRow {
    pub generation: i64,
    pub population: i64,
    pub survivors: i64,
    pub mean_energy: f64,
    pub max_energy: f64,
    /// Mean net energy from food per creature: the foraging score.
    pub foraging: f64,
    pub mean_good_bites: f64,
    pub mean_bad_bites: f64,
    pub good_early: i64,
    pub good_late: i64,
    pub energy_gained: f64,
    pub energy_spent: f64,
    pub neurons_used: f64,
    pub synapses_used: f64,
    // Probe scores. NaN when the probe did not run this generation.
    pub learning_index_mean: f64,
    pub learning_index_median: f64,
    pub learning_shift_mean: f64,
    pub innate_bias_mean: f64,
    pub memory_index_mean: f64,
    pub reversal_index_mean: f64,
    pub detour_success_mean: f64,
    /// NaN unless the run asks for the homing probe.
    pub homing_index_mean: f64,
    /// Creatures caught by predators, and how clumped the survivors are.
    pub caught: f64,
    pub neighbours: f64,
    /// Measures that only some runs log, by the indexes in `extra`. NaN
    /// where a run does not log them. See `store::GenLayout`.
    pub extra: [f64; EXTRA],
}

/// Optional measures of a generation row. Each is logged only by a run
/// whose config asks for the option behind it, so every other run keeps
/// the files it always had.
pub const EXTRA: usize = 37;
pub mod extra {
    /// With `genome.diet`: the mean share of food type 0 the creatures
    /// can digest, and its standard deviation over the creatures. With
    /// three or four food types the mean is left out and `DIET_SPREAD` is
    /// the root of half the mean squared distance between a creature's
    /// shares and the mean shares, which with two types is the same number
    /// as the standard deviation of one share.
    pub const DIET_MEAN: usize = 0;
    pub const DIET_SPREAD: usize = 1;
    /// With `predators.living`: predators alive when the epoch ended,
    /// their births and deaths in it, and their mean energy.
    pub const PRED_POPULATION: usize = 2;
    pub const PRED_BIRTHS: usize = 3;
    pub const PRED_DEATHS: usize = 4;
    pub const PRED_ENERGY: usize = 5;
    /// With a brain whose number of units is inherited (`grow`): the mean
    /// number of units a creature has, and the most any creature has.
    pub const UNITS_MEAN: usize = 6;
    pub const UNITS_MAX: usize = 7;
    /// With a barrier between food regions (`world.barrier_leak`), or
    /// with `log.region_crossings`: the moves that took a creature into
    /// another region in the generation or epoch, and the moves the
    /// barrier held back.
    pub const REGION_CROSSINGS: usize = 8;
    pub const REGION_HELD: usize = 9;
    /// With `genome.diet` and three or four food types: the mean share of
    /// each food type the creatures can digest. A run logs one for each of
    /// its food types, and they add up to one.
    pub const DIET_SHARE_0: usize = 10;
    /// With `log.probe_controls` and the detour probe: the share of
    /// creatures that reach the food with no barrier, and the shortest way
    /// round over the distance travelled, over the trials with a barrier
    /// that reached the food.
    pub const DETOUR_OPEN_SUCCESS: usize = 14;
    pub const DETOUR_EFFICIENCY: usize = 15;
    /// With `log.probe_controls` and the homing probe: the share of
    /// trials that end back at the start, and the share of trials in which
    /// the creature reached both foods.
    pub const HOMING_SUCCESS: usize = 16;
    pub const HOMING_OUTBOUND: usize = 17;
    /// With `world.walls`: the moves the walls held back in the
    /// generation or epoch.
    pub const WALL_BUMPS: usize = 18;
    /// With `world.nest_radius`: the energy brought home in the
    /// generation or epoch over the energy bitten in it. NaN when nothing
    /// was bitten.
    pub const NEST_BANKED: usize = 19;
    /// With the `detour2` probe (detour-v2): the index, the share of
    /// first trials in which the creature found its way to the food, and
    /// the share of later trials in which it reached the food.
    pub const DETOUR2_INDEX: usize = 20;
    pub const DETOUR2_FOUND: usize = 21;
    pub const DETOUR2_SUCCESS: usize = 22;
    /// With the `homing2` probe (homing-v2): the index, the plain share
    /// of the way home covered, the share of trials that end back at the
    /// start, and the share of trials in which the creature reached all
    /// three foods.
    pub const HOMING2_INDEX: usize = 23;
    pub const HOMING2_SHARE: usize = 24;
    pub const HOMING2_SUCCESS: usize = 25;
    pub const HOMING2_OUTBOUND: usize = 26;
    /// With `log.reversal_before_swap` and the reversal probe: the
    /// preference for the good cue at the first test, before the swap.
    pub const REVERSAL_BEFORE_SWAP: usize = 27;
    /// With `log.hidden_bites` in a memory world: the bites taken while
    /// food was hidden over all bites. NaN when nothing was bitten.
    pub const HIDDEN_BITES: usize = 28;
    /// With `log.nest_near_bites` in a homing world: the energy bitten
    /// within the nest radius over the energy bitten. NaN when nothing
    /// was bitten.
    pub const NEST_NEAR: usize = 29;
    /// With the `side` probe (side-v1): the index, the index at each of
    /// its four delays, the same score with another food type, and the
    /// share of trials in which the creature moved.
    pub const SIDE_INDEX: usize = 30;
    pub const SIDE_DELAY: usize = 31;
    pub const SIDE_OTHER: usize = 35;
    pub const SIDE_MOVED: usize = 36;
    /// Column names, by index.
    pub const NAMES: [&str; super::EXTRA] = ["diet_mean", "diet_spread", "predators_alive", "predator_births", "predator_deaths", "predator_mean_energy", "units_mean", "units_max", "region_crossings", "region_held", "diet_share_0", "diet_share_1", "diet_share_2", "diet_share_3", "detour_open_success_mean", "detour_efficiency_mean", "homing_success_mean", "homing_outbound_mean", "wall_bumps", "nest_banked_share",
        "detour2_index_mean", "detour2_found_mean", "detour2_success_mean", "homing2_index_mean", "homing2_share_mean", "homing2_success_mean", "homing2_outbound_mean",
        "reversal_before_swap_mean", "food_hidden_bites_share", "nest_bitten_near_share",
        "side_index_mean", "side_delay_1_mean", "side_delay_3_mean", "side_delay_5_mean", "side_delay_9_mean", "side_other_mean", "side_moved_mean",
    ];
}

/// One row of lineage.parquet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineageRow {
    pub id: i64,
    pub parent_id: i64,
    pub generation: i64,
    pub birth_tick: i64,
    pub death_tick: i64,
    pub genome_hash: i64,
    pub final_energy: f64,
}

fn sigma_init(cfg: &Config) -> f32 {
    cfg.genome.init_sigma
}

/// What ecological mode keeps beyond the world itself. Creatures are born
/// and die inside the world, so slots are reused and identity is a counter.
#[derive(Clone)]
pub struct Eco {
    pub started: bool,
    /// Identity, parent identity and birth tick of the creature in each slot.
    pub ids: Vec<i64>,
    pub parent_ids: Vec<i64>,
    pub born: Vec<i64>,
    pub next_id: i64,
    /// Births and deaths in the current epoch.
    pub births: u64,
    pub deaths: u64,
    /// Lineage rows of creatures that died in the current epoch.
    pending: Vec<LineageRow>,
    /// With `log.compact_lineage`: the births and deaths of the current
    /// epoch, in the order they happened. See `store::Compact`.
    events: Vec<[u64; 2]>,
    compact: bool,
    was_alive: Vec<bool>,
    scratch: Vec<u32>,
}

/// The identity books of predators that live in the world
/// (`predators.living`). They mirror `Eco` for the prey.
#[derive(Clone)]
pub struct PredEco {
    /// Identity, parent identity and birth tick of the predator in each slot.
    pub ids: Vec<i64>,
    pub parent_ids: Vec<i64>,
    pub born: Vec<i64>,
    pub next_id: i64,
    /// Births and deaths in the current epoch.
    pub births: u64,
    pub deaths: u64,
    was_alive: Vec<bool>,
    /// The births and deaths of the current epoch, for `predators.compact`.
    events: Vec<[u64; 2]>,
}

impl PredEco {
    fn new(slots: usize, first: usize) -> PredEco {
        PredEco { ids: (0..slots as i64).collect(), parent_ids: vec![-1; slots], born: vec![0; slots], next_id: first as i64, births: 0, deaths: 0, was_alive: (0..slots).map(|p| p < first).collect(), events: Vec::new() }
    }
}

impl Eco {
    /// Note a death for the compact lineage.
    fn died(&mut self, slot: usize, now: i64) {
        if self.compact {
            self.events.push(crate::store::Compact::death(self.ids[slot], now));
        }
    }
}

/// A child genome from its parent's. Every gene gets Gaussian noise. With
/// `genome.zero_rate` set, each gene is then switched with that chance: a
/// live gene goes to exactly zero, and a gene that is off is drawn afresh
/// as in generation 0. A gene that is off and is not switched stays
/// exactly zero, noise or not. The switches draw from a key of their own,
/// so at a rate of 0 nothing here differs from noise alone.
pub fn mutate(g: &crate::config::GenomeCfg, key: Key, parent: &[f32], child: &mut [f32]) {
    mutate_with(g, g.diet as usize, key, parent, child)
}

/// `mutate` for a genome that ends in this many diet genes
/// (`Config::diet_genes`). One diet gene is the diet of two food types and
/// is held to its range. More are the diet of three or four food types.
/// They take the same noise as every gene and are then brought back to the
/// genes of the nearest diet (`brain::diet::hold`), and `genome.zero_rate`
/// leaves them alone, because a share that is switched off and stays off
/// would not be a diet any more.
pub fn mutate_with(g: &crate::config::GenomeCfg, diet_genes: usize, key: Key, parent: &[f32], child: &mut [f32]) {
    key.stream().add_gauss(parent, g.mutation_sigma, child);
    if g.zero_rate > 0.0 {
        let zk = key.derive(tag::ZERO);
        let switched = if diet_genes > 1 { child.len() - diet_genes } else { child.len() };
        for (i, (c, &p)) in child.iter_mut().zip(parent).enumerate().take(switched) {
            let k = zk.derive(i as u64);
            let switched = k.f32() < g.zero_rate;
            if p == 0.0 {
                *c = if switched { g.init_sigma * k.derive(1).stream().gauss_pair().0 } else { 0.0 };
            } else if switched {
                *c = 0.0;
            }
        }
    }
    // The diet gene is the last one. Beyond the range where it still
    // changes the diet it is held, so a line that has specialised stays one
    // mutation away from moving back and cannot drift out of reach.
    if diet_genes == 1 {
        if let Some(last) = child.last_mut() {
            *last = last.clamp(-crate::brain::diet::GENE_RANGE, crate::brain::diet::GENE_RANGE);
        }
    } else if diet_genes > 1 {
        let at = child.len() - diet_genes;
        crate::brain::diet::hold(&mut child[at..]);
    }
}

pub struct Run {
    pub cfg: Arc<Config>,
    pub hash: ConfigHash,
    pub seed: u32,
    pub root: Key,
    pub brain: Box<dyn Brain>,
    pub n: usize,
    pub gen: u32,
    /// N rows of genome, one per slot.
    pub genomes: Vec<f32>,
    /// Slot of each creature's parent in the previous generation, or -1.
    pub parents: Vec<i32>,
    /// Slot of each creature's generation-0 ancestor.
    pub roots: Vec<u32>,
    pub good_early: u8,
    pub good_late: u8,
    pub world: World,
    pub states: Vec<f32>,
    pub probe: Option<Learning>,
    pub battery: Option<crate::battery::Battery>,
    /// Set in ecological mode.
    pub eco: Option<Eco>,
    /// Genomes and brain states of predators that evolve. Empty otherwise.
    pub pred_genomes: Vec<f32>,
    /// The brain of predators that live in the world. None otherwise, and
    /// predators with brains then use the prey's.
    pub pred_brain: Option<Box<dyn Brain>>,
    /// Set when predators live in the world.
    pub pred: Option<PredEco>,
    pub pred_states: Vec<f32>,
    /// What each predator with a brain sensed and chose on the last tick.
    pub pred_obs: Vec<f32>,
    pub pred_out: Vec<f32>,
    /// With a barrier between food regions in a run with generations: the
    /// region each creature starts its life in, which is the region its
    /// parent ended its life in. `NO_SIDE` for a creature with no parent.
    /// Empty otherwise. An ecological world needs none, because a child
    /// is born beside its parent.
    pub sides: Vec<u8>,
    pred_live: Vec<u32>,
    keys: Vec<Key>,
    order: Vec<u32>,
    next: Vec<f32>,
    next_parents: Vec<i32>,
    next_roots: Vec<u32>,
    cost_neuron: i64,
    cost_synapse: i64,
}

impl Run {
    pub fn new(cfg: Arc<Config>, seed: u32) -> Run {
        let world = World::new(&cfg);
        let brain = brain::build(&cfg, &world.body.layout);
        let n = cfg.population;
        let g = brain.layout().genome_len;
        let root = cfg.root_key(seed);
        let genomes = vec![0.0f32; n * g];
        // Predators with brains: bred between generations with the prey's
        // brain, or living in the world with a brain of their own.
        let living = cfg.predators.living.is_some();
        let pred_brain: Option<Box<dyn Brain>> = living.then(|| brain::build(&cfg.pred_brain_cfg(), &world.body.layout));
        let pl = pred_brain.as_ref().map_or(brain.layout(), |b| b.layout());
        let (pg, ps) = (pl.genome_len, pl.state_len);
        let brained = if cfg.predators.evolved || living { cfg.pred_slots() } else { 0 };
        let probe = cfg.wants_probe("learning").then(|| Learning::new(&cfg, brain.as_ref(), cfg.probe_sample(), cfg.probe.version));
        let mut run = Run {
            hash: cfg.hash(),
            seed,
            root,
            n,
            gen: 0,
            genomes,
            parents: vec![-1; n],
            roots: (0..n as u32).collect(),
            good_early: 0,
            good_late: 0,
            states: vec![0.0; n * brain.layout().state_len],
            battery: crate::battery::Battery::new(&cfg, brain.as_ref(), cfg.probe_sample()),
            pred_genomes: vec![0.0; brained * pg],
            pred_states: vec![0.0; brained * ps],
            pred_obs: vec![0.0; brained * brain.layout().obs],
            pred_out: vec![0.0; brained * crate::body::ACT],
            pred_live: (0..brained as u32).collect(),
            sides: if cfg.barrier() && !cfg.ecological() { vec![crate::world::NO_SIDE; n] } else { Vec::new() },
            pred: living.then(|| PredEco::new(cfg.pred_slots(), cfg.predators.count)),
            pred_brain,
            eco: cfg.ecological().then(|| Eco { started: false, ids: (0..n as i64).collect(), parent_ids: vec![-1; n], born: vec![0; n], next_id: n as i64, births: 0, deaths: 0, pending: Vec::new(), events: Vec::new(), compact: cfg.log.compact_lineage, was_alive: vec![true; n], scratch: Vec::with_capacity(n) }),
            probe,
            keys: vec![Key(0); n],
            order: (0..n as u32).collect(),
            next: vec![0.0; n * g],
            next_parents: vec![-1; n],
            next_roots: vec![0; n],
            cost_neuron: micro(cfg.brain.cost_per_neuron),
            cost_synapse: micro(cfg.brain.cost_per_synapse),
            world,
            brain,
            cfg,
        };
        run.reseed(seed);
        run
    }

    /// Start over as generation 0 of another seed, reusing every buffer.
    pub fn reseed(&mut self, seed: u32) {
        self.seed = seed;
        self.root = self.cfg.root_key(seed);
        self.reseed_from_root();
    }

    /// Generation 0 from whatever `root` is now.
    pub fn reseed_from_root(&mut self) {
        self.gen = 0;
        let g = self.genome_len();
        self.next[..g].fill(0.0);
        let (zero, sigma) = (&self.next[..g], self.cfg.genome.init_sigma);
        for (i, row) in self.genomes.chunks_exact_mut(g).enumerate() {
            self.root.derive(tag::INIT).derive(i as u64).stream().add_gauss(zero, sigma, row);
            self.brain.seed_genome(row);
        }
        // Seeded runs start from saved genomes. The runner checks the file
        // before a run starts, so a failure here can only mean a run that
        // is being restored from a checkpoint, which replaces them anyway.
        if !self.cfg.genome.init_from.is_empty() {
            if let Ok((fg, saved)) = crate::store::read_genomes(std::path::Path::new(&self.cfg.genome.init_from)) {
                if fg == g {
                    let m = saved.len() / g;
                    for (i, row) in self.genomes.chunks_exact_mut(g).enumerate() {
                        row.copy_from_slice(&saved[(i % m) * g..(i % m + 1) * g]);
                    }
                }
            }
        }
        // Predators with brains start from random genomes of their own.
        let pg = self.pred_genome_len();
        let zero = vec![0.0f32; pg];
        for (p, row) in self.pred_genomes.chunks_exact_mut(pg).enumerate() {
            self.root.derive(tag::PREDATOR).derive(tag::INIT).derive(p as u64).stream().add_gauss(&zero, sigma_init(&self.cfg), row);
            match &self.pred_brain {
                Some(b) => b.seed_genome(row),
                None => self.brain.seed_genome(row),
            }
        }
        if self.pred.is_some() {
            self.pred = Some(PredEco::new(self.cfg.pred_slots(), self.cfg.predators.count));
        }
        self.parents.fill(-1);
        self.sides.fill(crate::world::NO_SIDE);
        for (i, r) in self.roots.iter_mut().enumerate() {
            *r = i as u32;
        }
        self.set_schedule(None);
    }

    pub fn genome_len(&self) -> usize {
        self.brain.layout().genome_len
    }
    pub fn state_len(&self) -> usize {
        self.brain.layout().state_len
    }
    /// The layout of a predator's brain: its own where predators live in
    /// the world, and the prey's otherwise.
    pub fn pred_layout(&self) -> &crate::brain::Layout {
        self.pred_brain.as_ref().map_or(self.brain.layout(), |b| b.layout())
    }
    pub fn pred_genome_len(&self) -> usize {
        self.pred_layout().genome_len
    }
    pub fn pred_state_len(&self) -> usize {
        self.pred_layout().state_len
    }
    pub fn gen_key(&self) -> Key {
        self.root.derive(tag::GEN).derive(self.gen as u64)
    }
    pub fn id(&self, gen: u32, slot: usize) -> i64 {
        gen as i64 * self.n as i64 + slot as i64
    }

    /// The change schedule. Fixity decides whether the good food type
    /// carries over from the last generation. Reliability decides whether
    /// the early part of this life shows the same good type as the rest.
    ///
    /// With `world.change_between` or `world.change_within` the two kinds
    /// of change are drawn apart. The good food at the start of a life
    /// differs from the good food at the end of the life before with the
    /// first chance, and it changes at the end of the early part with the
    /// second. Neither draw looks at the other.
    fn set_schedule(&mut self, previous: Option<u8>) {
        let k = self.cfg.world.food_types as u32;
        let key = self.root.derive(tag::SCHEDULE).derive(self.gen as u64);
        let other = |kind: u8, key: Key| ((kind as u32 + 1 + key.below(k - 1)) % k) as u8;
        if self.cfg.two_rates() {
            let w = &self.cfg.world;
            let ck = self.root.derive(tag::CHANGE).derive(self.gen as u64);
            self.good_early = match previous {
                // The first good food is drawn as it always was.
                None => key.derive(0).below(k) as u8,
                Some(p) if ck.derive(0).f64() < w.change_between => other(p, ck.derive(1)),
                Some(p) => p,
            };
            self.good_late = if ck.derive(2).f64() < w.change_within { other(self.good_early, ck.derive(3)) } else { self.good_early };
            return;
        }
        self.good_late = match previous {
            None => key.derive(0).below(k) as u8,
            Some(p) if key.derive(1).f64() < self.cfg.world.fixity => p,
            Some(p) => other(p, key.derive(2)),
        };
        let rk = self.root.derive(tag::RELIABILITY).derive(self.gen as u64);
        self.good_early = if rk.derive(0).f64() < self.cfg.world.reliability { self.good_late } else { other(self.good_late, rk.derive(1)) };
    }

    /// Restore the start-of-generation state held in a checkpoint.
    pub fn restore(&mut self, gen: u32, genomes: Vec<f32>, parents: Vec<i32>, roots: Vec<u32>, good_early: u8, good_late: u8) {
        assert_eq!(genomes.len(), self.genomes.len(), "checkpoint does not fit this config");
        self.gen = gen;
        self.genomes = genomes;
        self.parents = parents;
        self.roots = roots;
        self.good_early = good_early;
        self.good_late = good_late;
        // The sides are in the rest of the checkpoint. See `restore_sides`.
        self.sides.fill(crate::world::NO_SIDE);
    }

    /// Place creatures and food, and develop every brain from its genome.
    pub fn begin_generation(&mut self) {
        let gk = self.gen_key();
        if self.cfg.world.ramp_generations > 0 {
            self.world.set_bad_bite(self.cfg.bad_bite_at(self.gen));
        }
        // Predators with brains are developed afresh every generation or
        // epoch. Predators that live in the world are developed when they
        // are born, like the prey of an ecological world.
        let carried = self.pred.is_some() && self.eco.as_ref().is_some_and(|e| e.started);
        if !self.pred_genomes.is_empty() && !carried {
            let slots = self.pred_genomes.len() / self.pred_genome_len();
            let pk: Vec<Key> = (0..slots).map(|p| gk.derive(tag::PREDATOR).derive(tag::DEVELOP).derive(p as u64)).collect();
            let brain: &dyn Brain = match &self.pred_brain {
                Some(b) => b.as_ref(),
                None => self.brain.as_ref(),
            };
            brain.develop(&self.pred_genomes, &pk, &mut self.pred_states);
        }
        if let Some(pe) = &mut self.pred {
            pe.births = 0;
            pe.deaths = 0;
            pe.events.clear();
        }
        // An ecological world is set up once and then only carries on.
        if let Some(eco) = &mut self.eco {
            eco.births = 0;
            eco.deaths = 0;
            // Whoever keeps a compact lineage has taken the last epoch's
            // events by now. Anyone else must not let them pile up.
            eco.events.clear();
            if eco.started {
                self.world.new_epoch(self.good_early, self.good_late);
                self.world.set_barrier_key(gk);
                self.world.new_walls(gk);
                return;
            }
            eco.started = true;
        }
        if !self.sides.is_empty() {
            self.world.home.clone_from(&self.sides);
        }
        self.world.reset(gk, self.good_early, self.good_late);
        for (i, k) in self.keys.iter_mut().enumerate() {
            *k = gk.derive(tag::DEVELOP).derive(i as u64);
        }
        self.brain.develop(&self.genomes, &self.keys, &mut self.states);
        self.world.charge_brains(self.brain.as_ref(), &self.states, self.cost_neuron, self.cost_synapse);
        self.set_diets();
        if self.pred.is_some() {
            for p in 0..self.cfg.pred_slots() {
                self.charge_predator(p);
            }
        }
    }

    /// Ask a predator's brain what it costs to run, where predators live
    /// in the world and so pay for their brains.
    fn charge_predator(&mut self, p: usize) {
        let ps = self.pred_state_len();
        let brain: &dyn Brain = match &self.pred_brain {
            Some(b) => b.as_ref(),
            None => self.brain.as_ref(),
        };
        self.world.pred_brain_cost[p] = if self.cost_neuron == 0 && self.cost_synapse == 0 { 0 } else { brain.cost(&self.pred_states[p * ps..(p + 1) * ps], self.cost_neuron, self.cost_synapse) };
    }

    /// Give every slot the diet its genome carries. The diet genes are
    /// the last genes. Does nothing without `genome.diet`.
    fn set_diets(&mut self) {
        if self.cfg.genome.diet {
            let g = self.genome_len();
            for i in 0..self.n {
                self.world.set_diet(i, &self.genomes[i * g..(i + 1) * g]);
            }
        }
    }

    /// One tick. It is `think` and then `settle`.
    #[inline]
    pub fn step(&mut self) {
        self.think();
        self.settle();
    }

    /// The first half of a tick. Every creature senses and its brain
    /// chooses an action, and so does every predator that has a brain.
    /// Nothing in the world has moved yet, so a recorder can look at what
    /// was sensed and chosen before it takes effect.
    #[inline]
    pub fn think(&mut self) {
        self.world.sense();
        if self.pred_genomes.is_empty() {
            self.brain.step(&mut self.states, &self.world.live, &self.world.obs, &mut self.world.act);
        } else {
            // Prey and predators sense, then both think.
            if self.pred.is_some() {
                // Only the predators alive now think.
                self.pred_live.clear();
                self.pred_live.extend((0..self.world.pred_alive.len() as u32).filter(|&p| self.world.pred_alive[p as usize]));
            }
            self.world.sense_predators(&mut self.pred_obs);
            self.brain.step(&mut self.states, &self.world.live, &self.world.obs, &mut self.world.act);
            let brain: &dyn Brain = match &self.pred_brain {
                Some(b) => b.as_ref(),
                None => self.brain.as_ref(),
            };
            brain.step(&mut self.pred_states, &self.pred_live, &self.pred_obs, &mut self.pred_out);
            for (p, a) in self.pred_out.chunks_exact(crate::body::ACT).enumerate() {
                self.world.pred_act[p] = [a[0], a[1]];
            }
        }
    }

    /// The second half of a tick. The world moves, and in ecological mode
    /// creatures die and are born.
    #[inline]
    pub fn settle(&mut self) {
        self.settle_with(|_| ());
    }

    /// `settle`, with a look at the world after every creature has acted and
    /// before the dead are replaced. A newborn that takes a slot starts the
    /// counts of that slot again, so what the creature before it did in its
    /// last tick can only be read here.
    #[inline]
    pub fn settle_with<T>(&mut self, look: impl FnOnce(&World) -> T) -> T {
        self.world.act_and_settle();
        let seen = look(&self.world);
        if self.eco.is_some() {
            self.eco_tick();
        }
        seen
    }

    fn lineage_row(&self, eco: &Eco, slot: usize, death_tick: i64, energy: i64) -> LineageRow {
        let g = self.genome_len();
        LineageRow { id: eco.ids[slot], parent_id: eco.parent_ids[slot], generation: self.gen as i64, birth_tick: eco.born[slot], death_tick, genome_hash: hash_f32(&self.genomes[slot * g..(slot + 1) * g]) as i64, final_energy: energy as f64 / MICRO }
    }

    /// Births and deaths after a tick of an ecological world. There is no
    /// fitness function: a creature with enough energy has a child, and one
    /// that runs out, or grows old, dies.
    fn eco_tick(&mut self) {
        let mut eco = self.eco.take().expect("ecological mode");
        let (n, g, s) = (self.n, self.genome_len(), self.state_len());
        let cfg = self.cfg.clone();
        let life = cfg.lifetime_ticks as i64;
        let now = self.gen as i64 * life + self.world.tick as i64;
        let max_age = if cfg.ecology.max_age == 0 { 2 * life } else { cfg.ecology.max_age as i64 };
        let min_pop = if cfg.ecology.min_population == 0 { (n / 8).max(1) } else { cfg.ecology.min_population.min(n) };
        let (e_at, e_child) = (micro(cfg.ecology.reproduce_at), micro(cfg.ecology.child_energy));
        // Starved this tick.
        for i in 0..n {
            if eco.was_alive[i] && !self.world.alive(i) {
                eco.was_alive[i] = false;
                eco.deaths += 1;
                let row = self.lineage_row(&eco, i, now, 0);
                eco.pending.push(row);
                eco.died(i, now);
            }
        }
        // Old age.
        eco.scratch.clear();
        eco.scratch.extend(self.world.live.iter().copied().filter(|&i| now - eco.born[i as usize] >= max_age));
        for k in 0..eco.scratch.len() {
            let i = eco.scratch[k] as usize;
            let row = self.lineage_row(&eco, i, now, self.world.energy[i]);
            eco.pending.push(row);
            eco.died(i, now);
            self.world.kill(i);
            eco.was_alive[i] = false;
            eco.deaths += 1;
        }
        // Births, parents in slot order.
        eco.scratch.clear();
        eco.scratch.extend(self.world.live.iter().copied().filter(|&i| self.world.energy[i as usize] >= e_at));
        for k in 0..eco.scratch.len() {
            let p = eco.scratch[k] as usize;
            let Some(slot) = self.world.free_slot() else { break };
            let id = eco.next_id;
            eco.next_id += 1;
            let key = self.root.derive(tag::MUTATE).derive(id as u64);
            mutate_with(&cfg.genome, cfg.diet_genes(), key, &self.genomes[p * g..(p + 1) * g], &mut self.next[..g]);
            self.brain.restructure(&cfg.genome, key.derive(tag::STRUCTURE), &self.genomes[p * g..(p + 1) * g], &mut self.next[..g]);
            self.genomes[slot * g..(slot + 1) * g].copy_from_slice(&self.next[..g]);
            self.world.energy[p] -= e_child;
            let (parent_id, root, at) = (eco.ids[p], self.roots[p], (self.world.x[p], self.world.y[p]));
            self.place(&mut eco, slot, id, parent_id, root, key, Some(at), e_child, now);
            eco.births += 1;
        }
        // Newcomers, if the world is nearly empty.
        while self.world.live.len() < min_pop {
            let Some(slot) = self.world.free_slot() else { break };
            let id = eco.next_id;
            eco.next_id += 1;
            let key = self.root.derive(tag::INIT).derive(id as u64);
            self.next[..g].fill(0.0);
            let (zero, row) = self.next.split_at_mut(g);
            key.stream().add_gauss(zero, cfg.genome.init_sigma, &mut row[..g]);
            self.brain.seed_genome(&mut row[..g]);
            self.genomes[slot * g..(slot + 1) * g].copy_from_slice(&self.next[g..2 * g]);
            self.place(&mut eco, slot, id, -1, slot as u32, key, None, micro(cfg.energy.start), now);
        }
        let _ = s;
        self.eco = Some(eco);
        if self.pred.is_some() {
            self.pred_tick(now);
        }
    }

    /// Births and deaths of predators after a tick, where they live in the
    /// world. A predator that has gathered enough energy from catches has
    /// a child, and one that runs out, or grows old, dies. Nobody is
    /// ranked. This mirrors what `eco_tick` does for the prey.
    fn pred_tick(&mut self, now: i64) {
        let mut pe = self.pred.take().expect("predators that live in the world");
        let cfg = self.cfg.clone();
        let l = cfg.predators.living.as_ref().expect("predators.living");
        let (slots, pg) = (cfg.pred_slots(), self.pred_genome_len());
        let life = cfg.lifetime_ticks as i64;
        let max_age = if l.max_age > 0 { l.max_age as i64 } else if cfg.ecology.max_age == 0 { 2 * life } else { cfg.ecology.max_age as i64 };
        let min_alive = if l.min_alive == 0 { (cfg.predators.count / 4).max(1) } else { l.min_alive.min(slots) };
        let (e_at, e_child, e_start) = (micro(l.reproduce_at), micro(l.child_energy), micro(l.start_energy));
        // A predator has no diet gene, whatever the prey have.
        let mut genome_cfg = cfg.genome.clone();
        genome_cfg.diet = false;
        // Starved this tick.
        for p in 0..slots {
            if pe.was_alive[p] && !self.world.pred_alive[p] {
                pe.was_alive[p] = false;
                pe.deaths += 1;
                pe.events.push(crate::store::Compact::death(pe.ids[p], now));
            }
        }
        // Old age.
        for p in 0..slots {
            if self.world.pred_alive[p] && now - pe.born[p] >= max_age {
                pe.events.push(crate::store::Compact::death(pe.ids[p], now));
                self.world.pred_kill(p);
                pe.was_alive[p] = false;
                pe.deaths += 1;
            }
        }
        // Births, parents in slot order.
        let parents: Vec<usize> = (0..slots).filter(|&p| self.world.pred_alive[p] && self.world.pred_energy[p] >= e_at).collect();
        let mut child = vec![0.0f32; pg];
        for p in parents {
            let Some(slot) = self.world.pred_free_slot() else { break };
            let id = pe.next_id;
            pe.next_id += 1;
            let key = self.root.derive(tag::PREDATOR).derive(tag::MUTATE).derive(id as u64);
            mutate(&genome_cfg, key, &self.pred_genomes[p * pg..(p + 1) * pg], &mut child);
            if let Some(b) = &self.pred_brain {
                b.restructure(&genome_cfg, key.derive(tag::STRUCTURE), &self.pred_genomes[p * pg..(p + 1) * pg], &mut child);
            }
            self.pred_genomes[slot * pg..(slot + 1) * pg].copy_from_slice(&child);
            self.world.pred_energy[p] -= e_child;
            let (at, parent_id) = ((self.world.pred[p][0], self.world.pred[p][1]), pe.ids[p]);
            self.place_predator(&mut pe, slot, id, parent_id, key, Some(at), e_child, now);
            pe.births += 1;
        }
        // Newcomers, if the predators are nearly gone.
        while self.world.pred_alive_count() < min_alive {
            let Some(slot) = self.world.pred_free_slot() else { break };
            let id = pe.next_id;
            pe.next_id += 1;
            let key = self.root.derive(tag::PREDATOR).derive(tag::INIT).derive(tag::SEED).derive(id as u64);
            child.fill(0.0);
            let zero = child.clone();
            key.stream().add_gauss(&zero, cfg.genome.init_sigma, &mut child);
            if let Some(b) = &self.pred_brain {
                b.seed_genome(&mut child);
            }
            self.pred_genomes[slot * pg..(slot + 1) * pg].copy_from_slice(&child);
            self.place_predator(&mut pe, slot, id, -1, key, None, e_start, now);
        }
        self.pred = Some(pe);
    }

    /// Put a newborn predator or a newcomer into a slot and develop its brain.
    #[allow(clippy::too_many_arguments)]
    fn place_predator(&mut self, pe: &mut PredEco, slot: usize, id: i64, parent: i64, key: Key, near: Option<(f32, f32)>, energy: i64, now: i64) {
        let (pg, ps) = (self.pred_genome_len(), self.pred_state_len());
        let b = &self.world.body;
        let (x, y) = match near {
            Some((px, py)) => (px + (key.derive(1).f32() - 0.5) * 2.0, py + (key.derive(2).f32() - 0.5) * 2.0),
            None => (key.derive(1).f32() * b.w, key.derive(2).f32() * b.h),
        };
        let (sin, cos) = crate::detmath::sin_cos(key.derive(3).f64() * crate::detmath::TAU);
        self.world.pred_spawn(slot, x, y, cos as f32, sin as f32, energy, near.is_none());
        let brain: &dyn Brain = match &self.pred_brain {
            Some(b) => b.as_ref(),
            None => self.brain.as_ref(),
        };
        brain.develop(&self.pred_genomes[slot * pg..(slot + 1) * pg], &[key.derive(4)], &mut self.pred_states[slot * ps..(slot + 1) * ps]);
        self.charge_predator(slot);
        pe.ids[slot] = id;
        pe.parent_ids[slot] = parent;
        pe.born[slot] = now;
        pe.was_alive[slot] = true;
        pe.events.push(crate::store::Compact::birth(parent, now));
    }

    /// The births and deaths of predators in the epoch just lived, for
    /// their compact lineage. Empty unless predators live in the world.
    pub fn pred_events(&mut self) -> Vec<[u64; 2]> {
        self.pred.as_mut().map(|p| std::mem::take(&mut p.events)).unwrap_or_default()
    }

    /// Put a newborn or a newcomer into a slot and develop its brain.
    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, eco: &mut Eco, slot: usize, id: i64, parent: i64, root: u32, key: Key, near: Option<(f32, f32)>, energy: i64, now: i64) {
        let (g, s) = (self.genome_len(), self.state_len());
        let b = &self.world.body;
        let (x, y) = match near {
            Some((px, py)) => {
                let x = px + (key.derive(1).f32() - 0.5) * 2.0;
                // Behind a barrier a child is born on its parent's side. One
                // whose place would be across a boundary is born level with
                // its parent instead.
                let across = self.world.has_barrier() && self.world.region_of(x.rem_euclid(b.w)) != self.world.region_of(px);
                (if across { px } else { x }, py + (key.derive(2).f32() - 0.5) * 2.0)
            }
            None => (key.derive(1).f32() * b.w, key.derive(2).f32() * b.h),
        };
        let (sin, cos) = crate::detmath::sin_cos(key.derive(3).f64() * crate::detmath::TAU);
        self.world.spawn(slot, x, y, cos as f32, sin as f32, energy, near.is_none());
        if self.cfg.genome.diet {
            self.world.set_diet(slot, &self.genomes[slot * g..(slot + 1) * g]);
        }
        self.brain.develop(&self.genomes[slot * g..(slot + 1) * g], &[key.derive(4)], &mut self.states[slot * s..(slot + 1) * s]);
        self.world.brain_cost[slot] = if self.cost_neuron == 0 && self.cost_synapse == 0 { 0 } else { self.brain.cost(&self.states[slot * s..(slot + 1) * s], self.cost_neuron, self.cost_synapse) };
        self.roots[slot] = root;
        eco.ids[slot] = id;
        eco.parent_ids[slot] = parent;
        eco.born[slot] = now;
        eco.was_alive[slot] = true;
        if eco.compact {
            eco.events.push(crate::store::Compact::birth(parent, now));
        }
    }

    /// Lineage rows of an ecological epoch: everyone who died in it, and at
    /// the very end of a run, everyone still alive (death tick -1).
    pub fn eco_rows(&mut self, last: bool) -> Vec<LineageRow> {
        let Some(mut eco) = self.eco.take() else { return Vec::new() };
        let mut rows = std::mem::take(&mut eco.pending);
        if last {
            for k in 0..self.world.live.len() {
                let i = self.world.live[k] as usize;
                rows.push(self.lineage_row(&eco, i, -1, self.world.energy[i]));
            }
        }
        self.eco = Some(eco);
        rows
    }

    /// The births and deaths of the epoch just lived, for the compact
    /// lineage. Empty unless `log.compact_lineage` is on.
    pub fn eco_events(&mut self) -> Vec<[u64; 2]> {
        self.eco.as_mut().map(|e| std::mem::take(&mut e.events)).unwrap_or_default()
    }

    /// Close an ecological epoch. No one is ranked and no one is bred: the
    /// world simply carries on, with the next epoch's food schedule.
    pub fn end_epoch(&mut self) {
        self.breed_predators();
        let prev = self.good_late;
        self.gen += 1;
        self.set_schedule(Some(prev));
    }

    /// Breed the predators that caught most. They are few, so the best one
    /// is kept as it is and the rest are mutated copies of the better half.
    fn breed_predators(&mut self) {
        let g = self.genome_len();
        let p_n = self.pred_live.len();
        // Predators that live in the world breed in it, not here.
        if self.pred_genomes.is_empty() || self.pred.is_some() {
            return;
        }
        let mut rank: Vec<usize> = (0..p_n).collect();
        rank.sort_by(|&a, &b| self.world.pred_caught[b].cmp(&self.world.pred_caught[a]).then(a.cmp(&b)));
        let parents = p_n.div_ceil(2);
        let gk = self.gen_key().derive(tag::PREDATOR);
        let old = self.pred_genomes.clone();
        for child in 0..p_n {
            let dst = &mut self.pred_genomes[child * g..(child + 1) * g];
            if child == 0 {
                dst.copy_from_slice(&old[rank[0] * g..(rank[0] + 1) * g]);
            } else {
                let p = rank[gk.derive(tag::PARENT).derive(child as u64).below(parents as u32) as usize];
                let key = gk.derive(tag::MUTATE).derive(child as u64);
                mutate_with(&self.cfg.genome, self.cfg.diet_genes(), key, &old[p * g..(p + 1) * g], dst);
                self.brain.restructure(&self.cfg.genome, key.derive(tag::STRUCTURE), &old[p * g..(p + 1) * g], dst);
            }
        }
    }

    /// What a checkpoint or a replay must hold beyond the prey genomes: the
    /// genomes of predators that evolve, and in ecological mode the world,
    /// every brain state and the identity books. Empty if there is nothing.
    pub fn eco_blob(&self) -> Vec<u8> {
        if self.eco.is_none() && self.pred_genomes.is_empty() && self.sides.is_empty() {
            return Vec::new();
        }
        let mut o = crate::store::Out::default();
        o.f32s(&self.pred_genomes);
        let Some(eco) = &self.eco else {
            // A run with generations and a barrier keeps the side each
            // creature starts on. No other run has this field.
            if !self.sides.is_empty() {
                o.bytes(&self.sides);
            }
            return o.0;
        };
        o.f32s(&self.genomes);
        o.u32s(&self.roots);
        self.world.save(&mut o);
        o.f32s(&self.states);
        for v in [&eco.ids, &eco.parent_ids, &eco.born] {
            o.u64s(&v.iter().map(|&x| x as u64).collect::<Vec<_>>());
        }
        o.u64(eco.next_id as u64);
        // Predators that live in the world carry their brains and their
        // identity books from epoch to epoch.
        if let Some(pe) = &self.pred {
            o.f32s(&self.pred_states);
            for v in [&pe.ids, &pe.parent_ids, &pe.born] {
                o.u64s(&v.iter().map(|&x| x as u64).collect::<Vec<_>>());
            }
            o.u64(pe.next_id as u64);
        }
        o.0
    }

    pub fn restore_eco(&mut self, blob: &[u8]) -> crate::store::Res<()> {
        let mut i = crate::store::In::raw(blob);
        let pred = i.f32s()?;
        if pred.len() == self.pred_genomes.len() {
            self.pred_genomes = pred;
        }
        let Some(mut eco) = self.eco.take() else {
            if !self.sides.is_empty() {
                let sides = i.bytes()?;
                if sides.len() != self.n {
                    return Err("saved sides do not fit this config".into());
                }
                self.sides = sides.to_vec();
            }
            return Ok(());
        };
        self.genomes = i.f32s()?;
        self.roots = i.u32s()?;
        self.world.load(&mut i)?;
        self.states = i.f32s()?;
        let mut next = || -> crate::store::Res<Vec<i64>> { Ok(i.u64s()?.into_iter().map(|x| x as i64).collect()) };
        eco.ids = next()?;
        eco.parent_ids = next()?;
        eco.born = next()?;
        eco.next_id = i.u64()? as i64;
        if let Some(pe) = &mut self.pred {
            self.pred_states = i.f32s()?;
            let mut next = || -> crate::store::Res<Vec<i64>> { Ok(i.u64s()?.into_iter().map(|x| x as i64).collect()) };
            pe.ids = next()?;
            pe.parent_ids = next()?;
            pe.born = next()?;
            pe.next_id = i.u64()? as i64;
            pe.was_alive = self.world.pred_alive.clone();
            pe.events.clear();
        }
        eco.was_alive = (0..self.n).map(|k| self.world.alive(k)).collect();
        eco.started = true;
        eco.pending.clear();
        eco.events.clear();
        self.eco = Some(eco);
        // Diets are not in the saved world. They follow from the genomes.
        self.set_diets();
        Ok(())
    }

    /// From the rest of a checkpoint (see `eco_blob`), take only the side
    /// each creature starts its life on, and leave the predators as they
    /// are. For a test that restores a run with generations without its
    /// saved predators. Does nothing in a run that keeps no sides.
    pub fn restore_sides(&mut self, blob: &[u8]) -> crate::store::Res<()> {
        if self.sides.is_empty() || blob.is_empty() {
            return Ok(());
        }
        let mut i = crate::store::In::raw(blob);
        i.f32s()?;
        let sides = i.bytes()?;
        if sides.len() != self.n {
            return Err("saved sides do not fit this config".into());
        }
        self.sides = sides.to_vec();
        Ok(())
    }

    /// Live the rest of the lifetime. If `digests` is given, one state hash
    /// per tick is pushed to it.
    pub fn run_life(&mut self, mut digests: Option<&mut Vec<u64>>) {
        while self.world.tick < self.world.lifetime {
            self.step();
            if let Some(d) = digests.as_deref_mut() {
                d.push(self.world.digest());
            }
        }
    }

    pub fn structure_mean(&self) -> (f64, f64) {
        let s = self.state_len();
        let (mut nu, mut su, mut total) = (0u64, 0u64, Structure::default());
        // Structure is a per-genome property. A sample keeps this cheap.
        let step = (self.n / 32).max(1);
        let mut count = 0u64;
        for i in (0..self.n).step_by(step) {
            // Develop state is overwritten during life for plastic brains, but
            // the counts below only read which synapses exist.
            let st = self.brain.structure(&self.states[i * s..(i + 1) * s]);
            nu += st.neurons_used as u64;
            su += st.synapses_used as u64;
            total = st;
            count += 1;
        }
        let share = |used: u64, tot: u32| if tot == 0 { 1.0 } else { used as f64 / (count * tot as u64) as f64 };
        (share(nu, total.neurons_total), share(su, total.synapses_total))
    }

    /// Summary of the generation just lived. `structure` is measured at
    /// birth, so pass the value taken right after `begin_generation`.
    pub fn stats(&self, structure: (f64, f64), probe: Option<ProbeScore>, battery: Option<crate::battery::BatteryScore>) -> GenRow {
        let w = &self.world;
        // In ecological mode the population is whoever is alive.
        let n = if self.eco.is_some() { w.live.len().max(1) as f64 } else { self.n as f64 };
        let e_bite = micro(self.cfg.world.bite_energy);
        let e_bad = w.bad_bite();
        // In ecological mode these leave out every bite of a creature that died
        // and was replaced in the epoch. `w.eaten` holds them all, but the
        // logs keep these sums so that their bytes do not change.
        let good: u64 = w.good_bites.iter().map(|&b| b as u64).sum();
        let bad: u64 = w.bad_bites.iter().map(|&b| b as u64).sum();
        let nan = f64::NAN;
        let p = probe.unwrap_or(ProbeScore { index_mean: nan, index_median: nan, shift_mean: nan, bias_mean: nan, choice_rate: nan, sampled: nan, after_good: nan, after_bad: nan });
        let mut more = [nan; EXTRA];
        // With a diet a bite both gives and costs, so the foraging score is
        // the energy food gave less the energy it cost, from the books.
        let foraging = if w.has_diet() || w.has_nest() { (w.total_gained - w.total_caught_energy - w.total_bad) as f64 / MICRO / n } else { (good as i64 * e_bite - bad as i64 * e_bad) as f64 / MICRO / n };
        if w.has_diet() && w.diet_shares.is_empty() {
            // Over the living in an ecological world, over every slot otherwise.
            let diets: Vec<f64> = if self.eco.is_some() { w.live.iter().map(|&i| w.diet[i as usize] as f64).collect() } else { w.diet.iter().map(|&d| d as f64).collect() };
            let k = diets.len().max(1) as f64;
            let mean = diets.iter().sum::<f64>() / k;
            more[extra::DIET_MEAN] = mean;
            more[extra::DIET_SPREAD] = (diets.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / k).sqrt();
        } else if w.has_diet() {
            // Three or four food types: the mean share of each, and how
            // far a creature's diet lies from the mean diet.
            let t = w.body.types;
            let slots: Vec<usize> = if self.eco.is_some() { w.live.iter().map(|&i| i as usize).collect() } else { (0..self.n).collect() };
            let k = slots.len().max(1) as f64;
            let mut mean = [0.0f64; crate::brain::diet::MAX_TYPES];
            for &i in &slots {
                for (m, &s) in mean.iter_mut().zip(&w.diet_shares[i * t..(i + 1) * t]) {
                    *m += s as f64;
                }
            }
            for (j, m) in mean.iter_mut().enumerate().take(t) {
                *m /= k;
                more[extra::DIET_SHARE_0 + j] = *m;
            }
            let apart: f64 = slots.iter().map(|&i| w.diet_shares[i * t..(i + 1) * t].iter().zip(&mean).map(|(&s, m)| (s as f64 - m) * (s as f64 - m)).sum::<f64>()).sum();
            more[extra::DIET_SPREAD] = (apart / k / 2.0).sqrt();
        }
        if self.cfg.world.walls > 0 || self.cfg.world.pockets {
            more[extra::WALL_BUMPS] = w.bumps as f64;
        }
        if w.has_nest() && w.bitten > 0 {
            more[extra::NEST_BANKED] = w.banked as f64 / w.bitten as f64;
        }
        if self.cfg.log.hidden_bites && w.eaten[0] + w.eaten[1] > 0 {
            more[extra::HIDDEN_BITES] = w.hidden_bites as f64 / (w.eaten[0] + w.eaten[1]) as f64;
        }
        if self.cfg.log.nest_near_bites && w.bitten > 0 {
            more[extra::NEST_NEAR] = w.bitten_near as f64 / w.bitten as f64;
        }
        // The second versions of detour and homing, and the score of the
        // reversal probe before the swap, in a generation the battery ran.
        if let Some(b) = battery {
            more[extra::DETOUR2_INDEX] = b.detour2_index;
            more[extra::DETOUR2_FOUND] = b.detour2_found;
            more[extra::DETOUR2_SUCCESS] = b.detour2_success;
            more[extra::HOMING2_INDEX] = b.homing2_index;
            more[extra::HOMING2_SHARE] = b.homing2_share;
            more[extra::HOMING2_SUCCESS] = b.homing2_success;
            more[extra::HOMING2_OUTBOUND] = b.homing2_outbound;
            more[extra::SIDE_INDEX] = b.side_index;
            for d in 0..4 {
                more[extra::SIDE_DELAY + d] = b.side_by_delay[d];
            }
            more[extra::SIDE_OTHER] = b.side_other;
            more[extra::SIDE_MOVED] = b.side_moved;
            if self.cfg.log.reversal_before_swap {
                more[extra::REVERSAL_BEFORE_SWAP] = b.reversal_before_swap;
            }
        }
        // The controls of the detour and homing probes, in a generation
        // the battery ran. A probe that was not run gives NaN.
        if self.cfg.log.probe_controls {
            if let Some(b) = battery {
                more[extra::DETOUR_OPEN_SUCCESS] = b.detour_open_success;
                more[extra::DETOUR_EFFICIENCY] = b.detour_efficiency;
                more[extra::HOMING_SUCCESS] = b.homing_success;
                more[extra::HOMING_OUTBOUND] = b.homing_outbound;
            }
        }
        // Units of a brain whose size is inherited, over the living in an
        // ecological world and over every slot otherwise.
        let s_n = self.state_len();
        if self.brain.units(&self.states[..s_n]).is_some() {
            let slots: Vec<usize> = if self.eco.is_some() { w.live.iter().map(|&i| i as usize).collect() } else { (0..self.n).collect() };
            let counts: Vec<u32> = slots.iter().filter_map(|&i| self.brain.units(&self.states[i * s_n..(i + 1) * s_n])).collect();
            more[extra::UNITS_MEAN] = counts.iter().map(|&c| c as f64).sum::<f64>() / counts.len().max(1) as f64;
            more[extra::UNITS_MAX] = counts.iter().copied().max().unwrap_or(0) as f64;
        }
        if w.counts_crossings() {
            more[extra::REGION_CROSSINGS] = w.crossings as f64;
            more[extra::REGION_HELD] = w.held as f64;
        }
        if let Some(pe) = &self.pred {
            let alive = w.pred_alive_count();
            more[extra::PRED_POPULATION] = alive as f64;
            more[extra::PRED_BIRTHS] = pe.births as f64;
            more[extra::PRED_DEATHS] = pe.deaths as f64;
            more[extra::PRED_ENERGY] = w.pred_energy.iter().sum::<i64>() as f64 / MICRO / alive.max(1) as f64;
        }
        GenRow {
            generation: self.gen as i64,
            population: if self.eco.is_some() { w.live.len() as i64 } else { self.n as i64 },
            survivors: w.live.len() as i64,
            mean_energy: w.total_energy() as f64 / MICRO / n,
            max_energy: *w.energy.iter().max().unwrap() as f64 / MICRO,
            foraging,
            mean_good_bites: good as f64 / n,
            mean_bad_bites: bad as f64 / n,
            good_early: self.good_early as i64,
            good_late: self.good_late as i64,
            energy_gained: w.total_gained as f64 / MICRO,
            energy_spent: w.total_spent as f64 / MICRO,
            neurons_used: structure.0,
            synapses_used: structure.1,
            learning_index_mean: p.index_mean,
            learning_index_median: p.index_median,
            learning_shift_mean: p.shift_mean,
            innate_bias_mean: p.bias_mean,
            memory_index_mean: battery.map_or(nan, |b| b.memory_index),
            reversal_index_mean: battery.map_or(nan, |b| b.reversal_index),
            detour_success_mean: battery.map_or(nan, |b| b.detour_success),
            homing_index_mean: battery.map_or(nan, |b| b.homing_index),
            caught: w.caught as f64,
            neighbours: w.neighbours(),
            extra: more,
        }
    }

    pub fn lineage(&self, out: &mut Vec<LineageRow>) {
        let g = self.genome_len();
        let life = self.cfg.lifetime_ticks as i64;
        let birth = self.gen as i64 * life;
        for i in 0..self.n {
            let d = self.world.death_tick[i];
            out.push(LineageRow {
                id: self.id(self.gen, i),
                parent_id: if self.parents[i] < 0 { -1 } else { self.id(self.gen - 1, self.parents[i] as usize) },
                generation: self.gen as i64,
                birth_tick: birth,
                death_tick: birth + if d == ALIVE { life } else { d as i64 },
                genome_hash: hash_f32(&self.genomes[i * g..(i + 1) * g]) as i64,
                final_energy: self.world.energy[i] as f64 / MICRO,
            });
        }
    }

    /// Run the learning probe on the last `sample` slots. It uses its own
    /// arena, brain states and keys, and changes nothing in the run.
    pub fn run_probe(&mut self) -> Option<ProbeScore> {
        if self.gen % self.cfg.probe.every_generations != 0 {
            return None;
        }
        let key = self.gen_key().derive(tag::PROBE);
        let g = self.brain.layout().genome_len;
        let s = self.probe.as_ref()?.sample();
        let genomes = self.sample_genomes(s, g);
        let bad = self.cfg.bad_bite_at(self.gen);
        let probe = self.probe.as_mut()?;
        probe.run(self.brain.as_ref(), &genomes, key, bad);
        Some(probe.score())
    }

    /// Run the memory, reversal and detour probes the config asks for, on
    /// the same sample and schedule as the learning probe.
    pub fn run_battery(&mut self) -> Option<crate::battery::BatteryScore> {
        if self.gen % self.cfg.probe.every_generations != 0 {
            return None;
        }
        let key = self.gen_key().derive(tag::PROBE).derive(1);
        let g = self.brain.layout().genome_len;
        let s = self.battery.as_ref()?.sample();
        let genomes = self.sample_genomes(s, g);
        let battery = self.battery.as_mut()?;
        // The side probe shows the food that is good in this generation,
        // after the early part of the life.
        battery.cue = self.good_late;
        battery.run(self.brain.as_ref(), &genomes, key);
        Some(battery.score())
    }

    /// The genomes a probe looks at: the last `s` slots, or in ecological
    /// mode the last `s` creatures alive (going round again if fewer).
    fn sample_genomes(&self, s: usize, g: usize) -> Vec<f32> {
        if self.eco.is_none() || self.world.live.is_empty() {
            return self.genomes[(self.n - s) * g..].to_vec();
        }
        let live = &self.world.live;
        (0..s).flat_map(|k| {
            let i = live[live.len() - 1 - k % live.len()] as usize;
            self.genomes[i * g..(i + 1) * g].iter().copied()
        }).collect()
    }

    /// Rank by energy at the end of life. Among the dead, later death ranks
    /// higher. Slot number breaks the remaining ties.
    pub fn rank_by_energy(&mut self) {
        let w = &self.world;
        self.order.sort_unstable_by(|&a, &b| {
            let (a, b) = (a as usize, b as usize);
            w.energy[b].cmp(&w.energy[a]).then(w.death_tick[b].cmp(&w.death_tick[a])).then(a.cmp(&b))
        });
    }

    /// Rank by an arbitrary score, highest first. Used to optimise a brain
    /// directly on a probe with the same optimiser.
    pub fn rank_by(&mut self, score: &[f64]) {
        self.order.sort_unstable_by(|&a, &b| score[b as usize].total_cmp(&score[a as usize]).then(a.cmp(&b)));
    }

    pub fn ranking(&self) -> &[u32] {
        &self.order
    }

    /// Selection and mutation from the current ranking, then move on to the
    /// next generation.
    pub fn breed(&mut self) {
        let g = self.genome_len();
        let n = self.n;
        let parents = ((n as f64 * self.cfg.selection.parent_fraction).ceil() as usize).clamp(1, n);
        let elites = self.cfg.selection.elites;
        let gk = self.gen_key();
        for child in 0..n {
            let (p, changed) = if child < elites {
                (self.order[child] as usize, false)
            } else {
                (self.order[gk.derive(tag::PARENT).derive(child as u64).below(parents as u32) as usize] as usize, true)
            };
            let src = &self.genomes[p * g..(p + 1) * g];
            let dst = &mut self.next[child * g..(child + 1) * g];
            if changed {
                let key = gk.derive(tag::MUTATE).derive(child as u64);
                mutate_with(&self.cfg.genome, self.cfg.diet_genes(), key, src, dst);
                self.brain.restructure(&self.cfg.genome, key.derive(tag::STRUCTURE), src, dst);
            } else {
                dst.copy_from_slice(src);
            }
            self.next_parents[child] = p as i32;
            self.next_roots[child] = self.roots[p];
        }
        std::mem::swap(&mut self.genomes, &mut self.next);
        std::mem::swap(&mut self.parents, &mut self.next_parents);
        std::mem::swap(&mut self.roots, &mut self.next_roots);
        // Behind a barrier a child starts its life in the region its
        // parent ended its own in.
        for (child, side) in self.sides.iter_mut().enumerate() {
            *side = self.world.region_of(self.world.x[self.parents[child] as usize]);
        }
        for (i, o) in self.order.iter_mut().enumerate() {
            *o = i as u32;
        }
        self.breed_predators();
        let prev = self.good_late;
        self.gen += 1;
        self.set_schedule(Some(prev));
    }
}
