//! The learning probe, version learning-v2.
//!
//! Version 1 delivers food to a creature that is held still. Evolved
//! creatures mostly learn from what happens when they act, and version 1
//! missed most of them. Here the creature finds the food and bites it by
//! its own action.
//!
//! The arena is a real `World`, so the body, the senses, the actions and
//! every energy rule are the home world's own. Each creature has a patch to
//! itself, too far from the others to see or reach them. Like every probe
//! it reads genomes and writes scores, and nothing in it can reach the run.
//!
//! One trial, for one of the two cues being the good food:
//!   pairing  the two cues sit left and right ahead, at equal distance. The
//!            creature moves and bites freely and is paid as at home. A
//!            round ends for it when it has eaten one item up, or strays
//!            too far, or time runs out. This is repeated for `ROUNDS`
//!            rounds, the sides swapping each time. Between rounds the
//!            creature is stood back at the start with a fresh body. Only
//!            its brain carries anything over.
//!   test     the same two cues, the creature at the start with a fresh
//!            body. The first food it reaches is its choice. It is stopped
//!            there, so nothing is paid out.
//!
//! Eight trials per creature: good cue x side in the last pairing round x
//! side in the test.
//!   learning index = P(choose X | X was good) - P(choose X | X was bad)
//!   learning shift = the same contrast on how much closer the creature got
//!                    to X than to the other cue
//!   innate bias    = P(choose cue 0) - P(choose cue 1) with no pairing
//!
//! The test starts from the same place, body and sensations whatever went
//! before, so a brain with no memory scores exactly zero. A creature that
//! keeps going back to the side that paid scores zero as well, because the
//! test side is balanced against the last pairing side.

use crate::body::NO_FOOD;
use crate::brain::{self, Brain};
use crate::config::{micro, Config};
use crate::key::Key;
use crate::probe::ProbeScore;
use crate::world::World;

pub const VERSION: &str = "learning-v2";
/// Scores stopped rising at four rounds when the probe was checked against
/// learning in the home world.
pub const ROUNDS: u32 = 4;
/// Evolved creatures move slowly, and at home the nearest food is seldom
/// more than two units off. So the food is near and the rounds are long.
const ROUND_TICKS: u32 = 200;
const TEST_TICKS: u32 = 200;
const TEST_DIST: f32 = 2.0;
const TEST_ANGLE: f32 = 0.5236;
/// A creature this far from its start point is out of the round. It keeps
/// each creature inside its own patch.
const LEASH: f32 = 6.0;

pub struct OperantProbe {
    world: World,
    s: usize,
    states: Vec<f32>,
    keys: Vec<Key>,
    /// The start point of each creature's patch.
    cx: Vec<f32>,
    cy: Vec<f32>,
    choice: Vec<u8>,
    min_d2: Vec<[f32; 2]>,
    pub index: Vec<f32>,
    pub shift: Vec<f32>,
    pub bias: Vec<f32>,
    /// A part of every brain to switch off for this probe run.
    pub lesion: brain::Lesion,
    /// Pairing rounds. Only changed to study the probe itself.
    pub rounds: u32,
    chosen: Vec<u32>,
    tally: [f64; 3],
    sampled: f64,
    /// Per creature, for each good cue: what it chose, and how much closer
    /// it got to cue 0 than to cue 1.
    picked: Vec<[u8; 2]>,
    closer0: Vec<[f32; 2]>,
    stop: Vec<u32>,
    sorted: Vec<f32>,
    e_start: i64,
    bites: u8,
    cost_neuron: i64,
    cost_synapse: i64,
    test_sin: f32,
    test_cos: f32,
    /// The run's predators, when the probe is asked to keep them in the arena.
    preds: Option<ArenaPredators>,
}

/// Predators in the arena of a probe. They are the run's own, at the
/// number that gives the arena the home world's predators for its area.
struct ArenaPredators {
    /// The brain that steps them. None for scripted predators, which the
    /// world moves by itself.
    brain: Option<Box<dyn Brain>>,
    /// One genome for each predator of the arena.
    genomes: Vec<f32>,
    states: Vec<f32>,
    obs: Vec<f32>,
    out: Vec<f32>,
    keys: Vec<Key>,
    live: Vec<u32>,
    /// Creatures caught over the whole probe run.
    caught: u64,
    /// How many predators would keep the home world's number for the
    /// arena's area. The arena holds at most `MAX_ARENA_PREDATORS`.
    wanted: usize,
}

/// The most predators an arena holds. Every predator looks at every other
/// one on each tick, so the cost grows with the square of their number.
pub const MAX_ARENA_PREDATORS: usize = 1024;

impl OperantProbe {
    pub fn new(cfg: &Config, brain: &dyn Brain, sample: usize) -> Self {
        Self::build(cfg, brain, sample, None)
    }

    /// The same probe with the run's predators in the arena. `at_home` is
    /// how many predators the run had, and `genomes` holds one genome for
    /// each of them where they have brains (empty for scripted predators).
    /// The arena is larger than the home world, so it gets as many
    /// predators as keep the home world's number for its area, each with
    /// the genome of one of the run's, in turn.
    ///
    /// With predators the probe loses one of its guarantees. They carry
    /// what happened in the pairing rounds over to the test, so a brain
    /// with no memory no longer scores exactly zero. That is why they are
    /// in the arena only when asked for.
    pub fn with_predators(cfg: &Config, brain: &dyn Brain, sample: usize, at_home: usize, genomes: &[f32]) -> Self {
        Self::build(cfg, brain, sample, Some((at_home.max(1), genomes)))
    }

    /// Predators in the arena, creatures they caught in the last run, and
    /// how many predators the home world's number for this area would be.
    pub fn predators(&self) -> Option<(usize, u64, usize)> {
        self.preds.as_ref().map(|p| (self.world.pred.len(), p.caught, p.wanted))
    }

    fn build(cfg: &Config, brain: &dyn Brain, sample: usize, predators: Option<(usize, &[f32])>) -> Self {
        let s = sample;
        // One square patch per creature, wide enough that a creature can
        // neither reach nor see into the next one within a round.
        let cols = (s as f64).sqrt().ceil() as usize;
        let rows = s.div_ceil(cols);
        let side = 2.0 * (LEASH + cfg.body.max_speed + cfg.body.sense_range + cfg.body.food_radius) + 2.0;
        let mut c = cfg.clone();
        c.population = s;
        c.world.size = [cols as f32 * side, rows as f32 * side];
        c.world.food_count = 2 * s;
        c.world.regrow_ticks = 1 << 30;
        c.world.cue_reliability = 1.0;
        c.world.switch_every = 0;
        // The arena is one place with one good food, whatever the home world.
        c.world.regions = 1;
        c.world.regrow_in_region = false;
        c.world.barrier_leak = 1.0;
        // And it has food that is always shown, no walls and no nests.
        c.world.food_shown_ticks = 0;
        c.world.food_hidden_ticks = 0;
        c.world.walls = 0;
        c.world.wall_length = 4.0;
        c.world.nest_radius = 0.0;
        c.world.held_ticks = 0;
        c.world.pockets = false;
        c.world.pocket_hand = false;
        c.world.nest_sites = 0;
        c.world.nest_clear = 0.0;
        c.log.region_crossings = false;
        // The arena says which cue pays. A diet belongs to the home world.
        c.genome.diet = false;
        c.predators.count = 0;
        let mut preds = None;
        if let Some((at_home, genomes)) = predators {
            // As many predators for the arena's area as the home world has for its own.
            let area = (c.world.size[0] * c.world.size[1]) as f64 / (cfg.world.size[0] * cfg.world.size[1]) as f64;
            let wanted = ((at_home as f64 * area).round() as usize).max(1);
            let count = wanted.min(MAX_ARENA_PREDATORS);
            c.predators = cfg.predators.clone();
            c.predators.count = count;
            if let Some(l) = &mut c.predators.living {
                l.slots = count;
            }
            let brained = cfg.predators.evolved || cfg.predators.living.is_some();
            let pb = brained.then(|| brain::build(&if cfg.predators.living.is_some() { cfg.pred_brain_cfg() } else { cfg.clone() }, &crate::body::Body::new(cfg).layout));
            let (g, st, ob) = pb.as_ref().map_or((0, 0, 0), |b| (b.layout().genome_len, b.layout().state_len, b.layout().obs));
            let own: Vec<f32> = if g == 0 || genomes.len() < g { Vec::new() } else { (0..count).flat_map(|p| genomes[(p % (genomes.len() / g)) * g..(p % (genomes.len() / g) + 1) * g].iter().copied()).collect() };
            preds = Some(ArenaPredators {
                brain: if own.is_empty() { None } else { pb },
                genomes: own,
                states: vec![0.0; count * st],
                obs: vec![0.0; count * ob],
                out: vec![0.0; count * crate::body::ACT],
                keys: (0..count as u64).map(|p| Key(0x7072_6564_6174_6f72).derive(p)).collect(),
                live: Vec::with_capacity(count),
                caught: 0,
                wanted,
            });
        }
        let world = World::new(&c);
        let mut angle = TEST_ANGLE;
        let mut gap = f32::MAX;
        for &a in world.body.layout.ray_angle.iter().filter(|&&a| a > 0.0) {
            if (a - TEST_ANGLE).abs() < gap - 1e-4 {
                gap = (a - TEST_ANGLE).abs();
                angle = a;
            }
        }
        let (test_sin, test_cos) = crate::detmath::sin_cos(angle as f64);
        OperantProbe {
            states: vec![0.0; s * brain.layout().state_len],
            keys: vec![Key(0); s],
            cx: (0..s).map(|i| ((i % cols) as f32 + 0.5) * side).collect(),
            cy: (0..s).map(|i| ((i / cols) as f32 + 0.5) * side).collect(),
            choice: vec![0; s],
            min_d2: vec![[0.0; 2]; s],
            index: vec![0.0; s],
            shift: vec![0.0; s],
            bias: vec![0.0; s],
            lesion: brain::Lesion::None,
            rounds: ROUNDS,
            chosen: vec![0; s],
            tally: [0.0; 3],
            sampled: 0.0,
            picked: vec![[0; 2]; s],
            closer0: vec![[0.0; 2]; s],
            stop: Vec::with_capacity(s),
            sorted: vec![0.0; s],
            e_start: micro(cfg.energy.start),
            bites: cfg.world.food_bites.max(1),
            cost_neuron: micro(cfg.brain.cost_per_neuron),
            cost_synapse: micro(cfg.brain.cost_per_synapse),
            test_sin: test_sin as f32,
            test_cos: test_cos as f32,
            world,
            s,
            preds,
        }
    }

    /// Let the predators of the arena think, where they have brains. Call
    /// after the creatures have sensed and before the world moves.
    fn think_predators(&mut self) {
        let Some(p) = &mut self.preds else { return };
        let Some(brain) = &p.brain else { return };
        p.live.clear();
        p.live.extend((0..self.world.pred.len() as u32).filter(|&k| self.world.pred_alive[k as usize]));
        self.world.sense_predators(&mut p.obs);
        brain.step(&mut p.states, &p.live, &p.obs, &mut p.out);
        for (k, a) in p.out.chunks_exact(crate::body::ACT).enumerate() {
            self.world.pred_act[k] = [a[0], a[1]];
        }
    }

    pub fn sample(&self) -> usize {
        self.s
    }

    /// Stand every creature at its start point with a fresh body, and put
    /// its two foods out. `side` 0 puts cue 0 on the left.
    fn arrange(&mut self, side: u8) {
        for i in 0..self.s {
            let (cx, cy) = (self.cx[i], self.cy[i]);
            let fx = cx + TEST_DIST * self.test_cos;
            self.world.set_food(2 * i, fx, cy + TEST_DIST * self.test_sin, side, self.bites);
            self.world.set_food(2 * i + 1, fx, cy - TEST_DIST * self.test_sin, 1 - side, self.bites);
            self.world.stand(i, cx, cy, 1.0, 0.0, self.e_start);
        }
    }

    fn strayed(&self, i: usize) -> bool {
        let w = &self.world;
        let (dx, dy) = w.body.offset(w.x[i], w.y[i], self.cx[i], self.cy[i]);
        dx * dx + dy * dy > LEASH * LEASH
    }

    /// After a `sense` in the test: note how close each creature has come to
    /// each cue, and stop the ones that have reached a food or strayed.
    fn note_choices(&mut self) {
        self.stop.clear();
        let w = &self.world;
        for &i in &w.live {
            let i = i as usize;
            for f in [2 * i, 2 * i + 1] {
                let (dx, dy) = w.body.offset(w.x[i], w.y[i], w.fx[f], w.fy[f]);
                let m = &mut self.min_d2[i][w.ftype[f] as usize];
                *m = m.min(dx * dx + dy * dy);
            }
            if w.touch[i] != NO_FOOD {
                self.choice[i] = 1 + w.ftype[w.touch[i] as usize];
                self.stop.push(i as u32);
            } else if self.strayed(i) {
                self.stop.push(i as u32);
            }
        }
        for k in 0..self.stop.len() {
            self.world.kill(self.stop[k] as usize);
        }
    }

    /// After a tick of a pairing round: stop the creatures that have eaten
    /// an item up or strayed.
    fn end_meals(&mut self) {
        self.stop.clear();
        let w = &self.world;
        for &i in &w.live {
            let i = i as usize;
            if w.famount[2 * i] == 0 || w.famount[2 * i + 1] == 0 || self.strayed(i) {
                self.stop.push(i as u32);
            }
        }
        for k in 0..self.stop.len() {
            self.world.kill(self.stop[k] as usize);
        }
    }

    /// One trial for the whole sample. `good` is the cue that pays, or None
    /// for the innate-bias trial, which has no pairing. `s_pair` is the side
    /// arrangement of the last pairing round and `s_test` that of the test.
    fn trial(&mut self, brain: &dyn Brain, genomes: &[f32], good: Option<u8>, s_pair: u8, s_test: u8) {
        brain.develop(genomes, &self.keys, &mut self.states);
        if self.lesion != brain::Lesion::None {
            let l = brain.layout();
            for st in self.states.chunks_exact_mut(l.state_len) {
                l.lesion(st, &self.lesion);
            }
        }
        let g = good.unwrap_or(0);
        self.world.reset(Key(0), g, g);
        // The predators of the arena start every trial afresh too.
        if let Some(p) = &mut self.preds {
            if let Some(b) = &p.brain {
                b.develop(&p.genomes, &p.keys, &mut p.states);
            }
        }
        self.world.charge_brains(brain, &self.states, self.cost_neuron, self.cost_synapse);
        if good.is_some() {
            for r in 0..self.rounds {
                self.arrange((s_pair + ((self.rounds - 1 - r) % 2) as u8) % 2);
                for _ in 0..ROUND_TICKS {
                    if self.world.live.is_empty() {
                        break;
                    }
                    self.world.sense();
                    brain.step(&mut self.states, &self.world.live, &self.world.obs, &mut self.world.act);
                    self.think_predators();
                    self.world.act_and_settle();
                    self.end_meals();
                }
            }
            for i in 0..self.s {
                self.sampled += (self.world.good_bites[i] + self.world.bad_bites[i] > 0) as u8 as f64;
            }
        }
        self.arrange(s_test);
        self.choice.fill(0);
        self.min_d2.fill([f32::MAX; 2]);
        for _ in 0..TEST_TICKS {
            if self.world.live.is_empty() {
                break;
            }
            self.world.sense();
            self.note_choices();
            brain.step(&mut self.states, &self.world.live, &self.world.obs, &mut self.world.act);
            self.think_predators();
            self.world.act_and_settle();
        }
        self.world.sense();
        self.note_choices();
        if let Some(p) = &mut self.preds {
            p.caught += self.world.caught as u64;
        }
    }

    /// Probe `sample` genomes. `bad_bite` is what a bad bite costs in the
    /// run's world now, in energy units. Results are left in `index`,
    /// `shift` and `bias`.
    pub fn run(&mut self, brain: &dyn Brain, genomes: &[f32], key: Key, bad_bite: f64) {
        assert_eq!(genomes.len(), self.s * brain.layout().genome_len);
        for (i, k) in self.keys.iter_mut().enumerate() {
            *k = key.derive(i as u64);
        }
        self.world.set_bad_bite(bad_bite);
        self.index.fill(0.0);
        self.shift.fill(0.0);
        self.bias.fill(0.0);
        self.chosen.fill(0);
        self.tally = [0.0; 3];
        self.sampled = 0.0;
        if let Some(p) = &mut self.preds {
            p.caught = 0;
        }
        let sep = 2.0 * TEST_DIST * self.test_sin;
        for s_pair in 0..2u8 {
            for s_test in 0..2u8 {
                // The two good cues are scored as a difference per creature,
                // so identical behaviour gives exactly zero.
                for good in 0..2u8 {
                    self.trial(brain, genomes, Some(good), s_pair, s_test);
                    for i in 0..self.s {
                        let d = self.min_d2[i];
                        self.picked[i][good as usize] = self.choice[i];
                        self.closer0[i][good as usize] = ((d[1].sqrt() - d[0].sqrt()) / sep).clamp(-1.0, 1.0);
                        self.chosen[i] += (self.choice[i] != 0) as u32;
                        // Chose the cue that was good, and chose the cue that was bad.
                        self.tally[0] += (self.choice[i] == 1 + good) as u8 as f64;
                        self.tally[1] += (self.choice[i] == 2 - good) as u8 as f64;
                    }
                }
                for i in 0..self.s {
                    // For each cue: chosen when it was good, minus chosen when
                    // it was bad. `picked` is 1 for cue 0 and 2 for cue 1.
                    let p = self.picked[i];
                    let is = |v: u8, c: u8| (v == c) as u8 as f32;
                    self.index[i] += 0.125 * (is(p[0], 1) - is(p[1], 1) + is(p[1], 2) - is(p[0], 2));
                    self.shift[i] += 0.125 * (self.closer0[i][0] - self.closer0[i][1]);
                }
            }
        }
        for side in 0..2u8 {
            self.trial(brain, genomes, None, side, side);
            for i in 0..self.s {
                self.bias[i] += 0.5 * ((self.choice[i] == 1) as u8 as f32 - (self.choice[i] == 2) as u8 as f32);
                self.tally[2] += (self.choice[i] != 0) as u8 as f64;
            }
        }
    }

    pub fn score(&mut self) -> ProbeScore {
        let n = self.s as f64;
        let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / n;
        self.sorted.copy_from_slice(&self.index);
        self.sorted.sort_unstable_by(|a, b| a.total_cmp(b));
        let mid = self.s / 2;
        let median = if self.s % 2 == 1 { self.sorted[mid] as f64 } else { (self.sorted[mid - 1] as f64 + self.sorted[mid] as f64) * 0.5 };
        ProbeScore {
            index_mean: mean(&self.index),
            index_median: median,
            shift_mean: mean(&self.shift),
            bias_mean: mean(&self.bias),
            choice_rate: self.chosen.iter().map(|&c| c as f64).sum::<f64>() / (8.0 * n),
            after_good: (self.tally[0] - 2.0 * self.tally[2]) / (8.0 * n),
            after_bad: (2.0 * self.tally[2] - self.tally[1]) / (8.0 * n),
            sampled: self.sampled / (8.0 * n),
        }
    }
}
