//! The learning probe (version learning-v1).
//!
//! A cue is paired with good or bad food, then offered again next to the
//! other cue. The score is the shift in preference caused by the pairing.
//!
//! The probe runs in its own arena with its own brain states and keys. It
//! reads genomes and writes scores. Nothing it does can reach the home
//! world, so creatures cannot be selected to pass it.
//!
//! One trial, for cue X with valence good or bad:
//!   pairing  the creature is held still with food of cue X in reach, straight
//!            ahead. Bites are delivered on a fixed schedule and arrive through
//!            the normal inside senses (energy, change in energy, taste, damage).
//!   delay    the arena is empty and the inside senses are reset to neutral,
//!            so the test starts from the same sensations whatever was paired.
//!   test     cue X and the other cue sit left and right ahead, at equal
//!            distance. The creature moves freely. Nothing is paid out. The
//!            first food it reaches is its choice.
//!
//! Eight trials per creature: X in {cue 0, cue 1} x valence x side.
//!   learning index = P(choose X | X was good) - P(choose X | X was bad)
//!   learning shift = the same contrast on a graded measure, how much closer
//!                    the creature got to X than to the other cue
//!   innate bias    = P(choose cue 0) - P(choose cue 1) with no pairing at all
//!
//! A brain with no memory behaves identically in every test phase, so its
//! index and shift are exactly zero.

use crate::body::{decode_action, Body, ACT, NO_FOOD};
use crate::brain::{self, Brain};
use crate::config::{micro, Config, MICRO};
use crate::evolve::Run;
use crate::key::{tag, Key};
use serde::Serialize;
use std::sync::Arc;

pub const VERSION: &str = "learning-v1";
const PAIR_TICKS: u32 = 24;
const BITE_EVERY: u32 = 3;
const PAIR_DIST: f32 = 0.4;
const DELAY_TICKS: u32 = 8;
const TEST_TICKS: u32 = 40;
const TEST_DIST: f32 = 4.0;
/// The test foods sit on the vision ray closest to this angle off the
/// heading, so both are in view when the test starts.
const TEST_ANGLE: f32 = 0.5236;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ProbeScore {
    pub index_mean: f64,
    pub index_median: f64,
    pub shift_mean: f64,
    pub bias_mean: f64,
    /// Share of test phases in which a food was reached.
    pub choice_rate: f64,
    /// The index split in two, against the untaught choice:
    /// how much more often a cue is chosen after it came with good food,
    /// and how much less often after it came with bad food.
    /// `index_mean` is their sum.
    pub after_good: f64,
    pub after_bad: f64,
    /// Share of pairings in which the creature took at least one bite.
    /// Always 1 in learning-v1, where the bites are delivered.
    pub sampled: f64,
}

pub struct LearningProbe {
    body: Body,
    s: usize,
    states: Vec<f32>,
    obs: Vec<f32>,
    act: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    hx: Vec<f32>,
    hy: Vec<f32>,
    live: Vec<u32>,
    keys: Vec<Key>,
    choice: Vec<u8>,
    min_d2: Vec<[f32; 2]>,
    pub index: Vec<f32>,
    pub shift: Vec<f32>,
    pub bias: Vec<f32>,
    /// A part of every brain to switch off for this probe run.
    pub lesion: brain::Lesion,
    /// Two settings that are only changed to study the probe itself: the
    /// cost of a bad bite in micro-units, in place of the config's, and the
    /// length of the delay. Left alone, the probe is learning-v1.
    pub bad: Option<i64>,
    pub delay: u32,
    chosen: Vec<u32>,
    /// Times the paired cue was chosen after good and after bad pairings,
    /// and times either cue was chosen with no pairing.
    tally: [f64; 3],
    good_chose: Vec<f32>,
    good_closer: Vec<f32>,
    sorted: Vec<f32>,
    e_start: i64,
    e_bite: i64,
    e_bad: i64,
    inv_e_ref: f32,
    inv_bite: f32,
    taste_decay: f32,
    test_sin: f32,
    test_cos: f32,
}

impl LearningProbe {
    pub fn new(cfg: &Config, brain: &dyn Brain, sample: usize) -> Self {
        let body = Body::new(cfg);
        let s = sample;
        let mut angle = TEST_ANGLE;
        let mut gap = f32::MAX;
        for &a in body.layout.ray_angle.iter().filter(|&&a| a > 0.0) {
            if (a - TEST_ANGLE).abs() < gap - 1e-4 {
                gap = (a - TEST_ANGLE).abs();
                angle = a;
            }
        }
        let (test_sin, test_cos) = crate::detmath::sin_cos(angle as f64);
        LearningProbe {
            taste_decay: cfg.body.taste_decay,
            test_sin: test_sin as f32,
            test_cos: test_cos as f32,
            states: vec![0.0; s * brain.layout().state_len],
            obs: vec![0.0; s * body.layout.len],
            act: vec![0.0; s * ACT],
            x: vec![0.0; s],
            y: vec![0.0; s],
            hx: vec![1.0; s],
            hy: vec![0.0; s],
            live: (0..s as u32).collect(),
            keys: vec![Key(0); s],
            choice: vec![0; s],
            min_d2: vec![[0.0; 2]; s],
            lesion: brain::Lesion::None,
            bad: None,
            delay: DELAY_TICKS,
            index: vec![0.0; s],
            shift: vec![0.0; s],
            bias: vec![0.0; s],
            chosen: vec![0; s],
            tally: [0.0; 3],
            good_chose: vec![0.0; s],
            good_closer: vec![0.0; s],
            sorted: vec![0.0; s],
            e_start: micro(cfg.energy.start),
            e_bite: micro(cfg.world.bite_energy),
            e_bad: micro(cfg.world.bad_bite_energy),
            inv_e_ref: (1.0 / (2.0 * cfg.energy.start * MICRO)) as f32,
            inv_bite: (1.0 / (cfg.world.bite_energy * MICRO)) as f32,
            body,
            s,
        }
    }

    pub fn sample(&self) -> usize {
        self.s
    }

    /// Sense for every creature against a shared list of food, and feed the
    /// given inside senses. Returns nothing; touches go to `self.choice`
    /// when `track` is set.
    fn sense(&mut self, fx: &[f32], fy: &[f32], ft: &[u8], inside: [f32; 4], track: bool) {
        let o_n = self.body.layout.len;
        let at = self.body.layout.inside;
        let fid = [0u32, 1];
        let mut s = self.body.sense();
        for i in 0..self.s {
            self.body.begin(&mut s);
            self.body.scan(self.x[i], self.y[i], self.hx[i], self.hy[i], fx, fy, ft, &fid[..fx.len()], &mut s);
            let row = &mut self.obs[i * o_n..(i + 1) * o_n];
            self.body.finish(&mut s, row);
            row[at..at + 4].copy_from_slice(&inside);
            if track {
                for f in 0..fx.len() {
                    let (dx, dy) = self.body.offset(self.x[i], self.y[i], fx[f], fy[f]);
                    let d2 = dx * dx + dy * dy;
                    let m = &mut self.min_d2[i][ft[f] as usize];
                    *m = m.min(d2);
                }
                if self.choice[i] == 0 && s.touch != NO_FOOD {
                    self.choice[i] = 1 + ft[s.touch as usize];
                }
            }
        }
    }

    /// One trial for the whole sample. `pairing` is (cue, good?) or None for
    /// the innate-bias trial. `side` 0 puts cue 0 on the left.
    fn trial(&mut self, brain: &dyn Brain, genomes: &[f32], pairing: Option<(u8, bool)>, side: u8) {
        brain.develop(genomes, &self.keys, &mut self.states);
        if self.lesion != brain::Lesion::None {
            let l = brain.layout();
            for st in self.states.chunks_exact_mut(l.state_len) {
                l.lesion(st, &self.lesion);
            }
        }
        let (cx, cy) = (self.body.w * 0.5, self.body.h * 0.5);
        self.x.fill(cx);
        self.y.fill(cy);
        self.hx.fill(1.0);
        self.hy.fill(0.0);
        let neutral = [(self.e_start as f32 * self.inv_e_ref).min(2.0), 0.0, 0.0, 0.0];
        if let Some((cue, good)) = pairing {
            let (fx, fy, ft) = ([cx + PAIR_DIST], [cy], [cue]);
            let mut energy = self.e_start;
            let mut inside = neutral;
            let e_bad = self.bad.unwrap_or(self.e_bad);
            for t in 0..PAIR_TICKS {
                self.sense(&fx, &fy, &ft, inside, false);
                brain.step(&mut self.states, &self.live, &self.obs, &mut self.act);
                let bite = t % BITE_EVERY == 0;
                let delta = if !bite { 0 } else if good { self.e_bite } else { -e_bad.min(energy) };
                energy += delta;
                // Taste and damage linger exactly as they do in the home world.
                inside = [
                    (energy as f32 * self.inv_e_ref).min(2.0),
                    (delta as f32 * self.inv_bite).clamp(-2.0, 2.0),
                    if bite && good { 1.0 } else { inside[2] * self.taste_decay },
                    if bite && !good { 1.0 } else { inside[3] * self.taste_decay },
                ];
            }
        }
        for _ in 0..self.delay {
            self.sense(&[], &[], &[], neutral, false);
            brain.step(&mut self.states, &self.live, &self.obs, &mut self.act);
        }
        let fx = [cx + TEST_DIST * self.test_cos; 2];
        let fy = [cy + TEST_DIST * self.test_sin, cy - TEST_DIST * self.test_sin];
        let ft = [side, 1 - side];
        self.choice.fill(0);
        self.min_d2.fill([f32::MAX; 2]);
        for _ in 0..TEST_TICKS {
            self.sense(&fx, &fy, &ft, neutral, true);
            brain.step(&mut self.states, &self.live, &self.obs, &mut self.act);
            for i in 0..self.s {
                if self.choice[i] != 0 {
                    continue;
                }
                let (turn, thrust, _) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
                self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
            }
        }
        self.sense(&fx, &fy, &ft, neutral, true);
    }

    /// Probe `sample` genomes. Results are left in `index`, `shift`, `bias`.
    pub fn run(&mut self, brain: &dyn Brain, genomes: &[f32], key: Key) {
        assert_eq!(genomes.len(), self.s * brain.layout().genome_len);
        for (i, k) in self.keys.iter_mut().enumerate() {
            *k = key.derive(i as u64);
        }
        self.index.fill(0.0);
        self.shift.fill(0.0);
        self.bias.fill(0.0);
        self.chosen.fill(0);
        self.tally = [0.0; 3];
        let sep = 2.0 * TEST_DIST * self.test_sin;
        for cue in 0..2u8 {
            for side in 0..2u8 {
                // The two valences are scored as a difference per creature,
                // so identical behaviour gives exactly zero.
                self.trial(brain, genomes, Some((cue, true)), side);
                for i in 0..self.s {
                    let d = self.min_d2[i];
                    self.good_chose[i] = (self.choice[i] == 1 + cue) as u8 as f32;
                    self.tally[0] += self.good_chose[i] as f64;
                    self.good_closer[i] = ((d[1 - cue as usize].sqrt() - d[cue as usize].sqrt()) / sep).clamp(-1.0, 1.0);
                    self.chosen[i] += (self.choice[i] != 0) as u32;
                }
                self.trial(brain, genomes, Some((cue, false)), side);
                for i in 0..self.s {
                    let d = self.min_d2[i];
                    let chose = (self.choice[i] == 1 + cue) as u8 as f32;
                    let closer = ((d[1 - cue as usize].sqrt() - d[cue as usize].sqrt()) / sep).clamp(-1.0, 1.0);
                    self.tally[1] += chose as f64;
                    self.index[i] += 0.25 * (self.good_chose[i] - chose);
                    self.shift[i] += 0.125 * (self.good_closer[i] - closer);
                    self.chosen[i] += (self.choice[i] != 0) as u32;
                }
            }
        }
        for side in 0..2u8 {
            self.trial(brain, genomes, None, side);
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
            after_good: (self.tally[0] - self.tally[2]) / (4.0 * n),
            after_bad: (self.tally[2] - self.tally[1]) / (4.0 * n),
            sampled: 1.0,
        }
    }
}

/// The learning probe of either version, behind one set of calls.
pub enum Learning {
    V1(Box<LearningProbe>),
    V2(Box<crate::probe2::OperantProbe>),
}

impl Learning {
    pub fn new(cfg: &Config, brain: &dyn Brain, sample: usize, version: u32) -> Self {
        match version {
            2 => Learning::V2(Box::new(crate::probe2::OperantProbe::new(cfg, brain, sample))),
            _ => Learning::V1(Box::new(LearningProbe::new(cfg, brain, sample))),
        }
    }
    /// The second learning probe with the run's predators in its arena.
    /// See `OperantProbe::with_predators`. The first probe holds a
    /// creature still and has no world for a predator to be in.
    pub fn with_predators(cfg: &Config, brain: &dyn Brain, sample: usize, version: u32, at_home: usize, genomes: &[f32]) -> Result<Self, String> {
        if version != 2 {
            return Err("the run's predators can be kept in the second learning probe only. The first holds a creature still and has no world for them".into());
        }
        Ok(Learning::V2(Box::new(crate::probe2::OperantProbe::with_predators(cfg, brain, sample, at_home, genomes))))
    }
    /// Predators in the arena, creatures they caught in the last run, and
    /// the number that would keep the home world's for the arena's area.
    /// None for a probe without predators.
    pub fn predators(&self) -> Option<(usize, u64, usize)> {
        match self {
            Learning::V1(_) => None,
            Learning::V2(p) => p.predators(),
        }
    }
    pub fn version(&self) -> &'static str {
        match self {
            Learning::V1(_) => VERSION,
            Learning::V2(_) => crate::probe2::VERSION,
        }
    }
    pub fn sample(&self) -> usize {
        match self {
            Learning::V1(p) => p.sample(),
            Learning::V2(p) => p.sample(),
        }
    }
    /// `bad_bite` is what a bad bite costs in the run's world now, in energy
    /// units. Version 1 does not use it: it takes the cost from the config.
    pub fn run(&mut self, brain: &dyn Brain, genomes: &[f32], key: Key, bad_bite: f64) {
        match self {
            Learning::V1(p) => p.run(brain, genomes, key),
            Learning::V2(p) => p.run(brain, genomes, key, bad_bite),
        }
    }
    pub fn score(&mut self) -> ProbeScore {
        match self {
            Learning::V1(p) => p.score(),
            Learning::V2(p) => p.score(),
        }
    }
    pub fn index(&self) -> &[f32] {
        match self {
            Learning::V1(p) => &p.index,
            Learning::V2(p) => &p.index,
        }
    }
    pub fn shift(&self) -> &[f32] {
        match self {
            Learning::V1(p) => &p.shift,
            Learning::V2(p) => &p.shift,
        }
    }
    pub fn set_lesion(&mut self, lesion: brain::Lesion) {
        match self {
            Learning::V1(p) => p.lesion = lesion,
            Learning::V2(p) => p.lesion = lesion,
        }
    }
}

/// Result of checking the probe against agents whose score is known.
#[derive(Clone, Debug, Serialize)]
pub struct Calibration {
    pub probe: &'static str,
    pub agents: usize,
    pub oracle: ProbeScore,
    pub random: ProbeScore,
    /// Standard error of the random agents' mean index.
    pub random_index_sem: f64,
    pub reflex: ProbeScore,
    pub reflex_max_abs_index: f64,
    pub reflex_max_abs_shift: f64,
    pub oracle_passes: bool,
    pub random_at_chance: bool,
    pub reflex_is_zero: bool,
    pub pass: bool,
}

fn with_arch(cfg: &Config, arch: &str) -> Config {
    let mut c = cfg.clone();
    c.brain.architecture = arch.into();
    c
}

fn probe_agents(cfg: &Config, arch: &str, n: usize, sigma: f32) -> Learning {
    let c = with_arch(cfg, arch);
    let body = Body::new(&c);
    let b = brain::build(&c, &body.layout);
    let g = b.layout().genome_len;
    let key = cfg.root_key(0).derive(tag::CALIB);
    let mut genomes = vec![0.0f32; n * g];
    let zero = vec![0.0f32; g];
    for (i, row) in genomes.chunks_exact_mut(g).enumerate() {
        key.derive(i as u64).stream().add_gauss(&zero, sigma, row);
    }
    let mut p = Learning::new(&c, b.as_ref(), n, cfg.probe.version);
    p.run(b.as_ref(), &genomes, key.derive(u64::MAX), cfg.bad_bite_at(u32::MAX));
    p
}

/// The doc's rule 3: a hand-coded agent should pass and a random agent
/// should score at chance. Also checks that reflex brains score zero.
/// The probe version is the config's `probe.version`.
pub fn calibrate(cfg: &Config, agents: usize) -> Calibration {
    let mut oracle = probe_agents(cfg, "oracle", 8, 0.0);
    let mut random = probe_agents(cfg, "random", agents, 0.0);
    let mut reflex = probe_agents(cfg, "reflex", agents, 1.0);
    let (o, r, x) = (oracle.score(), random.score(), reflex.score());
    let n = agents as f64;
    let var = random.index().iter().map(|&v| (v as f64 - r.index_mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let sem = (var / n).sqrt();
    let max_abs = |v: &[f32]| v.iter().fold(0.0f64, |m, &x| m.max(x.abs() as f64));
    let (ri, rs) = (max_abs(reflex.index()), max_abs(reflex.shift()));
    let oracle_passes = o.index_mean == 1.0;
    let random_at_chance = r.index_mean.abs() <= 3.0 * sem + 1e-9 && r.shift_mean.abs() < 0.02;
    let reflex_is_zero = ri == 0.0 && rs == 0.0;
    Calibration {
        probe: oracle.version(),
        agents,
        oracle: o,
        random: r,
        random_index_sem: sem,
        reflex: x,
        reflex_max_abs_index: ri,
        reflex_max_abs_shift: rs,
        oracle_passes,
        random_at_chance,
        reflex_is_zero,
        pass: oracle_passes && random_at_chance && reflex_is_zero,
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct TrainRow {
    pub generation: u32,
    pub best_index: f64,
    pub mean_index: f64,
    pub median_index: f64,
    pub best_shift: f64,
    pub mean_shift: f64,
    pub choice_rate: f64,
}

/// "Train a brain directly on a probe": the same evolutionary optimiser,
/// on the probe version the config names,
/// with the probe score as fitness. This is the upper bound that separates
/// "cannot evolve it" from "cannot do it". Fitness is the learning index,
/// with the graded shift breaking ties.
/// Returns one row per generation, and the last population's genomes,
/// best first.
pub fn train(cfg: &Config, seed: u32, generations: u32, mut each: impl FnMut(&TrainRow)) -> (Vec<TrainRow>, Vec<f32>) {
    let mut c = cfg.clone();
    c.probes.clear();
    let mut run = Run::new(Arc::new(c), seed);
    let n = run.n;
    let mut probe = Learning::new(cfg, run.brain.as_ref(), n, cfg.probe.version);
    // Trained brains meet bad food at its full cost.
    let bad = cfg.bad_bite_at(u32::MAX);
    let mut fitness = vec![0.0f64; n];
    let mut rows = Vec::new();
    for _ in 0..generations {
        probe.run(run.brain.as_ref(), &run.genomes, run.gen_key().derive(tag::PROBE), bad);
        let s = probe.score();
        let (mut bi, mut bs) = (f64::MIN, f64::MIN);
        for i in 0..n {
            fitness[i] = probe.index()[i] as f64 + 1e-3 * probe.shift()[i] as f64;
            bi = bi.max(probe.index()[i] as f64);
            bs = bs.max(probe.shift()[i] as f64);
        }
        let row = TrainRow { generation: run.gen, best_index: bi, mean_index: s.index_mean, median_index: s.index_median, best_shift: bs, mean_shift: s.shift_mean, choice_rate: s.choice_rate };
        each(&row);
        rows.push(row);
        run.rank_by(&fitness);
        if run.gen + 1 == generations {
            let g = run.genome_len();
            let best_first: Vec<f32> = run.ranking().iter().flat_map(|&i| run.genomes[i as usize * g..(i as usize + 1) * g].to_vec()).collect();
            return (rows, best_first);
        }
        run.breed();
    }
    (rows, Vec::new())
}
