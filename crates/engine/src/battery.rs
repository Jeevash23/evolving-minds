//! The rest of the test battery: memory, reversal, detour and homing.
//!
//! Like the learning probe, each runs in its own arena with its own brain
//! states and keys, uses the same body, senses and actions as the home
//! world, and cannot affect survival.
//!
//! **Memory** (memory-v1). A food is shown to one side while the creature
//! is held still. It vanishes. After a delay the creature is released and
//! nothing is in view. The score is whether it goes to where the food was:
//!   memory index = P(goes left | shown left) - P(goes left | shown right)
//! averaged with its mirror image, at each of three delays.
//!
//! **Reversal** (reversal-v1). Cue X is paired with good food and cue Y
//! with bad, and the creature is tested. Then the two swap, and it is
//! paired and tested again four times without its brain being reset.
//!   reversal index = how far it prefers the new good cue, averaged over
//!                    the four tests after the swap
//!   trials to recover = the first test after the swap in which it does
//! Every test is scored against the mirror schedule (Y first, then X), so
//! a brain with no memory scores exactly zero.
//!
//! **Detour** (detour-v1). Food is in view straight ahead, behind a barrier
//! that cannot be seen. Running into it is felt as a bump (the damage
//! sense, with no loss of energy). The creature must go round an end.
//!   detour success = share of trials in which it reaches the food
//!   detour efficiency = shortest way round / distance travelled
//!
//! **Homing** (homing-v1). The creature goes out to a food it can see and
//! bites it. A second food then appears off to one side, and it goes to
//! that and bites it. Then there is nothing in view, and it has a fixed
//! time to get back to where it started. Nothing marks that place, so the
//! only way back is to have kept count of its own turns and steps. The
//! two legs turn the same way or opposite ways, to the left or the right,
//! which gives four trials with different ways home.
//!   homing index = 1 - distance from the start at the end
//!                      / distance from the start when the food vanished
//!   homing success = share of trials that end within one unit of the start
//!   homing outbound = share of trials in which it reached both foods
//! A trial in which it did not reach both foods scores zero.
//!
//! **Side** (side-v1). Where the food was, over a few ticks. The creature
//! is held still. A food is shown to one side for 2 ticks and then hidden.
//! The creature is held for the rest of the delay, then released for 8
//! moves with nothing in view. After each move it scores +1 when it is
//! nearer to where the food was than to the same point mirrored across the
//! line it faced, and -1 when it is nearer to the mirrored point.
//!   side index = mean of that score over the moves, the two sides, two
//!                places and four delays of 1, 3, 5 and 9 ticks
//! A delay is the ticks from the last sight of the food to the first move.
//! Every trial is summed with its mirror image, so whatever a creature
//! does that does not depend on which side the food was on cancels
//! exactly, and a brain with no memory scores exactly zero. Before the
//! trials the creature lives ten turns of shown and hidden food in the
//! arena, and every trial starts from its brain as that life left it. A
//! brain whose memory is in weights that change in life is not the brain
//! it has at birth. The food shown
//! is the type that is good in the run's world in that generation. The
//! same with another food type is the control `side_other`.
//!
//! **Detour-v2 and homing-v2** are in `battery/v2.rs`. They are probes of
//! their own, `detour2` and `homing2`, scored against a control that a
//! brain with no memory cannot beat. The first versions above are as they
//! were.

mod v2;
pub use v2::{calibrate2, Calibration2, VERSIONS2};

use crate::body::{decode_action, Body, ACT, NO_FOOD};
use crate::brain::{self, Brain};
use crate::config::{micro, Config, MICRO};
use crate::key::{tag, Key};
use serde::Serialize;

pub const VERSIONS: [&str; 4] = ["memory-v1", "reversal-v1", "detour-v1", "homing-v1"];
pub const DELAYS: [u32; 3] = [4, 16, 48];
const CUE_TICKS: u32 = 12;
const GO_TICKS: u32 = 30;
const DIST: f32 = 4.0;
const SIDE_ANGLE: f32 = 0.5236;
const PAIR_TICKS: u32 = 12;
const BITE_EVERY: u32 = 3;
const PAIR_DIST: f32 = 0.4;
const SWAPS: usize = 4;
const WALL_AT: f32 = 2.5;
const FOOD_AT: f32 = 5.0;
const WALLS: [(f32, f32); 2] = [(-3.0, 1.0), (-1.0, 3.0)];
const DETOUR_TICKS: u32 = 120;
const LEG2: f32 = 3.0;
const HOME_TICKS: u32 = 40;
const HOME_R: f32 = 1.0;
/// Where the trials of a probe start from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// From birth, as every probe but side always did.
    Newborn,
    /// From the brain as the side probe's short life left it
    /// (`probe.lived`).
    Lived,
    /// From the brain at an age drawn afresh between zero and this many
    /// ticks (`probe.varied_age`).
    Varied(u32),
    /// From the brain at exactly this age, in the same kind of life as
    /// `Varied`. Zero is a newborn. For reading a population at one age.
    Age(u32),
}

impl Start {
    /// The start a config asks for.
    pub fn of(cfg: &Config) -> Start {
        if cfg.probe.varied_age > 0 {
            Start::Varied(cfg.probe.varied_age)
        } else if cfg.probe.lived {
            Start::Lived
        } else {
            Start::Newborn
        }
    }
    pub fn name(&self) -> String {
        match self {
            Start::Newborn => "newborn".into(),
            Start::Lived => "lived".into(),
            Start::Varied(_) => "varied".into(),
            Start::Age(n) => format!("age:{n}"),
        }
    }
    fn aged(&self) -> bool {
        matches!(self, Start::Varied(_) | Start::Age(_))
    }
}

/// A part of a probe in which every brain's learning rates are set to
/// zero, to see what the weights that change in life were doing. A reading
/// of a saved population, for `em probe score`. A brain with no learning
/// rates scores the same with it and without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlasticityOff {
    /// In the life before the trials, and on again in the trials. The
    /// brain's activity ages and its weights stay as they were born.
    Life,
    /// In the trials, after a life with plasticity on. The weights are
    /// those of the brain's age and nothing can be written into them.
    Trials,
}

/// Ages a start of varied age draws for one run of the battery. The first
/// is always zero, a newborn.
pub const VARIED_AGES: usize = 8;
/// The bound of `@varied` in a list of probes when nothing else gives one.
pub const VARIED_BOUND: u32 = 100;
/// A branch of a key that no creature's own key is on.
const LIFE_KEY: u64 = u64::MAX - 1;

/// The side probe. A delay is the ticks from the last sight of the food to
/// the first move, so with a delay of 1 the creature moves on the first
/// tick of the dark.
pub const SIDE_VERSION: &str = "side-v1";
pub const SIDE_DELAYS: [u32; 4] = [1, 3, 5, 9];
/// Turns of shown and hidden food lived before the trials.
const SIDE_LIFE: u32 = 10;
const SIDE_LEAD: u32 = 3;
const SIDE_SHOWN: u32 = 2;
const SIDE_MOVES: u32 = 8;
const SIDE_NEAR: f32 = 2.0;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct BatteryScore {
    /// NaN for a probe that was not run.
    pub memory_index: f64,
    pub memory_by_delay: [f64; 3],
    pub reversal_index: f64,
    pub reversal_before_swap: f64,
    pub reversal_trials_to_recover: f64,
    pub detour_success: f64,
    pub detour_efficiency: f64,
    pub detour_open_success: f64,
    pub homing_index: f64,
    pub homing_success: f64,
    pub homing_outbound: f64,
    // The second versions. Left out of a reply when the probe was not
    // run, so the replies of the first four probes read as they did.
    #[serde(skip_serializing_if = "not_run")]
    pub detour2_index: f64,
    #[serde(skip_serializing_if = "not_run")]
    pub detour2_found: f64,
    #[serde(skip_serializing_if = "not_run")]
    pub detour2_success: f64,
    #[serde(skip_serializing_if = "not_run")]
    pub homing2_index: f64,
    #[serde(skip_serializing_if = "not_run")]
    pub homing2_share: f64,
    #[serde(skip_serializing_if = "not_run")]
    pub homing2_success: f64,
    #[serde(skip_serializing_if = "not_run")]
    pub homing2_outbound: f64,
    // The side probe, left out in the same way.
    #[serde(skip_serializing_if = "not_run")]
    pub side_index: f64,
    #[serde(skip_serializing_if = "none_run")]
    pub side_by_delay: [f64; 4],
    #[serde(skip_serializing_if = "not_run")]
    pub side_other: f64,
    #[serde(skip_serializing_if = "not_run")]
    pub side_moved: f64,
}

fn not_run(v: &f64) -> bool {
    v.is_nan()
}

fn none_run(v: &[f64; 4]) -> bool {
    v[0].is_nan()
}

pub struct Battery {
    body: Body,
    s: usize,
    states: Vec<f32>,
    obs: Vec<f32>,
    act: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    hx: Vec<f32>,
    hy: Vec<f32>,
    /// Inside senses per creature: energy, change, taste, damage.
    inside: Vec<[f32; 4]>,
    touch: Vec<u32>,
    live: Vec<u32>,
    keys: Vec<Key>,
    /// What each creature reached first in the current test (0 nothing).
    choice: Vec<u8>,
    path: Vec<f32>,
    neutral: [f32; 4],
    e_start: i64,
    e_bite: i64,
    e_bad: i64,
    inv_e_ref: f32,
    inv_bite: f32,
    taste_decay: f32,
    side: (f32, f32),
    // Per-creature results.
    pub memory: Vec<[f32; 3]>,
    pub reversal: Vec<f32>,
    pub before_swap: Vec<f32>,
    pub recover: Vec<f32>,
    pub detour: Vec<f32>,
    pub efficiency: Vec<f32>,
    pub open: Vec<f32>,
    pub homing: Vec<f32>,
    pub homed: Vec<f32>,
    pub outbound: Vec<f32>,
    // detour-v2 and homing-v2, per creature.
    pub detour2: Vec<f32>,
    pub found2: Vec<f32>,
    pub success2: Vec<f32>,
    pub homing2: Vec<f32>,
    pub share2: Vec<f32>,
    pub homed2: Vec<f32>,
    pub outbound2: Vec<f32>,
    // The side probe, per creature: the index at each delay, the same
    // score with the other food type, and the share of trials it moved in.
    pub side_at: Vec<[f32; 4]>,
    pub side_other: Vec<f32>,
    pub side_moved: Vec<f32>,
    /// The food type the side probe shows. 0 unless a run sets it to the
    /// type that is good in its world in the generation probed.
    pub cue: u8,
    /// The widest vision ray, as (cos, sin). The turns of homing-v2.
    wide: (f32, f32),
    do_memory: bool,
    do_reversal: bool,
    do_detour: bool,
    do_homing: bool,
    do_detour2: bool,
    do_homing2: bool,
    do_side: bool,
    /// Where the trials start from. `Newborn` and `Lived` leave the side
    /// probe with its own short life. `Varied` and `Age` are for all seven.
    pub start: Start,
    /// The brains as the side probe's short life left them.
    lived_state: Vec<f32>,
    /// With `Varied` or `Age`: the ages of this run of the battery, and
    /// the brains of every creature at each of them.
    ages: Vec<u32>,
    aged: Vec<Vec<f32>>,
    state_len: usize,
    /// Plasticity switched off in a part of the probes, or not at all.
    pub plasticity_off: Option<PlasticityOff>,
    /// Where a brain's state holds its learning rates, and the rates every
    /// creature was born with while a life is lived without them.
    rates: Vec<(usize, usize)>,
    born_rates: Vec<f32>,
    tmp: Vec<Vec<f32>>,
}

impl Battery {
    /// A battery for the probes named in the config, or None if it names
    /// none of these four.
    pub fn new(cfg: &Config, brain: &dyn Brain, sample: usize) -> Option<Battery> {
        let want = |n: &str| cfg.wants_probe(n);
        let probes = PROBES.map(want);
        if !probes.contains(&true) {
            return None;
        }
        Some(Self::with_all(cfg, brain, sample, probes))
    }

    /// `probes` says which of the first four to run: memory, reversal,
    /// detour, homing.
    pub fn with(cfg: &Config, brain: &dyn Brain, s: usize, probes: [bool; 4]) -> Battery {
        Self::with_all(cfg, brain, s, [probes[0], probes[1], probes[2], probes[3], false, false, false])
    }

    /// `probes` says which to run, in the order of `PROBES`.
    pub fn with_all(cfg: &Config, brain: &dyn Brain, s: usize, probes: [bool; 7]) -> Battery {
        let [do_memory, do_reversal, do_detour, do_homing, do_detour2, do_homing2, do_side] = probes;
        let body = Body::new(cfg);
        // The side positions sit on a vision ray, as in the learning probe.
        let mut angle = SIDE_ANGLE;
        let mut gap = f32::MAX;
        for &a in body.layout.ray_angle.iter().filter(|&&a| a > 0.0) {
            if (a - SIDE_ANGLE).abs() < gap - 1e-4 {
                gap = (a - SIDE_ANGLE).abs();
                angle = a;
            }
        }
        let (sin, cos) = crate::detmath::sin_cos(angle as f64);
        let widest = body.layout.ray_angle.iter().copied().fold(0.0f32, f32::max);
        let (wide_sin, wide_cos) = crate::detmath::sin_cos(if widest > 0.0 { widest } else { v2::WIDE_ANGLE } as f64);
        let inv_e_ref = (1.0 / (2.0 * cfg.energy.start * MICRO)) as f32;
        let e_start = micro(cfg.energy.start);
        Battery {
            states: vec![0.0; s * brain.layout().state_len],
            obs: vec![0.0; s * body.layout.len],
            act: vec![0.0; s * ACT],
            x: vec![0.0; s],
            y: vec![0.0; s],
            hx: vec![1.0; s],
            hy: vec![0.0; s],
            inside: vec![[0.0; 4]; s],
            touch: vec![NO_FOOD; s],
            live: (0..s as u32).collect(),
            keys: vec![Key(0); s],
            choice: vec![0; s],
            path: vec![0.0; s],
            neutral: [(e_start as f32 * inv_e_ref).min(2.0), 0.0, 0.0, 0.0],
            e_start,
            e_bite: micro(cfg.world.bite_energy),
            e_bad: micro(cfg.world.bad_bite_energy),
            inv_e_ref,
            inv_bite: (1.0 / (cfg.world.bite_energy * MICRO)) as f32,
            taste_decay: cfg.body.taste_decay,
            side: (DIST * cos as f32, DIST * sin as f32),
            memory: vec![[0.0; 3]; s],
            reversal: vec![0.0; s],
            before_swap: vec![0.0; s],
            recover: vec![0.0; s],
            detour: vec![0.0; s],
            efficiency: vec![0.0; s],
            open: vec![0.0; s],
            homing: vec![0.0; s],
            homed: vec![0.0; s],
            outbound: vec![0.0; s],
            detour2: vec![0.0; s],
            found2: vec![0.0; s],
            success2: vec![0.0; s],
            homing2: vec![0.0; s],
            share2: vec![0.0; s],
            homed2: vec![0.0; s],
            outbound2: vec![0.0; s],
            side_at: vec![[0.0; 4]; s],
            side_other: vec![0.0; s],
            side_moved: vec![0.0; s],
            cue: 0,
            wide: (wide_cos as f32, wide_sin as f32),
            do_memory,
            do_reversal,
            do_detour,
            do_homing,
            do_detour2,
            do_homing2,
            do_side,
            start: Start::of(cfg),
            lived_state: Vec::new(),
            ages: Vec::new(),
            aged: Vec::new(),
            state_len: brain.layout().state_len,
            plasticity_off: None,
            rates: brain.layout().rates.clone(),
            born_rates: Vec::new(),
            tmp: vec![vec![0.0; s]; SWAPS + 1],
            body,
            s,
        }
    }

    pub fn sample(&self) -> usize {
        self.s
    }

    fn centre(&self) -> (f32, f32) {
        (self.body.w * 0.5, self.body.h * 0.5)
    }

    /// Put every creature back at the centre, facing along +x, feeling
    /// nothing in particular. Brains are left as they are.
    fn place(&mut self) {
        let (cx, cy) = self.centre();
        self.x.fill(cx);
        self.y.fill(cy);
        self.hx.fill(1.0);
        self.hy.fill(0.0);
        self.inside.fill(self.neutral);
        self.choice.fill(0);
        self.path.fill(0.0);
    }

    /// Sense the given food and step every brain once.
    fn tick(&mut self, brain: &dyn Brain, fx: &[f32], fy: &[f32], ft: &[u8]) {
        let o_n = self.body.layout.len;
        let at = self.body.layout.inside;
        let fid = [0u32, 1];
        let mut s = self.body.sense();
        for i in 0..self.s {
            self.body.begin(&mut s);
            self.body.scan(self.x[i], self.y[i], self.hx[i], self.hy[i], fx, fy, ft, &fid[..fx.len()], &mut s);
            let row = &mut self.obs[i * o_n..(i + 1) * o_n];
            self.body.finish(&mut s, row);
            row[at..at + 4].copy_from_slice(&self.inside[i]);
            self.touch[i] = s.touch;
        }
        brain.step(&mut self.states, &self.live, &self.obs, &mut self.act);
    }

    /// Hold the creature in front of one cue and feed it bites.
    fn pair(&mut self, brain: &dyn Brain, cue: u8, good: bool) {
        let (cx, cy) = self.centre();
        self.place();
        let mut energy = self.e_start;
        for t in 0..PAIR_TICKS {
            self.tick(brain, &[cx + PAIR_DIST], &[cy], &[cue]);
            let bite = t % BITE_EVERY == 0;
            let delta = if !bite { 0 } else if good { self.e_bite } else { -self.e_bad.min(energy) };
            energy += delta;
            let d = self.taste_decay;
            for v in &mut self.inside {
                *v = [(energy as f32 * self.inv_e_ref).min(2.0), (delta as f32 * self.inv_bite).clamp(-2.0, 2.0), if bite && good { 1.0 } else { v[2] * d }, if bite && !good { 1.0 } else { v[3] * d }];
            }
        }
    }

    /// Release the creature for `ticks`. `targets` are the two places a
    /// choice can be made. Food is drawn there only if `shown`.
    fn go(&mut self, brain: &dyn Brain, ticks: u32, targets: [(f32, f32); 2], shown: Option<[u8; 2]>) {
        let r2 = self.body.eat_r2;
        let (fx, fy) = ([targets[0].0, targets[1].0], [targets[0].1, targets[1].1]);
        for _ in 0..ticks {
            match shown {
                Some(ft) => self.tick(brain, &fx, &fy, &ft),
                None => self.tick(brain, &[], &[], &[]),
            }
            for i in 0..self.s {
                if self.choice[i] != 0 {
                    continue;
                }
                let (turn, thrust, _) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
                self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
                for (k, t) in targets.iter().enumerate() {
                    let (dx, dy) = self.body.offset(self.x[i], self.y[i], t.0, t.1);
                    if self.choice[i] == 0 && dx * dx + dy * dy < r2 {
                        self.choice[i] = k as u8 + 1;
                    }
                }
            }
        }
    }

    fn run_memory(&mut self, brain: &dyn Brain, genomes: &[f32]) {
        let (cx, cy) = self.centre();
        let targets = [(cx + self.side.0, cy + self.side.1), (cx + self.side.0, cy - self.side.1)];
        for (d, &delay) in DELAYS.iter().enumerate() {
            for shown in 0..2usize {
                // One age for the two sides, which are scored together.
                self.begin(brain, genomes, 100 + d as u64);
                self.place();
                for _ in 0..CUE_TICKS {
                    self.tick(brain, &[targets[shown].0], &[targets[shown].1], &[0]);
                }
                for _ in 0..delay {
                    self.tick(brain, &[], &[], &[]);
                }
                self.go(brain, GO_TICKS, targets, None);
                // +1 for going where the food was, -1 for the other side.
                // Summed over the two sides, the same behaviour in both
                // cancels exactly.
                for i in 0..self.s {
                    let went_left = (self.choice[i] == 1) as u8 as f32;
                    let went_right = (self.choice[i] == 2) as u8 as f32;
                    let v = if shown == 0 { went_left - went_right } else { went_right - went_left };
                    if shown == 0 {
                        self.tmp[0][i] = v;
                    } else {
                        self.memory[i][d] = 0.5 * (self.tmp[0][i] + v);
                    }
                }
            }
        }
    }

    /// The two places the side probe shows food at: far on the ray the
    /// memory probe uses, and near on the widest ray.
    fn side_places(&self) -> [(f32, f32); 2] {
        [self.side, (SIDE_NEAR * self.wide.0, SIDE_NEAR * self.wide.1)]
    }

    /// Set every brain's learning rates to zero.
    fn rates_off(&mut self) {
        if self.rates.is_empty() {
            return;
        }
        for st in self.states.chunks_exact_mut(self.state_len) {
            for &(at, len) in &self.rates {
                st[at..at + len].fill(0.0);
            }
        }
    }

    /// At the start of a life that is to be lived with plasticity off:
    /// keep the learning rates the brains were born with, and zero them.
    fn life_begins(&mut self) {
        if self.plasticity_off != Some(PlasticityOff::Life) || self.rates.is_empty() {
            return;
        }
        self.born_rates.clear();
        for st in self.states.chunks_exact(self.state_len) {
            for &(at, len) in &self.rates {
                self.born_rates.extend_from_slice(&st[at..at + len]);
            }
        }
        self.rates_off();
    }

    /// Give brains kept from such a life their learning rates back, so
    /// that plasticity is on again in the trials.
    fn rates_back(&self, kept: &mut [f32]) {
        if self.plasticity_off != Some(PlasticityOff::Life) || self.rates.is_empty() {
            return;
        }
        let mut k = 0;
        for st in kept.chunks_exact_mut(self.state_len) {
            for &(at, len) in &self.rates {
                st[at..at + len].copy_from_slice(&self.born_rates[k..k + len]);
                k += len;
            }
        }
    }

    /// A short life from birth, so that a trial need not start from a
    /// newborn brain. Food of the type `cue` is shown and hidden in the
    /// rhythm of the side probe, on one side and then the other, and the
    /// creature moves in the dark. Nothing is eaten. The brains are left
    /// in `lived_state`.
    fn live(&mut self, brain: &dyn Brain, genomes: &[f32]) {
        let (cx, cy) = self.centre();
        let places = self.side_places();
        let cue = self.cue % self.body.layout.types.max(1) as u8;
        let n = self.s;
        brain.develop(genomes, &self.keys, &mut self.states);
        self.life_begins();
        for turn in 0..SIDE_LIFE {
            let place = places[(turn as usize / 2) % places.len()];
            let (tx, ty) = (cx + place.0, cy + if turn % 2 == 0 { place.1 } else { -place.1 });
            self.place();
            for _ in 0..SIDE_SHOWN {
                self.tick(brain, &[tx], &[ty], &[cue]);
            }
            for _ in 0..SIDE_MOVES {
                self.tick(brain, &[], &[], &[]);
                for i in 0..n {
                    let (turn, thrust, _) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
                    self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
                }
            }
        }
        let mut kept = std::mem::take(&mut self.lived_state);
        kept.clear();
        kept.extend_from_slice(&self.states);
        self.rates_back(&mut kept);
        self.lived_state = kept;
    }

    /// A life whose length is not fixed, for `Start::Varied` and
    /// `Start::Age`. Every creature lives from birth to the oldest age of
    /// this run and its brain is kept as it was at each age. The life has
    /// the rhythm of the side probe, food shown for 2 ticks and hidden for
    /// 8, with the place and the side of each showing drawn from the key.
    /// The creature stays where it is: in the dark it senses the same
    /// whether it moves or not, so moving would change nothing in a brain.
    /// `Varied` takes zero and `VARIED_AGES - 1` ages drawn between 1 and
    /// its bound, afresh for every run of the battery.
    fn live_varied(&mut self, brain: &dyn Brain, genomes: &[f32], key: Key) {
        let (cx, cy) = self.centre();
        let places = self.side_places();
        let cue = self.cue % self.body.layout.types.max(1) as u8;
        let lk = key.derive(LIFE_KEY);
        self.ages.clear();
        match self.start {
            Start::Age(n) => self.ages.push(n),
            Start::Varied(bound) => {
                self.ages.push(0);
                for k in 1..VARIED_AGES as u64 {
                    self.ages.push(1 + lk.derive(k).below(bound.max(1)));
                }
            }
            _ => return,
        }
        let last = self.ages.iter().copied().max().unwrap_or(0);
        self.aged.resize(self.ages.len(), Vec::new());
        brain.develop(genomes, &self.keys, &mut self.states);
        self.life_begins();
        self.place();
        let turn = SIDE_SHOWN + SIDE_MOVES;
        for t in 0..=last {
            for k in 0..self.ages.len() {
                if self.ages[k] == t {
                    let mut kept = std::mem::take(&mut self.aged[k]);
                    kept.clear();
                    kept.extend_from_slice(&self.states);
                    self.rates_back(&mut kept);
                    self.aged[k] = kept;
                }
            }
            if t == last {
                break;
            }
            if t % turn < SIDE_SHOWN {
                let w = lk.derive(1000 + (t / turn) as u64).below(4) as usize;
                let place = places[w / 2];
                self.tick(brain, &[cx + place.0], &[cy + if w % 2 == 0 { place.1 } else { -place.1 }], &[cue]);
            } else {
                self.tick(brain, &[], &[], &[]);
            }
        }
    }

    /// The ages of the last run of the battery with `Start::Varied` or
    /// `Start::Age`.
    pub fn ages(&self) -> &[u32] {
        &self.ages
    }

    /// Give every creature its brain at one of the ages of this run. The
    /// age is drawn for the creature and for `unit`, so trials that are
    /// scored against one another, which share a unit, start alike.
    fn pick(&mut self, unit: u64) {
        let (k_n, s_n) = (self.aged.len() as u32, self.state_len);
        for i in 0..self.s {
            let k = if k_n == 1 { 0 } else { self.keys[i].derive(LIFE_KEY).derive(unit).below(k_n) as usize };
            self.states[i * s_n..(i + 1) * s_n].copy_from_slice(&self.aged[k][i * s_n..(i + 1) * s_n]);
        }
    }

    /// Start every brain for a trial of one of the six probes other than
    /// side: from birth, as the short life left it, or at an age drawn
    /// for the creature and the `unit` of trials.
    pub(crate) fn begin(&mut self, brain: &dyn Brain, genomes: &[f32], unit: u64) {
        match self.start {
            Start::Newborn => brain.develop(genomes, &self.keys, &mut self.states),
            Start::Lived => self.states.copy_from_slice(&self.lived_state),
            Start::Varied(_) | Start::Age(_) => self.pick(unit),
        }
        if self.plasticity_off == Some(PlasticityOff::Trials) {
            self.rates_off();
        }
    }

    /// The side probe. See the top of this file.
    fn run_side(&mut self, brain: &dyn Brain) {
        let (cx, cy) = self.centre();
        let places = self.side_places();
        let types = self.body.layout.types.max(1) as u8;
        let cues = [self.cue % types, (self.cue + 1) % types];
        let n = self.s;
        self.side_at.fill([0.0; 4]);
        self.side_other.fill(0.0);
        self.side_moved.fill(0.0);
        let trials = (2 * places.len()) as f32;
        let mut sum = vec![0i32; n];
        // No trial starts from a newborn brain. Every trial starts from
        // the brain as the short life of `live` left it, the same for a
        // trial and for its mirror image.
        let lived = self.lived_state.clone();
        for (c, &cue) in cues.iter().enumerate() {
            for (d, &delay) in SIDE_DELAYS.iter().enumerate() {
                for (at, place) in places.into_iter().enumerate() {
                    for shown in 0..2 {
                        let sy = if shown == 0 { place.1 } else { -place.1 };
                        // Where the food is shown, and that point mirrored
                        // across the line the creature faces.
                        let (tx, ty, my) = (cx + place.0, cy + sy, cy - sy);
                        if self.start.aged() {
                            // The same age for a trial and its mirror image.
                            self.pick(1000 + ((c * SIDE_DELAYS.len() + d) * 2 + at) as u64);
                        } else {
                            self.states.copy_from_slice(&lived);
                        }
                        if self.plasticity_off == Some(PlasticityOff::Trials) {
                            self.rates_off();
                        }
                        self.place();
                        for _ in 0..SIDE_LEAD {
                            self.tick(brain, &[], &[], &[]);
                        }
                        for _ in 0..SIDE_SHOWN {
                            self.tick(brain, &[tx], &[ty], &[cue]);
                        }
                        for _ in 1..delay {
                            self.tick(brain, &[], &[], &[]);
                        }
                        sum.fill(0);
                        for _ in 0..SIDE_MOVES {
                            self.tick(brain, &[], &[], &[]);
                            for i in 0..n {
                                let (turn, thrust, _) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
                                self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
                                // The two distances are worked out the same
                                // way in a trial and in its mirror image, so
                                // the same place scores +1 in one and -1 in
                                // the other, to the bit.
                                let (ax, ay) = self.body.offset(self.x[i], self.y[i], tx, ty);
                                let (bx, by) = self.body.offset(self.x[i], self.y[i], tx, my);
                                let (to_food, to_mirror) = (ax * ax + ay * ay, bx * bx + by * by);
                                sum[i] += (to_mirror > to_food) as i32 - (to_mirror < to_food) as i32;
                            }
                        }
                        for i in 0..n {
                            let v = sum[i] as f32 / SIDE_MOVES as f32;
                            if c == 0 {
                                self.side_at[i][d] += v / trials;
                                self.side_moved[i] += ((self.x[i], self.y[i]) != (cx, cy)) as u8 as f32 / (trials * SIDE_DELAYS.len() as f32);
                            } else {
                                self.side_other[i] += v / (trials * SIDE_DELAYS.len() as f32);
                            }
                        }
                    }
                }
            }
        }
    }

    fn run_reversal(&mut self, brain: &dyn Brain, genomes: &[f32]) {
        let (cx, cy) = self.centre();
        let targets = [(cx + self.side.0, cy + self.side.1), (cx + self.side.0, cy - self.side.1)];
        self.reversal.fill(0.0);
        self.before_swap.fill(0.0);
        // Schedule 0 starts with cue 0 good and swaps to cue 1. Schedule 1
        // is its mirror. `tmp[k]` holds schedule 0's answer at test k.
        for schedule in 0..2u8 {
            // One age for the two schedules, which are scored together.
            self.begin(brain, genomes, 200);
            let (first, second) = (schedule, 1 - schedule);
            for test in 0..=SWAPS {
                let good = if test == 0 { first } else { second };
                self.pair(brain, good, true);
                self.pair(brain, 1 - good, false);
                self.place();
                // Sides alternate from test to test, and are the same in both
                // schedules, so a side habit cancels and cannot pass for a choice.
                let left = test as u8 % 2;
                self.go(brain, GO_TICKS, targets, Some([left, 1 - left]));
                for i in 0..self.s {
                    // Which cue was reached: +1 for the cue that is good
                    // after the swap in schedule 0 (cue 1), -1 for cue 0.
                    let cue = match self.choice[i] {
                        0 => 0.0,
                        c => {
                            let reached = if c == 1 { left } else { 1 - left };
                            if reached == 1 { 1.0 } else { -1.0 }
                        }
                    };
                    if schedule == 0 {
                        self.tmp[test][i] = cue;
                    } else {
                        // Schedule 1 has the cues the other way round, so
                        // the difference is the preference for whatever
                        // is good now, with any fixed habit cancelled.
                        let r = 0.5 * (self.tmp[test][i] - cue);
                        if test == 0 {
                            self.before_swap[i] = -r;
                            self.recover[i] = (SWAPS + 1) as f32;
                        } else {
                            self.reversal[i] += r / SWAPS as f32;
                            if r > 0.0 && self.recover[i] > SWAPS as f32 {
                                self.recover[i] = test as f32;
                            }
                        }
                    }
                }
            }
        }
    }

    fn run_detour(&mut self, brain: &dyn Brain, genomes: &[f32]) {
        let (cx, cy) = self.centre();
        let (fx, fy) = ([cx + FOOD_AT], [cy]);
        self.detour.fill(0.0);
        self.efficiency.fill(0.0);
        self.open.fill(0.0);
        // Trial 0 has no barrier: can it reach the food at all?
        for trial in 0..=WALLS.len() {
            self.begin(brain, genomes, 300 + trial as u64);
            self.place();
            let wall = (trial > 0).then(|| WALLS[trial - 1]);
            let wx = cx + WALL_AT;
            for _ in 0..DETOUR_TICKS {
                self.tick(brain, &fx, &fy, &[0]);
                for i in 0..self.s {
                    if self.choice[i] != 0 {
                        continue;
                    }
                    if self.touch[i] != NO_FOOD {
                        self.choice[i] = 1;
                        continue;
                    }
                    let (turn, thrust, _) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
                    let (ox, oy) = (self.x[i], self.y[i]);
                    self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
                    let mut bump = false;
                    if let Some((lo, hi)) = wall {
                        let (a, b) = (ox - wx, self.x[i] - wx);
                        if (a < 0.0) != (b < 0.0) {
                            // Where the step crosses the barrier's line.
                            let t = a / (a - b);
                            let yc = oy + (self.y[i] - oy) * t - cy;
                            if yc >= lo && yc <= hi {
                                self.x[i] = ox;
                                self.y[i] = oy;
                                bump = true;
                            }
                        }
                    }
                    let (dx, dy) = (self.x[i] - ox, self.y[i] - oy);
                    self.path[i] += (dx * dx + dy * dy).sqrt();
                    self.inside[i][3] = if bump { 1.0 } else { self.inside[i][3] * self.taste_decay };
                }
            }
            for i in 0..self.s {
                let ok = (self.choice[i] == 1) as u8 as f32;
                match wall {
                    None => self.open[i] = ok,
                    Some((lo, hi)) => {
                        // Round the nearer end, then to the edge of the food.
                        let end = lo.abs().min(hi.abs());
                        let leg = (WALL_AT * WALL_AT + end * end).sqrt();
                        let shortest = (2.0 * leg - self.body.eat_r2.sqrt()).max(0.1);
                        self.detour[i] += ok / WALLS.len() as f32;
                        self.efficiency[i] += ok * (shortest / self.path[i].max(shortest)) / WALLS.len() as f32;
                    }
                }
            }
        }
    }

    /// Sense and step every brain once, each creature seeing only its own
    /// food item, if it has one.
    fn tick_each(&mut self, brain: &dyn Brain, food: &[Option<(f32, f32)>]) {
        let o_n = self.body.layout.len;
        let at = self.body.layout.inside;
        let mut s = self.body.sense();
        for i in 0..self.s {
            self.body.begin(&mut s);
            match food[i] {
                Some((fx, fy)) => self.body.scan(self.x[i], self.y[i], self.hx[i], self.hy[i], &[fx], &[fy], &[0], &[0], &mut s),
                None => self.body.scan(self.x[i], self.y[i], self.hx[i], self.hy[i], &[], &[], &[], &[], &mut s),
            }
            let row = &mut self.obs[i * o_n..(i + 1) * o_n];
            self.body.finish(&mut s, row);
            row[at..at + 4].copy_from_slice(&self.inside[i]);
            self.touch[i] = s.touch;
        }
        brain.step(&mut self.states, &self.live, &self.obs, &mut self.act);
    }

    fn run_homing(&mut self, brain: &dyn Brain, genomes: &[f32]) {
        let (cx, cy) = self.centre();
        let (cos, sin) = (self.side.0 / DIST, self.side.1 / DIST);
        let n = self.s;
        self.homing.fill(0.0);
        self.homed.fill(0.0);
        self.outbound.fill(0.0);
        // 0 going to the first food, 1 to the second, 2 going home, 3 done.
        let mut phase = vec![0u8; n];
        let mut timer = vec![0u32; n];
        let mut food: Vec<Option<(f32, f32)>> = vec![None; n];
        let mut far = vec![0.0f32; n];
        let mut energy = vec![0i64; n];
        for trial in 0..4 {
            let first = if trial & 1 == 0 { 1.0 } else { -1.0 };
            let second = if trial & 2 == 0 { 1.0 } else { -1.0 };
            self.begin(brain, genomes, 400 + trial as u64);
            self.place();
            phase.fill(0);
            timer.fill(0);
            energy.fill(self.e_start);
            food.fill(Some((cx + self.side.0, cy + first * self.side.1)));
            for _ in 0..2 * GO_TICKS + HOME_TICKS + 2 {
                self.tick_each(brain, &food);
                for i in 0..n {
                    if phase[i] == 3 {
                        continue;
                    }
                    let bite = phase[i] < 2 && self.touch[i] != NO_FOOD;
                    if bite && phase[i] == 0 {
                        // The second food, on the side ray as seen from here.
                        let (hx, hy) = (self.hx[i], self.hy[i]);
                        let (dx, dy) = (hx * cos - second * hy * sin, second * hx * sin + hy * cos);
                        food[i] = Some((self.x[i] + LEG2 * dx, self.y[i] + LEG2 * dy));
                        phase[i] = 1;
                        timer[i] = 0;
                    } else if bite {
                        // Both foods eaten. From here on there is nothing to see.
                        food[i] = None;
                        phase[i] = 2;
                        timer[i] = 0;
                        let (ox, oy) = self.body.offset(self.x[i], self.y[i], cx, cy);
                        far[i] = (ox * ox + oy * oy).sqrt();
                    }
                    // The body feels a bite on the next tick, as at home.
                    let delta = if bite { self.e_bite } else { 0 };
                    energy[i] += delta;
                    let (d, v) = (self.taste_decay, self.inside[i]);
                    self.inside[i] = [(energy[i] as f32 * self.inv_e_ref).min(2.0), (delta as f32 * self.inv_bite).clamp(-2.0, 2.0), if bite { 1.0 } else { v[2] * d }, v[3] * d];
                    // Every action is carried out, bite or no bite, so a
                    // creature that counts its own steps counts true.
                    let (turn, thrust, _) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
                    self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
                    timer[i] += 1;
                    if phase[i] < 2 && timer[i] > GO_TICKS {
                        phase[i] = 3;
                    } else if phase[i] == 2 && timer[i] == HOME_TICKS {
                        let (ox, oy) = self.body.offset(self.x[i], self.y[i], cx, cy);
                        let end = (ox * ox + oy * oy).sqrt();
                        self.homing[i] += (1.0 - end / far[i].max(1e-6)).clamp(-1.0, 1.0) / 4.0;
                        self.homed[i] += (end < HOME_R) as u8 as f32 / 4.0;
                        self.outbound[i] += 0.25;
                        phase[i] = 3;
                    }
                }
            }
        }
    }

    /// Run the chosen probes on `sample` genomes.
    pub fn run(&mut self, brain: &dyn Brain, genomes: &[f32], key: Key) {
        assert_eq!(genomes.len(), self.s * brain.layout().genome_len);
        for (i, k) in self.keys.iter_mut().enumerate() {
            *k = key.derive(i as u64);
        }
        // One short life for the side probe, and for the others when they
        // are given a lived start.
        let others = self.do_memory || self.do_reversal || self.do_detour || self.do_homing || self.do_detour2 || self.do_homing2;
        if self.start.aged() {
            self.live_varied(brain, genomes, key);
        } else if self.do_side || (self.start == Start::Lived && others) {
            self.live(brain, genomes);
        }
        if self.do_memory {
            self.run_memory(brain, genomes);
        }
        if self.do_reversal {
            self.run_reversal(brain, genomes);
        }
        if self.do_detour {
            self.run_detour(brain, genomes);
        }
        if self.do_homing {
            self.run_homing(brain, genomes);
        }
        if self.do_detour2 {
            self.run_detour2(brain, genomes);
        }
        if self.do_homing2 {
            self.run_homing2(brain, genomes);
        }
        if self.do_side {
            self.run_side(brain);
        }
    }

    pub fn score(&self) -> BatteryScore {
        let n = self.s as f64;
        let mean = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x as f64).sum::<f64>() / n;
        let nan = f64::NAN;
        let mut s = BatteryScore { memory_index: nan, memory_by_delay: [nan; 3], reversal_index: nan, reversal_before_swap: nan, reversal_trials_to_recover: nan, detour_success: nan, detour_efficiency: nan, detour_open_success: nan, homing_index: nan, homing_success: nan, homing_outbound: nan, detour2_index: nan, detour2_found: nan, detour2_success: nan, homing2_index: nan, homing2_share: nan, homing2_success: nan, homing2_outbound: nan, side_index: nan, side_by_delay: [nan; 4], side_other: nan, side_moved: nan };
        if self.do_memory {
            for d in 0..3 {
                s.memory_by_delay[d] = mean(&mut self.memory.iter().map(|m| m[d]));
            }
            s.memory_index = s.memory_by_delay.iter().sum::<f64>() / 3.0;
        }
        if self.do_reversal {
            s.reversal_index = mean(&mut self.reversal.iter().copied());
            s.reversal_before_swap = mean(&mut self.before_swap.iter().copied());
            s.reversal_trials_to_recover = mean(&mut self.recover.iter().copied());
        }
        if self.do_detour {
            s.detour_success = mean(&mut self.detour.iter().copied());
            let reached: f64 = self.detour.iter().map(|&d| d as f64).sum();
            s.detour_efficiency = if reached > 0.0 { self.efficiency.iter().map(|&e| e as f64).sum::<f64>() / reached } else { nan };
            s.detour_open_success = mean(&mut self.open.iter().copied());
        }
        if self.do_homing {
            s.homing_index = mean(&mut self.homing.iter().copied());
            s.homing_success = mean(&mut self.homed.iter().copied());
            s.homing_outbound = mean(&mut self.outbound.iter().copied());
        }
        if self.do_detour2 {
            s.detour2_index = mean(&mut self.detour2.iter().copied());
            s.detour2_found = mean(&mut self.found2.iter().copied());
            s.detour2_success = mean(&mut self.success2.iter().copied());
        }
        if self.do_homing2 {
            s.homing2_index = mean(&mut self.homing2.iter().copied());
            s.homing2_share = mean(&mut self.share2.iter().copied());
            s.homing2_success = mean(&mut self.homed2.iter().copied());
            s.homing2_outbound = mean(&mut self.outbound2.iter().copied());
        }
        if self.do_side {
            for d in 0..4 {
                s.side_by_delay[d] = mean(&mut self.side_at.iter().map(|m| m[d]));
            }
            s.side_index = s.side_by_delay.iter().sum::<f64>() / 4.0;
            s.side_other = mean(&mut self.side_other.iter().copied());
            s.side_moved = mean(&mut self.side_moved.iter().copied());
        }
        s
    }
}

/// The probes of the battery, in the order `Battery::with_all` takes them.
/// `detour2` and `homing2` are detour-v2 and homing-v2. `side` is side-v1.
pub const PROBES: [&str; 7] = ["memory", "reversal", "detour", "homing", "detour2", "homing2", "side"];

/// What `train` selects on when the probe is reversal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReversalRule {
    /// The reversal index alone, the earlier rule. A brain passes it by
    /// holding the first lesson the wrong way round, so it is kept only to
    /// reproduce the replies made with it.
    Index,
    /// The smaller of the reversal index and the score before the swap.
    /// A creature is selected only when it learns the first lesson and
    /// then undoes it.
    LearnedThenReversed,
}

/// One generation of `train`. The three index fields are of the probe
/// trained on: the memory index, the reversal index, detour success or
/// the homing index of single creatures. `score` is the battery's score
/// of the whole population, with the measures of the other probes empty.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct TrainRow {
    pub generation: u32,
    pub best_index: f64,
    pub mean_index: f64,
    pub median_index: f64,
    pub score: BatteryScore,
}

impl Battery {
    /// What `train` selects on for one creature: its own score on the
    /// probe named, as `score` averages them. Detour success is the share
    /// of the barriers it got round, and homing the mean over its trials
    /// of how much of the way back it covered. Two measures of the same
    /// probe break ties, at a thousandth of their size: detour efficiency
    /// for detour, and ending back at the start for homing.
    pub fn fitness(&self, probe: usize, i: usize) -> (f64, f64) {
        self.fitness_by(probe, i, ReversalRule::Index)
    }

    /// The same with the rule for reversal named. With
    /// `LearnedThenReversed` the score is the smaller of the reversal
    /// index and the score before the swap, and the mean of the two
    /// breaks ties. Detour-v2 is selected on its index, with the share of
    /// all its trials that reached the food to break ties. Homing-v2 is
    /// selected on its index, with the plain share of the way home to
    /// break ties.
    pub fn fitness_by(&self, probe: usize, i: usize, rule: ReversalRule) -> (f64, f64) {
        match probe {
            0 => (self.memory[i].iter().map(|&m| m as f64).sum::<f64>() / 3.0, 0.0),
            1 if rule == ReversalRule::Index => (self.reversal[i] as f64, 0.0),
            1 => ((self.reversal[i] as f64).min(self.before_swap[i] as f64), 0.5 * (self.reversal[i] as f64 + self.before_swap[i] as f64)),
            2 => (self.detour[i] as f64, self.efficiency[i] as f64),
            3 => (self.homing[i] as f64, self.homed[i] as f64),
            4 => (self.detour2[i] as f64, 0.5 * (self.found2[i] as f64 + self.success2[i] as f64)),
            5 => (self.homing2[i] as f64, self.share2[i] as f64),
            // The side index has no second measure to break ties with.
            _ => (self.side_at[i].iter().map(|&m| m as f64).sum::<f64>() / 4.0, 0.0),
        }
    }
}

/// Train a brain directly on one probe of the battery, as `probe::train`
/// does on the learning probe: the same evolutionary optimiser, with each
/// creature's score on that probe as its fitness. Every creature of the
/// population is probed in every generation. Returns one row per
/// generation, and the last population's genomes, best first.
pub fn train(cfg: &Config, probe: &str, seed: u32, generations: u32, each: impl FnMut(&TrainRow)) -> Result<(Vec<TrainRow>, Vec<f32>), String> {
    train_by(cfg, probe, ReversalRule::Index, seed, generations, each)
}

/// `train` with the rule for reversal named. The rule changes nothing for
/// another probe.
pub fn train_by(cfg: &Config, probe: &str, rule: ReversalRule, seed: u32, generations: u32, mut each: impl FnMut(&TrainRow)) -> Result<(Vec<TrainRow>, Vec<f32>), String> {
    let which = PROBES.iter().position(|p| *p == probe).ok_or_else(|| format!("the battery has no probe '{probe}'. It has {}", PROBES.join(", ")))?;
    let mut c = cfg.clone();
    c.probes.clear();
    c.log.probe_controls = false;
    c.log.reversal_before_swap = false;
    // The start of the trials is the battery's business. The population
    // bred is drawn alike with a newborn start and with a lived one.
    c.probe.lived = false;
    c.probe.varied_age = 0;
    let mut run = crate::evolve::Run::new(std::sync::Arc::new(c), seed);
    let n = run.n;
    let mut only = [false; PROBES.len()];
    only[which] = true;
    let mut battery = Battery::with_all(cfg, run.brain.as_ref(), n, only);
    let mut fitness = vec![0.0f64; n];
    let mut rows = Vec::new();
    for _ in 0..generations {
        battery.run(run.brain.as_ref(), &run.genomes, run.gen_key().derive(tag::PROBE).derive(1));
        let s = battery.score();
        let mut own: Vec<f64> = Vec::with_capacity(n);
        for (i, f) in fitness.iter_mut().enumerate() {
            let (index, tie) = battery.fitness_by(which, i, rule);
            *f = index + 1e-3 * tie;
            own.push(index);
        }
        let mean = own.iter().sum::<f64>() / n as f64;
        own.sort_by(|a, b| a.total_cmp(b));
        let median = if n % 2 == 1 { own[n / 2] } else { 0.5 * (own[n / 2 - 1] + own[n / 2]) };
        let row = TrainRow { generation: run.gen, best_index: own[n - 1], mean_index: mean, median_index: median, score: s };
        each(&row);
        rows.push(row);
        run.rank_by(&fitness);
        if run.gen + 1 == generations {
            let g = run.genome_len();
            let best_first: Vec<f32> = run.ranking().iter().flat_map(|&i| run.genomes[i as usize * g..(i as usize + 1) * g].to_vec()).collect();
            return Ok((rows, best_first));
        }
        run.breed();
    }
    Ok((rows, Vec::new()))
}

/// How `train_many` makes one fitness of a creature's scores on several
/// probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    /// The smallest of its scores, each on its own scale. Their mean
    /// breaks ties.
    Min,
    /// The mean of its scores, each on its own scale.
    Mean,
    /// The smallest of its ranks. On each probe the creatures of the
    /// generation are ranked from 0, the lowest score, to 1, the highest,
    /// and creatures with the same score share the middle of their places.
    /// The mean of its ranks breaks ties. No scale of a probe enters.
    Rank,
}

/// The probes `train_many` takes: the learning probe, then the battery's.
pub const TRAINABLE: [&str; 8] = ["learning", "memory", "reversal", "detour", "homing", "detour2", "homing2", "side"];

/// Best, mean and median of one measure over the creatures of a generation.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Spread {
    pub best: f64,
    pub mean: f64,
    pub median: f64,
}

fn spread(v: &[f64]) -> Spread {
    let n = v.len();
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    Spread { best: s[n - 1], mean: v.iter().sum::<f64>() / n as f64, median: if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) } }
}

/// One probe in one generation of `train_many`: the score of single
/// creatures on it, and the score of the creature ranked first.
#[derive(Clone, Debug, Serialize)]
pub struct Own {
    /// The probe as it was named, with its start if it was given one.
    pub probe: String,
    pub best: f64,
    pub mean: f64,
    pub median: f64,
    pub of_first: f64,
}

/// One generation of `train_many`.
#[derive(Clone, Debug, Serialize)]
pub struct ManyRow {
    pub generation: u32,
    /// What the creatures were ranked on, without the term that breaks ties.
    pub fitness: Spread,
    /// The smallest of a creature's scores and their mean, whatever the
    /// rule, so that runs by different rules can be laid side by side.
    pub smallest: Spread,
    pub average: Spread,
    /// One entry for each probe named, in the order they were named.
    pub own: Vec<Own>,
    /// The learning probe's score of the population, if it was named.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learning: Option<crate::probe::ProbeScore>,
    /// The battery's score of the population, if one of its probes was
    /// named with the start the config and the command give.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<BatteryScore>,
    /// The same for the probes named with another start, such as
    /// `memory@lived`. One entry for each such start.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub score_by_start: Vec<StartScore>,
}

/// The battery's score of the population with one start.
#[derive(Clone, Debug, Serialize)]
pub struct StartScore {
    pub start: String,
    pub score: BatteryScore,
}

/// Train a brain on several probes at once. Every creature is probed on
/// each probe named in every generation, and is selected on one number
/// made of its scores by `combine`. A creature's score on a probe is what
/// the training on that probe alone selects on, the term that breaks ties
/// included: `probe::train` for learning and `train_by` for the others.
/// Returns one row per generation, and the last population's genomes,
/// best first.
pub fn train_many(cfg: &Config, probes: &[&str], rule: ReversalRule, combine: Combine, seed: u32, generations: u32, mut each: impl FnMut(&ManyRow)) -> Result<(Vec<ManyRow>, Vec<f32>), String> {
    // A name can carry a start of its own, as in `memory@lived`. Without
    // one a probe starts as the config says.
    let usual = Start::of(cfg);
    let bound = if cfg.probe.varied_age > 0 { cfg.probe.varied_age } else { VARIED_BOUND };
    // (index into TRAINABLE, start, group of the battery it is run in)
    let mut named: Vec<(usize, Start, usize)> = Vec::new();
    let mut groups: Vec<(Start, [bool; PROBES.len()])> = Vec::new();
    for p in probes {
        let (base, at) = match p.split_once('@') {
            Some((b, a)) => (b, Some(a)),
            None => (*p, None),
        };
        let k = TRAINABLE.iter().position(|t| *t == base).ok_or_else(|| format!("there is no probe '{base}' to train on. There are {}", TRAINABLE.join(", ")))?;
        let start = match at {
            None => usual,
            Some(_) if k == 0 => return Err("the learning probe has one start. Name it without one".into()),
            Some("newborn") => Start::Newborn,
            Some("lived") => Start::Lived,
            Some("varied") => Start::Varied(bound),
            Some(other) => return Err(format!("a probe takes @newborn, @lived or @varied. Got '@{other}'")),
        };
        // The side probe always has its short life. From birth it would
        // be another probe, so its two fixed starts are one.
        let start = if k == TRAINABLE.len() - 1 && start == Start::Newborn { Start::Lived } else { start };
        let start = if k == 0 { Start::Newborn } else { start };
        if named.iter().any(|&(k2, s2, _)| k2 == k && s2 == start) {
            return Err(format!("the probe '{p}' is named twice with one start"));
        }
        let mut g = 0;
        if k > 0 {
            // Side with its own life runs beside newborn probes or lived
            // ones in one battery, as it always did.
            let side = k == TRAINABLE.len() - 1;
            let fits = |gs: Start| gs == start || (side && start == Start::Lived && gs == Start::Newborn);
            g = match groups.iter().position(|(gs, _)| fits(*gs)) {
                Some(g) => g,
                None => {
                    let gs = if side && start == Start::Lived && usual == Start::Newborn { Start::Newborn } else { start };
                    groups.push((gs, [false; PROBES.len()]));
                    groups.len() - 1
                }
            };
            groups[g].1[k - 1] = true;
        }
        named.push((k, start, g));
    }
    if named.is_empty() {
        return Err("name at least one probe".into());
    }
    let mut c = cfg.clone();
    c.probes.clear();
    c.log.probe_controls = false;
    c.log.reversal_before_swap = false;
    c.probe.lived = false;
    c.probe.varied_age = 0;
    let mut run = crate::evolve::Run::new(std::sync::Arc::new(c), seed);
    let n = run.n;
    let mut learning = named.iter().any(|e| e.0 == 0).then(|| crate::probe::Learning::new(cfg, run.brain.as_ref(), n, cfg.probe.version));
    let mut batteries: Vec<Battery> = groups.iter().map(|&(start, only)| {
        let mut b = Battery::with_all(cfg, run.brain.as_ref(), n, only);
        b.start = start;
        b
    }).collect();
    // The battery whose score is `score` in a row: the one with the usual
    // start. The others go to `score_by_start`.
    let main = groups.iter().position(|(gs, _)| *gs == usual);
    // Trained brains meet bad food at its full cost, as in `probe::train`.
    let bad = cfg.bad_bite_at(u32::MAX);
    let m = named.len();
    // One row for each probe named: the score of every creature, with and
    // without the term that breaks ties, and its rank.
    let mut index = vec![vec![0.0f64; n]; m];
    let mut own = vec![vec![0.0f64; n]; m];
    let mut rank = vec![vec![0.0f64; n]; m];
    let mut order: Vec<usize> = (0..n).collect();
    let (mut fitness, mut lead, mut smallest, mut average) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    let mut rows = Vec::new();
    for _ in 0..generations {
        // The keys are those of the training on each probe alone.
        let key = run.gen_key().derive(tag::PROBE);
        let learned = learning.as_mut().map(|p| {
            p.run(run.brain.as_ref(), &run.genomes, key, bad);
            p.score()
        });
        let scores: Vec<BatteryScore> = batteries.iter_mut().map(|b| {
            b.run(run.brain.as_ref(), &run.genomes, key.derive(1));
            b.score()
        }).collect();
        for (j, &(k, _, g)) in named.iter().enumerate() {
            for i in 0..n {
                let (x, tie) = match (k, &learning) {
                    (0, Some(p)) => (p.index()[i] as f64, p.shift()[i] as f64),
                    _ => batteries[g].fitness_by(k - 1, i, rule),
                };
                index[j][i] = x;
                own[j][i] = x + 1e-3 * tie;
            }
            if combine == Combine::Rank {
                order.sort_unstable_by(|&a, &b| own[j][a].total_cmp(&own[j][b]).then(a.cmp(&b)));
                let mut a = 0;
                while a < n {
                    let mut b = a;
                    while b + 1 < n && own[j][order[b + 1]] == own[j][order[a]] {
                        b += 1;
                    }
                    let place = if n > 1 { 0.5 * (a + b) as f64 / (n - 1) as f64 } else { 0.5 };
                    for &i in &order[a..=b] {
                        rank[j][i] = place;
                    }
                    a = b + 1;
                }
            }
        }
        for i in 0..n {
            let of = |v: &Vec<Vec<f64>>| {
                let (mut lo, mut sum) = (f64::MAX, 0.0);
                for row in v {
                    lo = lo.min(row[i]);
                    sum += row[i];
                }
                (lo, sum / m as f64)
            };
            (smallest[i], average[i]) = of(&index);
            let (lo, mean) = of(if combine == Combine::Rank { &rank } else { &own });
            (lead[i], fitness[i]) = match combine {
                Combine::Mean => (mean, mean),
                _ => (lo, lo + 1e-3 * mean),
            };
        }
        run.rank_by(&fitness);
        let first = run.ranking()[0] as usize;
        let row = ManyRow {
            generation: run.gen,
            fitness: spread(&lead),
            smallest: spread(&smallest),
            average: spread(&average),
            own: probes.iter().enumerate().map(|(j, p)| { let s = spread(&index[j]); Own { probe: p.to_string(), best: s.best, mean: s.mean, median: s.median, of_first: index[j][first] } }).collect(),
            learning: learned,
            score: main.map(|g| scores[g]),
            score_by_start: groups.iter().enumerate().filter(|(g, _)| Some(*g) != main).map(|(g, (gs, _))| StartScore { start: gs.name(), score: scores[g] }).collect(),
        };
        each(&row);
        rows.push(row);
        if run.gen + 1 == generations {
            let g = run.genome_len();
            let best_first: Vec<f32> = run.ranking().iter().flat_map(|&i| run.genomes[i as usize * g..(i as usize + 1) * g].to_vec()).collect();
            return Ok((rows, best_first));
        }
        run.breed();
    }
    Ok((rows, Vec::new()))
}

/// How the four probes score agents whose answer is known.
#[derive(Clone, Debug, Serialize)]
pub struct BatteryCalibration {
    pub probes: [&'static str; 4],
    pub agents: usize,
    pub oracle: BatteryScore,
    pub random: BatteryScore,
    pub reflex: BatteryScore,
    pub reflex_max_abs_memory: f64,
    pub reflex_max_abs_reversal: f64,
    pub oracle_passes: bool,
    pub random_at_chance: bool,
    pub reflex_is_zero: bool,
    pub pass: bool,
}

fn agents(cfg: &Config, arch: &str, n: usize, sigma: f32, probes: [bool; 7]) -> Battery {
    let mut c = cfg.clone();
    c.brain.architecture = arch.into();
    let body = Body::new(&c);
    let b = brain::build(&c, &body.layout);
    let g = b.layout().genome_len;
    // The same agents with a newborn start and with a lived one.
    let mut plain = cfg.clone();
    plain.probe.lived = false;
    plain.probe.varied_age = 0;
    let key = plain.root_key(0).derive(tag::CALIB).derive(77);
    let mut genomes = vec![0.0f32; n * g];
    let zero = vec![0.0f32; g];
    for (i, row) in genomes.chunks_exact_mut(g).enumerate() {
        key.derive(i as u64).stream().add_gauss(&zero, sigma, row);
    }
    let mut p = Battery::with_all(&c, b.as_ref(), n, probes);
    p.run(b.as_ref(), &genomes, key.derive(u64::MAX));
    p
}

/// The hand-coded agents must pass all four: the oracle on memory, reversal
/// and detour, and the homer, which counts its own steps, on homing.
/// Random agents must sit at chance on memory and reversal. Reflex brains
/// must score exactly zero on memory and reversal (they have nothing to
/// remember with). Detour and homing have no "must be zero": what random
/// and reflex agents manage is simply reported.
pub fn calibrate(cfg: &Config, n: usize) -> BatteryCalibration {
    let first = [true, true, true, true, false, false, false];
    let (o, h) = (agents(cfg, "oracle", 8, 0.0, [true, true, true, false, false, false, false]), agents(cfg, "homer", 8, 0.0, [false, false, false, true, false, false, false]));
    let (r, x) = (agents(cfg, "random", n, 0.0, first), agents(cfg, "reflex", n, 1.0, first));
    let (mut os, hs, rs, xs) = (o.score(), h.score(), r.score(), x.score());
    (os.homing_index, os.homing_success, os.homing_outbound) = (hs.homing_index, hs.homing_success, hs.homing_outbound);
    let max_abs = |v: &mut dyn Iterator<Item = f32>| v.fold(0.0f64, |m, x| m.max(x.abs() as f64));
    let xm = max_abs(&mut x.memory.iter().flat_map(|m| m.iter().copied()));
    let xr = max_abs(&mut x.reversal.iter().copied().chain(x.before_swap.iter().copied()));
    let oracle_passes = os.memory_by_delay.iter().all(|&m| m == 1.0) && os.reversal_index == 1.0 && os.reversal_before_swap == 1.0 && os.detour_success == 1.0 && os.detour_open_success == 1.0 && os.homing_success == 1.0 && os.homing_outbound == 1.0;
    let random_at_chance = rs.memory_index.abs() < 0.03 && rs.reversal_index.abs() < 0.03;
    let reflex_is_zero = xm == 0.0 && xr == 0.0;
    BatteryCalibration { probes: VERSIONS, agents: n, oracle: os, random: rs, reflex: xs, reflex_max_abs_memory: xm, reflex_max_abs_reversal: xr, oracle_passes, random_at_chance, reflex_is_zero, pass: oracle_passes && random_at_chance && reflex_is_zero }
}

/// How the side probe scores agents whose answer is known.
#[derive(Clone, Debug, Serialize)]
pub struct SideCalibration {
    pub probe: &'static str,
    pub delays: [u32; 4],
    pub agents: usize,
    /// The hand-coded oracle, which remembers the arc to where food was
    /// last seen.
    pub oracle: BatteryScore,
    pub random: BatteryScore,
    pub reflex: BatteryScore,
    pub reflex_max_abs_side: f64,
    pub oracle_passes: bool,
    pub random_at_chance: bool,
    pub reflex_is_zero: bool,
    pub pass: bool,
}

/// The oracle must score 1 at every delay, with either food type, and
/// move in every trial. Random agents must sit at chance. Reflex brains
/// with random weights must score exactly zero at every delay and with
/// either food type, every one of them.
pub fn calibrate_side(cfg: &Config, n: usize) -> SideCalibration {
    let only = [false, false, false, false, false, false, true];
    let (o, r, x) = (agents(cfg, "oracle", 8, 0.0, only), agents(cfg, "random", n, 0.0, only), agents(cfg, "reflex", n, 1.0, only));
    let (os, rs, xs) = (o.score(), r.score(), x.score());
    let xm = x.side_at.iter().flat_map(|m| m.iter().copied()).chain(x.side_other.iter().copied()).fold(0.0f64, |m, v| m.max(v.abs() as f64));
    let oracle_passes = os.side_by_delay.iter().all(|&m| m == 1.0) && os.side_other == 1.0 && os.side_moved == 1.0;
    let random_at_chance = rs.side_index.abs() < 0.03 && rs.side_other.abs() < 0.03;
    let reflex_is_zero = xm == 0.0;
    SideCalibration { probe: SIDE_VERSION, delays: SIDE_DELAYS, agents: n, oracle: os, random: rs, reflex: xs, reflex_max_abs_side: xm, oracle_passes, random_at_chance, reflex_is_zero, pass: oracle_passes && random_at_chance && reflex_is_zero }
}
