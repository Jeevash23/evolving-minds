//! The second versions of the detour and homing probes, `detour2` and
//! `homing2`.
//!
//! A reflex brain trained on the first versions reaches 0.78 on detour
//! success and 0.60 on the homing index, so neither asks for a memory. Each second version is scored against a
//! control built so that a brain whose action depends only on what it
//! senses now scores exactly zero, as memory-v1 and reversal-v1 are.
//!
//! **Detour-v2.** The two barriers of detour-v1, which cannot be seen. One
//! has its nearer end to the left of the way to the food and the other to
//! the right. With each barrier the creature has four trials in a row
//! without its brain being reset. In the first it has to find the way
//! round by bumping. In the three after it, what counts is where it first
//! comes to the line of the barrier:
//!   +1 beyond the nearer end, where the way is open
//!   -1 as far out on the other side, where the nearer end of the other
//!      barrier is
//!    0 in between, or never
//! A later trial counts only when the creature reached the food in it and
//! in the same trial with the other barrier.
//!   detour-v2 index = the mean over the six later trials
//! Every trial starts from the same place with the same senses, and the
//! barrier is not sensed before it is touched. A brain with no memory
//! therefore comes to the line at the same point with both barriers, and
//! what it gains with one it loses with the other, exactly. To score
//! above zero a creature has to carry from one trial to the next which
//! way round was open, and get to the food by it.
//!
//! The first design counted every later trial. Recurrent brains trained
//! on it reached 0.47 to 0.71, one of them while reaching the food in
//! none of its trials: it learned from the bump which side was open and
//! then only crossed the line there. Counting a pair of trials only when
//! the food was reached in both keeps the exact zero, because the pair
//! adds up to zero for a brain with no memory whether it counts or not.
//!   detour-v2 found = share of the two first trials in which it reached
//!                     the food. With none there was nothing to remember
//!   detour-v2 success = share of the six later trials in which it did
//!
//! **Homing-v2.** The creature goes out over three foods and then has a
//! fixed time to get back to where it started, with nothing in view. The
//! second and third food appear on its widest vision ray, to the left or
//! the right, which gives four ways out, and each is run at two sizes.
//! The eight ways home differ in direction and in length as the creature
//! would have to judge them, from left to right and from near to far.
//!   share of the way home = 1 - distance from the start at the end
//!                               / distance from the start at the last bite
//! scored between 0 and 1. After the last bite a brain with no memory
//! senses the same in every trial and so makes the same moves in every
//! trial. So the same moves are also scored against the homes of the
//! creature's other trials:
//!   homing-v2 index = (own - other) / (1 - other for a perfect homer)
//! where own is the mean share of the way home, and other is the mean
//! share the moves of one trial cover towards the home of another. One
//! path whatever the trial gives own = other, exactly, and a creature that
//! ends at the start in every trial gives 1. The index is times the share
//! of trials in which the creature reached all three foods.
//!   homing-v2 share = the plain share of the way home, as homing-v1 has it
//!   homing-v2 success = share of trials that end within one unit of the start
//!   homing-v2 outbound = share of trials in which it reached all three foods

use super::*;
use crate::detmath::sin_cos_small;

pub const VERSIONS2: [&str; 2] = ["detour-v2", "homing-v2"];

/// Detour-v2: the trials after the first, with each barrier.
const LATER: usize = 3;
const FIND_TICKS: u32 = DETOUR_TICKS;
const LATER_TICKS: u32 = 60;
/// Ticks a creature is held where it bit, before its next trial.
const REST_TICKS: u32 = 4;

/// Homing-v2: the side of the second and of the third food.
const TURNS: [(f32, f32); 4] = [(1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)];
/// The three legs when both turns go the same way, and when they do not.
/// With turns of 60 degrees the first puts home at a right angle to the
/// creature's heading and the second puts it behind and to one side.
const LEGS_SAME: [f32; 3] = [4.0, 1.5, 1.5];
const LEGS_APART: [f32; 3] = [1.5, 4.0, 1.5];
const SIZES: [f32; 2] = [1.0, 0.6];
const TRIALS: usize = TURNS.len() * SIZES.len();
/// The turn where the body has one ray only.
pub(super) const WIDE_ANGLE: f32 = 1.0472;
/// Scores of homing-v2 are added up as whole millionths, so that equal
/// scores cancel exactly.
const UNIT: i64 = 1_000_000;

/// The share of the way to `home` that `moved` covers, in millionths.
/// Both are in the frame of the creature at its last bite.
fn share(moved: [f32; 2], home: [f32; 2]) -> i64 {
    let far = (home[0] * home[0] + home[1] * home[1]).sqrt().max(1e-6);
    let (dx, dy) = (home[0] - moved[0], home[1] - moved[1]);
    let s = (1.0 - (dx * dx + dy * dy).sqrt() / far).clamp(0.0, 1.0);
    (s as f64 * UNIT as f64 + 0.5) as i64
}

impl Battery {
    fn everyone(&mut self) {
        self.live.clear();
        self.live.extend(0..self.s as u32);
    }

    /// Sense and step the creatures in `live`, each seeing only its own
    /// food item, if it has one.
    fn tick_live(&mut self, brain: &dyn Brain, food: &[Option<(f32, f32)>]) {
        let o_n = self.body.layout.len;
        let at = self.body.layout.inside;
        let mut s = self.body.sense();
        for k in 0..self.live.len() {
            let i = self.live[k] as usize;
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

    pub(super) fn run_detour2(&mut self, brain: &dyn Brain, genomes: &[f32]) {
        let (cx, cy) = self.centre();
        let n = self.s;
        let (wx, target) = (cx + WALL_AT, (cx + FOOD_AT, cy));
        // How far from the middle the nearer end is. The same in both.
        let near = WALLS[0].1;
        let mut trial = vec![0usize; n];
        let mut timer = vec![0u32; n];
        let mut rest = vec![0u32; n];
        let mut crossed = vec![false; n];
        let mut food = vec![Some(target); n];
        // Whole counts, so that what a creature gains with one barrier
        // and loses with the other cancels exactly. For each barrier and
        // later trial: where it first came to the line, and whether it
        // reached the food.
        let mut came = vec![[[0i32; LATER]; 2]; n];
        let mut reached = vec![[[false; LATER]; 2]; n];
        let mut found = vec![0u32; n];
        for (schedule, &(lo, hi)) in WALLS.iter().enumerate() {
            // The nearer end is to the left with the first barrier and to
            // the right with the second.
            let open = if schedule == 0 { 1.0 } else { -1.0 };
            // One age for the two barriers, which are scored together.
            self.begin(brain, genomes, 500);
            self.place();
            trial.fill(0);
            timer.fill(0);
            rest.fill(0);
            crossed.fill(false);
            food.fill(Some(target));
            self.everyone();
            while !self.live.is_empty() {
                self.tick_live(brain, &food);
                let mut ended = false;
                for k in 0..self.live.len() {
                    let i = self.live[k] as usize;
                    let (d, v) = (self.taste_decay, self.inside[i]);
                    let mut next = false;
                    if rest[i] > 0 {
                        // Held where it bit, while the taste fades.
                        self.inside[i] = [v[0], 0.0, v[2] * d, v[3] * d];
                        rest[i] -= 1;
                        next = rest[i] == 0;
                    } else if self.touch[i] != NO_FOOD {
                        // One bite, felt on the next tick, and the food is gone.
                        if trial[i] == 0 {
                            found[i] += 1;
                        } else {
                            reached[i][schedule][trial[i] - 1] = true;
                        }
                        let e = self.e_start + self.e_bite;
                        self.inside[i] = [(e as f32 * self.inv_e_ref).min(2.0), (self.e_bite as f32 * self.inv_bite).clamp(-2.0, 2.0), 1.0, v[3] * d];
                        food[i] = None;
                        rest[i] = REST_TICKS;
                    } else {
                        let (turn, thrust, _) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
                        let (ox, oy) = (self.x[i], self.y[i]);
                        self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
                        let mut bump = false;
                        let (a, b) = (ox - wx, self.x[i] - wx);
                        if (a < 0.0) != (b < 0.0) {
                            // Where the step comes to the barrier's line.
                            let t = a / (a - b);
                            let yc = oy + (self.y[i] - oy) * t - cy;
                            if !crossed[i] {
                                crossed[i] = true;
                                let side = yc * open;
                                if trial[i] > 0 {
                                    came[i][schedule][trial[i] - 1] = (side > near) as i32 - (side < -near) as i32;
                                }
                            }
                            if yc >= lo && yc <= hi {
                                self.x[i] = ox;
                                self.y[i] = oy;
                                bump = true;
                            }
                        }
                        self.inside[i] = [v[0], 0.0, v[2] * d, if bump { 1.0 } else { v[3] * d }];
                        timer[i] += 1;
                        next = timer[i] >= if trial[i] == 0 { FIND_TICKS } else { LATER_TICKS };
                    }
                    if next {
                        trial[i] += 1;
                        ended |= trial[i] > LATER;
                        // The next trial starts where every trial starts,
                        // with the senses every trial starts with.
                        (self.x[i], self.y[i], self.hx[i], self.hy[i]) = (cx, cy, 1.0, 0.0);
                        self.inside[i] = self.neutral;
                        (timer[i], rest[i], crossed[i], food[i]) = (0, 0, false, Some(target));
                    }
                }
                if ended {
                    self.live.retain(|&i| trial[i as usize] <= LATER);
                }
            }
        }
        self.everyone();
        for i in 0..n {
            // A brain with no memory has came[0][t] = -came[1][t], so each
            // pair adds nothing whether it counts or not.
            let index: i32 = (0..LATER).filter(|&t| reached[i][0][t] && reached[i][1][t]).map(|t| came[i][0][t] + came[i][1][t]).sum();
            let success = reached[i].iter().flatten().filter(|&&r| r).count();
            self.detour2[i] = index as f32 / (2 * LATER) as f32;
            self.found2[i] = found[i] as f32 / 2.0;
            self.success2[i] = success as f32 / (2 * LATER) as f32;
        }
    }

    pub(super) fn run_homing2(&mut self, brain: &dyn Brain, genomes: &[f32]) {
        let (cx, cy) = self.centre();
        let n = self.s;
        let (cos, sin) = self.wide;
        let (max_turn, max_speed) = (self.body.max_turn, self.body.max_speed);
        // 0, 1 and 2 going to the first, second and third food, 3 going
        // home, 4 done.
        let mut phase = vec![0u8; n];
        let mut timer = vec![0u32; n];
        let mut food: Vec<Option<(f32, f32)>> = vec![None; n];
        let mut energy = vec![0i64; n];
        // The creature's own moves since its last bite, in the frame it
        // had then: place and heading.
        let mut ghost = vec![[0.0f32; 4]; n];
        // For each trial that got as far as the way home: where home lay
        // at the last bite and where the creature's moves took it, both
        // as (ahead, to the left) of the creature at its last bite.
        let mut home = vec![[[0.0f32; 2]; TRIALS]; n];
        let mut moved = vec![[[0.0f32; 2]; TRIALS]; n];
        let mut done = vec![[false; TRIALS]; n];
        let mut homed = vec![0u32; n];
        for trial in 0..TRIALS {
            let (first, second) = TURNS[trial % TURNS.len()];
            let legs = if first == second { LEGS_SAME } else { LEGS_APART };
            let size = SIZES[trial / TURNS.len()];
            // One age for every trial: each is scored against the others.
            self.begin(brain, genomes, 600);
            self.place();
            phase.fill(0);
            timer.fill(0);
            energy.fill(self.e_start);
            food.fill(Some((cx + size * legs[0], cy)));
            self.everyone();
            while !self.live.is_empty() {
                self.tick_live(brain, &food);
                let mut ended = false;
                for k in 0..self.live.len() {
                    let i = self.live[k] as usize;
                    let bite = phase[i] < 3 && self.touch[i] != NO_FOOD;
                    // The body feels a bite on the next tick, as at home.
                    let delta = if bite { self.e_bite } else { 0 };
                    energy[i] += delta;
                    let (d, v) = (self.taste_decay, self.inside[i]);
                    self.inside[i] = [(energy[i] as f32 * self.inv_e_ref).min(2.0), (delta as f32 * self.inv_bite).clamp(-2.0, 2.0), if bite { 1.0 } else { v[2] * d }, v[3] * d];
                    // Every action is carried out, bite or no bite.
                    let (turn, thrust, _) = decode_action(&self.act[i * ACT..(i + 1) * ACT]);
                    self.body.advance(&mut self.x[i], &mut self.y[i], &mut self.hx[i], &mut self.hy[i], turn, thrust);
                    if phase[i] == 3 {
                        // The same move from where the last bite left it.
                        let g = &mut ghost[i];
                        let (s, c) = sin_cos_small(turn * max_turn);
                        let (nx, ny) = (g[2] * c - g[3] * s, g[2] * s + g[3] * c);
                        let inv = 1.0 / (nx * nx + ny * ny).sqrt();
                        (g[2], g[3]) = (nx * inv, ny * inv);
                        g[0] += g[2] * thrust * max_speed;
                        g[1] += g[3] * thrust * max_speed;
                    }
                    timer[i] += 1;
                    if bite {
                        phase[i] += 1;
                        timer[i] = 0;
                        let (hx, hy) = (self.hx[i], self.hy[i]);
                        if phase[i] < 3 {
                            // The next food, on the widest ray as the
                            // creature will see it on the next tick.
                            let side = if phase[i] == 1 { first } else { second };
                            let (dx, dy) = (hx * cos - side * hy * sin, side * hx * sin + hy * cos);
                            let leg = size * legs[phase[i] as usize];
                            food[i] = Some((self.x[i] + leg * dx, self.y[i] + leg * dy));
                        } else {
                            // All three eaten. From the next tick on there
                            // is nothing to see, and what the creature
                            // senses no longer depends on the trial.
                            food[i] = None;
                            let (ox, oy) = self.body.offset(self.x[i], self.y[i], cx, cy);
                            home[i][trial] = [ox * hx + oy * hy, oy * hx - ox * hy];
                            ghost[i] = [0.0, 0.0, 1.0, 0.0];
                        }
                    } else if phase[i] < 3 && timer[i] > GO_TICKS {
                        phase[i] = 4;
                        ended = true;
                    } else if phase[i] == 3 && timer[i] == HOME_TICKS {
                        moved[i][trial] = [ghost[i][0], ghost[i][1]];
                        done[i][trial] = true;
                        let (ox, oy) = self.body.offset(self.x[i], self.y[i], cx, cy);
                        homed[i] += (ox * ox + oy * oy < HOME_R * HOME_R) as u32;
                        phase[i] = 4;
                        ended = true;
                    }
                }
                if ended {
                    self.live.retain(|&i| phase[i as usize] != 4);
                }
            }
        }
        self.everyone();
        for i in 0..n {
            let ks: Vec<usize> = (0..TRIALS).filter(|&k| done[i][k]).collect();
            let m = ks.len() as i64;
            let own: i64 = ks.iter().map(|&k| share(moved[i][k], home[i][k])).sum();
            self.outbound2[i] = m as f32 / TRIALS as f32;
            self.homed2[i] = homed[i] as f32 / TRIALS as f32;
            self.share2[i] = (own as f64 / (UNIT * TRIALS as i64) as f64) as f32;
            self.homing2[i] = 0.0;
            if m < 2 {
                continue;
            }
            // The moves of each trial against the home of every other,
            // and the same for a creature that ends exactly at home.
            let (mut other, mut ideal) = (0i64, 0i64);
            for &k in &ks {
                for &j in &ks {
                    if j != k {
                        other += share(moved[i][k], home[i][j]);
                        ideal += share(home[i][k], home[i][j]);
                    }
                }
            }
            // (own - other) / (1 - ideal), each a mean. With the same
            // moves in every trial the first is zero as a whole number.
            let above = (m - 1) * own - other;
            let room = m * (m - 1) * UNIT - ideal;
            if room > 0 {
                self.homing2[i] = ((above as f64 / room as f64).clamp(-1.0, 1.0) * m as f64 / TRIALS as f64) as f32;
            }
        }
    }
}

/// How detour-v2 and homing-v2 score agents whose answer is known.
#[derive(Clone, Debug, Serialize)]
pub struct Calibration2 {
    pub probes: [&'static str; 2],
    pub agents: usize,
    /// The hand-coded agents: the detourer on detour-v2, which remembers
    /// which way round was open, and the homer on homing-v2.
    pub oracle: BatteryScore,
    pub random: BatteryScore,
    pub reflex: BatteryScore,
    pub reflex_max_abs_detour2: f64,
    pub reflex_max_abs_homing2: f64,
    pub oracle_passes: bool,
    pub random_at_chance: bool,
    pub reflex_is_zero: bool,
    pub pass: bool,
}

/// The hand-coded agents must score 1 on detour-v2 and at least 0.95 on
/// homing-v2, having found the food in every first trial and reached all
/// three foods in every trial. Random agents must sit at chance on both.
/// Reflex brains with random weights must score exactly zero on both,
/// every one of them.
pub fn calibrate2(cfg: &Config, n: usize) -> Calibration2 {
    let (d, h) = (agents(cfg, "detourer", 8, 0.0, [false, false, false, false, true, false, false]), agents(cfg, "homer", 8, 0.0, [false, false, false, false, false, true, false]));
    let only = [false, false, false, false, true, true, false];
    let (r, x) = (agents(cfg, "random", n, 0.0, only), agents(cfg, "reflex", n, 1.0, only));
    let (mut os, hs, rs, xs) = (d.score(), h.score(), r.score(), x.score());
    (os.homing2_index, os.homing2_share, os.homing2_success, os.homing2_outbound) = (hs.homing2_index, hs.homing2_share, hs.homing2_success, hs.homing2_outbound);
    let max_abs = |v: &[f32]| v.iter().fold(0.0f64, |m, x| m.max(x.abs() as f64));
    let (xd, xh) = (max_abs(&x.detour2), max_abs(&x.homing2));
    let oracle_passes = os.detour2_index == 1.0 && os.detour2_found == 1.0 && os.detour2_success == 1.0 && os.homing2_index >= 0.95 && os.homing2_outbound == 1.0;
    let random_at_chance = rs.detour2_index.abs() < 0.03 && rs.homing2_index.abs() < 0.03;
    let reflex_is_zero = xd == 0.0 && xh == 0.0;
    Calibration2 { probes: VERSIONS2, agents: n, oracle: os, random: rs, reflex: xs, reflex_max_abs_detour2: xd, reflex_max_abs_homing2: xh, oracle_passes, random_at_chance, reflex_is_zero, pass: oracle_passes && random_at_chance && reflex_is_zero }
}
