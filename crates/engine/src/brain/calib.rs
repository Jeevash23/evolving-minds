//! Three agents that exist only to calibrate probes. They use the same
//! body, senses and actions as every evolved brain.
//!
//!   oracle  hand-coded. Remembers which cue came with good or bad food and
//!           steers to the best cue it can see. Should pass the learning probe.
//!   random  uniform random actions. Should score at chance.
//!   homer   hand-coded. Keeps count of its own turns and steps, and after
//!           two bites goes back to where it started. Should pass homing.
//!   detourer  hand-coded. Finds its way round a barrier it cannot see and
//!           remembers which side was open. Should pass detour-v2.

use super::*;
use crate::body::ObsLayout;

pub struct Oracle {
    layout: Layout,
    ol: ObsLayout,
}

// Oracle memory, after one preference per food type:
const CURVE: usize = 0; // how hard to turn to reach where food was last seen
const MODE: usize = 1; // 0 approach, 1 turn away from a barrier, 2 run along it, 3 turn back
const TIMER: usize = 2;
const EXTRA: usize = 3;

impl Oracle {
    pub fn new(ol: &ObsLayout) -> Self {
        let (g_obs, g_act) = io_groups(ol.len);
        let layout = Layout {
            name: "oracle",
            obs: ol.len,
            act: ACT,
            genome_len: 1,
            state_len: ol.types + EXTRA,
            groups: vec![g_obs, Group { name: "memory", len: ol.types + EXTRA, act: Some(0), gain: None }, g_act],
            matrices: vec![],
            rates: vec![],
        };
        Oracle { layout, ol: ol.clone() }
    }
}

impl Brain for Oracle {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, _genomes: &[f32], _keys: &[Key], states: &mut [f32]) {
        states.fill(0.0);
    }
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        let (k_n, o_n, s_n) = (self.ol.types, self.ol.len, self.layout.state_len);
        for &i in live {
            let i = i as usize;
            let (pref, mem) = states[i * s_n..(i + 1) * s_n].split_at_mut(k_n);
            let o = &obs[i * o_n..(i + 1) * o_n];
            let (delta, taste, damage) = (o[self.ol.inside + 1], o[self.ol.inside + 2], o[self.ol.inside + 3]);
            // Taste or pain is at full strength only on the tick after a
            // bite, and the energy moved with it. Afterwards they fade, and
            // energy may drift with the cost of living. Pain with no change
            // in energy is a bump against something that cannot be seen.
            let bite = (taste >= 1.0 && delta > 0.0) || (damage >= 1.0 && delta < 0.0);
            let bump = damage >= 1.0 && delta == 0.0;
            if bite {
                // The cue seen closest is the one just bitten.
                let mut best = (0.0, 0);
                for j in 0..self.ol.smell {
                    if o[j] > best.0 {
                        best = (o[j], j % k_n);
                    }
                }
                if best.0 > 0.0 {
                    // Recent bites count for more than old ones, so the
                    // agent follows a change in which food is good.
                    pref[best.1] = 0.5 * pref[best.1] + if delta > 0.0 { 1.0 } else { -1.0 };
                }
            }
            // The nearest food of the best-remembered cue. A cue that is
            // remembered as worse than another is never approached.
            let top = pref.iter().fold(f32::MIN, |m, &p| m.max(p));
            let mut pick: Option<(f32, usize, f32)> = None;
            for j in 0..self.ol.smell {
                if o[j] > 0.0 && pref[j % k_n] >= top {
                    let score = pref[j % k_n] * 10.0 + o[j];
                    if pick.map_or(true, |p| score > p.0) {
                        pick = Some((score, j / k_n, o[j]));
                    }
                }
            }
            if bump {
                // Blocked by something unseen: turn a quarter circle to the
                // left, run along it, then turn back to find the food.
                mem[MODE] = 1.0;
                mem[TIMER] = std::f32::consts::FRAC_PI_2;
            }
            let a = &mut act[i * ACT..(i + 1) * ACT];
            a[2] = 1.0;
            match mem[MODE] as u32 {
                1 => {
                    // TIMER holds the angle still to turn.
                    let step = mem[TIMER].min(self.ol.max_turn);
                    a[0] = step / self.ol.max_turn;
                    a[1] = 0.0;
                    mem[TIMER] -= step;
                    if mem[TIMER] <= 1e-4 {
                        mem[MODE] = 2.0;
                        // Far enough to clear the barrier, near enough to
                        // still see the food afterwards.
                        mem[TIMER] = (0.75 * self.ol.range / self.ol.max_speed).ceil();
                    }
                }
                2 => {
                    a[0] = 0.0;
                    a[1] = 1.0;
                    mem[TIMER] -= 1.0;
                    if mem[TIMER] <= 0.0 {
                        mem[MODE] = 3.0;
                    }
                }
                3 => {
                    a[0] = -1.0;
                    a[1] = 0.0;
                    if pick.is_some() {
                        mem[MODE] = 0.0;
                    }
                }
                _ => match pick {
                    Some((_, ray, near)) => {
                        let angle = self.ol.ray_angle[ray];
                        a[0] = (angle / self.ol.max_turn).clamp(-1.0, 1.0);
                        a[1] = 1.0;
                        // Remember the arc that leads there, in case it vanishes.
                        let dist = ((1.0 - near) * self.ol.range).max(0.5);
                        mem[CURVE] = 2.0 * crate::detmath::sin_cos(angle as f64).0 as f32 / dist;
                    }
                    None if mem[CURVE] != 0.0 => {
                        a[0] = (self.ol.max_speed * mem[CURVE] / self.ol.max_turn).clamp(-1.0, 1.0);
                        a[1] = 1.0;
                    }
                    None => {
                        a[0] = 0.4;
                        a[1] = 0.6;
                    }
                },
            }
        }
    }
}

pub struct Random {
    layout: Layout,
}

impl Random {
    pub fn new(obs: usize) -> Self {
        let (g_obs, g_act) = io_groups(obs);
        Random { layout: Layout { name: "random", obs, act: ACT, genome_len: 1, state_len: 3, groups: vec![g_obs, g_act], matrices: vec![], rates: vec![] } }
    }
}

impl Brain for Random {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, _genomes: &[f32], keys: &[Key], states: &mut [f32]) {
        for (s, k) in states.chunks_exact_mut(3).zip(keys) {
            s[0] = f32::from_bits(k.0 as u32);
            s[1] = f32::from_bits((k.0 >> 32) as u32);
            s[2] = f32::from_bits(0);
        }
    }
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        let o_n = self.layout.obs;
        for &i in live {
            let i = i as usize;
            let s = &mut states[i * 3..(i + 1) * 3];
            // The stream is re-keyed by everything sensed so far. Two trials
            // that differ in any sensation therefore get unrelated actions,
            // as they would for an agent acting at random.
            let seen = crate::key::hash_f32(&obs[i * o_n..(i + 1) * o_n]);
            let key = Key(s[0].to_bits() as u64 | (s[1].to_bits() as u64) << 32).derive(seen);
            for k in 0..ACT {
                act[i * ACT + k] = key.derive(k as u64).f32() * 2.0 - 1.0;
            }
            s[0] = f32::from_bits(key.0 as u32);
            s[1] = f32::from_bits((key.0 >> 32) as u32);
        }
    }
}

/// Goes to food it can see and, after its second bite, back to where it
/// started. It has no sense of where it is. It adds up its own actions,
/// which is path integration, the way a desert ant gets home.
pub struct Homer {
    layout: Layout,
    ol: ObsLayout,
}

// Homer memory: heading and position relative to the start, bites so far,
// the action it took last tick, and whether it has started.
const H_HX: usize = 0;
const H_HY: usize = 1;
const H_PX: usize = 2;
const H_PY: usize = 3;
const H_BITES: usize = 4;
const H_TURN: usize = 5;
const H_THRUST: usize = 6;
const H_STARTED: usize = 7;
const H_LEN: usize = 8;

impl Homer {
    pub fn new(ol: &ObsLayout) -> Self {
        let (g_obs, g_act) = io_groups(ol.len);
        let layout = Layout { name: "homer", obs: ol.len, act: ACT, genome_len: 1, state_len: H_LEN, groups: vec![g_obs, Group { name: "memory", len: H_LEN, act: Some(0), gain: None }, g_act], matrices: vec![], rates: vec![] };
        Homer { layout, ol: ol.clone() }
    }
}

impl Brain for Homer {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, _genomes: &[f32], _keys: &[Key], states: &mut [f32]) {
        states.fill(0.0);
    }
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        let (k_n, o_n) = (self.ol.types, self.ol.len);
        for &i in live {
            let i = i as usize;
            let m = &mut states[i * H_LEN..(i + 1) * H_LEN];
            let o = &obs[i * o_n..(i + 1) * o_n];
            if m[H_STARTED] == 0.0 {
                m[H_HX] = 1.0;
                m[H_STARTED] = 1.0;
            } else {
                // What the last action did to the body: turn, then step.
                let (s, c) = crate::detmath::sin_cos_small(m[H_TURN] * self.ol.max_turn);
                let (nx, ny) = (m[H_HX] * c - m[H_HY] * s, m[H_HX] * s + m[H_HY] * c);
                let inv = 1.0 / (nx * nx + ny * ny).sqrt();
                m[H_HX] = nx * inv;
                m[H_HY] = ny * inv;
                let v = m[H_THRUST] * self.ol.max_speed;
                m[H_PX] += m[H_HX] * v;
                m[H_PY] += m[H_HY] * v;
            }
            let (delta, taste) = (o[self.ol.inside + 1], o[self.ol.inside + 2]);
            if taste >= 1.0 && delta > 0.0 {
                m[H_BITES] += 1.0;
            }
            // The nearest food in view, on whichever ray sees it best.
            let mut seen: Option<(f32, usize)> = None;
            for j in 0..self.ol.smell {
                if o[j] > seen.map_or(0.0, |s| s.0) {
                    seen = Some((o[j], j / k_n));
                }
            }
            let (turn, thrust) = match seen {
                Some((_, ray)) => ((self.ol.ray_angle[ray] / self.ol.max_turn).clamp(-1.0, 1.0), 1.0),
                None if m[H_BITES] >= 2.0 => {
                    let dist = (m[H_PX] * m[H_PX] + m[H_PY] * m[H_PY]).sqrt();
                    if dist < 0.02 {
                        (0.0, 0.0)
                    } else {
                        // Home lies along minus the position. Turn until it
                        // is ahead, then walk the distance and stop.
                        let (dx, dy) = (-m[H_PX] / dist, -m[H_PY] / dist);
                        let (dot, cross) = (m[H_HX] * dx + m[H_HY] * dy, m[H_HX] * dy - m[H_HY] * dx);
                        let angle = if dot <= 0.0 { if cross < 0.0 { -self.ol.max_turn } else { self.ol.max_turn } } else { (cross / dot).clamp(-self.ol.max_turn, self.ol.max_turn) };
                        (angle / self.ol.max_turn, if dot > 0.95 { (dist / self.ol.max_speed).min(1.0) } else { 0.0 })
                    }
                }
                None => (0.3, 0.0),
            };
            m[H_TURN] = turn;
            m[H_THRUST] = thrust;
            let a = &mut act[i * ACT..(i + 1) * ACT];
            a[0] = turn;
            a[1] = thrust;
            a[2] = 1.0;
        }
    }
}

/// Finds its way round a barrier it cannot see by trying one side and
/// then the other, and remembers the side that was open. When the food is
/// far ahead again it goes round that side at once. It keeps count of its
/// own turns, which tells it which way it faces.
pub struct Detourer {
    layout: Layout,
    ol: ObsLayout,
}

// Detourer memory: the way it faces against the way it faced when the
// trial began, the side that was open (+1 left, -1 right, 0 not known),
// the side it is trying, what it is doing, a count of ticks, the turn it
// made last tick, the heading it is turning to, and how long to run.
const D_FACING: usize = 0;
const D_OPEN: usize = 1;
const D_TRYING: usize = 2;
const D_MODE: usize = 3;
const D_TIMER: usize = 4;
const D_TURN: usize = 5;
const D_TARGET: usize = 6;
const D_RUN: usize = 7;
const D_LEN: usize = 8;
// What it is doing: going to the food, turning to a heading, running
// along the barrier, turning back to the food, held after a bite, and
// going round the side it remembers.
const D_APPROACH: f32 = 0.0;
const D_TURN_TO: f32 = 1.0;
const D_RUNNING: f32 = 2.0;
const D_TURN_BACK: f32 = 3.0;
const D_FED: f32 = 4.0;
const D_ROUND: f32 = 5.0;

impl Detourer {
    pub fn new(ol: &ObsLayout) -> Self {
        let (g_obs, g_act) = io_groups(ol.len);
        let layout = Layout { name: "detourer", obs: ol.len, act: ACT, genome_len: 1, state_len: D_LEN, groups: vec![g_obs, Group { name: "memory", len: D_LEN, act: Some(0), gain: None }, g_act], matrices: vec![], rates: vec![] };
        Detourer { layout, ol: ol.clone() }
    }
}

impl Brain for Detourer {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, _genomes: &[f32], _keys: &[Key], states: &mut [f32]) {
        states.fill(0.0);
    }
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        let (k_n, o_n) = (self.ol.types, self.ol.len);
        let (max_turn, max_speed) = (self.ol.max_turn, self.ol.max_speed);
        let ticks = |dist: f32| (dist / max_speed).ceil();
        for &i in live {
            let i = i as usize;
            let m = &mut states[i * D_LEN..(i + 1) * D_LEN];
            let o = &obs[i * o_n..(i + 1) * o_n];
            // A turn is made even when the step after it is held.
            m[D_FACING] += m[D_TURN] * max_turn;
            let (delta, taste, damage) = (o[self.ol.inside + 1], o[self.ol.inside + 2], o[self.ol.inside + 3]);
            let mut seen: Option<(f32, usize)> = None;
            for j in 0..self.ol.smell {
                if o[j] > seen.map_or(0.0, |s| s.0) {
                    seen = Some((o[j], j / k_n));
                }
            }
            if taste >= 1.0 && delta > 0.0 {
                // Through and fed. The side it tried last is the open one.
                if m[D_TRYING] != 0.0 {
                    m[D_OPEN] = m[D_TRYING];
                }
                m[D_MODE] = D_FED;
            }
            if m[D_MODE] == D_FED {
                if let Some((near, _)) = seen {
                    if near < 0.5 {
                        // The food is far ahead again: a new trial.
                        m[D_FACING] = 0.0;
                        m[D_TRYING] = m[D_OPEN];
                        m[D_MODE] = if m[D_OPEN] != 0.0 { D_ROUND } else { D_APPROACH };
                        m[D_TIMER] = ticks(4.0);
                    }
                }
            }
            if damage >= 1.0 && delta == 0.0 {
                // Held by something unseen. Try the left first, and the
                // other side when the side tried is blocked as well.
                let first = m[D_TRYING] == 0.0;
                m[D_TRYING] = if first { 1.0 } else { -m[D_TRYING] };
                m[D_MODE] = D_TURN_TO;
                m[D_TARGET] = m[D_TRYING] * std::f32::consts::FRAC_PI_2;
                m[D_RUN] = ticks(if first { 2.0 } else { 4.5 });
            }
            let steer = |ray: usize| ((self.ol.ray_angle[ray] / max_turn).clamp(-1.0, 1.0), 1.0);
            let (turn, thrust) = if m[D_MODE] == D_FED {
                (0.0, 0.0)
            } else if m[D_MODE] == D_TURN_TO {
                let left = m[D_TARGET] - m[D_FACING];
                let t = (left / max_turn).clamp(-1.0, 1.0);
                if (left - t * max_turn).abs() < 1e-4 {
                    m[D_MODE] = D_RUNNING;
                    m[D_TIMER] = m[D_RUN];
                }
                (t, 0.0)
            } else if m[D_MODE] == D_RUNNING {
                m[D_TIMER] -= 1.0;
                if m[D_TIMER] <= 0.0 {
                    m[D_MODE] = D_TURN_BACK;
                }
                (0.0, 1.0)
            } else if m[D_MODE] == D_TURN_BACK {
                match seen {
                    Some((_, ray)) => {
                        m[D_MODE] = D_APPROACH;
                        steer(ray)
                    }
                    None => (-m[D_TRYING], 0.0),
                }
            } else if m[D_MODE] == D_ROUND {
                // Half a right angle to the open side, far enough to pass
                // the line of the barrier beyond its end.
                let left = m[D_OPEN] * std::f32::consts::FRAC_PI_4 - m[D_FACING];
                m[D_TIMER] -= 1.0;
                if m[D_TIMER] <= 0.0 {
                    m[D_MODE] = D_TURN_BACK;
                }
                ((left / max_turn).clamp(-1.0, 1.0), 1.0)
            } else {
                match seen {
                    Some((_, ray)) => steer(ray),
                    None => (0.3, 0.0),
                }
            };
            m[D_TURN] = turn;
            let a = &mut act[i * ACT..(i + 1) * ACT];
            a[0] = turn;
            a[1] = thrust;
            a[2] = 1.0;
        }
    }
}
