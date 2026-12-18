//! The body every creature has, in the home world and in the probe arena:
//! senses in, motion out. Both places call the same code, so a probe never
//! fails because the body was unfamiliar.

use crate::config::Config;
use crate::detmath::{sin_cos, sin_cos_small, PI};

pub const MAX_RAYS: usize = 16;
/// Actions: turn, thrust, eat.
pub const ACT: usize = 3;
/// Inside senses: energy, change in energy, taste, damage.
pub const INSIDE: usize = 4;
pub const NO_FOOD: u32 = u32::MAX;

/// Where each sense sits in the observation vector.
#[derive(Clone, Debug)]
pub struct ObsLayout {
    pub rays: usize,
    pub types: usize,
    /// Ray angles in radians, positive to the left of the heading.
    pub ray_angle: Vec<f32>,
    pub smell: usize,
    pub inside: usize,
    pub len: usize,
    pub max_turn: f32,
    pub max_speed: f32,
    pub range: f32,
    /// With social vision: where the per-ray values for other creatures
    /// and for predators start.
    pub others: Option<usize>,
    pub predators: Option<usize>,
}

impl ObsLayout {
    pub fn label(&self, i: usize) -> String {
        if i < self.smell {
            format!("ray{} cue{}", i / self.types, i % self.types)
        } else if i < self.inside {
            ["smell L", "smell R"][i - self.smell].to_string()
        } else if i < self.inside + INSIDE {
            ["energy", "d energy", "taste", "damage"][i - self.inside].to_string()
        } else if i < self.inside + INSIDE + self.rays {
            format!("ray{} other", i - self.inside - INSIDE)
        } else {
            format!("ray{} predator", i - self.inside - INSIDE - self.rays)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Body {
    pub w: f32,
    pub h: f32,
    half_w: f32,
    half_h: f32,
    pub rays: usize,
    pub types: usize,
    pub ray_c: [f32; MAX_RAYS],
    pub ray_s: [f32; MAX_RAYS],
    pub range: f32,
    inv_range: f32,
    pub food_r: f32,
    food_r2: f32,
    pub reach: f32,
    reach2: f32,
    pub eat_r2: f32,
    smell_inv_r2: f32,
    nostril_f: f32,
    nostril_l: f32,
    pub max_speed: f32,
    pub max_turn: f32,
    pub layout: ObsLayout,
}

pub const MAX_TYPES: usize = 4;
const BUF: usize = 64;

/// What one creature picks up in one tick, before it is written to `obs`.
/// One value is made per sensing pass and reused for every creature.
pub struct Sense {
    /// Nearest hit per food type and ray.
    best: [[f32; MAX_RAYS]; MAX_TYPES],
    smell_l: f32,
    smell_r: f32,
    pub touch: u32,
    touch_d2: f32,
    // Food in reach, in the creature's frame, waiting for `flush`.
    n: usize,
    f: [f32; BUF],
    l: [f32; BUF],
    d2: [f32; BUF],
    kind: [u8; BUF],
    id: [u32; BUF],
}

impl Body {
    pub fn new(cfg: &Config) -> Body {
        let b = &cfg.body;
        let fov = b.fov_deg * PI / 180.0;
        let mut ray_c = [0.0; MAX_RAYS];
        let mut ray_s = [0.0; MAX_RAYS];
        let mut ray_angle = Vec::new();
        for r in 0..b.rays {
            let a = if b.rays == 1 { 0.0 } else { -fov / 2.0 + fov * r as f64 / (b.rays - 1) as f64 };
            let (s, c) = sin_cos(a);
            ray_c[r] = c as f32;
            ray_s[r] = s as f32;
            ray_angle.push(a as f32);
        }
        let types = cfg.world.food_types;
        let smell = b.rays * types;
        let layout = ObsLayout {
            rays: b.rays,
            types,
            ray_angle,
            smell,
            inside: smell + 2,
            len: smell + 2 + INSIDE + if b.social_vision { 2 * b.rays } else { 0 },
            others: b.social_vision.then_some(smell + 2 + INSIDE),
            predators: b.social_vision.then_some(smell + 2 + INSIDE + b.rays),
            max_turn: b.max_turn,
            max_speed: b.max_speed,
            range: b.sense_range,
        };
        let reach = b.sense_range + b.food_radius;
        Body {
            w: cfg.world.size[0],
            h: cfg.world.size[1],
            half_w: cfg.world.size[0] * 0.5,
            half_h: cfg.world.size[1] * 0.5,
            rays: b.rays,
            types,
            ray_c,
            ray_s,
            range: b.sense_range,
            inv_range: 1.0 / b.sense_range,
            food_r: b.food_radius,
            food_r2: b.food_radius * b.food_radius,
            reach,
            reach2: reach * reach,
            eat_r2: b.eat_radius * b.eat_radius,
            smell_inv_r2: 1.0 / (b.sense_range * b.sense_range),
            nostril_f: 0.2,
            nostril_l: 0.3,
            max_speed: b.max_speed,
            max_turn: b.max_turn,
            layout,
        }
    }

    pub fn sense(&self) -> Sense {
        Sense { best: [[f32::MAX; MAX_RAYS]; MAX_TYPES], smell_l: 0.0, smell_r: 0.0, touch: NO_FOOD, touch_d2: self.eat_r2, n: 0, f: [0.0; BUF], l: [0.0; BUF], d2: [0.0; BUF], kind: [0; BUF], id: [0; BUF] }
    }

    /// Clear a `Sense` for the next creature.
    #[inline(always)]
    pub fn begin(&self, s: &mut Sense) {
        for t in 0..self.types {
            s.best[t] = [f32::MAX; MAX_RAYS];
        }
        s.smell_l = 0.0;
        s.smell_r = 0.0;
        s.touch = NO_FOOD;
        s.touch_d2 = self.eat_r2;
        s.n = 0;
    }

    /// Shortest offset from (x, y) to (fx, fy) on the wrapping world.
    #[inline(always)]
    pub fn offset(&self, x: f32, y: f32, fx: f32, fy: f32) -> (f32, f32) {
        let mut dx = fx - x;
        if dx > self.half_w {
            dx -= self.w;
        } else if dx < -self.half_w {
            dx += self.w;
        }
        let mut dy = fy - y;
        if dy > self.half_h {
            dy -= self.h;
        } else if dy < -self.half_h {
            dy += self.h;
        }
        (dx, dy)
    }

    /// Add a batch of food items to what the creature at (x, y), facing
    /// (hx, hy), senses. `fid` gives the item ids used for the touch test.
    ///
    /// This is the hottest loop in the engine. It has no data-dependent
    /// branch: every item is written to the buffer and the write position
    /// moves on only if the item is in reach.
    #[inline(always)]
    pub fn scan(&self, x: f32, y: f32, hx: f32, hy: f32, fx: &[f32], fy: &[f32], ft: &[u8], fid: &[u32], s: &mut Sense) {
        let n = fx.len();
        let (fy, ft, fid) = (&fy[..n], &ft[..n], &fid[..n]);
        for k in 0..n {
            let mut dx = fx[k] - x;
            dx -= self.w * ((dx > self.half_w) as i32 - (dx < -self.half_w) as i32) as f32;
            let mut dy = fy[k] - y;
            dy -= self.h * ((dy > self.half_h) as i32 - (dy < -self.half_h) as i32) as f32;
            let d2 = dx * dx + dy * dy;
            let at = s.n;
            // Creature frame: f forward, l to the left.
            s.f[at] = dx * hx + dy * hy;
            s.l[at] = dy * hx - dx * hy;
            s.d2[at] = d2;
            s.kind[at] = ft[k];
            s.id[at] = fid[k];
            s.n += (d2 <= self.reach2) as usize;
            if s.n == BUF {
                self.flush(s);
            }
        }
    }

    /// Turn the buffered food into smell, touch and ray hits.
    #[inline(always)]
    fn flush(&self, s: &mut Sense) {
        let wide = self.rays > 8;
        for j in 0..s.n {
            let (f, l, d2) = (s.f[j], s.l[j], s.d2[j]);
            // Smell: two nostrils, a smooth kernel that is zero past the range.
            let ff = f - self.nostril_f;
            let ff2 = ff * ff;
            let la = l - self.nostril_l;
            let lb = l + self.nostril_l;
            let kl = (1.0 - (ff2 + la * la) * self.smell_inv_r2).max(0.0);
            let kr = (1.0 - (ff2 + lb * lb) * self.smell_inv_r2).max(0.0);
            s.smell_l += kl * kl;
            s.smell_r += kr * kr;
            let nearer = d2 < s.touch_d2;
            s.touch_d2 = if nearer { d2 } else { s.touch_d2 };
            s.touch = if nearer { s.id[j] } else { s.touch };
            // Vision: a ray sees a food disc if it passes within the food
            // radius, and reports the distance along the ray to the point
            // nearest the disc's centre.
            let best = &mut s.best[s.kind[j] as usize & (MAX_TYPES - 1)];
            self.rays8::<0>(f, l, best);
            if wide {
                self.rays8::<8>(f, l, best);
            }
        }
        s.n = 0;
    }

    /// Eight rays at once, as plain selects so it compiles to SIMD.
    #[inline(always)]
    fn rays8<const AT: usize>(&self, f: f32, l: f32, best: &mut [f32; MAX_RAYS]) {
        let c: &[f32; 8] = self.ray_c[AT..AT + 8].try_into().unwrap();
        let sn: &[f32; 8] = self.ray_s[AT..AT + 8].try_into().unwrap();
        let best: &mut [f32; 8] = (&mut best[AT..AT + 8]).try_into().unwrap();
        let mut cand = [0.0f32; 8];
        for r in 0..8 {
            let along = f * c[r] + l * sn[r];
            let perp = l * c[r] - f * sn[r];
            let seen = (along > 0.0) & (perp * perp < self.food_r2);
            cand[r] = if seen { along } else { f32::MAX };
        }
        for r in 0..8 {
            best[r] = if cand[r] < best[r] { cand[r] } else { best[r] };
        }
    }

    /// Write the outside senses into the first part of an observation row.
    #[inline(always)]
    pub fn finish(&self, s: &mut Sense, obs: &mut [f32]) {
        self.flush(s);
        let k = self.types;
        for r in 0..self.rays {
            // The nearest food on the ray hides the ones behind it.
            let (mut d, mut kind) = (s.best[0][r], 0);
            for t in 1..k {
                if s.best[t][r] < d {
                    d = s.best[t][r];
                    kind = t;
                }
            }
            let v = if d < self.range { 1.0 - d * self.inv_range } else { 0.0 };
            for t in 0..k {
                obs[r * k + t] = if t == kind { v } else { 0.0 };
            }
        }
        let o = self.layout.smell;
        obs[o] = s.smell_l / (1.0 + s.smell_l);
        obs[o + 1] = s.smell_r / (1.0 + s.smell_r);
    }

    /// Nearest hit on each ray for one of the kinds scanned, as nearness
    /// (1 touching, 0 out of range). Used for seeing creatures and predators.
    #[inline(always)]
    pub fn nearness(&self, s: &mut Sense, kind: usize, out: &mut [f32]) {
        self.flush(s);
        for r in 0..self.rays {
            let d = s.best[kind][r];
            out[r] = if d < self.range { 1.0 - d * self.inv_range } else { 0.0 };
        }
    }

    /// Turn, then move forward. `turn` in [-1, 1], `thrust` in [0, 1].
    #[inline(always)]
    pub fn advance(&self, x: &mut f32, y: &mut f32, hx: &mut f32, hy: &mut f32, turn: f32, thrust: f32) {
        let (s, c) = sin_cos_small(turn * self.max_turn);
        let nx = *hx * c - *hy * s;
        let ny = *hx * s + *hy * c;
        let inv = 1.0 / (nx * nx + ny * ny).sqrt();
        *hx = nx * inv;
        *hy = ny * inv;
        let v = thrust * self.max_speed;
        *x = wrap(*x + *hx * v, self.w);
        *y = wrap(*y + *hy * v, self.h);
    }
}

#[inline(always)]
fn wrap(mut v: f32, size: f32) -> f32 {
    if v >= size {
        v -= size;
    } else if v < 0.0 {
        v += size;
        if v >= size {
            v = 0.0;
        }
    }
    v
}

/// Turn the raw brain outputs into (turn, thrust, eat).
#[inline(always)]
pub fn decode_action(a: &[f32]) -> (f32, f32, bool) {
    (a[0].clamp(-1.0, 1.0), a[1].clamp(0.0, 1.0), a[2] > 0.0)
}
