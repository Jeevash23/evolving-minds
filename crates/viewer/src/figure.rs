//! The same inhabitants, standing in a tilted, three-quarter view.
//!
//! A figure is built from a few balls and lines placed in the creature's
//! own frame (forward, left, up) and turned to face where it is heading.
//! Parts are drawn back to front, so a creature swimming away shows its
//! tail and one coming towards the camera shows its face. As in the flat
//! view, everything drawn is a reading: colour is lineage, shape is brain
//! architecture, the tail beats with thrust, and the face shows a bite,
//! hunger and fear.

use crate::critter::{Look, Species};
use crate::draw::{alpha, mix, rgb, Canvas, Color};

/// How a figure is placed: where it touches the ground on screen, pixels
/// per body length, its heading as seen from the camera (to the right,
/// away), and the camera's elevation above the ground.
#[derive(Clone, Copy)]
pub struct Stand {
    pub at: (f32, f32),
    pub s: f32,
    pub head: (f32, f32),
    pub elev: f32,
}

impl Stand {
    /// A point in the body's frame to the screen, with its depth (larger is
    /// further from the camera).
    fn p(&self, forward: f32, left: f32, up: f32) -> ((f32, f32), f32) {
        let x = forward * self.head.0 - left * self.head.1;
        let y = forward * self.head.1 + left * self.head.0;
        let (se, ce) = self.elev.sin_cos();
        ((self.at.0 + x * self.s, self.at.1 - (y * se + up * ce) * self.s), y * ce - up * se)
    }

    fn shadow(&self, c: &mut Canvas, width: f32, col: Color) {
        let (w, h) = (width * self.s, (width * self.s * self.elev.sin() * 0.7).max(1.5));
        c.shadow(self.at.0 - w * 0.5, self.at.1 - h * 0.5, w, h, h * 0.5, (h * 0.45).max(1.0), col);
    }
}

enum Part {
    Ball((f32, f32), f32, Color),
    Line((f32, f32), (f32, f32), f32, Color),
}

fn paint(c: &mut Canvas, parts: &mut Vec<(f32, Part)>) {
    parts.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, part) in parts.drain(..) {
        match part {
            Part::Ball(p, r, col) => c.disc(p.0, p.1, r, col),
            Part::Line(a, b, w, col) => c.line(a, b, w, col),
        }
    }
}

/// A creature standing in the diorama.
pub fn creature(c: &mut Canvas, st: &Stand, k: &Look) {
    let s = st.s;
    let weak = k.energy < 0.3;
    let mut body = if weak { mix(k.col, k.back, 0.4) } else { k.col };
    body = mix(body, k.bad, 0.55 * k.pain);
    let dark = mix(body, k.back, 0.38);
    // A hop on a good bite, a small bob with the swimming stroke.
    let lift = 0.05 * k.phase.sin() + 0.28 * k.joy * (k.time * 14.0).sin().abs();
    st.shadow(c, 0.95, alpha(k.shadow, 0.5));
    if s < 9.0 {
        // Far away: a body and, if it faces us, two dots.
        let (p, _) = st.p(0.0, 0.0, 0.36 + lift);
        c.disc(p.0, p.1, (0.4 * s).max(1.4), body);
        if s > 5.0 && st.head.1 < 0.2 {
            for side in [-1.0, 1.0] {
                let (e, _) = st.p(0.28, 0.2 * side, 0.46 + lift);
                c.disc(e.0, e.1, (0.07 * s).max(0.7), rgb(0x10131a));
            }
        }
        return;
    }
    let mut parts: Vec<(f32, Part)> = Vec::with_capacity(24);
    let ball = |parts: &mut Vec<(f32, Part)>, f: f32, l: f32, u: f32, r: f32, col: Color, bias: f32| {
        let (p, d) = st.p(f, l, u + lift);
        parts.push((d + bias, Part::Ball(p, r * s, col)));
    };
    let line = |parts: &mut Vec<(f32, Part)>, a: (f32, f32, f32), b: (f32, f32, f32), w: f32, col: Color| {
        let ((pa, da), (pb, db)) = (st.p(a.0, a.1, a.2 + lift), st.p(b.0, b.1, b.2 + lift));
        parts.push(((da + db) * 0.5, Part::Line(pa, pb, (w * s).max(1.0), col)));
    };
    // Tail, swinging with the stroke and trailing outside a turn.
    let wag = k.phase.sin() * (0.1 + 0.26 * k.thrust) - 0.2 * k.turn;
    line(&mut parts, (-0.4, 0.0, 0.3), (-0.72, wag * 0.6, 0.32), 0.2, dark);
    line(&mut parts, (-0.72, wag * 0.6, 0.32), (-1.0, wag, 0.36), 0.13, dark);
    match k.species {
        Species::Pip => ball(&mut parts, -1.0, wag, 0.36, 0.13, dark, 0.0),
        Species::Loop => {
            line(&mut parts, (-1.0, wag, 0.36), (-1.2, wag + 0.16, 0.44), 0.09, dark);
            line(&mut parts, (-1.0, wag, 0.36), (-1.2, wag - 0.16, 0.30), 0.09, dark);
            ball(&mut parts, -0.12, 0.0, 0.7, 0.1, mix(body, rgb(0xffffff), 0.5), -0.05);
        }
        Species::Frill => {
            let row = (k.phase * 0.9).sin() * 0.12;
            for side in [-1.0, 1.0] {
                ball(&mut parts, -0.02 + row * side, 0.42 * side, 0.26, 0.15, mix(body, rgb(0xffffff), 0.22), 0.0);
            }
            for n in 0..3 {
                ball(&mut parts, -0.3 + 0.2 * n as f32, 0.0, 0.66 - 0.03 * n as f32, 0.05, dark, -0.06);
            }
        }
        Species::Bug => {
            let sway = (k.time * 2.2 + k.seed as f32).sin() * 0.06;
            for side in [-1.0, 1.0] {
                line(&mut parts, (0.3, 0.14 * side, 0.7), (0.6, (0.3 + sway) * side, 0.98), 0.05, dark);
                ball(&mut parts, 0.6, (0.3 + sway) * side, 0.98, 0.07, dark, 0.0);
            }
            line(&mut parts, (-0.3, -0.26, 0.5), (-0.3, 0.26, 0.5), 0.06, alpha(dark, 0.8));
        }
    }
    // Body and head, with a highlight.
    ball(&mut parts, -0.22, 0.0, 0.33, 0.31, mix(body, k.back, 0.14), 0.0);
    ball(&mut parts, 0.2, 0.0, 0.4, 0.37, body, 0.0);
    ball(&mut parts, 0.14, 0.0, 0.58, 0.16, alpha(rgb(0xffffff), 0.14), -0.2);
    // Face: only the eyes on the side towards the camera are seen.
    let wide = 1.0 + 0.3 * k.fear;
    let (_, head_depth) = st.p(0.2, 0.0, 0.4 + lift);
    for side in [-1.0, 1.0] {
        let (e, d) = st.p(0.47, 0.25 * side, 0.52 + lift);
        if d < head_depth - 0.02 {
            let r = 0.13 * s * wide * if weak { 0.8 } else { 1.0 };
            parts.push((d - 0.4, Part::Ball(e, r, rgb(0xf4f6fa))));
            let pupil = if k.pain > 0.4 { 0.0 } else { r * if k.fear > 0.3 { 0.38 } else { 0.56 } };
            let droop = if weak { r * 0.2 } else { 0.0 };
            parts.push((d - 0.5, Part::Ball((e.0 + k.gaze.0 * r * 0.35, e.1 + k.gaze.1 * r * 0.35 + droop), pupil, rgb(0x10131a))));
        }
    }
    paint(c, &mut parts);
    // A good bite sends up sparks. A bad one, a red burst.
    if k.joy > 0.05 || k.pain > 0.05 {
        let (top, _) = st.p(0.3, 0.0, 0.95 + lift);
        let (col, amount) = if k.pain > k.joy { (k.bad, k.pain) } else { (k.good, k.joy) };
        for n in 0..5 {
            let a = n as f32 * 1.26 + k.seed as f32;
            let reach = s * (0.25 + 0.5 * (1.0 - amount));
            c.disc(top.0 + a.cos() * reach, top.1 - a.sin().abs() * reach, (0.05 * s * amount).max(0.8), alpha(col, amount));
        }
    }
}

/// A predator standing in the diorama: long, spined, and grey while it rests.
pub fn hunter(c: &mut Canvas, st: &Stand, resting: bool, phase: f32, col: Color, back: Color, shadow: Color) {
    let s = st.s;
    let body = if resting { mix(col, back, 0.55) } else { mix(col, rgb(0x000000), 0.18) };
    let dark = mix(body, rgb(0x000000), 0.3);
    st.shadow(c, 1.5, alpha(shadow, 0.6));
    let mut parts: Vec<(f32, Part)> = Vec::with_capacity(20);
    let wag = if resting { 0.0 } else { phase.sin() * 0.22 };
    for (n, (f, r)) in [(-0.62, 0.22), (-0.3, 0.3), (0.05, 0.34), (0.42, 0.3)].into_iter().enumerate() {
        let sway = wag * (0.5 - n as f32 * 0.25);
        let (p, d) = st.p(f, sway, 0.4);
        parts.push((d, Part::Ball(p, r * s, if n == 3 { body } else { mix(body, dark, 0.25) })));
        if n < 3 {
            // Spines along the back.
            let (a, da) = st.p(f, sway, 0.4 + r);
            let (b, _) = st.p(f - 0.1, sway, 0.4 + r + 0.2);
            parts.push((da - 0.1, Part::Line(a, b, (0.08 * s).max(1.0), dark)));
        }
    }
    let ((ta, da), (tb, _), (tc, _)) = (st.p(-0.8, wag, 0.4), st.p(-1.15, wag * 1.6, 0.62), st.p(-1.15, wag * 1.6, 0.2));
    parts.push((da, Part::Line(ta, tb, (0.1 * s).max(1.0), dark)));
    parts.push((da, Part::Line(ta, tc, (0.1 * s).max(1.0), dark)));
    let (_, head_depth) = st.p(0.42, 0.0, 0.4);
    for side in [-1.0, 1.0] {
        let (e, d) = st.p(0.62, 0.17 * side, 0.52);
        if d < head_depth - 0.02 && s > 8.0 {
            parts.push((d - 0.4, Part::Ball(e, 0.09 * s, if resting { dark } else { rgb(0xffe9a8) })));
            if !resting {
                parts.push((d - 0.5, Part::Ball(e, 0.04 * s, rgb(0x10131a))));
            }
        }
    }
    paint(c, &mut parts);
}

/// Food standing in the diorama. Each kind keeps its own shape, and each
/// bite that is left is one piece.
#[allow(clippy::too_many_arguments)]
pub fn morsel(c: &mut Canvas, st: &Stand, kind: usize, left: u8, bites: u8, grow: f32, col: Color, shadow: Color) {
    let st = Stand { s: st.s * (0.35 + 0.65 * grow), ..*st };
    let s = st.s;
    st.shadow(c, 1.6, alpha(shadow, 0.4));
    let light = mix(col, rgb(0xffffff), 0.35);
    let n = left.clamp(1, bites.max(1)) as usize;
    match kind % 4 {
        0 => {
            // Berries and a leaf.
            for i in 0..n {
                let a = i as f32 * 2.1 + 0.4;
                let (p, _) = st.p(a.cos() * 0.42, a.sin() * 0.42, 0.5 + 0.12 * (i % 2) as f32);
                c.disc(p.0, p.1, 0.5 * s, col);
                c.disc(p.0 - 0.15 * s, p.1 - 0.18 * s, 0.15 * s, alpha(rgb(0xffffff), 0.3));
            }
            let ((a, _), (b, _)) = (st.p(0.0, 0.0, 1.0), st.p(0.3, 0.2, 1.45));
            c.line(a, b, (0.16 * s).max(1.0), rgb(0x5fae6b));
        }
        1 => {
            // Crystal shards standing up. They always face the camera.
            let flat = Stand { head: (1.0, 0.0), ..st };
            for i in 0..n {
                let off = (i as f32 - (n as f32 - 1.0) * 0.5) * 0.55;
                let tall = 1.7 - 0.25 * (i % 2) as f32;
                let ((l, _), (r, _), (top, _), (m, _)) = (flat.p(off - 0.28, 0.0, 0.0), flat.p(off + 0.28, 0.0, 0.0), flat.p(off + 0.08, 0.0, tall), flat.p(off, 0.0, 0.0));
                c.tri(l, r, top, col);
                c.tri(m, r, top, light);
            }
        }
        2 => {
            // A sprout: a stem and a leaf for each bite.
            let flat = Stand { head: (1.0, 0.0), ..st };
            let ((a, _), (b, _)) = (flat.p(0.0, 0.0, 0.0), flat.p(0.0, 0.0, 1.3));
            c.line(a, b, (0.14 * s).max(1.0), mix(col, rgb(0x000000), 0.2));
            for i in 0..n {
                let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                let (p, _) = flat.p(0.35 * side, 0.0, 0.5 + 0.28 * i as f32);
                c.disc(p.0, p.1, 0.3 * s, col);
            }
        }
        _ => {
            // Seeds lying on the ground.
            for i in 0..n {
                let a = i as f32 * 1.7;
                let (p, _) = st.p(a.cos() * 0.5, a.sin() * 0.5, 0.12);
                c.round(p.0 - 0.3 * s, p.1 - 0.18 * s, 0.6 * s, 0.36 * s, 0.18 * s, col);
            }
        }
    }
}

/// The outline a creature leaves for a moment when it dies, rising.
pub fn spirit(c: &mut Canvas, st: &Stand, age: f32, col: Color) {
    let (p, _) = st.p(0.0, 0.0, 0.4 + 1.4 * age);
    c.ring(p.0, p.1, 0.36 * st.s, (0.06 * st.s).max(1.0), alpha(col, 0.8 * (1.0 - age)));
}
