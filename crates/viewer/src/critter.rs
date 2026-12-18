//! The inhabitants. Everything that lives in the world is drawn here: the
//! creatures, the predators that hunt them, and the food.
//!
//! The drawings carry data. A creature's colour is its lineage, its shape
//! is its brain architecture, its eyes follow what its vision rays report,
//! its tail beats with its thrust, and its face shows a good bite, a bad
//! bite, hunger and fear. Nothing here is decoration only.
//!
//! Detail follows size. A creature a few pixels long is a body, a tail and
//! two dots. The same creature filling the view breathes and blinks.

use crate::draw::{alpha, mix, rgb, Canvas, Color};

#[derive(Clone, Copy, PartialEq)]
pub enum Species {
    /// Reflex: the plainest. A paddle tail and nothing else.
    Pip,
    /// Recurrent: a forked tail and a ring on its back, for the loop that
    /// keeps its memory.
    Loop,
    /// Plastic: side fins and a row of spots, the weights that change.
    Frill,
    /// Insect-style: antennae and a banded body.
    Bug,
}

impl Species {
    pub fn of(architecture: &str) -> Species {
        match architecture {
            // The grow brain is a recurrent brain whose size is inherited.
            "recurrent" | "grow" => Species::Loop,
            "plastic" | "grow-plastic" => Species::Frill,
            "insect" => Species::Bug,
            _ => Species::Pip,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Species::Pip => "pip",
            Species::Loop => "looper",
            Species::Frill => "frill",
            Species::Bug => "feeler",
        }
    }
}

/// Everything a drawing of one creature depends on.
#[derive(Clone, Copy)]
pub struct Look {
    pub species: Species,
    pub col: Color,
    /// Body length in pixels.
    pub size: f32,
    /// Heading and gaze on screen, unit vectors. A zero gaze looks ahead.
    pub dir: (f32, f32),
    pub gaze: (f32, f32),
    pub thrust: f32,
    pub turn: f32,
    /// 1 well fed, 0 about to starve.
    pub energy: f32,
    /// A good bite, a bad bite, a predator in view: each 0 to 1, fading.
    pub joy: f32,
    pub pain: f32,
    pub fear: f32,
    /// Tail beat, advancing with distance swum. Then the frame clock.
    pub phase: f32,
    pub time: f32,
    /// Which creature this is, so no two blink together.
    pub seed: u32,
    /// The colour behind it, for eyelids and bites.
    pub back: Color,
    pub shadow: Color,
    pub good: Color,
    pub bad: Color,
}

fn add(a: (f32, f32), u: (f32, f32), f: f32, p: (f32, f32), l: f32) -> (f32, f32) {
    (a.0 + u.0 * f + p.0 * l, a.1 + u.1 * f + p.1 * l)
}

pub fn hash(n: u32) -> f32 {
    let mut x = n.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2c1b_3c6d);
    x ^= x >> 12;
    (x & 0xffff) as f32 / 65535.0
}

/// A name for a creature, made from its id. The id stays the real
/// identity. The name is only easier to say.
pub fn name(id: i64) -> String {
    const A: [&str; 16] = ["mi", "ro", "ka", "lu", "te", "no", "vi", "sa", "po", "ne", "ju", "ba", "ti", "o", "el", "zu"];
    const B: [&str; 12] = ["ro", "li", "ko", "na", "mu", "pi", "ta", "bo", "ri", "xa", "lo", "ne"];
    let n = id.unsigned_abs() as usize;
    let mut s = format!("{}{}", A[n % 16], B[(n / 16) % 12]);
    if (n / 192) % 3 == 0 {
        s.push_str(A[(n / 576) % 16]);
    }
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

/// A creature with nothing to do: the one that keeps you company on an
/// empty screen. It idles, looks about and blinks.
pub fn mascot(c: &mut Canvas, at: (f32, f32), size: f32, species: Species, col: Color, time: f32) {
    let t = c.t;
    let look_at = (time * 0.5).sin() * 0.6;
    let dir = (0.94f32, -0.342f32);
    let gaze = (dir.0 * look_at.cos() - dir.1 * look_at.sin(), dir.1 * look_at.cos() + dir.0 * look_at.sin());
    let k = Look {
        species, col, size, dir, gaze, thrust: 0.12, turn: 0.0, energy: 1.0, joy: 0.0, pain: 0.0, fear: 0.0,
        phase: time * 2.4, time, seed: 7, back: t.well, shadow: t.shadow, good: t.success, bad: t.danger,
    };
    creature(c, at, &k);
}

pub fn creature(c: &mut Canvas, at: (f32, f32), k: &Look) {
    let s = k.size;
    let u = k.dir;
    let p = (-u.1, u.0);
    let rich = s >= 16.0;
    let mid = s >= 7.0;
    // How it carries itself: stretched when swimming hard, slack when
    // starving, flinching back from a bad bite, trembling when afraid.
    let hunger = (1.0 - k.energy / 0.35).clamp(0.0, 1.0);
    let breath = if rich { 1.0 + 0.025 * (k.time * 2.2 + k.seed as f32).sin() } else { 1.0 };
    let stretch = 1.0 + 0.16 * k.thrust - 0.05 * k.turn.abs() - 0.07 * hunger;
    let shake = if k.fear > 0.05 { (k.time * 38.0 + k.seed as f32).sin() * 0.025 * k.fear * s } else { 0.0 };
    let at = add(at, u, -k.pain * 0.14 * s, p, shake);
    let mut body = mix(k.col, k.back, 0.5 * hunger);
    body = mix(body, k.bad, 0.6 * k.pain);
    let dark = mix(body, rgb(0x000000), 0.28);
    let light = mix(body, rgb(0xffffff), 0.32);

    if mid {
        // A soft shadow below and a little behind: it sits on the ground.
        c.shadow(at.0 - s * 0.42, at.1 - s * 0.26 + s * 0.2, s * 0.84, s * 0.6, s * 0.3, s * 0.22, alpha(k.shadow, 0.55));
    }

    // Tail. It swings with the beat and trails to the outside of a turn.
    let swing = k.phase.sin() * (0.22 + 0.5 * k.thrust) * (1.0 - 0.6 * hunger) - k.turn * 0.35;
    let base = add(at, u, -0.4 * s * stretch, p, 0.0);
    let dir1 = (-(u.0 * swing.cos() - p.0 * swing.sin()), -(u.1 * swing.cos() - p.1 * swing.sin()));
    let tip = (base.0 + dir1.0 * s * 0.36, base.1 + dir1.1 * s * 0.36);
    let across = (-dir1.1, dir1.0);
    match k.species {
        Species::Pip => {
            c.capsule(base, tip, (s * 0.16).max(1.0), dark);
            c.ellipse(tip.0 + dir1.0 * s * 0.06, tip.1 + dir1.1 * s * 0.06, s * 0.17, s * 0.12, dir1, dark);
        }
        Species::Loop => {
            c.capsule(base, tip, (s * 0.15).max(1.0), dark);
            for side in [-1.0f32, 1.0] {
                let lobe = (tip.0 + dir1.0 * s * 0.22 + across.0 * s * 0.2 * side, tip.1 + dir1.1 * s * 0.22 + across.1 * s * 0.2 * side);
                let along = ((lobe.0 - tip.0) / (s * 0.3), (lobe.1 - tip.1) / (s * 0.3));
                let n = (along.0 * along.0 + along.1 * along.1).sqrt().max(1e-4);
                c.ellipse((tip.0 + lobe.0) * 0.5, (tip.1 + lobe.1) * 0.5, s * 0.2, s * 0.085, (along.0 / n, along.1 / n), dark);
            }
        }
        Species::Frill => {
            // A long ribbon in two parts, the second swinging further.
            let swing2 = swing * 1.8;
            let dir2 = (-(u.0 * swing2.cos() - p.0 * swing2.sin()), -(u.1 * swing2.cos() - p.1 * swing2.sin()));
            let end = (tip.0 + dir2.0 * s * 0.34, tip.1 + dir2.1 * s * 0.34);
            c.capsule(base, tip, (s * 0.2).max(1.0), dark);
            c.capsule(tip, end, (s * 0.12).max(1.0), dark);
        }
        Species::Bug => {
            // A banded abdomen that tapers to a point.
            c.ellipse(base.0 + dir1.0 * s * 0.1, base.1 + dir1.1 * s * 0.1, s * 0.24, s * 0.2, dir1, dark);
            c.tri((tip.0 + across.0 * s * 0.1, tip.1 + across.1 * s * 0.1), (tip.0 - across.0 * s * 0.1, tip.1 - across.1 * s * 0.1), (tip.0 + dir1.0 * s * 0.2, tip.1 + dir1.1 * s * 0.2), dark);
        }
    }

    // Side fins, for the species that has them. They row as it swims.
    if k.species == Species::Frill && mid {
        let row = (k.phase * 1.3).sin() * 0.25 * (0.3 + k.thrust);
        for side in [-1.0f32, 1.0] {
            let root = add(at, u, -0.02 * s, p, 0.34 * s * side / stretch);
            let out = (p.0 * side * (0.9 + row) - u.0 * (0.45 - row), p.1 * side * (0.9 + row) - u.1 * (0.45 - row));
            let n = (out.0 * out.0 + out.1 * out.1).sqrt().max(1e-4);
            c.ellipse(root.0 + out.0 / n * s * 0.14, root.1 + out.1 / n * s * 0.14, s * 0.2, s * 0.1, (out.0 / n, out.1 / n), mix(body, rgb(0xffffff), 0.18));
        }
    }
    // Antennae, for the species that has them. They sway as it moves.
    if k.species == Species::Bug && mid {
        let sway = (k.phase * 0.7).sin() * 0.12;
        for side in [-1.0f32, 1.0] {
            let root = add(at, u, 0.36 * s * stretch, p, 0.16 * s * side);
            let end = add(root, u, 0.3 * s, p, (0.26 + sway * side) * s * side);
            c.line(root, end, (s * 0.05).max(1.0), dark);
            c.disc(end.0, end.1, (s * 0.07).max(1.0), dark);
        }
    }

    // Body, with a paler face and belly towards the front.
    let centre = add(at, u, -0.03 * s, p, 0.0);
    c.ellipse(centre.0, centre.1, s * 0.52 * stretch * breath, s * 0.42 / stretch * breath, u, body);
    if mid {
        let face = add(at, u, 0.1 * s, p, 0.0);
        c.ellipse(face.0, face.1, s * 0.34 * stretch, s * 0.29 / stretch, u, mix(body, light, 0.55));
    }
    if rich {
        // The marking that tells the species apart at a glance.
        let back = add(at, u, -0.26 * s * stretch, p, 0.0);
        match k.species {
            Species::Pip => {}
            Species::Loop => {
                let q = add(back, u, -0.06 * s, p, 0.0);
                c.ring(q.0, q.1, s * 0.085, (s * 0.035).max(1.0), alpha(dark, 0.9));
            }
            Species::Frill => {
                for (f, r) in [(-0.14f32, 0.05f32), (-0.27, 0.042), (-0.38, 0.032)] {
                    let q = add(at, u, f * s * stretch, p, 0.0);
                    c.disc(q.0, q.1, s * r, dark);
                }
            }
            Species::Bug => {
                for f in [-0.16f32, -0.3] {
                    let q = add(at, u, f * s * stretch, p, 0.0);
                    let w = s * 0.36 / stretch * (1.0 - (f + 0.03).abs() * 1.1);
                    c.capsule((q.0 + p.0 * w, q.1 + p.1 * w), (q.0 - p.0 * w, q.1 - p.1 * w), s * 0.045, alpha(dark, 0.8));
                }
            }
        }
        // A soft highlight, always from the same side: the light is above.
        c.ellipse(centre.0 - s * 0.1, centre.1 - s * 0.14, s * 0.2, s * 0.1, (0.94, -0.34), alpha(rgb(0xffffff), 0.16));
    }

    // Eyes. They look at what the creature sees, widen with fear, droop
    // with hunger, squeeze shut on a bad bite, and blink now and then.
    let eye_f = 0.2 * s * stretch;
    let eye_l = 0.21 * s / stretch;
    if !mid {
        for side in [-1.0f32, 1.0] {
            let e = add(at, u, eye_f, p, eye_l * side);
            c.disc(e.0, e.1, (s * 0.1).max(0.8), rgb(0x10131a));
        }
        if k.joy > 0.2 || k.pain > 0.2 {
            let m = add(at, u, 0.62 * s, p, 0.0);
            c.ring(m.0, m.1, s * 0.3, 1.2, if k.joy >= k.pain { k.good } else { k.bad });
        }
        return;
    }
    let period = 3.2 + hash(k.seed) * 4.0;
    let blink = rich && (k.time + hash(k.seed ^ 77) * period) % period > period - 0.13;
    let gaze = if k.gaze == (0.0, 0.0) { u } else { k.gaze };
    let wide = 1.0 + 0.3 * k.fear;
    for side in [-1.0f32, 1.0] {
        let e = add(at, u, eye_f, p, eye_l * side);
        let r = s * 0.15 * wide;
        if k.pain > 0.45 || blink {
            // Shut: a short dark line.
            c.capsule(add(e, u, -r * 0.7, p, 0.0), add(e, u, r * 0.7, p, 0.0), (s * 0.05).max(1.0), rgb(0x10131a));
            continue;
        }
        c.disc(e.0, e.1, r * 1.12, alpha(rgb(0x10131a), 0.35));
        c.disc(e.0, e.1, r, rgb(0xf6f8fb));
        let pr = s * 0.085 * (1.0 - 0.3 * k.fear);
        let look = (r - pr) * 0.85;
        c.disc(e.0 + gaze.0 * look, e.1 + gaze.1 * look, pr, rgb(0x10131a));
        if rich {
            c.disc(e.0 + gaze.0 * look - pr * 0.3, e.1 + gaze.1 * look - pr * 0.35, pr * 0.32, rgb(0xffffff));
            if hunger > 0.3 {
                // A heavy lid from the back of the eye.
                let lid = add(e, u, -r * (1.5 - 0.7 * hunger), p, 0.0);
                c.disc(lid.0, lid.1, r * 1.05, mix(body, light, 0.3));
            }
        }
    }
    if rich {
        // Mouth: a dot that opens to chew, and cheeks that glow when fed.
        let chew = (k.joy.max(k.pain) * (k.time * 22.0).sin().abs()).max(0.0);
        let m = add(at, u, 0.44 * s * stretch, p, 0.0);
        c.ellipse(m.0, m.1, s * (0.035 + 0.05 * chew), s * (0.05 + 0.03 * chew), u, rgb(0x2a1a22));
        if k.joy > 0.05 {
            for side in [-1.0f32, 1.0] {
                let q = add(at, u, 0.3 * s, p, 0.3 * s * side / stretch);
                c.disc(q.0, q.1, s * 0.07, alpha(rgb(0xff8fa8), 0.55 * k.joy));
            }
        }
        if k.fear > 0.3 {
            // A bead of sweat.
            let q = add(at, u, 0.05 * s, p, -0.46 * s);
            c.ellipse(q.0, q.1, s * 0.05, s * 0.035, u, alpha(rgb(0xbfe6ff), 0.8 * k.fear));
        }
    }
    // A bite, seen from across the world: sparks for good food, a jagged
    // burst for bad.
    let m = add(at, u, 0.6 * s, p, 0.0);
    if k.joy > 0.02 {
        let out = (1.0 - k.joy) * 0.55 + 0.2;
        for n in 0..5 {
            let a = n as f32 * 1.257 + hash(k.seed + n) * 0.6;
            let q = (m.0 + (u.0 * a.cos() - p.0 * a.sin()) * s * out, m.1 + (u.1 * a.cos() - p.1 * a.sin()) * s * out);
            c.disc(q.0, q.1, (s * 0.055 * (0.5 + k.joy)).max(1.0), alpha(k.good, k.joy));
        }
    }
    if k.pain > 0.02 {
        let out = (1.0 - k.pain) * 0.3 + 0.22;
        for n in 0..4 {
            let a = n as f32 * 1.571 + 0.785;
            let d = (u.0 * a.cos() - p.0 * a.sin(), u.1 * a.cos() - p.1 * a.sin());
            c.capsule((m.0 + d.0 * s * out * 0.5, m.1 + d.1 * s * out * 0.5), (m.0 + d.0 * s * out, m.1 + d.1 * s * out), (s * 0.05).max(1.0), alpha(k.bad, k.pain));
        }
    }
}

/// What is left for a moment where a creature died: its outline, rising
/// and fading. `age` runs from 0 to 1.
pub fn ghost(c: &mut Canvas, at: (f32, f32), size: f32, age: f32, col: Color) {
    let a = (1.0 - age).clamp(0.0, 1.0);
    let y = at.1 - age * size * 0.9;
    let r = size * (0.34 + 0.12 * age);
    c.ring(at.0, y, r, (size * 0.05).max(1.0), alpha(col, 0.7 * a));
    if size >= 10.0 {
        for side in [-1.0f32, 1.0] {
            c.disc(at.0 + side * r * 0.38, y - r * 0.1, (size * 0.045).max(1.0), alpha(col, 0.7 * a));
        }
    }
}

/// A predator: long, dark and spined, with a jaw that opens on the hunt.
/// It lies slack with its eyes shut while it rests after a strike.
#[allow(clippy::too_many_arguments)]
pub fn predator(c: &mut Canvas, at: (f32, f32), dir: (f32, f32), s: f32, resting: bool, phase: f32, time: f32, col: Color, shadow: Color) {
    let u = dir;
    let p = (-u.1, u.0);
    let body = if resting { mix(col, rgb(0x55595f), 0.45) } else { mix(col, rgb(0x000000), 0.12) };
    let dark = mix(body, rgb(0x000000), 0.4);
    let mid = s >= 9.0;
    if mid {
        c.shadow(at.0 - s * 0.6, at.1 - s * 0.3 + s * 0.16, s * 1.2, s * 0.7, s * 0.3, s * 0.25, alpha(shadow, 0.6));
        if !resting {
            c.shadow(at.0 - s * 0.6, at.1 - s * 0.6, s * 1.2, s * 1.2, s * 0.6, s * 0.5, alpha(col, 0.12));
        }
    }
    // A crescent tail on a thick stalk.
    let swing = if resting { 0.08 * (time * 0.8).sin() } else { phase.sin() * 0.45 };
    let base = add(at, u, -0.5 * s, p, 0.0);
    let d = (-(u.0 * swing.cos() - p.0 * swing.sin()), -(u.1 * swing.cos() - p.1 * swing.sin()));
    let tip = (base.0 + d.0 * s * 0.32, base.1 + d.1 * s * 0.32);
    let x = (-d.1, d.0);
    c.capsule(base, tip, (s * 0.16).max(1.2), dark);
    for side in [-1.0f32, 1.0] {
        c.tri(tip, (tip.0 + d.0 * s * 0.3 + x.0 * s * 0.3 * side, tip.1 + d.1 * s * 0.3 + x.1 * s * 0.3 * side), (tip.0 + d.0 * s * 0.1, tip.1 + d.1 * s * 0.1), dark);
    }
    // Body and a pointed snout.
    c.ellipse(at.0, at.1, s * 0.62, s * 0.3, u, body);
    let nose = add(at, u, 0.86 * s, p, 0.0);
    let gape = if resting { 0.0 } else { 0.1 + 0.07 * (time * 9.0).sin().abs() };
    for side in [-1.0f32, 1.0] {
        let jaw = add(nose, u, 0.0, p, gape * s * side);
        c.tri(add(at, u, 0.4 * s, p, 0.27 * s * side), add(at, u, 0.4 * s, p, -0.02 * s * side), jaw, body);
        if mid && !resting {
            // Teeth along the inside of each jaw.
            for f in [0.5f32, 0.62, 0.74] {
                let root = add(at, u, f * s, p, (0.02 + (0.86 - f) * 0.1 + gape * (f - 0.4) / 0.46) * s * side * 0.6);
                c.tri(root, add(root, u, 0.05 * s, p, 0.0), add(root, u, 0.025 * s, p, -0.06 * s * side), rgb(0xf6f8fb));
            }
        }
    }
    if mid {
        // Spines down the back.
        for f in [0.15f32, -0.08, -0.3] {
            let q = add(at, u, f * s, p, 0.0);
            c.tri(add(q, u, 0.1 * s, p, 0.0), add(q, u, -0.1 * s, p, 0.07 * s), add(q, u, -0.1 * s, p, -0.07 * s), dark);
        }
        // Eyes set forward under a heavy brow.
        for side in [-1.0f32, 1.0] {
            let e = add(at, u, 0.36 * s, p, 0.17 * s * side);
            if resting {
                c.capsule(add(e, u, -0.06 * s, p, 0.0), add(e, u, 0.06 * s, p, 0.0), (s * 0.035).max(1.0), dark);
            } else {
                c.ellipse(e.0, e.1, s * 0.075, s * 0.05, u, rgb(0xfff2c9));
                c.ellipse(e.0 + u.0 * s * 0.02, e.1 + u.1 * s * 0.02, s * 0.03, s * 0.05, u, rgb(0x10131a));
                c.capsule(add(e, u, -0.09 * s, p, 0.1 * s * side), add(e, u, 0.1 * s, p, 0.02 * s * side), (s * 0.04).max(1.0), dark);
            }
        }
    } else {
        for side in [-1.0f32, 1.0] {
            let e = add(at, u, 0.36 * s, p, 0.16 * s * side);
            c.disc(e.0, e.1, (s * 0.06).max(0.8), rgb(0xfff2c9));
        }
    }
}

/// One food item. The four cues differ in shape as well as colour: a
/// cluster of berries, a clump of crystals, a tuft of sprouts and a pile of
/// seeds. An item is made of one piece per bite, so each bite visibly takes
/// a piece away. `grow` runs from 0 to 1 while it regrows.
#[allow(clippy::too_many_arguments)]
pub fn food(c: &mut Canvas, at: (f32, f32), r: f32, kind: usize, left: u8, bites: u8, grow: f32, col: Color) {
    // A little overshoot as it pops up.
    let g = grow.clamp(0.0, 1.0);
    let r = r * (g * (1.0 + 0.6 * (1.0 - g)));
    if r < 0.6 {
        return;
    }
    let (x, y) = at;
    let dark = mix(col, rgb(0x000000), 0.3);
    let light = mix(col, rgb(0xffffff), 0.45);
    let small = r < 3.2;
    let n = bites.max(1) as usize;
    let have = (left as usize).min(n);
    // Too small for pieces: one mark whose size says how much is left.
    if small {
        let q = r * (0.55 + 0.45 * have as f32 / n as f32);
        match kind % 4 {
            0 => c.disc(x, y, q, col),
            1 => {
                c.tri((x, y - q * 1.3), (x + q * 0.9, y), (x, y + q * 1.3), col);
                c.tri((x, y - q * 1.3), (x, y + q * 1.3), (x - q * 0.9, y), col);
            }
            2 => c.tri((x, y - q * 1.2), (x + q * 1.05, y + q * 0.8), (x - q * 1.05, y + q * 0.8), col),
            _ => c.round(x - q * 0.9, y - q * 0.9, q * 1.8, q * 1.8, q * 0.4, col),
        }
        return;
    }
    c.shadow(x - r, y - r * 0.6 + r * 0.3, r * 2.0, r * 1.5, r * 0.7, r * 0.5, alpha(col, 0.10));
    // Where the pieces sit: the first in the middle, the rest around it.
    // The last pieces are the first to be eaten.
    let spot = |k: usize| -> (f32, f32, f32) {
        if n == 1 {
            return (x, y, r);
        }
        let size = r * (0.78 - 0.07 * n.min(5) as f32);
        if k == 0 {
            return (x - r * 0.08, y + r * 0.12, size * 1.12);
        }
        let a = -1.2 + (k - 1) as f32 * (std::f32::consts::TAU / (n - 1).max(2) as f32) * 0.9;
        (x + a.cos() * r * 0.62, y + a.sin() * r * 0.55, size)
    };
    for k in (0..have).rev() {
        let (px, py, q) = spot(k);
        match kind % 4 {
            0 => {
                c.disc(px, py, q, if k % 2 == 0 { col } else { mix(col, rgb(0x000000), 0.1) });
                c.disc(px - q * 0.3, py - q * 0.32, q * 0.27, alpha(rgb(0xffffff), 0.38));
            }
            1 => {
                // A shard, leaning away from the middle, one face lit.
                let lean = (px - x) / r * 0.5;
                let (top, bot) = ((px + lean * q, py - q * 1.35), (px - lean * q * 0.3, py + q * 0.9));
                let (lft, rgt) = ((px - q * 0.62, py - q * 0.1), (px + q * 0.62, py - q * 0.1));
                c.tri(top, rgt, bot, col);
                c.tri(top, bot, lft, mix(col, rgb(0x000000), 0.18));
                c.tri(top, (px + q * 0.2, py - q * 0.15), (px - q * 0.25, py - q * 0.15), light);
            }
            2 => {
                let lean = (px - x) / r * 0.6;
                c.tri((px + lean * q, py - q * 1.3), (px + q * 0.55, py + q * 0.7), (px - q * 0.55, py + q * 0.7), if k % 2 == 0 { col } else { light });
            }
            _ => {
                c.round(px - q * 0.8, py - q * 0.6, q * 1.6, q * 1.2, q * 0.5, col);
                c.round(px - q * 0.5, py - q * 0.4, q * 0.6, q * 0.3, q * 0.15, alpha(rgb(0xffffff), 0.35));
            }
        }
    }
    if kind % 4 == 0 && have > 0 {
        // A stalk and a leaf on the berries.
        c.capsule((x, y - r * 0.7), (x + r * 0.12, y - r * 1.25), (r * 0.14).max(1.0), dark);
        c.ellipse(x + r * 0.46, y - r * 1.18, r * 0.36, r * 0.17, (0.9, -0.44), dark);
    }
}
