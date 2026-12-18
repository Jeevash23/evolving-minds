//! A brain of your own, added without changing the engine.
//!
//! This file is a whole program. It defines one brain, gives it a name,
//! and then becomes the `em` command line with that brain in it:
//!
//!     cargo run --release --example own_brain -- run crates/cli/examples/own-brain.yaml --seeds 4
//!     cargo run --release --example own_brain -- probe calibrate crates/cli/examples/own-brain.yaml
//!
//! The brain here is a leaky recurrent network. Each hidden unit has its
//! own inherited rate, between 0 and 1, at which it lets go of what it
//! held. A slow unit is a memory, a fast one a reflex, and evolution picks.
//! docs/ADDING-A-BRAIN.md walks through it.

use em_engine::body::{ObsLayout, ACT};
use em_engine::brain::{Brain, Group, Layout, Matrix};
use em_engine::detmath::squash;
use em_engine::key::Key;
use em_engine::Config;
use std::sync::Arc;

pub struct Leaky {
    layout: Layout,
    h: usize,
    prune: f32,
    // Where each part sits in a creature's state row.
    o_rec: usize,
    o_bias: usize,
    o_rate: usize,
    o_out: usize,
    o_bias_out: usize,
    o_gain: usize,
    o_act: usize,
}

impl Leaky {
    pub fn new(obs: &ObsLayout, hidden: usize, prune: f32) -> Leaky {
        let (n, h) = (obs.len, hidden.clamp(1, 64));
        // The state row, part by part. Everything up to `o_gain` comes from
        // the genome, so the genome is that long.
        let o_rec = n * h;
        let o_bias = o_rec + h * h;
        let o_rate = o_bias + h;
        let o_out = o_rate + h;
        let o_bias_out = o_out + h * ACT;
        let o_gain = o_bias_out + ACT;
        let o_act = o_gain + h;
        let matrix = |name, offset, rows, cols, src, dst| Matrix { name, offset, rows, cols, src, src_start: 0, dst, eta: None, plastic: false };
        let layout = Layout {
            name: "leaky",
            obs: n,
            act: ACT,
            genome_len: o_gain,
            state_len: o_act + h,
            // Group 0 is the senses and the last group the action. A group
            // in between that names where its activity and its gain sit can
            // be watched, recorded, knocked out and lesioned.
            groups: vec![
                Group { name: "obs", len: n, act: None, gain: None },
                Group { name: "hidden", len: h, act: Some(o_act), gain: Some(o_gain) },
                Group { name: "act", len: ACT, act: None, gain: None },
            ],
            // A matrix is stored column by column: the weights leaving one
            // source unit sit together. Naming them here is what lets brain
            // cost count synapses and the app draw the wiring.
            matrices: vec![matrix("obs>hidden", 0, h, n, 0, 1), matrix("hidden>hidden", o_rec, h, h, 1, 1), matrix("hidden>act", o_out, ACT, h, 1, 2)],
            rates: vec![],
        };
        Leaky { layout, h, prune, o_rec, o_bias, o_rate, o_out, o_bias_out, o_gain, o_act }
    }
}

impl Brain for Leaky {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Genome to brain. Weights below the pruning threshold become exactly
    /// zero, which is a synapse the creature does not pay for.
    fn develop(&self, genomes: &[f32], _keys: &[Key], states: &mut [f32]) {
        let (g, s) = (self.layout.genome_len, self.layout.state_len);
        for (state, genome) in states.chunks_exact_mut(s).zip(genomes.chunks_exact(g)) {
            for (k, (w, &gene)) in state.iter_mut().zip(genome).enumerate() {
                let weight = k < self.o_bias || (k >= self.o_out && k < self.o_bias_out);
                *w = if weight && gene.abs() < self.prune { 0.0 } else { gene };
            }
            // A rate gene is any number. The rate itself is between 0 and 1.
            for r in &mut state[self.o_rate..self.o_out] {
                *r = 0.5 * (squash(*r) + 1.0);
            }
            state[self.o_gain..self.o_act].fill(1.0);
            state[self.o_act..].fill(0.0);
        }
    }

    /// One tick for the creatures in `live`. Only the engine's own maths
    /// (`detmath`) is used, never the platform's, and sums are added in a
    /// fixed order, so the same run gives the same bytes on any machine.
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        let (n, h, s) = (self.layout.obs, self.h, self.layout.state_len);
        for &i in live {
            let i = i as usize;
            let state = &mut states[i * s..(i + 1) * s];
            let o = &obs[i * n..(i + 1) * n];
            let mut drive = [0.0f32; 64];
            drive[..h].copy_from_slice(&state[self.o_bias..self.o_rate]);
            for (j, &x) in o.iter().enumerate() {
                if x != 0.0 {
                    for r in 0..h {
                        drive[r] += x * state[j * h + r];
                    }
                }
            }
            for j in 0..h {
                let x = state[self.o_act + j];
                if x != 0.0 {
                    for r in 0..h {
                        drive[r] += x * state[self.o_rec + j * h + r];
                    }
                }
            }
            let mut out = [0.0f32; ACT];
            out.copy_from_slice(&state[self.o_bias_out..self.o_gain]);
            for r in 0..h {
                let rate = state[self.o_rate + r];
                let held = state[self.o_act + r];
                // Let go of some of what it held, take up some of the new.
                let now = ((1.0 - rate) * held + rate * squash(drive[r])) * state[self.o_gain + r];
                state[self.o_act + r] = now;
                for k in 0..ACT {
                    out[k] += now * state[self.o_out + r * ACT + k];
                }
            }
            for k in 0..ACT {
                act[i * ACT + k] = squash(out[k]);
            }
        }
    }
}

/// Give the brain its name. After this a config can say
/// `brain: { architecture: leaky }`.
pub fn register() {
    em_engine::brain::register("leaky", Arc::new(|cfg: &Config, obs: &ObsLayout| Box::new(Leaky::new(obs, cfg.brain.max_hidden, cfg.brain.prune_below)) as Box<dyn Brain>)).expect("the name leaky is free");
}

#[allow(dead_code)]
fn main() {
    register();
    em_cli::run();
}
