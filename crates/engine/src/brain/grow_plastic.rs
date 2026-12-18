//! Grow-plastic: a plastic brain whose number of units is inherited and can
//! change. It is to the plastic brain what `grow` is to the recurrent one,
//! and is added through the registry in the same way. The plastic brain
//! itself is untouched. Its step is used as it is.
//!
//! The arrays have a fixed shape, for `brain.max_hidden` units, and a mask
//! says which units exist. The genome is the genome of a plastic brain of
//! that size followed by one mask gene for each unit, exactly 1 or exactly
//! 0. A unit that does not exist is silent. Every weight to and from it
//! develops to zero and so does every learning rate, so the rule cannot
//! bring the synapse back during life, and the unit costs nothing where
//! brains are charged for neurons and synapses.
//!
//! The structural mutations are those of `grow`, with the same rates:
//!
//! - a unit that does not exist is switched on, with weights and rule
//!   parameters drawn afresh as in generation 0,
//! - a unit that exists is copied into one that does not, with its bias,
//!   what it reads and the rules by which that changes. The copy sends
//!   nothing yet. Its weights to the actions are zero and so are their
//!   learning rates, with the rest of the original's rule kept for the day
//!   a mutation gives them a rate. So the brain does and learns exactly
//!   what it did, for the whole life, and the copy is free to change,
//! - a unit that exists is removed, down to one unit.
//!
//! The copy is not the half and half of `grow`. Two halves of a weight,
//! each learning at half the rate, are the one weight only until it meets
//! the clip of the plastic brain, where one weight stops and two halves go
//! on. In brains of generation 0 that happened in most lives.

use super::*;
use crate::config::GenomeCfg;

pub const NAME: &str = "grow-plastic";

/// The parts of a synapse's rule after its starting weight: A, B, C, D and
/// the learning rate, which comes last.
const RULE: usize = 5;

pub struct GrowPlastic {
    inner: plastic::Plastic,
    layout: Layout,
    obs: usize,
    h: usize,
    /// Units of a creature of generation 0.
    start: usize,
    /// Genes of the plastic brain inside. The mask genes follow.
    g: usize,
    // Offsets in a genome and in a state row, which start alike. All are
    // read off the plastic brain's own map of its state.
    n1: usize,
    n2: usize,
    o_w2: usize,
    o_bh: usize,
    o_c1: usize,
    o_c2: usize,
    o_gain: usize,
}

impl GrowPlastic {
    pub fn new(obs: usize, h: usize, start: usize, prune: f32) -> Self {
        let inner = plastic::Plastic::new(obs, h, prune);
        let mut layout = inner.layout().clone();
        let g = layout.genome_len;
        layout.name = NAME;
        layout.genome_len = g + h;
        let (n1, n2) = (obs * h, h * ACT);
        let o_w2 = layout.matrices[1].offset;
        let o_bh = o_w2 + n2;
        let rate = |m: usize| layout.matrices[m].eta.expect("every synapse of the plastic brain has a learning rate");
        let (o_c1, o_c2) = (rate(0) - (RULE - 1) * n1, rate(1) - (RULE - 1) * n2);
        let o_gain = layout.groups[1].gain.expect("the plastic brain has a gain for each unit");
        assert!(layout.matrices[0].offset == 0 && o_gain == g && o_c2 == o_c1 + RULE * n1, "the plastic brain's map of its state is not the one this brain was written for");
        let start = if start == 0 { (h / 4).max(1) } else { start.min(h) };
        GrowPlastic { inner, layout, obs, h, start, g, n1, n2, o_w2, o_bh, o_c1, o_c2, o_gain }
    }

    /// The synapse from sense `j` to unit `u`, and from unit `u` to action
    /// `a`, as an index into its matrix.
    fn read(&self, j: usize, u: usize) -> usize {
        j * self.h + u
    }
    fn sent(u: usize, a: usize) -> usize {
        u * ACT + a
    }

    /// Every gene of a genome that belongs to unit `u`: its bias, and for
    /// each synapse it reads or sends the starting weight and the five
    /// parts of its rule.
    fn genes_of(&self, u: usize, mut visit: impl FnMut(usize)) {
        visit(self.o_bh + u);
        for j in 0..self.obs {
            let at = self.read(j, u);
            visit(at);
            for k in 0..RULE {
                visit(self.o_c1 + k * self.n1 + at);
            }
        }
        for a in 0..ACT {
            let at = Self::sent(u, a);
            visit(self.o_w2 + at);
            for k in 0..RULE {
                visit(self.o_c2 + k * self.n2 + at);
            }
        }
    }
}

impl Brain for GrowPlastic {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn develop(&self, genomes: &[f32], keys: &[Key], states: &mut [f32]) {
        let (g, h) = (self.g, self.h);
        let mut inner = Vec::with_capacity(genomes.len() / (g + h) * g);
        for row in genomes.chunks_exact(g + h) {
            inner.extend_from_slice(&row[..g]);
        }
        self.inner.develop(&inner, keys, states);
        for (s, row) in states.chunks_exact_mut(self.layout.state_len).zip(genomes.chunks_exact(g + h)) {
            for u in 0..h {
                if row[g + u] == 0.0 {
                    // A unit that does not exist: silent, no synapse, and
                    // no learning rate that could make one.
                    s[self.o_gain + u] = 0.0;
                    self.genes_of(u, |at| s[at] = 0.0);
                }
            }
        }
    }

    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        self.inner.step(states, live, obs, act);
    }

    fn seed_genome(&self, genome: &mut [f32]) {
        for u in 0..self.h {
            genome[self.g + u] = (u < self.start) as u8 as f32;
        }
    }

    fn restructure(&self, cfg: &GenomeCfg, key: Key, parent: &[f32], child: &mut [f32]) {
        let (g, h) = (self.g, self.h);
        // The mask is inherited as it is. Noise and switched-off genes are
        // for weights and rules.
        child[g..].copy_from_slice(&parent[g..]);
        let Some(kind) = grow::kind(cfg, key) else { return };
        let on: Vec<usize> = (0..h).filter(|&u| child[g + u] != 0.0).collect();
        let off: Vec<usize> = (0..h).filter(|&u| child[g + u] == 0.0).collect();
        let pick = |list: &[usize], k: u64| list[key.derive(k).below(list.len() as u32) as usize];
        match kind {
            // Switch on a unit that does not exist, with fresh genes.
            grow::ON if !off.is_empty() => {
                let u = pick(&off, 2);
                child[g + u] = 1.0;
                let fresh = key.derive(3);
                self.genes_of(u, |at| child[at] = cfg.init_sigma * fresh.derive(at as u64).stream().gauss_pair().0);
            }
            // Copy a unit into one that does not exist.
            grow::COPY if !off.is_empty() && !on.is_empty() => {
                let (u, v) = (pick(&on, 2), pick(&off, 4));
                child[g + v] = 1.0;
                child[self.o_bh + v] = child[self.o_bh + u];
                // What the copy reads, and the rule on it, are the original's.
                for j in 0..self.obs {
                    let (from, to) = (self.read(j, u), self.read(j, v));
                    child[to] = child[from];
                    for k in 0..RULE {
                        child[self.o_c1 + k * self.n1 + to] = child[self.o_c1 + k * self.n1 + from];
                    }
                }
                // The copy sends nothing yet and cannot learn to: no weight
                // and no learning rate, with the original's rule otherwise.
                for a in 0..ACT {
                    let (from, to) = (Self::sent(u, a), Self::sent(v, a));
                    child[self.o_w2 + to] = 0.0;
                    for k in 0..RULE - 1 {
                        child[self.o_c2 + k * self.n2 + to] = child[self.o_c2 + k * self.n2 + from];
                    }
                    child[self.o_c2 + (RULE - 1) * self.n2 + to] = 0.0;
                }
            }
            // Remove a unit, but never the last one.
            grow::REMOVE if on.len() > 1 => {
                child[g + pick(&on, 2)] = 0.0;
            }
            _ => {}
        }
    }

    fn units(&self, state: &[f32]) -> Option<u32> {
        Some((0..self.h).filter(|&u| state[self.o_gain + u] != 0.0).count() as u32)
    }
}

/// The factory the registry holds for this brain.
pub fn factory() -> Factory {
    std::sync::Arc::new(|cfg: &Config, obs: &ObsLayout| Box::new(GrowPlastic::new(obs.len, cfg.brain.max_hidden, cfg.brain.start_hidden, cfg.brain.prune_below)) as Box<dyn Brain>)
}
