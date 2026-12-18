//! Grow: a recurrent brain whose number of units is inherited and can
//! change. Evolution can tune the other brains and cannot add to them.
//!
//! The arrays have a fixed shape, for `brain.max_hidden` units, and a mask
//! says which units exist. The genome is the genome of a recurrent brain of
//! that size followed by one mask gene for each unit, exactly 1 for a unit
//! that exists and exactly 0 for one that does not. A unit that does not
//! exist is silent, and every weight to and from it develops to zero, so it
//! costs nothing where brains are charged for neurons and synapses.
//!
//! With `genome.structure_rate` a birth can carry one structural mutation,
//! each of three kinds with equal chance. With `genome.structure_on_rate`,
//! `genome.structure_copy_rate` and `genome.structure_remove_rate` each
//! kind has a chance of its own. Either way a birth carries at most one:
//!
//! - a unit that does not exist is switched on, with weights drawn afresh
//!   as in generation 0,
//! - a unit that exists is copied into one that does not, with its weights.
//!   The two then share what the one sent on, each sending half, so the
//!   brain does what it did and the copy is free to change,
//! - a unit that exists is removed, down to one unit.
//!
//! The brain is added through the registry (`brain::register`), like a
//! brain from outside the engine, and wraps the recurrent brain for its
//! step. The four older brains are untouched.

use super::*;
use crate::config::GenomeCfg;

pub const NAME: &str = "grow";

/// The three structural mutations.
pub const ON: u32 = 0;
pub const COPY: u32 = 1;
pub const REMOVE: u32 = 2;

/// Whether a brain of this name has a number of units that is inherited.
pub fn grows(architecture: &str) -> bool {
    architecture == NAME || architecture == super::grow_plastic::NAME
}

/// Which structural mutation a birth carries, if any. With one rate for
/// all three (`genome.structure_rate`) a first draw says whether there is
/// one and a second says which, as it always did. With a rate for each
/// kind one draw says both: the three rates are laid end to end from 0 and
/// the draw falls in one of them or beyond them all.
pub fn kind(cfg: &GenomeCfg, key: Key) -> Option<u32> {
    if cfg.separate_structure() {
        let draw = key.derive(0).f32();
        let on = cfg.structure_on_rate;
        let copy = on + cfg.structure_copy_rate;
        let remove = copy + cfg.structure_remove_rate;
        return if draw < on {
            Some(ON)
        } else if draw < copy {
            Some(COPY)
        } else if draw < remove {
            Some(REMOVE)
        } else {
            None
        };
    }
    if cfg.structure_rate <= 0.0 || key.derive(0).f32() >= cfg.structure_rate {
        return None;
    }
    Some(key.derive(1).below(3))
}

pub struct Grow {
    inner: recurrent::Recurrent,
    layout: Layout,
    obs: usize,
    h: usize,
    /// Units of a creature of generation 0.
    start: usize,
    /// Genes of the recurrent brain inside. The mask genes follow.
    g: usize,
    // Offsets in a genome and in a state row, which start alike.
    o_hh: usize,
    o_bh: usize,
    o_ho: usize,
    o_gain: usize,
}

impl Grow {
    pub fn new(obs: usize, h: usize, start: usize, prune: f32) -> Self {
        let inner = recurrent::Recurrent::new(obs, h, prune);
        let mut layout = inner.layout().clone();
        let g = layout.genome_len;
        layout.name = NAME;
        layout.genome_len = g + h;
        let o_hh = obs * h;
        let o_bh = o_hh + h * h;
        let o_ho = o_bh + h;
        let o_gain = layout.groups[1].gain.expect("the recurrent brain has a gain for each unit");
        let start = if start == 0 { (h / 4).max(1) } else { start.min(h) };
        Grow { inner, layout, obs, h, start, g, o_hh, o_bh, o_ho, o_gain }
    }

    /// Every gene of a genome that belongs to unit `u`: what it reads from
    /// the senses, its bias, and what it reads from and sends to the other
    /// units and the actions. `visit(index, sent)` is called for each, with
    /// `sent` true for a weight the unit sends on.
    fn genes_of(&self, u: usize, mut visit: impl FnMut(usize, bool)) {
        let (obs, h) = (self.obs, self.h);
        for j in 0..obs {
            visit(j * h + u, false);
        }
        visit(self.o_bh + u, false);
        for j in 0..h {
            // What u reads from unit j. For j = u this is the weight from
            // the unit to itself, which is visited once, here.
            visit(self.o_hh + j * h + u, false);
            // What unit j reads from u.
            if j != u {
                visit(self.o_hh + u * h + j, true);
            }
        }
        for a in 0..ACT {
            visit(self.o_ho + u * ACT + a, true);
        }
    }
}

impl Brain for Grow {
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
                    // A unit that does not exist: silent, and no synapse.
                    s[self.o_gain + u] = 0.0;
                    self.genes_of(u, |at, _| s[at] = 0.0);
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
        // for weights.
        child[g..].copy_from_slice(&parent[g..]);
        let Some(kind) = kind(cfg, key) else { return };
        let on: Vec<usize> = (0..h).filter(|&u| child[g + u] != 0.0).collect();
        let off: Vec<usize> = (0..h).filter(|&u| child[g + u] == 0.0).collect();
        let pick = |list: &[usize], k: u64| list[key.derive(k).below(list.len() as u32) as usize];
        match kind {
            // Switch on a unit that does not exist, with fresh weights.
            ON if !off.is_empty() => {
                let u = pick(&off, 2);
                child[g + u] = 1.0;
                let fresh = key.derive(3);
                self.genes_of(u, |at, _| child[at] = cfg.init_sigma * fresh.derive(at as u64).stream().gauss_pair().0);
            }
            // Copy a unit into one that does not exist. Both then send half
            // of what the one sent, so nothing downstream changes.
            COPY if !off.is_empty() && !on.is_empty() => {
                let (u, v) = (pick(&on, 2), pick(&off, 4));
                child[g + v] = 1.0;
                let o_hh = self.o_hh;
                for j in 0..self.obs {
                    child[j * h + v] = child[j * h + u];
                }
                child[self.o_bh + v] = child[self.o_bh + u];
                // What the copy reads from every unit, itself and the original included.
                for j in 0..h {
                    child[o_hh + j * h + v] = child[o_hh + j * h + u];
                }
                // What every unit reads from the two: half each.
                for j in 0..h {
                    let half = 0.5 * child[o_hh + u * h + j];
                    child[o_hh + u * h + j] = half;
                    child[o_hh + v * h + j] = half;
                }
                for a in 0..ACT {
                    let half = 0.5 * child[self.o_ho + u * ACT + a];
                    child[self.o_ho + u * ACT + a] = half;
                    child[self.o_ho + v * ACT + a] = half;
                }
            }
            // Remove a unit, but never the last one.
            REMOVE if on.len() > 1 => {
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
    std::sync::Arc::new(|cfg: &Config, obs: &ObsLayout| Box::new(Grow::new(obs.len, cfg.brain.max_hidden, cfg.brain.start_hidden, cfg.brain.prune_below)) as Box<dyn Brain>)
}
