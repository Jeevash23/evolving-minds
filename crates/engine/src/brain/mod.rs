//! The brain interface. The world knows only this trait.
//!
//! A brain backend works on a whole batch at once: `genomes`, `states`,
//! `obs` and `act` are flat arrays with one fixed-width row per creature.
//! The world never looks inside a state row, so a backend is free to run the
//! batch on SIMD, on threads or on a GPU.

use crate::body::{ObsLayout, ACT};
use crate::config::Config;
use crate::key::Key;

mod calib;
mod compressed;
pub mod diet;
pub mod grow;
pub mod grow_plastic;
mod insect;
mod plastic;
mod recurrent;
mod reflex;

pub const MAX_UNITS: usize = 256;

pub trait Brain: Send + Sync {
    /// Sizes of the rows, and a map of what is in a state row.
    fn layout(&self) -> &Layout;

    /// Genome to starting weights, rule parameters and zeroed activity.
    /// Row i of `genomes` fills row i of `states`, using `keys[i]` for any
    /// randomness in development.
    fn develop(&self, genomes: &[f32], keys: &[Key], states: &mut [f32]);

    /// One tick for the creatures listed in `live`. Reads row i of `obs`,
    /// updates row i of `states` (activity and, if plastic, weights) and
    /// writes row i of `act`. No reward is passed in.
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]);

    /// Neurons and synapses in use.
    fn structure(&self, state: &[f32]) -> Structure {
        self.layout().structure(state)
    }

    /// Set the part of a new random genome that is not free to be random,
    /// such as which units a brain with heritable structure starts with.
    /// Called on every genome of generation 0 and on every newcomer. The
    /// four first brains have no such part.
    fn seed_genome(&self, _genome: &mut [f32]) {}

    /// Change the structure a child inherits, after its genes have had
    /// their noise. `parent` is the genome it came from. Called at every
    /// birth. Only a brain with heritable structure does anything here.
    fn restructure(&self, _cfg: &crate::config::GenomeCfg, _key: Key, _parent: &[f32], _child: &mut [f32]) {}

    /// How many units this brain has, where that number is inherited and
    /// can change. None for a brain of fixed size.
    fn units(&self, _state: &[f32]) -> Option<u32> {
        None
    }

    /// Energy charged per tick, in micro-units. It depends only on
    /// structure, so the world asks once per life and after an intervention.
    fn cost(&self, state: &[f32], per_neuron: i64, per_synapse: i64) -> i64 {
        let s = self.structure(state);
        s.neurons_used as i64 * per_neuron + s.synapses_used as i64 * per_synapse
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Structure {
    pub neurons_used: u32,
    pub neurons_total: u32,
    pub synapses_used: u32,
    pub synapses_total: u32,
}

/// A named set of units. Group 0 is the observation, the last group is the
/// action, and the ones between are inside the brain.
#[derive(Clone, Debug)]
pub struct Group {
    pub name: &'static str,
    pub len: usize,
    /// Offset of the group's activity in a state row.
    pub act: Option<usize>,
    /// Offset of the per-unit gain. Activity is multiplied by it, so gain 0
    /// silences a unit. This is the handle for knockouts.
    pub gain: Option<usize>,
}

/// A weight matrix in a state row, stored column by column: the weights
/// leaving source unit j are `rows` consecutive values.
#[derive(Clone, Debug)]
pub struct Matrix {
    pub name: &'static str,
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub src: usize,
    /// First unit of the source group this matrix reads.
    pub src_start: usize,
    pub dst: usize,
    /// Offset of a per-synapse learning rate with the same shape, if any.
    pub eta: Option<usize>,
    pub plastic: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub name: &'static str,
    pub obs: usize,
    pub act: usize,
    pub genome_len: usize,
    pub state_len: usize,
    pub groups: Vec<Group>,
    pub matrices: Vec<Matrix>,
    /// Where learning rates sit in a state row, as (offset, length).
    /// Setting them to zero switches plasticity off.
    pub rates: Vec<(usize, usize)>,
}

impl Layout {
    pub fn hidden_units(&self) -> usize {
        self.groups[1..self.groups.len() - 1].iter().map(|g| g.len).sum()
    }

    pub fn structure(&self, state: &[f32]) -> Structure {
        let mut s = Structure::default();
        let used = |m: &Matrix, i: usize| state[m.offset + i] != 0.0 || m.eta.is_some_and(|e| state[e + i] != 0.0);
        for m in &self.matrices {
            s.synapses_total += (m.rows * m.cols) as u32;
            s.synapses_used += (0..m.rows * m.cols).filter(|&i| used(m, i)).count() as u32;
        }
        for (gi, g) in self.groups.iter().enumerate().skip(1).take(self.groups.len().saturating_sub(2)) {
            s.neurons_total += g.len as u32;
            let has_in = self.matrices.iter().any(|m| m.dst == gi);
            let has_out = self.matrices.iter().any(|m| m.src == gi);
            for u in 0..g.len {
                let driven = !has_in || self.matrices.iter().filter(|m| m.dst == gi).any(|m| (0..m.cols).any(|c| used(m, c * m.rows + u)));
                let drives = !has_out
                    || self.matrices.iter().filter(|m| m.src == gi && u >= m.src_start && u < m.src_start + m.cols).any(|m| {
                        let c = u - m.src_start;
                        (0..m.rows).any(|r| used(m, c * m.rows + r))
                    });
                if driven && drives && g.gain.map_or(true, |o| state[o + u] != 0.0) {
                    s.neurons_used += 1;
                }
            }
        }
        s
    }

    /// Silence (gain 0) or restore (gain 1) a unit inside the brain. For a
    /// unit of the observation group, cut its outgoing weights instead.
    /// Returns false if the unit cannot be changed.
    pub fn set_gain(&self, state: &mut [f32], group: usize, unit: usize, gain: f32) -> bool {
        let Some(g) = self.groups.get(group) else { return false };
        if unit >= g.len {
            return false;
        }
        if let Some(o) = g.gain {
            state[o + unit] = gain;
            return true;
        }
        if group == 0 && gain == 0.0 {
            for m in self.matrices.iter().filter(|m| m.src == 0 && unit >= m.src_start && unit < m.src_start + m.cols) {
                let c = unit - m.src_start;
                for r in 0..m.rows {
                    state[m.offset + c * m.rows + r] = 0.0;
                    if let Some(e) = m.eta {
                        state[e + c * m.rows + r] = 0.0;
                    }
                }
            }
            return true;
        }
        false
    }

    /// Apply a lesion to one developed brain.
    pub fn lesion(&self, state: &mut [f32], lesion: &Lesion) {
        match lesion {
            Lesion::None => {}
            Lesion::Group(g) => {
                for u in 0..self.groups[*g].len {
                    if !self.set_gain(state, *g, u, 0.0) {
                        // A group with no gain: cut what drives it instead.
                        for m in self.matrices.iter().filter(|m| m.dst == *g) {
                            state[m.offset..m.offset + m.rows * m.cols].fill(0.0);
                        }
                    }
                }
            }
            Lesion::Plasticity => {
                for &(at, len) in &self.rates {
                    state[at..at + len].fill(0.0);
                }
            }
        }
    }

    /// The weights arriving at one unit: (source group, source unit, weight).
    pub fn incoming(&self, state: &[f32], group: usize, unit: usize) -> Vec<(usize, usize, f32)> {
        let mut v = Vec::new();
        for m in self.matrices.iter().filter(|m| m.dst == group && unit < m.rows) {
            for c in 0..m.cols {
                let w = state[m.offset + c * m.rows + unit];
                if w != 0.0 {
                    v.push((m.src, m.src_start + c, w));
                }
            }
        }
        v.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
        v
    }
}

/// A part of a brain switched off, to see what it was doing.
#[derive(Clone, Debug, PartialEq)]
pub enum Lesion {
    None,
    /// Every unit of one group silenced.
    Group(usize),
    /// Learning rates set to zero: the brain can no longer change itself.
    Plasticity,
}

/// acc += x * col. Written so the compiler turns it into SIMD.
#[inline(always)]
pub(crate) fn axpy(acc: &mut [f32], x: f32, col: &[f32]) {
    for (a, w) in acc.iter_mut().zip(col) {
        *a += x * *w;
    }
}

/// v = squash(v) * gain, for a whole group of units.
#[inline(always)]
pub(crate) fn squash_gain(v: &mut [f32], gain: &[f32]) {
    for (x, g) in v.iter_mut().zip(gain) {
        *x = crate::detmath::squash(*x) * *g;
    }
}

#[inline(always)]
pub(crate) fn pruned(w: f32, below: f32) -> f32 {
    if w.abs() < below {
        0.0
    } else {
        w
    }
}

/// Makes a brain for a config and a set of senses.
pub type Factory = std::sync::Arc<dyn Fn(&Config, &ObsLayout) -> Box<dyn Brain> + Send + Sync>;

static OWN: std::sync::RwLock<Vec<(String, Factory)>> = std::sync::RwLock::new(Vec::new());
static WITH_ENGINE: std::sync::Once = std::sync::Once::new();

/// Brains that come with the engine and are added through the registry
/// like a brain from outside. The four first brains are not among them.
fn with_engine() {
    WITH_ENGINE.call_once(|| {
        let mut own = OWN.write().unwrap();
        own.push((grow::NAME.to_string(), grow::factory()));
        own.push((grow_plastic::NAME.to_string(), grow_plastic::factory()));
    });
}

/// Add a brain of your own under a name. A config can then say
/// `brain.architecture: NAME`, and everything that works on the built-in
/// brains works on it: runs, sweeps, probes, lesions, recordings, the app.
/// Call it once at the start of your program, before any config is read.
/// See docs/ADDING-A-BRAIN.md.
pub fn register(name: &str, factory: Factory) -> Result<(), String> {
    with_engine();
    let taken = crate::config::ARCHITECTURES.contains(&name) || crate::config::CALIBRATION_AGENTS.contains(&name);
    let mut own = OWN.write().unwrap();
    if taken || own.iter().any(|b| b.0 == name) {
        return Err(format!("a brain named '{name}' already exists"));
    }
    own.push((name.to_string(), factory));
    Ok(())
}

/// Names of the brains added with `register`.
pub fn registered() -> Vec<String> {
    with_engine();
    OWN.read().unwrap().iter().map(|b| b.0.clone()).collect()
}

pub fn build(cfg: &Config, obs: &ObsLayout) -> Box<dyn Brain> {
    let direct = build_direct(cfg, obs);
    let brain: Box<dyn Brain> = if cfg.genome.encoding == "compressed" { Box::new(compressed::Compressed::new(direct, cfg.genome.compressed_size)) } else { direct };
    // A heritable diet is one more gene after the brain's own, or one for
    // each food type where there are more than two.
    if cfg.genome.diet {
        Box::new(diet::Dieted::new(brain, cfg.world.food_types))
    } else {
        brain
    }
}

fn build_direct(cfg: &Config, obs: &ObsLayout) -> Box<dyn Brain> {
    let b = &cfg.brain;
    match b.architecture.as_str() {
        "reflex" => Box::new(reflex::Reflex::new(obs.len, b.prune_below)),
        "recurrent" => Box::new(recurrent::Recurrent::new(obs.len, b.max_hidden, b.prune_below)),
        "plastic" => Box::new(plastic::Plastic::new(obs.len, b.max_hidden, b.prune_below)),
        "insect" => Box::new(insect::Insect::new(obs, b.max_hidden, b.prune_below)),
        "oracle" => Box::new(calib::Oracle::new(obs)),
        "random" => Box::new(calib::Random::new(obs.len)),
        "homer" => Box::new(calib::Homer::new(obs)),
        "detourer" => Box::new(calib::Detourer::new(obs)),
        other => {
            with_engine();
            let own = OWN.read().unwrap();
            let factory = own.iter().find(|b| b.0 == other).unwrap_or_else(|| panic!("unknown architecture {other}")).1.clone();
            drop(own);
            factory(cfg, obs)
        }
    }
}

pub(crate) fn io_groups(obs: usize) -> (Group, Group) {
    (Group { name: "obs", len: obs, act: None, gain: None }, Group { name: "act", len: ACT, act: None, gain: None })
}
