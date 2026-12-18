//! Compressed genome encoding: a small genome is expanded into the weights
//! of a full brain by a fixed generator.
//!
//! The generator here is the simplest one that is fair to every
//! architecture: a fixed random linear map. Every weight of the full brain
//! is a fixed blend of the small genome's genes. The map is the same for
//! every creature and every run, so it is part of the body plan, and only
//! the small genome is inherited and mutated.
//!
//! This wraps any brain. To the rest of the engine the result is just a
//! brain with a short genome.

use super::*;

pub struct Compressed {
    inner: Box<dyn Brain>,
    layout: Layout,
    /// Genes in the small genome.
    d: usize,
    /// Genes in the full genome.
    g: usize,
    /// The generator: row k holds the blend that makes full gene k.
    map: Vec<f32>,
}

impl Compressed {
    pub fn new(inner: Box<dyn Brain>, d: usize) -> Self {
        let g = inner.layout().genome_len;
        let d = d.clamp(1, g);
        // Scaled so a full gene has the same spread as a small one.
        let scale = 1.0 / (d as f32).sqrt();
        let zero = vec![0.0f32; d];
        let mut map = vec![0.0f32; g * d];
        let key = Key(0x434f_4d50_5245_5353);
        for (k, row) in map.chunks_exact_mut(d).enumerate() {
            key.derive(k as u64).stream().add_gauss(&zero, scale, row);
        }
        let mut layout = inner.layout().clone();
        layout.genome_len = d;
        Compressed { inner, layout, d, g, map }
    }
}

impl Brain for Compressed {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, genomes: &[f32], keys: &[Key], states: &mut [f32]) {
        let n = genomes.len() / self.d;
        let mut full = vec![0.0f32; n * self.g];
        for (small, big) in genomes.chunks_exact(self.d).zip(full.chunks_exact_mut(self.g)) {
            for (gene, row) in big.iter_mut().zip(self.map.chunks_exact(self.d)) {
                let mut sum = 0.0f32;
                for j in 0..self.d {
                    sum += row[j] * small[j];
                }
                *gene = sum;
            }
        }
        self.inner.develop(&full, keys, states);
    }
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        self.inner.step(states, live, obs, act);
    }
    fn structure(&self, state: &[f32]) -> Structure {
        self.inner.structure(state)
    }
}
