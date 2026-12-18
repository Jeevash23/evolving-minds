//! A heritable diet: genes at the end of the genome.
//!
//! The diet sets how much of each food type a creature can digest. The
//! shares add up to one, so being good at one type costs the others. The
//! brain never sees the diet. This wrapper only makes the genome longer
//! and hands the rest to the brain inside, so mutation, checkpoints,
//! lineage hashes and probes treat a diet like any other gene. The world
//! reads the diet when a creature is born (`World::set_diet`).
//!
//! With two food types the diet is one gene, the last of the genome, read
//! by `share`. With three or four it is one gene for each type, the last
//! genes of the genome in the order of the types, read by `shares`.

use super::*;

/// The diet gene is held to this range by mutation. At its ends the
/// creature digests one food type fully and the other not at all.
pub const GENE_RANGE: f32 = 3.0;

/// The share of food type 0 a creature with this diet gene can digest,
/// from 0 to 1. The share of type 1 is one minus this. A gene of 0 is an
/// even diet.
#[inline]
pub fn share(gene: f32) -> f32 {
    0.5 * (1.0 + crate::detmath::squash(gene))
}

/// The most food types a diet can be split between.
pub const MAX_TYPES: usize = 4;

/// The diet genes a genome carries for a number of food types: one gene
/// for two types, and one gene for each type above that.
pub fn genes(types: usize) -> usize {
    if types <= 2 { 1 } else { types }
}

/// The shares of three or four food types as exact numbers, from one diet
/// gene for each type. Each gene is divided by `GENE_RANGE` and added to
/// the even share, one over the number of types. The shares are then the
/// nearest point to that where no share is negative and they add up to
/// one. So equal genes are an even diet, a gene that is `GENE_RANGE` above
/// every other is a diet of that type alone, and adding the same number to
/// every gene changes nothing. The sums use plain arithmetic in a fixed
/// order, so every machine gives the same bits.
fn project(genes: &[f32]) -> [f64; MAX_TYPES] {
    let (v, cut) = cut_of(genes);
    let mut s = [0.0f64; MAX_TYPES];
    for (out, &x) in s.iter_mut().zip(&v[..genes.len()]) {
        *out = (x - cut).max(0.0);
    }
    s
}

/// The even share plus each gene over the range, and the cut: what every
/// type that keeps a share gives up so that the shares add up to one. A
/// type at or below the cut has no share.
fn cut_of(genes: &[f32]) -> ([f64; MAX_TYPES], f64) {
    let k = genes.len();
    debug_assert!((2..=MAX_TYPES).contains(&k));
    let mut v = [0.0f64; MAX_TYPES];
    for (x, &z) in v.iter_mut().zip(genes) {
        *x = 1.0 / k as f64 + z as f64 / GENE_RANGE as f64;
    }
    // The largest first.
    let mut u = v;
    let u = &mut u[..k];
    for a in 1..k {
        let mut b = a;
        while b > 0 && u[b] > u[b - 1] {
            u.swap(b, b - 1);
            b -= 1;
        }
    }
    // The types that keep a share are the largest ones. `cut` is what
    // each of them gives up so that the shares add up to one.
    let (mut sum, mut cut) = (0.0f64, 0.0f64);
    for (j, &x) in u.iter().enumerate() {
        sum += x;
        let c = (sum - 1.0) / (j + 1) as f64;
        if x - c > 0.0 {
            cut = c;
        }
    }
    (v, cut)
}

/// The share of each of three or four food types a creature can digest,
/// from its diet genes, one for each type. No share is negative and they
/// add up to one.
pub fn shares(genes: &[f32], out: &mut [f32]) {
    let s = project(genes);
    for (o, &x) in out.iter_mut().zip(&s) {
        *o = x as f32;
    }
}

/// How far below the point where its share would come back the gene of a
/// food type with no share may lie, in gene units. With two food types
/// the curve of `share` is all but flat over the last unit of the gene's
/// range, so a line that has specialised has that far to drift before its
/// diet moves. This is the same room for three and four types.
pub const SLACK: f32 = 1.0;

/// Bring the diet genes of three or four food types back within reach.
/// They say the same diet afterwards. The gene of a type that has a share
/// becomes `GENE_RANGE` times its share less the even share. The gene of a
/// type with no share keeps how far it lies below the point where the
/// share would come back, up to `SLACK`. So a child's shares are its
/// parent's plus the noise of mutation over `GENE_RANGE`, moved to the
/// nearest diet there is, and a line that has specialised cannot drift
/// out of reach, which is what holding the one gene of two food types to
/// its range does.
pub fn hold(genes: &mut [f32]) {
    let k = genes.len();
    let (v, cut) = cut_of(genes);
    let floor = -(SLACK as f64) / GENE_RANGE as f64;
    for (z, &x) in genes.iter_mut().zip(&v[..k]) {
        *z = (GENE_RANGE as f64 * ((x - cut).max(floor) - 1.0 / k as f64)) as f32;
    }
}

pub struct Dieted {
    inner: Box<dyn Brain>,
    layout: Layout,
    /// Genes of the brain inside.
    g: usize,
    /// Diet genes after them.
    d: usize,
}

impl Dieted {
    /// A brain with the diet genes of this many food types after its own.
    pub fn new(inner: Box<dyn Brain>, types: usize) -> Self {
        let g = inner.layout().genome_len;
        let d = genes(types);
        let mut layout = inner.layout().clone();
        layout.genome_len = g + d;
        Dieted { inner, layout, g, d }
    }
}

impl Brain for Dieted {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, genomes: &[f32], keys: &[Key], states: &mut [f32]) {
        let mut brain_genes = Vec::with_capacity(genomes.len() / (self.g + self.d) * self.g);
        for row in genomes.chunks_exact(self.g + self.d) {
            brain_genes.extend_from_slice(&row[..self.g]);
        }
        self.inner.develop(&brain_genes, keys, states);
    }
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        self.inner.step(states, live, obs, act);
    }
    fn structure(&self, state: &[f32]) -> Structure {
        self.inner.structure(state)
    }
    fn seed_genome(&self, genome: &mut [f32]) {
        self.inner.seed_genome(&mut genome[..self.g]);
    }
    fn restructure(&self, cfg: &crate::config::GenomeCfg, key: Key, parent: &[f32], child: &mut [f32]) {
        self.inner.restructure(cfg, key, &parent[..self.g], &mut child[..self.g]);
    }
    fn units(&self, state: &[f32]) -> Option<u32> {
        self.inner.units(state)
    }
    fn cost(&self, state: &[f32], per_neuron: i64, per_synapse: i64) -> i64 {
        self.inner.cost(state, per_neuron, per_synapse)
    }
}
