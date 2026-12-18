//! Reflex: a feedforward map from senses to action. No memory anywhere.

use super::*;
use crate::detmath::squash;

pub struct Reflex {
    layout: Layout,
    prune: f32,
}

impl Reflex {
    pub fn new(obs: usize, prune: f32) -> Self {
        let (g_obs, g_act) = io_groups(obs);
        let len = (obs + 1) * ACT;
        let layout = Layout {
            name: "reflex",
            obs,
            act: ACT,
            genome_len: len,
            state_len: len,
            groups: vec![g_obs, g_act],
            matrices: vec![Matrix { name: "obs>act", offset: 0, rows: ACT, cols: obs, src: 0, src_start: 0, dst: 1, eta: None, plastic: false }],
            rates: vec![],
        };
        Reflex { layout, prune }
    }
}

impl Brain for Reflex {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, genomes: &[f32], _keys: &[Key], states: &mut [f32]) {
        let w = self.layout.obs * ACT;
        for (s, g) in states.chunks_exact_mut(self.layout.state_len).zip(genomes.chunks_exact(self.layout.genome_len)) {
            for i in 0..w {
                s[i] = pruned(g[i], self.prune);
            }
            s[w..].copy_from_slice(&g[w..]);
        }
    }
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        let (o_n, s_n) = (self.layout.obs, self.layout.state_len);
        for &i in live {
            let i = i as usize;
            let s = &states[i * s_n..(i + 1) * s_n];
            let o = &obs[i * o_n..(i + 1) * o_n];
            let mut acc = [0.0f32; ACT];
            acc.copy_from_slice(&s[o_n * ACT..]);
            for j in 0..o_n {
                if o[j] != 0.0 {
                    axpy(&mut acc, o[j], &s[j * ACT..(j + 1) * ACT]);
                }
            }
            let a = &mut act[i * ACT..(i + 1) * ACT];
            for k in 0..ACT {
                a[k] = squash(acc[k]);
            }
        }
    }
}
