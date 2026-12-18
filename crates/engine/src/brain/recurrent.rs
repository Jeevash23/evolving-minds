//! Recurrent: memory lives in ongoing activity. The genome is the weights.

use super::*;
use crate::detmath::squash;

pub struct Recurrent {
    layout: Layout,
    h: usize,
    prune: f32,
    o_hh: usize,
    o_bh: usize,
    o_ho: usize,
    o_bo: usize,
    o_gain: usize,
    o_h: usize,
}

impl Recurrent {
    pub fn new(obs: usize, h: usize, prune: f32) -> Self {
        let o_hh = obs * h;
        let o_bh = o_hh + h * h;
        let o_ho = o_bh + h;
        let o_bo = o_ho + h * ACT;
        let o_gain = o_bo + ACT;
        let o_h = o_gain + h;
        let (g_obs, g_act) = io_groups(obs);
        let m = |name, offset, rows, cols, src, dst| Matrix { name, offset, rows, cols, src, src_start: 0, dst, eta: None, plastic: false };
        let layout = Layout {
            name: "recurrent",
            obs,
            act: ACT,
            genome_len: o_gain,
            state_len: o_h + h,
            groups: vec![g_obs, Group { name: "hidden", len: h, act: Some(o_h), gain: Some(o_gain) }, g_act],
            matrices: vec![m("obs>hidden", 0, h, obs, 0, 1), m("hidden>hidden", o_hh, h, h, 1, 1), m("hidden>act", o_ho, ACT, h, 1, 2)],
            rates: vec![],
        };
        Recurrent { layout, h, prune, o_hh, o_bh, o_ho, o_bo, o_gain, o_h }
    }
}

impl Brain for Recurrent {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, genomes: &[f32], _keys: &[Key], states: &mut [f32]) {
        let g_n = self.layout.genome_len;
        for (s, g) in states.chunks_exact_mut(self.layout.state_len).zip(genomes.chunks_exact(g_n)) {
            s[..g_n].copy_from_slice(g);
            for r in [0..self.o_bh, self.o_ho..self.o_bo] {
                for w in &mut s[r] {
                    *w = pruned(*w, self.prune);
                }
            }
            s[self.o_gain..self.o_h].fill(1.0);
            s[self.o_h..].fill(0.0);
        }
    }
    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        let (o_n, s_n, h) = (self.layout.obs, self.layout.state_len, self.h);
        for &i in live {
            let i = i as usize;
            let (p, dynamic) = states[i * s_n..(i + 1) * s_n].split_at_mut(self.o_h);
            let o = &obs[i * o_n..(i + 1) * o_n];
            let mut buf = [0.0f32; MAX_UNITS];
            let acc = &mut buf[..h];
            acc.copy_from_slice(&p[self.o_bh..self.o_ho]);
            for j in 0..o_n {
                if o[j] != 0.0 {
                    axpy(acc, o[j], &p[j * h..(j + 1) * h]);
                }
            }
            let whh = &p[self.o_hh..self.o_bh];
            for j in 0..h {
                let x = dynamic[j];
                if x != 0.0 {
                    axpy(acc, x, &whh[j * h..(j + 1) * h]);
                }
            }
            let gain = &p[self.o_gain..self.o_h];
            let mut out = [0.0f32; ACT];
            out.copy_from_slice(&p[self.o_bo..self.o_gain]);
            let who = &p[self.o_ho..self.o_bo];
            squash_gain(acc, gain);
            dynamic[..h].copy_from_slice(acc);
            for j in 0..h {
                axpy(&mut out, acc[j], &who[j * ACT..(j + 1) * ACT]);
            }
            let a = &mut act[i * ACT..(i + 1) * ACT];
            for k in 0..ACT {
                a[k] = squash(out[k]);
            }
        }
    }
}
