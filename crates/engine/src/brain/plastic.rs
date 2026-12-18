//! Plastic: memory lives in the weights, which a local Hebbian rule changes
//! during life (Najarro and Risi 2020). For the synapse from unit `pre` to
//! unit `post`:
//!
//!   w += eta * (A * pre * post + B * pre + C * post + D)
//!
//! The genome gives each synapse its starting weight and its own A, B, C, D
//! and eta. The network is feedforward, so nothing is remembered in activity.

use super::*;
use crate::detmath::squash;

const W_CLIP: f32 = 4.0;
const ETA_SCALE: f32 = 0.1;

pub struct Plastic {
    layout: Layout,
    h: usize,
    prune: f32,
    n1: usize,
    n2: usize,
    o_w2: usize,
    o_bh: usize,
    o_bo: usize,
    o_c1: usize,
    o_c2: usize,
    o_gain: usize,
    o_h: usize,
}

impl Plastic {
    pub fn new(obs: usize, h: usize, prune: f32) -> Self {
        let (n1, n2) = (obs * h, h * ACT);
        let o_w2 = n1;
        let o_bh = o_w2 + n2;
        let o_bo = o_bh + h;
        let o_c1 = o_bo + ACT;
        let o_c2 = o_c1 + 5 * n1;
        let o_gain = o_c2 + 5 * n2;
        let o_h = o_gain + h;
        let (g_obs, g_act) = io_groups(obs);
        let layout = Layout {
            name: "plastic",
            obs,
            act: ACT,
            genome_len: o_gain,
            state_len: o_h + h,
            groups: vec![g_obs, Group { name: "hidden", len: h, act: Some(o_h), gain: Some(o_gain) }, g_act],
            matrices: vec![
                Matrix { name: "obs>hidden", offset: 0, rows: h, cols: obs, src: 0, src_start: 0, dst: 1, eta: Some(o_c1 + 4 * n1), plastic: true },
                Matrix { name: "hidden>act", offset: o_w2, rows: ACT, cols: h, src: 1, src_start: 0, dst: 2, eta: Some(o_c2 + 4 * n2), plastic: true },
            ],
            rates: vec![(o_c1 + 4 * n1, n1), (o_c2 + 4 * n2, n2)],
        };
        Plastic { layout, h, prune, n1, n2, o_w2, o_bh, o_bo, o_c1, o_c2, o_gain, o_h }
    }
}

/// Apply the rule to the synapses leaving one source unit.
#[inline(always)]
fn hebb(w: &mut [f32], coef: &[f32], n: usize, col: usize, rows: usize, pre: f32, post: &[f32]) {
    let at = col * rows;
    let part = |k: usize| &coef[k * n + at..k * n + at + rows];
    let (a, b, c, d, eta) = (part(0), part(1), part(2), part(3), part(4));
    let (w, post) = (&mut w[..rows], &post[..rows]);
    // Eight synapses at a time over fixed-size chunks, which the compiler
    // turns into SIMD. Then the few left over.
    let whole = rows / 8 * 8;
    for i in (0..whole).step_by(8) {
        let lane = |v: &[f32]| -> [f32; 8] { v[i..i + 8].try_into().unwrap() };
        let (a, b, c, d, eta, p, mut x) = (lane(a), lane(b), lane(c), lane(d), lane(eta), lane(post), lane(w));
        for k in 0..8 {
            let dw = eta[k] * (a[k] * pre * p[k] + b[k] * pre + c[k] * p[k] + d[k]);
            x[k] = (x[k] + dw).clamp(-W_CLIP, W_CLIP);
        }
        w[i..i + 8].copy_from_slice(&x);
    }
    for i in whole..rows {
        let dw = eta[i] * (a[i] * pre * post[i] + b[i] * pre + c[i] * post[i] + d[i]);
        w[i] = (w[i] + dw).clamp(-W_CLIP, W_CLIP);
    }
}

impl Brain for Plastic {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn develop(&self, genomes: &[f32], _keys: &[Key], states: &mut [f32]) {
        let g_n = self.layout.genome_len;
        let (n1, n2) = (self.n1, self.n2);
        for (s, g) in states.chunks_exact_mut(self.layout.state_len).zip(genomes.chunks_exact(g_n)) {
            s[..g_n].copy_from_slice(g);
            for w in &mut s[..self.o_bh] {
                *w = pruned(*w, self.prune);
            }
            for r in [self.o_c1 + 4 * n1..self.o_c2, self.o_c2 + 4 * n2..self.o_gain] {
                for e in &mut s[r] {
                    *e = pruned(*e, self.prune) * ETA_SCALE;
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
            let (w, rest) = states[i * s_n..(i + 1) * s_n].split_at_mut(self.o_bh);
            let (w1, w2) = w.split_at_mut(self.o_w2);
            let rest_off = self.o_bh;
            let o = &obs[i * o_n..(i + 1) * o_n];
            let mut buf = [0.0f32; MAX_UNITS];
            let hid = &mut buf[..h];
            hid.copy_from_slice(&rest[..h]);
            for j in 0..o_n {
                if o[j] != 0.0 {
                    axpy(hid, o[j], &w1[j * h..(j + 1) * h]);
                }
            }
            let mut out = [0.0f32; ACT];
            out.copy_from_slice(&rest[self.o_bo - rest_off..self.o_c1 - rest_off]);
            squash_gain(hid, &rest[self.o_gain - rest_off..self.o_h - rest_off]);
            for j in 0..h {
                axpy(&mut out, hid[j], &w2[j * ACT..(j + 1) * ACT]);
            }
            for k in 0..ACT {
                out[k] = squash(out[k]);
            }
            let c1 = &rest[self.o_c1 - rest_off..self.o_c2 - rest_off];
            for j in 0..o_n {
                hebb(&mut w1[j * h..(j + 1) * h], c1, self.n1, j, h, o[j], hid);
            }
            let c2 = &rest[self.o_c2 - rest_off..self.o_gain - rest_off];
            for j in 0..h {
                hebb(&mut w2[j * ACT..(j + 1) * ACT], c2, self.n2, j, ACT, hid[j], &out);
            }
            rest[self.o_h - rest_off..].copy_from_slice(hid);
            act[i * ACT..(i + 1) * ACT].copy_from_slice(&out);
        }
    }
}
