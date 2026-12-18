//! Insect-style brain. Five parts, one learning layer.
//!
//!   reflex path   innate weights from senses, state and valence to action
//!   state module  a small recurrent state (heading, recent events)
//!   association   senses spread over many units of which few are active
//!   output        the only plastic weights: association layer to valence units
//!   reward        an evolved circuit that reads the inside senses and decides
//!                 when the output weights change
//!
//! The genome does not list the association wiring. It gives wiring
//! statistics (how densely and how strongly each kind of sense connects),
//! and `develop` draws the actual wiring from the creature's key. The layout
//! follows the mushroom body and central complex.

use super::*;
use crate::body::{ObsLayout, INSIDE};
use crate::detmath::squash;

const W_CLIP: f32 = 4.0;
const ETA_SCALE: f32 = 0.2;
/// Valence units read out of the association layer.
const B: usize = 2;

pub struct Insect {
    layout: Layout,
    prune: f32,
    s: usize,
    m: usize,
    inside: usize,
    /// Wiring group of each observation unit.
    group_of: Vec<usize>,
    n_groups: usize,
    // state row offsets
    o_srec: usize,
    o_bs: usize,
    o_p: usize,
    o_theta: usize,
    o_wm: usize,
    o_bm: usize,
    o_wrew: usize,
    o_brew: usize,
    o_rule: usize,
    o_out_obs: usize,
    o_out_s: usize,
    o_out_m: usize,
    o_bo: usize,
    o_gain_s: usize,
    o_gain_kc: usize,
    o_gain_m: usize,
    o_s: usize,
    o_kc: usize,
    o_tr: usize,
    o_mb: usize,
    o_rew: usize,
}

impl Insect {
    pub fn new(ol: &ObsLayout, max_hidden: usize, prune: f32) -> Self {
        let obs = ol.len;
        let s = (max_hidden / 4).max(2);
        let m = (2 * max_hidden).min(MAX_UNITS);
        // Wiring groups: one per food cue, smell, inside senses, and with
        // social vision one more for seeing creatures and predators.
        let social = obs > ol.inside + INSIDE;
        let n_groups = ol.types + 2 + social as usize;
        let group_of = (0..obs).map(|j| if j < ol.smell { j % ol.types } else if j < ol.inside { ol.types } else if j < ol.inside + INSIDE { ol.types + 1 } else { ol.types + 2 }).collect();
        let mut o = 0;
        let mut take = |n: usize| {
            let at = o;
            o += n;
            at
        };
        let o_sin = take(obs * s);
        let o_srec = take(s * s);
        let o_bs = take(s);
        let o_p = take(obs * m);
        let o_theta = take(1);
        let o_wm = take(m * B);
        let o_bm = take(B);
        let o_wrew = take(INSIDE * B);
        let o_brew = take(B);
        let o_rule = take(2);
        let o_out_obs = take(obs * ACT);
        let o_out_s = take(s * ACT);
        let o_out_m = take(B * ACT);
        let o_bo = take(ACT);
        let o_gain_s = take(s);
        let o_gain_kc = take(m);
        let o_gain_m = take(B);
        let o_s = take(s);
        let o_kc = take(m);
        let o_tr = take(m);
        let o_mb = take(B);
        let o_rew = take(B);
        let state_len = o;
        debug_assert_eq!(o_sin, 0);
        let genome_len = obs * s + s * s + s + 2 * n_groups + 1 + B + B + INSIDE * B + B + 2 + (obs + s + B) * ACT + ACT;
        let (g_obs, g_act) = io_groups(obs);
        let mat = |name, offset, rows, cols, src, src_start, dst, plastic| Matrix { name, offset, rows, cols, src, src_start, dst, eta: None, plastic };
        let layout = Layout {
            name: "insect",
            obs,
            act: ACT,
            genome_len,
            state_len,
            groups: vec![
                g_obs,
                Group { name: "state", len: s, act: Some(o_s), gain: Some(o_gain_s) },
                Group { name: "assoc", len: m, act: Some(o_kc), gain: Some(o_gain_kc) },
                Group { name: "valence", len: B, act: Some(o_mb), gain: Some(o_gain_m) },
                Group { name: "reward", len: B, act: Some(o_rew), gain: None },
                g_act,
            ],
            matrices: vec![
                mat("obs>state", 0, s, obs, 0, 0, 1, false),
                mat("state>state", o_srec, s, s, 1, 0, 1, false),
                mat("obs>assoc", o_p, m, obs, 0, 0, 2, false),
                mat("assoc>valence", o_wm, B, m, 2, 0, 3, true),
                mat("inside>reward", o_wrew, B, INSIDE, 0, ol.inside, 4, false),
                mat("obs>act", o_out_obs, ACT, obs, 0, 0, 5, false),
                mat("state>act", o_out_s, ACT, s, 1, 0, 5, false),
                mat("valence>act", o_out_m, ACT, B, 3, 0, 5, false),
            ],
            rates: vec![(o_rule, 1)],
        };
        Insect {
            layout, prune, s, m, inside: ol.inside, group_of, n_groups,
            o_srec, o_bs, o_p, o_theta, o_wm, o_bm, o_wrew, o_brew, o_rule, o_out_obs, o_out_s, o_out_m, o_bo,
            o_gain_s, o_gain_kc, o_gain_m, o_s, o_kc, o_tr, o_mb, o_rew,
        }
    }
}

impl Brain for Insect {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn develop(&self, genomes: &[f32], keys: &[Key], states: &mut [f32]) {
        let (obs, s_n, m) = (self.layout.obs, self.s, self.m);
        let rows = states.chunks_exact_mut(self.layout.state_len).zip(genomes.chunks_exact(self.layout.genome_len));
        for ((st, g), key) in rows.zip(keys) {
            let mut at = 0;
            let mut gene = |n: usize| {
                let r = &g[at..at + n];
                at += n;
                r
            };
            // State module.
            let n = obs * s_n + s_n * s_n;
            for (d, w) in st[..n].iter_mut().zip(gene(n)) {
                *d = pruned(*w, self.prune);
            }
            st[self.o_bs..self.o_p].copy_from_slice(gene(s_n));
            // Association wiring, drawn from the statistics in the genome.
            let density = gene(self.n_groups);
            let gain = gene(self.n_groups);
            for j in 0..obs {
                let grp = self.group_of[j];
                let p = 0.25 * (squash(density[grp]) + 1.0);
                let w = pruned(gain[grp], self.prune);
                for k in 0..m {
                    let u = key.derive((j * m + k) as u64).f32();
                    st[self.o_p + j * m + k] = if u < p { w } else { 0.0 };
                }
            }
            st[self.o_theta] = gene(1)[0];
            // Output weights start equal within each valence unit.
            let w0 = gene(B);
            for k in 0..m {
                st[self.o_wm + k * B..self.o_wm + (k + 1) * B].copy_from_slice(w0);
            }
            st[self.o_bm..self.o_wrew].copy_from_slice(gene(B));
            st[self.o_wrew..self.o_brew].copy_from_slice(gene(INSIDE * B));
            st[self.o_brew..self.o_rule].copy_from_slice(gene(B));
            let rule = gene(2);
            st[self.o_rule] = ETA_SCALE * rule[0];
            st[self.o_rule + 1] = 0.5 * (squash(rule[1]) + 1.0);
            // Reflex path.
            let n = (obs + s_n + B) * ACT;
            for (d, w) in st[self.o_out_obs..self.o_bo].iter_mut().zip(gene(n)) {
                *d = pruned(*w, self.prune);
            }
            st[self.o_bo..self.o_gain_s].copy_from_slice(gene(ACT));
            st[self.o_gain_s..self.o_s].fill(1.0);
            st[self.o_s..].fill(0.0);
        }
    }

    fn step(&self, states: &mut [f32], live: &[u32], obs: &[f32], act: &mut [f32]) {
        let (o_n, s_len, s_n, m) = (self.layout.obs, self.layout.state_len, self.s, self.m);
        for &i in live {
            let i = i as usize;
            let (p, dynamic) = states[i * s_len..(i + 1) * s_len].split_at_mut(self.o_s);
            let (head, tail) = p.split_at_mut(self.o_wm);
            let (wm, tail) = tail.split_at_mut(self.o_bm - self.o_wm);
            let t = |off: usize| off - self.o_bm;
            let d = |off: usize| off - self.o_s;
            let o = &obs[i * o_n..(i + 1) * o_n];

            // State module.
            let mut sbuf = [0.0f32; MAX_UNITS];
            let st = &mut sbuf[..s_n];
            st.copy_from_slice(&head[self.o_bs..self.o_p]);
            // Association layer, before the threshold.
            let mut kbuf = [0.0f32; MAX_UNITS];
            let kc = &mut kbuf[..m];
            kc.fill(-head[self.o_theta]);
            for j in 0..o_n {
                if o[j] != 0.0 {
                    axpy(st, o[j], &head[j * s_n..(j + 1) * s_n]);
                    axpy(kc, o[j], &head[self.o_p + j * m..self.o_p + (j + 1) * m]);
                }
            }
            for j in 0..s_n {
                let x = dynamic[j];
                if x != 0.0 {
                    axpy(st, x, &head[self.o_srec + j * s_n..self.o_srec + (j + 1) * s_n]);
                }
            }
            // Reward circuit: inside senses only.
            let mut rew = [0.0f32; B];
            rew.copy_from_slice(&tail[t(self.o_brew)..t(self.o_rule)]);
            for j in 0..INSIDE {
                axpy(&mut rew, o[self.inside + j], &tail[t(self.o_wrew) + j * B..t(self.o_wrew) + (j + 1) * B]);
            }
            let eta = tail[t(self.o_rule)];
            let lambda = tail[t(self.o_rule) + 1];
            for b in 0..B {
                rew[b] = squash(rew[b]);
            }
            // Valence units read the sparse code; then the gated update.
            let mut mb = [0.0f32; B];
            mb.copy_from_slice(&tail[t(self.o_bm)..t(self.o_wrew)]);
            for k in 0..m {
                let x = kc[k].clamp(0.0, 1.0) * tail[t(self.o_gain_kc) + k];
                kc[k] = x;
                let w = &mut wm[k * B..(k + 1) * B];
                if x != 0.0 {
                    axpy(&mut mb, x, w);
                }
                let tr = lambda * dynamic[d(self.o_tr) + k] + (1.0 - lambda) * x;
                dynamic[d(self.o_tr) + k] = tr;
                if tr > 1e-4 {
                    for b in 0..B {
                        w[b] = (w[b] + eta * rew[b] * tr).clamp(-W_CLIP, W_CLIP);
                    }
                }
            }
            // Reflex path.
            let mut out = [0.0f32; ACT];
            out.copy_from_slice(&tail[t(self.o_bo)..t(self.o_gain_s)]);
            for j in 0..o_n {
                if o[j] != 0.0 {
                    axpy(&mut out, o[j], &tail[t(self.o_out_obs) + j * ACT..t(self.o_out_obs) + (j + 1) * ACT]);
                }
            }
            squash_gain(st, &tail[t(self.o_gain_s)..t(self.o_gain_kc)]);
            for j in 0..s_n {
                axpy(&mut out, st[j], &tail[t(self.o_out_s) + j * ACT..t(self.o_out_s) + (j + 1) * ACT]);
            }
            for b in 0..B {
                mb[b] = squash(mb[b]) * tail[t(self.o_gain_m) + b];
                axpy(&mut out, mb[b], &tail[t(self.o_out_m) + b * ACT..t(self.o_out_m) + (b + 1) * ACT]);
            }
            dynamic[..s_n].copy_from_slice(st);
            dynamic[d(self.o_kc)..d(self.o_tr)].copy_from_slice(kc);
            dynamic[d(self.o_mb)..d(self.o_rew)].copy_from_slice(&mb);
            dynamic[d(self.o_rew)..].copy_from_slice(&rew);
            let a = &mut act[i * ACT..(i + 1) * ACT];
            for k in 0..ACT {
                a[k] = squash(out[k]);
            }
        }
    }
}
