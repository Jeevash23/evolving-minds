//! Throughput benchmark: creature-steps per second for W parallel worlds.
//!
//! A world here is what a run simulates in one generation: the config's
//! whole population living `ticks` ticks from random brains. Worlds are
//! spread over all cores, each thread reusing one set of buffers. The
//! clock covers everything a generation costs (drawing genomes, developing
//! brains, the ticks).
//!
//! Creatures are given enough energy to live the whole time, so a world
//! costs exactly population x ticks creature-steps. That is how the budget
//! of an experiment is counted, and it is the costly case: no dead slots.

use crate::config::Config;
use crate::evolve::Run;
use crate::runner::{parallel, threads_or_all};
use serde::Serialize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, Serialize)]
pub struct BenchResult {
    pub architecture: String,
    pub worlds: usize,
    pub threads: usize,
    pub population: usize,
    pub ticks: u32,
    pub creature_steps: u64,
    pub seconds: f64,
    pub creature_steps_per_s: f64,
    /// XOR of the final state hash of every world. The same on every
    /// machine and thread count.
    pub checksum: String,
    /// Share of thread time spent in each part of a generation.
    pub share_setup: f64,
    pub share_sense: f64,
    pub share_think: f64,
    pub share_act: f64,
}

pub fn bench(cfg: &Config, worlds: usize, ticks: u32, threads: usize) -> BenchResult {
    let mut c = cfg.clone();
    c.probes.clear();
    c.lifetime_ticks = ticks;
    c.energy.start = 1.0e6;
    let cfg = Arc::new(c);
    let threads = threads_or_all(threads).min(worlds);
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    let per_thread = parallel(threads, threads, |_| {
        let mut run: Option<Run> = None;
        let (mut steps, mut sum) = (0u64, 0u64);
        let mut t = [std::time::Duration::ZERO; 4];
        loop {
            let w = next.fetch_add(1, Ordering::Relaxed);
            if w >= worlds {
                break;
            }
            let run = match run.as_mut() {
                Some(r) => {
                    r.reseed(w as u32);
                    r
                }
                None => run.insert(Run::new(cfg.clone(), w as u32)),
            };
            let t0 = Instant::now();
            run.begin_generation();
            let mut t1 = Instant::now();
            t[0] += t1 - t0;
            while run.world.tick < ticks {
                steps += run.world.live.len() as u64;
                run.world.sense();
                let t2 = Instant::now();
                run.brain.step(&mut run.states, &run.world.live, &run.world.obs, &mut run.world.act);
                let t3 = Instant::now();
                run.world.act_and_settle();
                let t4 = Instant::now();
                t[1] += t2 - t1;
                t[2] += t3 - t2;
                t[3] += t4 - t3;
                t1 = t4;
            }
            sum ^= run.world.digest();
        }
        (steps, sum, t.map(|d| d.as_secs_f64()))
    });
    let seconds = started.elapsed().as_secs_f64();
    let steps: u64 = per_thread.iter().map(|p| p.0).sum();
    let sum = per_thread.iter().fold(0u64, |a, p| a ^ p.1);
    let mut phase = [0.0f64; 4];
    for p in &per_thread {
        for k in 0..4 {
            phase[k] += p.2[k];
        }
    }
    let all: f64 = phase.iter().sum::<f64>().max(1e-12);
    BenchResult {
        share_setup: phase[0] / all,
        share_sense: phase[1] / all,
        share_think: phase[2] / all,
        share_act: phase[3] / all,
        architecture: cfg.brain.architecture.clone(),
        worlds,
        threads,
        population: cfg.population,
        ticks,
        creature_steps: steps,
        seconds,
        creature_steps_per_s: steps as f64 / seconds,
        checksum: format!("{sum:016x}"),
    }
}
