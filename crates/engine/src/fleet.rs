//! Fleets: many worlds stepped together, with all their brains in one batch.
//!
//! This is the engine's answer to "vmap over worlds". Each world still
//! senses and settles on the CPU, spread over threads. Between those two
//! halves of a tick, every brain of every world is stepped in one call to a
//! `FleetBrain`, which is where a GPU comes in.
//!
//! The world code is untouched: a fleet calls the same `World::sense` and
//! `World::act_and_settle` as a single run does.

use crate::body::ACT;
use crate::config::Config;
use crate::runner::{threads_or_all, JobSpec, Options, Progress, SeedJob};
use crate::store::Res;
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

/// A brain backend for a whole fleet. Row i of every array belongs to
/// creature i of the fleet. State rows have the same layout as the CPU
/// brain of the same architecture, so `develop` stays on the CPU.
pub trait FleetBrain: Send {
    /// Most creatures this backend can hold.
    fn capacity(&self) -> usize;
    /// Replace the state rows starting at creature `first`.
    fn load(&mut self, first: usize, states: &[f32]) -> Res<()>;
    /// Hand over observation rows starting at creature `first`.
    fn write_obs(&mut self, first: usize, obs: &[f32]);
    /// Start one step of brains `first` to `first + n`, on the observations
    /// last handed over for them. Returns at once, so the caller can work
    /// on other creatures while the backend steps these.
    fn submit(&mut self, first: usize, n: usize) -> Res<()>;
    /// Wait for the step submitted for exactly these brains. Their actions
    /// can then be read.
    fn collect(&mut self, first: usize, n: usize) -> Res<()>;
    /// Step the first `n` brains once and wait for them.
    fn run(&mut self, n: usize) -> Res<()> {
        self.submit(0, n)?;
        self.collect(0, n)
    }
    /// Copy out action rows starting at creature `first`.
    fn read_act(&self, first: usize, act: &mut [f32]);
    /// Copy state rows back, for inspection and tests.
    fn read_states(&mut self, first: usize, states: &mut [f32]) -> Res<()>;
}

pub type FleetFactory = Arc<dyn Fn(&Config, usize) -> Res<Box<dyn FleetBrain>> + Send + Sync>;

const SENSE: u8 = 0;
const ACT_THEN_SENSE: u8 = 1;
const ACT_ONLY: u8 = 2;
const BEGIN: u8 = 3;
const END: u8 = 4;
const QUIT: u8 = 5;

/// Where the time of one fleet generation went, in seconds.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct FleetTiming {
    pub generation: u32,
    pub creatures: usize,
    pub ticks: u32,
    /// Halves the fleet was split into (1 or 2). With two, the processor
    /// moves one half's worlds while the card steps the other half's brains.
    pub halves: usize,
    /// Opening the jobs of this batch: memory, and drawing the first
    /// genomes. Counted once, in the batch's first generation.
    pub open: f64,
    /// Placing creatures and food and developing brains, on the processor.
    pub begin: f64,
    /// Handing the developed brains to the backend.
    pub load: f64,
    /// All the ticks. The next three add up to it.
    pub life: f64,
    pub upload_obs: f64,
    /// Waiting for the backend with nothing else to do.
    pub wait: f64,
    pub world: f64,
    /// Ranking, breeding and logging.
    pub end: f64,
}

/// Some of a fleet's jobs and their rows. Each worker thread has one share
/// in each half of the fleet.
struct Share<'a> {
    jobs: &'a mut [SeedJob],
    first: usize,
    obs: Vec<f32>,
    act: Vec<f32>,
    error: Option<String>,
}

impl Share<'_> {
    fn work(&mut self, phase: u8, opt: &Options) {
        let n = self.jobs.first().map_or(0, |j| j.run.n);
        let o = self.obs.len() / (self.jobs.len() * n).max(1);
        for (k, job) in self.jobs.iter_mut().enumerate() {
            match phase {
                BEGIN => job.begin_gen(),
                END => {
                    if let Err(e) = job.end_gen(opt) {
                        self.error.get_or_insert(e);
                    }
                }
                _ => {
                    let w = &mut job.run.world;
                    if phase != SENSE {
                        w.act.copy_from_slice(&self.act[k * n * ACT..(k + 1) * n * ACT]);
                        w.act_and_settle();
                        if job.replay {
                            job.digests.push(w.digest());
                        }
                    }
                    if phase != ACT_ONLY {
                        w.sense();
                        self.obs[k * n * o..(k + 1) * n * o].copy_from_slice(&w.obs);
                    }
                }
            }
        }
    }
}

/// Wait for something another thread will do very soon: look again and
/// again for a moment, then sleep until woken. Whoever makes the condition
/// true must unpark this thread.
fn wait_until(ready: impl Fn() -> bool) {
    let t = std::time::Instant::now();
    let mut spins = 0u32;
    while !ready() {
        if spins < 64 || t.elapsed() < std::time::Duration::from_micros(200) {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::park();
        }
    }
}

/// Run one group of jobs that share a brain shape, population and lifetime
/// and stand at the same generation, to the end.
///
/// A tick has a part for the backend (step the brains) and a part for the
/// processor (move the worlds and sense). Done one after the other, each
/// waits for the other. So the fleet is split into two halves that run half
/// a tick apart: while the backend steps the brains of one half, the
/// processor moves the worlds of the other. Every world still sees exactly
/// the same sequence of steps, so results do not depend on the split.
/// EM_FLEET_HALVES=1 turns the split off.
fn run_fleet(mut jobs: Vec<SeedJob>, brain: &mut dyn FleetBrain, opt: &Options, mut open: f64) -> Res<Vec<Progress>> {
    let n = jobs[0].run.n;
    let o = jobs[0].run.brain.layout().obs;
    let life = jobs[0].run.cfg.lifetime_ticks;
    let want: usize = std::env::var("EM_FLEET_HALVES").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let halves = want.clamp(1, 2).min(jobs.len());
    let per_half = jobs.len().div_ceil(halves);
    let threads = threads_or_all(opt.threads).min(per_half);
    let per = per_half.div_ceil(threads);
    let mut first = 0;
    // halves[h][t] is what thread t does when half h is being worked on.
    let groups: Vec<Vec<Mutex<Share>>> = jobs
        .chunks_mut(per_half)
        .map(|half| {
            half.chunks_mut(per)
                .map(|c| {
                    let s = Share { first, obs: vec![0.0; c.len() * n * o], act: vec![0.0; c.len() * n * ACT], jobs: c, error: None };
                    first += s.jobs.len() * n;
                    Mutex::new(s)
                })
                .collect()
        })
        .collect();
    let total = first;
    // The creatures of each half: first and count.
    let range: Vec<(usize, usize)> = groups
        .iter()
        .map(|g| {
            let a = g[0].lock().unwrap().first;
            (a, g.iter().map(|s| s.lock().unwrap().jobs.len() * n).sum())
        })
        .collect();
    let workers = groups.iter().map(Vec::len).max().unwrap_or(1);
    let phase = AtomicU8::new(SENSE);
    // Bit h is set when half h is to be worked on.
    let mask = AtomicU8::new(0);
    // A phase starts when `epoch` moves on, and is over when `done` has
    // counted every worker. Phases follow each other within a fraction of a
    // millisecond, so both sides spin for a moment before they sleep.
    let (epoch, done) = (AtomicU32::new(0), AtomicU32::new(0));
    let main = std::thread::current();
    let result: Res<()> = std::thread::scope(|scope| {
        let mut hands = Vec::new();
        for t in 0..workers {
            let (groups, phase, mask, epoch, done, main) = (&groups, &phase, &mask, &epoch, &done, &main);
            let h = scope.spawn(move || {
                let mut seen = 0u32;
                loop {
                    wait_until(|| epoch.load(Ordering::Acquire) != seen);
                    seen = seen.wrapping_add(1);
                    let p = phase.load(Ordering::Acquire);
                    if p == QUIT {
                        break;
                    }
                    let m = mask.load(Ordering::Acquire);
                    for (h, g) in groups.iter().enumerate() {
                        if m & (1 << h) != 0 {
                            if let Some(share) = g.get(t) {
                                share.lock().unwrap().work(p, opt);
                            }
                        }
                    }
                    done.fetch_add(1, Ordering::AcqRel);
                    main.unpark();
                }
            });
            hands.push(h.thread().clone());
        }
        let go = |p: u8, m: u8| {
            phase.store(p, Ordering::Release);
            mask.store(m, Ordering::Release);
            done.store(0, Ordering::Release);
            epoch.fetch_add(1, Ordering::AcqRel);
            for h in &hands {
                h.unpark();
            }
        };
        // Every worker runs one phase on the chosen halves, and this thread
        // waits for them all.
        let work = |p: u8, m: u8| {
            go(p, m);
            wait_until(|| done.load(Ordering::Acquire) == workers as u32);
        };
        let every = (1u8 << groups.len()) - 1;
        let mut life_of_fleet = || -> Res<()> {
            loop {
                let (gen, finished) = {
                    let s = groups[0][0].lock().unwrap();
                    (s.jobs[0].run.gen, s.jobs[0].finished())
                };
                if finished || opt.stop_at == Some(gen) || opt.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Ok(());
                }
                let mut t = FleetTiming { generation: gen, creatures: total, ticks: life, halves: groups.len(), open: std::mem::take(&mut open), ..Default::default() };
                let clock = std::time::Instant::now();
                let since = |a: std::time::Instant| a.elapsed().as_secs_f64();
                work(BEGIN, every);
                t.begin = since(clock);
                let a = std::time::Instant::now();
                for share in groups.iter().flatten() {
                    let s = share.lock().unwrap();
                    for (k, job) in s.jobs.iter().enumerate() {
                        brain.load(s.first + k * n, &job.run.states)?;
                    }
                }
                t.load = since(a);
                let t0 = std::time::Instant::now();
                work(SENSE, every);
                t.world += since(t0);
                // Hand a half's observations over and start its brains.
                let start_half = |brain: &mut dyn FleetBrain, h: usize, t: &mut FleetTiming| -> Res<()> {
                    let a = std::time::Instant::now();
                    for share in &groups[h] {
                        let s = share.lock().unwrap();
                        brain.write_obs(s.first, &s.obs);
                    }
                    let r = brain.submit(range[h].0, range[h].1);
                    t.upload_obs += since(a);
                    r
                };
                for h in 0..groups.len() {
                    start_half(brain, h, &mut t)?;
                }
                for tick in 0..life {
                    for h in 0..groups.len() {
                        // While this waits and the processor then moves this
                        // half's worlds, the backend is already stepping the
                        // other half.
                        let a = std::time::Instant::now();
                        brain.collect(range[h].0, range[h].1)?;
                        t.wait += since(a);
                        let a = std::time::Instant::now();
                        for share in &groups[h] {
                            let mut s = share.lock().unwrap();
                            let first = s.first;
                            brain.read_act(first, &mut s.act);
                        }
                        let last = tick + 1 == life;
                        work(if last { ACT_ONLY } else { ACT_THEN_SENSE }, 1 << h);
                        t.world += since(a);
                        if !last {
                            start_half(brain, h, &mut t)?;
                        }
                    }
                }
                t.life = since(t0);
                let a = std::time::Instant::now();
                work(END, every);
                t.end = since(a);
                if std::env::var("EM_FLEET_TIMING").is_ok() {
                    eprintln!("fleet gen {gen}: {total} creatures in {} halves, {life} ticks, open {:.3}s, begin {:.3}s, load {:.3}s, life {:.3}s (upload obs {:.3}, waiting for the backend {:.3}, cpu world {:.3}), end of generation {:.3}s", t.halves, t.open, t.begin, t.load, t.life, t.upload_obs, t.wait, t.world, t.end);
                }
                if let Some(f) = &opt.on_fleet {
                    f(&t);
                }
                for share in groups.iter().flatten() {
                    if let Some(e) = share.lock().unwrap().error.take() {
                        return Err(e);
                    }
                }
            }
        };
        let r = life_of_fleet();
        go(QUIT, 0);
        r
    });
    drop(groups);
    result?;
    Ok(jobs.into_iter().map(|j| j.progress).collect())
}

/// Group GPU jobs into fleets and run them. Results come back in job order.
pub fn run_fleets(specs: &[JobSpec], opt: &Options) -> Res<Vec<Progress>> {
    let factory = opt.fleet.as_ref().ok_or("this config asks for brain.backend gpu, but this program was started without a GPU backend")?;
    let mut out: Vec<Option<Progress>> = vec![None; specs.len()];
    // Worlds can step together if their brains have the same shape and
    // their populations and lifetimes match.
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    for (i, spec) in specs.iter().enumerate() {
        let c = &spec.cfg;
        let key = format!("{} {} {} {} {} {} {}", c.brain.architecture, c.brain.max_hidden, c.body.rays, c.world.food_types, c.population, c.lifetime_ticks, c.generations);
        match groups.iter_mut().find(|g| g.0 == key) {
            Some(g) => g.1.push(i),
            None => groups.push((key, vec![i])),
        }
    }
    for (_, group) in groups {
        let cfg = specs[group[0]].cfg.clone();
        let n = cfg.population;
        // Jobs are opened a batch at a time: each holds its genomes and
        // brain states in main memory. 2.5 GB of that at once by default.
        let l = crate::brain::build(&cfg, &crate::body::Body::new(&cfg).layout).layout().clone();
        let per_world = (n * (3 * l.genome_len + l.state_len) * 4) as u64 + (1 << 20);
        let budget: u64 = std::env::var("EM_FLEET_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(2_500_000_000);
        let ram_worlds = ((budget / per_world) as usize).max(1);
        let mut brain = factory(&cfg, group.len().min(ram_worlds) * n)?;
        let worlds = (brain.capacity() / n).min(ram_worlds).max(1);
        for batch in group.chunks(worlds) {
            let opening = std::time::Instant::now();
            let mut by_gen: std::collections::BTreeMap<u32, (Vec<usize>, Vec<SeedJob>)> = Default::default();
            // Opening a job draws its first genomes, which is real work for
            // big brains, so the batch is opened on all threads.
            let opened = crate::runner::parallel(batch.len(), opt.threads, |k| {
                let i = batch[k];
                SeedJob::open_with(&specs[i].cfg, specs[i].seed, &specs[i].run_dir, !opt.no_files)
            });
            for (&i, job) in batch.iter().zip(opened) {
                match job? {
                    Err(done) => out[i] = Some(done),
                    Ok(job) => {
                        let e = by_gen.entry(job.run.gen).or_default();
                        e.0.push(i);
                        e.1.push(job);
                    }
                }
            }
            let mut open = opening.elapsed().as_secs_f64();
            for (_, (ids, jobs)) in by_gen {
                for (i, p) in ids.into_iter().zip(run_fleet(jobs, brain.as_mut(), opt, std::mem::take(&mut open))?) {
                    out[i] = Some(p);
                }
            }
        }
    }
    Ok(out.into_iter().map(|p| p.unwrap()).collect())
}
