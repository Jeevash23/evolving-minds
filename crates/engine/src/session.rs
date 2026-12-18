//! An inspectable, steerable generation. This is what the viewer drives.
//!
//! A session holds one generation of one run and can move to any tick of
//! it. It opens from a replay file (then every tick is checked against the
//! hashes recorded by the original run) or live from a config.
//!
//! Interventions are first-class. Each one is stamped with its tick, kept
//! in a list and appended to a log file. Moving back in time and forward
//! again re-applies them, so a branch is reproducible from the replay plus
//! the log. Intervening at an earlier tick drops the later interventions:
//! that is "rewind and branch".

use crate::body::ACT;
use crate::config::Config;
use crate::evolve::Run;
use crate::store::{self, err, Res};
use crate::world::World;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const KEYFRAME_EVERY: u32 = 100;
pub const TRACE_TICKS: usize = 240;
/// Columns before the observation in a trace row: energy, x, y.
pub const TRACE_HEAD: usize = 3;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    /// Silence one unit of one creature's brain.
    Knockout { creature: u32, group: u32, unit: u32 },
    /// Undo a knockout of a unit inside the brain.
    Restore { creature: u32, group: u32, unit: u32 },
    DropFood { x: f32, y: f32, cue: u8 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Intervention {
    pub tick: u32,
    #[serde(flatten)]
    pub action: Action,
}

struct Keyframe {
    tick: u32,
    world: World,
    states: Vec<f32>,
    /// In ecological mode births change genomes and identities too.
    eco: Option<(Vec<f32>, crate::evolve::Eco, Vec<u32>)>,
}

/// Recent history of the watched creature, one row per tick:
/// energy, x, y, then observation, then activity of every unit inside the
/// brain, then action.
#[derive(Default)]
pub struct Trace {
    pub first_tick: u32,
    pub width: usize,
    pub rows: Vec<f32>,
}

impl Trace {
    pub fn len(&self) -> usize {
        if self.width == 0 { 0 } else { self.rows.len() / self.width }
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.rows[i * self.width..(i + 1) * self.width]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Check {
    /// No recorded hashes to compare with (a live session).
    None,
    /// Every tick visited so far matched the original run.
    Verified,
    /// The world differs from the recorded run from this tick on.
    Diverged(u32),
    /// Interventions were made, so this is a new branch from this tick.
    Branch(u32),
}

pub struct Session {
    pub run: Run,
    pub source: String,
    digests: Vec<u64>,
    diverged: Option<u32>,
    pub interventions: Vec<Intervention>,
    keyframes: Vec<Keyframe>,
    /// Living creatures and mean energy at each tick visited so far.
    pub alive_hist: Vec<u32>,
    pub energy_hist: Vec<f32>,
    pub watch: Option<usize>,
    pub trace: Trace,
    log: Option<PathBuf>,
}

impl Session {
    fn start(run: Run, source: String, digests: Vec<u64>, log: Option<PathBuf>) -> Session {
        let mut s = Session { run, source, digests, diverged: None, interventions: Vec::new(), keyframes: Vec::new(), alive_hist: Vec::new(), energy_hist: Vec::new(), watch: None, trace: Trace::default(), log };
        s.run.begin_generation();
        s.reset_history();
        s.log_line(&serde_json::json!({
            "kind": "session", "source": s.source, "config_hash": s.run.hash.hex(), "seed": s.run.seed, "generation": s.run.gen,
        }));
        s
    }

    pub fn from_replay(path: &Path, log: Option<PathBuf>) -> Res<Session> {
        let r = store::read_replay(path)?;
        let mut run = Run::new(Arc::new(r.cfg), r.seed);
        run.restore(r.gen, r.genomes, r.parents, r.roots, r.good_early, r.good_late);
        if !r.extra.is_empty() {
            run.restore_eco(&r.extra)?;
        }
        // A run made on the GPU cannot be checked tick by tick here: the
        // viewer re-lives the generation with the CPU brains, and rounding
        // differences grow. It is shown as an unchecked re-run.
        let digests = if run.cfg.brain.backend == "gpu" { Vec::new() } else { r.digests };
        Ok(Self::start(run, path.display().to_string(), digests, log))
    }

    pub fn live(cfg: Config, seed: u32, log: Option<PathBuf>) -> Res<Session> {
        cfg.validate()?;
        let mut cfg = cfg;
        cfg.probes.clear();
        Ok(Self::start(Run::new(Arc::new(cfg), seed), "live".into(), Vec::new(), log))
    }

    fn reset_history(&mut self) {
        self.keyframes.clear();
        self.alive_hist.clear();
        self.energy_hist.clear();
        self.diverged = None;
        self.trace.rows.clear();
        self.trace.first_tick = 0;
        self.arrive();
    }

    pub fn tick(&self) -> u32 {
        self.run.world.tick
    }
    pub fn lifetime(&self) -> u32 {
        self.run.world.lifetime
    }

    pub fn check(&self) -> Check {
        if let Some(i) = self.interventions.first() {
            Check::Branch(i.tick)
        } else if let Some(t) = self.diverged {
            Check::Diverged(t)
        } else if self.digests.is_empty() {
            Check::None
        } else {
            Check::Verified
        }
    }

    /// Book-keeping on reaching a tick: history, keyframe, then the
    /// interventions stamped with this tick.
    fn arrive(&mut self) {
        let t = self.tick();
        let w = &self.run.world;
        if self.alive_hist.len() == t as usize {
            self.alive_hist.push(w.live.len() as u32);
            self.energy_hist.push((w.total_energy() as f64 / crate::config::MICRO / w.live.len().max(1) as f64) as f32);
        }
        if t % KEYFRAME_EVERY == 0 && !self.keyframes.iter().any(|k| k.tick == t) {
            let eco = self.run.eco.clone().map(|e| (self.run.genomes.clone(), e, self.run.roots.clone()));
            self.keyframes.push(Keyframe { tick: t, world: w.clone(), states: self.run.states.clone(), eco });
            self.keyframes.sort_by_key(|k| k.tick);
        }
        for i in 0..self.interventions.len() {
            if self.interventions[i].tick == t {
                let a = self.interventions[i].action.clone();
                self.apply(&a);
            }
        }
    }

    fn apply(&mut self, a: &Action) {
        let s = self.run.state_len();
        match *a {
            Action::Knockout { creature, group, unit } | Action::Restore { creature, group, unit } => {
                let gain = if matches!(a, Action::Knockout { .. }) { 0.0 } else { 1.0 };
                let c = creature as usize;
                if c < self.run.n {
                    self.run.brain.layout().set_gain(&mut self.run.states[c * s..(c + 1) * s], group as usize, unit as usize, gain);
                }
            }
            Action::DropFood { x, y, cue } => {
                self.run.world.drop_food(x, y, cue.min(self.run.world.body.types as u8 - 1));
            }
        }
    }

    fn push_trace(&mut self) {
        let Some(c) = self.watch else { return };
        let l = self.run.brain.layout();
        let w = &self.run.world;
        let o = l.obs;
        let width = TRACE_HEAD + o + l.hidden_units() + ACT;
        if self.trace.width != width {
            self.trace.width = width;
            self.trace.rows.clear();
        }
        if self.trace.rows.is_empty() {
            self.trace.first_tick = w.tick - 1;
        }
        let st = &self.run.states[c * l.state_len..(c + 1) * l.state_len];
        self.trace.rows.push((w.energy[c] as f64 / crate::config::MICRO) as f32);
        self.trace.rows.push(w.x[c]);
        self.trace.rows.push(w.y[c]);
        self.trace.rows.extend_from_slice(&w.obs[c * o..(c + 1) * o]);
        for g in &l.groups[1..l.groups.len() - 1] {
            if let Some(at) = g.act {
                self.trace.rows.extend_from_slice(&st[at..at + g.len]);
            }
        }
        self.trace.rows.extend_from_slice(&w.act[c * ACT..(c + 1) * ACT]);
        if self.trace.len() > TRACE_TICKS {
            self.trace.rows.drain(..width);
            self.trace.first_tick += 1;
        }
    }

    /// Advance one tick. Returns false at the end of the lifetime.
    pub fn step(&mut self) -> bool {
        if self.tick() >= self.lifetime() {
            return false;
        }
        self.run.step();
        let t = self.tick();
        if self.interventions.is_empty() && self.diverged.is_none() {
            if let Some(&d) = self.digests.get(t as usize - 1) {
                if d != self.run.world.digest() {
                    self.diverged = Some(t);
                }
            }
        }
        self.push_trace();
        self.arrive();
        true
    }

    /// Go to tick `t`, forwards or backwards.
    pub fn seek(&mut self, t: u32) {
        let t = t.min(self.lifetime());
        let cur = self.tick();
        let near = t >= cur && t - cur <= 2 * KEYFRAME_EVERY;
        if !near {
            self.rebuild(t);
            return;
        }
        while self.tick() < t && self.step() {}
    }

    /// Go to tick `t` from a keyframe, refilling the trace on the way.
    pub fn rebuild(&mut self, t: u32) {
        let t = t.min(self.lifetime());
        let from = if self.watch.is_some() { t.saturating_sub(TRACE_TICKS as u32) } else { t };
        let k = self.keyframes.iter().rev().find(|k| k.tick <= from).expect("keyframe 0 always exists");
        self.run.world = k.world.clone();
        self.run.states.copy_from_slice(&k.states);
        if let Some((genomes, eco, roots)) = k.eco.clone() {
            self.run.genomes = genomes;
            self.run.eco = Some(eco);
            self.run.roots = roots;
        }
        self.trace.rows.clear();
        let watch = self.watch.take();
        // Interventions stamped with the keyframe's own tick are not in it.
        self.arrive();
        while self.tick() < t {
            if self.watch.is_none() && self.tick() >= from {
                self.watch = watch;
            }
            if !self.step() {
                break;
            }
        }
        self.watch = watch;
    }

    pub fn set_watch(&mut self, creature: Option<usize>) {
        self.watch = creature.filter(|&c| c < self.run.n);
        self.rebuild(self.tick());
    }

    /// Make an intervention now. It is applied, recorded and logged.
    /// Anything recorded for later ticks belonged to another future and is
    /// dropped.
    pub fn intervene(&mut self, action: Action) {
        let t = self.tick();
        let before = self.interventions.len();
        self.interventions.retain(|i| i.tick <= t);
        if self.interventions.len() != before {
            self.log_line(&serde_json::json!({ "kind": "branch", "tick": t, "dropped": before - self.interventions.len() }));
        }
        self.forget_future(t);
        self.apply(&action);
        let iv = Intervention { tick: t, action };
        self.log_line(&serde_json::to_value(&iv).unwrap());
        self.interventions.push(iv);
    }

    /// Remove every intervention and return to the recorded timeline.
    pub fn clear_interventions(&mut self) {
        if self.interventions.is_empty() {
            return;
        }
        let t = self.tick();
        self.interventions.clear();
        self.log_line(&serde_json::json!({ "kind": "clear", "tick": t }));
        self.forget_future(0);
        self.rebuild(t);
    }

    fn forget_future(&mut self, t: u32) {
        self.keyframes.retain(|k| k.tick <= t);
        self.alive_hist.truncate(t as usize + 1);
        self.energy_hist.truncate(t as usize + 1);
    }

    /// Live the rest of this life, breed, and start the next generation.
    pub fn next_generation(&mut self) {
        self.run.run_life(None);
        if self.run.eco.is_some() {
            // An ecological world just carries on into its next epoch.
            self.run.eco_rows(false);
            self.run.end_epoch();
        } else {
            self.run.rank_by_energy();
            self.run.breed();
        }
        self.interventions.clear();
        self.digests.clear();
        self.run.begin_generation();
        self.reset_history();
        self.log_line(&serde_json::json!({ "kind": "generation", "generation": self.run.gen }));
        if self.watch.is_some() {
            self.rebuild(0);
        }
    }

    fn log_line(&self, v: &serde_json::Value) {
        let Some(path) = &self.log else { return };
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{v}");
        }
    }

    /// Re-apply the interventions of a saved log: the last session in the
    /// file, with its branch cuts honoured.
    pub fn load_interventions(&mut self, path: &Path) -> Res<usize> {
        let text = std::fs::read_to_string(path).or_else(|e| err(path.display(), e))?;
        let mut list: Vec<Intervention> = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line).or_else(|e| err(path.display(), e))?;
            match v["kind"].as_str() {
                Some("session") | Some("clear") | Some("generation") => list.clear(),
                Some("branch") => {}
                _ => {
                    let iv: Intervention = serde_json::from_value(v).or_else(|e| err(path.display(), e))?;
                    list.retain(|i| i.tick <= iv.tick);
                    list.push(iv);
                }
            }
        }
        let t = self.tick();
        self.interventions = list;
        self.forget_future(0);
        self.keyframes.clear();
        self.run.begin_generation();
        self.alive_hist.clear();
        self.energy_hist.clear();
        self.arrive();
        self.rebuild(t);
        Ok(self.interventions.len())
    }
}
