//! An inspectable, steerable generation. This is what the viewer drives.
//!
//! A session holds one generation of one run and can move to any tick of
//! it. It opens from a replay file (then every tick is checked against the
//! hashes recorded by the original run), from a checkpoint (then the life
//! as a whole is checked against the log of the run) or live from a config.
//!
//! Interventions are first-class. Each one is stamped with its tick, kept
//! in a list and appended to a log file. Moving back in time and forward
//! again re-applies them, so a branch is reproducible from the replay plus
//! the log. Intervening at an earlier tick drops the later interventions:
//! that is "rewind and branch".

use crate::body::ACT;
use crate::config::Config;
use crate::evolve::Run;
use crate::runner::{self, Life};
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
    /// Predators with brains, where there are any.
    hunters: Option<Hunters>,
}

/// What `Run` holds of predators with brains, beside the world: how they
/// feel, sense and act, and who they are where they are born in the world.
#[derive(Clone)]
struct Hunters {
    genomes: Vec<f32>,
    states: Vec<f32>,
    obs: Vec<f32>,
    out: Vec<f32>,
    pred: Option<crate::evolve::PredEco>,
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

/// One bite of one creature. `tick` is the first one at which it shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bite {
    pub tick: u32,
    /// The creature's slot or, in an ecological run, its identity.
    pub who: i64,
    pub good: bool,
}

/// A share of good bites is given only over this many bites or more.
pub const FEW_BITES: u64 = 10;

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
    /// Lived again from a checkpoint, which holds no hashes. The life as a
    /// whole is held against the run's own log of that generation.
    Relived(Against),
}

/// How a life lived again from a checkpoint compares with the run's log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Against {
    /// The life has not been lived to its end yet.
    NotYet,
    /// Survivors, bites and foraging are the same to the last bit.
    Same,
    Differs,
    /// The log does not have this generation. It is the one after the last.
    NotLogged,
    /// The log cannot be read.
    NoLog,
    /// The run was made on a graphics card and is lived here on the
    /// processor, where rounding differs, so the two are not compared.
    OtherBackend,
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
    /// All bites up to each tick visited, [good, bad], and the share of the
    /// food there that is good, where the world has one good food for all.
    pub bites_hist: Vec<[u64; 2]>,
    pub food_hist: Vec<Option<f32>>,
    /// Every bite up to the last tick visited, by who took it.
    pub bites: Vec<Bite>,
    pub watch: Option<usize>,
    pub trace: Trace,
    log: Option<PathBuf>,
    /// The line that names this session is in the log. It is written with the
    /// first intervention, so looking at a run writes nothing beside it.
    headed: bool,
    /// For a life from a checkpoint: how it compares with the log, and what
    /// the log says of it.
    relived: Option<Against>,
    logged: Option<Life>,
}

impl Session {
    fn start(run: Run, source: String, digests: Vec<u64>, log: Option<PathBuf>) -> Session {
        let mut s = Session { run, source, digests, diverged: None, interventions: Vec::new(), keyframes: Vec::new(), alive_hist: Vec::new(), energy_hist: Vec::new(), bites_hist: Vec::new(), food_hist: Vec::new(), bites: Vec::new(), watch: None, trace: Trace::default(), log, headed: false, relived: None, logged: None };
        s.run.begin_generation();
        s.reset_history();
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

    /// The population of a checkpoint, about to live that generation as the
    /// run did. It is how a generation with no replay is looked at, such as
    /// the one after the last, which only the checkpoint holds.
    pub fn from_checkpoint(dir: &Path, seed: u32, generation: Option<u32>, log: Option<PathBuf>) -> Res<Session> {
        let (run, path) = runner::at_checkpoint(dir, seed, generation)?;
        let (against, logged) = if run.cfg.brain.backend == "gpu" {
            (Against::OtherBackend, None)
        } else {
            match runner::logged_life(dir, seed, run.gen) {
                Ok(Some(life)) => (Against::NotYet, Some(life)),
                Ok(None) => (Against::NotLogged, None),
                Err(_) => (Against::NoLog, None),
            }
        };
        let mut s = Self::start(run, path.display().to_string(), Vec::new(), log);
        (s.relived, s.logged) = (Some(against), logged);
        Ok(s)
    }

    /// Whether this life is lived again from a checkpoint.
    pub fn is_relived(&self) -> bool {
        self.relived.is_some()
    }

    pub fn live(cfg: Config, seed: u32, log: Option<PathBuf>) -> Res<Session> {
        cfg.validate()?;
        let mut cfg = cfg;
        cfg.probes.clear();
        Ok(Self::start(Run::new(Arc::new(cfg), seed), "live".into(), Vec::new(), log))
    }

    fn reset_history(&mut self) {
        self.keyframes.clear();
        self.clear_history();
        self.diverged = None;
        self.trace.rows.clear();
        self.trace.first_tick = 0;
        self.arrive();
    }

    fn clear_history(&mut self) {
        self.alive_hist.clear();
        self.energy_hist.clear();
        self.bites_hist.clear();
        self.food_hist.clear();
        self.bites.clear();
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
        } else if let Some(against) = self.relived {
            Check::Relived(against)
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
            self.bites_hist.push(w.eaten);
            self.food_hist.push(w.good_left().filter(|f| f.1 > 0).map(|f| (f.0 as f64 / f.1 as f64) as f32));
        }
        if t % KEYFRAME_EVERY == 0 && !self.keyframes.iter().any(|k| k.tick == t) {
            let eco = self.run.eco.clone().map(|e| (self.run.genomes.clone(), e, self.run.roots.clone()));
            let r = &self.run;
            let hunters = (!r.pred_genomes.is_empty()).then(|| Hunters { genomes: r.pred_genomes.clone(), states: r.pred_states.clone(), obs: r.pred_obs.clone(), out: r.pred_out.clone(), pred: r.pred.clone() });
            self.keyframes.push(Keyframe { tick: t, world: w.clone(), states: r.states.clone(), eco, hunters });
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

    /// Who is in a slot now: the slot itself or, in an ecological run, the
    /// identity of the creature living there.
    pub fn who(&self, slot: usize) -> i64 {
        self.run.eco.as_ref().map_or(slot as i64, |e| e.ids[slot])
    }

    /// The ticks of this life at which another food becomes the good one.
    pub fn changes(&self) -> Vec<u32> {
        let w = &self.run.world;
        if w.has_diet() && !w.diet_in_world() {
            return Vec::new();
        }
        (1..self.lifetime()).filter(|&t| w.good_at(t) != w.good_at(t - 1)).collect()
    }

    /// The share of good ones among all bites of the last `window` ticks
    /// before tick `t`. The window never reaches back past a change of the
    /// good food. None where there were too few bites to give a share.
    pub fn good_share(&self, t: u32, window: u32, changes: &[u32]) -> Option<f32> {
        let from = changes.iter().rev().find(|&&c| c < t).copied().unwrap_or(0).max(t.saturating_sub(window));
        let (a, b) = (self.bites_hist.get(from as usize)?, self.bites_hist.get(t as usize)?);
        let (good, bad) = (b[0] - a[0], b[1] - a[1]);
        (good + bad >= FEW_BITES).then(|| (good as f64 / (good + bad) as f64) as f32)
    }

    /// Advance one tick. Returns false at the end of the lifetime.
    pub fn step(&mut self) -> bool {
        if self.tick() >= self.lifetime() {
            return false;
        }
        // On a tick visited for the first time, who bites what is kept.
        let fresh = self.alive_hist.len() == self.tick() as usize + 1;
        let w = &self.run.world;
        let before: Vec<(i64, u32, u32)> = if fresh { (0..w.good_bites.len()).map(|i| (self.who(i), w.good_bites[i], w.bad_bites[i])).collect() } else { Vec::new() };
        self.run.think();
        // Looked at before the dead are replaced, or a creature that bites
        // and is replaced in one tick would lose that bite.
        let taken: Vec<(i64, bool)> = self.run.settle_with(|w| before.iter().enumerate().filter(|&(i, &(_, g, b))| w.good_bites[i] > g || w.bad_bites[i] > b).map(|(i, &(who, g, _))| (who, w.good_bites[i] > g)).collect());
        let t = self.tick();
        self.bites.extend(taken.into_iter().map(|(who, good)| Bite { tick: t, who, good }));
        if self.interventions.is_empty() && self.diverged.is_none() {
            if let Some(&d) = self.digests.get(t as usize - 1) {
                if d != self.run.world.digest() {
                    self.diverged = Some(t);
                }
            }
        }
        if self.relived == Some(Against::NotYet) && self.interventions.is_empty() && t == self.lifetime() {
            let same = self.logged.is_some_and(|l| runner::same_life(&l, &runner::life_of(&self.run)));
            self.relived = Some(if same { Against::Same } else { Against::Differs });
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
        if let Some(h) = k.hunters.clone() {
            (self.run.pred_genomes, self.run.pred_states, self.run.pred_obs, self.run.pred_out, self.run.pred) = (h.genomes, h.states, h.obs, h.out, h.pred);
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
        self.bites_hist.truncate(t as usize + 1);
        self.food_hist.truncate(t as usize + 1);
        self.bites.retain(|b| b.tick <= t);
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
        (self.relived, self.logged) = (None, None);
        self.run.begin_generation();
        self.reset_history();
        if self.headed {
            self.log_line(&serde_json::json!({ "kind": "generation", "generation": self.run.gen }));
        }
        if self.watch.is_some() {
            self.rebuild(0);
        }
    }

    fn log_line(&mut self, v: &serde_json::Value) {
        let Some(path) = &self.log else { return };
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            if !self.headed {
                let head = serde_json::json!({ "kind": "session", "source": self.source, "config_hash": self.run.hash.hex(), "seed": self.run.seed, "generation": self.run.gen });
                let _ = writeln!(f, "{head}");
                self.headed = true;
            }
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
        self.clear_history();
        self.arrive();
        self.rebuild(t);
        Ok(self.interventions.len())
    }
}
