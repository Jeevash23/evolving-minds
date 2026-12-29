//! Runs experiments: one folder per run, one sub-folder per seed.
//!
//!   runs/<name>-<hash>/config.yaml, manifest.json
//!   runs/<name>-<hash>/seed-000/generations.parquet, lineage.parquet,
//!                               checkpoints/, replays/, progress.json
//!
//! Seeds are spread over threads. A seed never shares state with another
//! seed, so the thread count cannot change any output.

use crate::config::{Config, ENGINE_VERSION};
use crate::evolve::{LineageRow, Run};
use crate::store::{self, err, Journals, Res};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub name: String,
    pub config_hash: String,
    pub engine_version: String,
    pub seeds: Vec<u32>,
    pub generations: u32,
}

/// Progress of one seed. Holds wall-clock numbers, so it is not one of the
/// reproducible outputs.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Progress {
    pub seed: u32,
    pub generation: u32,
    pub generations: u32,
    pub complete: bool,
    pub foraging: f64,
    pub survivors: i64,
    pub learning_index_mean: Option<f64>,
    pub elapsed_s: f64,
    pub creature_steps_per_s: f64,
}

#[derive(Clone, Default)]
pub struct Options {
    /// Stop each seed when it reaches this generation, as if interrupted.
    pub stop_at: Option<u32>,
    pub threads: usize,
    /// Called from worker threads after every generation.
    pub on_progress: Option<Arc<dyn Fn(&Progress) + Send + Sync>>,
    /// Set to true to stop all seeds at their next generation boundary.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Makes the brain backend for GPU jobs. The engine itself has no GPU
    /// code. A program that wants GPU runs passes one in.
    pub fleet: Option<crate::fleet::FleetFactory>,
    /// Read and write no files at all. For benchmarks.
    pub no_files: bool,
    /// Called after every generation of a GPU fleet with where its time went.
    pub on_fleet: Option<Arc<dyn Fn(&crate::fleet::FleetTiming) + Send + Sync>>,
}

pub fn run_dir(out: &Path, cfg: &Config) -> PathBuf {
    out.join(format!("{}-{}", cfg.name, cfg.hash().short()))
}

pub fn seed_dir(run_dir: &Path, seed: u32) -> PathBuf {
    run_dir.join(format!("seed-{seed:03}"))
}

pub fn threads_or_all(n: usize) -> usize {
    if n > 0 {
        n
    } else {
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
    }
}

/// Run `jobs` closures over `threads` threads and return results in job order.
pub fn parallel<T: Send>(jobs: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<T>>> = Mutex::new((0..jobs).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..threads_or_all(threads).min(jobs.max(1)) {
            s.spawn(|| loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= jobs {
                    break;
                }
                let r = f(j);
                out.lock().unwrap()[j] = Some(r);
            });
        }
    });
    out.into_inner().unwrap().into_iter().map(|r| r.unwrap()).collect()
}

fn write_json<T: Serialize>(path: &Path, v: &T) -> Res<()> {
    store::write_atomic(path, serde_json::to_string_pretty(v).unwrap().as_bytes())
}

fn write_logs(dir: &Path, run: &Run, j: &Journals) -> Res<()> {
    store::write_generations(&dir.join("generations.parquet"), &run.cfg, &run.hash, run.seed, &j.gen_rows()?)?;
    if run.cfg.log.lineage {
        store::write_lineage(&dir.join("lineage.parquet"), run.seed, &j.lineage_rows()?)?;
    }
    Ok(())
}

/// One seed of one run, with its files open. The life of a generation can
/// be lived on the CPU by the job itself (`live`) or by a fleet that steps
/// many jobs together on a GPU.
pub struct SeedJob {
    pub run: Run,
    dir: PathBuf,
    journals: Option<Journals>,
    /// The compact lineage, when the config keeps one.
    compact: Option<store::Compact>,
    /// The lineage of predators that live in the world.
    pred_compact: Option<store::Compact>,
    pub progress: Progress,
    started: Instant,
    steps: u64,
    lineage: Vec<LineageRow>,
    pub digests: Vec<u64>,
    pub replay: bool,
    /// For a replay: what the run held when this generation began.
    snapshot: Vec<u8>,
    structure: (f64, f64),
}

impl SeedJob {
    /// Open a seed, picking up from its latest checkpoint if it has one.
    /// A seed that is already complete comes back as `Err(progress)`.
    pub fn open(cfg: &Arc<Config>, seed: u32, run_dir: &Path) -> Res<Result<SeedJob, Progress>> {
        Self::open_with(cfg, seed, run_dir, true)
    }

    /// With `files` false nothing is read or written. Used by benchmarks.
    pub fn open_with(cfg: &Arc<Config>, seed: u32, run_dir: &Path, files: bool) -> Res<Result<SeedJob, Progress>> {
        let dir = seed_dir(run_dir, seed);
        if !files {
            let run = Run::new(cfg.clone(), seed);
            let progress = Progress { seed, generations: cfg.generations, ..Default::default() };
            return Ok(Ok(SeedJob { run, dir, journals: None, compact: None, pred_compact: None, progress, started: Instant::now(), steps: 0, lineage: Vec::new(), digests: Vec::new(), replay: false, snapshot: Vec::new(), structure: (0.0, 0.0) }));
        }
        if let Ok(text) = fs::read_to_string(dir.join("progress.json")) {
            if let Ok(p) = serde_json::from_str::<Progress>(&text) {
                if p.complete {
                    return Ok(Err(p));
                }
            }
        }
        for sub in ["checkpoints", "replays"] {
            fs::create_dir_all(dir.join(sub)).or_else(|e| err(dir.display(), e))?;
        }
        let mut run = Run::new(cfg.clone(), seed);
        let (mut compact_bytes, mut pred_compact_bytes) = (0, 0);
        let journals = match store::list_checkpoints(&dir).last() {
            Some(path) => {
                let c = store::read_checkpoint(path, &run.hash, seed)?;
                compact_bytes = c.compact_bytes;
                pred_compact_bytes = c.pred_compact_bytes;
                let j = Journals::open(&dir, store::gen_fields(&cfg), c.gen_rows, c.lineage_rows)?;
                run.restore(c.gen, c.genomes, c.parents, c.roots, c.good_early, c.good_late);
                if !c.eco.is_empty() {
                    run.restore_eco(&c.eco)?;
                }
                j
            }
            None => Journals::open(&dir, store::gen_fields(&cfg), 0, 0)?,
        };
        let progress = Progress { seed, generation: run.gen, generations: cfg.generations, ..Default::default() };
        let lineage = Vec::with_capacity(run.n);
        let compact = if cfg.log.compact_lineage { Some(store::Compact::open(&dir, cfg, &run.hash, seed, compact_bytes)?) } else { None };
        let pred_compact = if cfg.predators.living.is_some() { Some(store::Compact::open_at(store::pred_compact_path(&dir), store::CompactHead::of_predators(cfg), &run.hash, seed, pred_compact_bytes)?) } else { None };
        Ok(Ok(SeedJob { run, dir, journals: Some(journals), compact, pred_compact, progress, started: Instant::now(), steps: 0, lineage, digests: Vec::new(), replay: false, snapshot: Vec::new(), structure: (0.0, 0.0) }))
    }

    pub fn finished(&self) -> bool {
        self.run.gen >= self.run.cfg.generations
    }

    /// Place the world and develop the brains of the next generation.
    pub fn begin_gen(&mut self) {
        self.run.begin_generation();
        self.structure = self.run.structure_mean();
        let every = self.run.cfg.log.replay_every;
        self.replay = every > 0 && self.run.gen % every == 0;
        // An ecological epoch does not start from a clean slate, so its
        // replay carries the whole world as it stood at this moment.
        self.snapshot = if self.replay { self.run.eco_blob() } else { Vec::new() };
        self.digests.clear();
    }

    /// Live the generation on the CPU.
    pub fn live(&mut self) {
        let replay = self.replay;
        self.run.run_life(replay.then_some(&mut self.digests));
    }

    /// Everything after a life: probe, logs, replay, breeding, checkpoint.
    pub fn end_gen(&mut self, opt: &Options) -> Res<()> {
        let cfg = self.run.cfg.clone();
        let run = &mut self.run;
        self.steps += run.n as u64 * cfg.lifetime_ticks as u64;
        let probe = run.run_probe();
        let battery = run.run_battery();
        let row = run.stats(self.structure, probe, battery);
        self.lineage.clear();
        if run.eco.is_some() {
            self.lineage = run.eco_rows(run.gen + 1 == cfg.generations);
            if !cfg.log.lineage {
                self.lineage.clear();
            }
        } else if cfg.log.lineage && self.journals.is_some() {
            run.lineage(&mut self.lineage);
        }
        if let Some(compact) = self.compact.as_mut() {
            if run.eco.is_some() {
                compact.add_events(&run.eco_events())?;
            } else if run.gen > 0 {
                compact.add_parents(&run.parents)?;
            }
        }
        if let Some(compact) = self.pred_compact.as_mut() {
            compact.add_events(&run.pred_events())?;
        }
        if let Some(journals) = self.journals.as_mut() {
            journals.add(&row, &self.lineage)?;
            if self.replay {
                store::write_replay(&self.dir, run, &self.digests, &self.snapshot)?;
            }
        }
        if run.eco.is_some() {
            run.end_epoch();
        } else {
            run.rank_by_energy();
            run.breed();
        }
        let done = run.gen == cfg.generations;
        if let Some(journals) = self.journals.as_mut() {
            if done || run.gen % cfg.log.checkpoint_every.max(1) == 0 {
                store::write_checkpoint(&self.dir, run, journals.gens.rows, journals.lineage.rows, self.compact.as_ref().map(|c| c.bytes), self.pred_compact.as_ref().map(|c| c.bytes))?;
                write_logs(&self.dir, run, journals)?;
            }
        }
        let files = self.journals.is_some();
        let elapsed = self.started.elapsed().as_secs_f64();
        self.progress = Progress {
            seed: run.seed,
            generation: run.gen,
            generations: cfg.generations,
            complete: done,
            foraging: row.foraging,
            survivors: row.survivors,
            // The probe does not run every generation. Keep the last score.
            learning_index_mean: (!row.learning_index_mean.is_nan()).then_some(row.learning_index_mean).or(self.progress.learning_index_mean),
            elapsed_s: elapsed,
            creature_steps_per_s: self.steps as f64 / elapsed.max(1e-9),
        };
        if files {
            write_json(&self.dir.join("progress.json"), &self.progress)?;
        }
        if let Some(f) = &opt.on_progress {
            f(&self.progress);
        }
        if done {
            if let Some(j) = self.journals.take() {
                j.remove();
            }
        }
        Ok(())
    }
}

fn should_stop(opt: &Options, gen: u32) -> bool {
    opt.stop_at == Some(gen) || opt.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed))
}

/// Run one seed to the end on the CPU, or carry on from its latest checkpoint.
pub fn run_seed(cfg: &Arc<Config>, seed: u32, run_dir: &Path, opt: &Options) -> Res<Progress> {
    let mut job = match SeedJob::open(cfg, seed, run_dir)? {
        Ok(j) => j,
        Err(done) => return Ok(done),
    };
    while !job.finished() && !should_stop(opt, job.run.gen) {
        job.begin_gen();
        job.live();
        job.end_gen(opt)?;
    }
    Ok(job.progress)
}

/// One (config, seed) to run.
#[derive(Clone)]
pub struct JobSpec {
    pub cfg: Arc<Config>,
    pub seed: u32,
    pub run_dir: PathBuf,
}

/// Make the folder of a run and record the seeds it will hold.
pub fn prepare_run(cfg: &Config, out: &Path, seeds: &[u32]) -> Res<PathBuf> {
    cfg.validate()?;
    let dir = run_dir(out, cfg);
    fs::create_dir_all(&dir).or_else(|e| err(dir.display(), e))?;
    // A seeded run: check the genomes fit this brain, and keep a copy with
    // the run so it can always be traced back to what it started from.
    if !cfg.genome.init_from.is_empty() {
        let from = Path::new(&cfg.genome.init_from);
        let (g, _) = store::read_genomes(from)?;
        let want = crate::brain::build(cfg, &crate::body::Body::new(cfg).layout).layout().genome_len;
        if g != want {
            return Err(format!("{}: genomes have {g} genes, but this config's brain needs {want}", from.display()));
        }
        let keep = dir.join("init-genomes.bin");
        if !keep.exists() {
            fs::copy(from, &keep).or_else(|e| err(keep.display(), e))?;
        }
    }
    let manifest_path = dir.join("manifest.json");
    let mut all: Vec<u32> = match fs::read_to_string(&manifest_path) {
        Ok(t) => serde_json::from_str::<Manifest>(&t).or_else(|e| err(manifest_path.display(), e))?.seeds,
        Err(_) => Vec::new(),
    };
    all.extend_from_slice(seeds);
    all.sort_unstable();
    all.dedup();
    let manifest = Manifest { name: cfg.name.clone(), config_hash: cfg.hash().hex(), engine_version: crate::config::version(), seeds: all, generations: cfg.generations };
    write_json(&manifest_path, &manifest)?;
    store::write_atomic(&dir.join("config.yaml"), cfg.to_yaml().as_bytes())?;
    Ok(dir)
}

/// Run any mix of jobs. CPU jobs are spread over threads, one seed each.
/// GPU jobs are grouped into fleets of worlds that step together.
pub fn run_jobs(jobs: &[JobSpec], opt: &Options) -> Res<Vec<Progress>> {
    let (gpu, cpu): (Vec<usize>, Vec<usize>) = (0..jobs.len()).partition(|&i| jobs[i].cfg.brain.backend == "gpu");
    let mut out: Vec<Option<Progress>> = vec![None; jobs.len()];
    let done = parallel(cpu.len(), opt.threads, |k| {
        let j = &jobs[cpu[k]];
        run_seed(&j.cfg, j.seed, &j.run_dir, opt)
    });
    for (k, r) in done.into_iter().enumerate() {
        out[cpu[k]] = Some(r?);
    }
    if !gpu.is_empty() {
        let specs: Vec<JobSpec> = gpu.iter().map(|&i| jobs[i].clone()).collect();
        for (k, p) in crate::fleet::run_fleets(&specs, opt)?.into_iter().enumerate() {
            out[gpu[k]] = Some(p);
        }
    }
    Ok(out.into_iter().map(|p| p.unwrap()).collect())
}

/// Run the given seeds of a config under `out`. Safe to call again on the
/// same folder: finished seeds are skipped and unfinished ones resume.
pub fn run_all(cfg: Config, out: &Path, seeds: &[u32], opt: &Options) -> Res<(PathBuf, Vec<Progress>)> {
    let dir = prepare_run(&cfg, out, seeds)?;
    let cfg = Arc::new(cfg);
    let jobs: Vec<JobSpec> = seeds.iter().map(|&seed| JobSpec { cfg: cfg.clone(), seed, run_dir: dir.clone() }).collect();
    Ok((dir, run_jobs(&jobs, opt)?))
}

pub fn load_run(dir: &Path) -> Res<(Config, Manifest)> {
    let cfg = Config::load(&dir.join("config.yaml"))?;
    let mp = dir.join("manifest.json");
    let manifest: Manifest = serde_json::from_str(&fs::read_to_string(&mp).or_else(|e| err(mp.display(), e))?).or_else(|e| err(mp.display(), e))?;
    if cfg.hash().hex() != manifest.config_hash {
        return err(dir.display(), "config.yaml no longer matches the hash in manifest.json");
    }
    if !crate::config::reads(&manifest.engine_version) {
        return err(dir.display(), format!("run was made by '{}', this is '{ENGINE_VERSION}'", manifest.engine_version));
    }
    Ok((cfg, manifest))
}

/// The name of the background job that works on `path`: a run folder, or
/// the `NAME.sweep.json` of a sweep. It ends in a tag of the whole path, so
/// two runs of the same name in different folders have two jobs, and one is
/// never stopped or taken for the other. `kind` sets other work on the same
/// path apart, and is empty for the run itself. The path need not exist yet.
pub fn job_name(kind: &str, path: &Path) -> String {
    // The same path however it was reached: links are followed as far as
    // there is something there.
    let full = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let there = full.ancestors().find_map(|a| Some((fs::canonicalize(a).ok()?, full.strip_prefix(a).ok()?)));
    let full = there.map_or(full.clone(), |(a, rest)| if rest.as_os_str().is_empty() { a } else { a.join(rest) });
    let name = full.file_name().unwrap_or_default().to_string_lossy().replace(".sweep.json", "");
    // systemd takes unit names of up to 255 characters.
    let plain: String = format!("{kind}{}{name}", if kind.is_empty() { "" } else { "-" }).chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' }).take(200).collect();
    // FNV-1a, 32 bits.
    let tag = full.as_os_str().as_encoded_bytes().iter().fold(0x811c_9dc5u32, |h, &b| (h ^ b as u32).wrapping_mul(0x0100_0193));
    format!("em-run-{plain}-{tag:08x}")
}

/// Open a run folder that is to be carried on. A run is written under the
/// name its config gives, so a folder with another name, such as a copy, is
/// refused. Going on would write into the folder of that name beside it and
/// leave this one as it is. Returns the folder the run is in as well.
pub fn resumable(dir: &Path) -> Res<(Config, Manifest, PathBuf)> {
    let (cfg, manifest) = load_run(dir)?;
    // `.` and `..` have no name of their own, so they are looked up.
    let dir = if dir.file_name().is_some() { dir.to_path_buf() } else { fs::canonicalize(dir).or_else(|e| err(dir.display(), e))? };
    let out = dir.parent().unwrap_or(Path::new(".")).to_path_buf();
    let want = run_dir(&out, &cfg);
    if dir.file_name() != want.file_name() {
        let name = want.file_name().unwrap_or_default().to_string_lossy().to_string();
        return err(dir.display(), format!("this run's config belongs in a folder named {name}, and a run carries on only under that name. Give the folder that name, in another place if the name is taken here"));
    }
    Ok((cfg, manifest, out))
}

/// Carry on every unfinished seed of an existing run folder.
pub fn resume(dir: &Path, opt: &Options) -> Res<Vec<Progress>> {
    let (cfg, manifest, out) = resumable(dir)?;
    Ok(run_all(cfg, &out, &manifest.seeds, opt)?.1)
}

/// What a person calls a run and thinks about it. Kept in `label.json` in
/// the run folder. It is not one of the reproducible outputs, and the
/// folder itself is never renamed, because its name carries the config hash.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Label {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub pinned: bool,
}

pub fn read_label(run_dir: &Path) -> Label {
    fs::read_to_string(run_dir.join("label.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

pub fn write_label(run_dir: &Path, label: &Label) -> Res<()> {
    if !run_dir.join("manifest.json").is_file() {
        return err(run_dir.display(), "not a run folder");
    }
    write_json(&run_dir.join("label.json"), label)
}

/// A population at one of its checkpoints, about to live that generation as
/// the run did: its genomes, its predators and, in an ecological run, the
/// whole world as it stood. Without a generation it is the latest. Returns
/// the checkpoint's file as well.
pub fn at_checkpoint(dir: &Path, seed: u32, generation: Option<u32>) -> Res<(Run, PathBuf)> {
    let (cfg, _) = load_run(dir)?;
    let mut all = store::list_checkpoints(&seed_dir(dir, seed));
    let path = match generation {
        None => all.pop().ok_or(format!("seed {seed}: no checkpoint yet"))?,
        Some(g) => all.iter().find(|p| store::checkpoint_gen(p) == Some(g)).cloned().ok_or_else(|| {
            let have: Vec<String> = all.iter().filter_map(|p| store::checkpoint_gen(p)).map(|g| g.to_string()).collect();
            format!("seed {seed}: no checkpoint at generation {g} (there are {})", if have.is_empty() { "none".into() } else { have.join(", ") })
        })?,
    };
    let mut run = Run::new(Arc::new(cfg), seed);
    let c = store::read_checkpoint(&path, &run.hash, seed)?;
    if generation.is_some_and(|g| g != c.gen) {
        return err(path.display(), format!("holds generation {}, not {}", c.gen, generation.unwrap_or(0)));
    }
    run.restore(c.gen, c.genomes, c.parents, c.roots, c.good_early, c.good_late);
    // Behind a barrier, each creature starts its life on its parent's side.
    run.restore_sides(&c.eco)?;
    if !c.eco.is_empty() {
        run.restore_eco(&c.eco)?;
    }
    Ok((run, path))
}

/// What a life is held against when it is lived again: survivors, good and
/// bad bites a creature, and foraging.
pub type Life = [f64; 4];

/// The life a run has just lived, to its end.
pub fn life_of(run: &Run) -> Life {
    let s = run.stats((0.0, 0.0), None, None);
    [s.survivors as f64, s.mean_good_bites, s.mean_bad_bites, s.foraging]
}

/// The same from the run's own log of a generation. None if the log does
/// not go that far, as with the generation after the last.
pub fn logged_life(dir: &Path, seed: u32, generation: u32) -> Res<Option<Life>> {
    let c = store::read_cols(&seed_dir(dir, seed).join("generations.parquet"), &["survivors", "mean_good_bites", "mean_bad_bites", "foraging"])?;
    let g = generation as usize;
    Ok((c[0].len() > g).then(|| [c[0][g], c[1][g], c[2][g], c[3][g]]))
}

/// Whether two lives are the same to the last bit.
pub fn same_life(a: &Life, b: &Life) -> bool {
    a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// A population counts as a learner when the learning index its run logged
/// is above this, and as learning the wrong way round below minus this.
pub const LEARNER_INDEX: f64 = 0.1;

/// The home test's two lines for choosing by cue. A population chooses by
/// cue when its worst approach share is above the line. The stricter line
/// is the headline, and the old one is still reported beside it. They live here so the command line and the app use one
/// definition. How each was set is told in crates/cli/src/learners.rs.
pub const HOME_CUE_SHARE: f64 = 0.5;
pub const HOME_CUE_SHARE_STRICT: f64 = 0.6;

/// What one seed logged about itself, read from `generations.parquet`: its
/// learning index as the mean of its own probe over the last tenth of the
/// generations that were probed, and its mean foraging over the last five
/// generations. None if nothing was probed yet.
pub fn run_index(run_dir: &Path, seed: u32) -> Option<(f64, f64)> {
    let data = store::read_cols(&seed_dir(run_dir, seed).join("generations.parquet"), &["learning_index_mean", "foraging"]).ok()?;
    index_of(&data[0], &data[1])
}

/// The same from the two columns themselves, one value for each generation.
pub fn index_of(learning: &[f64], forage: &[f64]) -> Option<(f64, f64)> {
    let probed: Vec<f64> = learning.iter().copied().filter(|x| !x.is_nan()).collect();
    if probed.is_empty() || forage.is_empty() {
        return None;
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let tenth = (probed.len() / 10).max(1);
    let k = 5.min(forage.len());
    Some((mean(&probed[probed.len() - tenth..]), mean(&forage[forage.len() - k..])))
}

/// Has this run written progress in the last few seconds?
pub fn looks_active(run_dir: &Path) -> bool {
    let Ok(dir) = fs::read_dir(run_dir) else { return false };
    dir.flatten().any(|e| {
        let p = e.path().join("progress.json");
        // A seed that is complete is not at work, however fresh its file.
        let complete = fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str::<Progress>(&t).ok()).is_some_and(|p| p.complete);
        !complete && fs::metadata(&p).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|d| d.as_secs() < 12)
    })
}

pub fn trash_dir(runs: &Path) -> PathBuf {
    runs.join(".trash")
}

/// Move a run to the trash folder beside it. Nothing is deleted, so this
/// can be undone with `restore`.
pub fn trash(run_dir: &Path) -> Res<PathBuf> {
    if !run_dir.join("manifest.json").is_file() {
        return err(run_dir.display(), "not a run folder");
    }
    if looks_active(run_dir) {
        return err(run_dir.display(), "this run is at work. Stop it first");
    }
    let runs = run_dir.parent().ok_or("run folder has no parent")?;
    let bin = trash_dir(runs);
    fs::create_dir_all(&bin).or_else(|e| err(bin.display(), e))?;
    let to = bin.join(run_dir.file_name().ok_or("run folder has no name")?);
    if to.exists() {
        return err(to.display(), "a run of this name is already in the trash");
    }
    fs::rename(run_dir, &to).or_else(|e| err(run_dir.display(), e))?;
    Ok(to)
}

/// The run folders of a sweep's cells, beside its `NAME.sweep.json`. The
/// folder names carry the config hash, so a project that was moved still
/// finds them.
pub fn sweep_cell_names(sweep_json: &Path) -> Res<Vec<String>> {
    let text = fs::read_to_string(sweep_json).or_else(|e| err(sweep_json.display(), e))?;
    let sweep: crate::sweep::Sweep = serde_json::from_str(&text).or_else(|e| err(sweep_json.display(), e))?;
    Ok(sweep.cells.iter().filter_map(|c| Path::new(&c.run_dir).file_name().map(|n| n.to_string_lossy().to_string())).collect())
}

/// Move every cell of a sweep to the trash. If any cell is at work nothing
/// is moved. Cells that are not on disk are passed over. Returns where each
/// one went.
pub fn trash_sweep(sweep_json: &Path) -> Res<Vec<PathBuf>> {
    let runs = sweep_json.parent().ok_or("sweep file has no parent")?;
    let dirs: Vec<PathBuf> = sweep_cell_names(sweep_json)?.iter().map(|n| runs.join(n)).filter(|d| d.join("manifest.json").is_file()).collect();
    if let Some(busy) = dirs.iter().find(|d| looks_active(d)) {
        return err(busy.display(), "this cell is at work. Stop the sweep first");
    }
    if let Some(taken) = dirs.iter().find(|d| d.file_name().is_some_and(|n| trash_dir(runs).join(n).exists())) {
        return err(taken.display(), "a run of this name is already in the trash");
    }
    dirs.iter().map(|d| trash(d)).collect()
}

/// Put back every cell of a sweep that is in the trash.
pub fn restore_sweep(sweep_json: &Path) -> Res<Vec<PathBuf>> {
    let runs = sweep_json.parent().ok_or("sweep file has no parent")?;
    let names: Vec<String> = sweep_cell_names(sweep_json)?.into_iter().filter(|n| trash_dir(runs).join(n).join("manifest.json").is_file()).collect();
    if let Some(taken) = names.iter().find(|n| runs.join(n).exists()) {
        return err(runs.join(taken).display(), "a run of this name already exists");
    }
    names.iter().map(|n| restore(runs, n)).collect()
}

/// Runs in the trash, by folder name.
pub fn list_trash(runs: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(trash_dir(runs)).map(|d| d.flatten().filter(|e| e.path().join("manifest.json").is_file()).map(|e| e.file_name().to_string_lossy().to_string()).collect()).unwrap_or_default();
    v.sort();
    v
}

/// Put a trashed run back.
pub fn restore(runs: &Path, name: &str) -> Res<PathBuf> {
    let from = trash_dir(runs).join(name);
    let to = runs.join(name);
    if !from.join("manifest.json").is_file() {
        return err(from.display(), "no such run in the trash");
    }
    if to.exists() {
        return err(to.display(), "a run of this name already exists");
    }
    fs::rename(&from, &to).or_else(|e| err(from.display(), e))?;
    Ok(to)
}

/// Delete everything in the trash for good. Returns how many runs went.
pub fn empty_trash(runs: &Path) -> Res<usize> {
    let names = list_trash(runs);
    for n in &names {
        let p = trash_dir(runs).join(n);
        fs::remove_dir_all(&p).or_else(|e| err(p.display(), e))?;
    }
    Ok(names.len())
}

#[derive(Clone, Debug, Serialize)]
pub struct Status {
    pub label: Label,
    pub run_dir: String,
    pub name: String,
    pub config_hash: String,
    pub engine_version: String,
    pub generations: u32,
    pub seeds_total: usize,
    pub seeds_complete: usize,
    pub seeds_started: usize,
    pub seeds: Vec<Progress>,
}

pub fn status(dir: &Path) -> Res<Status> {
    let (_, m) = load_run(dir)?;
    let mut seeds = Vec::new();
    for &s in &m.seeds {
        if let Ok(t) = fs::read_to_string(seed_dir(dir, s).join("progress.json")) {
            if let Ok(p) = serde_json::from_str::<Progress>(&t) {
                seeds.push(p);
            }
        }
    }
    Ok(Status {
        label: read_label(dir),
        run_dir: dir.display().to_string(),
        name: m.name,
        config_hash: m.config_hash,
        engine_version: m.engine_version,
        generations: m.generations,
        seeds_total: m.seeds.len(),
        seeds_complete: seeds.iter().filter(|p| p.complete).count(),
        seeds_started: seeds.len(),
        seeds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two runs of one name in different folders have different jobs, and
    /// one run has one job however its folder is written and before and
    /// after it is there.
    #[test]
    fn a_job_belongs_to_one_folder() {
        let at = std::env::temp_dir().join(format!("em-job-name-{}", std::process::id()));
        fs::create_dir_all(at.join("study-a")).unwrap();
        fs::create_dir_all(at.join("study-b")).unwrap();
        let name = "x-0123456789ab";
        let (a, b) = (at.join("study-a").join(name), at.join("study-b").join(name));
        let before = job_name("", &a);
        assert!(before.starts_with("em-run-x-0123456789ab-") && before != job_name("", &b));
        fs::create_dir_all(&a).unwrap();
        assert_eq!(before, job_name("", &a), "the name changed when the folder came");
        assert_eq!(before, job_name("", &at.join("study-b/../study-a").join(name)));
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(at.join("study-a"), at.join("link")).unwrap();
            assert_eq!(before, job_name("", &at.join("link").join(name)));
        }
        // A sweep and the work on it have their own names, all fit for systemd.
        let sweep = at.join("study-a/grid.sweep.json");
        assert!(job_name("sweep", &sweep).starts_with("em-run-sweep-grid-") && job_name("sweep", &sweep) != job_name("relive", &sweep));
        assert!(job_name("", &at.join("é_ ".repeat(200))).chars().all(|c| c.is_ascii_alphanumeric() || c == '-'));
        assert!(job_name("", &at.join("n".repeat(250))).len() < 230);
        let _ = fs::remove_dir_all(at);
    }
}
