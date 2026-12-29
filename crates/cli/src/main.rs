//! `em`: drive the engine from a terminal or from another program.
//! Every command takes --json and then prints exactly one JSON document on
//! stdout. Progress goes to stderr.

use em_engine::config::{Config, ARCHITECTURES, ENGINE_VERSION};
use em_engine::runner::{self, Options, Progress};
use em_engine::{bench, probe, store, Run};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub mod converge;
pub mod figures;
pub mod learners;
mod mcp;
pub mod niches;
pub mod openness;
pub mod record;
pub mod selfcheck;

const DEFAULT_CONFIG: &str = include_str!("../../../configs/learning-grid-v1.yaml");

const HELP: &str = "\
em: the Evolving Minds engine

Running
  em run <config.yaml> [--seeds N | --seeds A..B | --seed K] [--out runs]
                       [--threads N] [--stop-at GEN] [--backend cpu|gpu]
                       run an experiment, with one folder per run and one per seed inside it
  em sweep <sweep.yaml> [--seeds N] [--out runs] [--threads N] [--backend cpu|gpu]
                       [--dry-run]     run a whole grid of configs. --dry-run lists the cells only
  em resume <run-dir>  [--threads N]   carry on an unfinished run from its last checkpoint
  em status <run-dir>  progress of each seed
  em config <config.yaml>              check a config and print its frozen form and hash

Reading a run back
  em report <run-dir>  summary read back from generations.parquet
  em report <runs/NAME.sweep.json>     one row per cell of a sweep
  em series <run-dir> [--col NAME] [--last N]
                       one logged measure per generation, for every seed. --last N adds each
                       seed's mean over its last N generations and the mean of those
  em record <run-dir> [--seed K] [--checkpoint GEN] [--lesion plasticity|GROUP] [--weights-every N] [--out DIR]
                       live one generation again and write every creature's senses, brain
                       activity, actions and weights, tick by tick, as NumPy files
  em figures <figures.yaml>            draw every figure and table the file lists from the saved logs,
                       as SVG with a CSV of the numbers drawn (kinds: grid, curves, table)

Probes
  em probe calibrate <config.yaml> [--agents N] [--out FILE]
                       check every probe against agents whose scores are known
  em probe train <config.yaml> [--arch NAME] [--generations G] [--seed K] [--out FILE]
                       [--probe learning|memory|reversal|detour|homing|detour2|homing2|side]   which probe is the fitness
                       [--probe A,B,...] [--combine min|mean|rank]   several probes at once. A creature is
                         selected on the smallest of its scores (min, the default), their mean, or the
                         smallest of its ranks in the generation
                       [--fitness learned-then-reversed|index]   with --probe reversal: the smaller of the reversal
                       index and the score before the swap (the default), or the index alone (the older rule)
                       [--save GENOMES]   keep the trained population, to seed runs with
  em probe score <run-dir> [--seed K] [--checkpoint GEN]   the learning probe on a checkpoint, the latest
                       if none is named. --checkpoint 0 is the population the run started from
  em probe score <run-dir> [--seed K] --probe memory,side [--checkpoint GEN]   probes of the battery on every
                       creature of a checkpoint, whether or not the run listed them
                       calibrate, train and score --probe take --lived: memory, reversal, detour,
                       homing, detour2 and homing2 start each trial from a brain that has lived a
                       short life, not from a newborn. In a run it is probe.lived: true
                       they take --varied-age N: every battery probe starts each trial at an age
                       drawn afresh between 0, a newborn, and N ticks. In a run it is probe.varied_age: N
                       in a list for train a probe can have a start of its own: memory,memory@lived,
                       detour2@varied. The starts are @newborn, @lived and @varied
  em probe score <run-dir> --probe LIST --age N   every trial from a brain exactly N ticks old
  em probe score <run-dir> --probe LIST --plasticity-off life|trials   a lesion reading. life: learning rates
                       are zero in the life before the trials and as born in them. trials: zero in the trials
                       only. A brain with no learning rates scores the same with it
  em probe score <config.yaml> --genomes FILE --probe LIST [--arch NAME]   the same probes on a population
                       kept by em probe train --save, with --lived, --varied-age or --age as above
  em probe lesion <run-dir> [--seed K] [--out FILE]   switch off each part of the brain and probe again
                       these four take --probe-version 1|2. 1 is learning-v1, where food is
                       delivered to a creature held still. 2 is learning-v2, where the creature
                       finds and bites the food itself. score and lesion default to 2. calibrate
                       and train use the config's probe.version, which is 2 when a new config
                       leaves it out
  em probe home <run-dir> [--seed K] [--bites N] [--checkpoint GEN] [--cue-reliability R] [--switch] [--parts] [--out FILE]
                       one more life at home, intact and with plasticity off. --checkpoint takes an
                       earlier population than the latest. --cue-reliability gives a life where
                       only that share of food pays what its cue says, with the same food and stream.
                       --switch adds lives where the good food changes after the early part, and a
                       verdict for the run's own world, which mixes both kinds by its reliability.
                       --parts adds lives with each group of units inside the brain silenced

Populations, seeds and sweeps
  em learners <run-dir | runs/NAME.sweep.json> [--home] [--score 1,2] [--threshold 0.1] [--threads N] [--out FILE]
                       [--at GEN,GEN,... | --at all] [--cue-reliability R] [--switch]
                       count learners in a run or in every cell of a sweep, from the learning index
                       the run logged. --home adds the home test of each final population, and
                       --score probes each final population with the given probe versions. --at
                       tests those checkpoints instead and reports how each seed's verdict moves.
                       --cue-reliability gives every home life cues that can lie. --switch adds the
                       lives with a switch and the verdict for each run's own world
  em openness <run-dir | runs/NAME.sweep.json> [--seed K | --seeds N | --seeds A..B] [--window W] [--relive]
                       [--threads N] [--out FILE]
                       open-endedness measures read back from what a run saved: the lineages that
                       last W steps and how evenly they share the future, how far back the common
                       ancestor is, change and novelty between checkpoints, and the share of the
                       brain in use. W defaults to a tenth of the run. The lineage is read from
                       lineage.parquet, or from lineage.compact where a run kept that instead
                       (log.compact_lineage). --relive lives a seed again to rebuild a lineage the
                       run did not keep at all. An ecological run that is not finished is read as it
                       stood at its latest checkpoint. A sweep gives one row per seed and the means
                       of each cell, for the chosen seeds of every cell
  em relive <run-dir | runs/NAME.sweep.json> [--seed K | --seeds N | --seeds A..B] [--threads N] [--out FILE]
                       live seeds that kept no lineage again, once, and store who descends from whom
                       as lineage.relived in each seed's folder, after holding the second life to every
                       saved checkpoint. em openness then reads it with no reliving. Nothing the run
                       wrote is changed. Seeds that already have a lineage are passed over, so the
                       command can be stopped and started again
  em converge <run-dir | runs/NAME.sweep.json> [--checkpoint GEN] [--only SETTING=V|V;...] [--from FILE]
                       [--against FILE] [--shuffles N] [--summary] [--threads N] [--out FILE]
                       the seeds of a cell as replays of one world: how alike their final populations
                       are in what they do (the home test), in which parts of the brain they need (the
                       same lives and the learning probe with each part switched off) and in how they
                       are wired at birth (the product of the born weights along each path from the
                       senses to the actions, which does not depend on the order of hidden units).
                       --from compares the populations of a saved reply again without measuring, and
                       --only keeps the cells with those settings, for example world.fixity=0.75|0.5.
                       --summary leaves the wiring maps of each population out of the reply.
                       --against lays each population beside the same seed in another saved reply,
                       such as one measured at an earlier checkpoint, to see how far a line moves
  em niches <run-dir> [--seed K] [--checkpoint GEN] [--lives N] [--lines W] [--threads N] [--out FILE]
                       in which worlds each living creature of a checkpoint can make a living: test
                       lives with each food type good and no births, then the share of creatures that
                       live on one cue only, on several, or on none. --lines W traces every creature
                       of an ecological run to its ancestor W epochs back and sets those lines of
                       descent beside the kinds: does each line have a way of its own
  --predators          for em probe home, em probe score, em learners and em converge: keep the run's
                       predators in the test lives and in the probe's arena, as they were at the
                       checkpoint. Without it predators that are bred meet the prey with the random
                       genomes of generation 0, and the probe's arena has no predators at all
  --verdict old        for em probe home, em learners --home, em converge and em figures: lead with the
                       old verdict on choosing by cue, a share of approaches above 0.5, as earlier
                       versions did. The default leads with the stricter verdict, a share above 0.6.
                       Both are in every reply under the names they always had

Statistics
  em fisher A/N B/M    two-sided Fisher exact test of two counts, for example 25/80 33/80
  em rank X1,X2,... Y1,Y2,...   Spearman rank correlation of two lists (ties share ranks)
                       with a two-sided permutation p value, for example cell scores of two brains

Keeping runs tidy
  em label <run-dir> [--name TEXT] [--note TEXT] [--pin true|false]   name, annotate or pin a run
  em trash <run-dir>   move a run to runs/.trash (undo with: em restore NAME)
  em trash runs/NAME.sweep.json       move every cell of a sweep to the trash
  em trash --list | --empty yes       see the trash, or delete what is in it for good
  em restore <name>    put a trashed run back (or runs/NAME.sweep.json for all its cells)

Checks and speed
  em selfcheck [--against FILE] [--out FILE] [--as sim-N]
                       run a fixed set of small runs and hash every file they write. With
                       --against, fail unless every file equals the reference (exit code 1).
                       --as sim-2 stamps the files as that older simulation number and checks the
                       cases of its reference, to show that old runs are still reproduced
  em bench [config.yaml] [--worlds 1,64,1024] [--ticks T] [--threads N]
                       [--arch NAME,... | --arch all] [--backend cpu|gpu] [--out FILE]
                       creature-steps per second, with where the time goes
  em gpu               which graphics card the gpu backend would use
  em gpu --bench [config.yaml] [--arch NAME,...] [--creatures 4096,32768] [--steps N] [--out FILE]
                       time the brain step alone on the graphics card
  em mcp               serve these commands to AI agents as MCP tools (stdin/stdout)

Every command accepts --json (one JSON document on stdout) and --quiet.
An option a command does not have is refused, and nothing is run.
  em --version         the version of the program and of the simulation
";

struct Args {
    pos: Vec<String>,
    opt: HashMap<String, String>,
    /// An option that is followed by a value and was given none.
    bare: Option<String>,
}

/// Options that stand alone. Every other option is followed by a value.
const FLAGS: [&str; 14] = ["json", "quiet", "help", "version", "dry-run", "list", "bench", "home", "switch", "relive", "parts", "summary", "predators", "lived"];

/// Options every command takes.
const EVERY: &str = "json quiet help version";

/// The options of each command, beside those every command takes. A study
/// script may have to run again years later, so an option is never taken
/// off a list.
const OPTIONS: [(&str, &str); 28] = [
    ("run", "seeds seed out threads stop-at backend"),
    ("sweep", "seeds out threads stop-at backend dry-run"),
    ("resume", "threads stop-at"),
    ("status", ""),
    ("config", ""),
    ("report", "out"),
    ("series", "col last"),
    ("record", "seed checkpoint lesion weights-every out"),
    ("figures", "verdict"),
    ("probe calibrate", "agents out probe-version lived varied-age"),
    ("probe train", "arch generations seed out probe combine fitness save probe-version lived varied-age"),
    ("probe score", "seed checkpoint probe probe-version arch genomes lived varied-age age plasticity-off predators v1-bad v1-delay rounds"),
    ("probe lesion", "seed out probe-version v1-bad v1-delay rounds"),
    ("probe home", "seed bites checkpoint cue-reliability switch parts out verdict predators"),
    ("learners", "home score threshold threads out at cue-reliability switch verdict predators"),
    ("openness", "seed seeds window relive threads out"),
    ("relive", "seed seeds threads out"),
    ("converge", "checkpoint only from against shuffles summary threads out verdict predators"),
    ("niches", "seed checkpoint lives lines threads out"),
    ("fisher", ""),
    ("rank", ""),
    ("label", "name note pin"),
    ("trash", "list empty out"),
    ("restore", "out"),
    ("selfcheck", "against out as"),
    ("bench", "worlds ticks threads arch backend out"),
    ("gpu", "bench arch creatures steps out"),
    ("mcp", ""),
];

impl Args {
    fn parse(args: impl Iterator<Item = String>) -> Args {
        let (mut pos, mut opt, mut bare) = (Vec::new(), HashMap::new(), None);
        let mut it = args.peekable();
        while let Some(a) = it.next() {
            let Some(name) = a.strip_prefix("--") else {
                pos.push(a);
                continue;
            };
            let value = if FLAGS.contains(&name) {
                "true".to_string()
            } else {
                // Another option in the place of the value means it was left
                // out. A name or a note is free text and may begin as it likes.
                match it.next_if(|v| !v.starts_with("--") || matches!(name, "name" | "note")) {
                    Some(v) => v,
                    None => {
                        bare.get_or_insert(name.to_string());
                        String::new()
                    }
                }
            };
            opt.insert(name.to_string(), value);
        }
        Args { pos, opt, bare }
    }
    /// What is wrong with the options, if anything. A mistyped option must
    /// be said before any work starts, because leaving it out can mean
    /// running something else.
    fn mistake(&self) -> Option<String> {
        let word = |i: usize| self.pos.get(i).map(String::as_str).unwrap_or("");
        let cmd = if word(0) == "probe" { format!("probe {}", word(1)) } else { word(0).to_string() };
        // A command that does not exist is said by `command`.
        let own = OPTIONS.iter().find(|o| o.0 == cmd)?.1;
        let mut unknown: Vec<String> = self.opt.keys().filter(|k| !own.split(' ').chain(EVERY.split(' ')).any(|o| o == *k)).map(|k| format!("--{k}")).collect();
        // One dash in place of two. A number below zero is not an option.
        unknown.extend(self.pos.iter().filter(|p| p.starts_with('-') && p.chars().nth(1).is_some_and(|c| c.is_ascii_alphabetic())).cloned());
        unknown.sort();
        if let Some(u) = unknown.first() {
            let takes: Vec<String> = own.split(' ').chain(EVERY.split(' ')).filter(|o| !o.is_empty()).map(|o| format!("--{o}")).collect();
            return Some(format!("em {cmd} has no option '{u}'. It takes {}. See em --help", takes.join(", ")));
        }
        self.bare.as_ref().map(|b| format!("--{b} wants a value. See em --help"))
    }
    fn has(&self, k: &str) -> bool {
        self.opt.contains_key(k)
    }
    fn get<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T, String> {
        match self.opt.get(k) {
            Some(v) => v.parse().map_err(|_| format!("--{k}: cannot read '{v}'")),
            None => Ok(default),
        }
    }
    fn path(&self, i: usize, what: &str) -> Result<PathBuf, String> {
        self.pos.get(i).map(PathBuf::from).ok_or(format!("missing {what}. Try: em --help"))
    }
}

fn seeds(a: &Args, cfg: &Config) -> Result<Vec<u32>, String> {
    if let Some(k) = a.opt.get("seed") {
        return Ok(vec![k.parse().map_err(|_| "--seed: not a number")?]);
    }
    match a.opt.get("seeds") {
        None => Ok((0..cfg.seeds).collect()),
        Some(s) => match s.split_once("..") {
            Some((lo, hi)) => Ok((lo.parse::<u32>().map_err(|_| "--seeds: bad range")?..hi.parse::<u32>().map_err(|_| "--seeds: bad range")?).collect()),
            None => Ok((0..s.parse::<u32>().map_err(|_| "--seeds: not a number")?).collect()),
        },
    }
}

fn options(a: &Args) -> Result<Options, String> {
    let quiet = a.has("quiet");
    Ok(Options {
        stop_at: a.opt.get("stop-at").map(|v| v.parse().map_err(|_| "--stop-at: not a number")).transpose()?,
        threads: a.get("threads", 0)?,
        on_progress: (!quiet).then(|| {
            Arc::new(|p: &Progress| {
                let li = p.learning_index_mean.map(|v| format!("  learning {v:+.3}")).unwrap_or_default();
                eprintln!("seed {:03}  gen {:>4}/{}  foraging {:>8.2}  survivors {:>4}{li}  {:.2e} steps/s", p.seed, p.generation, p.generations, p.foraging, p.survivors, p.creature_steps_per_s);
            }) as Arc<dyn Fn(&Progress) + Send + Sync>
        }),
        cancel: None,
        fleet: Some(em_gpu::factory()),
        no_files: false,
        on_fleet: None,
    })
}

/// The reply of `em run` and `em resume`, and its text. A seed that lived
/// all its generations but whose log cannot be read is not counted as
/// complete, and is named.
fn summary(dir: &Path, seeds: &[Progress]) -> (Value, String) {
    let whole = readable(seeds.iter().map(|p| (dir, p)));
    let done = whole.iter().filter(|&&w| w).count();
    let mut v = json!({ "run_dir": dir.display().to_string(), "seeds": seeds, "seeds_complete": done, "complete": done == seeds.len() });
    let mut text = format!("{done} of {} seeds complete in {}", seeds.len(), dir.display());
    let bad = seeds.iter().zip(&whole).filter(|(p, &w)| p.complete && !w).map(|(p, _)| (None, dir.to_path_buf(), p.seed));
    learners::say_unreadable(&mut v, &mut text, bad);
    if v.get("seeds_unreadable").is_some() {
        text += UNREADABLE_NOTE;
    }
    (v, text)
}

/// What can be done about a finished seed whose log cannot be read.
const UNREADABLE_NOTE: &str = "\nA finished seed is not lived again. To make its log anew, move its folder away and run the same command again.";

/// Which of these seeds, each with its run folder, are complete and have a
/// log that can be read.
fn readable<'a>(seeds: impl Iterator<Item = (&'a Path, &'a Progress)>) -> Vec<bool> {
    let all: Vec<(&Path, &Progress)> = seeds.collect();
    runner::parallel(all.len(), 0, |k| all[k].1.complete && store::log_fault(&runner::seed_dir(all[k].0, all[k].1.seed)).is_none())
}

fn save(a: &Args, v: &Value) -> Result<(), String> {
    if let Some(p) = a.opt.get("out") {
        let p = Path::new(p);
        if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        store::write_atomic(p, serde_json::to_string_pretty(v).unwrap().as_bytes())?;
    }
    Ok(())
}

/// The verdict on choosing by cue to lead with: the stricter one, or the
/// old one with `--verdict old`.
fn lead(a: &Args) -> Result<learners::Lead, String> {
    a.opt.get("verdict").map_or(Ok(learners::Lead::Strict), |v| learners::Lead::parse(v))
}

fn command(a: &Args) -> Result<(Value, String), String> {
    let cmd = a.pos.first().map(String::as_str).unwrap_or("help");
    match cmd {
        "mcp" => {
            mcp::serve();
            std::process::exit(0)
        }
        "gpu" if a.has("bench") => {
            // The brain step alone, with no worlds around it.
            let mut cfg = match a.pos.get(1) {
                Some(p) => Config::load_new(Path::new(p))?,
                None => Config::from_yaml_new(DEFAULT_CONFIG)?,
            };
            let archs: Vec<String> = a.get("arch", em_engine::config::GPU_ARCHITECTURES.join(","))?.split(',').map(String::from).collect();
            let sizes: Vec<usize> = a.get("creatures", "4096,32768".to_string())?.split(',').map(|w| w.parse().map_err(|_| "--creatures: bad list")).collect::<Result<_, _>>()?;
            let steps = a.get("steps", 200)?;
            let mut text = format!("{:<10} {:>9} {:>12} {:>10} {:>10} {:>16} {:>8}\n", "brain", "creatures", "state bytes", "upload ms", "step ms", "steps per second", "GB/s");
            let mut rows = Vec::new();
            for arch in &archs {
                cfg.brain.architecture = arch.clone();
                cfg.validate()?;
                for &n in &sizes {
                    let r = em_gpu::step_bench(&cfg, n, steps)?;
                    // Every byte of state is read once a step. A learning brain also writes its weights back.
                    let gbs = r.creatures as f64 * r.state_bytes as f64 / (r.step_ms * 1e-3) / 1e9;
                    let line = format!("{:<10} {:>9} {:>12} {:>10.3} {:>10.3} {:>16.3e} {:>8.1}\n", r.architecture, r.creatures, r.state_bytes, r.upload_ms_per_step, r.step_ms, r.creature_steps_per_s, gbs);
                    if !a.has("quiet") {
                        eprint!("{line}");
                    }
                    text += &line;
                    rows.push(json!({ "adapter": r.adapter, "architecture": r.architecture, "creatures": r.creatures, "steps": r.steps, "state_bytes": r.state_bytes, "upload_ms_per_step": r.upload_ms_per_step, "step_ms": r.step_ms, "creature_steps_per_s": r.creature_steps_per_s, "state_gb_read_per_s": gbs }));
                }
            }
            let v = json!({ "engine_version": ENGINE_VERSION, "results": rows });
            save(a, &v)?;
            Ok((v, text))
        }
        "gpu" => match em_gpu::adapter_name() {
            Some(name) => Ok((json!({ "available": true, "adapter": name, "architectures": em_engine::config::GPU_ARCHITECTURES }), format!("{name}\nbrains with a GPU step: {}", em_engine::config::GPU_ARCHITECTURES.join(", ")))),
            None => Ok((json!({ "available": false }), "no usable graphics card found".into())),
        },
        "sweep" => {
            let out = PathBuf::from(a.get("out", "runs".to_string())?);
            let mut sweep = em_engine::sweep::load(&a.path(1, "sweep file")?, &out)?;
            if let Some(b) = a.opt.get("backend") {
                // The backend is part of the config, so cells are rebuilt.
                for cell in &mut sweep.cells {
                    let mut c = (**cell.config.as_ref().unwrap()).clone();
                    c.brain.backend = b.clone();
                    c.validate()?;
                    cell.config_hash = c.hash().hex();
                    cell.run_dir = runner::run_dir(&out, &c).display().to_string();
                    cell.config = Some(Arc::new(c));
                }
            }
            let seeds = a.get("seeds", sweep.seeds)?;
            let steps: f64 = sweep.cells.iter().map(|c| c.config.as_ref().map_or(0.0, |c| c.population as f64 * c.lifetime_ticks as f64 * c.generations as f64)).sum::<f64>() * seeds as f64;
            let mut text = format!("{}: {} cells x {} seeds = {} runs, {:.3e} creature-steps\n", sweep.name, sweep.cells.len(), seeds, sweep.cells.len() * seeds as usize, steps);
            if a.has("dry-run") {
                for c in &sweep.cells {
                    text += &format!("  {:>3}  {}\n", c.index, c.name);
                }
                return Ok((json!({ "sweep": sweep, "seeds": seeds, "creature_steps": steps, "dry_run": true }), text));
            }
            let mut sweep = sweep;
            sweep.seeds = seeds;
            let done = em_engine::sweep::run(&sweep, &out, seeds, &options(a)?)?;
            // The replies come cell by cell, and seed by seed in each.
            let dirs: Vec<(usize, PathBuf)> = sweep.cells.iter().flat_map(|c| (0..seeds).map(|_| (c.index, PathBuf::from(&c.run_dir)))).collect();
            let whole = readable(dirs.iter().zip(&done).map(|((_, dir), p)| (dir.as_path(), p)));
            let complete = whole.iter().filter(|&&w| w).count();
            let manifest = em_engine::sweep::manifest_path(&out, &sweep.name);
            text += &format!("{complete} of {} runs complete. Summary: em report {}", done.len(), manifest.display());
            let mut v = json!({ "sweep": sweep, "manifest": manifest.display().to_string(), "runs": done.len(), "runs_complete": complete, "complete": complete == done.len() });
            let bad = dirs.iter().zip(done.iter().zip(&whole)).filter(|(_, (p, &w))| p.complete && !w).map(|((cell, dir), (p, _))| (Some(*cell), dir.clone(), p.seed));
            learners::say_unreadable(&mut v, &mut text, bad);
            if v.get("seeds_unreadable").is_some() {
                text += UNREADABLE_NOTE;
            }
            Ok((v, text))
        }
        "run" => {
            let mut cfg = Config::load_new(&a.path(1, "config file")?)?;
            if let Some(b) = a.opt.get("backend") {
                cfg.brain.backend = b.clone();
                cfg.validate()?;
            }
            let seeds = seeds(a, &cfg)?;
            let out = PathBuf::from(a.get("out", "runs".to_string())?);
            let (dir, done) = runner::run_all(cfg, &out, &seeds, &options(a)?)?;
            Ok(summary(&dir, &done))
        }
        "resume" => {
            let dir = a.path(1, "run folder")?;
            let done = runner::resume(&dir, &options(a)?)?;
            Ok(summary(&dir, &done))
        }
        "label" => {
            let dir = a.path(1, "run folder")?;
            let mut l = runner::read_label(&dir);
            if let Some(n) = a.opt.get("name") {
                l.name = n.clone();
            }
            if let Some(n) = a.opt.get("note") {
                l.note = n.clone();
            }
            if let Some(p) = a.opt.get("pin") {
                l.pinned = p.parse().map_err(|_| "--pin wants true or false")?;
            }
            runner::write_label(&dir, &l)?;
            let text = format!("{}\n  name: {}\n  note: {}\n  pinned: {}", dir.display(), if l.name.is_empty() { "(none)" } else { &l.name }, if l.note.is_empty() { "(none)" } else { &l.note }, l.pinned);
            Ok((json!({ "run_dir": dir.display().to_string(), "label": l }), text))
        }
        "trash" => {
            let runs = PathBuf::from(a.get("out", "runs".to_string())?);
            if a.has("list") {
                let names = runner::list_trash(&runs);
                return Ok((json!({ "trash": names }), if names.is_empty() { "the trash is empty".into() } else { names.join("\n") }));
            }
            if let Some(sure) = a.opt.get("empty") {
                if sure != "yes" {
                    return Err("this deletes for good. To go ahead: em trash --empty yes".into());
                }
                let n = runner::empty_trash(&runs)?;
                return Ok((json!({ "deleted": n }), format!("{n} runs deleted for good")));
            }
            let target = a.path(1, "run folder")?;
            if target.to_string_lossy().ends_with(".sweep.json") {
                // A whole sweep: every cell goes, or none if one is at work.
                let moved = runner::trash_sweep(&target)?;
                let names: Vec<String> = moved.iter().map(|p| p.file_name().unwrap_or_default().to_string_lossy().to_string()).collect();
                return Ok((json!({ "trashed": names, "sweep": target.display().to_string() }), format!("moved {} cells to the trash. Undo with: em restore {}", names.len(), target.display())));
            }
            let to = runner::trash(&target)?;
            let name = to.file_name().unwrap_or_default().to_string_lossy().to_string();
            Ok((json!({ "trashed": name, "now_at": to.display().to_string() }), format!("moved to {}. Undo with: em restore {name}", to.display())))
        }
        "restore" => {
            let runs = PathBuf::from(a.get("out", "runs".to_string())?);
            let name = a.pos.get(1).ok_or("which run? See: em trash --list")?;
            if name.ends_with(".sweep.json") {
                let back = runner::restore_sweep(Path::new(name))?;
                let names: Vec<String> = back.iter().map(|p| p.display().to_string()).collect();
                return Ok((json!({ "restored": names }), format!("restored {} cells of the sweep", names.len())));
            }
            let to = runner::restore(&runs, name)?;
            Ok((json!({ "restored": to.display().to_string() }), format!("restored to {}", to.display())))
        }
        "status" => {
            let s = runner::status(&a.path(1, "run folder")?)?;
            let mut text = format!("{}  {}  {}/{} seeds complete, {} started\n", s.name, &s.config_hash[..12], s.seeds_complete, s.seeds_total, s.seeds_started);
            for p in &s.seeds {
                text += &format!("  seed {:03}  gen {:>4}/{}  {}  foraging {:.2}\n", p.seed, p.generation, p.generations, if p.complete { "complete" } else { "partial " }, p.foraging);
            }
            Ok((serde_json::to_value(&s).unwrap(), text))
        }
        "selfcheck" => {
            let (v, text, ok) = selfcheck::selfcheck(a.opt.get("against").map(Path::new), a.opt.get("as").map(String::as_str))?;
            save(a, &v)?;
            if !ok {
                // The reply is printed in full, then the exit code says it failed.
                if a.has("json") {
                    println!("{}", serde_json::to_string_pretty(&v).unwrap());
                } else {
                    println!("{text}");
                }
                std::process::exit(1);
            }
            Ok((v, text))
        }
        "figures" => figures::figures(&a.path(1, "figures file")?, a.opt.get("verdict").map(|v| learners::Lead::parse(v)).transpose()?),
        "record" => {
            // One generation lived again, written out for analysis elsewhere.
            let dir = a.path(1, "run folder")?;
            let (_, m) = runner::load_run(&dir)?;
            let seed = a.get("seed", *m.seeds.first().ok_or("run has no seeds")?)?;
            let generation = a.opt.get("checkpoint").map(|g| g.parse::<u32>().map_err(|_| format!("--checkpoint: '{g}' is not a generation"))).transpose()?;
            let lesion = a.get("lesion", "none".to_string())?;
            let gen = match generation {
                Some(g) => g,
                None => learners::checkpoint_gens(&dir, seed).pop().ok_or(format!("seed {seed}: no checkpoint yet"))?,
            };
            let out = match a.opt.get("out") {
                Some(p) => PathBuf::from(p),
                None => runner::seed_dir(&dir, seed).join("recordings").join(format!("gen-{gen:06}{}", if lesion == "none" { String::new() } else { format!("-{lesion}") })),
            };
            record::record(&dir, seed, &out, &record::RecordOpt { generation: Some(gen), lesion, weights_every: a.get("weights-every", 100)? })
        }
        "series" => {
            // One logged measure, generation by generation, for every seed.
            let dir = a.path(1, "run folder")?;
            let (_, m) = runner::load_run(&dir)?;
            let col = a.get("col", "learning_index_mean".to_string())?;
            let mut seeds = serde_json::Map::new();
            let mut unread = Vec::new();
            for &seed in &m.seeds {
                match store::read_cols(&runner::seed_dir(&dir, seed).join("generations.parquet"), &[col.as_str()]) {
                    Ok(mut data) => {
                        let v: Vec<Value> = data.remove(0).into_iter().map(|x| if x.is_nan() { Value::Null } else { json!(x) }).collect();
                        seeds.insert(seed.to_string(), Value::Array(v));
                    }
                    Err(why) => unread.push((None, dir.clone(), seed, why)),
                }
            }
            if seeds.is_empty() {
                // Not one log was read. A run that has only begun has none yet.
                return Err(unread.into_iter().find(|u| store::log_fault(&runner::seed_dir(&u.1, u.2)).is_some()).map_or("this run has no logs yet".to_string(), |u| format!("no log of this run can be read. {}", u.3)));
            }
            if seeds.values().all(|v| v.as_array().is_some_and(Vec::is_empty)) {
                return Err(format!("no column '{col}' in this run's logs"));
            }
            let mut text = format!("{col}: {} seeds, one value per generation. Use --json to get them.", seeds.len());
            let mut v = json!({ "run_dir": dir.display().to_string(), "column": col, "seeds": seeds });
            // --last N adds each seed's mean over its last N logged values, and the mean of those.
            if let Some(n) = a.opt.get("last") {
                let n: usize = n.parse().ok().filter(|&n| n > 0).ok_or("--last: give a number of generations above 0")?;
                let mut means = serde_json::Map::new();
                for (seed, vals) in v["seeds"].as_object().into_iter().flatten() {
                    let have: Vec<f64> = vals.as_array().into_iter().flatten().rev().take(n).filter_map(Value::as_f64).collect();
                    if !have.is_empty() {
                        means.insert(seed.clone(), json!(have.iter().sum::<f64>() / have.len() as f64));
                    }
                }
                let all: Vec<f64> = means.values().filter_map(Value::as_f64).collect();
                let over = all.iter().sum::<f64>() / all.len().max(1) as f64;
                text += &format!("\nmean of the last {n} values: {over:.4} over {} seeds (lowest seed {:.4}, highest {:.4})", all.len(), all.iter().copied().fold(f64::INFINITY, f64::min), all.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                v["last"] = json!(n);
                v["mean_last"] = Value::Object(means);
                v["mean_last_over_seeds"] = json!(over);
            }
            learners::say_unreadable(&mut v, &mut text, unread.into_iter().map(|u| (u.0, u.1, u.2)));
            Ok((v, text))
        }
        "report" if a.pos.get(1).is_some_and(|p| p.ends_with(".json")) => {
            let (sweep, rows) = em_engine::sweep::summarise(&a.path(1, "sweep manifest")?)?;
            let keys: Vec<String> = sweep.cells.first().map(|c| c.settings.keys().cloned().collect()).unwrap_or_default();
            let cols = ["seeds_read", "generations", "foraging", "survivors", "learning_index_mean", "innate_bias_mean", "synapses_used"];
            let mut text = format!("{}  {} cells. Median over seeds of each seed's median over its last tenth of generations.\n", sweep.name, sweep.cells.len());
            text += &format!("{:>4} ", "cell");
            for k in &keys {
                text += &format!("{:>14} ", k.rsplit('.').next().unwrap_or(k));
            }
            text += "  seeds  gens  foraging survivors  learning    innate  synapses\n";
            let mut cells = Vec::new();
            for (cell, row) in sweep.cells.iter().zip(&rows) {
                text += &format!("{:>4} ", cell.index);
                for k in &keys {
                    text += &format!("{:>14} ", cell.settings[k]);
                }
                text += &format!("{:>7.0} {:>5.0} {:>9.2} {:>9.1} {:>9.3} {:>9.3} {:>9.3}\n", row["seeds_read"], row["generations"], row["foraging"], row["survivors"], row["learning_index_mean"], row["innate_bias_mean"], row["synapses_used"]);
                let mut v = json!({ "cell": cell.index, "name": cell.name, "settings": cell.settings, "run_dir": cell.run_dir });
                for extra in ["caught", "neighbours", "memory_index_mean", "reversal_index_mean", "detour_success_mean"] {
                    v[extra] = json!(row.get(extra).copied().unwrap_or(f64::NAN));
                }
                for c in cols {
                    v[c] = json!(row[c]);
                }
                cells.push(v);
            }
            let mut v = json!({ "sweep": sweep.name, "seeds": sweep.seeds, "cells": cells });
            // Cells that are a seed short may have a log that cannot be read.
            let short = sweep.cells.iter().zip(&rows).filter(|(_, row)| row["seeds_read"] < sweep.seeds as f64);
            learners::say_unreadable(&mut v, &mut text, short.flat_map(|(c, _)| (0..sweep.seeds).map(move |s| (Some(c.index), PathBuf::from(&c.run_dir), s))));
            save(a, &v)?;
            Ok((v, text))
        }
        "report" => {
            let dir = a.path(1, "run folder")?;
            let (cfg, m) = runner::load_run(&dir)?;
            let mean = |v: &[f64]| {
                let v: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
                if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
            };
            let mut seeds = Vec::new();
            let mut unread = Vec::new();
            let mut extra_rows: Vec<serde_json::Map<String, Value>> = Vec::new();
            let mut text = format!("{}  {}  read from generations.parquet\n{:>5} {:>5} {:>15} {:>15} {:>10} {:>15} {:>15} {:>12}\n", m.name, &m.config_hash[..12], "seed", "gens", "foraging first5", "foraging last5", "survivors", "learning first", "learning last", "innate bias");
            for &seed in &m.seeds {
                let path = runner::seed_dir(&dir, seed).join("generations.parquet");
                let Ok(rows) = store::read_table(&path) else {
                    unread.push((None, dir.clone(), seed));
                    continue;
                };
                if rows.is_empty() {
                    continue;
                }
                let col = |name: &str| rows.iter().map(|r| r.get(name).copied().unwrap_or(f64::NAN)).collect::<Vec<f64>>();
                let (forage, learn, bias) = (col("foraging"), col("learning_index_mean"), col("innate_bias_mean"));
                let n = rows.len();
                let k = 5.min(n);
                let probed: Vec<f64> = learn.iter().copied().filter(|x| !x.is_nan()).collect();
                let tenth = (probed.len() / 10).max(1).min(probed.len());
                let (f0, f1) = (mean(&forage[..k]), mean(&forage[n - k..]));
                let (l0, l1) = (probed.first().copied().unwrap_or(f64::NAN), mean(&probed[probed.len() - tenth..]));
                let b1 = mean(&bias.iter().copied().filter(|x| !x.is_nan()).collect::<Vec<_>>().iter().rev().take(tenth).copied().collect::<Vec<_>>());
                let survivors = rows[n - 1]["survivors"];
                text += &format!("{seed:>5} {n:>5} {f0:>15.2} {f1:>15.2} {survivors:>10.0} {l0:>15.3} {l1:>15.3} {b1:>12.3}\n");
                // Other measures, where this run has them: the mean over the
                // last tenth of the generations in which each was recorded.
                let mut more = serde_json::Map::new();
                for name in ["memory_index_mean", "reversal_index_mean", "detour_success_mean", "caught", "neighbours", "population"] {
                    let have: Vec<f64> = col(name).into_iter().filter(|x| !x.is_nan()).collect();
                    if !have.is_empty() {
                        let t = (have.len() / 10).max(1);
                        more.insert(name.to_string(), json!(mean(&have[have.len() - t..])));
                    }
                }
                extra_rows.push(more.clone());
                seeds.push(json!({ "seed": seed, "generations": n, "more": more, "foraging_first5": f0, "foraging_last5": f1, "foraging_improved": f1 > f0 + 1.0, "survivors_last": survivors, "learning_index_first": l0, "learning_index_last_tenth": l1, "innate_bias_last_tenth": b1 }));
            }
            let mut more_means = serde_json::Map::new();
            for name in ["memory_index_mean", "reversal_index_mean", "detour_success_mean", "caught", "neighbours", "population"] {
                let v: Vec<f64> = extra_rows.iter().filter_map(|m| m.get(name).and_then(Value::as_f64)).collect();
                if !v.is_empty() {
                    more_means.insert(name.to_string(), json!(mean(&v)));
                }
            }
            let improved = seeds.iter().filter(|s| s["foraging_improved"] == true).count();
            let all = |k: &str| mean(&seeds.iter().filter_map(|s| s[k].as_f64()).collect::<Vec<_>>());
            text += &format!("foraging improved in {improved} of {} seeds (last 5 generations above first 5 by more than 1 energy unit)\nmean over seeds: foraging {:.2} -> {:.2}, learning index {:.3} -> {:.3}", seeds.len(), all("foraging_first5"), all("foraging_last5"), all("learning_index_first"), all("learning_index_last_tenth"));
            if !more_means.is_empty() {
                text += "\nother measures, mean over seeds of the last tenth of generations:";
                for (k, v) in &more_means {
                    text += &format!("  {k} {:.3}", v.as_f64().unwrap_or(f64::NAN));
                }
            }
            let mut v = json!({
                "run_dir": dir.display().to_string(), "name": m.name, "config_hash": m.config_hash, "architecture": cfg.brain.architecture,
                "seeds_read": seeds.len(), "foraging_improved_seeds": improved,
                "mean_foraging_first5": all("foraging_first5"), "mean_foraging_last5": all("foraging_last5"),
                "mean_learning_index_first": all("learning_index_first"), "mean_learning_index_last_tenth": all("learning_index_last_tenth"),
                "more": more_means,
                "seeds": seeds,
            });
            learners::say_unreadable(&mut v, &mut text, unread);
            save(a, &v)?;
            Ok((v, text))
        }
        "config" => {
            let cfg = Config::load_new(&a.path(1, "config file")?)?;
            let v = json!({ "config_hash": cfg.hash().hex(), "engine_version": ENGINE_VERSION, "config": cfg });
            Ok((v, format!("{}\nhash {}\n{}", ENGINE_VERSION, cfg.hash().hex(), cfg.to_yaml())))
        }
        "bench" => {
            let cfg = match a.pos.get(1) {
                Some(p) => Config::load_new(Path::new(p))?,
                None => Config::from_yaml_new(DEFAULT_CONFIG)?,
            };
            let worlds: Vec<usize> = a.get("worlds", "1,64,1024".to_string())?.split(',').map(|w| w.parse().map_err(|_| "--worlds: bad list")).collect::<Result<_, _>>()?;
            let ticks = a.get("ticks", cfg.lifetime_ticks)?;
            let archs: Vec<String> = match a.opt.get("arch").map(String::as_str) {
                None => vec![cfg.brain.architecture.clone()],
                Some("all") => ARCHITECTURES.iter().map(|s| s.to_string()).collect(),
                Some(list) => list.split(',').map(String::from).collect(),
            };
            let mut results = Vec::new();
            let mut gpu_results: Vec<Value> = Vec::new();
            let mut text = format!("{:<10} {:>6} {:>7} {:>14} {:>8} {:>16}   {}\n", "brain", "worlds", "threads", "creature-steps", "seconds", "steps per second", "setup/sense/think/act %");
            for arch in &archs {
                let mut c = cfg.clone();
                c.brain.architecture = arch.clone();
                c.validate()?;
                for &w in &worlds {
                    if a.opt.get("backend").is_some_and(|b| b == "gpu") {
                        // A GPU bench is a real fleet run of one generation
                        // with no files: develop, upload, live, breed.
                        let mut g = c.clone();
                        g.brain.backend = "gpu".into();
                        g.validate()?;
                        g.probes.clear();
                        g.generations = 1;
                        g.lifetime_ticks = ticks;
                        g.energy.start = 1.0e6;
                        let g = Arc::new(g);
                        let jobs: Vec<runner::JobSpec> = (0..w as u32).map(|seed| runner::JobSpec { cfg: g.clone(), seed, run_dir: PathBuf::from("/nonexistent") }).collect();
                        let timings: Arc<std::sync::Mutex<Vec<em_engine::fleet::FleetTiming>>> = Default::default();
                        let sink = timings.clone();
                        let opt = Options { threads: a.get("threads", 0)?, fleet: Some(em_gpu::factory()), no_files: true, on_fleet: Some(Arc::new(move |t| sink.lock().unwrap().push(*t))), ..Default::default() };
                        let t = std::time::Instant::now();
                        runner::run_jobs(&jobs, &opt)?;
                        let wall = t.elapsed().as_secs_f64();
                        let steps = w as u64 * g.population as u64 * ticks as u64;
                        // The clock covers what the CPU bench covers: drawing
                        // the genomes, setting a generation up, developing and
                        // loading the brains, and the ticks. Starting the
                        // graphics card and compiling its shaders happen once
                        // per program, and breeding is in neither bench, so
                        // both are left out and reported beside it as wall time.
                        let ts = timings.lock().unwrap().clone();
                        let (begin, load, life, upload, wait, world): (f64, f64, f64, f64, f64, f64) = ts.iter().fold((0.0, 0.0, 0.0, 0.0, 0.0, 0.0), |s, t| (s.0 + t.open + t.begin, s.1 + t.load, s.2 + t.life, s.3 + t.upload_obs, s.4 + t.wait, s.5 + t.world));
                        let seconds = begin + load + life;
                        let pct = |x: f64| 100.0 * x / seconds.max(1e-12);
                        let line = format!("{:<10} {:>6} {:>7} {:>14} {:>8.2} {:>16.3e}   setup {:.0}% load {:.0}% upload {:.0}% waiting for the card {:.0}% world {:.0}% (wall {:.2}s)\n", arch, w, "gpu", steps, seconds, steps as f64 / seconds, pct(begin), pct(load), pct(upload), pct(wait), pct(world), wall);
                        if !a.has("quiet") {
                            eprint!("{line}");
                        }
                        text += &line;
                        gpu_results.push(json!({ "architecture": arch, "backend": "gpu", "adapter": em_gpu::adapter_name(), "worlds": w, "population": g.population, "ticks": ticks, "creature_steps": steps, "seconds": seconds, "creature_steps_per_s": steps as f64 / seconds, "wall_seconds": wall, "creature_steps_per_s_in_ticks": steps as f64 / life.max(1e-12), "timing": ts }));
                        continue;
                    }
                    let r = bench::bench(&c, w, ticks, a.get("threads", 0)?);
                    let line = format!("{:<10} {:>6} {:>7} {:>14} {:>8.2} {:>16.3e}   {:.0}/{:.0}/{:.0}/{:.0}\n", r.architecture, r.worlds, r.threads, r.creature_steps, r.seconds, r.creature_steps_per_s, 100.0 * r.share_setup, 100.0 * r.share_sense, 100.0 * r.share_think, 100.0 * r.share_act);
                    if !a.has("quiet") {
                        eprint!("{line}");
                    }
                    text += &line;
                    results.push(r);
                }
            }
            let v = json!({ "engine_version": ENGINE_VERSION, "config": cfg.name, "config_hash": cfg.hash().hex(), "results": results, "gpu_results": gpu_results });
            save(a, &v)?;
            Ok((v, if a.has("quiet") { text } else { String::new() }))
        }
        "probe" => {
            let sub = a.pos.get(1).map(String::as_str).unwrap_or("");
            match sub {
                "calibrate" => {
                    let cfg = Config::load_new(&a.path(2, "config file")?)?;
                    let mut cfg = cfg;
                    cfg.probe.version = a.get("probe-version", cfg.probe.version)?;
                    cfg.validate()?;
                    // A lived start for the six probes that can have one.
                    // The learning probes and the side probe are as they
                    // are, so the learning probe is calibrated before the
                    // flag is taken. The hash in the reply stays that of
                    // the config file.
                    let file_hash = cfg.hash().hex();
                    let c = probe::calibrate(&cfg, a.get("agents", 4096)?);
                    take_start(a, &mut cfg)?;
                    let (lived, varied) = (cfg.probe.lived, cfg.probe.varied_age);
                    let text = format!(
                        "probe {}\n  oracle  index {:+.3}  (must be +1)        {}\n  random  index {:+.4} +/- {:.4}, shift {:+.4}, reached food in {:.1}% of tests  {}\n  reflex  max |index| {}  max |shift| {}  (must be 0)  {}\n  {}",
                        c.probe, c.oracle.index_mean, ok(c.oracle_passes), c.random.index_mean, c.random_index_sem, c.random.shift_mean, 100.0 * c.random.choice_rate,
                        ok(c.random_at_chance), c.reflex_max_abs_index, c.reflex_max_abs_shift, ok(c.reflex_is_zero), if c.pass { "CALIBRATED" } else { "NOT CALIBRATED" }
                    );
                    let b = em_engine::battery::calibrate(&cfg, a.get("agents", 4096)?.min(2048));
                    let text = format!(
                        "{text}\nprobes memory-v1, reversal-v1, detour-v1, homing-v1\n  oracle  memory {:?}  reversal {:+.2} (before the swap {:+.2}, recovers at test {:.1})  detour {:.2} at efficiency {:.2}  homing {:.2}, home in {:.0}% of trials  {}\n  random  memory {:+.4}  reversal {:+.4}  detour {:.3} (open field {:.3})  homing {:+.4}, home in {:.2}%  {}\n  reflex  max |memory| {}  max |reversal| {}  detour {:.3} (open field {:.3})  homing {:+.4}, home in {:.2}%  {}\n  {}",
                        b.oracle.memory_by_delay, b.oracle.reversal_index, b.oracle.reversal_before_swap, b.oracle.reversal_trials_to_recover, b.oracle.detour_success, b.oracle.detour_efficiency, b.oracle.homing_index, 100.0 * b.oracle.homing_success, ok(b.oracle_passes),
                        b.random.memory_index, b.random.reversal_index, b.random.detour_success, b.random.detour_open_success, b.random.homing_index, 100.0 * b.random.homing_success, ok(b.random_at_chance),
                        b.reflex_max_abs_memory, b.reflex_max_abs_reversal, b.reflex.detour_success, b.reflex.detour_open_success, b.reflex.homing_index, 100.0 * b.reflex.homing_success, ok(b.reflex_is_zero),
                        if b.pass { "CALIBRATED" } else { "NOT CALIBRATED" }
                    );
                    let b2 = em_engine::battery::calibrate2(&cfg, a.get("agents", 4096)?.min(2048));
                    let text = format!(
                        "{text}\nprobes detour-v2, homing-v2\n  hand-coded  detour-v2 {:+.2} (found the way in {:.0}% of first trials, reached the food in {:.0}% of later ones)  homing-v2 {:+.3} (share of the way home {:.3}, home in {:.0}% of trials, out in {:.0}%)  {}\n  random  detour-v2 {:+.4}  homing-v2 {:+.4}  {}\n  reflex  max |detour-v2| {}  max |homing-v2| {}  (must be 0)  found the way in {:.1}% of first trials, out in {:.1}% of homing trials  {}\n  {}",
                        b2.oracle.detour2_index, 100.0 * b2.oracle.detour2_found, 100.0 * b2.oracle.detour2_success, b2.oracle.homing2_index, b2.oracle.homing2_share, 100.0 * b2.oracle.homing2_success, 100.0 * b2.oracle.homing2_outbound, ok(b2.oracle_passes),
                        b2.random.detour2_index, b2.random.homing2_index, ok(b2.random_at_chance),
                        b2.reflex_max_abs_detour2, b2.reflex_max_abs_homing2, 100.0 * b2.reflex.detour2_found, 100.0 * b2.reflex.homing2_outbound, ok(b2.reflex_is_zero),
                        if b2.pass { "CALIBRATED" } else { "NOT CALIBRATED" }
                    );
                    let bs = em_engine::battery::calibrate_side(&cfg, a.get("agents", 4096)?.min(2048));
                    let text = format!(
                        "{text}\nprobe side-v1, delays of {:?} ticks\n  hand-coded  side {:?}  with the other food {:+.2}  moved in {:.0}% of trials  {}\n  random  side {:+.4}  with the other food {:+.4}  {}\n  reflex  largest side score of any one brain at any delay, with either food {:.4}  (they moved in {:.0}% of trials)  {}\n  {}",
                        bs.delays, bs.oracle.side_by_delay, bs.oracle.side_other, 100.0 * bs.oracle.side_moved, ok(bs.oracle_passes),
                        bs.random.side_index, bs.random.side_other, ok(bs.random_at_chance),
                        bs.reflex_max_abs_side, 100.0 * bs.reflex.side_moved, ok(bs.reflex_is_zero),
                        if bs.pass { "CALIBRATED" } else { "NOT CALIBRATED" }
                    );
                    let mut v = json!({ "engine_version": ENGINE_VERSION, "config_hash": file_hash, "calibration": c, "battery": b, "battery2": b2, "side": bs, "pass": c.pass && b.pass && b2.pass && bs.pass });
                    let mut text = text;
                    if lived {
                        // With a lived start the hand-coded agents are not
                        // the test. They count their own steps from birth,
                        // and the life is steps they have counted. What
                        // must hold is the zero of a brain with no memory
                        // and the chance level of random agents.
                        let zero = b.reflex_is_zero && b2.reflex_is_zero && b.random_at_chance && b2.random_at_chance;
                        v["lived"] = json!(true);
                        v["lived_start"] = json!({
                            "probes": em_engine::config::LIVED_PROBES,
                            "reflex_is_zero": b.reflex_is_zero && b2.reflex_is_zero,
                            "random_at_chance": b.random_at_chance && b2.random_at_chance,
                            "pass": zero,
                            "note": "battery and battery2 above were run with a lived start. Their pass also asks the hand-coded agents to pass, which count their own steps from birth and have the short life in that count. With a lived start the test is this block: every reflex brain at exactly zero and random agents at chance.",
                        });
                        v["pass"] = json!(c.pass && bs.pass && zero);
                        text = format!("{text}\nlived start for {}\n  reflex brains at exactly zero {}  random agents at chance {}\n  the hand-coded agents above count their own steps from birth, the short life included, so their lines are not the test here\n  {}", em_engine::config::LIVED_PROBES.join(", "), ok(b.reflex_is_zero && b2.reflex_is_zero), ok(b.random_at_chance && b2.random_at_chance), if zero { "CALIBRATED" } else { "NOT CALIBRATED" });
                    }
                    if varied > 0 {
                        // The same with a start of varied age, where the
                        // side probe has it too.
                        let zero = b.reflex_is_zero && b2.reflex_is_zero && bs.reflex_is_zero;
                        let chance = b.random_at_chance && b2.random_at_chance && bs.random_at_chance;
                        v["start"] = json!("varied");
                        v["varied_age"] = json!(varied);
                        v["varied_start"] = json!({
                            "probes": em_engine::battery::PROBES,
                            "reflex_is_zero": zero,
                            "random_at_chance": chance,
                            "pass": zero && chance,
                            "note": "battery, battery2 and side above were run with a start of varied age. Their pass also asks the hand-coded agents to pass, which keep state from birth and have the life in it. With this start the test is this block: every reflex brain at exactly zero and random agents at chance.",
                        });
                        v["pass"] = json!(c.pass && zero && chance);
                        text = format!("{text}\nstart of varied age, up to {varied} ticks, for {}\n  reflex brains at exactly zero {}  random agents at chance {}\n  the hand-coded agents above keep state from birth, the life included, so their lines are not the test here\n  {}", em_engine::battery::PROBES.join(", "), ok(zero), ok(chance), if zero && chance { "CALIBRATED" } else { "NOT CALIBRATED" });
                    }
                    save(a, &v)?;
                    Ok((v, text))
                }
                "train" => {
                    let mut cfg = Config::load_new(&a.path(2, "config file")?)?;
                    if let Some(arch) = a.opt.get("arch") {
                        cfg.brain.architecture = arch.clone();
                        cfg.validate()?;
                    }
                    // Another probe of the battery in place of the learning
                    // probe. Without --probe, or with learning, everything
                    // below this block is what it always was.
                    let which = a.opt.get("probe").map(String::as_str).unwrap_or("learning");
                    if a.has("combine") && !which.contains(',') {
                        return Err("--combine says how the scores on a list of probes become one fitness. Name two or more, as in --probe memory,reversal".into());
                    }
                    if which.contains(',') || which.contains('@') {
                        return train_many(a, cfg, which);
                    }
                    if a.has("varied-age") && which == "learning" {
                        return Err("--varied-age gives a start of varied age to the probes of the battery. The learning probes start from birth".into());
                    }
                    if a.has("lived") && !em_engine::config::LIVED_PROBES.contains(&which) {
                        return Err(format!("--lived gives a lived start to {}. The side probe always has one and the learning probes never do", em_engine::config::LIVED_PROBES.join(", ")));
                    }
                    // The hash in a reply stays that of the config file.
                    let file_hash = cfg.hash().hex();
                    take_start(a, &mut cfg)?;
                    if which != "learning" {
                        if !em_engine::battery::PROBES.contains(&which) {
                            return Err(format!("--probe takes learning, {}. Got '{which}'", em_engine::battery::PROBES.join(", ")));
                        }
                        if a.has("probe-version") {
                            return Err("--probe-version chooses between the two learning probes. For the second detour or homing probe name it, as in --probe detour2 or --probe homing2".into());
                        }
                        // What a creature is selected on when the probe is
                        // reversal. The rule with the control is the default.
                        // The older rule, the index alone, writes the replies
                        // it always wrote.
                        use em_engine::battery::ReversalRule;
                        let rule = match a.opt.get("fitness").map(String::as_str) {
                            None | Some("learned-then-reversed") => ReversalRule::LearnedThenReversed,
                            Some("index") => ReversalRule::Index,
                            Some(other) => return Err(format!("--fitness takes learned-then-reversed (the default) or index. Got '{other}'")),
                        };
                        if a.has("fitness") && which != "reversal" {
                            return Err("--fitness chooses the rule for --probe reversal. The other probes have one rule each".into());
                        }
                        let gens = a.get("generations", 200)?;
                        if gens == 0 {
                            return Err("--generations must be at least 1".into());
                        }
                        let quiet = a.has("quiet");
                        let seed = a.get("seed", 0u32)?;
                        let (rows, trained) = em_engine::battery::train_by(&cfg, which, rule, seed, gens, |r| {
                            if !quiet && (r.generation % 10 == 0 || r.generation + 1 == gens) {
                                eprintln!("gen {:>4}  {which} best {:+.2} mean {:+.3} median {:+.2}", r.generation, r.best_index, r.mean_index, r.median_index);
                            }
                        })?;
                        if let Some(path) = a.opt.get("save") {
                            let body = em_engine::body::Body::new(&cfg);
                            let g = em_engine::brain::build(&cfg, &body.layout).layout().genome_len;
                            store::write_genomes(Path::new(path), g, &trained)?;
                        }
                        let last = rows.last().copied();
                        let tail = &rows[rows.len() - (rows.len() / 10).max(1)..];
                        let mut med: Vec<f64> = tail.iter().map(|r| r.median_index).collect();
                        med.sort_by(|a, b| a.total_cmp(b));
                        let (index, tie) = match which {
                            "memory" => ("its memory index, the mean of its score at the three delays", "nothing"),
                            "reversal" if rule == ReversalRule::Index => ("its reversal index, how far it prefers the new good cue over the four tests after the swap", "nothing"),
                            "reversal" => ("the smaller of its reversal index, how far it prefers the new good cue over the four tests after the swap, and its score before the swap, how far it prefers the first good cue at the first test. It is selected only when it learns the first lesson and then undoes it", "the mean of the two at a thousandth of its size"),
                            "detour" => ("its detour success, the share of the barriers it got round to the food", "its detour efficiency at a thousandth of its size"),
                            "detour2" => ("its detour-v2 index. With each of two barriers it cannot see it has a first trial to find the way round and three more. In those it scores +1 when it first comes to the line of the barrier beyond the nearer end, and -1 when it comes to it as far out on the other side. A trial counts only when it reached the food in it and in the same trial with the other barrier. A brain with no memory scores exactly zero", "the share of all its trials in which it reached the food, at a thousandth of its size"),
                            "homing2" => ("its homing-v2 index. Over eight ways out it is the share of the way home it covers, less the share the same moves cover towards the homes of its other trials, over what a perfect homer would have left, times the share of trials in which it reached all three foods. One path whatever the trial scores exactly zero", "the plain share of the way home, at a thousandth of its size"),
                            "side" => ("its side index. It is held still, a food is shown to one side for 2 ticks and hidden, and after a delay of 1, 3, 5 or 9 ticks it is released for 8 moves with nothing in view. After each move it scores +1 when it is nearer to where the food was than to the same point mirrored across the line it faced, and -1 when it is nearer to the mirrored point. Every trial is summed with its mirror image, so a brain with no memory scores exactly zero", "nothing"),
                            _ => ("its homing index, the mean over its trials of how much of the way back to the start it covered", "the share of its trials that ended back at the start, at a thousandth of its size"),
                        };
                        let v = json!({
                            "engine_version": ENGINE_VERSION, "probe": which, "architecture": cfg.brain.architecture, "config_hash": file_hash,
                            "seed": seed, "generations": gens, "population": cfg.population,
                            "definitions": {
                                "fitness": format!("A creature is selected on {index}. Ties are broken by {tie}."),
                                "index": "best_index, mean_index and median_index of a row are of that same score over the creatures of the generation. Every creature is probed in every generation.",
                                "score": "The battery's score of the whole population in that generation, under the names em probe calibrate uses. The measures of probes that were not run are empty. detour_open_success and detour_efficiency are the controls of detour, and homing_success and homing_outbound those of homing.",
                            },
                            "final": last, "final_score_median_index_last_tenth": med[med.len() / 2], "rows": rows,
                        });
                        // What is new is added only where it applies, so a
                        // reply of the first four probes by the first rule
                        // has the bytes it always had.
                        let mut v = v;
                        if which == "reversal" && rule == ReversalRule::LearnedThenReversed {
                            v["fitness"] = json!("learned-then-reversed");
                            v["definitions"]["rule"] = json!("The default. --fitness index selects on the reversal index alone, the older rule. In each row score.reversal_index and score.reversal_before_swap are the two parts for the whole population.");
                        }
                        if which == "detour2" {
                            v["definitions"]["controls"] = json!("score.detour2_found is the share of first trials in which the creature reached the food, and score.detour2_success the share of later trials in which it did.");
                        }
                        if cfg.probe.varied_age > 0 {
                            v["start"] = json!("varied");
                            v["varied_age"] = json!(cfg.probe.varied_age);
                            v["definitions"]["start"] = json!(VARIED_TEXT);
                        }
                        if cfg.probe.lived && em_engine::config::LIVED_PROBES.contains(&which) {
                            v["lived"] = json!(true);
                            v["definitions"]["lived"] = json!("Every trial starts from the brain as a short life left it, not from a newborn brain. The life is the side probe's: ten turns of shown and hidden food in the arena, with nothing to eat. Without --lived, and without probe.lived in the config, every trial starts from birth.");
                        }
                        if which == "side" {
                            v["definitions"]["controls"] = json!("score.side_by_delay is the index at each delay of 1, 3, 5 and 9 ticks from the last sight of the food to the first move. score.side_other is the same score with the other food type shown, and score.side_moved the share of trials in which the creature ended away from where it started. In training the food shown is type 0.");
                        }
                        if which == "homing2" {
                            v["definitions"]["controls"] = json!("score.homing2_share is the plain share of the way home, score.homing2_success the share of trials that end within one unit of the start, and score.homing2_outbound the share of trials in which the creature reached all three foods.");
                        }
                        save(a, &v)?;
                        let l = last.ok_or("no generations")?;
                        return Ok((v, format!("{} trained on the {which} probe for {gens} generations: best {:+.2}, population mean {:+.3}, median {:+.2}", cfg.brain.architecture, l.best_index, l.mean_index, l.median_index)));
                    }
                    cfg.probe.version = a.get("probe-version", cfg.probe.version)?;
                    cfg.validate()?;
                    let probe_name = if cfg.probe.version == 2 { em_engine::probe2::VERSION } else { probe::VERSION };
                    let gens = a.get("generations", 200)?;
                    let quiet = a.has("quiet");
                    let (rows, trained) = probe::train(&cfg, a.get("seed", 0)?, gens, |r| {
                        if !quiet && (r.generation % 10 == 0 || r.generation + 1 == gens) {
                            eprintln!("gen {:>4}  index best {:+.2} mean {:+.3} median {:+.2}  shift best {:+.3} mean {:+.3}  reached {:.0}%", r.generation, r.best_index, r.mean_index, r.median_index, r.best_shift, r.mean_shift, 100.0 * r.choice_rate);
                        }
                    });
                    if let Some(path) = a.opt.get("save") {
                        let body = em_engine::body::Body::new(&cfg);
                        let g = em_engine::brain::build(&cfg, &body.layout).layout().genome_len;
                        store::write_genomes(Path::new(path), g, &trained)?;
                    }
                    let last = rows.last().copied();
                    let tail = &rows[rows.len() - (rows.len() / 10).max(1)..];
                    let mut med: Vec<f64> = tail.iter().map(|r| r.median_index).collect();
                    med.sort_by(|a, b| a.total_cmp(b));
                    let v = json!({
                        "engine_version": ENGINE_VERSION, "probe": probe_name, "architecture": cfg.brain.architecture, "config_hash": cfg.hash().hex(),
                        "seed": a.get("seed", 0u32)?, "generations": gens, "population": cfg.population,
                        "final": last, "final_score_median_index_last_tenth": med[med.len() / 2], "rows": rows,
                    });
                    save(a, &v)?;
                    let l = last.ok_or("no generations")?;
                    Ok((v, format!("{} trained on {} for {} generations: best index {:+.2}, population mean {:+.3}, median {:+.2}", cfg.brain.architecture, probe_name, gens, l.best_index, l.mean_index, l.median_index)))
                }
                "score" => {
                    let dir = a.path(2, "run folder")?;
                    if dir.is_file() {
                        // A config in place of a run folder: a population
                        // kept by em probe train --save, or the one a run
                        // of that config would start from.
                        let mut cfg = Config::load_new(&dir)?;
                        if let Some(arch) = a.opt.get("arch") {
                            cfg.brain.architecture = arch.clone();
                            cfg.validate()?;
                        }
                        let list = a.opt.get("probe").ok_or("with a config in place of a run folder, name the battery probes to run, as in --probe memory,side")?;
                        let seed = a.get("seed", 0u32)?;
                        let cfg = Arc::new(cfg);
                        let mut run = Run::new(cfg.clone(), seed);
                        let from = match a.opt.get("genomes") {
                            Some(file) => {
                                let (g, saved) = store::read_genomes(Path::new(file))?;
                                if g != run.genome_len() || saved.is_empty() {
                                    return Err(format!("{file}: genomes have {g} genes, but this config's brain needs {}", run.genome_len()));
                                }
                                let m = saved.len() / g;
                                for (i, row) in run.genomes.chunks_exact_mut(g).enumerate() {
                                    row.copy_from_slice(&saved[(i % m) * g..(i % m + 1) * g]);
                                }
                                file.clone()
                            }
                            None => dir.display().to_string(),
                        };
                        // A population in a file has no world. It is read as
                        // em probe train trained it, with food type 0, and
                        // not with whatever a run of this config and seed
                        // would have drawn as its first good food.
                        return score_battery(a, &cfg, &run, list, seed, from, 0);
                    }
                    let (cfg, m) = runner::load_run(&dir)?;
                    let seed = a.get("seed", *m.seeds.first().ok_or("run has no seeds")?)?;
                    let checkpoint = a.opt.get("checkpoint").map(|g| g.parse::<u32>().map_err(|_| format!("--checkpoint: '{g}' is not a generation"))).transpose()?;
                    if a.has("predators") {
                        // The same probe with the run's predators in its arena.
                        if checkpoint == Some(0) {
                            return Err("--checkpoint 0 is the population the run started from, and no checkpoint holds the predators of that moment. Leave out --predators, or give a later checkpoint".into());
                        }
                        let v = learners::score_with(&dir, seed, a.get("probe-version", 2)?, checkpoint, true)?;
                        let (s, p) = (&v["score"], &v["predators"]);
                        let f = |x: &Value| x.as_f64().unwrap_or(f64::NAN);
                        let text = format!("seed {seed} generation {}: learning index mean {:+.3} median {:+.2}, shift {:+.3}, innate bias {:+.3}\nwith the run's {} {} predators kept, as {} in the arena ({} would keep the home world's number for its area). They caught {} creatures over the trials", v["generation"], f(&s["index_mean"]), f(&s["index_median"]), f(&s["shift_mean"]), f(&s["bias_mean"]), p["at_home"], p["kind"].as_str().unwrap_or(""), p["in_arena"], p["for_home_density"], p["caught"]);
                        return Ok((v, text));
                    }
                    let sdir = runner::seed_dir(&dir, seed);
                    let cfg = Arc::new(cfg);
                    let mut run = Run::new(cfg.clone(), seed);
                    // Generation 0 has no checkpoint. It is the population
                    // the run started from: random, or the genomes the
                    // run was seeded with, which it keeps a copy of.
                    let path = if checkpoint == Some(0) {
                        let kept = dir.join("init-genomes.bin");
                        if !cfg.genome.init_from.is_empty() {
                            let (g, saved) = store::read_genomes(&kept)?;
                            if g != run.genome_len() || saved.is_empty() {
                                return Err(format!("{}: the genomes do not fit this run's brain", kept.display()));
                            }
                            let m = saved.len() / g;
                            for (i, row) in run.genomes.chunks_exact_mut(g).enumerate() {
                                row.copy_from_slice(&saved[(i % m) * g..(i % m + 1) * g]);
                            }
                        }
                        if cfg.genome.init_from.is_empty() { dir.join("config.yaml") } else { kept }
                    } else {
                        let path = match checkpoint {
                            Some(g) => store::checkpoint_path(&sdir, g),
                            None => store::list_checkpoints(&sdir).pop().ok_or("no checkpoint yet for this seed")?,
                        };
                        let c = store::read_checkpoint(&path, &run.hash, seed)?;
                        run.restore(c.gen, c.genomes, c.parents, c.roots, c.good_early, c.good_late);
                        path
                    };
                    if let Some(list) = a.opt.get("probe") {
                        // Probes of the battery on every creature of a
                        // checkpoint, whether or not the run listed them.
                        return score_battery(a, &cfg, &run, list, seed, path.display().to_string(), run.good_late);
                    }
                    let mut p = learning_probe(a, &cfg, &run)?;
                    p.run(run.brain.as_ref(), &run.genomes, run.gen_key().derive(em_engine::key::tag::PROBE), cfg.bad_bite_at(run.gen));
                    let s = p.score();
                    let v = json!({ "probe": p.version(), "seed": seed, "generation": run.gen, "checkpoint": path.display().to_string(), "population": run.n, "score": s });
                    Ok((v, format!("seed {seed} generation {}: learning index mean {:+.3} median {:+.2}, shift {:+.3}, innate bias {:+.3}", run.gen, s.index_mean, s.index_median, s.shift_mean, s.bias_mean)))
                }
                "lesion" => {
                    // Switch off one part of every brain at a time and probe
                    // again: where does the learning live?
                    let dir = a.path(2, "run folder")?;
                    let (cfg, m) = runner::load_run(&dir)?;
                    let seed = a.get("seed", *m.seeds.first().ok_or("run has no seeds")?)?;
                    let path = store::list_checkpoints(&runner::seed_dir(&dir, seed)).pop().ok_or("no checkpoint yet for this seed")?;
                    let cfg = Arc::new(cfg);
                    let mut run = Run::new(cfg.clone(), seed);
                    let c = store::read_checkpoint(&path, &run.hash, seed)?;
                    run.restore(c.gen, c.genomes, c.parents, c.roots, c.good_early, c.good_late);
                    let l = run.brain.layout().clone();
                    let mut lesions = vec![("intact".to_string(), em_engine::brain::Lesion::None)];
                    for g in 1..l.groups.len() - 1 {
                        lesions.push((format!("{} silenced", l.groups[g].name), em_engine::brain::Lesion::Group(g)));
                    }
                    if !l.rates.is_empty() {
                        lesions.push(("plasticity off".to_string(), em_engine::brain::Lesion::Plasticity));
                    }
                    let mut p = learning_probe(a, &cfg, &run)?;
                    let mut rows = Vec::new();
                    let mut text = format!("seed {seed} generation {}  {} brain  {} creatures\n{:<22} {:>9} {:>9} {:>9} {:>9}\n", run.gen, l.name, run.n, "lesion", "index", "shift", "bias", "reached") + &format!("{:<22} {:>9} {:>9}\n", "", "after good", "after bad");
                    for (name, lesion) in lesions {
                        p.set_lesion(lesion);
                        p.run(run.brain.as_ref(), &run.genomes, run.gen_key().derive(em_engine::key::tag::PROBE), cfg.bad_bite_at(run.gen));
                        let s = p.score();
                        text += &format!("{name:<22} {:>+9.3} {:>+9.3} {:>+9.3} {:>8.0}%   after good {:>+.3}, after bad {:>+.3}\n", s.index_mean, s.shift_mean, s.bias_mean, 100.0 * s.choice_rate, s.after_good, s.after_bad);
                        rows.push(json!({ "lesion": name, "score": s }));
                    }
                    let v = json!({ "probe": p.version(), "seed": seed, "generation": run.gen, "architecture": l.name, "population": run.n, "lesions": rows });
                    save(a, &v)?;
                    Ok((v, text))
                }
                "home" => {
                    // One more life in the run's own world, for each good
                    // food type, intact and with plasticity off. Does what
                    // the brain learns in a life earn it anything at home?
                    // --bites 1 makes every item a single bite, so tasting an
                    // item and then staying on it or leaving it cannot help.
                    let dir = a.path(2, "run folder")?;
                    let (_, m) = runner::load_run(&dir)?;
                    let seed = a.get("seed", *m.seeds.first().ok_or("run has no seeds")?)?;
                    let bites = a.opt.get("bites").map(|b| b.parse::<u8>().map_err(|_| "--bites: not a number from 1 to 255")).transpose()?;
                    let generation = a.opt.get("checkpoint").map(|g| g.parse::<u32>().map_err(|_| format!("--checkpoint: '{g}' is not a generation"))).transpose()?;
                    let cue_reliability = a.opt.get("cue-reliability").map(|r| r.parse::<f64>().map_err(|_| format!("--cue-reliability: '{r}' is not a number"))).transpose()?;
                    let (v, text) = learners::home(&dir, seed, &learners::HomeOpt { bites, generation, cue_reliability, switch: a.has("switch"), parts: a.has("parts"), lead: lead(a)?, predators: a.has("predators") })?;
                    save(a, &v)?;
                    Ok((v, text))
                }
                _ => Err("probe needs one of: calibrate, train, score, lesion, home".into()),
            }
        }
        "learners" => {
            let target = a.path(1, "run folder or sweep manifest (runs/NAME.sweep.json)")?;
            let versions = match a.opt.get("score") {
                None => Vec::new(),
                Some(v) => v.split(',').map(|x| x.trim().parse::<u32>().ok().filter(|v| (1..=2).contains(v)).ok_or(format!("--score takes the probe versions 1 and 2, as in --score 1,2. Got '{x}'"))).collect::<Result<Vec<_>, _>>()?,
            };
            let at = a.opt.get("at").map(|s| learners::At::parse(s)).transpose()?.unwrap_or_default();
            let cue_reliability = a.opt.get("cue-reliability").map(|r| r.parse::<f64>().map_err(|_| format!("--cue-reliability: '{r}' is not a number"))).transpose()?;
            if cue_reliability.is_some_and(|r| !(0.0..=1.0).contains(&r)) {
                return Err("--cue-reliability must be from 0 to 1".into());
            }
            if (cue_reliability.is_some() || a.has("switch")) && !a.has("home") {
                return Err("--cue-reliability and --switch change the home test, so they need --home".into());
            }
            let o = learners::LearnersOpt { threshold: a.get("threshold", runner::LEARNER_INDEX)?, home: a.has("home"), versions, threads: a.get("threads", 0)?, quiet: a.has("quiet"), at, cue_reliability, switch: a.has("switch"), lead: lead(a)?, predators: a.has("predators") };
            let (v, text) = learners::learners(&target, &o)?;
            save(a, &v)?;
            Ok((v, text))
        }
        "openness" => {
            // Open-endedness measures, from the lineage, the checkpoints and the log.
            let dir = a.path(1, "run folder or sweep manifest (runs/NAME.sweep.json)")?;
            let whole = |k: &str| a.opt.get(k).map(|v| v.parse::<u32>().map_err(|_| format!("--{k}: '{v}' is not a whole number"))).transpose();
            // --seeds N is seeds 0 to N-1 and --seeds A..B is A to B-1, as for em run.
            let seeds = match a.opt.get("seeds") {
                None => None,
                Some(s) => Some(match s.split_once("..") {
                    Some((lo, hi)) => (lo.parse::<u32>().map_err(|_| "--seeds: bad range")?..hi.parse::<u32>().map_err(|_| "--seeds: bad range")?).collect(),
                    None => (0..s.parse::<u32>().map_err(|_| "--seeds: not a number")?).collect(),
                }),
            };
            let o = openness::OpennessOpt { seed: whole("seed")?, seeds, window: whole("window")?, relive: a.has("relive"), threads: a.get("threads", 0)?, quiet: a.has("quiet") };
            let (v, text) = if dir.extension().is_some_and(|e| e == "json") { openness::openness_sweep(&dir, &o)? } else { openness::openness(&dir, &o)? };
            save(a, &v)?;
            Ok((v, text))
        }
        "relive" => {
            // Live seeds again once and keep their lineage beside the run.
            let dir = a.path(1, "run folder or sweep manifest (runs/NAME.sweep.json)")?;
            let seeds = match a.opt.get("seeds") {
                None => None,
                Some(s) => Some(match s.split_once("..") {
                    Some((lo, hi)) => (lo.parse::<u32>().map_err(|_| "--seeds: bad range")?..hi.parse::<u32>().map_err(|_| "--seeds: bad range")?).collect(),
                    None => (0..s.parse::<u32>().map_err(|_| "--seeds: not a number")?).collect(),
                }),
            };
            let seed = a.opt.get("seed").map(|v| v.parse::<u32>().map_err(|_| format!("--seed: '{v}' is not a whole number"))).transpose()?;
            let (v, text) = openness::relive_store(&dir, &openness::ReliveOpt { seed, seeds, threads: a.get("threads", 0)?, quiet: a.has("quiet") })?;
            save(a, &v)?;
            Ok((v, text))
        }
        "converge" => {
            // The seeds of a cell as replays: behaviour, parts needed and born wiring.
            let from = a.opt.get("from").map(PathBuf::from);
            let target = match &from {
                Some(_) => a.pos.get(1).map(PathBuf::from).unwrap_or_default(),
                None => a.path(1, "run folder or sweep manifest (runs/NAME.sweep.json)")?,
            };
            let generation = a.opt.get("checkpoint").map(|g| g.parse::<u32>().map_err(|_| format!("--checkpoint: '{g}' is not a generation"))).transpose()?;
            let only = a.opt.get("only").map(|s| converge::parse_only(s)).transpose()?.unwrap_or_default();
            let o = converge::ConvergeOpt { generation, threads: a.get("threads", 0)?, quiet: a.has("quiet"), only, from, shuffles: a.get("shuffles", 5000)?, summary: a.has("summary"), against: a.opt.get("against").map(PathBuf::from), lead: lead(a)?, predators: a.has("predators") };
            let (v, text) = converge::converge(&target, &o)?;
            save(a, &v)?;
            Ok((v, text))
        }
        "niches" => {
            let dir = a.path(1, "run folder")?;
            let whole = |k: &str| a.opt.get(k).map(|v| v.parse::<u32>().map_err(|_| format!("--{k}: '{v}' is not a whole number"))).transpose();
            let o = niches::NichesOpt { seed: whole("seed")?, generation: whole("checkpoint")?, lives: a.get("lives", 4)?, threads: a.get("threads", 0)?, lines: whole("lines")? };
            let (v, text) = niches::niches(&dir, &o)?;
            save(a, &v)?;
            Ok((v, text))
        }
        "fisher" => {
            let (x, y) = (learners::ratio(&a.pos.get(1).cloned().unwrap_or_default())?, learners::ratio(&a.pos.get(2).cloned().unwrap_or_default())?);
            let p = learners::fisher(x.0, x.1, y.0, y.1);
            Ok((json!({ "a": x.0, "n": x.1, "b": y.0, "m": y.1, "p_two_sided": p }), format!("{}/{} against {}/{}: two-sided Fisher exact p = {}", x.0, x.1, y.0, y.1, if p < 1e-3 { format!("{p:.2e}") } else { format!("{p:.4}") })))
        }
        "rank" => {
            let (x, y) = (learners::numbers(&a.pos.get(1).cloned().unwrap_or_default())?, learners::numbers(&a.pos.get(2).cloned().unwrap_or_default())?);
            let (rho, p, exact) = learners::spearman(&x, &y)?;
            let how = if exact { "exact over every ordering" } else { "from 200,000 random orderings" };
            Ok((json!({ "x": x, "y": y, "pairs": x.len(), "spearman_rho": rho, "p_two_sided": p, "p_exact": exact }), format!("{} pairs: Spearman rank correlation {rho:+.3}, two-sided p = {p:.4} ({how})", x.len())))
        }
        "help" | "--help" | "-h" => Ok((json!({ "help": HELP }), HELP.to_string())),
        other => Err(format!("unknown command '{other}'. Try: em --help")),
    }
}

fn ok(b: bool) -> &'static str {
    if b { "ok" } else { "FAIL" }
}

/// The whole `em` command line: read the arguments, do the command, print
/// the reply. A program that adds its own brain calls this after
/// `em_engine::brain::register`.
pub fn run() {
    store::stop_on_panic();
    let a = Args::parse(std::env::args().skip(1));
    let json = a.has("json");
    if a.has("help") {
        println!("{HELP}");
        return;
    }
    if a.has("version") {
        if json {
            println!("{}", json!({ "version": env!("CARGO_PKG_VERSION"), "engine_version": ENGINE_VERSION }));
        } else {
            println!("em {} ({ENGINE_VERSION})", env!("CARGO_PKG_VERSION"));
        }
        return;
    }
    match a.mistake().map_or_else(|| command(&a), Err) {
        Ok((v, text)) => {
            if json {
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            } else if !text.is_empty() {
                println!("{text}");
            }
            let failed = v.get("calibration").is_some_and(|c| c["pass"] == false) || v.get("pass").is_some_and(|p| p == false);
            std::process::exit(failed as i32);
        }
        Err(e) => {
            if json {
                println!("{}", json!({ "error": e }));
            } else {
                eprintln!("error: {e}");
            }
            std::process::exit(1);
        }
    }
}

/// What `em probe train` and `em probe calibrate` say of a start of
/// varied age.
const VARIED_TEXT: &str = "Before its trials a creature lives a life in the arena, with food shown for 2 ticks and hidden for 8 at a place drawn for each showing, and nothing to eat. Each trial, or each set of trials that are scored against one another, starts from its brain as it was at an age drawn afresh for the creature. In every generation the ages are zero, a newborn, and seven drawn between 1 tick and varied_age. A brain with no memory scores what it scores from birth.";

/// The start the flags ask for, put where the battery reads it.
fn take_start(a: &Args, cfg: &mut Config) -> Result<(), String> {
    if a.has("lived") && a.has("varied-age") {
        return Err("--lived and --varied-age are two starts for the same trials. Give one".into());
    }
    if a.has("lived") {
        cfg.probe.lived = true;
        cfg.probe.varied_age = 0;
    }
    if a.has("varied-age") {
        let n = a.get("varied-age", 0u32)?;
        if n == 0 || n > 100_000 {
            return Err("--varied-age takes the oldest age in ticks, from 1 to 100000".into());
        }
        cfg.probe.varied_age = n;
        cfg.probe.lived = false;
    }
    Ok(())
}

/// Probes of the battery on every creature of a population: a checkpoint
/// of a run, the population a run started from, or genomes from a file.
fn score_battery(a: &Args, cfg: &Arc<Config>, run: &Run, list: &str, seed: u32, from: String, good_food: u8) -> Result<(Value, String), String> {
    use em_engine::battery::{Battery, Start, PROBES};
    use em_engine::config::LIVED_PROBES;
    let names: Vec<&str> = list.split(',').map(str::trim).collect();
    let mut on = [false; PROBES.len()];
    for n in &names {
        let k = PROBES.iter().position(|p| p == n).ok_or_else(|| format!("--probe takes a list of {}. Got '{n}'. Without --probe the learning probe is run", PROBES.join(", ")))?;
        on[k] = true;
    }
    if a.has("probe-version") {
        return Err("--probe-version chooses between the two learning probes, which --probe does not run".into());
    }
    let mut b = Battery::with_all(cfg, run.brain.as_ref(), run.n, on);
    // The start, whatever the run's own config says: a lived one for the
    // six probes that can have one, a varied age, or one age.
    if [a.has("lived"), a.has("varied-age"), a.has("age")].iter().filter(|x| **x).count() > 1 {
        return Err("--lived, --varied-age and --age are starts for the same trials. Give one".into());
    }
    let any_six = names.iter().any(|n| LIVED_PROBES.contains(n));
    if a.has("lived") && !any_six {
        return Err(format!("--lived gives a lived start to {}, and none of them is in --probe. The side probe always has one", LIVED_PROBES.join(", ")));
    }
    if a.has("lived") {
        b.start = Start::Lived;
    } else if a.has("varied-age") {
        let n = a.get("varied-age", 0u32)?;
        if n == 0 || n > 100_000 {
            return Err("--varied-age takes the oldest age in ticks, from 1 to 100000".into());
        }
        b.start = Start::Varied(n);
    } else if a.has("age") {
        let n = a.get("age", 0u32)?;
        if n > 100_000 {
            return Err("--age takes an age in ticks, at most 100000".into());
        }
        b.start = Start::Age(n);
    }
    // Plasticity off in a part of the probes, to see what the weights that
    // change in life were doing.
    match a.opt.get("plasticity-off").map(String::as_str) {
        None => {}
        Some("life") => {
            if b.start == Start::Newborn && !names.contains(&"side") {
                return Err("--plasticity-off life switches plasticity off in the life before the trials, and from birth there is none. Give --lived, --varied-age or --age, or name the side probe, which always has a life".into());
            }
            b.plasticity_off = Some(em_engine::battery::PlasticityOff::Life);
        }
        Some("trials") => b.plasticity_off = Some(em_engine::battery::PlasticityOff::Trials),
        Some(other) => return Err(format!("--plasticity-off takes life (off in the life before the trials and on in them) or trials (off in the trials only). Got '{other}'")),
    }
    // The food the side probe shows, and the life before the trials of
    // every probe: for a run the food that is good in the generation, as
    // in the run's log, and for a population in a file type 0.
    b.cue = good_food;
    b.run(run.brain.as_ref(), &run.genomes, run.gen_key().derive(em_engine::key::tag::PROBE).derive(1));
    let s = b.score();
    let mut v = json!({ "probes": names, "seed": seed, "generation": run.gen, "checkpoint": from, "population": run.n, "good_food": good_food, "score": s });
    let mut how = String::new();
    match b.start {
        Start::Lived if any_six => {
            v["lived"] = json!(true);
            how = ", lived start".into();
        }
        Start::Varied(n) => {
            v["start"] = json!("varied");
            v["varied_age"] = json!(n);
            v["ages"] = json!(b.ages());
            how = format!(", start of varied age, ages {:?}", b.ages());
        }
        Start::Age(n) => {
            v["start"] = json!("age");
            v["age"] = json!(n);
            how = format!(", every trial from age {n}");
        }
        _ => {}
    }
    if let Some(off) = a.opt.get("plasticity-off") {
        v["plasticity_off"] = json!(off);
        v["plastic"] = json!(!run.brain.layout().rates.is_empty());
        how = format!("{how}, plasticity off in the {}", if off == "life" { "life before the trials" } else { "trials" });
    }
    let text = format!("seed {seed} generation {}, {} creatures, probes {}{how}\n{}", run.gen, run.n, names.join(", "), serde_json::to_string_pretty(&s).map_err(|e| e.to_string())?);
    Ok((v, text))
}

/// `em probe train` with a list of probes. A creature is probed on each of
/// them in every generation and selected on one number made of its scores.
fn train_many(a: &Args, mut cfg: Config, list: &str) -> Result<(Value, String), String> {
    use em_engine::battery::{self, Combine, ReversalRule};
    let names: Vec<&str> = list.split(',').map(str::trim).collect();
    // A name can carry a start of its own, as in memory@lived.
    let bases: Vec<&str> = names.iter().map(|n| n.split('@').next().unwrap_or(n)).collect();
    for (i, n) in names.iter().enumerate() {
        if !battery::TRAINABLE.contains(&bases[i]) {
            return Err(format!("--probe takes {}, or a list of them with commas between. A probe of the battery can be given a start of its own, as in memory@lived, memory@varied or memory@newborn. Got '{n}'", battery::TRAINABLE.join(", ")));
        }
        if names[..i].contains(n) {
            return Err(format!("--probe names '{n}' twice"));
        }
    }
    let combine = match a.opt.get("combine").map(String::as_str) {
        None | Some("min") => Combine::Min,
        Some("mean") => Combine::Mean,
        Some("rank") => Combine::Rank,
        Some(other) => return Err(format!("--combine takes min (the default), mean or rank. Got '{other}'")),
    };
    let rule = match a.opt.get("fitness").map(String::as_str) {
        None | Some("learned-then-reversed") => ReversalRule::LearnedThenReversed,
        Some("index") => ReversalRule::Index,
        Some(other) => return Err(format!("--fitness takes learned-then-reversed (the default) or index. Got '{other}'")),
    };
    if a.has("fitness") && !bases.contains(&"reversal") {
        return Err("--fitness chooses the rule for reversal, which is not in the list".into());
    }
    if a.has("probe-version") && !bases.contains(&"learning") {
        return Err("--probe-version chooses between the two learning probes, and learning is not in the list".into());
    }
    cfg.probe.version = a.get("probe-version", cfg.probe.version)?;
    cfg.validate()?;
    let can_live = bases.iter().any(|n| em_engine::config::LIVED_PROBES.contains(n));
    if a.has("lived") && !can_live {
        return Err(format!("--lived gives a lived start to {}, and none of them is in the list", em_engine::config::LIVED_PROBES.join(", ")));
    }
    if a.has("varied-age") && bases.iter().all(|n| *n == "learning") {
        return Err("--varied-age gives a start of varied age to the probes of the battery, and none of them is in the list".into());
    }
    let file_hash = cfg.hash().hex();
    take_start(a, &mut cfg)?;
    let lived = cfg.probe.lived && can_live;
    // The start of each probe named, for the reply.
    let bound = if cfg.probe.varied_age > 0 { cfg.probe.varied_age } else { battery::VARIED_BOUND };
    let start_of = |i: usize| -> &str {
        let n: &str = names[i];
        match (bases[i], n.split_once('@').map(|x| x.1)) {
            ("learning", _) => "newborn",
            ("side", Some("newborn")) | ("side", Some("lived")) => "lived",
            (_, Some(at)) => at,
            (_, None) if cfg.probe.varied_age > 0 => "varied",
            ("side", None) => "lived",
            (_, None) if cfg.probe.lived => "lived",
            _ => "newborn",
        }
    };
    let starts: serde_json::Map<String, Value> = (0..names.len()).map(|i| (names[i].to_string(), json!(start_of(i)))).collect();
    let any_varied = starts.values().any(|s| s == "varied");
    let say_starts = any_varied || names.iter().any(|n| n.contains('@'));
    let gens = a.get("generations", 200)?;
    if gens == 0 {
        return Err("--generations must be at least 1".into());
    }
    let quiet = a.has("quiet");
    let seed = a.get("seed", 0u32)?;
    let combine_name = match combine {
        Combine::Min => "min",
        Combine::Mean => "mean",
        Combine::Rank => "rank",
    };
    let (rows, trained) = battery::train_many(&cfg, &names, rule, combine, seed, gens, |r| {
        if !quiet && (r.generation % 10 == 0 || r.generation + 1 == gens) {
            let each: Vec<String> = r.own.iter().map(|o| format!("{} {:+.2}", o.probe, o.mean)).collect();
            eprintln!("gen {:>4}  {combine_name} best {:+.3} mean {:+.3}  smallest best {:+.3}  means: {}", r.generation, r.fitness.best, r.fitness.mean, r.smallest.best, each.join(" "));
        }
    })?;
    if let Some(path) = a.opt.get("save") {
        let body = em_engine::body::Body::new(&cfg);
        let g = em_engine::brain::build(&cfg, &body.layout).layout().genome_len;
        store::write_genomes(Path::new(path), g, &trained)?;
    }
    let tail = &rows[rows.len() - (rows.len() / 10).max(1)..];
    let last_tenth = |of: &dyn Fn(&battery::ManyRow) -> f64| {
        let mut v: Vec<f64> = tail.iter().map(of).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let scale = |n: &str| match n {
        "learning" => "its learning index, with the graded shift to break ties",
        "memory" => "its memory index, the mean of its score at the three delays",
        "reversal" if rule == ReversalRule::Index => "its reversal index alone, the older rule",
        "reversal" => "the smaller of its reversal index and its score before the swap, with the mean of the two to break ties",
        "detour" => "its detour success, with its detour efficiency to break ties",
        "homing" => "its homing index, with the share of its trials that ended back at the start to break ties",
        "detour2" => "its detour-v2 index, with the share of all its trials in which it reached the food to break ties",
        "side" => "its side index, with nothing to break ties",
        _ => "its homing-v2 index, with the plain share of the way home to break ties",
    };
    let scales: serde_json::Map<String, Value> = (0..names.len()).map(|i| (names[i].to_string(), json!(scale(bases[i])))).collect();
    let how = match combine {
        Combine::Min => "A creature is selected on the smallest of its scores on the probes named, each on its own scale. The mean of its scores breaks ties, at a thousandth of its size.",
        Combine::Mean => "A creature is selected on the mean of its scores on the probes named, each on its own scale.",
        Combine::Rank => "A creature is selected on the smallest of its ranks. On each probe the creatures of the generation are ranked from 0, the lowest score, to 1, the highest, and creatures with the same score share the middle of their places. The mean of its ranks breaks ties, at a thousandth of its size. No scale of a probe enters, so a probe with a low ceiling weighs as much as one with a high ceiling.",
    };
    let mut v = json!({
        "engine_version": ENGINE_VERSION, "probes": names, "combine": combine_name, "architecture": cfg.brain.architecture, "config_hash": file_hash,
        "seed": seed, "generations": gens, "population": cfg.population,
        "definitions": {
            "fitness": how,
            "scores": scales,
            "each_score": "A creature's score on a probe is what the training on that probe alone selects on. A tie on a probe is broken as there, at a thousandth of its size. Every creature is probed on every probe named in every generation.",
            "rows": "fitness is the best, mean and median over the creatures of what they were ranked on, without the terms that break ties. smallest and average are the same of the smallest and of the mean of a creature's scores, whatever the rule, so runs by different rules can be laid side by side. With min, fitness and smallest differ only by the ties broken inside a probe. own has, for each probe named, the best, mean and median of the single creatures' scores on it and of_first, the score of the creature ranked first.",
            "score": "The battery's score of the whole population in that generation, under the names em probe calibrate uses, with the controls of each probe. The measures of probes that were not named are empty. learning is the learning probe's score of the population, as em probe score gives it.",
        },
        "final": rows.last(),
        "final_fitness_median_last_tenth": last_tenth(&|r| r.fitness.median),
        "final_smallest_median_last_tenth": last_tenth(&|r| r.smallest.median),
        "rows": rows,
    });
    if say_starts {
        v["starts"] = Value::Object(starts);
        v["definitions"]["starts"] = json!("Where the trials of each probe named start from. newborn is from birth. lived is from the brain as the side probe's short life left it, which the side probe always has. varied is from the brain at an age drawn afresh for the creature and the trial. A name with no start of its own has the start the command and the config give. score is the battery's score of the population for the probes with that usual start, and score_by_start has one entry for each other start.");
        if any_varied {
            v["varied_age"] = json!(bound);
            v["definitions"]["varied"] = json!(VARIED_TEXT);
        }
    }
    if bases.contains(&"learning") {
        v["learning_probe"] = json!(if cfg.probe.version == 2 { em_engine::probe2::VERSION } else { probe::VERSION });
    }
    if lived {
        v["lived"] = json!(true);
        v["definitions"]["lived"] = json!("Every trial of memory, reversal, detour, homing, detour2 and homing2 starts from the brain as a short life left it, not from a newborn brain. The life is the side probe's: ten turns of shown and hidden food in the arena, with nothing to eat. The learning probe starts from birth as always.");
    }
    if bases.contains(&"reversal") {
        v["reversal_fitness"] = json!(if rule == ReversalRule::Index { "index" } else { "learned-then-reversed" });
    }
    save(a, &v)?;
    let l = rows.last().ok_or("no generations")?;
    let each: Vec<String> = l.own.iter().map(|o| format!("{} {:+.3}", o.probe, o.mean)).collect();
    Ok((v, format!("{} trained on {} by {combine_name} for {gens} generations: fitness best {:+.3}, mean {:+.3}. Population means: {}", cfg.brain.architecture, names.join(", "), l.fitness.best, l.fitness.mean, each.join(", "))))
}


/// The learning probe for `em probe score` and `em probe lesion`. This is
/// learning-v2 unless `--probe-version 1` asks for the old one, whatever the
/// run logged, because v2 is the better instrument. The other three options
/// (`--v1-bad`, `--v1-delay` and `--rounds`) change the probe itself and are
/// only for testing it.
fn learning_probe(a: &Args, cfg: &Config, run: &Run) -> Result<probe::Learning, String> {
    let version = a.get("probe-version", 2)?;
    if !(1..=2).contains(&version) {
        return Err("--probe-version must be 1 or 2".into());
    }
    let mut p = probe::Learning::new(cfg, run.brain.as_ref(), run.n, version);
    match &mut p {
        probe::Learning::V1(p) => {
            if a.opt.get("v1-bad").is_some_and(|v| v == "ramped") {
                p.bad = Some((cfg.bad_bite_at(run.gen) * 1e6).round() as i64);
            }
            p.delay = a.get("v1-delay", p.delay)?;
        }
        probe::Learning::V2(p) => p.rounds = a.get("rounds", p.rounds)?,
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Args {
        Args::parse(s.split_whitespace().map(String::from))
    }

    #[test]
    fn a_mistyped_option_is_refused_and_named() {
        for ok in [
            "run a.yaml --seeds 0..3 --stop-at 4 --out x --quiet --json",
            "sweep s.yaml --dry-run",
            "probe score runs/x --probe memory,side --checkpoint 0 --lived --json",
            "rank -0.1,0.2 0.3,-0.4",
            "converge --from a.json --summary",
            "label runs/x --note --strange-but-a-note",
            "trash --empty yes",
        ] {
            assert_eq!(args(ok).mistake(), None, "{ok}");
        }
        for (wrong, says) in [
            ("run a.yaml --sedes 1", "'--sedes'"),
            ("run a.yaml --dry-run", "'--dry-run'"),
            ("run a.yaml -seeds 1", "'-seeds'"),
            ("report runs/x --seed 9", "'--seed'"),
            ("probe lesion runs/x --checkpoint 4", "em probe lesion has no option '--checkpoint'"),
            ("run a.yaml --out", "--out wants a value"),
            ("run a.yaml --out --json", "--out wants a value"),
            ("sweep s.yaml --seeds --dry-run", "--seeds wants a value"),
        ] {
            let said = args(wrong).mistake().unwrap_or_else(|| panic!("'{wrong}' was accepted"));
            assert!(said.contains(says), "{wrong}: {said}");
        }
    }

    #[test]
    fn every_option_the_help_names_is_on_a_list() {
        let known: Vec<&str> = OPTIONS.iter().flat_map(|o| o.1.split(' ')).chain(EVERY.split(' ')).collect();
        for word in HELP.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
            if let Some(name) = word.strip_prefix("--") {
                assert!(known.contains(&name), "--{name} is in the help and on no list");
            }
        }
        for flag in FLAGS {
            assert!(known.contains(&flag), "--{flag} stands alone and is on no list");
        }
    }
}
