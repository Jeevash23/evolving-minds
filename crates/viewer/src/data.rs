//! What the app shows about runs on disk. Everything here is read by a
//! background thread, so the window never waits for a file.

use em_engine::runner::{self, Status};
use em_engine::{store, Config};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

/// Columns of generations.parquet that the run screen plots.
pub const SERIES: [(&str, &str); 45] = [
    ("foraging", "foraging  mean net energy from food per creature"),
    ("survivors", "survivors  creatures alive at the end of life"),
    ("population", "alive  creatures alive at the end of each epoch"),
    ("learning_index_mean", "learning index  shift in preference after a pairing (probe)"),
    ("innate_bias_mean", "innate bias  preference for cue 0 before any experience (probe)"),
    ("memory_index_mean", "memory index  goes back to where food was shown (probe)"),
    ("reversal_index_mean", "reversal index  follows the good food after it swaps (probe)"),
    ("detour_success_mean", "detour success  reaches food behind an unseen barrier (probe)"),
    ("homing_index_mean", "homing index  gets back to its start after going out to food (probe)"),
    ("detour_open_success_mean", "detour, no barrier  reaches the same food with nothing in the way (probe control)"),
    ("detour_efficiency_mean", "detour efficiency  shortest way round over the way taken (probe control)"),
    ("homing_success_mean", "homing success  ends back at its start (probe control)"),
    ("homing_outbound_mean", "homing outbound  reached both foods, so had a way home to find (probe control)"),
    ("detour2_index_mean", "detour-v2 index  goes round the side that was open before, without bumping first (probe)"),
    ("detour2_found_mean", "detour-v2 found  found the way round in the first trial (probe control)"),
    ("detour2_success_mean", "detour-v2 success  reached the food in the later trials (probe control)"),
    ("homing2_index_mean", "homing-v2 index  way home covered beyond one path whatever the trial (probe)"),
    ("homing2_share_mean", "homing-v2 share  plain share of the way home (probe control)"),
    ("homing2_success_mean", "homing-v2 success  ends back at the start (probe control)"),
    ("homing2_outbound_mean", "homing-v2 outbound  reached all three foods (probe control)"),
    ("reversal_before_swap_mean", "reversal before the swap  prefers the first good cue at the first test (probe control)"),
    ("food_hidden_bites_share", "bites in the dark  share of bites taken while food was hidden"),
    ("nest_bitten_near_share", "bitten at home  share of the energy bitten within the nest radius"),
    ("side_index_mean", "side index  goes to the side the food was on, against the mirrored point (probe)"),
    ("side_delay_1_mean", "side index, delay 1  moves on the first tick of the dark (probe)"),
    ("side_delay_3_mean", "side index, delay 3  held 2 ticks into the dark (probe)"),
    ("side_delay_5_mean", "side index, delay 5  held 4 ticks into the dark (probe)"),
    ("side_delay_9_mean", "side index, delay 9  held 8 ticks into the dark (probe)"),
    ("side_other_mean", "side index, other food  the same with a food that is not the good one (probe control)"),
    ("side_moved_mean", "side moved  share of trials in which it left its place (probe control)"),
    ("caught", "caught  creatures taken by predators"),
    ("neighbours", "neighbours  others within 2 units of each creature: how clumped they are"),
    ("synapses_used", "synapses in use  share of the brain kept"),
    ("diet_mean", "diet  mean share of food type 0 a creature can digest"),
    ("diet_spread", "diet spread  how far diets differ between creatures"),
    ("diet_share_0", "diet 0  mean share of food type 0 a creature can digest"),
    ("diet_share_1", "diet 1  mean share of food type 1 a creature can digest"),
    ("diet_share_2", "diet 2  mean share of food type 2 a creature can digest"),
    ("diet_share_3", "diet 3  mean share of food type 3 a creature can digest"),
    ("predators_alive", "predators  alive at the end of each epoch"),
    ("predator_births", "predator births  in each epoch"),
    ("predator_mean_energy", "predator energy  mean over the predators alive"),
    ("units_mean", "units  mean number of units in a brain that can grow"),
    // The openness panel. These two are not columns of the log. They come
    // from `em openness`, which reads the run's lineage (see `openness`).
    (LASTING, "lasting lines  creatures of each step whose line is still alive some steps later (em openness)"),
    (ANCESTOR, "common ancestor  how many steps back the ancestor of everyone alive was born (em openness)"),
];

const LASTING: &str = "openness:persistent";
const ANCESTOR: &str = "openness:coalescence_depth";

/// The steps a line must last to count in the openness panel: 10, or a
/// tenth of a short run.
pub fn openness_window(generations: u32) -> u32 {
    (generations / 10).clamp(1, 10)
}

/// The two series of the openness panel for every seed of a run, from `em
/// openness`. The app has no copy of those measures. It asks the command,
/// which sits beside this program, so the two cannot disagree. Only runs
/// that kept a lineage, full or compact, are asked about. Living a seed
/// again is left to the command line. Returns the series by seed, or why
/// there are none.
fn openness(dir: &Path, seeds: &[u32], window: u32) -> Result<Vec<(u32, Vec<f64>, Vec<f64>)>, String> {
    let kept = seeds.iter().any(|&s| {
        let d = runner::seed_dir(dir, s);
        d.join("lineage.parquet").is_file() || store::compact_path(&d).is_file() || store::relived_path(&d).is_file()
    });
    if !kept {
        return Err("This run kept no lineage, so there are no lasting lines to draw. em relive rebuilds and stores it".into());
    }
    let em = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("em"))).filter(|p| p.is_file()).ok_or("the em program is not beside the app")?;
    let out = Command::new(em).arg("openness").arg(dir).args(["--window", &window.to_string(), "--json", "--quiet"]).output().map_err(|e| e.to_string())?;
    let reply: serde_json::Value = serde_json::from_slice(&out.stdout).map_err(|e| format!("em openness: {e}"))?;
    if let Some(e) = reply["error"].as_str() {
        return Err(e.to_string());
    }
    let floats = |v: &serde_json::Value| v.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect::<Vec<f64>>()).unwrap_or_default();
    Ok(reply["seeds"].as_array().into_iter().flatten().map(|s| (s["seed"].as_u64().unwrap_or(0) as u32, floats(&s["series"]["persistent"]), floats(&s["series"]["coalescence_depth"]))).collect())
}

static RUNS: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
static CONVERGE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Read the converge reply of the open sweep from this file instead of
/// `NAME.converge.json` beside the sweep's manifest.
pub fn set_converge_file(file: PathBuf) {
    let _ = CONVERGE.set(file);
}

/// Where the converge reply of a sweep is looked for.
pub fn converge_file(root: &Path, name: &str) -> PathBuf {
    CONVERGE.get().cloned().unwrap_or_else(|| runs_dir(root).join(format!("{name}.converge.json")))
}

/// How alike the seeds of one cell ended, from an `em converge` reply.
#[derive(Clone, Default)]
pub struct Alike {
    pub populations: u64,
    pub choosers: u64,
    /// Share of pairs of seeds with the same verdict in the home test.
    pub verdict_agreement: f64,
    /// Share of pairs with the same solution, which is a verdict with the
    /// set of brain parts it needs, and the effective number of solutions.
    pub solution_agreement: f64,
    pub solutions: f64,
    pub commonest: String,
    pub commonest_share: f64,
    /// Convergence index of born wiring over all pairs, and their distance.
    pub wiring: f64,
    pub wiring_distance: f64,
    /// The worst approach share of every seed, the number behind the verdict.
    pub shares: Vec<f64>,
    /// Whether the reply compared its populations by the old verdict. The
    /// solutions and the wiring of chooser pairs follow the reply's rule.
    pub by_old_rule: bool,
}

impl Alike {
    /// Choosers among the seeds by a line on the worst approach share,
    /// and the share of pairs of seeds on the same side of it. Both
    /// verdicts can be read off any reply this way, whichever it led with.
    pub fn by_line(&self, line: f64) -> (u64, f64) {
        if self.shares.is_empty() {
            // A reply with no list of populations: only what it counted itself.
            return (self.choosers, self.verdict_agreement);
        }
        let (n, k) = (self.shares.len() as u64, self.shares.iter().filter(|&&x| x > line).count() as u64);
        let pairs = |m: u64| m * m.saturating_sub(1) / 2;
        (k, if n < 2 { f64::NAN } else { (pairs(k) + pairs(n - k)) as f64 / pairs(n) as f64 })
    }
}

/// The cells of a converge reply, by the name of each cell's run folder.
pub(crate) fn load_converge(file: &Path) -> Option<std::collections::HashMap<String, Alike>> {
    let reply: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()?;
    let f = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN);
    let mut out = std::collections::HashMap::new();
    for cell in reply["cells"].as_array()? {
        let folder = Path::new(cell["run_dir"].as_str()?).file_name()?.to_string_lossy().to_string();
        let shares = reply["populations"].as_array().map(|p| p.iter().filter(|x| x["cell"] == cell["cell"]).map(|x| f(&x["behaviour"]["worst_approach_share"])).filter(|x| !x.is_nan()).collect()).unwrap_or_default();
        out.insert(folder, Alike {
            populations: cell["populations"].as_u64().unwrap_or(0),
            choosers: cell["choosers"].as_u64().unwrap_or(0),
            verdict_agreement: f(&cell["verdict"]["pair_agreement"]),
            solution_agreement: f(&cell["solutions"]["pair_agreement"]),
            solutions: f(&cell["solutions"]["effective_number"]),
            commonest: cell["solutions"]["commonest"].as_str().unwrap_or("").to_string(),
            commonest_share: f(&cell["solutions"]["commonest_share"]),
            wiring: f(&cell["all_pairs"]["wiring"]["total"]["convergence_index"]),
            wiring_distance: f(&cell["all_pairs"]["wiring"]["total"]["distance"]),
            shares,
            // A reply made before the stricter verdict led says nothing, and used the old one.
            by_old_rule: reply["lead"].as_str() != Some("strict"),
        });
    }
    Some(out)
}

/// Look for runs in this folder instead of `runs/` in the project. Sweeps
/// are often written elsewhere, for example to memory under /tmp when the
/// disk is short.
pub fn set_runs_dir(dir: PathBuf) {
    let _ = RUNS.set(dir);
}

/// Where runs live: the folder given with `--runs`, or `runs/` in the project.
pub fn runs_dir(root: &Path) -> PathBuf {
    RUNS.get().cloned().unwrap_or_else(|| root.join("runs"))
}

/// What a person has attached to a run: a display name, a note, a pin.
/// It lives in `label.json` in the run folder. It is not one of the run's
/// reproducible outputs, and the folder itself is never renamed, because
/// its name carries the config hash.
#[derive(Clone, Default, PartialEq)]
pub struct Label {
    pub name: String,
    pub note: String,
    pub pinned: bool,
}

pub fn read_label(dir: &Path) -> Label {
    let Ok(text) = std::fs::read_to_string(dir.join("label.json")) else { return Label::default() };
    let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    Label { name: v["name"].as_str().unwrap_or("").to_string(), note: v["note"].as_str().unwrap_or("").to_string(), pinned: v["pinned"].as_bool().unwrap_or(false) }
}

pub fn write_label(dir: &Path, label: &Label) -> Result<(), String> {
    let path = dir.join("label.json");
    if *label == Label::default() {
        let _ = std::fs::remove_file(&path);
        return Ok(());
    }
    let v = serde_json::json!({ "name": label.name, "note": label.note, "pinned": label.pinned });
    store::write_atomic(&path, serde_json::to_string_pretty(&v).unwrap().as_bytes())
}

/// Move a run to the trash: `runs/.trash/`. It is a rename, so it can be
/// undone. Returns where it went.
pub fn trash_run(dir: &Path) -> Result<PathBuf, String> {
    let (parent, name) = (dir.parent().ok_or("run has no parent folder")?, dir.file_name().ok_or("run has no name")?);
    let bin = parent.join(".trash");
    std::fs::create_dir_all(&bin).map_err(|e| format!("{}: {e}", bin.display()))?;
    let mut to = bin.join(name);
    let mut n = 2;
    while to.exists() {
        to = bin.join(format!("{}.{n}", name.to_string_lossy()));
        n += 1;
    }
    std::fs::rename(dir, &to).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(to)
}

/// Move a trashed run back among the runs.
pub fn restore_run(trashed: &Path) -> Result<PathBuf, String> {
    let bin = trashed.parent().filter(|p| p.file_name().is_some_and(|n| n == ".trash")).ok_or("not in the trash")?;
    let name = trashed.file_name().ok_or("no name")?.to_string_lossy().to_string();
    // A second copy in the trash was given a ".2" ending: drop it again.
    let plain = match name.rsplit_once('.') {
        Some((head, tail)) if tail.parse::<u32>().is_ok() => head.to_string(),
        _ => name,
    };
    let to = bin.parent().ok_or("no runs folder")?.join(plain);
    if to.exists() {
        return Err(format!("{} already exists among the runs", to.display()));
    }
    std::fs::rename(trashed, &to).map_err(|e| format!("{}: {e}", trashed.display()))?;
    Ok(to)
}

/// Delete a trashed run for good. Only ever touches the trash folder.
pub fn delete_for_good(trashed: &Path) -> Result<(), String> {
    if !trashed.parent().is_some_and(|p| p.file_name().is_some_and(|n| n == ".trash")) {
        return Err("only runs in the trash can be deleted for good".into());
    }
    std::fs::remove_dir_all(trashed).map_err(|e| format!("{}: {e}", trashed.display()))
}

pub fn list_trash(root: &Path) -> Vec<(PathBuf, String, String)> {
    let mut v: Vec<(PathBuf, String, String)> = std::fs::read_dir(runs_dir(root).join(".trash"))
        .map(|d| d.flatten().filter(|e| e.path().is_dir()).map(|e| (e.path(), e.file_name().to_string_lossy().to_string(), read_label(&e.path()).name)).collect())
        .unwrap_or_default();
    v.sort();
    v
}

/// Which sweep each run folder belongs to, and its settings there. Cells
/// are known by folder name, which carries the config hash, so a project
/// that was moved or copied still finds them.
fn sweep_cells(root: &Path) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir(runs_dir(root)) else { return out };
    for e in dir.flatten() {
        let p = e.path();
        if !p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".sweep.json")) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&p) else { continue };
        let Ok(sweep) = serde_json::from_str::<em_engine::sweep::Sweep>(&text) else { continue };
        for cell in &sweep.cells {
            let Some(d) = Path::new(&cell.run_dir).file_name().map(|n| n.to_string_lossy().to_string()) else { continue };
            let what: Vec<String> = cell.settings.iter().map(|(k, v)| format!("{} {}", k.rsplit('.').next().unwrap_or(k).replace('_', " "), v.rsplit('/').next().unwrap_or(v))).collect();
            out.push((d, sweep.name.clone(), what.join("  ·  ")));
        }
    }
    out
}

pub struct RunInfo {
    pub dir: PathBuf,
    pub name: String,
    pub label: Label,
    /// The sweep this run is a cell of, and its settings there.
    pub sweep: Option<(String, String)>,
    /// The highest seed number the run has, for adding more.
    pub last_seed: u32,
    pub status: Option<Status>,
    pub error: Option<String>,
    pub arch: String,
    /// Ecological mode: no generations, only epochs of a continuing world.
    pub eco: bool,
    /// A run process is at work on this folder right now.
    pub active: bool,
    pub unit: String,
    pub modified: SystemTime,
}

/// The name to show for a run: its label if it has one, else the folder
/// name without its hash.
pub fn title<'a>(folder: &'a str, label: &'a Label) -> &'a str {
    if !label.name.is_empty() {
        return &label.name;
    }
    match folder.rsplit_once('-') {
        Some((head, tail)) if tail.len() == 12 && tail.chars().all(|c| c.is_ascii_hexdigit()) => head,
        _ => folder,
    }
}

impl RunInfo {
    /// (generations done, generations wanted) summed over seeds.
    pub fn progress(&self) -> (u64, u64) {
        match &self.status {
            Some(s) => (s.seeds.iter().map(|p| p.generation as u64).sum(), s.generations as u64 * s.seeds_total as u64),
            None => (0, 0),
        }
    }
    pub fn complete(&self) -> bool {
        self.status.as_ref().is_some_and(|s| s.seeds_total > 0 && s.seeds_complete == s.seeds_total)
    }
}

pub struct SeedData {
    pub seed: u32,
    /// One vector per entry of `SERIES`, one value per generation.
    pub series: Vec<Vec<f64>>,
    /// Generations that have a replay file.
    pub replays: Vec<u32>,
}

pub struct RunData {
    pub dir: PathBuf,
    stamp: u64,
    pub yaml: String,
    pub seeds: Vec<SeedData>,
    /// Which entries of `SERIES` have something to show in this run.
    pub shown: Vec<usize>,
    /// Mean over seeds, per series and generation.
    pub mean: Vec<Vec<f64>>,
    pub generations: usize,
    /// The window of the openness panel, in steps, and why the panel is
    /// empty when it is.
    pub window: u32,
    pub openness_note: Option<String>,
}

pub struct TreeNode {
    pub gen: u32,
    /// The creature's slot in its generation.
    pub slot: u32,
    pub y: f32,
    pub parent: i32,
    pub root: u32,
}

/// The ancestry of the last logged generation: every creature that still
/// has descendants there, linked to its parent.
pub struct Tree {
    pub dir: PathBuf,
    pub seed: u32,
    stamp: u64,
    pub population: usize,
    pub generations: usize,
    pub nodes: Vec<TreeNode>,
    /// Ancestors of the last generation alive in each generation.
    pub count: Vec<u32>,
    /// Latest generation in which a single creature is the ancestor of all.
    pub common_ancestor: Option<u32>,
    pub error: Option<String>,
}

/// One cell of a sweep, with what each of its seeds logged about itself.
pub struct SweepCell {
    /// The cell's run folder. It may not be on disk yet.
    pub dir: PathBuf,
    /// Where the cell sits on each axis of the sweep.
    pub at: Vec<usize>,
    /// Seeds the run has on disk.
    pub seeds: usize,
    /// Learning index of every seed that was probed (`runner::run_index`).
    pub index: Vec<f64>,
    /// Foraging of the same seeds, over their last five generations.
    pub foraging: Vec<f64>,
    /// How alike its seeds ended, if a converge reply holds this cell.
    pub alike: Option<Alike>,
    /// What the cell's files looked like when it was read.
    stamp: u64,
}

/// A sweep laid out over its axes, for the grid screen.
pub struct SweepData {
    pub name: String,
    stamp: u64,
    /// Seeds asked for in each cell.
    pub seeds: u32,
    /// The settings that differ between cells, slowest first, each with its
    /// values in the order the cells go through them. Settings that change
    /// together count as one axis.
    pub axes: Vec<(String, Vec<String>)>,
    pub cells: Vec<SweepCell>,
    /// The converge reply the cells' `alike` came from, if one was found.
    pub converge: Option<PathBuf>,
    /// Where one is looked for.
    pub converge_wanted: PathBuf,
}

pub use em_engine::sweep::axes as sweep_axes;

fn sweep_file(root: &Path, name: &str) -> PathBuf {
    runs_dir(root).join(format!("{name}.sweep.json"))
}

/// A stamp of the whole sweep, and one of each cell's files.
fn sweep_stamp(root: &Path, name: &str) -> (u64, Vec<u64>) {
    let file = sweep_file(root, name);
    let cells: Vec<u64> = runner::sweep_cell_names(&file).unwrap_or_default().iter().map(|n| run_stamp(&runs_dir(root).join(n))).collect();
    // A converge reply that appears or changes is read like a cell that changed.
    let whole = stamp(&file).wrapping_mul(131).wrapping_add(stamp(&converge_file(root, name)));
    (cells.iter().fold(whole, |s, c| s.wrapping_mul(131).wrapping_add(*c)), cells)
}

/// Read a sweep. Cells whose files have not changed since `before` was
/// read are taken from it, so a sweep at work costs one cell at a time and
/// not the whole grid.
fn load_sweep(root: &Path, name: &str, stamp: u64, stamps: &[u64], before: Option<&SweepData>) -> Option<SweepData> {
    let text = std::fs::read_to_string(sweep_file(root, name)).ok()?;
    let sweep: em_engine::sweep::Sweep = serde_json::from_str(&text).ok()?;
    let (axes, at) = sweep_axes(&sweep.cells);
    let wanted = converge_file(root, name);
    let alike = load_converge(&wanted);
    let alike_of = |dir: &Path| alike.as_ref().and_then(|a| a.get(dir.file_name()?.to_string_lossy().as_ref()).cloned());
    let cells = sweep
        .cells
        .iter()
        .zip(at)
        .enumerate()
        .map(|(i, (cell, at))| {
            let dir = runs_dir(root).join(Path::new(&cell.run_dir).file_name().unwrap_or_default());
            let dir = dir.canonicalize().unwrap_or(dir);
            let stamp = stamps.get(i).copied().unwrap_or(0);
            if let Some(old) = before.and_then(|b| b.cells.iter().find(|c| c.dir == dir && c.stamp == stamp)) {
                let alike = alike_of(&dir);
                return SweepCell { dir, at, seeds: old.seeds, index: old.index.clone(), foraging: old.foraging.clone(), alike, stamp };
            }
            let seeds = runner::load_run(&dir).map(|(_, m)| m.seeds).unwrap_or_default();
            let (index, foraging) = seeds.iter().filter_map(|&s| runner::run_index(&dir, s)).unzip();
            let alike = alike_of(&dir);
            SweepCell { dir, at, seeds: seeds.len(), index, foraging, alike, stamp }
        })
        .collect();
    Some(SweepData { name: name.to_string(), stamp, seeds: sweep.seeds, axes, cells, converge: alike.is_some().then(|| wanted.clone()), converge_wanted: wanted })
}

pub struct ConfigInfo {
    pub name: String,
    pub path: PathBuf,
    pub text: String,
    pub parsed: Result<Config, String>,
    /// Set for a sweep file (NAME.sweep.yaml): the grid it expands to.
    pub sweep: Option<Result<em_engine::sweep::Sweep, String>>,
}

#[derive(Default)]
pub struct Shared {
    pub runs: Vec<Arc<RunInfo>>,
    pub configs: Vec<Arc<ConfigInfo>>,
    pub want_run: Option<PathBuf>,
    pub run: Option<Arc<RunData>>,
    pub want_tree: Option<(PathBuf, u32)>,
    pub tree: Option<Arc<Tree>>,
    /// The sweep the grid screen is showing, by name.
    pub want_sweep: Option<String>,
    pub sweep: Option<Arc<SweepData>>,
    /// Runs in the trash: where, their folder name, their display name.
    pub trash: Vec<(PathBuf, String, String)>,
}

pub fn unit_name(run_dir: &Path) -> String {
    let name: String = run_dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default().chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' }).collect();
    format!("em-run-{name}")
}

fn stamp(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len() ^ m.modified().ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64))
}

fn unit_active(unit: &str) -> bool {
    Command::new("systemctl").args(["--user", "is-active", "--quiet", unit]).status().is_ok_and(|s| s.success())
}

fn scan_runs(root: &Path) -> Vec<Arc<RunInfo>> {
    let mut out = Vec::new();
    let cells = sweep_cells(root);
    let Ok(dir) = std::fs::read_dir(runs_dir(root)) else { return out };
    for e in dir.flatten() {
        // Resolve links, so a run has one name however it was reached.
        let dir = e.path().canonicalize().unwrap_or_else(|_| e.path());
        if !dir.join("manifest.json").is_file() {
            continue;
        }
        let name = dir.file_name().unwrap().to_string_lossy().to_string();
        let unit = unit_name(&dir);
        let (status, error, arch, eco) = match runner::load_run(&dir).and_then(|(cfg, _)| Ok((runner::status(&dir)?, cfg.ecological(), cfg.brain.architecture))) {
            Ok((s, eco, a)) => (Some(s), None, a, eco),
            Err(e) => (None, Some(e), String::new(), false),
        };
        // Newest progress file tells when the run last moved.
        // Not the folder's own time: a new label or note must not make an
        // old run look as if it had just moved.
        let mut modified = std::fs::metadata(dir.join("manifest.json")).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
        if let Some(s) = &status {
            for p in &s.seeds {
                if let Ok(t) = std::fs::metadata(runner::seed_dir(&dir, p.seed).join("progress.json")).and_then(|m| m.modified()) {
                    modified = modified.max(t);
                }
            }
        }
        let complete = status.as_ref().is_some_and(|s| s.seeds_complete == s.seeds_total);
        let recent = modified.elapsed().is_ok_and(|d| d.as_secs() < 12);
        // A run inside a sweep that is at work counts as running too, even
        // while it waits its turn.
        let active = !complete && error.is_none() && (unit_active(&unit) || recent || sweep_unit(root, &dir).is_some());
        let label = read_label(&dir);
        let sweep = cells.iter().find(|c| c.0 == name).map(|c| (c.1.clone(), c.2.clone()));
        let last_seed = runner::load_run(&dir).ok().and_then(|(_, m)| m.seeds.iter().copied().max()).unwrap_or(0);
        out.push(Arc::new(RunInfo { dir, name, label, sweep, last_seed, status, error, arch, eco, active, unit, modified }));
    }
    out.sort_by(|a, b| b.modified.cmp(&a.modified));
    out
}

fn scan_configs(root: &Path) -> Vec<Arc<ConfigInfo>> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir(root.join("configs")) else { return out };
    for e in dir.flatten() {
        let path = e.path();
        if path.extension().is_some_and(|x| x == "yaml" || x == "yml") {
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let name = path.file_stem().unwrap().to_string_lossy().to_string();
            let sweep = name.ends_with(".sweep").then(|| em_engine::sweep::load(&path, &runs_dir(root)));
            let parsed = if sweep.is_some() { Err("this is a sweep file".to_string()) } else { Config::from_yaml_new(&text) };
            out.push(Arc::new(ConfigInfo { name, path, text, parsed, sweep }));
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn run_stamp(dir: &Path) -> u64 {
    let mut s = stamp(&dir.join("manifest.json"));
    if let Ok(d) = std::fs::read_dir(dir) {
        for e in d.flatten() {
            s = s.wrapping_mul(31).wrapping_add(stamp(&e.path().join("generations.parquet")));
            s = s.wrapping_mul(31).wrapping_add(stamp(&e.path().join("replays")));
        }
    }
    s
}

fn load_run(dir: &Path, stamp: u64) -> Option<RunData> {
    let (cfg, manifest) = runner::load_run(dir).ok()?;
    let names: Vec<&str> = SERIES.iter().map(|s| s.0).collect();
    let mut seeds = Vec::new();
    for &seed in &manifest.seeds {
        let sdir = runner::seed_dir(dir, seed);
        let series = store::read_cols(&sdir.join("generations.parquet"), &names).unwrap_or_else(|_| vec![Vec::new(); names.len()]);
        let mut replays: Vec<u32> = std::fs::read_dir(sdir.join("replays"))
            .map(|d| d.flatten().filter_map(|e| e.file_name().to_string_lossy().strip_prefix("gen-")?.strip_suffix(".emr")?.parse().ok()).collect())
            .unwrap_or_default();
        replays.sort_unstable();
        seeds.push(SeedData { seed, series, replays });
    }
    // The openness panel: lasting lines and the depth of the common ancestor.
    let window = openness_window(cfg.generations);
    let (at_lasting, at_ancestor) = (names.iter().position(|n| *n == LASTING), names.iter().position(|n| *n == ANCESTOR));
    let mut openness_note = None;
    match openness(dir, &manifest.seeds, window) {
        Ok(rows) => {
            for (seed, lasting, ancestor) in rows {
                if let (Some(s), Some(a), Some(b)) = (seeds.iter_mut().find(|s| s.seed == seed), at_lasting, at_ancestor) {
                    s.series[a] = lasting;
                    s.series[b] = ancestor;
                }
            }
        }
        Err(e) => openness_note = Some(e),
    }
    let generations = seeds.iter().map(|s| s.series[0].len()).max().unwrap_or(0).max(1);
    let mean = (0..names.len())
        .map(|k| {
            (0..generations)
                .map(|g| {
                    let v: Vec<f64> = seeds.iter().filter_map(|s| s.series[k].get(g).copied()).filter(|x| !x.is_nan()).collect();
                    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
                })
                .collect()
        })
        .collect();
    // A plot is shown only if this run measured it. Survivors and alive
    // are the same thing seen from the two modes, so only one is shown.
    // Catches and clumping are shown when the world has predators or
    // creatures that see each other.
    let social = cfg.predators.count > 0 || cfg.body.social_vision;
    let shown: Vec<usize> = (0..names.len())
        .filter(|&k| {
            let any = seeds.iter().any(|s: &SeedData| s.series[k].iter().any(|v| !v.is_nan()));
            match names[k] {
                "survivors" => any && !cfg.ecological(),
                "population" => any && cfg.ecological(),
                "caught" | "neighbours" => any && social,
                _ => any,
            }
        })
        .collect();
    let shown = if shown.is_empty() { vec![0] } else { shown };
    Some(RunData { dir: dir.to_path_buf(), stamp, yaml: cfg.to_yaml(), seeds, shown, mean, generations, window, openness_note })
}

fn load_tree(dir: &Path, seed: u32, stamp: u64) -> Tree {
    let mut t = Tree { dir: dir.to_path_buf(), seed, stamp, population: 0, generations: 0, nodes: Vec::new(), count: Vec::new(), common_ancestor: None, error: None };
    let path = runner::seed_dir(dir, seed).join("lineage.parquet");
    let cols = match store::read_cols(&path, &["parent_id", "generation"]) {
        Ok(c) if !c[0].is_empty() => c,
        Ok(_) => {
            t.error = Some("lineage.parquet is empty".into());
            return t;
        }
        Err(_) => {
            t.error = Some("no lineage.parquet yet for this seed. It is written at each checkpoint".into());
            return t;
        }
    };
    let n = cols[1].iter().take_while(|&&g| g == 0.0).count();
    let gens = cols[0].len() / n.max(1);
    if n == 0 || gens == 0 {
        t.error = Some("lineage.parquet has no whole generation".into());
        return t;
    }
    // Parent slot of each creature, by generation.
    let parent = |g: usize, i: usize| (cols[0][g * n + i] - ((g as f64 - 1.0) * n as f64)) as usize;
    let last = gens - 1;
    let mut has = vec![false; gens * n];
    has[last * n..].fill(true);
    for g in (1..gens).rev() {
        for i in 0..n {
            if has[g * n + i] {
                has[(g - 1) * n + parent(g, i).min(n - 1)] = true;
            }
        }
    }
    let mut index = vec![-1i32; gens * n];
    let mut children: Vec<Vec<u32>> = Vec::new();
    for g in 0..gens {
        let mut c = 0;
        for i in 0..n {
            if has[g * n + i] {
                index[g * n + i] = t.nodes.len() as i32;
                let p = if g == 0 { -1 } else { index[(g - 1) * n + parent(g, i).min(n - 1)] };
                t.nodes.push(TreeNode { gen: g as u32, slot: i as u32, y: 0.0, parent: p, root: 0 });
                children.push(Vec::new());
                if p >= 0 {
                    children[p as usize].push(t.nodes.len() as u32 - 1);
                }
                c += 1;
            }
        }
        t.count.push(c);
    }
    t.common_ancestor = t.count.iter().rposition(|&c| c == 1).map(|g| g as u32);
    // Depth-first from the founders: leaves get consecutive rows, and a
    // parent sits at the mean of its children, so branches never cross.
    let mut leaf = 0.0f32;
    for i in 0..n {
        let r = index[i];
        if r < 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(r as usize, 0)];
        while let Some(&mut (node, ref mut next)) = stack.last_mut() {
            t.nodes[node].root = i as u32;
            if *next < children[node].len() {
                let child = children[node][*next] as usize;
                *next += 1;
                stack.push((child, 0));
            } else {
                t.nodes[node].y = if children[node].is_empty() {
                    leaf += 1.0;
                    leaf - 0.5
                } else {
                    children[node].iter().map(|&c| t.nodes[c as usize].y).sum::<f32>() / children[node].len() as f32
                };
                stack.pop();
            }
        }
    }
    t.population = n;
    t.generations = gens;
    t
}

/// One pass of the background reader.
pub fn refresh(root: &Path, shared: &Mutex<Shared>) {
    let runs = scan_runs(root);
    let configs = scan_configs(root);
    let (want_run, have_run, want_tree, have_tree, want_sweep, have_sweep) = {
        let s = shared.lock().unwrap();
        (s.want_run.clone(), s.run.as_ref().map(|r| (r.dir.clone(), r.stamp)), s.want_tree.clone(), s.tree.as_ref().map(|t| (t.dir.clone(), t.seed, t.stamp)), s.want_sweep.clone(), s.sweep.clone())
    };
    let sweep = want_sweep.and_then(|name| {
        let (st, cells) = sweep_stamp(root, &name);
        let before = have_sweep.as_deref().filter(|w| w.name == name);
        (before.map(|w| w.stamp) != Some(st)).then(|| load_sweep(root, &name, st, &cells, before)).flatten()
    });
    let run = want_run.and_then(|dir| {
        let st = run_stamp(&dir);
        (have_run != Some((dir.clone(), st))).then(|| load_run(&dir, st)).flatten()
    });
    let tree = want_tree.and_then(|(dir, seed)| {
        let st = stamp(&runner::seed_dir(&dir, seed).join("lineage.parquet"));
        (have_tree != Some((dir.clone(), seed, st))).then(|| load_tree(&dir, seed, st))
    });
    let mut s = shared.lock().unwrap();
    s.runs = runs;
    s.configs = configs;
    s.trash = list_trash(root);
    if let Some(r) = run {
        s.run = Some(Arc::new(r));
    }
    if let Some(t) = tree {
        s.tree = Some(Arc::new(t));
    }
    if let Some(w) = sweep {
        s.sweep = Some(Arc::new(w));
    }
}

/// Start `em run` (or `em resume`) as a background unit that outlives the
/// window and shows up under its own name in the system's process tools.
/// Without systemd, or with no user session for it to reach, it is started
/// as an ordinary process. The reply is then a sentence that says so, and
/// it is empty otherwise.
pub fn start_job(root: &Path, unit: &str, args: &[String]) -> Result<String, String> {
    let em = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("em"))).filter(|p| p.is_file()).ok_or("the em program is not next to em-view. Run: cargo build --release")?;
    let _ = Command::new("systemctl").args(["--user", "reset-failed", unit]).output();
    let cage = Command::new("systemd-run")
        .args(["--user", "--collect", "-q", "--unit", unit, "-p", "MemoryMax=8G", "-p", "MemorySwapMax=1G"])
        .arg(format!("--working-directory={}", root.display()))
        .arg("--")
        .arg(&em)
        .args(args)
        .output();
    if let Ok(o) = cage {
        if o.status.success() {
            return Ok(String::new());
        }
        let why = String::from_utf8_lossy(&o.stderr).trim().to_string();
        // Any other refusal stands, such as a unit of this name at work.
        if !no_user_session(&why) {
            return Err(why);
        }
    }
    // systemd refuses a second unit of the same name. The same is done here,
    // because two programs must not write one run folder.
    static AT_WORK: Mutex<Vec<(String, Child)>> = Mutex::new(Vec::new());
    let mut jobs = AT_WORK.lock().unwrap();
    jobs.retain_mut(|j| matches!(j.1.try_wait(), Ok(None)));
    if let Some((_, child)) = jobs.iter().find(|j| j.0 == unit) {
        return Err(format!("{unit} is at work already, as process {}", child.id()));
    }
    let child = Command::new(&em).args(args).current_dir(root).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().map_err(|e| e.to_string())?;
    let id = child.id();
    jobs.push((unit.to_string(), child));
    Ok(format!(". There is no systemd session here, so stop it with: kill {id}"))
}

/// Whether `systemd-run --user` failed because it has no session to talk to.
fn no_user_session(stderr: &str) -> bool {
    stderr.contains("bus") && (stderr.contains("Failed to connect") || stderr.contains("Failed to create bus connection"))
}

/// If this run belongs to a sweep that is running now, the name of the
/// sweep's background job.
pub fn sweep_unit(root: &Path, run_dir: &Path) -> Option<String> {
    for e in std::fs::read_dir(runs_dir(root)).ok()?.flatten() {
        let p = e.path();
        let Some(name) = p.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".sweep.json")) else { continue };
        let unit = unit_name(Path::new(&format!("sweep-{name}")));
        if !unit_active(&unit) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&p) else { continue };
        let Ok(sweep) = serde_json::from_str::<em_engine::sweep::Sweep>(&text) else { continue };
        let same = |a: &str| std::fs::canonicalize(a).ok().as_deref() == std::fs::canonicalize(run_dir).ok().as_deref();
        if sweep.cells.iter().any(|c| same(&c.run_dir)) {
            return Some(unit);
        }
    }
    None
}

pub fn stop_job(unit: &str) -> Result<String, String> {
    match Command::new("systemctl").args(["--user", "stop", unit]).output() {
        Ok(o) if o.status.success() => Ok(format!("stopped {unit}. It can be resumed from its last checkpoint")),
        Ok(o) => Err(String::from_utf8_lossy(&o.stderr).trim().to_string()),
        Err(e) => Err(e.to_string()),
    }
}
