//! What the app shows about runs on disk. Everything here is read by a
//! background thread, so the window never waits for a file.

use crate::tree::{self, Tree};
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

/// Series that count something, so that a whole number is shown as one.
pub fn counts(series: usize) -> bool {
    matches!(SERIES[series].0, "survivors" | "population" | "caught" | "predators_alive" | "predator_births" | LASTING)
}

/// The steps a line must last to count in the openness panel: 10, or a
/// tenth of a short run.
pub fn openness_window(generations: u32) -> u32 {
    (generations / 10).clamp(1, 10)
}

/// Whether any of these seeds has a lineage on disk, full or compact.
fn keeps_lineage(dir: &Path, seeds: &[u32]) -> bool {
    seeds.iter().any(|&s| {
        let d = runner::seed_dir(dir, s);
        d.join("lineage.parquet").is_file() || store::compact_path(&d).is_file() || store::relived_path(&d).is_file()
    })
}

/// The two series of the openness panel for every seed of a run, from `em
/// openness`. The app has no copy of those measures. It asks the command,
/// which sits beside this program, so the two cannot disagree. Only runs
/// that `keeps_lineage` is true of are asked about. Living a seed
/// again is left to the command line. Returns the series by seed, or why
/// there are none.
fn openness(dir: &Path, window: u32) -> Result<Vec<(u32, Vec<f64>, Vec<f64>)>, String> {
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
    CONVERGE.get().cloned().unwrap_or_else(|| listed_dir(root).join(format!("{name}.converge.json")))
}

/// What the population of one seed at one checkpoint does with its brain
/// whole and with each part of it silenced, from an `em converge` reply.
#[derive(Clone, Debug)]
pub struct Tested {
    pub seed: u32,
    /// The generation of that checkpoint, the latest unless the reply was
    /// made with another.
    pub generation: Option<u64>,
    /// Share of approaches to good food in the worse of its test lives, and
    /// net bites a creature, with the brain whole.
    pub share: f64,
    pub net: f64,
    pub eats: bool,
    /// The same two numbers without each part, by the name of the part.
    pub without: Vec<(String, f64, f64)>,
    /// The parts without which an eater gets less than half its net bites,
    /// as places in `without`.
    eating: Vec<usize>,
}

/// How a population lives: it chooses its food by cue, or it only eats well,
/// or neither. With the parts it needs for that, as places in its list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Way {
    Chooses(Vec<usize>),
    Eats(Vec<usize>),
    Neither,
}

impl Tested {
    fn read(p: &serde_json::Value) -> Option<Tested> {
        let f = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN);
        let list = p["lesions"].as_array()?;
        let plain = |name: &str| name.trim_end_matches(" silenced").trim_end_matches(" off").to_string();
        let named = |v: &serde_json::Value| list.iter().position(|l| l["lesion"] == *v);
        Some(Tested {
            seed: p["seed"].as_u64()? as u32,
            generation: p["generation"].as_u64(),
            share: f(&p["behaviour"]["worst_approach_share"]),
            net: f(&p["behaviour"]["mean_net_bites"]),
            eats: p["behaviour"]["eats"] == true,
            without: list.iter().map(|l| (plain(l["lesion"].as_str().unwrap_or("")), f(&l["worst_approach_share"]), f(&l["mean_net_bites"]))).collect(),
            eating: p["eating_parts"].as_array().into_iter().flatten().filter_map(named).collect(),
        })
    }

    /// The solution of this population, as `em converge` has it, by a line
    /// on the approach share. A chooser needs the parts without which it no
    /// longer passes that line.
    pub fn way(&self, line: f64) -> Way {
        if self.share > line {
            Way::Chooses((0..self.without.len()).filter(|&k| self.without[k].1 <= line).collect())
        } else if self.eats {
            Way::Eats(self.eating.clone())
        } else {
            Way::Neither
        }
    }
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
    /// The worst approach share of every seed, the number behind the
    /// verdict, and which seed each is.
    pub shares: Vec<f64>,
    pub seeds: Vec<u32>,
    /// Its populations with each part of the brain silenced.
    pub tested: Vec<Tested>,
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
        let all = || reply["populations"].as_array().into_iter().flatten().filter(|x| x["cell"] == cell["cell"]);
        let (shares, seeds) = all().map(|x| (f(&x["behaviour"]["worst_approach_share"]), x["seed"].as_u64().unwrap_or(0) as u32)).filter(|x| !x.0.is_nan()).unzip();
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
            seeds,
            tested: all().filter_map(Tested::read).collect(),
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

/// The folder whose runs are listed, when it is not the one above.
static LISTED: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The folder whose runs are listed now: `runs_dir`, or a folder in it
/// that was opened.
pub fn listed_dir(root: &Path) -> PathBuf {
    LISTED.lock().unwrap().clone().unwrap_or_else(|| runs_dir(root))
}

/// List this folder from now on, or `runs_dir` again.
pub fn list_folder(dir: Option<PathBuf>) {
    *LISTED.lock().unwrap() = dir;
}

/// A folder among the runs that is not a run itself, such as the folder of
/// a study.
#[derive(Clone, PartialEq, Debug)]
pub struct FolderInfo {
    pub dir: PathBuf,
    pub name: String,
    pub modified: SystemTime,
    /// Runs in it, at any depth. None while they are being counted.
    pub runs: Option<usize>,
    /// Where it leads, if it is a link to a folder that is not there.
    pub gone: Option<PathBuf>,
}

/// Runs counted so far, by folder, and when.
static COUNTED: Mutex<Option<std::collections::HashMap<PathBuf, (usize, std::time::Instant)>>> = Mutex::new(None);

/// A count older than this is made again.
const COUNT_LASTS: std::time::Duration = std::time::Duration::from_secs(600);

/// How many runs a folder holds, at any depth. A run is a folder with a
/// manifest and a config. Links inside are not followed, because they may
/// lead to a slow drive or in a circle, and the trash is left out.
pub fn count_runs(dir: &Path) -> usize {
    let (mut n, mut todo) = (0, vec![dir.to_path_buf()]);
    while let Some(at) = todo.pop() {
        let Ok(entries) = std::fs::read_dir(&at) else { continue };
        let (mut manifest, mut config, mut below) = (false, false, Vec::new());
        for e in entries.flatten() {
            let name = e.file_name();
            manifest |= name == "manifest.json";
            config |= name == "config.yaml";
            if e.file_type().is_ok_and(|t| t.is_dir()) && !name.to_string_lossy().starts_with('.') {
                below.push(e.path());
            }
        }
        if manifest && config {
            n += 1;
        } else {
            todo.extend(below);
        }
    }
    n
}

/// Count the runs of the folders that have not been counted lately, until
/// `limit` has passed. Links often lead to another drive, where this is
/// slow, so they come last or are left out. True if any was counted.
pub fn count_folders(root: &Path, limit: std::time::Duration, links: bool) -> bool {
    let start = std::time::Instant::now();
    let mut any = false;
    let here = listed_dir(root);
    let fresh = |dir: &Path| COUNTED.lock().unwrap().as_ref().and_then(|c| c.get(dir)).is_some_and(|c| c.1.elapsed() < COUNT_LASTS);
    let mut todo: Vec<FolderInfo> = folders(root).into_iter().filter(|f| f.gone.is_none() && !fresh(&f.dir) && (links || !f.dir.is_symlink())).collect();
    todo.sort_by_key(|f| f.dir.is_symlink());
    for f in todo {
        if start.elapsed() > limit || listed_dir(root) != here {
            break;
        }
        let n = count_runs(&f.dir);
        COUNTED.lock().unwrap().get_or_insert_default().insert(f.dir, (n, std::time::Instant::now()));
        any = true;
    }
    any
}

/// The folders in the listed folder that are not runs.
fn folders(root: &Path) -> Vec<FolderInfo> {
    let Ok(dir) = std::fs::read_dir(listed_dir(root)) else { return Vec::new() };
    let counted = COUNTED.lock().unwrap();
    let mut out = Vec::new();
    for e in dir.flatten() {
        let (path, name) = (e.path(), e.file_name().to_string_lossy().to_string());
        let Ok(kind) = e.file_type() else { continue };
        if name.starts_with('.') || !(kind.is_dir() || kind.is_symlink()) || path.join("manifest.json").is_file() {
            continue;
        }
        let gone = if kind.is_symlink() && !path.exists() { std::fs::read_link(&path).ok() } else { None };
        if gone.is_none() && !path.is_dir() {
            continue;
        }
        let modified = e.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
        out.push(FolderInfo { runs: counted.as_ref().and_then(|c| c.get(&path)).map(|c| c.0), dir: path, name, modified, gone });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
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
    let mut v: Vec<(PathBuf, String, String)> = std::fs::read_dir(listed_dir(root).join(".trash"))
        .map(|d| d.flatten().filter(|e| e.path().is_dir()).map(|e| (e.path(), e.file_name().to_string_lossy().to_string(), read_label(&e.path()).name)).collect())
        .unwrap_or_default();
    v.sort();
    v
}

/// A run's place in a sweep: which sweep, its settings there, and where it
/// comes in the order the sweep goes through its cells.
struct Cell {
    sweep: String,
    what: String,
    at: usize,
}

/// Which sweep each run folder belongs to, and its settings there. Cells
/// are known by folder name, which carries the config hash, so a project
/// that was moved or copied still finds them.
fn sweep_cells(root: &Path) -> Vec<(String, Cell)> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir(listed_dir(root)) else { return out };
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
            out.push((d, Cell { sweep: sweep.name.clone(), what: what.join("  ·  "), at: cell.index }));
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
    /// Where it comes in the order of that sweep's cells.
    pub sweep_at: usize,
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
    /// See `finished_stamp`.
    seen: u64,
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

/// The generations of a seed that have a replay and those that have a
/// checkpoint, in order.
pub fn kept(seed_dir: &Path) -> (Vec<u32>, Vec<u32>) {
    let of = |folder: &str, end: &str| {
        let mut v: Vec<u32> = std::fs::read_dir(seed_dir.join(folder)).map(|d| d.flatten().filter_map(|e| e.file_name().to_string_lossy().strip_prefix("gen-")?.strip_suffix(end)?.parse().ok()).collect()).unwrap_or_default();
        v.sort_unstable();
        v
    };
    (of("replays", ".emr"), of("checkpoints", ".ckpt"))
}

/// The generations the instrument can show, in order, each with whether it
/// has to be lived again from a checkpoint. A replay is taken where there
/// is one, because it is checked at every tick.
pub fn moments(replays: &[u32], checkpoints: &[u32]) -> Vec<(u32, bool)> {
    let mut all: Vec<(u32, bool)> = replays.iter().map(|&g| (g, false)).chain(checkpoints.iter().filter(|g| !replays.contains(g)).map(|&g| (g, true))).collect();
    all.sort_unstable();
    all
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

#[derive(Clone)]
pub struct SeedData {
    pub seed: u32,
    /// One vector per entry of `SERIES`, one value per generation.
    pub series: Vec<Vec<f64>>,
    /// Generations that have a replay file, and those with a checkpoint.
    pub replays: Vec<u32>,
    pub checkpoints: Vec<u32>,
    /// What is wrong with its log, if it cannot be read.
    pub fault: Option<String>,
}

/// Above this many seeds a line for each says less than a band.
pub const MANY: usize = 8;

/// How far apart the seeds of a run are in each generation, for one
/// series: the lowest, the two quartiles and the highest.
pub struct Spread {
    pub all: [Vec<f64>; 2],
    pub half: [Vec<f64>; 2],
}

/// One measure of the seeds of a cell over the generations: their median and
/// the quartiles around it. Not a number where no seed measured it.
#[derive(Clone, Default)]
pub struct Curve {
    pub middle: Vec<f64>,
    pub half: [Vec<f64>; 2],
    /// How many seeds measured each generation. In a cell that is not
    /// finished they are fewer towards the end.
    pub seeds: Vec<usize>,
}

impl Curve {
    /// From one column for each seed. They can be of different lengths, as
    /// in a cell that is at work.
    fn of(seeds: &[&[f64]]) -> Curve {
        let mut c = Curve::default();
        for g in 0..seeds.iter().map(|s| s.len()).max().unwrap_or(0) {
            let mut v: Vec<f64> = seeds.iter().filter_map(|s| s.get(g).copied()).filter(|x| !x.is_nan()).collect();
            v.sort_by(f64::total_cmp);
            c.middle.push(quantile(&v, 0.5));
            c.half[0].push(quantile(&v, 0.25));
            c.half[1].push(quantile(&v, 0.75));
            c.seeds.push(v.len());
        }
        c
    }

    /// The generation nearest to `g` that was measured. None where no seed
    /// has come as far as `g`, so no older value is given for it.
    pub fn near(&self, g: usize) -> Option<usize> {
        if g < self.middle.len() { measured_near(&self.middle, g) } else { None }
    }
}

/// The generation nearest to `g` in which this series was measured.
pub fn measured_near(v: &[f64], g: usize) -> Option<usize> {
    (0..v.len()).filter(|&i| !v[i].is_nan()).min_by_key(|&i| i.abs_diff(g))
}

/// The value a share `q` of the way through sorted values, between two of
/// them where it falls between two. The rule NumPy uses by default.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let Some(last) = sorted.len().checked_sub(1) else { return f64::NAN };
    let at = q * last as f64;
    let (a, b) = (sorted[at.floor() as usize], sorted[at.ceil() as usize]);
    a + (b - a) * at.fract()
}

pub struct RunData {
    pub dir: PathBuf,
    stamp: u64,
    pub yaml: String,
    pub seeds: Vec<SeedData>,
    /// Which entries of `SERIES` have something to show in this run.
    pub shown: Vec<usize>,
    /// The line that stands for all seeds, per series and generation: their
    /// mean, or their median when there are more than `MANY`.
    pub middle: Vec<Vec<f64>>,
    /// With more than `MANY` seeds, the spread around it.
    pub spread: Option<Vec<Spread>>,
    pub generations: usize,
    /// The window of the openness panel, in steps, whether em openness is
    /// still being asked for it, and why the panel is empty when it is.
    pub window: u32,
    pub openness_pending: bool,
    pub openness_note: Option<String>,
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
    /// Foraging of every seed over its last five generations.
    pub foraging: Vec<f64>,
    /// Which seeds those are, of the index and of the foraging.
    pub seeds_of: [Vec<u32>; 2],
    /// The learning index and the foraging over the generations.
    pub curves: Arc<[Curve; 2]>,
    /// Seeds whose log cannot be read.
    pub unread: usize,
    /// Its worlds go on from epoch to epoch.
    pub eco: bool,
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

pub fn sweep_file(root: &Path, name: &str) -> PathBuf {
    listed_dir(root).join(format!("{name}.sweep.json"))
}

/// What to say when the listed folder has no sweep of this name.
pub fn no_sweep(root: &Path, name: &str) -> String {
    let dir = listed_dir(root);
    let mut have: Vec<String> = std::fs::read_dir(&dir).map(|d| d.flatten().filter_map(|e| e.file_name().to_string_lossy().strip_suffix(".sweep.json").map(String::from)).collect()).unwrap_or_default();
    have.sort();
    let more = have.len().saturating_sub(12);
    have.truncate(12);
    let have = match (have.is_empty(), more) {
        (true, _) => "There is no sweep there".to_string(),
        (_, 0) => format!("The sweeps there are {}", have.join(", ")),
        _ => format!("The sweeps there are {} and {more} more", have.join(", ")),
    };
    format!("no sweep '{name}' in {}. {have}", dir.display())
}

/// A stamp of the whole sweep, and one of each cell's files.
fn sweep_stamp(root: &Path, name: &str) -> (u64, Vec<u64>) {
    let file = sweep_file(root, name);
    let cells: Vec<u64> = runner::sweep_cell_names(&file).unwrap_or_default().iter().map(|n| run_stamp(&listed_dir(root).join(n))).collect();
    // A converge reply that appears or changes is read like a cell that changed.
    let whole = stamp(&file).wrapping_mul(131).wrapping_add(stamp(&converge_file(root, name)));
    (cells.iter().fold(whole, |s, c| s.wrapping_mul(131).wrapping_add(*c)), cells)
}

/// Read a sweep. Cells whose files have not changed since `before` was
/// read are taken from it, so a sweep at work costs one cell at a time and
/// not the whole grid.
fn load_sweep(root: &Path, name: &str, stamp: u64, stamps: &[u64], before: Option<&SweepData>) -> Result<SweepData, String> {
    let file = sweep_file(root, name);
    let text = std::fs::read_to_string(&file).map_err(|_| no_sweep(root, name))?;
    let sweep: em_engine::sweep::Sweep = serde_json::from_str(&text).map_err(|e| format!("{} cannot be read: {e}", file.display()))?;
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
            let dir = listed_dir(root).join(Path::new(&cell.run_dir).file_name().unwrap_or_default());
            let dir = dir.canonicalize().unwrap_or(dir);
            let stamp = stamps.get(i).copied().unwrap_or(0);
            if let Some(old) = before.and_then(|b| b.cells.iter().find(|c| c.dir == dir && c.stamp == stamp)) {
                let alike = alike_of(&dir);
                return SweepCell { dir, at, seeds: old.seeds, index: old.index.clone(), foraging: old.foraging.clone(), seeds_of: old.seeds_of.clone(), curves: old.curves.clone(), unread: old.unread, eco: old.eco, alike, stamp };
            }
            let (seeds, eco) = runner::load_run(&dir).map(|(cfg, m)| (m.seeds, cfg.ecological())).unwrap_or_default();
            let (mut index, mut foraging, mut seeds_of, mut logs, mut unread) = (Vec::new(), Vec::new(), [Vec::new(), Vec::new()], Vec::new(), 0);
            for &s in &seeds {
                let sdir = runner::seed_dir(&dir, s);
                let Ok(log) = store::read_cols(&sdir.join("generations.parquet"), &["learning_index_mean", "foraging"]) else {
                    unread += store::log_fault(&sdir).is_some() as usize;
                    continue;
                };
                // A run with no learning probe still has its foraging.
                if let Some((i, _)) = runner::index_of(&log[0], &log[1]) {
                    index.push(i);
                    seeds_of[0].push(s);
                }
                if let Some((_, f)) = runner::index_of(&[0.0], &log[1]) {
                    foraging.push(f);
                    seeds_of[1].push(s);
                }
                logs.push(log);
            }
            let curves = Arc::new([0, 1].map(|k| Curve::of(&logs.iter().map(|l| l[k].as_slice()).collect::<Vec<_>>())));
            let alike = alike_of(&dir);
            SweepCell { dir, at, seeds: seeds.len(), index, foraging, seeds_of, curves, unread, eco, alike, stamp }
        })
        .collect();
    Ok(SweepData { name: name.to_string(), stamp, seeds: sweep.seeds, axes, cells, converge: alike.is_some().then(|| wanted.clone()), converge_wanted: wanted })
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
    /// The runs of the listed folder, and the folder they are of. None
    /// until it has been read once.
    pub runs: Vec<Arc<RunInfo>>,
    pub listed: Option<PathBuf>,
    pub folders: Vec<FolderInfo>,
    /// The open run, which need not be in the listed folder.
    pub info: Option<Arc<RunInfo>>,
    pub configs: Vec<Arc<ConfigInfo>>,
    pub want_run: Option<PathBuf>,
    pub run: Option<Arc<RunData>>,
    pub want_tree: Option<(PathBuf, u32)>,
    pub tree: Option<Arc<Tree>>,
    /// The sweep the grid screen is showing, by name.
    pub want_sweep: Option<String>,
    pub sweep: Option<Arc<SweepData>>,
    /// The sweep that could not be read, and why.
    pub sweep_error: Option<(String, String)>,
    /// Runs in the trash: where, their folder name, their display name.
    pub trash: Vec<(PathBuf, String, String)>,
}

fn stamp(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |m| m.len() ^ m.modified().ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64))
}

fn unit_active(unit: &str) -> bool {
    Command::new("systemctl").args(["--user", "is-active", "--quiet", unit]).status().is_ok_and(|s| s.success())
}

/// The background jobs of this app that are at work.
fn active_units() -> std::collections::HashSet<String> {
    let out = Command::new("systemctl").args(["--user", "list-units", "em-run-*", "--state=active,activating,reloading", "--plain", "--no-legend", "--full"]).output();
    out.map(|o| String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.split_whitespace().next()?.strip_suffix(".service").map(String::from)).collect()).unwrap_or_default()
}

/// What the files of a run that do not change once it is finished looked
/// like: its manifest, which grows with new seeds, and its label.
fn finished_stamp(dir: &Path) -> u64 {
    stamp(&dir.join("manifest.json")).wrapping_mul(31).wrapping_add(stamp(&dir.join("label.json")))
}

/// Read one run folder. `busy` says whether a job is at work on it.
fn read_run(dir: PathBuf, cell: Option<&Cell>, busy: impl Fn(&str, &Path) -> bool) -> RunInfo {
    let name = dir.file_name().unwrap_or_default().to_string_lossy().to_string();
    let unit = runner::job_name("", &dir);
    let seen = finished_stamp(&dir);
    let (status, error, arch, eco, last_seed) = match runner::load_run(&dir).and_then(|(cfg, m)| Ok((runner::status(&dir)?, cfg.ecological(), cfg.brain.architecture, m.seeds.iter().copied().max().unwrap_or(0)))) {
        Ok((s, eco, a, last)) => (Some(s), None, a, eco, last),
        Err(e) => (None, Some(e), String::new(), false, 0),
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
    let active = !complete && error.is_none() && (recent || busy(&unit, &dir));
    let label = read_label(&dir);
    RunInfo { dir, name, label, sweep: cell.map(|c| (c.sweep.clone(), c.what.clone())), sweep_at: cell.map_or(0, |c| c.at), last_seed, status, error, arch, eco, active, unit, modified, seen }
}

/// The runs of the listed folder. A finished run whose files are as they
/// were in `before` is taken from it and not read again, so a folder of
/// many hundred runs costs a glance at each.
fn scan_runs(root: &Path, before: &[Arc<RunInfo>]) -> Vec<Arc<RunInfo>> {
    let mut out = Vec::new();
    let Ok(dir) = std::fs::read_dir(listed_dir(root)) else { return out };
    let cells: std::collections::HashMap<String, Cell> = sweep_cells(root).into_iter().rev().collect();
    let before: std::collections::HashMap<&Path, &Arc<RunInfo>> = before.iter().map(|r| (r.dir.as_path(), r)).collect();
    let units = active_units();
    let sweeps: std::collections::HashSet<&str> = cells.values().map(|c| c.sweep.as_str()).filter(|name| units.contains(&runner::job_name("sweep", &sweep_file(root, name)))).collect();
    // A run inside a sweep that is at work counts as running too, even
    // while it waits its turn.
    let busy = |unit: &str, dir: &Path| {
        let sweep = dir.file_name().and_then(|n| cells.get(n.to_string_lossy().as_ref()));
        units.contains(unit) || sweep.is_some_and(|s| sweeps.contains(s.sweep.as_str()))
    };
    for e in dir.flatten() {
        if e.file_name().to_string_lossy().starts_with('.') || !e.path().join("manifest.json").is_file() {
            continue;
        }
        // Resolve links, so a run has one name however it was reached.
        let dir = e.path().canonicalize().unwrap_or_else(|_| e.path());
        let cell = dir.file_name().and_then(|n| cells.get(n.to_string_lossy().as_ref()));
        let same = |r: &RunInfo| r.sweep.as_ref().map(|s| (s.0.as_str(), s.1.as_str(), r.sweep_at)) == cell.map(|c| (c.sweep.as_str(), c.what.as_str(), c.at));
        if let Some(old) = before.get(dir.as_path()).filter(|r| r.complete() && same(r) && r.seen == finished_stamp(&dir)) {
            out.push((*old).clone());
            continue;
        }
        out.push(Arc::new(read_run(dir, cell, busy)));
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

/// One line for all the seeds of a run and, when there are many, how far
/// apart they are. Seeds that did not measure a generation are left out.
fn summary(seeds: &[SeedData], series: usize, generations: usize) -> (Vec<Vec<f64>>, Option<Vec<Spread>>) {
    let at = |k: usize, g: usize| {
        let mut v: Vec<f64> = seeds.iter().filter_map(|s| s.series[k].get(g).copied()).filter(|x| !x.is_nan()).collect();
        v.sort_by(f64::total_cmp);
        v
    };
    if seeds.len() <= MANY {
        let mean = |v: Vec<f64>| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
        return ((0..series).map(|k| (0..generations).map(|g| mean(at(k, g))).collect()).collect(), None);
    }
    let mut middle = Vec::new();
    let mut spread = Vec::new();
    for k in 0..series {
        let sorted: Vec<Vec<f64>> = (0..generations).map(|g| at(k, g)).collect();
        let line = |q: f64| sorted.iter().map(|v| quantile(v, q)).collect::<Vec<f64>>();
        middle.push(line(0.5));
        spread.push(Spread { all: [line(0.0), line(1.0)], half: [line(0.25), line(0.75)] });
    }
    (middle, Some(spread))
}

fn load_run(dir: &Path, stamp: u64) -> Option<RunData> {
    let (cfg, manifest) = runner::load_run(dir).ok()?;
    let names: Vec<&str> = SERIES.iter().map(|s| s.0).collect();
    let mut seeds = Vec::new();
    for &seed in &manifest.seeds {
        let sdir = runner::seed_dir(dir, seed);
        let (series, fault) = match store::read_cols(&sdir.join("generations.parquet"), &names) {
            Ok(series) => (series, None),
            // A seed with no log yet is waiting, which is no fault.
            Err(_) => (vec![Vec::new(); names.len()], store::log_fault(&sdir)),
        };
        let (replays, checkpoints) = kept(&sdir);
        seeds.push(SeedData { seed, series, replays, checkpoints, fault });
    }
    // The openness panel takes longer than all the rest, so it comes
    // after: see `add_openness`.
    let window = openness_window(cfg.generations);
    let openness_pending = keeps_lineage(dir, &manifest.seeds);
    let openness_note = (!openness_pending).then(|| "This run kept no lineage, so there are no lasting lines to draw. em relive rebuilds and stores it".to_string());
    Some(assemble(dir, stamp, &cfg, seeds, window, openness_pending, openness_note))
}

/// Ask em openness about a run that was just read, and fill in its panel.
fn add_openness(run: &RunData) -> Option<RunData> {
    let (cfg, _) = runner::load_run(&run.dir).ok()?;
    let mut seeds = run.seeds.clone();
    let place = |name: &str| SERIES.iter().position(|s| s.0 == name);
    let note = match openness(&run.dir, run.window) {
        Ok(rows) => {
            for (seed, lasting, ancestor) in rows {
                if let (Some(s), Some(a), Some(b)) = (seeds.iter_mut().find(|s| s.seed == seed), place(LASTING), place(ANCESTOR)) {
                    s.series[a] = lasting;
                    s.series[b] = ancestor;
                }
            }
            None
        }
        Err(e) => Some(e),
    };
    Some(assemble(&run.dir, run.stamp, &cfg, seeds, run.window, false, note))
}

fn assemble(dir: &Path, stamp: u64, cfg: &Config, seeds: Vec<SeedData>, window: u32, openness_pending: bool, openness_note: Option<String>) -> RunData {
    let generations = seeds.iter().map(|s| s.series[0].len()).max().unwrap_or(0).max(1);
    let (middle, spread) = summary(&seeds, SERIES.len(), generations);
    // A plot is shown only if this run measured it. Survivors and alive
    // are the same thing seen from the two modes, so only one is shown.
    // Catches and clumping are shown when the world has predators or
    // creatures that see each other.
    let social = cfg.predators.count > 0 || cfg.body.social_vision;
    let shown: Vec<usize> = (0..SERIES.len())
        .filter(|&k| {
            let any = seeds.iter().any(|s: &SeedData| s.series[k].iter().any(|v| !v.is_nan()));
            match SERIES[k].0 {
                // Room is kept for a panel that is on its way.
                LASTING | ANCESTOR => any || openness_pending,
                "survivors" => any && !cfg.ecological(),
                "population" => any && cfg.ecological(),
                "caught" | "neighbours" => any && social,
                _ => any,
            }
        })
        .collect();
    let shown = if shown.is_empty() { vec![0] } else { shown };
    RunData { dir: dir.to_path_buf(), stamp, yaml: cfg.to_yaml(), seeds, shown, middle, spread, generations, window, openness_pending, openness_note }
}

/// One pass of the background reader. What is quick to read is handed over
/// first: the list, then the open run's curves, and em openness last. So
/// the window never says that something is missing while it is being read.
pub fn refresh(root: &Path, shared: &Mutex<Shared>) {
    let (before, want_run) = {
        let s = shared.lock().unwrap();
        (s.runs.clone(), s.want_run.clone())
    };
    let listed = listed_dir(root);
    let (runs, folders, trash) = (scan_runs(root, &before), folders(root), list_trash(root));
    let info = want_run.as_ref().filter(|d| d.join("manifest.json").is_file()).map(|d| runs.iter().find(|r| r.dir == *d).cloned().unwrap_or_else(|| Arc::new(read_run(d.clone(), None, |unit, _| unit_active(unit)))));
    {
        let mut s = shared.lock().unwrap();
        // Another folder was opened meanwhile: this list is of the last one.
        if listed == listed_dir(root) {
            (s.runs, s.folders, s.trash, s.listed) = (runs, folders, trash, Some(listed));
        }
        s.info = info;
    }
    let configs = scan_configs(root);
    let (want_run, have_run, want_tree, have_tree, want_sweep, have_sweep) = {
        let mut s = shared.lock().unwrap();
        s.configs = configs;
        (s.want_run.clone(), s.run.as_ref().map(|r| (r.dir.clone(), r.stamp)), s.want_tree.clone(), s.tree.as_ref().map(|t| (t.dir.clone(), t.seed, t.stamp)), s.want_sweep.clone(), s.sweep.clone())
    };
    if let Some(name) = want_sweep {
        let (st, cells) = sweep_stamp(root, &name);
        let before = have_sweep.as_deref().filter(|w| w.name == name);
        if before.map(|w| w.stamp) != Some(st) {
            let read = load_sweep(root, &name, st, &cells, before);
            let mut s = shared.lock().unwrap();
            match read {
                Ok(w) => (s.sweep, s.sweep_error) = (Some(Arc::new(w)), None),
                Err(e) => s.sweep_error = Some((name, e)),
            }
        }
    }
    if let Some((dir, seed)) = want_tree {
        // An unfinished ecological run has its living in its last checkpoint.
        let sdir = runner::seed_dir(&dir, seed);
        let st = stamp(&sdir.join("lineage.parquet")).wrapping_mul(31).wrapping_add(stamp(&sdir.join("checkpoints")));
        if have_tree != Some((dir.clone(), seed, st)) {
            let tree = tree::load(&dir, seed, st);
            shared.lock().unwrap().tree = Some(Arc::new(tree));
        }
    }
    if let Some(dir) = want_run {
        let st = run_stamp(&dir);
        if have_run != Some((dir.clone(), st)) {
            if let Some(run) = load_run(&dir, st).map(Arc::new) {
                shared.lock().unwrap().run = Some(run.clone());
                if run.openness_pending {
                    if let Some(whole) = add_openness(&run) {
                        shared.lock().unwrap().run = Some(Arc::new(whole));
                    }
                }
            }
        }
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

/// Put text on the clipboard of a Wayland desktop, if this is one and it
/// has wl-copy. The window itself is an X11 client by default, and not
/// every compositor passes the X11 clipboard on to its own programs. False
/// if it could not be done.
pub fn copy_wayland(text: &str) -> bool {
    use std::io::Write;
    if std::env::var_os("WAYLAND_DISPLAY").is_none() {
        return false;
    }
    // It reads the text, goes on in the background and returns.
    let Ok(mut child) = Command::new("wl-copy").stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() else { return false };
    let sent = child.stdin.take().is_some_and(|mut pipe| pipe.write_all(text.as_bytes()).is_ok());
    child.wait().is_ok_and(|s| s.success()) && sent
}

/// Whether `systemd-run --user` failed because it has no session to talk to.
fn no_user_session(stderr: &str) -> bool {
    stderr.contains("bus") && (stderr.contains("Failed to connect") || stderr.contains("Failed to create bus connection"))
}

/// If this run belongs to a sweep that is running now, the name of the
/// sweep's background job.
pub fn sweep_unit(root: &Path, run_dir: &Path) -> Option<String> {
    for e in std::fs::read_dir(listed_dir(root)).ok()?.flatten() {
        let p = e.path();
        if !p.to_string_lossy().ends_with(".sweep.json") {
            continue;
        }
        let unit = runner::job_name("sweep", &p);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Few seeds are summed up by their mean, many by their median and
    /// quartiles, and a seed that did not measure a generation is left out.
    #[test]
    fn seeds_are_summed_up() {
        let seed = |k: u32, v: Vec<f64>| SeedData { seed: k, series: vec![v], replays: Vec::new(), checkpoints: Vec::new(), fault: None };
        let few = [seed(0, vec![1.0, 2.0]), seed(1, vec![3.0, f64::NAN]), seed(2, vec![8.0])];
        let (mean, none) = summary(&few, 1, 3);
        assert_eq!(mean[0][..2], [4.0, 2.0]);
        assert!(mean[0][2].is_nan() && none.is_none());
        // Nine seeds with the values 0 to 8, and then one of 100.
        let many: Vec<SeedData> = (0..9).map(|k| seed(k, vec![k as f64, if k == 4 { 100.0 } else { f64::NAN }])).collect();
        let (median, spread) = summary(&many, 1, 2);
        let s = &spread.unwrap()[0];
        assert_eq!((median[0][0], s.half[0][0], s.half[1][0], s.all[0][0], s.all[1][0]), (4.0, 2.0, 6.0, 0.0, 8.0));
        assert_eq!((median[0][1], s.half[0][1], s.half[1][1]), (100.0, 100.0, 100.0));
        assert_eq!(quantile(&[1.0, 2.0], 0.25), 1.25);
    }

    /// The middle of the seeds of a cell in each generation, with a seed that
    /// is behind the others and a probe that runs now and then.
    #[test]
    fn a_curve_is_the_median_and_quartiles_of_the_seeds() {
        let nan = f64::NAN;
        let seeds: [&[f64]; 5] = [&[1.0, nan, 5.0], &[2.0, nan, 7.0], &[3.0, nan], &[4.0, nan], &[10.0]];
        let c = Curve::of(&seeds);
        assert_eq!((c.middle[0], c.half[0][0], c.half[1][0]), (3.0, 2.0, 4.0));
        assert!(c.middle[1].is_nan() && c.half[0][1].is_nan());
        assert_eq!((c.middle.len(), c.middle[2], c.half[0][2], c.half[1][2]), (3, 6.0, 5.5, 6.5));
        assert!(Curve::of(&[]).middle.is_empty());
        // How many seeds that is, and no value for where none has been.
        assert_eq!(c.seeds, [5, 0, 2]);
        assert_eq!((c.near(1), c.near(2), c.near(3)), (Some(0), Some(2), None));
    }

    /// A generation with both a replay and a checkpoint is shown from the
    /// replay, and the generation after the last from its checkpoint.
    #[test]
    fn replays_come_before_checkpoints() {
        assert_eq!(moments(&[0, 20], &[10, 20, 30, 40]), [(0, false), (10, true), (20, false), (30, true), (40, true)]);
        assert!(moments(&[], &[]).is_empty());
    }

    /// Folders beside the runs are listed with how many runs they hold at
    /// any depth, opened one at a time, and a link that leads nowhere is
    /// named as one.
    #[test]
    fn folders_of_runs_are_listed_and_counted() {
        let root = std::env::temp_dir().join(format!("em-view-folders-{}", std::process::id()));
        let run = |at: &str| {
            let d = root.join("runs").join(at);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("manifest.json"), "{}").unwrap();
            std::fs::write(d.join("config.yaml"), "").unwrap();
        };
        ["top", "study/a", "study/deep/er/b", "study/deep/er/c", "study/.trash/gone", "other/d"].iter().for_each(|at| run(at));
        std::fs::create_dir_all(root.join("runs/study/a/seed-000/inside")).unwrap();
        std::fs::create_dir_all(root.join("runs/notes")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/nowhere/moved", root.join("runs/moved")).unwrap();
        let said = || folders(&root).into_iter().map(|f| (f.name, f.runs, f.gone.is_some())).collect::<Vec<_>>();
        let of = |name: &str, runs, gone| (name.to_string(), runs, gone);
        // Nothing is counted while the list is made.
        #[cfg(unix)]
        assert_eq!(said(), [of("moved", None, true), of("notes", None, false), of("other", None, false), of("study", None, false)]);
        assert!(count_folders(&root, std::time::Duration::from_secs(60), true));
        assert!(!count_folders(&root, std::time::Duration::from_secs(60), true), "counted twice");
        #[cfg(unix)]
        assert_eq!(said(), [of("moved", None, true), of("notes", Some(0), false), of("other", Some(1), false), of("study", Some(3), false)]);
        // A folder that was opened lists its own runs, and only those.
        let names = |shared: &Mutex<Shared>| shared.lock().unwrap().runs.iter().map(|r| r.name.clone()).collect::<Vec<_>>();
        let shared = Mutex::new(Shared::default());
        refresh(&root, &shared);
        assert_eq!(names(&shared), ["top"]);
        list_folder(Some(root.join("runs/study")));
        refresh(&root, &shared);
        assert_eq!((names(&shared), said()), (vec!["a".to_string()], vec![of("deep", None, false)]));
        assert_eq!(shared.lock().unwrap().listed, Some(root.join("runs/study")));
        list_folder(None);
        let _ = std::fs::remove_dir_all(root);
    }
}
