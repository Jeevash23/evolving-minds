//! Sweeps: one file that describes a grid of experiments.
//!
//! A sweep names a base config and the settings to vary. Every combination
//! is one cell, and a cell is an ordinary run with its own frozen config
//! and hash. This is "vmap over configs": the whole grid is handed to the
//! runner at once, which spreads it over CPU threads or GPU fleets.
//!
//! ```yaml
//! name: learning-grid
//! base: learning-grid-v1.yaml
//! seeds: 20
//! axes:
//!   world.fixity: [1.0, 0.75, 0.5]
//!   world.reliability: [1.0, 0.75, 0.5]
//!   brain.architecture: [reflex, recurrent, plastic, insect]
//! zip:                       # settings that change together count as one axis
//!   cost:
//!     brain.cost_per_neuron: [0.0, 0.0001, 0.001]
//!     brain.cost_per_synapse: [0.0, 0.00001, 0.0001]
//! ```

use crate::config::Config;
use crate::runner::{self, JobSpec, Options, Progress};
use crate::store::{self, err, Res};
use serde::{Deserialize, Serialize};
use serde_yaml::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepFile {
    pub name: String,
    pub base: PathBuf,
    #[serde(default)]
    pub seeds: Option<u32>,
    #[serde(default)]
    pub axes: BTreeMap<String, Vec<Value>>,
    #[serde(default)]
    pub zip: BTreeMap<String, BTreeMap<String, Vec<Value>>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cell {
    pub index: usize,
    pub name: String,
    /// Setting path to value, as text.
    pub settings: BTreeMap<String, String>,
    pub config_hash: String,
    pub run_dir: String,
    #[serde(skip)]
    pub config: Option<Arc<Config>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sweep {
    pub name: String,
    pub seeds: u32,
    pub cells: Vec<Cell>,
}

fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => serde_yaml::to_string(other).unwrap_or_default().trim().to_string(),
    }
}

fn set(root: &mut Value, path: &str, value: &Value) -> Res<()> {
    let mut at = root;
    let parts: Vec<&str> = path.split('.').collect();
    for (i, part) in parts.iter().enumerate() {
        let map = at.as_mapping_mut().ok_or(format!("sweep: '{path}' does not lead to a setting"))?;
        let key = Value::String(part.to_string());
        if i + 1 == parts.len() {
            map.insert(key, value.clone());
            return Ok(());
        }
        if !map.contains_key(&key) {
            map.insert(key.clone(), Value::Mapping(Default::default()));
        }
        at = map.get_mut(&key).unwrap();
    }
    Ok(())
}

/// Read a sweep file and expand it into cells. Nothing is run or written.
pub fn load(path: &Path, out: &Path) -> Res<Sweep> {
    let body = std::fs::read_to_string(path).or_else(|e| err(path.display(), e))?;
    let file: SweepFile = serde_yaml::from_str(&body).or_else(|e| err(path.display(), e))?;
    let base_path = path.parent().unwrap_or(Path::new(".")).join(&file.base);
    let base_text = std::fs::read_to_string(&base_path).or_else(|e| err(base_path.display(), e))?;
    let base: Value = serde_yaml::from_str(&base_text).or_else(|e| err(base_path.display(), e))?;
    // Each axis is a list of steps, and a step sets one or more paths.
    let mut axes: Vec<(String, Vec<Vec<(String, Value)>>)> = Vec::new();
    for (p, values) in &file.axes {
        axes.push((p.rsplit('.').next().unwrap_or(p).to_string(), values.iter().map(|v| vec![(p.clone(), v.clone())]).collect()));
    }
    for (label, group) in &file.zip {
        let len = group.values().map(Vec::len).max().unwrap_or(0);
        if group.values().any(|v| v.len() != len) {
            return Err(format!("sweep: the lists under zip.{label} must have the same length"));
        }
        axes.push((label.clone(), (0..len).map(|i| group.iter().map(|(p, v)| (p.clone(), v[i].clone())).collect()).collect()));
    }
    if axes.iter().any(|a| a.1.is_empty()) {
        return Err("sweep: an axis has no values".into());
    }
    let count: usize = axes.iter().map(|a| a.1.len()).product();
    let mut cells = Vec::new();
    for index in 0..count {
        let mut cfg = base.clone();
        let mut settings = BTreeMap::new();
        let mut label = String::new();
        let mut rest = index;
        for (name, steps) in axes.iter().rev() {
            let k = rest % steps.len();
            rest /= steps.len();
            for (p, v) in &steps[k] {
                set(&mut cfg, p, v)?;
                settings.insert(p.clone(), text(v));
            }
            // A short plain value names the cell. Anything long, or with
            // characters that do not belong in a folder name, is numbered.
            let plain = |v: &str| v.len() <= 16 && v.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_');
            let short = match steps[k].as_slice() {
                [(_, v)] if plain(&text(v)) => text(v),
                _ => k.to_string(),
            };
            label = format!("-{name}_{short}{label}");
        }
        let cell_name = format!("{}{label}", file.name);
        set(&mut cfg, "name", &Value::String(cell_name.clone()))?;
        Config::new_run_defaults(&mut cfg);
        let config: Config = serde_yaml::from_value(cfg).map_err(|e| format!("sweep cell {cell_name}: {e}"))?;
        config.validate().map_err(|e| format!("sweep cell {cell_name}: {e}"))?;
        let run_dir = runner::run_dir(out, &config);
        cells.push(Cell { index, name: cell_name, settings, config_hash: config.hash().hex(), run_dir: run_dir.display().to_string(), config: Some(Arc::new(config)) });
    }
    let seeds = file.seeds.or_else(|| cells.first().and_then(|c| c.config.as_ref().map(|c| c.seeds))).unwrap_or(1);
    Ok(Sweep { name: file.name, seeds, cells })
}

/// Where the run of a cell is, given the sweep's manifest and the folder
/// the manifest names for it. A sweep that was moved or copied, with its
/// manifest, still names the old place. The folder names carry the config
/// hash, so the run of that name beside the manifest is the cell's. The
/// place the manifest names is used only when there is no such run.
pub fn cell_dir(manifest: &Path, run_dir: &str) -> PathBuf {
    let named = PathBuf::from(run_dir);
    match (manifest.parent(), named.file_name()) {
        (Some(folder), Some(name)) if folder.join(name).join("manifest.json").is_file() => folder.join(name),
        _ => named,
    }
}

pub fn manifest_path(out: &Path, name: &str) -> PathBuf {
    out.join(format!("{name}.sweep.json"))
}

/// Run every cell and seed of a sweep. Safe to call again: finished seeds
/// are skipped and unfinished ones resume.
pub fn run(sweep: &Sweep, out: &Path, seeds: u32, opt: &Options) -> Res<Vec<Progress>> {
    std::fs::create_dir_all(out).or_else(|e| err(out.display(), e))?;
    let list: Vec<u32> = (0..seeds).collect();
    let mut jobs = Vec::new();
    for cell in &sweep.cells {
        let cfg = cell.config.clone().ok_or("sweep was not loaded from its file")?;
        let dir = runner::prepare_run(&cfg, out, &list)?;
        jobs.extend(list.iter().map(|&seed| JobSpec { cfg: cfg.clone(), seed, run_dir: dir.clone() }));
    }
    store::write_atomic(&manifest_path(out, &sweep.name), serde_json::to_string_pretty(sweep).unwrap().as_bytes())?;
    runner::run_jobs(&jobs, opt)
}

/// One row per cell: its settings and the median over seeds of each
/// measure, taken over the last tenth of the generations.
pub fn summarise(manifest: &Path) -> Res<(Sweep, Vec<BTreeMap<String, f64>>)> {
    let sweep: Sweep = serde_json::from_str(&std::fs::read_to_string(manifest).or_else(|e| err(manifest.display(), e))?).or_else(|e| err(manifest.display(), e))?;
    let median = |mut v: Vec<f64>| {
        v.retain(|x| !x.is_nan());
        v.sort_by(|a, b| a.total_cmp(b));
        if v.is_empty() { f64::NAN } else { (v[(v.len() - 1) / 2] + v[v.len() / 2]) * 0.5 }
    };
    let cols = ["foraging", "survivors", "learning_index_mean", "innate_bias_mean", "synapses_used", "caught", "neighbours", "memory_index_mean", "reversal_index_mean", "detour_success_mean"];
    let mut rows = Vec::new();
    for cell in &sweep.cells {
        let dir = Path::new(&cell.run_dir);
        let mut per_seed: Vec<Vec<f64>> = vec![Vec::new(); cols.len()];
        let mut seeds_done = 0.0;
        let mut generations = 0.0f64;
        for seed in 0..sweep.seeds {
            let Ok(data) = store::read_cols(&runner::seed_dir(dir, seed).join("generations.parquet"), &cols) else { continue };
            if data[0].is_empty() {
                continue;
            }
            seeds_done += 1.0;
            generations = generations.max(data[0].len() as f64);
            for (k, col) in data.iter().enumerate() {
                let have: Vec<f64> = col.iter().copied().filter(|x| !x.is_nan()).collect();
                let tail = (have.len() / 10).max(1).min(have.len());
                per_seed[k].push(median(have[have.len() - tail..].to_vec()));
            }
        }
        let mut row = BTreeMap::new();
        row.insert("cell".to_string(), cell.index as f64);
        row.insert("seeds_read".to_string(), seeds_done);
        row.insert("generations".to_string(), generations);
        for (k, name) in cols.iter().enumerate() {
            row.insert(name.to_string(), median(per_seed[k].clone()));
        }
        rows.push(row);
    }
    Ok((sweep, rows))
}

/// The axes of a sweep, read off its cells, and each cell's place on them.
pub fn axes(cells: &[Cell]) -> (Vec<(String, Vec<String>)>, Vec<Vec<usize>>) {
    let mut keys: Vec<&String> = cells.iter().flat_map(|c| c.settings.keys()).collect();
    keys.sort();
    keys.dedup();
    // For every setting: its values in order of first use, and which one
    // each cell has.
    let mut found: Vec<(String, Vec<String>, Vec<usize>)> = Vec::new();
    for key in keys {
        let mut values: Vec<String> = Vec::new();
        let places: Vec<usize> = cells
            .iter()
            .map(|c| {
                let v = c.settings.get(key).map_or("", |v| v.rsplit('/').next().unwrap_or(v)).to_string();
                values.iter().position(|x| *x == v).unwrap_or_else(|| {
                    values.push(v);
                    values.len() - 1
                })
            })
            .collect();
        if values.len() < 2 {
            continue;
        }
        let name = key.rsplit('.').next().unwrap_or(key).replace('_', " ");
        match found.iter_mut().find(|f| f.2 == places) {
            // Changes in step with a setting already seen: the same axis.
            Some(f) => {
                f.0 = format!("{} + {name}", f.0);
                for (a, b) in f.1.iter_mut().zip(&values) {
                    *a = format!("{a} / {b}");
                }
            }
            None => found.push((name, values, places)),
        }
    }
    // Slowest first: the axis whose value changes last down the list of
    // cells is the outermost one.
    found.sort_by_key(|f| std::cmp::Reverse(f.2.iter().position(|&p| p != f.2[0]).unwrap_or(0)));
    let at = (0..cells.len()).map(|i| found.iter().map(|f| f.2[i]).collect()).collect();
    (found.into_iter().map(|f| (f.0, f.1)).collect(), at)
}
