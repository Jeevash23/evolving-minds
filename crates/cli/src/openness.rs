//! `em openness`: open-endedness measures of a run, read back from what it
//! saved. Nothing is logged for them while a run is at work.
//!
//! The measures follow MODES (Dolson et al. 2019), adapted to this engine.
//! MODES counts the components of a population whose lineage lasts a set
//! number of generations, and asks how many of them are changed, new,
//! complex and evenly spread. With the genome as the component that is
//! degenerate here: mutation adds noise to every gene, so every child that
//! is not an elite has a genome never seen before, and change and novelty
//! both equal the number of lasting lineages. So the lasting lineages are
//! kept, and the rest is measured on what the logs hold:
//!
//! - who lasts, and how evenly the future is shared, from the lineage,
//! - how far back the common ancestor is, from the lineage,
//! - how far the population moved and how new it is, from whole genomes in
//!   the checkpoints,
//! - how much of the brain is in use, from the generation log.
//!
//! A step is a generation, or in an ecological run an epoch, where the
//! population of a step is everyone alive when the epoch ends.

use crate::learners;
use em_engine::config::Config;
use em_engine::evolve::LineageRow;
use em_engine::{runner, store, Run};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

pub struct OpennessOpt {
    /// One seed, or every seed of the run.
    pub seed: Option<u32>,
    /// Several seeds. Used when `seed` is None, and by a sweep.
    pub seeds: Option<Vec<u32>>,
    /// Steps a lineage must last to count. None is a tenth of the run.
    pub window: Option<u32>,
    /// Live a seed again to rebuild a lineage the run did not keep.
    pub relive: bool,
    pub threads: usize,
    pub quiet: bool,
}

const NONE: u32 = u32::MAX;
const LINEAGE_COLS: [&str; 6] = ["id", "parent_id", "generation", "birth_tick", "death_tick", "genome_hash"];

/// Every creature of one seed, in order of id. A parent always comes
/// before its children, and births never go back in time.
struct Tree {
    /// Place of the parent in this table, or NONE.
    parent: Vec<u32>,
    /// The generation, in a run with generations.
    step: Vec<i64>,
    birth: Vec<i64>,
    /// -1 for a creature still alive when an ecological run ended.
    death: Vec<i64>,
    /// The genome hash as the log gives it back. It is read as a float, so
    /// its lowest bits are lost, which leaves it good for telling genomes
    /// apart and for nothing else.
    genome: Vec<u64>,
}

impl Tree {
    /// From a compact lineage, which is already in order of id. It holds
    /// no genome hashes, so each creature gets a genome of its own unless
    /// the breeding rule says it is an unchanged copy of its parent: an
    /// elite of a run with generations, or any child when nothing mutates.
    fn from_compact(cfg: &Config, rows: &[store::CompactRow]) -> Result<Tree, String> {
        if rows.len() >= NONE as usize {
            return Err("the lineage is too large".into());
        }
        let n = cfg.population as i64;
        let frozen = cfg.genome.mutation_sigma == 0.0 && cfg.genome.zero_rate == 0.0;
        let mut t = Tree { parent: Vec::with_capacity(rows.len()), step: Vec::with_capacity(rows.len()), birth: Vec::with_capacity(rows.len()), death: Vec::with_capacity(rows.len()), genome: Vec::with_capacity(rows.len()) };
        for (i, r) in rows.iter().enumerate() {
            if r.id != i as i64 || r.parent_id >= r.id {
                return Err(format!("creature {} of the compact lineage is out of order", r.id));
            }
            let copy = r.parent_id >= 0 && (frozen || (!cfg.ecological() && (r.id % n) < cfg.selection.elites as i64));
            t.genome.push(if copy { t.genome[r.parent_id as usize] } else { i as u64 });
            t.parent.push(if r.parent_id < 0 { NONE } else { r.parent_id as u32 });
            t.step.push(r.generation);
            t.birth.push(r.birth_tick);
            t.death.push(r.death_tick);
        }
        Ok(t)
    }

    /// From the columns named in LINEAGE_COLS, in any order of rows.
    fn new(cols: &[Vec<f64>]) -> Result<Tree, String> {
        let n = cols[0].len();
        if n >= NONE as usize || cols.iter().any(|c| c.len() != n) {
            return Err("the lineage is too large or its columns differ in length".into());
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| cols[0][a].total_cmp(&cols[0][b]));
        let ids: Vec<i64> = order.iter().map(|&k| cols[0][k] as i64).collect();
        if ids.windows(2).any(|w| w[0] == w[1]) {
            return Err("the lineage holds one creature twice".into());
        }
        let mut parent = Vec::with_capacity(n);
        for (i, &k) in order.iter().enumerate() {
            let p = cols[1][k] as i64;
            parent.push(if p < 0 {
                NONE
            } else {
                match ids.binary_search(&p) {
                    Ok(at) if at < i => at as u32,
                    _ => return Err(format!("creature {} names parent {p}, which is not an earlier creature of the lineage", ids[i])),
                }
            });
        }
        let col = |c: usize| order.iter().map(|&k| cols[c][k] as i64).collect::<Vec<i64>>();
        let t = Tree { parent, step: col(2), birth: col(3), death: col(4), genome: order.iter().map(|&k| cols[5][k].to_bits()).collect() };
        if t.birth.windows(2).any(|w| w[0] > w[1]) {
            return Err("the lineage is not in order of birth".into());
        }
        Ok(t)
    }
}

/// The population of every step. With `life` set the run is ecological and
/// the population of step e is whoever was alive when epoch e ended, at
/// tick (e + 1) * life. A birth on that tick counts and a death on it does
/// not, which is how the engine counts the epoch's population itself.
fn populations(tree: &Tree, life: Option<i64>, steps: usize) -> Vec<Vec<u32>> {
    let mut pops = vec![Vec::new(); steps];
    // The first epoch whose end is at or after a tick.
    let epoch = |tick: i64, life: i64| if tick <= life { 0 } else { ((tick + life - 1) / life - 1) as usize };
    for i in 0..tree.parent.len() {
        match life {
            None => {
                if let Some(p) = usize::try_from(tree.step[i]).ok().and_then(|s| pops.get_mut(s)) {
                    p.push(i as u32);
                }
            }
            Some(life) => {
                let end = if tree.death[i] < 0 { steps } else { epoch(tree.death[i], life).min(steps) };
                for p in pops.iter_mut().take(end).skip(epoch(tree.birth[i], life)) {
                    p.push(i as u32);
                }
            }
        }
    }
    pops
}

/// What lasts a window of steps, for every step that has a population one
/// window later.
#[derive(Default)]
struct Lasting {
    persistent: Vec<f64>,
    entropy: Vec<f64>,
    effective: Vec<f64>,
    newcomers: Vec<f64>,
    links: Vec<f64>,
    components: u64,
    changed: u64,
    novel: u64,
}

fn entropy(counts: impl Iterator<Item = u64>, total: u64) -> f64 {
    if total == 0 {
        return f64::NAN;
    }
    counts.map(|c| c as f64 / total as f64).map(|p| -p * p.ln()).sum::<f64>().max(0.0)
}

/// The creatures of each step that last `w` steps, and how the population
/// `w` steps later is shared among them.
fn lasting(tree: &Tree, pops: &[Vec<u32>], life: Option<i64>, w: usize) -> Lasting {
    // Was this creature born after the population of step t was taken?
    // Ids are in order of birth, so once one creature was not, none below it was.
    let after = |i: u32, t: usize| match life {
        None => tree.step[i as usize] > t as i64,
        Some(life) => tree.birth[i as usize] > (t as i64 + 1) * life,
    };
    let mut out = Lasting::default();
    let (mut seen, mut before): (BTreeSet<u64>, BTreeSet<u64>) = Default::default();
    for t in 0..pops.len().saturating_sub(w) {
        // Walk the later population back to step t. Lines that meet are
        // merged, and each carries how many creatures and births it stands for.
        let later = &pops[t + w];
        let mut lines: BTreeMap<u32, (u64, u64)> = later.iter().map(|&i| (i, (1, 0))).collect();
        let mut orphans = 0u64;
        while let Some((&i, &(count, births))) = lines.last_key_value() {
            if !after(i, t) {
                break;
            }
            lines.remove(&i);
            match tree.parent[i as usize] {
                NONE => orphans += count,
                p => {
                    let e = lines.entry(p).or_insert((0, 0));
                    e.0 += count;
                    e.1 += births + count;
                }
            }
        }
        let total: u64 = lines.values().map(|v| v.0).sum();
        let h = entropy(lines.values().map(|v| v.0), total);
        out.persistent.push(lines.len() as f64);
        out.entropy.push(h);
        out.effective.push(h.exp());
        out.newcomers.push(if later.is_empty() { f64::NAN } else { orphans as f64 / later.len() as f64 });
        out.links.push(if total == 0 { f64::NAN } else { lines.values().map(|v| v.1).sum::<u64>() as f64 / total as f64 });
        // MODES as published, with the genome as the component.
        let now: BTreeSet<u64> = lines.keys().map(|&i| tree.genome[i as usize]).collect();
        if t > 0 {
            out.components += now.len() as u64;
            out.changed += now.difference(&before).count() as u64;
            out.novel += now.difference(&seen).count() as u64;
        }
        seen.extend(now.iter().copied());
        before = now;
    }
    out
}

/// How far back the most recent common ancestor of each population was
/// born, in steps. NaN where a population has no common ancestor.
fn coalescence(tree: &Tree, pops: &[Vec<u32>], life: Option<i64>) -> Vec<f64> {
    let mut depth = Vec::with_capacity(pops.len());
    for (t, pop) in pops.iter().enumerate() {
        // Lift the youngest line to its parent until one line is left. A
        // common ancestor is older than everything below it, so the line
        // left over is the most recent one.
        let mut lines: BTreeSet<u32> = pop.iter().copied().collect();
        let mut found = !lines.is_empty();
        while lines.len() > 1 {
            let i = lines.pop_last().unwrap();
            match tree.parent[i as usize] {
                NONE => {
                    found = false;
                    break;
                }
                p => {
                    lines.insert(p);
                }
            }
        }
        depth.push(match (found, lines.first(), life) {
            (true, Some(&a), None) => (t as i64 - tree.step[a as usize]) as f64,
            (true, Some(&a), Some(life)) => ((t as i64 + 1) * life - tree.birth[a as usize]) as f64 / life as f64,
            _ => f64::NAN,
        });
    }
    depth
}

/// Windows to show beside the chosen one: 1, 2, 5, 10, 20 and so on, as
/// far as the run is long.
fn ladder(steps: usize, w: usize) -> Vec<usize> {
    let mut v = vec![w];
    let mut ten = 1;
    while ten < steps {
        v.extend([ten, 2 * ten, 5 * ten]);
        ten *= 10;
    }
    v.retain(|&x| x < steps);
    v.sort_unstable();
    v.dedup();
    v
}

/// Live a seed again from generation 0 and return its lineage, as the
/// columns in LINEAGE_COLS, with the number of saved checkpoints it was
/// checked against. Every draw comes from the config hash, the seed and
/// the generation, so this is the run's own life. Each checkpoint on the
/// way must hold the same genomes and parents to the last bit.
fn relive(cfg: &Config, dir: &Path, seed: u32, quiet: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
    let (rows, checked) = relive_rows(cfg, dir, seed, quiet)?;
    let col = |f: fn(&LineageRow) -> i64| rows.iter().map(|r| f(r) as f64).collect::<Vec<f64>>();
    Ok((vec![col(|r| r.id), col(|r| r.parent_id), col(|r| r.generation), col(|r| r.birth_tick), col(|r| r.death_tick), col(|r| r.genome_hash)], checked))
}

/// The lineage rows of a seed lived again, and how many saved checkpoints
/// the second life was held to.
fn relive_rows(cfg: &Config, dir: &Path, seed: u32, quiet: bool) -> Result<(Vec<LineageRow>, usize), String> {
    let sdir = runner::seed_dir(dir, seed);
    let saved: BTreeMap<u32, std::path::PathBuf> = store::list_checkpoints(&sdir).into_iter().filter_map(|p| learners::checkpoint_gen(&p).map(|g| (g, p))).collect();
    let last = *saved.keys().next_back().ok_or(format!("seed {seed}: no checkpoint to check a second life against"))?;
    let mut run = Run::new(Arc::new(cfg.clone()), seed);
    let mut rows: Vec<LineageRow> = Vec::with_capacity(run.n * last as usize);
    let mut checked = 0;
    loop {
        if let Some(path) = saved.get(&run.gen) {
            let c = store::read_checkpoint(path, &run.hash, seed)?;
            let same = c.parents == run.parents && c.genomes.len() == run.genomes.len() && c.genomes.iter().zip(&run.genomes).all(|(a, b)| a.to_bits() == b.to_bits());
            if !same {
                return Err(format!("seed {seed}: the life lived again does not match the checkpoint of generation {}. Was the run made by another engine version, or started from a genome file that has moved?", run.gen));
            }
            checked += 1;
        }
        if run.gen >= last {
            break;
        }
        if !quiet && run.gen % 100 == 0 {
            eprintln!("seed {seed:03}  living generation {:>5}/{last} again for its lineage", run.gen);
        }
        run.begin_generation();
        run.run_life(None);
        run.lineage(&mut rows);
        run.rank_by_energy();
        run.breed();
    }
    Ok((rows, checked))
}

pub struct ReliveOpt {
    pub seed: Option<u32>,
    pub seeds: Option<Vec<u32>>,
    pub threads: usize,
    pub quiet: bool,
}

/// `em relive`: live seeds again once and keep their lineage, so that `em
/// openness` never has to live them again.
///
/// For each seed of a run, or of every cell of a sweep, that kept no
/// lineage: the seed is lived again from generation 0, every saved
/// checkpoint on the way must hold the same genomes and parents to the
/// last bit, and then the parents of every generation are written as
/// `lineage.relived` in the seed's folder, in the format of a compact
/// lineage. Nothing the run wrote is changed. A seed that already has a
/// lineage of any kind is passed over, so the command can be stopped and
/// started again.
pub fn relive_store(target: &Path, o: &ReliveOpt) -> Result<(Value, String), String> {
    // The runs to go through: one, or the cells of a sweep.
    let dirs: Vec<std::path::PathBuf> = if target.extension().is_some_and(|e| e == "json") {
        let sweep: em_engine::sweep::Sweep = serde_json::from_str(&std::fs::read_to_string(target).map_err(|e| format!("{}: {e}", target.display()))?).map_err(|e| format!("{}: {e}", target.display()))?;
        sweep.cells.iter().map(|c| em_engine::sweep::cell_dir(target, &c.run_dir)).collect()
    } else {
        vec![target.to_path_buf()]
    };
    let mut runs = Vec::new();
    let mut jobs: Vec<(usize, u32)> = Vec::new();
    for dir in dirs {
        let (cfg, m) = runner::load_run(&dir)?;
        if cfg.ecological() {
            return Err(format!("{}: an ecological run cannot be lived again for its lineage. It has to keep one as it runs, with log.lineage or log.compact_lineage", dir.display()));
        }
        let seeds: Vec<u32> = match (&o.seed, &o.seeds) {
            (Some(s), _) => vec![*s],
            (None, Some(list)) => list.clone(),
            (None, None) => m.seeds.clone(),
        };
        jobs.extend(seeds.into_iter().filter(|s| m.seeds.contains(s)).map(|s| (runs.len(), s)));
        // The file is stamped with the simulation number of its run.
        let sim = m.engine_version.rsplit("sim-").next().and_then(|n| n.parse::<u32>().ok()).unwrap_or(em_engine::config::SIM);
        runs.push((dir, cfg, sim));
    }
    let done = std::sync::atomic::AtomicUsize::new(0);
    let rows: Vec<Value> = runner::parallel(jobs.len(), o.threads, |j| {
        let (r, seed) = jobs[j];
        let (dir, cfg, sim) = &runs[r];
        let sdir = runner::seed_dir(dir, seed);
        let mut row = json!({ "run_dir": dir.display().to_string(), "seed": seed });
        let have = [("lineage.parquet", sdir.join("lineage.parquet")), ("lineage.compact", store::compact_path(&sdir)), ("lineage.relived", store::relived_path(&sdir))].into_iter().find(|(_, p)| p.is_file());
        match have {
            Some((name, path)) => {
                row["status"] = json!("kept");
                row["lineage"] = json!(name);
                row["bytes"] = json!(std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0));
            }
            None => {
                let started = std::time::Instant::now();
                let stored = relive_rows(cfg, dir, seed, true).and_then(|(lineage, checked)| {
                    let n = cfg.population;
                    let parents: Vec<Vec<i32>> = lineage.chunks_exact(n).skip(1).map(|g| g.iter().map(|c| (c.parent_id - (c.generation - 1) * n as i64) as i32).collect()).collect();
                    let bytes = store::write_relived(&sdir, cfg, &cfg.hash(), seed, *sim, &parents)?;
                    Ok((bytes, checked, parents.len() + 1))
                });
                match stored {
                    Ok((bytes, checked, generations)) => {
                        row["status"] = json!("written");
                        row["lineage"] = json!("lineage.relived");
                        row["bytes"] = json!(bytes);
                        row["checkpoints_matched"] = json!(checked);
                        row["generations"] = json!(generations);
                        row["seconds"] = json!((started.elapsed().as_secs_f64() * 100.0).round() / 100.0);
                    }
                    Err(e) => {
                        row["status"] = json!("failed");
                        row["error"] = json!(e);
                    }
                }
            }
        }
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if !o.quiet {
            eprintln!("{k} of {}  {} seed {seed:03}  {}", jobs.len(), dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), row["status"].as_str().unwrap_or(""));
        }
        row
    });
    let count = |s: &str| rows.iter().filter(|r| r["status"] == s).count();
    let bytes = |s: &str| rows.iter().filter(|r| r["status"] == s).map(|r| r["bytes"].as_u64().unwrap_or(0)).sum::<u64>();
    let seconds: f64 = rows.iter().filter_map(|r| r["seconds"].as_f64()).sum();
    let (written, kept, failed) = (count("written"), count("kept"), count("failed"));
    let mut text = format!("{}: {} seeds. {written} lived again and stored ({} bytes, {:.0} s of living), {kept} already had a lineage, {failed} failed.", target.display(), rows.len(), bytes("written"), seconds);
    for r in rows.iter().filter(|r| r["status"] == "failed").take(8) {
        text += &format!("\n  {} seed {}: {}", r["run_dir"].as_str().unwrap_or(""), r["seed"], r["error"].as_str().unwrap_or(""));
    }
    let relived: u64 = rows.iter().filter(|r| r["lineage"] == "lineage.relived").map(|r| r["bytes"].as_u64().unwrap_or(0)).sum();
    let v = json!({
        "target": target.display().to_string(), "seeds": rows.len(), "written": written, "kept": kept, "failed": failed,
        "bytes_written": bytes("written"), "bytes_of_relived_lineages": relived, "seconds_of_living": (seconds * 100.0).round() / 100.0,
        "what": "A seed with status written was lived again from generation 0, matched every saved checkpoint to the last bit, and has its parents stored as lineage.relived in its folder. A seed with status kept already had a lineage and was not touched.",
        "rows": rows,
    });
    Ok((v, text))
}

/// The creatures alive in the latest checkpoint of an ecological seed, as
/// lineage columns with a death tick of -1, and the epoch the checkpoint
/// starts. A run writes its living to the lineage only when it ends, so
/// this is what lets an unfinished run be read: the lineage holds everyone
/// who has died, and the checkpoint everyone who has not.
fn living_columns(cfg: &Config, dir: &Path, seed: u32) -> Result<(Vec<Vec<f64>>, u32), String> {
    let (cfg2, mut run, path) = learners::restore(dir, seed, None, None)?;
    let c = store::read_checkpoint(&path, &cfg2.hash(), seed)?;
    if c.eco.is_empty() {
        return Err(format!("{}: holds no world, so it cannot say who was alive", path.display()));
    }
    run.restore_eco(&c.eco)?;
    let eco = run.eco.as_ref().ok_or("not an ecological run")?;
    let g = run.genome_len();
    let mut live: Vec<usize> = run.world.live.iter().map(|&i| i as usize).collect();
    live.sort_by_key(|&i| eco.ids[i]);
    let col = |f: &dyn Fn(usize) -> f64| live.iter().map(|&i| f(i)).collect::<Vec<f64>>();
    let _ = cfg;
    Ok((
        vec![
            col(&|i| eco.ids[i] as f64),
            col(&|i| eco.parent_ids[i] as f64),
            col(&|_| c.gen as f64),
            col(&|i| eco.born[i] as f64),
            col(&|_| -1.0),
            // As the log would give it back: the hash as a whole number, read as a float.
            col(&|i| em_engine::key::hash_f32(&run.genomes[i * g..(i + 1) * g]) as i64 as f64),
        ],
        c.gen,
    ))
}

/// For `em niches --lines`: every creature alive when `epochs` epochs of an
/// ecological seed had ended, by identity, with the identity of its
/// ancestor that was alive `w` epochs earlier. None where its line began
/// later, which is the line of a newcomer. The rule is the one `lasting`
/// uses, so the ancestors are the persistent creatures of that step.
pub(crate) fn lines_back(dir: &Path, cfg: &Config, seed: u32, epochs: usize, w: usize) -> Result<Vec<(i64, Option<i64>)>, String> {
    if !cfg.ecological() {
        return Err("lines are traced for ecological runs only".into());
    }
    let sdir = runner::seed_dir(dir, seed);
    let logged = store::read_cols(&sdir.join("generations.parquet"), &["population"]).map_err(|e| format!("seed {seed}: {e}"))?[0].len();
    if epochs == 0 || epochs > logged {
        return Err(format!("seed {seed}: the checkpoint is of epoch {epochs} and the log holds {logged} epochs"));
    }
    if w >= epochs {
        return Err(format!("seed {seed}: a line cannot be traced {w} epochs back from epoch {epochs}"));
    }
    let life = cfg.lifetime_ticks as i64;
    let path = sdir.join("lineage.parquet");
    let (tree, ids): (Tree, Vec<i64>) = if path.is_file() {
        let mut cols = store::read_cols(&path, &LINEAGE_COLS)?;
        if !cols[4].iter().any(|&d| d < 0.0) {
            // Not finished: the living are in the latest checkpoint.
            let (living, epoch) = living_columns(cfg, dir, seed)?;
            if epoch as usize != logged {
                return Err(format!("seed {seed}: this run is not finished and its latest checkpoint is of epoch {epoch} while its log holds {logged} epochs. Try again after its next checkpoint"));
            }
            for (c, more) in cols.iter_mut().zip(living) {
                c.extend(more);
            }
        }
        let mut ids: Vec<i64> = cols[0].iter().map(|&x| x as i64).collect();
        ids.sort_unstable();
        (Tree::new(&cols).map_err(|e| format!("seed {seed}: {e}"))?, ids)
    } else if store::compact_path(&sdir).is_file() {
        let (_, rows) = store::read_compact(&sdir, &cfg.hash(), seed, logged, life)?;
        let ids = (0..rows.len() as i64).collect();
        (Tree::from_compact(cfg, &rows).map_err(|e| format!("seed {seed}: {e}"))?, ids)
    } else {
        return Err(format!("seed {seed}: this run kept no lineage (log.lineage and log.compact_lineage are false), so no line can be traced"));
    };
    let pops = populations(&tree, Some(life), logged);
    let then = (epochs - w) as i64 * life;
    Ok(pops[epochs - 1]
        .iter()
        .map(|&i| {
            // Lift to the ancestor born by the end of the earlier epoch.
            let mut a = i;
            while tree.birth[a as usize] > then {
                a = tree.parent[a as usize];
                if a == NONE {
                    return (ids[i as usize], None);
                }
            }
            (ids[i as usize], Some(ids[a as usize]))
        })
        .collect())
}

/// The creatures a checkpoint holds: the population about to live that
/// generation, or in an ecological run whoever was alive at that moment.
struct Shot {
    gen: u32,
    genes: usize,
    genomes: Vec<f32>,
    /// Generation-0 ancestor of each creature. Empty in an ecological run,
    /// where a newcomer's root is a slot and not a founder.
    roots: Vec<u32>,
}

fn shots(cfg: &Config, dir: &Path, seed: u32) -> Result<Vec<Shot>, String> {
    let hash = cfg.hash();
    let genes = |all: usize| all / cfg.population.max(1);
    let mut world = cfg.ecological().then(|| Run::new(Arc::new(cfg.clone()), seed));
    let mut out = Vec::new();
    for path in store::list_checkpoints(&runner::seed_dir(dir, seed)) {
        let c = store::read_checkpoint(&path, &hash, seed)?;
        let g = genes(c.genomes.len());
        if g == 0 || c.genomes.len() != g * cfg.population {
            return Err(format!("{}: does not hold a whole number of genomes", path.display()));
        }
        out.push(match world.as_mut() {
            None => Shot { gen: c.gen, genes: g, genomes: c.genomes, roots: c.roots },
            Some(run) => {
                // Slots of the dead still hold old genomes. The world says who lives.
                if c.eco.is_empty() {
                    return Err(format!("{}: holds no world, so it cannot say who was alive", path.display()));
                }
                run.restore(c.gen, c.genomes, c.parents, c.roots, c.good_early, c.good_late);
                run.restore_eco(&c.eco)?;
                let mut live: Vec<usize> = run.world.live.iter().map(|&i| i as usize).collect();
                live.sort_unstable();
                Shot { gen: c.gen, genes: g, genomes: live.iter().flat_map(|&i| run.genomes[i * g..(i + 1) * g].iter().copied()).collect(), roots: Vec::new() }
            }
        });
    }
    Ok(out)
}

/// Squared Euclidean distance over genes. It gives up, with a sum above
/// `stop`, as soon as the distance is known to be above `stop`.
fn dist2(a: &[f32], b: &[f32], stop: f64) -> f64 {
    let mut s = 0.0f64;
    for (x, y) in a.chunks(32).zip(b.chunks(32)) {
        s += x.iter().zip(y).map(|(&p, &q)| (p as f64 - q as f64) * (p as f64 - q as f64)).sum::<f64>();
        if s > stop {
            break;
        }
    }
    s
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    match v.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

fn mean(v: &[f64]) -> f64 {
    let have: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    if have.is_empty() { f64::NAN } else { have.iter().sum::<f64>() / have.len() as f64 }
}

fn tidy(x: f64) -> f64 {
    let y = (x * 1e6).round() / 1e6;
    if y == 0.0 { 0.0 } else { y }
}

/// A number for the reply. NaN, which stands for "none", becomes null.
fn num(x: f64) -> Value {
    if x.is_finite() { json!(tidy(x)) } else { Value::Null }
}

fn nums(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|&x| num(x)).collect())
}

fn show(x: f64, places: usize) -> String {
    if x.is_finite() { format!("{x:.places$}") } else { "none".into() }
}

/// One row per checkpoint, and the novelty threshold.
fn checkpoint_measures(shots: &[Shot]) -> (Vec<Value>, f64) {
    let rows = |s: &Shot| s.genomes.len() / s.genes;
    // Mean genome and spread of each checkpoint.
    let centre: Vec<(Vec<f64>, f64)> = shots.iter().map(|s| {
        let n = rows(s);
        let mut mu = vec![0.0f64; s.genes];
        for row in s.genomes.chunks_exact(s.genes) {
            mu.iter_mut().zip(row).for_each(|(m, &x)| *m += x as f64);
        }
        mu.iter_mut().for_each(|m| *m /= n.max(1) as f64);
        let sq: f64 = s.genomes.chunks_exact(s.genes).map(|row| row.iter().zip(&mu).map(|(&x, m)| (x as f64 - m) * (x as f64 - m)).sum::<f64>()).sum();
        (mu, if n == 0 { f64::NAN } else { (sq / n as f64).sqrt() })
    }).collect();
    // The usual distance to the nearest neighbour inside the first checkpoint.
    let threshold = shots.first().map_or(f64::NAN, |s| {
        let all: Vec<&[f32]> = s.genomes.chunks_exact(s.genes).collect();
        let mut near: Vec<f64> = (0..all.len()).filter(|_| all.len() > 1).map(|i| {
            let mut best = f64::INFINITY;
            for (j, other) in all.iter().enumerate() {
                if j != i {
                    best = best.min(dist2(all[i], other, best));
                }
            }
            best.sqrt()
        }).collect();
        median(&mut near)
    });
    let mut out = Vec::new();
    for (k, s) in shots.iter().enumerate() {
        let mut row = json!({ "generation": s.gen, "creatures": rows(s), "spread": num(centre[k].1), "change": Value::Null, "change_per_generation": Value::Null, "novelty": Value::Null, "novelty_distance": Value::Null });
        if k > 0 && shots[k - 1].genes == s.genes {
            let moved = centre[k].0.iter().zip(&centre[k - 1].0).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
            let change = moved / ((centre[k].1 + centre[k - 1].1) / 2.0);
            row["change"] = num(change);
            row["change_per_generation"] = num(change / (s.gen - shots[k - 1].gen).max(1) as f64);
            // Nearest genome in every earlier checkpoint, newest first,
            // because the nearest is most often there.
            let mut near: Vec<f64> = s.genomes.chunks_exact(s.genes).map(|x| {
                let mut best = f64::INFINITY;
                for earlier in shots[..k].iter().rev() {
                    for y in earlier.genomes.chunks_exact(s.genes) {
                        best = best.min(dist2(x, y, best));
                    }
                }
                best.sqrt()
            }).collect();
            if !near.is_empty() && threshold.is_finite() {
                row["novelty"] = num(near.iter().filter(|&&d| d > threshold).count() as f64 / near.len() as f64);
                row["novelty_distance"] = num(median(&mut near) / threshold);
            }
        }
        if !s.roots.is_empty() {
            let mut founders: BTreeMap<u32, u64> = BTreeMap::new();
            for &r in &s.roots {
                *founders.entry(r).or_insert(0) += 1;
            }
            row["founders"] = json!(founders.len());
            row["founders_effective_number"] = num(entropy(founders.values().copied(), s.roots.len() as u64).exp());
        }
        out.push(row);
    }
    (out, threshold)
}

fn definitions() -> Value {
    json!({
        "step": "A step is a generation in a run with generations and an epoch of lifetime_ticks ticks in an ecological run, where the population of a step is everyone alive when the epoch ends.",
        "window": "The window W is the number of steps a lineage must last to count, which is the filter length of MODES.",
        "persistent": "A creature of step g is persistent when it or at least one of its descendants is in the population of step g + W, and the series gives the number of such creatures for every g up to W steps before the end.",
        "entropy": "Each persistent creature of step g has a share, which is the part of the population of step g + W that descends from it among all that descend from step g, and entropy is the Shannon entropy of those shares in nats.",
        "effective_number": "The effective number is exp of that entropy, so it is 1 when one creature owns the whole future and equals the persistent count when the future is split evenly.",
        "newcomer_share": "The part of the population of step g + W with no ancestor in step g, which can be above 0 only in an ecological run, where creatures with random genomes arrive when the world is nearly empty.",
        "by_window": "The mean number of persistent creatures and the mean of their effective number for a ladder of other windows, which shows how fast lineages are lost as the window grows.",
        "window_generations": "The mean number of births between a creature of step g + W and its ancestor of step g, which is W in a run with generations and says how many generations an ecological window holds.",
        "coalescence_mean": "The mean of coalescence_depth over every step that has a common ancestor, and coalescence_mean_last_tenth is the same over the last tenth of the steps.",
        "coalescence_depth": "How many steps before step g the most recent common ancestor of the whole population of step g was born, or null while the population still descends from more than one founder, and in an ecological run it is counted in epochs from the end of epoch g back to the tick the ancestor was born, so it need not be whole.",
        "genotype_modes": "MODES as published with the genome as the component, summed over every step from the second on, where components is the number of distinct genomes among persistent creatures, changed is how many of them were not persistent one step earlier and novel is how many had never been persistent before.",
        "spread": "The root mean square Euclidean distance over genes between the creatures of a checkpoint and their mean genome.",
        "change": "The Euclidean distance between the mean genomes of two consecutive checkpoints divided by the mean of their two spreads, and change_per_generation divides that by the steps between them.",
        "novelty": "The share of a checkpoint's creatures whose nearest genome in all earlier checkpoints is farther than novelty_threshold, which is the median distance from a creature of the first checkpoint to its nearest neighbour in that checkpoint.",
        "novelty_distance": "The median over a checkpoint's creatures of the distance to the nearest genome in all earlier checkpoints, in units of novelty_threshold.",
        "founders": "The number of creatures of generation 0 with a descendant in a checkpoint's population, read from the roots the checkpoint holds, with the effective number of their shares, for runs with generations only.",
        "predators": "Only for a run whose predators live in the world (predators.living). The same lineage measures for the predators as a second population, read from predators.compact, with alive as the number of predators at the end of each epoch. A window is the same number of epochs as for the prey. Change and novelty between checkpoints are not reported for predators.",
        "complexity": "The logged share of synapses and of neurons in use at the first and the last step and their difference, which is a structural proxy for complexity and says nothing about what a brain computes. For a brain whose number of units is inherited (grow) the shares are of the largest brain allowed, and units_first, units_last and units_most give the mean number of units a creature has at the first and the last step and the most any creature ever had.",
    })
}

/// The lineage measures of the predators of one seed, where predators
/// live in the world: the same series and summary the prey get, read from
/// `predators.compact`. The populations rebuilt from it must be the ones
/// the run logged as `predators_alive`.
fn predator_report(sdir: &Path, cfg: &Config, seed: u32, logged: usize, w: usize) -> Result<Value, String> {
    let life = cfg.lifetime_ticks as i64;
    let alive = store::read_cols(&sdir.join("generations.parquet"), &["predators_alive"])?.remove(0);
    let (_, rows) = store::read_compact_at(&store::pred_compact_path(sdir), &cfg.hash(), seed, logged, life)?;
    let tree = Tree::from_compact(cfg, &rows).map_err(|e| format!("seed {seed}, predators: {e}"))?;
    let pops = populations(&tree, Some(life), logged);
    if alive.len() != logged || pops.iter().zip(&alive).any(|(p, &n)| p.len() as f64 != n) {
        return Err(format!("seed {seed}: the predators' lineage does not give the numbers of predators the run logged, so nothing is reported from it"));
    }
    let l = lasting(&tree, &pops, Some(life), w);
    let depth = coalescence(&tree, &pops, Some(life));
    let tenth = (logged / 10).max(1).min(depth.len());
    let by_window: Vec<Value> = ladder(logged, w).into_iter().map(|k| {
        let l = lasting(&tree, &pops, Some(life), k);
        json!({ "window": k, "persistent_mean": num(mean(&l.persistent)), "effective_number_mean": num(mean(&l.effective)) })
    }).collect();
    Ok(json!({
        "lineage": "predators.compact",
        "creatures": rows.len(),
        "series": { "alive": nums(&alive), "persistent": nums(&l.persistent), "entropy": nums(&l.entropy), "effective_number": nums(&l.effective), "coalescence_depth": nums(&depth), "newcomer_share": nums(&l.newcomers), "window_generations": nums(&l.links) },
        "by_window": by_window,
        "summary": {
            "alive_mean": num(mean(&alive)),
            "persistent_mean": num(mean(&l.persistent)), "effective_number_mean": num(mean(&l.effective)), "newcomer_share_mean": num(mean(&l.newcomers)),
            "window_generations_mean": num(mean(&l.links)), "coalescence_mean": num(mean(&depth)), "coalescence_mean_last_tenth": num(mean(&depth[depth.len() - tenth..])),
            "steps_without_common_ancestor": depth.iter().filter(|d| d.is_nan()).count(),
        },
    }))
}

struct SeedReport {
    entry: Value,
    summary: Value,
    /// The checkpoint table, for the text of a single seed.
    table: String,
}

/// One seed. None if it has logged nothing yet.
fn seed_report(dir: &Path, cfg: &Config, seed: u32, w: usize, o: &OpennessOpt) -> Result<Option<SeedReport>, String> {
    let sdir = runner::seed_dir(dir, seed);
    let Ok(log) = store::read_cols(&sdir.join("generations.parquet"), &["population", "synapses_used", "neurons_used"]) else { return Ok(None) };
    let logged = log[0].len();
    if logged == 0 {
        return Ok(None);
    }
    let eco = cfg.ecological();
    let life = eco.then_some(cfg.lifetime_ticks as i64);
    let mut notes: Vec<String> = Vec::new();

    // The lineage: as the run saved it, in full or compact, or lived
    // again, or not at all. Asking to live the seed again takes that over
    // a compact lineage, so one can be checked against the other.
    let path = sdir.join("lineage.parquet");
    // A compact lineage the run wrote, or one stored later by `em relive`.
    let compact_file = [("lineage.compact", store::compact_path(&sdir)), ("lineage.relived", store::relived_path(&sdir))].into_iter().find(|(_, p)| p.is_file());
    let compact = compact_file.is_some() && !path.is_file() && !(o.relive && !eco);
    let mut compact_tree = None;
    let (source, cols, checked) = if path.is_file() {
        let mut cols = store::read_cols(&path, &LINEAGE_COLS)?;
        if eco && !cols[4].iter().any(|&d| d < 0.0) {
            // Not finished. The living are in the latest checkpoint, which
            // was written at the same moment as the logs.
            let (living, epoch) = living_columns(cfg, dir, seed)?;
            if epoch as usize != logged {
                return Err(format!("seed {seed}: this ecological run is not finished, and its latest checkpoint is of epoch {epoch} while its log holds {logged} epochs, so who is alive cannot be read. Try again after its next checkpoint"));
            }
            for (c, more) in cols.iter_mut().zip(living) {
                c.extend(more);
            }
            notes.push(format!("This run is not finished. It is read as it stood at its latest checkpoint, after {logged} epochs, with the creatures alive then taken from that checkpoint."));
        }
        ("lineage.parquet", Some(cols), None)
    } else if compact {
        let (name, file) = compact_file.expect("a compact lineage");
        let (_, rows) = store::read_compact_at(&file, &cfg.hash(), seed, logged, cfg.lifetime_ticks as i64)?;
        compact_tree = Some(Tree::from_compact(cfg, &rows).map_err(|e| format!("seed {seed}: {e}"))?);
        (name, None, None)
    } else if eco {
        return Err(format!("seed {seed}: this ecological run kept no lineage (log.lineage and log.compact_lineage are false), and without it nobody can say who was alive at each epoch"));
    } else if o.relive {
        let (cols, checked) = relive(cfg, dir, seed, o.quiet)?;
        ("relived", Some(cols), Some(checked))
    } else {
        notes.push("This run kept no lineage (log.lineage is false), so the persistent lineages, their shares and the common ancestor are not reported. Add --relive to live the seed again and rebuild its lineage, which takes about as long as the seed took to run, or run em relive once to store it for good.".into());
        ("none", None, None)
    };
    let mut steps = logged;
    let tree = match (cols, compact_tree) {
        (Some(cols), _) => Some(Tree::new(&cols).map_err(|e| format!("seed {seed}: {e}"))?),
        (None, t) => t,
    };
    let lineage = match tree {
        None => None,
        Some(tree) => {
            if !eco {
                steps = tree.step.last().map_or(0, |&s| s as usize + 1);
            }
            let pops = populations(&tree, life, steps);
            // The populations must be the ones the run counted.
            if steps != logged || pops.iter().zip(&log[0]).any(|(p, &n)| p.len() as f64 != n) {
                return Err(format!("seed {seed}: the lineage does not give the populations the run logged, so nothing is reported from it"));
            }
            if steps <= w {
                notes.push(format!("This seed has {steps} steps, which is not more than the window of {w}, so no lineage has had time to count as persistent."));
            }
            let by_window: Vec<Value> = ladder(steps, w).into_iter().map(|k| {
                let l = lasting(&tree, &pops, life, k);
                json!({ "window": k, "persistent_mean": num(mean(&l.persistent)), "effective_number_mean": num(mean(&l.effective)) })
            }).collect();
            Some((lasting(&tree, &pops, life, w), coalescence(&tree, &pops, life), by_window))
        }
    };

    // Whole genomes at the checkpoints.
    let (checkpoints, threshold) = match shots(cfg, dir, seed) {
        Ok(s) => checkpoint_measures(&s),
        Err(e) => {
            notes.push(format!("The checkpoints could not be read, so change and novelty are not reported. {e}"));
            (Vec::new(), f64::NAN)
        }
    };
    let at = |key: &str| checkpoints.iter().map(|c| c[key].as_f64().unwrap_or(f64::NAN)).collect::<Vec<f64>>();
    let last_of = |key: &str| checkpoints.last().map_or(Value::Null, |c| c[key].clone());

    let mut complexity = json!({
        "synapses_first": num(log[1][0]), "synapses_last": num(log[1][logged - 1]), "synapses_change": num(log[1][logged - 1] - log[1][0]),
        "neurons_first": num(log[2][0]), "neurons_last": num(log[2][logged - 1]), "neurons_change": num(log[2][logged - 1] - log[2][0]),
        "what": "A structural proxy. It counts what is wired, not what is computed.",
    });
    // A brain whose number of units is inherited logs that number too.
    if let Ok(units) = store::read_cols(&sdir.join("generations.parquet"), &["units_mean", "units_max"]) {
        if units[0].len() == logged {
            complexity["units_first"] = num(units[0][0]);
            complexity["units_last"] = num(units[0][logged - 1]);
            complexity["units_change"] = num(units[0][logged - 1] - units[0][0]);
            complexity["units_most"] = num(units[1].iter().copied().fold(f64::NAN, f64::max));
            complexity["units_mean_series"] = nums(&units[0]);
        }
    }

    let mut summary = json!({ "seed": seed, "lineage": source, "steps": steps });
    let mut entry = json!({ "seed": seed, "lineage": source, "steps": steps, "series": Value::Null, "by_window": Value::Null, "genotype_modes": Value::Null });
    if let Some(n) = checked {
        entry["relived_checkpoints_matched"] = json!(n);
    }
    let mut ladder_table = String::new();
    if let Some((l, depth, by_window)) = &lineage {
        let tenth = (steps / 10).max(1).min(depth.len());
        let mut series = json!({ "persistent": nums(&l.persistent), "entropy": nums(&l.entropy), "effective_number": nums(&l.effective), "coalescence_depth": nums(depth) });
        if eco {
            series["newcomer_share"] = nums(&l.newcomers);
            series["window_generations"] = nums(&l.links);
        }
        entry["series"] = series;
        entry["genotype_modes"] = json!({ "components": l.components, "changed": l.changed, "novel": l.novel });
        let low = l.persistent.iter().copied().fold(f64::NAN, f64::min);
        let high = l.persistent.iter().copied().fold(f64::NAN, f64::max);
        summary["persistent_mean"] = num(mean(&l.persistent));
        summary["persistent_min"] = num(low);
        summary["persistent_max"] = num(high);
        summary["entropy_mean"] = num(mean(&l.entropy));
        summary["effective_number_mean"] = num(mean(&l.effective));
        summary["newcomer_share_mean"] = num(mean(&l.newcomers));
        summary["window_generations_mean"] = num(mean(&l.links));
        summary["coalescence_mean"] = num(mean(depth));
        summary["coalescence_mean_last_tenth"] = num(mean(&depth[depth.len() - tenth..]));
        summary["coalescence_last"] = num(depth.last().copied().unwrap_or(f64::NAN));
        summary["steps_without_common_ancestor"] = json!(depth.iter().filter(|d| d.is_nan()).count());
        summary["first_step_with_common_ancestor"] = depth.iter().position(|d| !d.is_nan()).map_or(Value::Null, |s| json!(s));
        ladder_table = format!("{:>10} {:>10} {:>9}\n", "window", "persistent", "effective");
        for row in by_window {
            ladder_table += &format!("{:>10} {:>10} {:>9}\n", row["window"].as_u64().unwrap_or(0), show(row["persistent_mean"].as_f64().unwrap_or(f64::NAN), 2), show(row["effective_number_mean"].as_f64().unwrap_or(f64::NAN), 2));
        }
        entry["by_window"] = json!(by_window);
        summary["genotype_components"] = json!(l.components);
        summary["genotype_changed"] = json!(l.changed);
        summary["genotype_novel"] = json!(l.novel);
    }
    summary["checkpoints"] = json!(checkpoints.len());
    summary["change_mean"] = num(mean(&at("change")));
    summary["change_per_generation_mean"] = num(mean(&at("change_per_generation")));
    summary["novelty_mean"] = num(mean(&at("novelty")));
    summary["novelty_last"] = last_of("novelty");
    summary["novelty_distance_last"] = last_of("novelty_distance");
    if !eco {
        summary["founders_first"] = checkpoints.first().map_or(Value::Null, |c| c["founders"].clone());
        summary["founders_last"] = last_of("founders");
    }
    for key in ["synapses_first", "synapses_last", "synapses_change", "neurons_first", "neurons_last", "neurons_change"] {
        summary[key] = complexity[key].clone();
    }
    for key in ["units_first", "units_last", "units_change", "units_most"] {
        if !complexity[key].is_null() {
            summary[key] = complexity[key].clone();
        }
    }

    let mut table = format!("{:>10} {:>9} {:>8} {:>8} {:>10} {:>8} {:>9}", "checkpoint", "creatures", "spread", "change", "per step", "novelty", "distance");
    if !eco {
        table += &format!(" {:>8} {:>10}", "founders", "effective");
    }
    table += "\n";
    for c in &checkpoints {
        let f = |key: &str, places: usize| show(c[key].as_f64().unwrap_or(f64::NAN), places);
        table += &format!("{:>10} {:>9} {:>8} {:>8} {:>10} {:>8} {:>9}", c["generation"].as_u64().unwrap_or(0), c["creatures"].as_u64().unwrap_or(0), f("spread", 3), f("change", 3), f("change_per_generation", 4), f("novelty", 3), f("novelty_distance", 2));
        if !eco {
            table += &format!(" {:>8} {:>10}", f("founders", 0), f("founders_effective_number", 2));
        }
        table += "\n";
    }

    if cfg.predators.living.is_some() {
        // The second population of the world, by the same measures.
        let predators = predator_report(&sdir, cfg, seed, logged, w)?;
        summary["predators"] = predators["summary"].clone();
        let p = &predators["summary"];
        let f = |key: &str, places: usize| show(p[key].as_f64().unwrap_or(f64::NAN), places);
        table += &format!("\nseed {seed} predators: {} alive on average, {} persistent, effective number {}, newcomer share {}, common ancestor {} epochs back over the last tenth\n", f("alive_mean", 1), f("persistent_mean", 2), f("effective_number_mean", 2), f("newcomer_share_mean", 3), f("coalescence_mean_last_tenth", 1));
        entry["predators"] = predators;
    }
    entry["checkpoints"] = Value::Array(checkpoints);
    entry["novelty_threshold"] = num(threshold);
    entry["complexity"] = complexity;
    entry["notes"] = json!(notes);
    if !ladder_table.is_empty() {
        table += &format!("\nseed {seed} with other windows, as means over steps\n{ladder_table}");
    }
    Ok(Some(SeedReport { entry, summary, table }))
}

/// The JSON reply of `em openness` and its text.
pub fn openness(dir: &Path, o: &OpennessOpt) -> Result<(Value, String), String> {
    let (cfg, m) = runner::load_run(dir)?;
    let seeds = match o.seed {
        Some(s) if !m.seeds.contains(&s) => return Err(format!("this run has no seed {s}")),
        Some(s) => vec![s],
        None => match &o.seeds {
            Some(list) => list.iter().copied().filter(|s| m.seeds.contains(s)).collect(),
            None => m.seeds.clone(),
        },
    };
    let w = o.window.unwrap_or((cfg.generations / 10).max(1)) as usize;
    if w == 0 {
        return Err("--window must be at least 1".into());
    }
    let eco = cfg.ecological();
    let done = runner::parallel(seeds.len(), o.threads, |k| seed_report(dir, &cfg, seeds[k], w, o));
    let mut reports = Vec::new();
    for r in done {
        if let Some(r) = r? {
            reports.push(r);
        }
    }
    if reports.is_empty() {
        return Err("no seed of this run has logged a generation yet".into());
    }

    let unit = if eco { "epochs" } else { "generations" };
    let mut text = format!("{}  {}  {}, {} {unit}, window {w}\n", m.name, &m.config_hash[..12], cfg.mode, cfg.generations);
    text += &format!("{:>4} {:>15} {:>6} {:>10} {:>9} {:>9} {:>11} {:>9} {:>8} {:>8} {:>9} {:>9} {:>8}\n", "seed", "lineage", "steps", "persistent", "effective", "newcomers", "coalescence", "no common", "change", "novelty", "distance", "synapses", "neurons");
    text += &format!("{:>4} {:>15} {:>6} {:>10} {:>9} {:>9} {:>11} {:>9} {:>8} {:>8} {:>9} {:>9} {:>8}\n", "", "", "", "mean", "number", "share", "last tenth", "ancestor", "per step", "last", "last", "change", "change");
    for r in &reports {
        let s = &r.summary;
        let f = |key: &str, places: usize| show(s[key].as_f64().unwrap_or(f64::NAN), places);
        text += &format!(
            "{:>4} {:>15} {:>6} {:>10} {:>9} {:>9} {:>11} {:>9} {:>8} {:>8} {:>9} {:>9} {:>8}\n",
            s["seed"].as_u64().unwrap_or(0), s["lineage"].as_str().unwrap_or(""), s["steps"].as_u64().unwrap_or(0), f("persistent_mean", 2), f("effective_number_mean", 2), f("newcomer_share_mean", 3), f("coalescence_mean_last_tenth", 1),
            f("steps_without_common_ancestor", 0), f("change_per_generation_mean", 4), f("novelty_last", 3), f("novelty_distance_last", 2), f("synapses_change", 3), f("neurons_change", 3)
        );
    }
    text += &format!("A lineage is persistent when it lasts {w} {unit}. Persistent, effective number and newcomers are means over steps.\n");
    text += "Coalescence is how many steps back the common ancestor of a population is. Change, novelty and distance come from whole genomes in the checkpoints.\n";
    text += "Synapses and neurons are the change in the share in use from the first step to the last, a structural proxy for complexity. Use --json for every series and the definitions.";
    if let [one] = reports.as_slice() {
        text += &format!("\n\nseed {} at its checkpoints\n{}", one.summary["seed"], one.table.trim_end());
        for n in one.entry["notes"].as_array().into_iter().flatten() {
            text += &format!("\n{}", n.as_str().unwrap_or(""));
        }
    } else if reports.iter().any(|r| r.entry["notes"].as_array().is_some_and(|n| !n.is_empty())) {
        text += "\nSome seeds carry notes. They are in the JSON.";
    }

    let (entries, rows): (Vec<Value>, Vec<Value>) = reports.into_iter().map(|r| (r.entry, r.summary)).unzip();
    let v = json!({
        "run_dir": dir.display().to_string(),
        "name": m.name,
        "config_hash": m.config_hash,
        "mode": cfg.mode,
        "step": if eco { "epoch" } else { "generation" },
        "window": w,
        "definitions": definitions(),
        "seeds": entries,
        "summary": rows,
    });
    Ok((v, text))
}


/// `em openness` on a sweep: the same measures for the chosen seeds of
/// every cell, with one row per seed and the means of each cell. The long
/// series of each seed are left out.
pub fn openness_sweep(target: &Path, o: &OpennessOpt) -> Result<(Value, String), String> {
    let sweep: em_engine::sweep::Sweep = serde_json::from_str(&std::fs::read_to_string(target).map_err(|e| format!("{}: {e}", target.display()))?).map_err(|e| format!("{}: {e}", target.display()))?;
    struct Cell {
        index: usize,
        settings: Value,
        dir: std::path::PathBuf,
        cfg: Config,
        w: usize,
    }
    let mut cells = Vec::new();
    let mut jobs: Vec<(usize, u32)> = Vec::new();
    for c in &sweep.cells {
        let dir = em_engine::sweep::cell_dir(target, &c.run_dir);
        let (cfg, m) = runner::load_run(&dir)?;
        let w = o.window.unwrap_or((cfg.generations / 10).max(1)) as usize;
        if w == 0 {
            return Err("--window must be at least 1".into());
        }
        let seeds: Vec<u32> = match (&o.seed, &o.seeds) {
            (Some(s), _) => vec![*s],
            (None, Some(list)) => list.clone(),
            (None, None) => m.seeds.clone(),
        };
        jobs.extend(seeds.into_iter().filter(|s| m.seeds.contains(s)).map(|s| (cells.len(), s)));
        cells.push(Cell { index: c.index, settings: json!(c.settings), dir, cfg, w });
    }
    let done = std::sync::atomic::AtomicUsize::new(0);
    let reports = runner::parallel(jobs.len(), o.threads, |j| {
        let (c, seed) = jobs[j];
        let r = seed_report(&cells[c].dir, &cells[c].cfg, seed, cells[c].w, o);
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if !o.quiet {
            eprintln!("{k} of {} seeds done", jobs.len());
        }
        r
    });
    let mut rows: Vec<Value> = Vec::new();
    for (&(c, _), r) in jobs.iter().zip(reports) {
        let Some(r) = r.map_err(|e| format!("{}: {e}", cells[c].dir.display()))? else { continue };
        let mut row = r.summary;
        row["cell"] = json!(cells[c].index);
        row["settings"] = cells[c].settings.clone();
        if let Some(n) = r.entry.get("relived_checkpoints_matched") {
            row["relived_checkpoints_matched"] = n.clone();
        }
        let ladder: serde_json::Map<String, Value> = r.entry["by_window"].as_array().into_iter().flatten().map(|x| (x["window"].to_string(), json!({ "persistent_mean": x["persistent_mean"], "effective_number_mean": x["effective_number_mean"] }))).collect();
        row["by_window"] = Value::Object(ladder);
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("no chosen seed of this sweep has logged a generation yet".into());
    }
    const MEANS: [&str; 8] = ["persistent_mean", "effective_number_mean", "newcomer_share_mean", "window_generations_mean", "coalescence_mean", "coalescence_mean_last_tenth", "steps_without_common_ancestor", "change_per_generation_mean"];
    let set_text = |v: &Value| v.as_object().map(|m| m.iter().map(|(k, v)| format!("{}={}", k.rsplit('.').next().unwrap_or(k), v.as_str().unwrap_or(""))).collect::<Vec<_>>().join(" ")).unwrap_or_default();
    let mut text = format!("{}: lineages in every cell. Means over the seeds of a cell.\n{:>4}  {:<34} {:>5} {:>6} {:>10} {:>9} {:>9} {:>10} {:>11} {:>11}\n", sweep.name, "cell", "settings", "seeds", "window", "persistent", "effective", "newcomers", "ancestor", "last tenth", "one founder");
    let mut cell_rows = Vec::new();
    for c in &cells {
        let mine: Vec<&Value> = rows.iter().filter(|r| r["cell"] == json!(c.index)).collect();
        if mine.is_empty() {
            continue;
        }
        let over = |key: &str| mean(&mine.iter().map(|r| r[key].as_f64().unwrap_or(f64::NAN)).collect::<Vec<f64>>());
        let mut row = json!({ "cell": c.index, "settings": c.settings, "run_dir": c.dir.display().to_string(), "seeds": mine.len(), "window": c.w, "lineage": mine[0]["lineage"] });
        for key in MEANS {
            row[key] = num(over(key));
        }
        // The ladder of other windows, as means over the seeds.
        let mut ladder = serde_json::Map::new();
        for k in mine[0]["by_window"].as_object().map(|m| m.keys().cloned().collect::<Vec<_>>()).unwrap_or_default() {
            let col = |what: &str| mean(&mine.iter().map(|r| r["by_window"][&k][what].as_f64().unwrap_or(f64::NAN)).collect::<Vec<f64>>());
            ladder.insert(k.clone(), json!({ "persistent_mean": num(col("persistent_mean")), "effective_number_mean": num(col("effective_number_mean")) }));
        }
        row["by_window"] = Value::Object(ladder);
        let one = |key: &str| mine.iter().filter(|r| r[key] == 1).count();
        if !c.cfg.ecological() {
            row["one_founder_at_first_checkpoint"] = json!(one("founders_first"));
            row["one_founder_at_last_checkpoint"] = json!(one("founders_last"));
        }
        let f = |key: &str, places: usize| show(row[key].as_f64().unwrap_or(f64::NAN), places);
        text += &format!(
            "{:>4}  {:<34} {:>5} {:>6} {:>10} {:>9} {:>9} {:>10} {:>11} {:>11}\n",
            c.index, set_text(&c.settings), mine.len(), c.w, f("persistent_mean", 2), f("effective_number_mean", 2), f("newcomer_share_mean", 3), f("coalescence_mean", 1), f("coalescence_mean_last_tenth", 1),
            if c.cfg.ecological() { "-".to_string() } else { format!("{} then {}", one("founders_first"), one("founders_last")) }
        );
        cell_rows.push(row);
    }
    text += "Persistent and effective are for lineages that last the window. Ancestor is how many steps back the common ancestor is, over all steps that have one and over the last tenth.\n";
    text += "One founder counts the seeds whose whole population descends from one creature of generation 0, at the first checkpoint and then at the last. Use --json for every seed and the other windows.";
    let v = json!({ "source": sweep.name, "definitions": definitions(), "cells": cell_rows, "seeds": rows });
    Ok((v, text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use em_engine::runner::Options;
    use std::path::PathBuf;

    fn tree(rows: &[[i64; 5]]) -> Tree {
        // id, parent, generation, birth, death. The genome is the id.
        let col = |c: usize| rows.iter().map(|r| r[c] as f64).collect::<Vec<f64>>();
        Tree::new(&[col(0), col(1), col(2), col(3), col(4), col(0)]).unwrap()
    }

    /// Four generations of three creatures, small enough to work by hand.
    #[test]
    fn a_lineage_worked_by_hand() {
        let t = tree(&[
            [0, -1, 0, 0, 10], [1, -1, 0, 0, 10], [2, -1, 0, 0, 10],
            // Two children of creature 0 and one of creature 1.
            [3, 0, 1, 10, 20], [4, 0, 1, 10, 20], [5, 1, 1, 10, 20],
            // From here on everyone descends from creature 0.
            [6, 3, 2, 20, 30], [7, 3, 2, 20, 30], [8, 4, 2, 20, 30],
            [9, 6, 3, 30, 40], [10, 6, 3, 30, 40], [11, 7, 3, 30, 40],
        ]);
        let pops = populations(&t, None, 4);
        assert_eq!(pops, vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8], vec![9, 10, 11]]);
        let (one, depth) = (lasting(&t, &pops, None, 1), coalescence(&t, &pops, None));
        assert_eq!(one.persistent, vec![2.0, 2.0, 2.0]);
        // Shares of two thirds and one third.
        let h = -(2.0f64 / 3.0) * (2.0f64 / 3.0).ln() - (1.0f64 / 3.0) * (1.0f64 / 3.0).ln();
        assert!(one.entropy.iter().all(|e| (e - h).abs() < 1e-12));
        assert!((one.effective[0] - 1.889882).abs() < 1e-6);
        assert_eq!(one.newcomers, vec![0.0; 3]);
        assert_eq!(one.links, vec![1.0; 3]);
        // No common ancestor until creature 5's line is gone. Generation 2
        // meets in creature 0, two back. Generation 3 meets in creature 3.
        assert!(depth[0].is_nan() && depth[1].is_nan());
        assert_eq!(depth[2..], [2.0, 2.0]);
        // Persistent at step 1 are 3 and 4, at step 2 are 6 and 7. Each is new.
        assert_eq!((one.components, one.changed, one.novel), (4, 4, 4));
        let two = lasting(&t, &pops, None, 2);
        assert_eq!(two.persistent, vec![1.0, 1.0]);
        assert_eq!(two.entropy, vec![0.0, 0.0]);
        assert_eq!(two.effective, vec![1.0, 1.0]);
        assert_eq!(two.links, vec![2.0, 2.0]);
        assert!(lasting(&t, &pops, None, 4).persistent.is_empty());
        assert_eq!((ladder(4, 3), ladder(1000, 100), ladder(150, 15)), (vec![1, 2, 3], vec![1, 2, 5, 10, 20, 50, 100, 200, 500], vec![1, 2, 5, 10, 15, 20, 50, 100]));
    }

    /// An ecological lineage with epochs of 10 ticks: births and deaths
    /// inside epochs, one creature alive to the end, one newcomer.
    #[test]
    fn an_ecological_lineage_worked_by_hand() {
        let t = tree(&[[0, -1, 2, 0, 25], [1, -1, 0, 0, 8], [2, 0, 2, 5, -1], [3, 2, 2, 12, 30], [4, -1, 2, 22, -1]]);
        let pops = populations(&t, Some(10), 3);
        // Creature 1 dies before the first epoch ends. Creature 3 dies on
        // the last tick of the third, so it is not alive at its end.
        assert_eq!(pops, vec![vec![0, 2], vec![0, 2, 3], vec![2, 4]]);
        let (l, depth) = (lasting(&t, &pops, Some(10), 1), coalescence(&t, &pops, Some(10)));
        // Epoch 1 holds 0, 2 and 3, and 3 is a child of 2.
        assert_eq!(l.persistent, vec![2.0, 1.0]);
        assert!((l.effective[0] - 1.889882).abs() < 1e-6 && l.effective[1] == 1.0);
        assert_eq!(l.newcomers, vec![0.0, 0.5]);
        assert_eq!(l.links[1], 0.0);
        assert!((l.links[0] - 1.0 / 3.0).abs() < 1e-12);
        // Creature 0, born at tick 0, is the ancestor of the first two
        // populations. The last holds a newcomer, so it has none.
        assert_eq!(depth[..2], [1.0, 2.0]);
        assert!(depth[2].is_nan());
        // A parent listed after its child is refused.
        assert!(Tree::new(&[vec![0.0, 1.0], vec![1.0, -1.0], vec![0.0; 2], vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]]).is_err());
    }

    fn run(base: &Path, yaml: &str, seeds: &[u32]) -> PathBuf {
        runner::run_all(Config::from_yaml(yaml).unwrap(), &base.join("runs"), seeds, &Options { threads: 2, ..Default::default() }).unwrap().0
    }

    /// A sweep of two cells: one row per chosen seed, each equal to what
    /// the run gives on its own, and cell rows that are their means.
    #[test]
    fn a_sweep_gives_each_seed_as_its_run_does_and_the_means_of_each_cell() {
        let base = std::env::temp_dir().join(format!("em-openness-sweep-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let yaml = |fixity: &str| format!("name: sweep-f{fixity}\nworld: {{ size: [32, 32], food_count: 96, fixity: {fixity} }}\npopulation: 40\nlifetime_ticks: 100\ngenerations: 12\nbrain: {{ architecture: recurrent, max_hidden: 4 }}\nlog: {{ checkpoint_every: 4, replay_every: 0, lineage: false }}\n");
        let dirs = [run(&base, &yaml("1.0"), &[0, 1, 2]), run(&base, &yaml("0.5"), &[0, 1, 2])];
        let cells: Vec<Value> = dirs.iter().enumerate().map(|(i, d)| json!({ "index": i, "name": format!("c{i}"), "settings": { "world.fixity": (["1.0", "0.5"][i]) }, "config_hash": "", "run_dir": d.display().to_string() })).collect();
        let file = base.join("test.sweep.json");
        std::fs::write(&file, json!({ "name": "test", "seeds": 3, "cells": cells }).to_string()).unwrap();
        // Seeds 0 and 1 of each cell, lived again because no lineage was kept.
        let o = OpennessOpt { seed: None, seeds: Some(vec![0, 1]), window: Some(3), relive: true, threads: 2, quiet: true };
        let (v, text) = openness_sweep(&file, &o).unwrap();
        assert_eq!(v, openness_sweep(&file, &o).unwrap().0);
        let rows = v["seeds"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        assert!(text.contains("fixity=0.5"));
        for (i, d) in dirs.iter().enumerate() {
            let (own, _) = openness(d, &o).unwrap();
            let mine: Vec<&Value> = rows.iter().filter(|r| r["cell"] == i).collect();
            assert_eq!(mine.len(), 2);
            for (r, s) in mine.iter().zip(own["summary"].as_array().unwrap()) {
                for (k, x) in s.as_object().unwrap() {
                    assert_eq!(&r[k], x, "{k}");
                }
                assert_eq!(r["relived_checkpoints_matched"], 3);
                assert_eq!(r["settings"]["world.fixity"], ["1.0", "0.5"][i]);
                assert_eq!(r["by_window"]["3"]["persistent_mean"], r["persistent_mean"]);
            }
            let cell = &v["cells"][i];
            assert_eq!((cell["seeds"].as_u64(), cell["window"].as_u64()), (Some(2), Some(3)));
            for k in ["persistent_mean", "coalescence_mean", "effective_number_mean"] {
                let m = (mine[0][k].as_f64().unwrap() + mine[1][k].as_f64().unwrap()) / 2.0;
                assert!((cell[k].as_f64().unwrap() - m).abs() < 1e-6, "{k}");
            }
            let ones = mine.iter().filter(|r| r["founders_last"] == 1).count();
            assert_eq!(cell["one_founder_at_last_checkpoint"], ones);
            // The mean depth is over the steps that have a common ancestor.
            let depth = floats(&own["seeds"][0]["series"]["coalescence_depth"]);
            let have: Vec<f64> = depth.iter().flatten().copied().collect();
            if !have.is_empty() {
                assert!((mine[0]["coalescence_mean"].as_f64().unwrap() - have.iter().sum::<f64>() / have.len() as f64).abs() < 1e-5);
            }
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    fn opt(seed: Option<u32>, window: Option<u32>, relive: bool) -> OpennessOpt {
        OpennessOpt { seed, seeds: None, window, relive, threads: 2, quiet: true }
    }

    fn floats(v: &Value) -> Vec<Option<f64>> {
        v.as_array().unwrap().iter().map(Value::as_f64).collect()
    }

    /// Small real runs: one where a single creature fathers each
    /// generation, one ordinary, and one ecological.
    #[test]
    fn real_runs_keep_the_invariants_and_repeat() {
        let base = std::env::temp_dir().join(format!("em-openness-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);

        // One parent a generation: a tenth of 8 creatures is 1 parent, and
        // the one elite is a copy of it. So one creature of each generation
        // owns everything after it, and the common ancestor of every
        // generation after the first is one generation back.
        let dir = run(&base, "
name: openness-one-parent
world: { size: [24, 24], food_count: 60 }
population: 8
lifetime_ticks: 60
generations: 12
brain: { architecture: reflex }
selection: { parent_fraction: 0.1, elites: 1 }
log: { checkpoint_every: 4, replay_every: 0 }
", &[0]);
        let (v, text) = openness(&dir, &opt(None, Some(3), false)).unwrap();
        assert_eq!(v["window"], 3);
        let s = &v["seeds"][0]["series"];
        assert_eq!(floats(&s["persistent"]), vec![Some(1.0); 9]);
        assert_eq!(floats(&s["effective_number"]), vec![Some(1.0); 9]);
        assert_eq!(floats(&s["entropy"]), vec![Some(0.0); 9]);
        let depth = floats(&s["coalescence_depth"]);
        assert_eq!(depth[0], None);
        assert_eq!(depth[1..], vec![Some(1.0); 11][..]);
        assert_eq!(v["summary"][0]["coalescence_mean_last_tenth"], 1.0);
        assert_eq!(v["summary"][0]["steps_without_common_ancestor"], 1);
        let ladder = v["seeds"][0]["by_window"].as_array().unwrap();
        assert_eq!(ladder.iter().map(|r| r["window"].as_u64().unwrap()).collect::<Vec<_>>(), vec![1, 2, 3, 5, 10]);
        assert!(ladder.iter().all(|r| r["persistent_mean"] == 1.0 && r["effective_number_mean"] == 1.0));
        for c in v["seeds"][0]["checkpoints"].as_array().unwrap() {
            assert_eq!((c["founders"].as_u64(), c["founders_effective_number"].as_f64()), (Some(1), Some(1.0)));
        }
        assert!(text.contains("window 3") && text.contains("checkpoint"));
        assert!(openness(&dir, &opt(Some(7), None, false)).is_err());

        // An ordinary run, two seeds.
        let dir = run(&base, "
name: openness-plain
world: { size: [32, 32], food_count: 96, fixity: 0.5 }
population: 40
lifetime_ticks: 120
generations: 12
brain: { architecture: recurrent, max_hidden: 4 }
log: { checkpoint_every: 4, replay_every: 0 }
", &[0, 1]);
        let (v, _) = openness(&dir, &opt(None, Some(4), false)).unwrap();
        let (again, _) = openness(&dir, &opt(None, Some(4), false)).unwrap();
        assert_eq!(serde_json::to_string_pretty(&v).unwrap(), serde_json::to_string_pretty(&again).unwrap(), "the same run gave two replies");
        assert_eq!(v["seeds"].as_array().unwrap().len(), 2);
        for seed in v["seeds"].as_array().unwrap() {
            let s = &seed["series"];
            let (persistent, effective) = (floats(&s["persistent"]), floats(&s["effective_number"]));
            assert_eq!(persistent.len(), 8);
            // The chosen window is on the ladder, with the mean of its series.
            let own = seed["by_window"].as_array().unwrap().iter().find(|r| r["window"] == 4).unwrap();
            assert_eq!(own["persistent_mean"].as_f64().unwrap(), tidy(persistent.iter().map(|p| p.unwrap()).sum::<f64>() / 8.0));
            for (p, e) in persistent.iter().zip(&effective) {
                let (p, e) = (p.unwrap(), e.unwrap());
                assert!((1.0..=40.0).contains(&p), "persistent {p}");
                assert!(e >= 1.0 && e <= p + 1e-6, "effective number {e} of {p}");
            }
            let depth = floats(&s["coalescence_depth"]);
            for (g, d) in depth.iter().enumerate() {
                assert!(d.is_none_or(|d| d >= 1.0 && d <= g as f64), "depth {d:?} at generation {g}");
            }
            // One creature owns the future exactly when the common ancestor
            // of the later population is no further back than the window.
            for (g, p) in persistent.iter().enumerate() {
                assert_eq!(*p == Some(1.0), depth[g + 4].is_some_and(|d| d <= 4.0), "generation {g}");
            }
            // The roots a checkpoint holds say the same as the lineage:
            // founders with a descendant in generation 4 are the creatures
            // of generation 0 that last 4 generations.
            let shots = seed["checkpoints"].as_array().unwrap();
            assert_eq!(shots.iter().map(|c| c["generation"].as_u64().unwrap()).collect::<Vec<_>>(), vec![4, 8, 12]);
            assert_eq!(shots[0]["founders"].as_f64(), persistent[0]);
            assert_eq!(shots[1]["founders"].as_f64(), floats(&openness(&dir, &opt(seed["seed"].as_u64().map(|s| s as u32), Some(8), false)).unwrap().0["seeds"][0]["series"]["persistent"])[0]);
            assert!(shots[0]["novelty"].is_null() && shots[0]["change"].is_null());
            for c in &shots[1..] {
                assert!((0.0..=1.0).contains(&c["novelty"].as_f64().unwrap()));
                assert!(c["change"].as_f64().unwrap() > 0.0 && c["spread"].as_f64().unwrap() > 0.0);
            }
            assert!(seed["novelty_threshold"].as_f64().unwrap() > 0.0);
            let c = &seed["complexity"];
            assert!((c["synapses_last"].as_f64().unwrap() - c["synapses_first"].as_f64().unwrap() - c["synapses_change"].as_f64().unwrap()).abs() < 2e-6);
        }
        // Without its lineage file a seed reports the checkpoints only,
        // and lived again it reports what the file gave.
        std::fs::remove_file(runner::seed_dir(&dir, 1).join("lineage.parquet")).unwrap();
        let (bare, _) = openness(&dir, &opt(Some(1), Some(4), false)).unwrap();
        assert!(bare["seeds"][0]["series"].is_null() && bare["seeds"][0]["lineage"] == "none");
        assert_eq!(bare["seeds"][0]["checkpoints"], v["seeds"][1]["checkpoints"]);
        assert_eq!(bare["seeds"][0]["notes"].as_array().unwrap().len(), 1);
        let (lived, _) = openness(&dir, &opt(Some(1), Some(4), true)).unwrap();
        assert_eq!(lived["seeds"][0]["relived_checkpoints_matched"], 3);
        assert_eq!(lived["seeds"][0]["series"], v["seeds"][1]["series"]);
        assert_eq!(lived["seeds"][0]["genotype_modes"], v["seeds"][1]["genotype_modes"]);
        // A window as long as the run leaves nothing to count.
        let (long, _) = openness(&dir, &opt(Some(0), Some(12), false)).unwrap();
        assert!(long["seeds"][0]["series"]["persistent"].as_array().unwrap().is_empty());
        assert_eq!(long["seeds"][0]["series"]["coalescence_depth"].as_array().unwrap().len(), 12);

        // An ecological run. The populations rebuilt from birth and death
        // ticks must be the ones the run counted, or the command fails.
        let dir = run(&base, "
name: openness-ecological
mode: ecological
world: { size: [32, 32], food_count: 120, fixity: 1.0 }
population: 48
lifetime_ticks: 100
generations: 12
brain: { architecture: reflex }
log: { checkpoint_every: 4, replay_every: 0 }
", &[0]);
        let (v, _) = openness(&dir, &opt(None, Some(2), false)).unwrap();
        let (again, _) = openness(&dir, &opt(None, Some(2), false)).unwrap();
        assert_eq!(v, again);
        assert_eq!(v["step"], "epoch");
        let s = &v["seeds"][0]["series"];
        let alive = store::read_cols(&runner::seed_dir(&dir, 0).join("generations.parquet"), &["population"]).unwrap().remove(0);
        let persistent = floats(&s["persistent"]);
        assert_eq!(persistent.len(), 10);
        for (g, p) in persistent.iter().enumerate() {
            let (p, e) = (p.unwrap(), floats(&s["effective_number"])[g]);
            assert!(p <= alive[g], "more persistent creatures than were alive");
            assert!(p == 0.0 || (e.unwrap() >= 1.0 && e.unwrap() <= p + 1e-6));
            let newcomers = floats(&s["newcomer_share"])[g].unwrap();
            assert!((0.0..=1.0).contains(&newcomers) && (p > 0.0 || newcomers == 1.0));
        }
        for (g, d) in floats(&s["coalescence_depth"]).iter().enumerate() {
            assert!(d.is_none_or(|d| d >= 0.0 && d <= g as f64 + 1.0), "depth {d:?} at epoch {g}");
        }
        for (c, gen) in v["seeds"][0]["checkpoints"].as_array().unwrap().iter().zip([4usize, 8, 12]) {
            // A checkpoint holds whoever was alive when the epoch before it ended.
            assert_eq!(c["creatures"].as_f64(), Some(alive[gen - 1]));
            assert!(c.get("founders").is_none());
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A copy of a run folder with some files left out.
    fn copy_without(from: &Path, to: &Path, skip: &str) {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap() {
            let p = e.unwrap().path();
            let dst = to.join(p.file_name().unwrap());
            if p.is_dir() {
                copy_without(&p, &dst, skip);
            } else if p.file_name().unwrap() != skip {
                std::fs::copy(&p, &dst).unwrap();
            }
        }
    }

    /// Everything a reply says of its seeds but where the lineage came from.
    fn body(v: &Value) -> Value {
        let mut seeds = v["seeds"].clone();
        let mut summary = v["summary"].clone();
        for s in seeds.as_array_mut().unwrap().iter_mut().chain(summary.as_array_mut().unwrap()) {
            let s = s.as_object_mut().unwrap();
            s.remove("lineage");
            s.remove("relived_checkpoints_matched");
        }
        json!([seeds, summary])
    }

    /// `log.compact_lineage`. The compact lineage gives the same reply as
    /// the full one and as a seed lived again, it is the same bytes after
    /// an interruption, and it is small. An ecological run that is not
    /// finished can be read, from either kind of lineage.
    #[test]
    fn a_compact_lineage_gives_what_the_full_one_does() {
        let base = std::env::temp_dir().join(format!("em-openness-compact-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let plain = Config::from_yaml("name: c\npopulation: 8\nlifetime_ticks: 10\ngenerations: 2\nbrain: { architecture: reflex }\n").unwrap();
        assert!(!plain.log.compact_lineage && !plain.canonical().contains("compact"), "the default must stay out of the frozen config");

        // Generations, with an elite, so some genomes are unchanged copies.
        let yaml = "
name: openness-compact
world: { size: [32, 32], food_count: 96, fixity: 0.5 }
population: 40
lifetime_ticks: 120
generations: 12
brain: { architecture: recurrent, max_hidden: 4 }
selection: { parent_fraction: 0.2, elites: 2 }
log: { checkpoint_every: 4, replay_every: 0, lineage: true, compact_lineage: true }
";
        let dir = run(&base, yaml, &[0, 1]);
        let full = openness(&dir, &opt(None, Some(3), false)).unwrap().0;
        assert_eq!(full["seeds"][0]["lineage"], "lineage.parquet");
        let only = base.join("compact-only").join(dir.file_name().unwrap());
        copy_without(&dir, &only, "lineage.parquet");
        let compact = openness(&only, &opt(None, Some(3), false)).unwrap().0;
        assert_eq!(compact["seeds"][0]["lineage"], "lineage.compact");
        assert_eq!(body(&compact), body(&full), "compact against full");
        assert!(full["seeds"][0]["genotype_modes"]["components"].as_u64().unwrap() > 0);
        // Asking to live the seed again does so, and agrees.
        let relived = openness(&only, &opt(None, Some(3), true)).unwrap().0;
        assert_eq!(relived["seeds"][0]["lineage"], "relived");
        assert_eq!(body(&relived), body(&compact), "lived again against compact");
        // One byte for each creature from generation 1 on, after a header.
        let file = |d: &Path| std::fs::read(store::compact_path(&runner::seed_dir(d, 0))).unwrap();
        assert_eq!(file(&dir).len(), 51 + 11 * 40);
        assert!(file(&dir).len() * 20 < std::fs::metadata(runner::seed_dir(&dir, 0).join("lineage.parquet")).unwrap().len() as usize);
        // Interrupted between checkpoints and carried on: the same bytes.
        let cfg = Config::from_yaml(yaml).unwrap();
        let stopped = base.join("stopped");
        runner::run_all(cfg.clone(), &stopped, &[0], &Options { threads: 1, stop_at: Some(6), ..Default::default() }).unwrap();
        let (d2, p) = runner::run_all(cfg, &stopped, &[0], &Options { threads: 1, ..Default::default() }).unwrap();
        assert!(p[0].complete && file(&d2) == file(&dir), "the compact lineage of a resumed run");

        // Ecological, with both kinds of lineage.
        let eco = "
name: openness-compact-eco
mode: ecological
world: { size: [32, 32], food_count: 120, regrow_ticks: 60 }
population: 64
lifetime_ticks: 150
generations: 12
ecology: { reproduce_at: 45, child_energy: 20, max_age: 400 }
brain: { architecture: recurrent, max_hidden: 4 }
genome: { mutation_sigma: 0.05 }
log: { checkpoint_every: 4, replay_every: 0, lineage: true, compact_lineage: true }
";
        let dir = run(&base, eco, &[0]);
        let full = openness(&dir, &opt(None, Some(3), false)).unwrap().0;
        let only = base.join("compact-only").join(dir.file_name().unwrap());
        copy_without(&dir, &only, "lineage.parquet");
        let compact = openness(&only, &opt(None, Some(3), false)).unwrap().0;
        assert_eq!(compact["seeds"][0]["lineage"], "lineage.compact");
        assert_eq!(body(&compact), body(&full), "ecological, compact against full");
        assert!(floats(&full["seeds"][0]["series"]["persistent"]).iter().any(|p| p.unwrap() > 0.0));

        // The same run stopped after 8 epochs. It was refused before. Now
        // it is read as it stood, and its first epochs say what the
        // finished run says of them.
        let cfg = Config::from_yaml(eco).unwrap();
        let (part, p) = runner::run_all(cfg, &base.join("part"), &[0], &Options { threads: 1, stop_at: Some(8), ..Default::default() }).unwrap();
        assert!(!p[0].complete);
        let early = openness(&part, &opt(None, Some(3), false)).unwrap().0;
        assert_eq!(early["seeds"][0]["steps"], 8);
        assert!(early["seeds"][0]["notes"][0].as_str().unwrap().contains("not finished"));
        let first = |v: &Value, key: &str| floats(&v["seeds"][0]["series"][key])[..5].to_vec();
        for key in ["persistent", "effective_number", "newcomer_share"] {
            assert_eq!(first(&early, key), first(&full, key), "{key} of the first epochs");
        }
        let part_only = base.join("part-compact").join(part.file_name().unwrap());
        copy_without(&part, &part_only, "lineage.parquet");
        let early_compact = openness(&part_only, &opt(None, Some(3), false)).unwrap().0;
        assert_eq!(body(&early_compact)[0][0]["series"], body(&early)[0][0]["series"], "unfinished, compact against full");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// `em relive` stores the lineage of a run that kept none. The stored
    /// file gives the reply that living the seed again gives, it is the
    /// bytes the run would have written as a compact lineage, nothing the
    /// run wrote is changed, and a second call does no work.
    #[test]
    fn a_relived_lineage_is_stored_once_and_read_from_then_on() {
        let base = std::env::temp_dir().join(format!("em-relive-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let yaml = |log: &str| format!("
name: relive-test
world: {{ size: [32, 32], food_count: 96, fixity: 0.5 }}
population: 40
lifetime_ticks: 120
generations: 12
brain: {{ architecture: recurrent, max_hidden: 4 }}
selection: {{ parent_fraction: 0.2, elites: 2 }}
log: {{ checkpoint_every: 4, replay_every: 0, {log} }}
");
        let dir = run(&base, &yaml("lineage: false"), &[0, 1]);
        let files = |d: &Path| {
            let mut v: Vec<(String, Vec<u8>)> = Vec::new();
            for seed in [0, 1] {
                let s = runner::seed_dir(d, seed);
                for name in ["generations.parquet", "checkpoints/gen-000004.ckpt", "checkpoints/gen-000012.ckpt"] {
                    v.push((format!("{seed}/{name}"), std::fs::read(s.join(name)).unwrap()));
                }
            }
            v.push(("config.yaml".into(), std::fs::read(d.join("config.yaml")).unwrap()));
            v.push(("manifest.json".into(), std::fs::read(d.join("manifest.json")).unwrap()));
            v
        };
        let before = files(&dir);
        // With no lineage the lines are not reported, and reliving gives them.
        let none = openness(&dir, &opt(None, Some(3), false)).unwrap().0;
        assert_eq!(none["seeds"][0]["lineage"], "none");
        let lived = openness(&dir, &opt(None, Some(3), true)).unwrap().0;

        let o = ReliveOpt { seed: None, seeds: None, threads: 2, quiet: true };
        let (v, text) = relive_store(&dir, &o).unwrap();
        assert_eq!((v["written"].as_u64(), v["kept"].as_u64(), v["failed"].as_u64()), (Some(2), Some(0), Some(0)));
        assert!(v["rows"].as_array().unwrap().iter().all(|r| r["checkpoints_matched"] == 3 && r["bytes"] == 51 + 11 * 40 && r["generations"] == 12));
        assert!(text.contains("2 lived again and stored"));
        assert!(files(&dir) == before, "em relive changed a file the run wrote");
        // Read from the stored file now, with the reply of a seed lived again.
        let stored = openness(&dir, &opt(None, Some(3), false)).unwrap().0;
        assert_eq!(stored["seeds"][0]["lineage"], "lineage.relived");
        assert_eq!(body(&stored), body(&lived), "stored against lived again");
        // A second call finds them and lives nothing again.
        let (again, _) = relive_store(&dir, &o).unwrap();
        assert_eq!((again["written"].as_u64(), again["kept"].as_u64()), (Some(0), Some(2)));
        assert_eq!(again["bytes_of_relived_lineages"], 2 * (51 + 11 * 40));

        // The same world keeping a compact lineage as it runs is another
        // run, with another hash. But a stored lineage has the format of
        // one, to the byte count, and is stamped with its run's own number.
        let stored_bytes = std::fs::read(store::relived_path(&runner::seed_dir(&dir, 0))).unwrap();
        assert_eq!(u32::from_le_bytes(stored_bytes[5..9].try_into().unwrap()), em_engine::config::SIM);
        let kept = run(&base, &yaml("lineage: false, compact_lineage: true"), &[0]);
        assert_eq!(std::fs::read(store::compact_path(&runner::seed_dir(&kept, 0))).unwrap().len(), stored_bytes.len());
        let (v, _) = relive_store(&kept, &ReliveOpt { seed: Some(0), seeds: None, threads: 1, quiet: true }).unwrap();
        assert_eq!((v["kept"].as_u64(), v["rows"][0]["lineage"].as_str()), (Some(1), Some("lineage.compact")));

        // A sweep whose manifest names another place is found beside it.
        let moved = base.join("moved");
        std::fs::create_dir_all(&moved).unwrap();
        copy_without(&dir, &moved.join(dir.file_name().unwrap()), "lineage.relived");
        let manifest = moved.join("s.sweep.json");
        std::fs::write(&manifest, serde_json::to_string(&json!({ "name": "s", "seeds": 2, "cells": [{ "index": 0, "name": "relive-test", "settings": {}, "config_hash": "", "run_dir": "/nowhere/".to_string() + &dir.file_name().unwrap().to_string_lossy() }] })).unwrap()).unwrap();
        let (v, _) = relive_store(&manifest, &ReliveOpt { seed: None, seeds: Some(vec![1]), threads: 1, quiet: true }).unwrap();
        assert_eq!((v["written"].as_u64(), v["seeds"].as_u64()), (Some(1), Some(1)));
        assert!(store::relived_path(&runner::seed_dir(&moved.join(dir.file_name().unwrap()), 1)).is_file());
        // An ecological run is refused, with the reason.
        let eco = run(&base, "name: relive-eco\nmode: ecological\nworld: { size: [32, 32], food_count: 96 }\npopulation: 48\nlifetime_ticks: 100\ngenerations: 4\nbrain: { architecture: reflex }\nlog: { checkpoint_every: 2, replay_every: 0, lineage: false }\n", &[0]);
        assert!(relive_store(&eco, &o).unwrap_err().contains("ecological"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
