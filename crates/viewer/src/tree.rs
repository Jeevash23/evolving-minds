//! The family tree of a seed: who among the dead still has descendants in
//! the population at the end, and how those lines join.
//!
//! A run with generations and an ecological run are laid out differently.
//! In the first, everyone is born at the start of a generation, so a node
//! is one creature at its generation. In the second, creatures are born at
//! any tick and overlap, so a node is a stretch of one creature's life,
//! which ends where the line of one of its children parts from it.

use em_engine::{runner, store, Config, Run};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct TreeNode {
    pub id: i64,
    /// The creature's slot in its generation. Not used in an ecological
    /// run, where slots are filled again and again.
    pub slot: u32,
    /// Where the node starts and ends, in steps. The two are the same in a
    /// run with generations.
    pub from: f32,
    pub at: f32,
    pub y: f32,
    pub parent: i32,
    /// What the line is coloured by: its founder while there are several,
    /// and otherwise the branch it is on. `TRUNK` before the branches part.
    pub clan: u32,
}

pub const TRUNK: u32 = u32::MAX;

/// The most recent creature everyone at the end descends from.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ancestor {
    pub id: i64,
    /// When it was born: a generation, or epochs since the start.
    pub at: f32,
    pub tick: i64,
}

/// The ancestry of the population at the end of the log: every creature
/// that still has descendants there, linked to its parent.
pub struct Tree {
    pub dir: PathBuf,
    pub seed: u32,
    pub(crate) stamp: u64,
    /// Steps are epochs, and creatures are born and die inside them.
    pub eco: bool,
    pub population: usize,
    /// Generations or epochs.
    pub generations: usize,
    pub nodes: Vec<TreeNode>,
    /// Ancestors of the last population alive in each generation, or at
    /// the end of each epoch.
    pub count: Vec<u32>,
    pub founders: usize,
    pub common_ancestor: Option<Ancestor>,
    /// With a common ancestor: how many branches are told apart by colour,
    /// and the step by which they had parted.
    pub branches: Option<(usize, f32)>,
    pub error: Option<String>,
}

/// Colours are given to at least this many branches, if there are as many.
const BRANCHES: usize = 4;

/// Rows of a lineage that are used here, one vector for each column.
#[derive(Default)]
pub struct Rows {
    pub id: Vec<i64>,
    pub parent: Vec<i64>,
    pub generation: Vec<i64>,
    pub birth: Vec<i64>,
    /// Below zero for a creature alive at the end of an ecological run.
    pub death: Vec<i64>,
}

impl Tree {
    fn blank(dir: &Path, seed: u32, stamp: u64) -> Tree {
        Tree { dir: dir.to_path_buf(), seed, stamp, eco: false, population: 0, generations: 0, nodes: Vec::new(), count: Vec::new(), founders: 0, common_ancestor: None, branches: None, error: None }
    }

    /// The last position on the axis: the last generation, or the end of
    /// the last epoch.
    pub fn end(&self) -> f32 {
        if self.eco { self.generations as f32 } else { self.generations.saturating_sub(1) as f32 }
    }

    /// Where the count of a step belongs on the axis. The count of an
    /// epoch is taken at its end.
    pub fn count_at(&self, step: usize) -> f32 {
        step as f32 + if self.eco { 1.0 } else { 0.0 }
    }
}

pub fn load(dir: &Path, seed: u32, stamp: u64) -> Tree {
    let mut t = Tree::blank(dir, seed, stamp);
    if let Err(e) = read(dir, seed, &mut t) {
        t.error = Some(e);
    }
    t
}

fn read(dir: &Path, seed: u32, t: &mut Tree) -> Result<(), String> {
    let (cfg, _) = runner::load_run(dir)?;
    let sdir = runner::seed_dir(dir, seed);
    let file = sdir.join("lineage.parquet");
    if !file.is_file() {
        // Some runs never get one, and then there is nothing to wait for.
        return Err(if cfg.log.lineage { "This seed has no lineage.parquet yet. It is written at each checkpoint." } else { "The tree is drawn from the full lineage, and this run was set to keep none (log.lineage is false)." }.into());
    }
    let cols = store::read_cols(&file, &["id", "parent_id", "generation", "birth_tick", "death_tick"])?;
    let mut col = cols.into_iter().map(|c| c.into_iter().map(|v| v as i64).collect::<Vec<i64>>());
    let mut next = || col.next().unwrap_or_default();
    let mut rows = Rows { id: next(), parent: next(), generation: next(), birth: next(), death: next() };
    if rows.id.is_empty() {
        return Err("lineage.parquet is empty".into());
    }
    if !cfg.ecological() {
        return grow_generations(t, &rows);
    }
    let logged = store::read_cols(&sdir.join("generations.parquet"), &["population"])?.pop().unwrap_or_default();
    if !rows.death.iter().any(|&d| d < 0) && logged.last().is_some_and(|&n| n > 0.0) {
        // A run writes its living to the lineage only when it ends. Until
        // then they are in the checkpoint written with the logs.
        let epoch = add_living(&cfg, &sdir, seed, &mut rows)?;
        if epoch != logged.len() {
            return Err(format!("This run is at work. Its log holds {} epochs and its last checkpoint {epoch}, so who is alive cannot be read just now", logged.len()));
        }
    }
    grow_epochs(t, &rows, cfg.lifetime_ticks as i64, logged.len())?;
    // The same check em openness makes before it reports anything.
    if logged.last().is_some_and(|&n| n as usize != t.population) {
        return Err(format!("The lineage has {} creatures alive at the end and the log has {:.0}, so no tree is drawn", t.population, logged.last().unwrap()));
    }
    Ok(())
}

/// Add the creatures alive in the last checkpoint of an ecological seed.
/// Returns the epoch the checkpoint starts.
fn add_living(cfg: &Config, sdir: &Path, seed: u32, rows: &mut Rows) -> Result<usize, String> {
    let path = store::list_checkpoints(sdir).pop().ok_or("This run is not finished and has no checkpoint yet, so who is alive cannot be read")?;
    let c = store::read_checkpoint(&path, &cfg.hash(), seed)?;
    let mut run = Run::new(Arc::new(cfg.clone()), seed);
    run.restore_eco(&c.eco)?;
    let eco = run.eco.as_ref().ok_or("not an ecological run")?;
    for &i in &run.world.live {
        let i = i as usize;
        rows.id.push(eco.ids[i]);
        rows.parent.push(eco.parent_ids[i]);
        rows.generation.push(c.gen as i64);
        rows.birth.push(eco.born[i]);
        rows.death.push(-1);
    }
    Ok(c.gen as usize)
}

/// A run with generations: whole generations of the same size, in order.
fn grow_generations(t: &mut Tree, rows: &Rows) -> Result<(), String> {
    let n = rows.generation.iter().take_while(|&&g| g == 0).count();
    let gens = rows.id.len() / n.max(1);
    if n == 0 || gens == 0 {
        return Err("lineage.parquet has no whole generation".into());
    }
    // Parent slot of each creature, by generation.
    let parent = |g: usize, i: usize| ((rows.parent[g * n + i] - (g as i64 - 1) * n as i64).max(0) as usize).min(n - 1);
    let last = gens - 1;
    let mut has = vec![false; gens * n];
    has[last * n..].fill(true);
    for g in (1..gens).rev() {
        for i in 0..n {
            if has[g * n + i] {
                has[(g - 1) * n + parent(g, i)] = true;
            }
        }
    }
    let mut index = vec![-1i32; gens * n];
    for g in 0..gens {
        let mut c = 0;
        for i in (0..n).filter(|i| has[g * n + i]) {
            index[g * n + i] = t.nodes.len() as i32;
            let p = if g == 0 { -1 } else { index[(g - 1) * n + parent(g, i)] };
            t.nodes.push(TreeNode { id: rows.id[g * n + i], slot: i as u32, from: g as f32, at: g as f32, y: 0.0, parent: p, clan: 0 });
            c += 1;
        }
        t.count.push(c);
    }
    t.population = n;
    t.generations = gens;
    lay_out(t, |node| rows.birth.get(node.at as usize * n).copied().unwrap_or(0));
    Ok(())
}

/// An ecological run: creatures live from tick to tick, and `steps` epochs
/// of `life` ticks each have ended.
fn grow_epochs(t: &mut Tree, rows: &Rows, life: i64, steps: usize) -> Result<(), String> {
    let mut order: Vec<usize> = (0..rows.id.len()).collect();
    order.sort_by_key(|&k| rows.id[k]);
    let ids: Vec<i64> = order.iter().map(|&k| rows.id[k]).collect();
    let n = ids.len();
    // Ids count births, so a parent always comes before its children.
    let mut parent = vec![usize::MAX; n];
    for (i, &k) in order.iter().enumerate() {
        let p = rows.parent[k];
        if p >= 0 {
            parent[i] = ids.binary_search(&p).ok().filter(|&at| at < i).ok_or_else(|| format!("creature {} names parent {p}, which is not an earlier creature of the lineage", ids[i]))?;
        }
    }
    let birth = |i: usize| rows.birth[order[i]];
    let alive = |i: usize| rows.death[order[i]] < 0;
    // Children whose line reaches the end, in order of birth.
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut lasts = vec![false; n];
    for i in (0..n).rev() {
        lasts[i] = alive(i) || !kids[i].is_empty();
        if lasts[i] && parent[i] != usize::MAX {
            kids[parent[i]].push(i);
        }
    }
    kids.iter_mut().for_each(|k| k.reverse());
    let end = steps as i64 * life;
    let at = |tick: i64| tick as f32 / life as f32;
    // The first epoch whose end is at or after a tick, as em openness has it.
    let epoch = |tick: i64| if tick <= life { 0 } else { ((tick + life - 1) / life - 1) as usize };
    t.count = vec![0; steps];
    // The first node of each creature, whose nodes follow each other.
    let mut first = vec![0usize; n];
    let mut born_as = vec![0usize; n];
    for i in (0..n).filter(|&i| lasts[i]) {
        first[i] = t.nodes.len();
        let mut from = birth(i);
        let mut up = if parent[i] == usize::MAX { -1 } else { (first[parent[i]] + born_as[i]) as i32 };
        let ends = kids[i].iter().map(|&k| birth(k)).chain(alive(i).then_some(end));
        for to in ends {
            t.nodes.push(TreeNode { id: ids[i], slot: 0, from: at(from), at: at(to), y: 0.0, parent: up, clan: 0 });
            up = t.nodes.len() as i32 - 1;
            from = to;
        }
        for (k, &kid) in kids[i].iter().enumerate() {
            born_as[kid] = k;
        }
        // Among the living of an epoch from the first end it saw, until
        // its line is carried by its children alone.
        let until = if alive(i) { steps } else { epoch(from).min(steps) };
        if let Some(seen) = t.count.get_mut(epoch(birth(i))..until) {
            seen.iter_mut().for_each(|n| *n += 1);
        }
    }
    t.eco = true;
    t.population = (0..n).filter(|&i| alive(i)).count();
    t.generations = steps;
    if t.population == 0 {
        return Err("Nobody was alive at the end of this run, so there is no family tree to draw".into());
    }
    lay_out(t, |node| birth(ids.binary_search(&node.id).unwrap_or(0)));
    Ok(())
}

/// Give every node its height and its colour, and find the common ancestor.
/// Parents come before their children in `nodes`.
fn lay_out(t: &mut Tree, tick: impl Fn(&TreeNode) -> i64) {
    let mut children: Vec<Vec<u32>> = vec![Vec::new(); t.nodes.len()];
    let mut founders = Vec::new();
    for (i, n) in t.nodes.iter().enumerate() {
        match n.parent {
            p if p < 0 => founders.push(i),
            p => children[p as usize].push(i as u32),
        }
    }
    t.founders = founders.len();
    // Depth-first from the founders: leaves get consecutive rows, and a
    // parent sits at the mean of its children, so branches never cross.
    let mut leaf = 0.0f32;
    for &r in &founders {
        // A founder has the colour it has in the instrument.
        let founder = if t.eco { t.nodes[r].id as u32 } else { t.nodes[r].slot };
        let mut stack: Vec<(usize, usize)> = vec![(r, 0)];
        while let Some(&mut (node, ref mut next)) = stack.last_mut() {
            t.nodes[node].clan = founder;
            if let Some(&child) = children[node].get(*next) {
                *next += 1;
                stack.push((child as usize, 0));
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
    let [root] = founders[..] else { return };
    // Down the trunk to where it first parts, or to the one left alive.
    let mut fork = root;
    while let [only] = children[fork][..] {
        fork = only as usize;
    }
    let born = tick(&t.nodes[fork]);
    // The start of the creature's life, not of the stretch that forks.
    let mut start = fork;
    while t.nodes[start].parent >= 0 && t.nodes[t.nodes[start].parent as usize].id == t.nodes[fork].id {
        start = t.nodes[start].parent as usize;
    }
    t.common_ancestor = Some(Ancestor { id: t.nodes[fork].id, at: t.nodes[start].from, tick: born });
    // Every line is now one colour. So colour the branches that part next,
    // taking the forks in order of time until there are a few of them.
    let mut lines = vec![fork];
    let mut parted = t.nodes[fork].at;
    while lines.len() < BRANCHES {
        let Some(now) = lines.iter().filter(|&&l| !children[l].is_empty()).map(|&l| t.nodes[l].at).min_by(f32::total_cmp) else { break };
        lines = lines.into_iter().flat_map(|l| if t.nodes[l].at <= now && !children[l].is_empty() { children[l].iter().map(|&c| c as usize).collect() } else { vec![l] }).collect();
        parted = now;
    }
    // A branch has its colour from the fork on.
    for l in &mut lines {
        while let p @ 0.. = t.nodes[*l].parent {
            if children[p as usize].len() > 1 {
                break;
            }
            *l = p as usize;
        }
    }
    for n in &mut t.nodes {
        n.clan = TRUNK;
    }
    lines.sort_by(|&a, &b| t.nodes[a].y.total_cmp(&t.nodes[b].y));
    for (k, &l) in lines.iter().enumerate() {
        t.nodes[l].clan = k as u32;
    }
    for i in 0..t.nodes.len() {
        let p = t.nodes[i].parent;
        if p >= 0 && t.nodes[p as usize].clan != TRUNK {
            t.nodes[i].clan = t.nodes[p as usize].clan;
        }
    }
    if lines.len() > 1 {
        // In a run with generations the lines are those of the next one.
        t.branches = Some((lines.len(), if t.eco { parted } else { parted + 1.0 }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use em_engine::runner::Options;

    fn rows(r: &[[i64; 5]]) -> Rows {
        let col = |c: usize| r.iter().map(|r| r[c]).collect::<Vec<i64>>();
        Rows { id: col(0), parent: col(1), generation: col(2), birth: col(3), death: col(4) }
    }

    /// The four generations of three creatures that em openness is tested
    /// on. The last one meets in creature 3 of generation 1.
    #[test]
    fn generations_worked_by_hand() {
        let mut t = Tree::blank(Path::new(""), 0, 0);
        grow_generations(&mut t, &rows(&[
            [0, -1, 0, 0, 10], [1, -1, 0, 0, 10], [2, -1, 0, 0, 10],
            [3, 0, 1, 10, 20], [4, 0, 1, 10, 20], [5, 1, 1, 10, 20],
            [6, 3, 2, 20, 30], [7, 3, 2, 20, 30], [8, 4, 2, 20, 30],
            [9, 6, 3, 30, 40], [10, 6, 3, 30, 40], [11, 7, 3, 30, 40],
        ])).unwrap();
        assert_eq!((t.population, t.generations, t.founders, t.end()), (3, 4, 1, 3.0));
        assert_eq!(t.count, [1, 1, 2, 3]);
        assert_eq!(t.common_ancestor, Some(Ancestor { id: 3, at: 1.0, tick: 10 }));
        // 3 parts into 6 and 7, and 6 into 9 and 10, so three branches.
        assert_eq!(t.branches, Some((3, 3.0)));
        assert_eq!(t.nodes.iter().map(|n| n.id).collect::<Vec<_>>(), [0, 3, 6, 7, 9, 10, 11]);
    }

    /// Epochs of ten ticks. Creature 0 has a child, 1, at tick 4 and
    /// another, 3, at tick 12, and dies. 1 has 2 at tick 8 and 5 at tick 25
    /// and lives on. 4 is a child of 2 that dies young.
    #[test]
    fn epochs_worked_by_hand() {
        let mut t = Tree::blank(Path::new(""), 0, 0);
        grow_epochs(&mut t, &rows(&[[0, -1, 1, 0, 14], [1, 0, 2, 4, -1], [2, 1, 1, 8, 15], [3, 0, 2, 12, -1], [4, 2, 1, 13, 18], [5, 1, 2, 25, -1]]), 10, 3).unwrap();
        assert_eq!((t.population, t.generations, t.founders, t.end()), (3, 3, 1, 3.0));
        // At tick 10: 0 and 1. At tick 20: 1 and 3. At tick 30: 1, 3 and 5.
        assert_eq!(t.count, [2, 2, 3]);
        assert_eq!(t.common_ancestor, Some(Ancestor { id: 0, at: 0.0, tick: 0 }));
        // 0 until its first child, 0 until its second, 1 until 5, 1 to the
        // end, 3 to the end and 5 to the end. 2 and 4 have nobody left.
        let said: Vec<(i64, f32, f32, i32)> = t.nodes.iter().map(|n| (n.id, n.from, n.at, n.parent)).collect();
        assert_eq!(said, [(0, 0.0, 0.4, -1), (0, 0.4, 1.2, 0), (1, 0.4, 2.5, 0), (1, 2.5, 3.0, 2), (3, 1.2, 3.0, 1), (5, 2.5, 3.0, 2)]);
        // A newcomer that lasts means there is no common ancestor.
        let mut t = Tree::blank(Path::new(""), 0, 0);
        grow_epochs(&mut t, &rows(&[[0, -1, 1, 0, -1], [1, -1, 2, 15, -1]]), 10, 2).unwrap();
        assert_eq!((t.founders, t.common_ancestor, t.count.clone()), (2, None, vec![1, 2]));
        assert!(grow_epochs(&mut Tree::blank(Path::new(""), 0, 0), &rows(&[[1, 0, 0, 0, -1]]), 10, 1).is_err());
    }

    /// A run that keeps no full lineage is not said to be waiting for one,
    /// and a damaged file is not said to be missing.
    #[test]
    fn a_missing_lineage_is_explained() {
        let base = std::env::temp_dir().join(format!("em-view-no-tree-{}", std::process::id()));
        let yaml = "name: bare\nseeds: 1\nworld: { size: [32, 32], food_count: 64 }\npopulation: 32\nlifetime_ticks: 20\ngenerations: 2\nbrain: { architecture: reflex }\n";
        for (keep, says) in [(false, "log.lineage is false"), (true, "written at each checkpoint")] {
            let mut cfg = Config::from_yaml_new(yaml).unwrap();
            cfg.log.lineage = keep;
            let dir = runner::run_all(cfg, &base, &[0], &Options { threads: 1, ..Default::default() }).unwrap().0;
            let file = runner::seed_dir(&dir, 0).join("lineage.parquet");
            assert_eq!(file.is_file(), keep);
            if keep {
                std::fs::write(&file, "damaged").unwrap();
                let said = load(&dir, 0, 0).error.unwrap();
                assert!(said.contains("lineage.parquet: ") && !said.contains(says), "{said}");
                std::fs::remove_file(&file).unwrap();
            }
            let said = load(&dir, 0, 0).error.unwrap();
            assert!(said.contains(says), "{said}");
        }
        let _ = std::fs::remove_dir_all(base);
    }

    /// A real ecological run, finished and unfinished, against em openness.
    #[test]
    fn an_ecological_tree_agrees_with_em_openness() {
        let base = std::env::temp_dir().join(format!("em-view-tree-{}", std::process::id()));
        let yaml = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/ecology-small.yaml")).unwrap();
        let mut cfg = Config::from_yaml_new(&yaml).unwrap();
        (cfg.generations, cfg.log.checkpoint_every) = (60, 20);
        cfg.probes.clear();
        for (part, stop) in [("whole", None), ("half", Some(20))] {
            let opt = Options { threads: 2, stop_at: stop, ..Default::default() };
            let dir = runner::run_all(cfg.clone(), &base.join(part), &[0], &opt).unwrap().0;
            let t = load(&dir, 0, 0);
            assert_eq!(t.error, None, "{part}");
            assert!(t.eco && t.generations == stop.unwrap_or(60) as usize, "{part}");
            let ask = |w: usize| {
                let o = em_cli::openness::OpennessOpt { seed: Some(0), seeds: None, window: Some(w as u32), relive: false, threads: 1, quiet: true };
                em_cli::openness::openness(&dir, &o).unwrap().0["seeds"][0]["series"].clone()
            };
            // The creatures alive at the end of epoch e whose line lasts to
            // the end are the persistent ones over a window that reaches it.
            for w in [1, 2, 5, 10, t.generations - 1] {
                assert_eq!(t.count[t.generations - 1 - w] as f64, ask(w)["persistent"].as_array().unwrap().last().unwrap().as_f64().unwrap(), "{part}, window {w}");
            }
            let depth = ask(1)["coalescence_depth"].as_array().unwrap().last().unwrap().as_f64();
            assert_eq!(depth.map(|d| (d * 1e4).round()), t.common_ancestor.map(|a| ((t.generations as f64 - a.tick as f64 / cfg.lifetime_ticks as f64) * 1e4).round()), "{part}");
        }
        let _ = std::fs::remove_dir_all(base);
    }
}
