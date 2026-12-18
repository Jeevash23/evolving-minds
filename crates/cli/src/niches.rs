//! `em niches`: in which worlds can each creature make a living?
//!
//! Every creature alive in a checkpoint is given test lives of one lifetime
//! in a fresh copy of its world, some with each food type good. Nobody is
//! born in a test life, also when the run is ecological, so a creature is
//! judged on what it does itself. A creature makes a living in a world when
//! it ends its lives there with at least the energy it started with, on
//! average. The creatures are then sorted by the set of worlds they can
//! live in. Two kinds that each live on one cue only are two ways to make
//! a living side by side.

use crate::learners;
use em_engine::config::Config;
use em_engine::{runner, store, Run};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;

/// A kind is present when it holds at least this share of the creatures.
pub const PRESENT: f64 = 0.1;

pub struct NichesOpt {
    pub seed: Option<u32>,
    /// The checkpoint to test, by generation. None is the latest.
    pub generation: Option<u32>,
    /// Test lives in each world.
    pub lives: u32,
    pub threads: usize,
    /// Trace every creature to its ancestor this many epochs back and set
    /// the lines beside the kinds. Ecological runs with a lineage only.
    pub lines: Option<u32>,
}

/// The creatures alive in a checkpoint.
struct Living {
    genomes: Vec<f32>,
    genome_len: usize,
    generation: u32,
    /// The scheduled good food type, and the good type in each region.
    good: u8,
    good_by_region: Vec<u8>,
    /// The region each creature was in. Empty for a run with generations,
    /// where creatures are scattered afresh at the start of every life.
    region: Vec<u8>,
    /// The identity of each creature, for an ecological run.
    ids: Vec<i64>,
}

/// A creature is a specialist by its diet when it can digest at least
/// this share of one food type.
pub const DIET_SPECIALIST: f64 = 0.75;

/// The diets of the creatures: the share of every food type each can
/// digest, creature by creature in the order of the types.
struct Diets {
    types: usize,
    shares: Vec<f64>,
}

impl Diets {
    fn of(&self, creature: usize, kind: usize) -> f64 {
        self.shares[creature * self.types + kind]
    }
    /// The mean share of a food type over some creatures.
    fn mean(&self, who: &[usize], kind: usize) -> f64 {
        who.iter().map(|&k| self.of(k, kind)).sum::<f64>() / who.len().max(1) as f64
    }
    /// The food types whose spread is counted. With two types the share of
    /// one says the other, so only type 0 is.
    fn counted(&self) -> usize {
        if self.types == 2 { 1 } else { self.types }
    }
}

/// The spread of diets among the creatures, from the diet genes at the
/// end of each genome. With two food types it is the share of food type 0
/// each can digest. With three or four it is given type by type.
fn diets(genomes: &[f32], g: usize, types: usize) -> (Diets, Value) {
    if types > 2 {
        return diets_of_many(genomes, g, types);
    }
    let (d, v) = diets_of_two(genomes, g);
    (Diets { types: 2, shares: d.iter().flat_map(|&x| [x, 1.0 - x]).collect() }, v)
}

/// The spread of diets over three or four food types.
fn diets_of_many(genomes: &[f32], g: usize, types: usize) -> (Diets, Value) {
    let mut shares = Vec::with_capacity(genomes.len() / g * types);
    let mut one = vec![0.0f32; types];
    for row in genomes.chunks_exact(g) {
        em_engine::brain::diet::shares(&row[g - types..], &mut one);
        shares.extend(one.iter().map(|&x| x as f64));
    }
    let d = Diets { types, shares };
    let creatures = d.shares.len() / types;
    let n = creatures.max(1) as f64;
    let tidy = |x: f64| (x * 1e6).round() / 1e6;
    let everyone: Vec<usize> = (0..creatures).collect();
    let mean: Vec<f64> = (0..types).map(|t| d.mean(&everyone, t)).collect();
    let sd: Vec<f64> = (0..types).map(|t| (everyone.iter().map(|&k| (d.of(k, t) - mean[t]) * (d.of(k, t) - mean[t])).sum::<f64>() / n).sqrt()).collect();
    let histograms: Vec<Vec<u64>> = (0..types).map(|t| {
        let mut bins = vec![0u64; 10];
        for &k in &everyone {
            bins[((d.of(k, t) * 10.0) as usize).min(9)] += 1;
        }
        bins
    }).collect();
    let on: Vec<f64> = (0..types).map(|t| everyone.iter().filter(|&&k| d.of(k, t) >= DIET_SPECIALIST).count() as f64 / n).collect();
    let present = on.iter().filter(|&&x| tidy(x) >= PRESENT).count();
    let v = json!({
        "types": types,
        "mean_share": mean.iter().map(|&x| tidy(x)).collect::<Vec<f64>>(),
        "sd_share": sd.iter().map(|&x| tidy(x)).collect::<Vec<f64>>(),
        "histograms": histograms,
        "specialists_on": on.iter().map(|&x| tidy(x)).collect::<Vec<f64>>(),
        "between": tidy(everyone.iter().filter(|&&k| (0..types).all(|t| d.of(k, t) < DIET_SPECIALIST)).count() as f64 / n),
        "specialists_present": present,
        "all_specialists_present": present == types,
    });
    (d, v)
}

/// The spread of diets over two food types: the share of food type 0 each
/// creature can digest, from the diet gene at the end of its genome.
fn diets_of_two(genomes: &[f32], g: usize) -> (Vec<f64>, Value) {
    let d: Vec<f64> = genomes.chunks_exact(g).map(|row| em_engine::brain::diet::share(row[g - 1]) as f64).collect();
    let n = d.len().max(1) as f64;
    let mean = d.iter().sum::<f64>() / n;
    let sd = (d.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n).sqrt();
    let mut bins = [0u64; 10];
    for &x in &d {
        bins[((x * 10.0) as usize).min(9)] += 1;
    }
    let tidy = |x: f64| (x * 1e6).round() / 1e6;
    let share = |f: &dyn Fn(f64) -> bool| tidy(d.iter().filter(|&&x| f(x)).count() as f64 / n);
    let v = json!({
        "mean": tidy(mean), "sd": tidy(sd),
        "min": tidy(d.iter().copied().fold(f64::INFINITY, f64::min)), "max": tidy(d.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        "histogram": bins,
        "specialists_on_0": share(&|x| x >= DIET_SPECIALIST),
        "specialists_on_1": share(&|x| x <= 1.0 - DIET_SPECIALIST),
        "between": share(&|x| x > 1.0 - DIET_SPECIALIST && x < DIET_SPECIALIST),
        "both_specialists_present": share(&|x| x >= DIET_SPECIALIST) >= PRESENT && share(&|x| x <= 1.0 - DIET_SPECIALIST) >= PRESENT,
    });
    (d, v)
}

/// The genomes of the creatures alive in a checkpoint, its generation and
/// the food type that was good.
fn living(cfg: &Config, dir: &Path, seed: u32, generation: Option<u32>) -> Result<Living, String> {
    let (cfg2, run, path) = learners::restore(dir, seed, None, generation)?;
    let g = run.genome_len();
    let good_by_region: Vec<u8> = (0..cfg.world.regions as u8).map(|r| run.world.good_in(run.good_late, r)).collect();
    if !cfg.ecological() {
        return Ok(Living { genomes: run.genomes.clone(), genome_len: g, generation: run.gen, good: run.good_late, good_by_region, region: Vec::new(), ids: Vec::new() });
    }
    // Slots of the dead still hold old genomes. The world says who lives.
    let c = store::read_checkpoint(&path, &cfg2.hash(), seed)?;
    if c.eco.is_empty() {
        return Err(format!("{}: holds no world, so it cannot say who was alive", path.display()));
    }
    let mut run = run;
    run.restore_eco(&c.eco)?;
    let mut live: Vec<usize> = run.world.live.iter().map(|&i| i as usize).collect();
    live.sort_unstable();
    let region = live.iter().map(|&i| run.world.region_of(run.world.x[i])).collect();
    let ids = run.eco.as_ref().map(|e| live.iter().map(|&i| e.ids[i]).collect()).unwrap_or_default();
    Ok(Living { genomes: live.iter().flat_map(|&i| run.genomes[i * g..(i + 1) * g].iter().copied()).collect(), genome_len: g, generation: run.gen, good: run.good_late, good_by_region, region, ids })
}

/// Where the kinds are, for a run with food regions. For each region: the
/// food type that pays there, the creatures in it and their kinds. Then
/// the share of single-cue specialists that are in a region where their
/// cue pays, which is 1 over the number of regions if kinds are spread
/// without regard to place.
fn by_region(kinds: &[String], l: &Living) -> Value {
    let regions = l.good_by_region.len();
    let mut rows = Vec::new();
    let (mut specialists, mut at_home) = (0usize, 0usize);
    for r in 0..regions {
        let here: Vec<String> = kinds.iter().zip(&l.region).filter(|(_, &at)| at as usize == r).map(|(k, _)| k.clone()).collect();
        let good = l.good_by_region[r].to_string();
        at_home += here.iter().filter(|k| **k == good).count();
        let mut row = sort_kinds(&here, 0);
        row["region"] = json!(r);
        row["good_type"] = json!(l.good_by_region[r]);
        row["creatures"] = json!(here.len());
        row.as_object_mut().unwrap().retain(|k, _| matches!(k.as_str(), "region" | "good_type" | "creatures" | "kinds"));
        rows.push(row);
    }
    specialists += kinds.iter().filter(|k| k.as_str() != "none" && !k.contains('+')).count();
    json!({
        "regions": rows,
        "specialists": specialists,
        "specialists_where_their_cue_pays": at_home,
        "share_where_their_cue_pays": if specialists == 0 { Value::Null } else { json!((at_home as f64 / specialists as f64 * 1e6).round() / 1e6) },
        "share_by_chance": (1e6 / regions as f64).round() / 1e6,
    })
}

/// The lines of descent of the living, set beside their kinds. `back` gives
/// the ancestor of each creature `w` epochs before, by identity. A line is
/// everyone who shares one such ancestor.
fn lines(kinds: &[String], l: &Living, back: &[(i64, Option<i64>)], w: u32, diet: Option<&Diets>) -> Result<Value, String> {
    use std::collections::BTreeMap;
    let tidy = |x: f64| (x * 1e6).round() / 1e6;
    let of: BTreeMap<i64, Option<i64>> = back.iter().copied().collect();
    if of.len() != l.ids.len() || l.ids.iter().any(|id| !of.contains_key(id)) {
        return Err("the lineage and the checkpoint do not hold the same creatures, so no line is reported".into());
    }
    let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    let mut orphans = 0usize;
    for (k, id) in l.ids.iter().enumerate() {
        match of[id] {
            Some(a) => groups.entry(a).or_default().push(k),
            None => orphans += 1,
        }
    }
    let n = l.ids.len();
    let traced = n - orphans;
    let mut order: Vec<(&i64, &Vec<usize>)> = groups.iter().collect();
    order.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));
    let pairs = |c: usize| (c * c.saturating_sub(1) / 2) as f64;
    // Pairs of creatures of one kind, inside lines and over everyone traced.
    let count_kinds = |who: &[usize]| {
        let mut c: BTreeMap<&str, usize> = BTreeMap::new();
        for &k in who {
            *c.entry(kinds[k].as_str()).or_insert(0) += 1;
        }
        c
    };
    let everyone: Vec<usize> = order.iter().flat_map(|g| g.1.iter().copied()).collect();
    let same_all: f64 = count_kinds(&everyone).values().map(|&c| pairs(c)).sum();
    let (mut same_in, mut pairs_in) = (0.0, 0.0);
    let mut rows = Vec::new();
    let mut own: Vec<&str> = Vec::new();
    let regions = l.good_by_region.len();
    for (anc, who) in &order {
        let c = count_kinds(who);
        same_in += c.values().map(|&x| pairs(x)).sum::<f64>();
        pairs_in += pairs(who.len());
        let share = who.len() as f64 / n as f64;
        if share < PRESENT {
            continue;
        }
        let (top, top_n) = c.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).map(|(k, &v)| (*k, v)).unwrap_or(("none", 0));
        // A line has a way of its own when more than half of it lives on
        // one food type only, the same one.
        let specialist = top != "none" && !top.contains('+') && 2 * top_n > who.len();
        if specialist {
            own.push(top);
        }
        let here: Vec<String> = who.iter().map(|&k| kinds[k].clone()).collect();
        let mut row = json!({
            "ancestor": anc, "creatures": who.len(), "share": tidy(share),
            "kinds": sort_kinds(&here, 0)["kinds"],
            "commonest_kind": top, "commonest_kind_share": tidy(top_n as f64 / who.len() as f64),
            "specialist_on": if specialist { json!(top) } else { Value::Null },
        });
        match diet {
            Some(d) if d.types == 2 => row["mean_share_of_type_0"] = json!(tidy(d.mean(who, 0))),
            Some(d) => row["mean_shares"] = (0..d.types).map(|t| tidy(d.mean(who, t))).collect::<Vec<f64>>().into(),
            None => {}
        }
        if regions > 1 && !l.region.is_empty() {
            row["creatures_by_region"] = (0..regions).map(|r| who.iter().filter(|&&k| l.region[k] as usize == r).count()).collect::<Vec<usize>>().into();
        }
        rows.push(row);
    }
    let entropy: f64 = order.iter().map(|g| g.1.len() as f64 / traced.max(1) as f64).map(|p| -p * p.ln()).sum::<f64>().max(0.0);
    let pairs_out = pairs(traced) - pairs_in;
    let mut ways: Vec<&str> = own.clone();
    ways.sort_unstable();
    ways.dedup();
    let mut v = json!({
        "window": w,
        "lines": order.len(),
        "lines_present": rows.len(),
        "effective_number": if traced == 0 { Value::Null } else { json!(tidy(entropy.exp())) },
        "newcomer_share": tidy(orphans as f64 / n as f64),
        "largest_line_share": order.first().map(|g| tidy(g.1.len() as f64 / n as f64)),
        "same_kind_within_lines": if pairs_in > 0.0 { json!(tidy(same_in / pairs_in)) } else { Value::Null },
        "same_kind_between_lines": if pairs_out > 0.0 { json!(tidy((same_all - same_in) / pairs_out)) } else { Value::Null },
        "specialist_lines": own.len(),
        "ways_held_by_lines": ways.len(),
        "each_line_its_own_way": ways.len() >= 2,
        "present": rows,
    });
    if let Some(d) = diet {
        // How much of the spread of diets lies between lines, summed
        // over the food types that are counted.
        let (mut total, mut between) = (0.0f64, 0.0f64);
        for t in 0..d.counted() {
            let mean = everyone.iter().map(|&k| d.of(k, t)).sum::<f64>() / traced.max(1) as f64;
            total += everyone.iter().map(|&k| (d.of(k, t) - mean) * (d.of(k, t) - mean)).sum::<f64>();
            between += order.iter().map(|g| {
                let m = g.1.iter().map(|&k| d.of(k, t)).sum::<f64>() / g.1.len() as f64;
                g.1.len() as f64 * (m - mean) * (m - mean)
            }).sum::<f64>();
        }
        v["diet_variance_between_lines"] = if total > 0.0 { json!(tidy(between / total)) } else { Value::Null };
    }
    Ok(v)
}

/// The worlds a creature lives in, as text: "0", "1", "0+1" or "none".
fn kind(ends: &[f64], start: f64) -> String {
    let lived: Vec<String> = ends.iter().enumerate().filter(|(_, &e)| e >= start).map(|(w, _)| w.to_string()).collect();
    if lived.is_empty() { "none".into() } else { lived.join("+") }
}

/// The share of each kind, and how many kinds are present.
fn sort_kinds(kinds: &[String], types: usize) -> Value {
    let n = kinds.len().max(1) as f64;
    let mut names: Vec<String> = kinds.to_vec();
    names.sort_by_key(|k| (k == "none", k.len(), k.clone()));
    names.dedup();
    let rows: Vec<Value> = names.iter().map(|k| {
        let c = kinds.iter().filter(|x| *x == k).count();
        json!({ "lives_on": k, "creatures": c, "share": (c as f64 / n * 1e6).round() / 1e6 })
    }).collect();
    let present = |r: &&Value| r["share"].as_f64().unwrap_or(0.0) >= PRESENT && r["lives_on"] != "none";
    let single = |r: &&Value| !r["lives_on"].as_str().unwrap_or("").contains('+');
    json!({
        "kinds": rows,
        "ways_present": rows.iter().filter(present).count(),
        "specialists_present": rows.iter().filter(present).filter(single).count(),
        "all_specialists_present": rows.iter().filter(present).filter(single).count() == types,
    })
}

fn seed_niches(dir: &Path, cfg: &Config, seed: u32, o: &NichesOpt) -> Result<Value, String> {
    let l = living(cfg, dir, seed, o.generation)?;
    let (genomes, g, gen, good) = (&l.genomes, l.genome_len, l.generation, l.good);
    let alive = genomes.len() / g.max(1);
    if alive == 0 {
        return Err(format!("seed {seed}: nobody is alive in this checkpoint"));
    }
    // The same world with no births, deaths of age or newcomers, and no
    // probes. Every creature starts with the config's starting energy.
    let mut test = cfg.clone();
    test.mode = "generational".into();
    test.population = alive;
    test.probes.clear();
    test.genome.init_from.clear();
    // A test world is one place with one good food type, also when the
    // run's own world has food regions. A creature that lives on cue 0
    // only is then a creature that can live in the region where cue 0 pays.
    test.world.regions = 1;
    test.world.regrow_in_region = false;
    test.world.barrier_leak = 1.0;
    test.log.region_crossings = false;
    // Predators that live in the world need an ecological world. A test
    // life has none of them, so a creature is judged on its foraging.
    if test.predators.living.is_some() {
        test.predators = Default::default();
    }
    let start = test.energy.start;
    let types = test.world.food_types;
    let mut run = Run::new(Arc::new(test), seed);
    run.genomes.copy_from_slice(genomes);
    let root = run.root;
    let mut ends = vec![vec![0.0f64; types]; alive];
    for life in 0..o.lives {
        // New places for food and creatures in each life, the same for every world.
        run.root = root.derive(0x6e69_6368_6573).derive(life as u64);
        for w in 0..types {
            run.gen = gen;
            run.good_early = w as u8;
            run.good_late = w as u8;
            // With a diet the world has no good food type. World w is then
            // the world where only food of type w grows.
            if cfg.genome.diet {
                run.world.set_only_food(Some(w as u8));
            }
            run.begin_generation();
            while run.world.tick < run.world.lifetime {
                run.step();
            }
            for (i, e) in ends.iter_mut().enumerate() {
                e[w] += run.world.energy[i] as f64 / 1e6 / o.lives as f64;
            }
        }
    }
    let kinds: Vec<String> = ends.iter().map(|e| kind(e, start)).collect();
    let mut v = sort_kinds(&kinds, types);
    v["seed"] = json!(seed);
    v["generation"] = json!(gen);
    v["creatures"] = json!(alive);
    v["good_type_then"] = json!(good);
    // In a world whose bad bite changes over the epochs, the cost the test
    // lives were lived at, read back from the test world.
    if cfg.world.ramp_generations > 0 {
        v["bad_bite_energy"] = json!(run.world.bad_bite() as f64 / 1e6);
    }
    let diet = cfg.genome.diet.then(|| diets(genomes, g, types));
    if let Some(w) = o.lines {
        if l.ids.is_empty() {
            return Err("--lines traces lines of descent in an ecological run. A run with generations has no creatures that live on from one checkpoint to the next".into());
        }
        let back = crate::openness::lines_back(dir, cfg, seed, gen as usize, w as usize)?;
        v["lines"] = lines(&kinds, &l, &back, w, diet.as_ref().map(|d| &d.0)).map_err(|e| format!("seed {seed}: {e}"))?;
    }
    if let Some((d, spread)) = diet {
        v["diets"] = spread;
        // The mean diet of each kind: does what a creature can live on
        // follow what it can digest?
        let mut names: Vec<&String> = kinds.iter().collect();
        names.sort();
        names.dedup();
        v["diet_by_kind"] = names.iter().map(|k| {
            let who: Vec<usize> = (0..kinds.len()).filter(|&c| &kinds[c] == *k).collect();
            if d.types == 2 {
                let of: Vec<f64> = who.iter().map(|&c| d.of(c, 0)).collect();
                json!({ "lives_on": k, "creatures": of.len(), "mean_share_of_type_0": ((of.iter().sum::<f64>() / of.len().max(1) as f64) * 1e6).round() / 1e6 })
            } else {
                json!({ "lives_on": k, "creatures": who.len(), "mean_shares": (0..d.types).map(|t| (d.mean(&who, t) * 1e6).round() / 1e6).collect::<Vec<f64>>() })
            }
        }).collect::<Vec<Value>>().into();
    }
    if cfg.world.regions > 1 {
        v["good_type_by_region"] = json!(l.good_by_region);
        if !l.region.is_empty() {
            v["by_region"] = by_region(&kinds, &l);
        }
    }
    v["mean_end_energy"] = (0..types).map(|w| ((ends.iter().map(|e| e[w]).sum::<f64>() / alive as f64) * 1e6).round() / 1e6).collect::<Vec<f64>>().into();
    Ok(v)
}

/// The JSON reply of `em niches` and its text.
pub fn niches(dir: &Path, o: &NichesOpt) -> Result<(Value, String), String> {
    if o.lives == 0 {
        return Err("--lives must be at least 1".into());
    }
    let (cfg, m) = runner::load_run(dir)?;
    let seeds = match o.seed {
        Some(s) if !m.seeds.contains(&s) => return Err(format!("this run has no seed {s}")),
        Some(s) => vec![s],
        None => m.seeds.clone(),
    };
    let mut rows = Vec::new();
    for r in runner::parallel(seeds.len(), o.threads, |k| seed_niches(dir, &cfg, seeds[k], o)) {
        rows.push(r?);
    }
    let types = cfg.world.food_types;
    let mut text = format!("{}  {}  {} test lives of {} ticks in each world, starting energy {}\n{:>4} {:>6} {:>9} {:>5} {:>11}  {}\n", m.name, &m.config_hash[..12], o.lives, cfg.lifetime_ticks, cfg.energy.start, "seed", "gen", "creatures", "ways", "specialists", "share of creatures by the worlds they make a living in");
    for r in &rows {
        let kinds = r["kinds"].as_array().map(|k| k.iter().map(|x| format!("{} {:.0}%", x["lives_on"].as_str().unwrap_or(""), 100.0 * x["share"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(", ")).unwrap_or_default();
        text += &format!("{:>4} {:>6} {:>9} {:>5} {:>11}  {kinds}\n", r["seed"], r["generation"], r["creatures"], r["ways_present"], r["specialists_present"]);
        if let Some(regions) = r["by_region"]["regions"].as_array() {
            for reg in regions {
                let kinds = reg["kinds"].as_array().map(|k| k.iter().map(|x| format!("{} {:.0}%", x["lives_on"].as_str().unwrap_or(""), 100.0 * x["share"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(", ")).unwrap_or_default();
                text += &format!("{:>28} region {} where cue {} pays, {} creatures: {kinds}\n", "", reg["region"], reg["good_type"], reg["creatures"]);
            }
            if let Some(share) = r["by_region"]["share_where_their_cue_pays"].as_f64() {
                text += &format!("{:>28} {} of {} specialists are where their cue pays ({:.0}%, {:.0}% by chance)\n", "", r["by_region"]["specialists_where_their_cue_pays"], r["by_region"]["specialists"], 100.0 * share, 100.0 * r["by_region"]["share_by_chance"].as_f64().unwrap_or(0.0));
            }
        }
        if let Some(d) = r["diets"].as_object() {
            let _ = d;
        }
        if let Some(li) = r["lines"].as_object() {
            let pct = |v: &Value| v.as_f64().map(|x| format!("{:.0}%", 100.0 * x)).unwrap_or("-".into());
            text += &format!("{:>28} lines {} epochs back: {} in all, {} present, effective number {}, newcomers {}. Same kind inside a line {}, between lines {}\n", "", li["window"], li["lines"], li["lines_present"], li["effective_number"].as_f64().map(|x| format!("{x:.2}")).unwrap_or("-".into()), pct(&li["newcomer_share"]), pct(&li["same_kind_within_lines"]), pct(&li["same_kind_between_lines"]));
            for p in li["present"].as_array().into_iter().flatten() {
                let kinds = p["kinds"].as_array().map(|k| k.iter().map(|x| format!("{} {:.0}%", x["lives_on"].as_str().unwrap_or(""), 100.0 * x["share"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(", ")).unwrap_or_default();
                let diet = p["mean_share_of_type_0"].as_f64().map(|x| format!(", mean diet {x:.2}")).or_else(|| p["mean_shares"].as_array().map(|a| format!(", mean diet {}", a.iter().map(|x| format!("{:.2}", x.as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(" ")))).unwrap_or_default();
                let place = p["creatures_by_region"].as_array().map(|a| format!(", by region {}", a.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" and "))).unwrap_or_default();
                text += &format!("{:>30} line of {} creatures ({}): {kinds}{diet}{place}\n", "", p["creatures"], pct(&p["share"]));
            }
        }
        if let Some(m) = r["diets"]["mean_share"].as_array() {
            let list = |a: &Value, pct: bool| a.as_array().map(|a| a.iter().map(|x| if pct { format!("{:.0}%", 100.0 * x.as_f64().unwrap_or(0.0)) } else { format!("{:.3}", x.as_f64().unwrap_or(0.0)) }).collect::<Vec<_>>().join(" ")).unwrap_or_default();
            text += &format!("{:>28} diets over {} food types, type by type: mean share {}, sd {}. Specialists on each type {}, on none {:.0}%\n", "", m.len(), list(&r["diets"]["mean_share"], false), list(&r["diets"]["sd_share"], false), list(&r["diets"]["specialists_on"], true), 100.0 * r["diets"]["between"].as_f64().unwrap_or(0.0));
        } else if let Some(d) = r["diets"].as_object() {
            text += &format!("{:>28} diets, as the share of type 0 a creature can digest: mean {:.3}, sd {:.3}. On type 0 {:.0}%, on type 1 {:.0}%, between {:.0}%. Tenths from 0 to 1: {}\n", "", d["mean"].as_f64().unwrap_or(0.0), d["sd"].as_f64().unwrap_or(0.0), 100.0 * d["specialists_on_0"].as_f64().unwrap_or(0.0), 100.0 * d["specialists_on_1"].as_f64().unwrap_or(0.0), 100.0 * d["between"].as_f64().unwrap_or(0.0), d["histogram"].as_array().map(|h| h.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")).unwrap_or_default());
        }
    }
    if o.lines.is_some() {
        text = text.replace("share of creatures by the worlds they make a living in\n", "share of creatures by the worlds they make a living in, then its lines\n");
    }
    let count = |f: &dyn Fn(&Value) -> bool| rows.iter().filter(|r| f(r)).count();
    let all = count(&|r| r["all_specialists_present"] == true);
    text += &format!("A way is present when at least {:.0}% of the creatures live that way. In {all} of {} seeds a specialist on each of the {types} cues is present.", 100.0 * PRESENT, rows.len());
    let many = cfg.genome.diet && types > 2;
    let mut v = json!({
        "run_dir": dir.display().to_string(), "name": m.name, "config_hash": m.config_hash, "mode": cfg.mode,
        "regions": cfg.world.regions,
        "diet": cfg.genome.diet,
        "seeds_with_both_diet_specialists": if cfg.genome.diet && !many { json!(count(&|r| r["diets"]["both_specialists_present"] == true)) } else { Value::Null },
        "lives_per_world": o.lives, "lifetime_ticks": cfg.lifetime_ticks, "start_energy": cfg.energy.start, "present_share": PRESENT,
        "definitions": {
            "test_life": "One lifetime in a fresh copy of the run's world with one food type good throughout, no births and no newcomers, in which every creature alive in the checkpoint starts with the config's starting energy, and where each further life draws new places for food and creatures that are the same for every world.",
            "makes_a_living": "A creature makes a living in a world when its energy at the end of its test lives there, averaged over the lives, is at least the starting energy.",
            "lives_on": "The food types whose worlds a creature makes a living in, written as 0, 1, 0+1 or none.",
            "ways_present": "The number of kinds other than none that hold at least present_share of the creatures.",
            "specialists_present": "The number of those kinds that live on one food type only, and all_specialists_present says whether there is one for every food type.",
            "diets": "Only for a run with a heritable diet (genome.diet). There a bite pays by the diet of the creature that eats it, so test world w is the world where only food of type w grows, and a creature lives on the food types it can make a living from alone. diets is the spread of the diet itself over the creatures: each creature's share of food type 0 it can digest, with its mean, standard deviation and a histogram in tenths. A creature is a specialist by diet when its share of one type is at least 0.75, and both_specialists_present says whether each kind holds at least present_share of the creatures. diet_by_kind gives the mean diet of the creatures of each kind.",
            "lines": "Only with --lines W, for an ecological run that kept a lineage. Every living creature is traced to its ancestor that was alive W epochs before the checkpoint, and a line is everyone who shares one such ancestor, so the lines are the persistent creatures of em openness at that window. lines is how many there are, lines_present how many hold at least present_share of the creatures, effective_number is exp of the entropy of their shares and newcomer_share is the part of the living with no ancestor then. same_kind_within_lines is the chance that two creatures of one line are of the same kind and same_kind_between_lines the same chance for two creatures of different lines. A line present is a specialist line when more than half of it lives on one food type only, ways_held_by_lines counts the food types that have such a line, and each_line_its_own_way says whether there are two. With a diet, diet_variance_between_lines is the share of the variance of the diet that lies between the lines.",
            "bad_bite_energy": "Only for a run whose bad bite changes (world.ramp_generations above 0). What a bad bite cost in the generation or epoch of the checkpoint, which is what it costs in the test lives. It follows world.ramp_start.",
            "by_region": "Only for an ecological run with food regions. A test world has one region, so a kind is a food type a creature can live on wherever it is. by_region then sorts the creatures by the region they were in when the checkpoint was written, and share_where_their_cue_pays is the share of single-cue specialists found in a region where their cue is the good one, against share_by_chance for kinds spread without regard to place.",
        },
        "seeds_with_all_specialists": all,
        "seeds_with_two_or_more_ways": count(&|r| r["ways_present"].as_u64().unwrap_or(0) >= 2),
        "seeds": rows,
    });
    if many {
        v["food_types"] = json!(types);
        v["seeds_with_all_diet_specialists"] = json!(count(&|r| r["diets"]["all_specialists_present"] == true));
        v["definitions"]["diets_over_more_types"] = json!("Only for a run with a heritable diet over three or four food types. A creature then has one share for each food type, and diets gives them type by type, in the order of the types: mean_share and sd_share over the creatures, histograms with the creatures in tenths of each share, and specialists_on, the part of the creatures whose share of that type is at least 0.75. between is the part with no such share. specialists_present counts the food types whose specialists hold at least present_share of the creatures and all_specialists_present says whether every type has them. seeds_with_all_diet_specialists counts the seeds where it is true, and seeds_with_both_diet_specialists is left empty. diet_by_kind and each line present give mean_shares, the mean share of every type, in place of mean_share_of_type_0. diet_variance_between_lines is the variance of the shares that lies between the lines, summed over the food types, over the same sum for the whole variance.");
    }
    Ok((v, text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use em_engine::runner::Options;

    #[test]
    fn kinds_by_hand() {
        assert_eq!(kind(&[31.0, 2.0], 30.0), "0");
        assert_eq!(kind(&[0.0, 30.0], 30.0), "1");
        assert_eq!(kind(&[40.0, 30.0], 30.0), "0+1");
        assert_eq!(kind(&[29.9, 0.0], 30.0), "none");
        let k = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // Six on cue 0, three on cue 1, one on neither: two ways, both specialists.
        let v = sort_kinds(&k(&["0", "0", "1", "0", "none", "0", "1", "0", "1", "0"]), 2);
        assert_eq!(v["kinds"], json!([{ "lives_on": "0", "creatures": 6, "share": 0.6 }, { "lives_on": "1", "creatures": 3, "share": 0.3 }, { "lives_on": "none", "creatures": 1, "share": 0.1 }]));
        assert_eq!((v["ways_present"].as_u64(), v["specialists_present"].as_u64(), v["all_specialists_present"].as_bool()), (Some(2), Some(2), Some(true)));
        // One creature in twenty on cue 1 is not enough to count.
        let mut many = vec!["0+1"; 19];
        many.push("1");
        let v = sort_kinds(&k(&many), 2);
        assert_eq!((v["ways_present"].as_u64(), v["specialists_present"].as_u64(), v["all_specialists_present"].as_bool()), (Some(1), Some(0), Some(false)));
    }

    /// Lines set beside kinds, by hand. Ten creatures: a line of four on
    /// cue 0, a line of four on cue 1, one stray of the first line that
    /// lives on both, and one newcomer.
    #[test]
    fn lines_by_hand() {
        let k = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let kinds = k(&["0", "0", "0", "0", "0+1", "1", "1", "1", "1", "none"]);
        let l = Living { genomes: Vec::new(), genome_len: 0, generation: 9, good: 0, good_by_region: vec![0, 1], region: vec![0, 0, 0, 0, 1, 1, 1, 1, 1, 0], ids: (100..110).collect() };
        let back: Vec<(i64, Option<i64>)> = (100..110).map(|id| (id, match id { 100..=104 => Some(7), 105..=108 => Some(8), _ => None })).collect();
        let diet = [1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5];
        let diet = Diets { types: 2, shares: diet.iter().flat_map(|&x| [x, 1.0 - x]).collect() };
        let v = lines(&kinds, &l, &back, 3, Some(&diet)).unwrap();
        assert_eq!((v["lines"].as_u64(), v["lines_present"].as_u64(), v["window"].as_u64()), (Some(2), Some(2), Some(3)));
        assert_eq!(v["newcomer_share"], 0.1);
        assert_eq!(v["largest_line_share"], 0.5);
        // Shares 5/9 and 4/9 of the nine traced.
        let h: f64 = [5.0f64 / 9.0, 4.0 / 9.0].iter().map(|p| -p * p.ln()).sum();
        assert!((v["effective_number"].as_f64().unwrap() - h.exp()).abs() < 1e-5);
        // Inside lines: 6 same pairs of 10 and 6 of 6. Between: none of 20.
        assert_eq!(v["same_kind_within_lines"], 0.75);
        assert_eq!(v["same_kind_between_lines"], 0.0);
        assert_eq!((v["specialist_lines"].as_u64(), v["ways_held_by_lines"].as_u64(), v["each_line_its_own_way"].as_bool()), (Some(2), Some(2), Some(true)));
        let first = &v["present"][0];
        assert_eq!((first["ancestor"].as_i64(), first["creatures"].as_u64(), first["specialist_on"].as_str()), (Some(7), Some(5), Some("0")));
        assert_eq!(first["mean_share_of_type_0"], 0.9);
        assert_eq!(first["creatures_by_region"], json!([4, 1]));
        assert_eq!(v["present"][1]["specialist_on"], "1");
        // Line means 0.9 and 0, overall 0.5: 5*0.16 + 4*0.25 = 1.8 of 2.0.
        assert!((v["diet_variance_between_lines"].as_f64().unwrap() - 0.9).abs() < 1e-6);
        // Two lines on the same cue are one way, and a line of mixed kinds is none.
        let same = lines(&k(&["0", "0", "0", "0", "0", "0", "0", "0", "0", "0"]), &l, &back, 3, None).unwrap();
        assert_eq!((same["specialist_lines"].as_u64(), same["ways_held_by_lines"].as_u64(), same["each_line_its_own_way"].as_bool()), (Some(2), Some(1), Some(false)));
        assert_eq!(same["same_kind_between_lines"], 1.0);
        let mixed = lines(&k(&["0", "1", "0", "1", "0+1", "1", "1", "1", "1", "none"]), &l, &back, 3, None).unwrap();
        assert!(mixed["present"][0]["specialist_on"].is_null() && mixed["each_line_its_own_way"] == false);
        // A lineage that names other creatures than the checkpoint is refused.
        assert!(lines(&kinds, &l, &back[1..], 3, None).is_err());
    }

    /// In a real ecological run the lines are the persistent creatures of
    /// `em openness` at the same window, from the full lineage and from
    /// the compact one, and every creature is in one line or is a newcomer.
    #[test]
    fn lines_are_the_persistent_creatures_of_openness() {
        let out = std::env::temp_dir().join(format!("em-niches-lines-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        for (name, log) in [("full", "lineage: true"), ("compact", "lineage: false, compact_lineage: true")] {
            let cfg = Config::from_yaml(&format!("name: niches-lines-{name}\nmode: ecological\nworld: {{ size: [32, 32], food_count: 128, regrow_ticks: 60 }}\npopulation: 96\nlifetime_ticks: 200\ngenerations: 12\nbrain: {{ architecture: recurrent, max_hidden: 4 }}\ngenome: {{ diet: true }}\nlog: {{ checkpoint_every: 4, replay_every: 0, {log} }}\n")).unwrap();
            let dir = runner::run_all(cfg, &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
            for (checkpoint, w) in [(None, 3u32), (None, 7), (Some(8), 2)] {
                let (v, text) = niches(&dir, &NichesOpt { seed: Some(0), generation: checkpoint, lives: 1, threads: 1, lines: Some(w) }).unwrap();
                let s = &v["seeds"][0];
                let li = &s["lines"];
                assert!(text.contains("epochs back") && li["window"] == w);
                // A line below a tenth of the creatures is counted and not listed.
                let listed: u64 = li["present"].as_array().unwrap().iter().map(|p| p["creatures"].as_u64().unwrap()).sum();
                let alive = s["creatures"].as_u64().unwrap();
                let orphans = (li["newcomer_share"].as_f64().unwrap() * alive as f64).round() as u64;
                assert!(listed + orphans <= alive && li["lines_present"].as_u64() <= li["lines"].as_u64());
                if checkpoint.is_none() {
                    let (o, _) = crate::openness::openness(&dir, &crate::openness::OpennessOpt { seed: Some(0), seeds: None, window: Some(w), relive: false, threads: 1, quiet: true }).unwrap();
                    let series = &o["seeds"][0]["series"];
                    assert_eq!(li["lines"].as_f64(), series["persistent"].as_array().unwrap().last().unwrap().as_f64(), "{name} window {w}");
                    // With nobody traced there is no effective number in either.
                    match (li["effective_number"].as_f64(), series["effective_number"].as_array().unwrap().last().unwrap().as_f64()) {
                        (Some(a), Some(b)) => assert!((a - b).abs() < 1e-4, "{name} window {w}"),
                        (a, b) => assert!(a.is_none() && b.is_none(), "{name} window {w}"),
                    }
                    let n = series["newcomer_share"].as_array().unwrap().last().unwrap().as_f64().unwrap();
                    assert!((li["newcomer_share"].as_f64().unwrap() - n).abs() < 1e-4);
                }
            }
            // A window as long as the run, and a run with generations, are refused.
            assert!(niches(&dir, &NichesOpt { seed: Some(0), generation: None, lives: 1, threads: 1, lines: Some(12) }).is_err());
        }
        let cfg = Config::from_yaml("name: niches-lines-gen\nworld: { size: [32, 32], food_count: 128 }\npopulation: 32\nlifetime_ticks: 100\ngenerations: 4\nbrain: { architecture: reflex }\nlog: { checkpoint_every: 4, replay_every: 0 }\n").unwrap();
        let dir = runner::run_all(cfg, &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
        assert!(niches(&dir, &NichesOpt { seed: Some(0), generation: None, lives: 1, threads: 1, lines: Some(2) }).is_err());
        let _ = std::fs::remove_dir_all(&out);
    }

    /// Reflex brains evolved where one cue is always good live on that cue
    /// and not on the other. The test repeats, and an ecological run is
    /// tested on exactly the creatures its log counted.
    #[test]
    fn evolved_foragers_live_on_their_own_cue() {
        let out = std::env::temp_dir().join(format!("em-niches-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let cfg = Config::from_yaml("name: niches-test\nworld: { size: [32, 32], food_count: 128, fixity: 1.0 }\npopulation: 96\nlifetime_ticks: 300\ngenerations: 30\nbrain: { architecture: reflex }\nlog: { checkpoint_every: 30, replay_every: 0 }\n").unwrap();
        let dir = runner::run_all(cfg, &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
        let o = NichesOpt { seed: None, generation: None, lives: 2, threads: 2, lines: None };
        let (v, text) = niches(&dir, &o).unwrap();
        assert_eq!(v, niches(&dir, &o).unwrap().0);
        assert!(text.contains("niches-test"));
        let s = &v["seeds"][0];
        assert_eq!((s["generation"].as_u64(), s["creatures"].as_u64()), (Some(30), Some(96)));
        let good = s["good_type_then"].as_u64().unwrap() as usize;
        let e = s["mean_end_energy"].as_array().unwrap();
        assert!(e[good].as_f64().unwrap() > e[1 - good].as_f64().unwrap() + 5.0, "{e:?}");
        let share = |k: &str| s["kinds"].as_array().unwrap().iter().find(|x| x["lives_on"] == k).map_or(0.0, |x| x["share"].as_f64().unwrap());
        assert!(share(&good.to_string()) > 0.5 && share(&(1 - good).to_string()) < 0.1, "{}", s["kinds"]);
        let total: f64 = s["kinds"].as_array().unwrap().iter().map(|x| x["share"].as_f64().unwrap()).sum();
        assert!((total - 1.0).abs() < 1e-4);

        let eco = Config::from_yaml("name: niches-eco\nmode: ecological\nworld: { size: [32, 32], food_count: 128, regrow_ticks: 60 }\npopulation: 96\nlifetime_ticks: 200\ngenerations: 8\nbrain: { architecture: recurrent, max_hidden: 4 }\nlog: { checkpoint_every: 4, replay_every: 0 }\n").unwrap();
        let dir = runner::run_all(eco, &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
        let (v, _) = niches(&dir, &NichesOpt { seed: Some(0), generation: Some(4), lives: 1, threads: 1, lines: None }).unwrap();
        // The checkpoint of epoch 4 holds the creatures alive when epoch 3 ended.
        let logged = store::read_cols(&runner::seed_dir(&dir, 0).join("generations.parquet"), &["population"]).unwrap();
        assert_eq!(v["seeds"][0]["creatures"].as_f64(), Some(logged[0][3]));
        assert_eq!(v["seeds"][0]["generation"], 4);
        assert!(v["seeds"][0]["by_region"].is_null() && v["regions"] == 1);

        // Two food regions. The test worlds have one region each, and the
        // creatures are also sorted by the half of the world they were in.
        let two = Config::from_yaml("name: niches-regions\nmode: ecological\nworld: { size: [32, 32], food_count: 128, regrow_ticks: 60, regions: 2 }\npopulation: 96\nlifetime_ticks: 200\ngenerations: 8\nbrain: { architecture: recurrent, max_hidden: 4 }\nlog: { checkpoint_every: 4, replay_every: 0 }\n").unwrap();
        let dir = runner::run_all(two, &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
        let (v, text) = niches(&dir, &NichesOpt { seed: Some(0), generation: None, lives: 1, threads: 1, lines: None }).unwrap();
        let s = &v["seeds"][0];
        let good = s["good_type_then"].as_u64().unwrap();
        assert_eq!(s["good_type_by_region"], json!([good, 1 - good]));
        let regions = s["by_region"]["regions"].as_array().unwrap();
        assert_eq!(regions.len(), 2);
        assert_eq!(regions.iter().map(|r| r["creatures"].as_u64().unwrap()).sum::<u64>(), s["creatures"].as_u64().unwrap());
        assert_eq!((regions[0]["good_type"].as_u64(), regions[1]["good_type"].as_u64()), (Some(good), Some(1 - good)));
        assert!(s["by_region"]["specialists_where_their_cue_pays"].as_u64().unwrap() <= s["by_region"]["specialists"].as_u64().unwrap());
        assert_eq!(s["by_region"]["share_by_chance"], 0.5);
        assert!(text.contains("region 0 where cue") && v["regions"] == 2);

        // A heritable diet. The reply gives the spread of diets, and a test
        // world is one where a single food type grows.
        let diet = Config::from_yaml("name: niches-diet\nmode: ecological\nworld: { size: [32, 32], food_count: 128, regrow_ticks: 60, bad_bite_energy: 1.0 }\npopulation: 96\nlifetime_ticks: 200\ngenerations: 8\nbrain: { architecture: recurrent, max_hidden: 4 }\ngenome: { diet: true }\nlog: { checkpoint_every: 4, replay_every: 0 }\n").unwrap();
        let dir = runner::run_all(diet, &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
        let (v, text) = niches(&dir, &NichesOpt { seed: Some(0), generation: None, lives: 1, threads: 1, lines: None }).unwrap();
        let (s, d) = (&v["seeds"][0], &v["seeds"][0]["diets"]);
        assert!(v["diet"] == true && text.contains("diets, as the share of type 0"));
        assert_eq!(d["histogram"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).sum::<u64>(), s["creatures"].as_u64().unwrap());
        let parts: f64 = ["specialists_on_0", "specialists_on_1", "between"].iter().map(|k| d[*k].as_f64().unwrap()).sum();
        assert!((parts - 1.0).abs() < 1e-4 && d["min"].as_f64() <= d["mean"].as_f64() && d["mean"].as_f64() <= d["max"].as_f64());
        assert_eq!(s["diet_by_kind"].as_array().unwrap().iter().map(|x| x["creatures"].as_u64().unwrap()).sum::<u64>(), s["creatures"].as_u64().unwrap());
        // A diet in a world that has a good food too, with two regions. A
        // test world grows one food type and that type is its good food, so
        // the question is still which food a creature can live on alone.
        let both = Config::from_yaml("name: niches-diet-world\nmode: ecological\nworld: { size: [32, 32], food_count: 128, regrow_ticks: 60, bad_bite_energy: 1.0, regions: 2, good_with_diet: true }\npopulation: 96\nlifetime_ticks: 200\ngenerations: 8\nbrain: { architecture: recurrent, max_hidden: 4 }\ngenome: { diet: true }\nlog: { checkpoint_every: 4, replay_every: 0 }\n").unwrap();
        let both_dir = runner::run_all(both, &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
        let (w, _) = niches(&both_dir, &NichesOpt { seed: Some(0), generation: None, lives: 1, threads: 1, lines: None }).unwrap();
        assert!(w["diet"] == true && w["regions"] == 2);
        assert!(w["seeds"][0]["diets"]["histogram"].is_array() && w["seeds"][0]["by_region"]["regions"].as_array().unwrap().len() == 2);
        // The diet is logged through time as well.
        let logged = store::read_cols(&runner::seed_dir(&dir, 0).join("generations.parquet"), &["diet_mean", "diet_spread"]).unwrap();
        assert!(logged[0].len() == 8 && logged[1].iter().all(|x| *x >= 0.0));
        let _ = std::fs::remove_dir_all(&out);
    }
}
