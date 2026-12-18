//! `em converge`: how alike are the replays of one world?
//!
//! The seeds of a run are replays of evolution in the same world from
//! different random starts. This command measures every final population
//! three ways and then compares the populations of a cell with each other:
//!
//! - what it does, from the home test,
//! - which parts of its brain it needs, from the same lives with each part
//!   switched off, and from the learning probe under the same lesions,
//! - how it is wired at birth, as the product of the born weights along
//!   every path from the senses to the actions.
//!
//! A product of weights along a path does not change when hidden units are
//! reordered or their signs are flipped, so two populations can be compared
//! without matching their units. The world itself has two symmetries, a
//! swap of the cues and a swap of left and right, and the distance between
//! two populations is the smallest over those.
//!
//! Measuring is the slow part. The reply holds every population's numbers,
//! and `--from FILE` reads a saved reply and compares again without
//! measuring, for example on a part of a sweep chosen with `--only`.

use crate::learners::{self, HomeOpt, Lead, CUE_SHARE, CUE_SHARE_STRICT, EATS_NET};
use em_engine::body::{ObsLayout, ACT};
use em_engine::brain::{Layout, Lesion};
use em_engine::{runner, Run};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// A lesion is in the eating signature when it leaves less than this share
/// of the intact net bites.
pub const EATING_SHARE: f64 = 0.5;

pub struct ConvergeOpt {
    /// The checkpoint to measure, by generation. None is the latest.
    pub generation: Option<u32>,
    pub threads: usize,
    pub quiet: bool,
    /// Keep only the cells whose setting has one of these values.
    pub only: Vec<(String, Vec<String>)>,
    /// Compare the populations of a saved reply instead of measuring.
    pub from: Option<PathBuf>,
    /// Shuffles of the seed labels behind each p value.
    pub shuffles: usize,
    /// Leave the wiring maps of each population out of the reply. Such a
    /// reply is small, and cannot be compared again with `from`.
    pub summary: bool,
    /// Another saved reply. Each population is laid beside the population
    /// of the same cell and seed in it, which is the same line of descent
    /// at another generation when that reply came from another checkpoint.
    pub against: Option<PathBuf>,
    /// The verdict on choosing by cue that every comparison is made by.
    /// The stricter one unless the old one is asked for.
    pub lead: Lead,
    /// Keep each run's predators in the home lives and the probe arenas.
    pub predators: bool,
}

impl Default for ConvergeOpt {
    fn default() -> Self {
        ConvergeOpt { generation: None, threads: 0, quiet: true, only: Vec::new(), from: None, shuffles: 5000, summary: false, lead: Lead::Strict, predators: false, against: None }
    }
}

/// "world.fixity=0.75|0.5;brain.architecture=insect"
pub fn parse_only(s: &str) -> Result<Vec<(String, Vec<String>)>, String> {
    s.split(';')
        .filter(|c| !c.trim().is_empty())
        .map(|c| {
            let (k, v) = c.split_once('=').ok_or(format!("--only: '{c}' is not SETTING=VALUE. Write for example world.fixity=0.75|0.5"))?;
            Ok((k.trim().to_string(), v.split('|').map(|x| x.trim().to_string()).collect()))
        })
        .collect()
}

fn tidy(x: f64) -> f64 {
    let y = (x * 1e6).round() / 1e6;
    if y == 0.0 { 0.0 } else { y }
}

fn num(x: f64) -> Value {
    if x.is_finite() { json!(tidy(x)) } else { Value::Null }
}

// ---- born wiring ----

/// The chains of matrices that lead from the senses to the actions, and
/// the matrices that lie on none.
struct Chains {
    names: Vec<String>,
    chains: Vec<Vec<usize>>,
    dead: Vec<usize>,
}

fn chains(l: &Layout) -> Chains {
    fn walk(l: &Layout, at: usize, last: usize, used: &mut [bool], looped: bool, chain: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if at == last {
            out.push(chain.clone());
            return;
        }
        for (mi, m) in l.matrices.iter().enumerate().filter(|(_, m)| m.src == at) {
            if m.dst == at {
                // A group's weights onto itself, once.
                if !looped {
                    chain.push(mi);
                    walk(l, at, last, used, true, chain, out);
                    chain.pop();
                }
            } else if !used[m.dst] {
                used[m.dst] = true;
                chain.push(mi);
                walk(l, m.dst, last, used, false, chain, out);
                chain.pop();
                used[m.dst] = false;
            }
        }
    }
    let last = l.groups.len() - 1;
    let mut used = vec![false; l.groups.len()];
    used[0] = true;
    let mut found = Vec::new();
    walk(l, 0, last, &mut used, false, &mut Vec::new(), &mut found);
    let names = found.iter().map(|c| std::iter::once(l.groups[0].name).chain(c.iter().map(|&mi| l.groups[l.matrices[mi].dst].name)).collect::<Vec<_>>().join(">")).collect();
    let dead = (0..l.matrices.len()).filter(|mi| !found.iter().any(|c| c.contains(mi))).collect();
    Chains { names, chains: found, dead }
}

/// The born wiring of some brains: for each path the mean product of its
/// matrices, one row for each action and one column for each sense, and
/// for each matrix on no path its mean Gram matrix over the senses.
#[derive(Clone, Debug, PartialEq)]
struct Wiring {
    /// ("total", map) first, then one for each path.
    maps: Vec<(String, Vec<f64>)>,
    /// (matrix name, first sense it reads, values).
    grams: Vec<(String, usize, Vec<f64>)>,
}

fn wiring(l: &Layout, states: &[f32], count: usize) -> Wiring {
    let c = chains(l);
    let obs = l.obs;
    let mut maps = vec![vec![0.0f64; ACT * obs]; c.chains.len()];
    let dead: Vec<usize> = c.dead.iter().copied().filter(|&mi| l.matrices[mi].src == 0).collect();
    let mut grams: Vec<Vec<f64>> = dead.iter().map(|&mi| vec![0.0; l.matrices[mi].cols * l.matrices[mi].cols]).collect();
    let (mut cur, mut next): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    for st in states.chunks_exact(l.state_len).take(count) {
        let w = |mi: usize, r: usize, col: usize| {
            let m = &l.matrices[mi];
            st[m.offset + col * m.rows + r] as f64
        };
        for (chain, map) in c.chains.iter().zip(&mut maps) {
            // Rows of `cur` are the units of the group reached so far.
            let m0 = &l.matrices[chain[0]];
            cur.clear();
            cur.resize(m0.rows * obs, 0.0);
            for r in 0..m0.rows {
                for col in 0..m0.cols {
                    cur[r * obs + m0.src_start + col] = w(chain[0], r, col);
                }
            }
            for &mi in &chain[1..] {
                let m = &l.matrices[mi];
                next.clear();
                next.resize(m.rows * obs, 0.0);
                for r in 0..m.rows {
                    for col in 0..m.cols {
                        let x = w(mi, r, col);
                        if x != 0.0 {
                            let from = &cur[(m.src_start + col) * obs..(m.src_start + col + 1) * obs];
                            next[r * obs..(r + 1) * obs].iter_mut().zip(from).for_each(|(a, b)| *a += x * b);
                        }
                    }
                }
                std::mem::swap(&mut cur, &mut next);
            }
            map.iter_mut().zip(&cur).for_each(|(a, b)| *a += b);
        }
        for (&mi, g) in dead.iter().zip(&mut grams) {
            let m = &l.matrices[mi];
            for a in 0..m.cols {
                for b in 0..m.cols {
                    g[a * m.cols + b] += (0..m.rows).map(|r| w(mi, r, a) * w(mi, r, b)).sum::<f64>();
                }
            }
        }
    }
    let n = count.max(1) as f64;
    maps.iter_mut().chain(&mut grams).for_each(|m| m.iter_mut().for_each(|x| *x /= n));
    let mut total = vec![0.0f64; ACT * obs];
    for m in &maps {
        total.iter_mut().zip(m).for_each(|(a, b)| *a += b);
    }
    let mut named = vec![("total".to_string(), total)];
    named.extend(c.names.into_iter().zip(maps));
    Wiring { maps: named, grams: dead.iter().zip(grams).map(|(&mi, g)| (l.matrices[mi].name.to_string(), l.matrices[mi].src_start, g)).collect() }
}

fn wiring_json(w: &Wiring) -> Value {
    let list = |v: &[f64]| Value::Array(v.iter().map(|&x| num(x)).collect());
    json!({
        "maps": w.maps.iter().map(|(n, m)| (n.clone(), list(m))).collect::<Map<String, Value>>(),
        "gram": w.grams.iter().map(|(n, s, g)| (n.clone(), json!({ "first_sense": s, "values": list(g) }))).collect::<Map<String, Value>>(),
    })
}

fn wiring_from(v: &Value) -> Wiring {
    let list = |x: &Value| x.as_array().map(|a| a.iter().map(|y| y.as_f64().unwrap_or(0.0)).collect::<Vec<f64>>()).unwrap_or_default();
    let mut maps: Vec<(String, Vec<f64>)> = v["maps"].as_object().map(|m| m.iter().map(|(k, x)| (k.clone(), list(x))).collect()).unwrap_or_default();
    // "total" first: it is the map the two populations are laid on each other by.
    maps.sort_by_key(|(k, _)| (k != "total", k.clone()));
    let grams = v["gram"].as_object().map(|m| m.iter().map(|(k, x)| (k.clone(), x["first_sense"].as_u64().unwrap_or(0) as usize, list(&x["values"]))).collect()).unwrap_or_default();
    Wiring { maps, grams }
}

// ---- the symmetries of the world ----

/// Where the senses sit, as far as the symmetries need to know.
#[derive(Clone, Debug, PartialEq)]
struct Senses {
    len: usize,
    rays: usize,
    types: usize,
    smell: usize,
    others: Option<usize>,
    predators: Option<usize>,
}

impl Senses {
    fn of(o: &ObsLayout) -> Senses {
        Senses { len: o.len, rays: o.rays, types: o.types, smell: o.smell, others: o.others, predators: o.predators }
    }
    fn json(&self) -> Value {
        json!({ "len": self.len, "rays": self.rays, "types": self.types, "smell": self.smell, "others": self.others, "predators": self.predators })
    }
    fn from(v: &Value) -> Senses {
        let u = |k: &str| v[k].as_u64().unwrap_or(0) as usize;
        Senses { len: u("len"), rays: u("rays"), types: u("types"), smell: u("smell"), others: v["others"].as_u64().map(|x| x as usize), predators: v["predators"].as_u64().map(|x| x as usize) }
    }
}

/// One way of laying a brain on the world: where each sense goes, and
/// whether turning changes sign.
struct Sym {
    col: Vec<usize>,
    mirror: bool,
}

/// Every reordering of the cues, each with and without a swap of left and
/// right. The first is the identity.
fn symmetries(s: &Senses) -> Vec<Sym> {
    let mut perms: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in 0..s.types {
        perms = perms.into_iter().flat_map(|p| (0..s.types).filter(|t| !p.contains(t)).map(|t| p.iter().copied().chain([t]).collect::<Vec<_>>()).collect::<Vec<_>>()).collect();
    }
    let mut out = Vec::new();
    for mirror in [false, true] {
        for p in &perms {
            let ray = |r: usize| if mirror { s.rays - 1 - r } else { r };
            let mut col: Vec<usize> = (0..s.len).collect();
            for j in 0..s.smell {
                col[j] = ray(j / s.types) * s.types + p[j % s.types];
            }
            if mirror {
                col.swap(s.smell, s.smell + 1);
            }
            for start in [s.others, s.predators].into_iter().flatten() {
                for r in 0..s.rays {
                    col[start + r] = start + ray(r);
                }
            }
            out.push(Sym { col, mirror });
        }
    }
    out
}

/// Turn is the first action. A brain seen in a mirror turns the other way.
fn lay(map: &[f64], obs: usize, s: &Sym, out: &mut Vec<f64>) {
    out.clear();
    out.resize(map.len(), 0.0);
    for k in 0..map.len() / obs {
        let sign = if s.mirror && k == 0 { -1.0 } else { 1.0 };
        for j in 0..obs {
            out[k * obs + s.col[j]] = sign * map[k * obs + j];
        }
    }
}

fn lay_gram(g: &[f64], first: usize, s: &Sym, out: &mut Vec<f64>) {
    let n = (g.len() as f64).sqrt().round() as usize;
    out.clear();
    out.extend_from_slice(g);
    // Only if the senses this matrix reads are moved among themselves.
    if n == 0 || !(first..first + n).all(|j| (first..first + n).contains(&s.col[j])) {
        return;
    }
    for a in 0..n {
        for b in 0..n {
            out[(s.col[first + a] - first) * n + s.col[first + b] - first] = g[a * n + b];
        }
    }
}

/// The norm of the difference over the root mean square of the two norms:
/// 0 for the same, about 1.41 for unrelated, 2 for opposite.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::NAN;
    }
    let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let n: f64 = (a.iter().map(|x| x * x).sum::<f64>() + b.iter().map(|x| x * x).sum::<f64>()) / 2.0;
    if n == 0.0 { 0.0 } else { (d / n).sqrt() }
}

/// Wiring distances between two populations: ("total", d) and one for
/// each path and Gram matrix both have. The second is laid on the first
/// in the way that brings their total maps closest.
fn wiring_distance(a: &Wiring, b: &Wiring, obs: usize, syms: &[Sym]) -> Vec<(String, f64)> {
    let (Some(ta), Some(tb)) = (a.maps.first(), b.maps.first()) else { return Vec::new() };
    let mut buf = Vec::new();
    let mut best = (f64::INFINITY, 0);
    for (k, s) in syms.iter().enumerate() {
        lay(&tb.1, obs, s, &mut buf);
        let d = relative(&ta.1, &buf);
        if d < best.0 {
            best = (d, k);
        }
    }
    let s = &syms[best.1];
    let mut out = Vec::new();
    for (name, ma) in &a.maps {
        if let Some((_, mb)) = b.maps.iter().find(|(n, m)| n == name && m.len() == ma.len()) {
            lay(mb, obs, s, &mut buf);
            out.push((name.clone(), relative(ma, &buf)));
        }
    }
    for (name, fa, ga) in &a.grams {
        if let Some((_, _, gb)) = b.grams.iter().find(|(n, f, g)| n == name && f == fa && g.len() == ga.len()) {
            lay_gram(gb, *fa, s, &mut buf);
            out.push((format!("gram {name}"), relative(ga, &buf)));
        }
    }
    out
}

// ---- measuring one population ----

fn label(lesion: &str) -> &str {
    lesion.trim_end_matches(" silenced").trim_end_matches(" off")
}

fn signature(parts: &[String]) -> String {
    if parts.is_empty() { "none".to_string() } else { parts.iter().map(|p| label(p)).collect::<Vec<_>>().join(" + ") }
}

/// Everything `em converge` knows about one population, as JSON.
fn measure(dir: &Path, seed: u32, generation: Option<u32>, predators: bool) -> Result<Value, String> {
    let (home, _) = learners::home(dir, seed, &HomeOpt { generation, parts: true, predators, ..Default::default() })?;
    let lives = home["lives"].as_array().cloned().unwrap_or_default();
    let mut names: Vec<String> = Vec::new();
    for l in &lives {
        let n = l["lesion"].as_str().unwrap_or("").to_string();
        if !names.contains(&n) {
            names.push(n);
        }
    }
    // The chooser rule and the net bites, for the lives of one lesion.
    let of = |name: &str| {
        let ls: Vec<&Value> = lives.iter().filter(|l| l["lesion"] == name).collect();
        let net = |l: &Value| l["good_bites"].as_f64().unwrap_or(0.0) - l["bad_bites"].as_f64().unwrap_or(0.0);
        let share = ls.iter().map(|l| l["approach_good_share_second_half"].as_f64().unwrap_or(0.0)).fold(f64::INFINITY, f64::min);
        let mean = ls.iter().map(|l| net(l)).sum::<f64>() / ls.len().max(1) as f64;
        let worst = ls.iter().map(|l| net(l)).fold(f64::INFINITY, f64::min);
        (share, mean, worst)
    };
    let (share, mean_net, worst_net) = of("intact");
    let chooser = share > CUE_SHARE;
    let eats = mean_net > EATS_NET;
    let lesions: Vec<(String, f64, f64)> = names.iter().filter(|n| *n != "intact").map(|n| (n.clone(), of(n).0, of(n).1)).collect();
    let choosing: Vec<String> = lesions.iter().filter(|l| l.1 <= CUE_SHARE).map(|l| l.0.clone()).collect();
    let eating: Vec<String> = lesions.iter().filter(|l| l.2 < EATING_SHARE * mean_net).map(|l| l.0.clone()).collect();

    let (cfg, mut run, checkpoint) = learners::restore(dir, seed, None, generation)?;
    let l = run.brain.layout().clone();
    let kept = if predators { Some(learners::keep_predators(&cfg, &mut run, &checkpoint, seed)?) } else { None };
    // The learning probe, intact and under the same lesions.
    let mut list = vec![("intact".to_string(), Lesion::None)];
    if !l.rates.is_empty() {
        list.push(("plasticity off".to_string(), Lesion::Plasticity));
    }
    for g in 1..l.groups.len() - 1 {
        list.push((format!("{} silenced", l.groups[g].name), Lesion::Group(g)));
    }
    let mut p = match &kept {
        Some(k) => em_engine::probe::Learning::with_predators(&cfg, run.brain.as_ref(), run.n, 2, k.at_home, &k.genomes)?,
        None => learners::probe_for(&cfg, &run, 2)?,
    };
    let mut probe: Vec<(String, f64)> = Vec::new();
    for (name, lesion) in list {
        p.set_lesion(lesion);
        p.run(run.brain.as_ref(), &run.genomes, run.gen_key().derive(em_engine::key::tag::PROBE), cfg.bad_bite_at(run.gen));
        probe.push((name, p.score().index_mean));
    }
    let learner = probe[0].1 > runner::LEARNER_INDEX;
    let probe_sig: Vec<String> = probe[1..].iter().filter(|x| x.1 <= runner::LEARNER_INDEX).map(|x| x.0.clone()).collect();

    // The wiring at birth, and that of one creature of generation 0 of the
    // same seed, which stands for a brain no selection has touched.
    run.begin_generation();
    let born = wiring(&l, &run.states, run.n);
    let mut zero = Run::new(cfg.clone(), seed);
    zero.begin_generation();
    let unselected = wiring(&l, &zero.states, 1);

    let solution = if chooser { format!("chooses by {}", signature(&choosing)) } else if eats { format!("eats by {}", signature(&eating)) } else { "neither".to_string() };
    // The same by the stricter chooser rule. The fields without a suffix
    // keep the old rule, as every saved reply has them.
    let chooser_strict = share > CUE_SHARE_STRICT;
    let choosing_strict: Vec<String> = lesions.iter().filter(|l| l.1 <= CUE_SHARE_STRICT).map(|l| l.0.clone()).collect();
    let solution_strict = if chooser_strict { format!("chooses by {}", signature(&choosing_strict)) } else if eats { format!("eats by {}", signature(&eating)) } else { "neither".to_string() };
    let mut v = json!({
        "seed": seed, "generation": run.gen, "architecture": l.name, "creatures": run.n,
        "behaviour": { "worst_approach_share": num(share), "mean_net_bites": num(mean_net), "worst_net_bites": num(worst_net), "chooser": chooser, "chooser_strict": chooser_strict, "eats": eats },
        "lesions": lesions.iter().map(|x| json!({ "lesion": x.0, "worst_approach_share": num(x.1), "mean_net_bites": num(x.2), "chooser": x.1 > CUE_SHARE, "chooser_strict": x.1 > CUE_SHARE_STRICT })).collect::<Vec<_>>(),
        "choosing_signature": if chooser { json!(signature(&choosing)) } else { Value::Null },
        "choosing_parts": if chooser { json!(choosing) } else { Value::Null },
        "eating_signature": if eats { json!(signature(&eating)) } else { Value::Null },
        "eating_parts": if eats { json!(eating) } else { Value::Null },
        "probe": {
            "intact": num(probe[0].1), "learner": learner,
            "lesions": probe[1..].iter().map(|x| json!({ "lesion": x.0, "index": num(x.1) })).collect::<Vec<_>>(),
            "signature": if learner { json!(signature(&probe_sig)) } else { Value::Null },
            "parts": if learner { json!(probe_sig) } else { Value::Null },
        },
        "solution": solution,
        "senses": Senses::of(&run.world.body.layout).json(),
        "wiring": wiring_json(&born),
        "wiring_generation0": wiring_json(&unselected),
    });
    v["choosing_signature_strict"] = if chooser_strict { json!(signature(&choosing_strict)) } else { Value::Null };
    v["choosing_parts_strict"] = if chooser_strict { json!(choosing_strict) } else { Value::Null };
    v["solution_strict"] = json!(solution_strict);
    Ok(v)
}

// ---- comparing populations ----

/// A population as the lead verdict sees it: a copy whose `chooser`,
/// `choosing_signature`, `choosing_parts` and `solution` are those of the
/// lead rule, with both rules' verdicts kept beside as `chooser_old` and
/// `chooser_strict`. Everything that compares populations works on these
/// copies. A reply saved before the stricter rule existed has no strict
/// fields, so they are worked out from the shares it holds.
fn led(v: &Value, lead: Lead) -> Value {
    let mut w = v.clone();
    let share = v["behaviour"]["worst_approach_share"].as_f64().unwrap_or(0.0);
    let old = v["behaviour"]["chooser"] == true;
    let strict = v["behaviour"]["chooser_strict"].as_bool().unwrap_or(share > CUE_SHARE_STRICT);
    w["behaviour"]["chooser_old"] = json!(old);
    w["behaviour"]["chooser_strict"] = json!(strict);
    if lead == Lead::Strict {
        let parts: Vec<String> = match v["choosing_parts_strict"].as_array() {
            Some(p) => p.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
            None => v["lesions"].as_array().into_iter().flatten().filter(|l| l["worst_approach_share"].as_f64().unwrap_or(0.0) <= CUE_SHARE_STRICT).filter_map(|l| l["lesion"].as_str().map(String::from)).collect(),
        };
        let solution = match v["solution_strict"].as_str() {
            Some(s) => s.to_string(),
            None if strict => format!("chooses by {}", signature(&parts)),
            None if v["behaviour"]["eats"] == true => format!("eats by {}", v["eating_signature"].as_str().unwrap_or("none")),
            None => "neither".to_string(),
        };
        w["behaviour"]["chooser"] = json!(strict);
        w["choosing_signature"] = if strict { json!(signature(&parts)) } else { Value::Null };
        w["choosing_parts"] = if strict { json!(parts) } else { Value::Null };
        w["solution"] = json!(solution);
    }
    w
}

struct Pop<'a> {
    v: &'a Value,
    cell: usize,
    share: f64,
    chooser: bool,
    senses: Senses,
    born: Wiring,
    unselected: Wiring,
}

/// Sums over a set of pairs: the behaviour distance, and for each map the
/// wiring distance now and at generation 0.
#[derive(Default, Clone)]
struct Acc {
    pairs: u64,
    behaviour: f64,
    wiring: BTreeMap<String, (f64, f64, u64)>,
}

impl Acc {
    fn add(&mut self, behaviour: f64, now: &[(String, f64)], zero: &[(String, f64)]) {
        self.pairs += 1;
        self.behaviour += behaviour;
        for (name, d) in now {
            if let Some((_, d0)) = zero.iter().find(|(n, _)| n == name) {
                if d.is_finite() && d0.is_finite() {
                    let e = self.wiring.entry(name.clone()).or_insert((0.0, 0.0, 0));
                    e.0 += d;
                    e.1 += d0;
                    e.2 += 1;
                }
            }
        }
    }
    fn merge(&mut self, o: &Acc) {
        self.pairs += o.pairs;
        self.behaviour += o.behaviour;
        for (k, v) in &o.wiring {
            let e = self.wiring.entry(k.clone()).or_insert((0.0, 0.0, 0));
            e.0 += v.0;
            e.1 += v.1;
            e.2 += v.2;
        }
    }
    fn json(&self) -> Value {
        let wiring: Map<String, Value> = self
            .wiring
            .iter()
            .map(|(k, &(d, d0, n))| {
                let (d, d0) = (d / n as f64, d0 / n as f64);
                (k.clone(), json!({ "distance": num(d), "distance_generation0": num(d0), "convergence_index": if d0 > 0.0 { num(1.0 - d / d0) } else { Value::Null } }))
            })
            .collect();
        json!({ "pairs": self.pairs, "behaviour_distance": if self.pairs == 0 { Value::Null } else { num(self.behaviour / self.pairs as f64) }, "wiring": wiring })
    }
    fn index(&self, name: &str) -> f64 {
        self.wiring.get(name).filter(|v| v.1 > 0.0).map_or(f64::NAN, |v| 1.0 - v.0 / v.1)
    }
}

/// How a set of labels is shared out: the count of each, how many differ,
/// the commonest and its share, and the share of pairs that agree.
fn table(labels: &[&str]) -> Value {
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    for l in labels {
        *counts.entry(l).or_insert(0) += 1;
    }
    let n = labels.len() as u64;
    let mut order: Vec<(&str, u64)> = counts.into_iter().collect();
    order.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let same: u64 = order.iter().map(|x| x.1 * (x.1 - 1) / 2).sum();
    let entropy: f64 = order.iter().map(|x| x.1 as f64 / n as f64).map(|p| -p * p.ln()).sum::<f64>().max(0.0);
    json!({
        "populations": n,
        "counts": order.iter().map(|x| json!({ "label": x.0, "populations": x.1 })).collect::<Vec<_>>(),
        "distinct": order.len(),
        "commonest": order.first().map(|x| x.0),
        "commonest_share": order.first().map(|x| num(x.1 as f64 / n as f64)),
        "pair_agreement": if n < 2 { Value::Null } else { num(same as f64 / (n * (n - 1) / 2) as f64) },
        "effective_number": if n == 0 { Value::Null } else { num(entropy.exp()) },
    })
}

/// A table of signatures, with the share of populations that have each
/// part in theirs.
fn signatures(pops: &[&Pop], sig: fn(&Value) -> &Value, parts: fn(&Value) -> &Value) -> Value {
    let have: Vec<&Value> = pops.iter().map(|p| p.v).filter(|v| sig(v).is_string()).collect();
    let labels: Vec<&str> = have.iter().map(|v| sig(v).as_str().unwrap_or("")).collect();
    let mut t = table(&labels);
    let mut with: BTreeMap<String, u64> = BTreeMap::new();
    for v in &have {
        for p in parts(v).as_array().into_iter().flatten() {
            *with.entry(label(p.as_str().unwrap_or("")).to_string()).or_insert(0) += 1;
        }
    }
    t["with_part"] = with.into_iter().map(|(k, c)| (k, json!({ "populations": c, "share": num(c as f64 / have.len().max(1) as f64) }))).collect::<Map<String, Value>>().into();
    t
}

struct CellOut {
    summary: Value,
    /// all pairs, chooser pairs, other pairs, mixed pairs.
    sets: [Acc; 4],
}

const SETS: [&str; 4] = ["all_pairs", "chooser_pairs", "other_pairs", "mixed_pairs"];

fn populations_block(pops: &[&Pop]) -> Value {
    fn chooser_sig(v: &Value) -> &Value {
        &v["choosing_signature"]
    }
    fn chooser_parts(v: &Value) -> &Value {
        &v["choosing_parts"]
    }
    fn eat_sig(v: &Value) -> &Value {
        &v["eating_signature"]
    }
    fn eat_parts(v: &Value) -> &Value {
        &v["eating_parts"]
    }
    fn probe_sig(v: &Value) -> &Value {
        &v["probe"]["signature"]
    }
    fn probe_parts(v: &Value) -> &Value {
        &v["probe"]["parts"]
    }
    let verdicts: Vec<&str> = pops.iter().map(|p| if p.chooser { "chooser" } else { "other" }).collect();
    let solutions: Vec<&str> = pops.iter().map(|p| p.v["solution"].as_str().unwrap_or("")).collect();
    json!({
        "populations": pops.len(),
        "choosers": pops.iter().filter(|p| p.chooser).count(),
        "choosers_strict": pops.iter().filter(|p| p.v["behaviour"]["chooser_strict"] == true).count(),
        "choosers_old": pops.iter().filter(|p| p.v["behaviour"]["chooser_old"] == true).count(),
        "eat": pops.iter().filter(|p| p.v["behaviour"]["eats"] == true).count(),
        "probe_learners": pops.iter().filter(|p| p.v["probe"]["learner"] == true).count(),
        "verdict": table(&verdicts),
        "choosing_signatures": signatures(pops, chooser_sig, chooser_parts),
        "eating_signatures": signatures(pops, eat_sig, eat_parts),
        "probe_signatures": signatures(pops, probe_sig, probe_parts),
        "solutions": table(&solutions),
    })
}

/// Spearman correlation of two symmetric tables over pairs, with a p value
/// from shuffles of the labels of the second.
fn mantel(a: &[Vec<f64>], b: &[Vec<f64>], shuffles: usize) -> Value {
    let n = a.len();
    let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).filter(|&(i, j)| a[i][j].is_finite() && b[i][j].is_finite()).collect();
    if pairs.len() < 3 {
        return Value::Null;
    }
    let ra = learners::ranks(&pairs.iter().map(|&(i, j)| a[i][j]).collect::<Vec<_>>());
    let rb = learners::ranks(&pairs.iter().map(|&(i, j)| b[i][j]).collect::<Vec<_>>());
    let rho = learners::pearson(&ra, &rb);
    if rho.is_nan() {
        return Value::Null;
    }
    // The ranks of b as a table, so a shuffle only moves them.
    let mut rank = vec![vec![0.0f64; n]; n];
    for (&(i, j), &r) in pairs.iter().zip(&rb) {
        rank[i][j] = r;
        rank[j][i] = r;
    }
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut perm: Vec<usize> = (0..n).collect();
    let mut shuffled = vec![0.0f64; pairs.len()];
    let mut hit = 0u64;
    for _ in 0..shuffles {
        for i in (1..n).rev() {
            perm.swap(i, (next() % (i as u64 + 1)) as usize);
        }
        for (x, &(i, j)) in shuffled.iter_mut().zip(&pairs) {
            *x = rank[perm[i]][perm[j]];
        }
        if learners::pearson(&ra, &shuffled).abs() >= rho.abs() - 1e-12 {
            hit += 1;
        }
    }
    json!({ "pairs": pairs.len(), "spearman_rho": num(rho), "p_two_sided": if shuffles == 0 { Value::Null } else { num((hit + 1) as f64 / (shuffles + 1) as f64) }, "shuffles": shuffles })
}

fn cell_out(pops: &[&Pop], shuffles: usize) -> CellOut {
    let n = pops.len();
    let mut sets: [Acc; 4] = Default::default();
    let mut behaviour = vec![vec![f64::NAN; n]; n];
    let mut total = vec![vec![f64::NAN; n]; n];
    let syms = pops.first().map(|p| symmetries(&p.senses)).unwrap_or_default();
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (pops[i], pops[j]);
            if a.senses != b.senses {
                continue;
            }
            let now = wiring_distance(&a.born, &b.born, a.senses.len, &syms);
            let zero = wiring_distance(&a.unselected, &b.unselected, a.senses.len, &syms);
            let bd = (a.share - b.share).abs();
            behaviour[i][j] = bd;
            behaviour[j][i] = bd;
            if let Some((_, d)) = now.first() {
                total[i][j] = *d;
                total[j][i] = *d;
            }
            sets[0].add(bd, &now, &zero);
            sets[match (a.chooser, b.chooser) {
                (true, true) => 1,
                (false, false) => 2,
                _ => 3,
            }]
            .add(bd, &now, &zero);
        }
    }
    let mut summary = populations_block(pops);
    for (name, acc) in SETS.iter().zip(&sets) {
        summary[*name] = acc.json();
    }
    summary["behaviour_against_wiring"] = mantel(&behaviour, &total, shuffles);
    CellOut { summary, sets }
}

fn matches(settings: &Value, only: &[(String, Vec<String>)]) -> bool {
    only.iter().all(|(k, vals)| {
        let Some(have) = settings[k].as_str() else { return false };
        vals.iter().any(|v| v == have || matches!((v.parse::<f64>(), have.parse::<f64>()), (Ok(a), Ok(b)) if a == b))
    })
}

fn definitions(lead: Lead) -> Value {
    json!({
        "population": "The creatures of one seed at one checkpoint, the latest unless --checkpoint names another.",
        "chooser": format!("A population that chooses by cue in the home test, which means that in each of its lives, one with each cue good, more than {} of its approaches in the second half of life go to good food. This reply compares populations by {}. Each cell also gives choosers_strict, by a share above {CUE_SHARE_STRICT}, and choosers_old, by a share above {CUE_SHARE}. In the list of populations the fields chooser, choosing_signature, choosing_parts and solution keep the old rule, as in every saved reply, and the same fields ending in _strict hold the stricter one.", lead.threshold(), lead.rule()),
        "worst_approach_share": "The smaller of those shares over the lives, which is the number the chooser rule looks at, and the behaviour distance of two populations is the absolute difference of theirs.",
        "lesions": "The same lives with one part switched off, which is plasticity where the brain has it and then each group of units inside the brain in turn.",
        "choosing_signature": "For a chooser, the lesions under which it no longer passes the chooser rule.",
        "eating_signature": format!("For a population whose mean net bites over its lives is above {EATS_NET}, the lesions that leave less than {EATING_SHARE} of that mean."),
        "probe_signature": format!("For a population whose learning-v2 index is above {}, the lesions under which the index is at or below it.", runner::LEARNER_INDEX),
        "solution": "The verdict with its signature, the choosing signature for a chooser and the eating signature for a population that eats, and the effective number of solutions is exp of the entropy of their shares among the populations of a cell.",
        "path": "A chain of weight matrices from the senses to the actions that passes through each group of units at most once, with a group's weights onto itself allowed once.",
        "wiring_map": "The product of the born weights along a path, with one row for each action and one column for each sense, averaged over the creatures of a population, which does not change when hidden units are reordered or their signs flipped and which ignores thresholds and squashing.",
        "total": "The sum of the wiring maps of all paths.",
        "gram": "For a matrix that reads the senses and lies on no path to the actions, its transpose times itself averaged over the creatures, which also does not depend on the order or sign of the units it ends in.",
        "wiring_distance": "The Frobenius norm of the difference of two maps divided by the root mean square of their norms, which is 0 for the same map, about 1.41 for unrelated maps and 2 for opposite ones, taken with the second population laid on the first by the reordering of the cues and the swap of left and right that brings their total maps closest.",
        "distance_generation0": "The same distance between one creature of generation 0 of each of the two seeds, rebuilt from the config and the seed, which stands for brains no selection has touched.",
        "convergence_index": "1 minus the mean wiring distance of a set of pairs over their mean distance at generation 0, so it is 1 for identical wiring, 0 for wiring no closer than random starts and below 0 for wiring further apart.",
        "pair_sets": "all_pairs are the pairs of populations of the same cell, chooser_pairs those of two choosers, other_pairs those of two populations that are not choosers and mixed_pairs those of one of each.",
        "behaviour_against_wiring": "The Spearman correlation over the pairs of a cell between the behaviour distance and the wiring distance of the total map, with a two-sided p value from shuffles of the seed labels.",
        "between_cells": "The same distances over pairs of populations from two different cells, grouped by which settings the two cells share.",
        "same_seed": "With --against, each population beside the population of the same cell and seed in the other reply, which is the same line of descent at another generation when the other reply was measured at another checkpoint. There is one pair for each seed. Its generation-0 distance is the mean over pairs of different seeds of the cell, so its convergence index says how much closer a line stays to itself than random starts are to each other.",
    })
}

/// `em converge`: measure, or read a saved reply, then compare.
pub fn converge(target: &Path, o: &ConvergeOpt) -> Result<(Value, String), String> {
    // The cells and their populations, either measured now or read back.
    let (source, cells, measured, generation): (String, Vec<Value>, Vec<Value>, Value) = if let Some(file) = &o.from {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?).map_err(|e| format!("{}: {e}", file.display()))?;
        let (Some(cells), Some(pops)) = (v["cells"].as_array(), v["populations"].as_array()) else { return Err(format!("{}: not a reply of em converge", file.display())) };
        if pops.iter().any(|p| p.get("wiring").is_none()) {
            return Err(format!("{}: this reply was saved with --summary, so it holds no wiring maps to compare again", file.display()));
        }
        let cells = cells.iter().map(|c| json!({ "cell": c["cell"], "settings": c["settings"], "run_dir": c["run_dir"] })).collect();
        (v["source"].as_str().unwrap_or("").to_string(), cells, pops.clone(), v["generation"].clone())
    } else {
        let mut groups: Vec<(Value, PathBuf, Vec<u32>)> = Vec::new();
        let source;
        if target.extension().is_some_and(|e| e == "json") {
            let sweep: em_engine::sweep::Sweep = serde_json::from_str(&std::fs::read_to_string(target).map_err(|e| format!("{}: {e}", target.display()))?).map_err(|e| format!("{}: {e}", target.display()))?;
            source = sweep.name.clone();
            for c in &sweep.cells {
                let dir = em_engine::sweep::cell_dir(target, &c.run_dir);
                let seeds = runner::load_run(&dir).map(|(_, m)| m.seeds).unwrap_or_else(|_| (0..sweep.seeds).collect());
                groups.push((json!({ "cell": c.index, "settings": c.settings, "run_dir": c.run_dir }), dir, seeds));
            }
        } else {
            let (cfg, m) = runner::load_run(target)?;
            if cfg.ecological() {
                return Err("em converge compares the seeds of runs with generations. An ecological run has no final population to give a fresh life".into());
            }
            source = m.name.clone();
            groups.push((json!({ "cell": 0, "settings": {}, "run_dir": target.display().to_string() }), target.to_path_buf(), m.seeds.clone()));
        }
        groups.retain(|g| matches(&g.0["settings"], &o.only));
        let jobs: Vec<(usize, u32)> = groups.iter().enumerate().flat_map(|(g, gr)| gr.2.iter().map(move |&s| (g, s))).collect();
        let done = std::sync::atomic::AtomicUsize::new(0);
        let rows = runner::parallel(jobs.len(), o.threads, |j| {
            let (g, seed) = jobs[j];
            let r = measure(&groups[g].1, seed, o.generation, o.predators).map(|mut v| {
                v["cell"] = groups[g].0["cell"].clone();
                v
            });
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if !o.quiet && (k % 10 == 0 || k == jobs.len()) {
                eprintln!("{k} of {} populations measured", jobs.len());
            }
            r.map_err(|e| format!("{} seed {seed}: {e}", groups[g].1.display()))
        });
        let mut pops = Vec::new();
        for r in rows {
            pops.push(r?);
        }
        (source, groups.into_iter().map(|g| g.0).collect(), pops, o.generation.map_or(json!("latest"), |g| json!(g)))
    };
    let cells: Vec<Value> = cells.into_iter().filter(|c| matches(&c["settings"], &o.only)).collect();
    if cells.is_empty() {
        return Err("no cell is left. Check --only against the settings of the sweep".into());
    }
    let cell_of = |v: &Value| v["cell"].as_u64().unwrap_or(0) as usize;
    let kept: Vec<&Value> = measured.iter().filter(|p| cells.iter().any(|c| cell_of(c) == cell_of(p))).collect();
    // Compared as the lead verdict sees them. The reply lists them as measured.
    let seen: Vec<Value> = kept.iter().map(|p| led(p, o.lead)).collect();
    let pops: Vec<Pop> = seen
        .iter()
        .map(|v| Pop {
            v,
            cell: cell_of(v),
            share: v["behaviour"]["worst_approach_share"].as_f64().unwrap_or(0.0),
            chooser: v["behaviour"]["chooser"] == true,
            senses: Senses::from(&v["senses"]),
            born: wiring_from(&v["wiring"]),
            unselected: wiring_from(&v["wiring_generation0"]),
        })
        .collect();

    // Inside each cell.
    let u = |v: &Value| v.as_u64().map(|x| x.to_string()).unwrap_or("-".into());
    let f = |x: f64| if x.is_finite() { format!("{x:+.2}") } else { "-".into() };
    let s = |v: &Value| v.as_str().unwrap_or("-").to_string();
    let share = |v: &Value| v.as_f64().map(|x| format!("{:.0}%", 100.0 * x)).unwrap_or("-".into());
    let set_text = |c: &Value| c["settings"].as_object().map(|m| m.iter().map(|(k, v)| format!("{}={}", k.rsplit('.').next().unwrap_or(k), v.as_str().unwrap_or(""))).collect::<Vec<_>>().join(" ")).unwrap_or_default();
    let mut text = format!("{source}: the seeds of a cell as replays of one world. Index = convergence index of the total wiring map, 1 same, 0 no closer than random starts.\n");
    text += &format!("{:>4}  {:<34} {:>4} {:>7} {:>9} {:>6} {:>6} {:>6} {:>6} {:>6}  {}\n", "cell", "settings", "pops", "choose", "solutions", "all", "choose", "other", "mixed", "rho", "commonest choosing signature, commonest eating signature");
    let line = |label: &str, set: &str, sum: &Value, sets: &[Acc; 4]| {
        format!(
            "{label:>4}  {set:<34} {:>4} {:>7} {:>9} {:>6} {:>6} {:>6} {:>6} {:>6}  {} ({}), {} ({})\n",
            u(&sum["populations"]), u(&sum["choosers"]), sum["solutions"]["effective_number"].as_f64().map(|x| format!("{x:.2}")).unwrap_or("-".into()),
            f(sets[0].index("total")), f(sets[1].index("total")), f(sets[2].index("total")), f(sets[3].index("total")),
            f(sum["behaviour_against_wiring"]["spearman_rho"].as_f64().unwrap_or(f64::NAN)),
            s(&sum["choosing_signatures"]["commonest"]), share(&sum["choosing_signatures"]["commonest_share"]), s(&sum["eating_signatures"]["commonest"]), share(&sum["eating_signatures"]["commonest_share"])
        )
    };
    let mut cell_rows = Vec::new();
    let mut pooled: [Acc; 4] = Default::default();
    let mut all_pairs: Vec<Acc> = Vec::new();
    for c in &cells {
        let mine: Vec<&Pop> = pops.iter().filter(|p| p.cell == cell_of(c)).collect();
        let out = cell_out(&mine, o.shuffles);
        all_pairs.push(out.sets[0].clone());
        text += &line(&cell_of(c).to_string(), &set_text(c), &out.summary, &out.sets);
        for (a, b) in pooled.iter_mut().zip(&out.sets) {
            a.merge(b);
        }
        let mut row = c.clone();
        if let (Some(a), Some(b)) = (row.as_object_mut(), out.summary.as_object()) {
            a.extend(b.clone());
        }
        cell_rows.push(row);
    }
    // Every population kept, with pairs still taken inside cells only.
    let everyone: Vec<&Pop> = pops.iter().collect();
    let mut pooled_summary = populations_block(&everyone);
    for (name, acc) in SETS.iter().zip(&pooled) {
        pooled_summary[*name] = acc.json();
    }
    if cells.len() > 1 {
        text += &line("all", "pairs inside cells only", &pooled_summary, &pooled);
    }

    // Between cells, grouped by the settings two cells share.
    let mut between = Vec::new();
    if cells.len() > 1 {
        let keys: Vec<String> = cells[0]["settings"].as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default();
        let pair_list: Vec<(usize, usize)> = (0..cells.len()).flat_map(|a| (a + 1..cells.len()).map(move |b| (a, b))).collect();
        let accs = runner::parallel(pair_list.len(), o.threads, |k| {
            let (a, b) = pair_list[k];
            let (pa, pb): (Vec<&Pop>, Vec<&Pop>) = (pops.iter().filter(|p| p.cell == cell_of(&cells[a])).collect(), pops.iter().filter(|p| p.cell == cell_of(&cells[b])).collect());
            let mut acc = Acc::default();
            let syms = pa.first().map(|p| symmetries(&p.senses)).unwrap_or_default();
            for x in &pa {
                for y in &pb {
                    if x.senses == y.senses {
                        acc.add((x.share - y.share).abs(), &wiring_distance(&x.born, &y.born, x.senses.len, &syms), &wiring_distance(&x.unselected, &y.unselected, x.senses.len, &syms));
                    }
                }
            }
            acc
        });
        let same = |a: usize, b: usize, k: &str| cells[a]["settings"][k] == cells[b]["settings"][k];
        let mut groups: Vec<(String, Box<dyn Fn(usize, usize) -> bool + '_>)> = vec![("any two cells".to_string(), Box::new(|_, _| true))];
        for k in &keys {
            let short = k.rsplit('.').next().unwrap_or(k).to_string();
            let (k1, k2) = (k.clone(), k.clone());
            let (keys1, keys2) = (keys.clone(), keys.clone());
            groups.push((format!("same {short}, another setting differs"), Box::new(move |a, b| same(a, b, &k1) && keys1.iter().any(|o| !same(a, b, o)))));
            groups.push((format!("only {short} differs"), Box::new(move |a, b| !same(a, b, &k2) && keys2.iter().filter(|o| **o != k2).all(|o| same(a, b, o)))));
        }
        text += &format!("\nBetween cells, total wiring map\n{:<44} {:>10} {:>9} {:>9} {:>7}\n", "which cells", "cell pairs", "distance", "at gen 0", "index");
        for (name, keep) in &groups {
            let mut acc = Acc::default();
            let mut n = 0;
            for (&(a, b), x) in pair_list.iter().zip(&accs) {
                if keep(a, b) {
                    acc.merge(x);
                    n += 1;
                }
            }
            if n == 0 {
                continue;
            }
            let mut row = acc.json();
            row["cells"] = json!(name);
            row["cell_pairs"] = json!(n);
            let t = acc.wiring.get("total").copied().unwrap_or((f64::NAN, f64::NAN, 1));
            text += &format!("{name:<44} {n:>10} {:>9.3} {:>9.3} {:>7}\n", t.0 / t.2 as f64, t.1 / t.2 as f64, f(acc.index("total")));
            between.push(row);
        }
    }
    // Each population beside the same seed in another reply.
    let mut same_seed = Value::Null;
    if let Some(file) = &o.against {
        let other: Value = serde_json::from_str(&std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?).map_err(|e| format!("{}: {e}", file.display()))?;
        let Some(theirs) = other["populations"].as_array() else { return Err(format!("{}: not a reply of em converge", file.display())) };
        if theirs.iter().any(|p| p.get("wiring").is_none()) {
            return Err(format!("{}: this reply was saved with --summary, so it holds no wiring maps to compare", file.display()));
        }
        text += &format!("\nThe same seed in {} (generation {}), total wiring map\n{:>4}  {:<34} {:>5} {:>12} {:>9} {:>9} {:>7}\n", file.display(), other["generation"], "cell", "settings", "seeds", "same verdict", "distance", "at gen 0", "index");
        let mut rows = Vec::new();
        let mut whole = Acc::default();
        let (mut whole_same, mut whole_n) = (0u64, 0u64);
        for (c, pairs) in cells.iter().zip(&all_pairs) {
            // The yardstick: random starts of different seeds of this cell.
            let zero: Vec<(String, f64)> = pairs.wiring.iter().filter(|(_, v)| v.2 > 0).map(|(k, v)| (k.clone(), v.1 / v.2 as f64)).collect();
            let mut acc = Acc::default();
            let mut same = 0u64;
            for p in pops.iter().filter(|p| p.cell == cell_of(c)) {
                let Some(q) = theirs.iter().find(|q| cell_of(q) == p.cell && q["seed"] == p.v["seed"]) else { continue };
                let senses = Senses::from(&q["senses"]);
                if senses != p.senses {
                    continue;
                }
                let now = wiring_distance(&p.born, &wiring_from(&q["wiring"]), p.senses.len, &symmetries(&p.senses));
                acc.add((p.share - q["behaviour"]["worst_approach_share"].as_f64().unwrap_or(0.0)).abs(), &now, &zero);
                same += (p.chooser == (led(q, o.lead)["behaviour"]["chooser"] == true)) as u64;
            }
            let mut row = acc.json();
            row["cell"] = c["cell"].clone();
            row["settings"] = c["settings"].clone();
            row["seeds"] = json!(acc.pairs);
            row["same_verdict"] = json!(same);
            if let Some(m) = row.as_object_mut() {
                m.remove("pairs");
            }
            let t = acc.wiring.get("total").copied().unwrap_or((f64::NAN, f64::NAN, 1));
            text += &format!("{:>4}  {:<34} {:>5} {:>12} {:>9.3} {:>9.3} {:>7}\n", cell_of(c), set_text(c), acc.pairs, same, t.0 / t.2 as f64, t.1 / t.2 as f64, f(acc.index("total")));
            whole_same += same;
            whole_n += acc.pairs;
            whole.merge(&acc);
            rows.push(row);
        }
        let mut all = whole.json();
        all["seeds"] = json!(whole_n);
        all["same_verdict"] = json!(whole_same);
        if let Some(m) = all.as_object_mut() {
            m.remove("pairs");
        }
        let t = whole.wiring.get("total").copied().unwrap_or((f64::NAN, f64::NAN, 1));
        text += &format!("{:>4}  {:<34} {:>5} {:>12} {:>9.3} {:>9.3} {:>7}\n", "all", "", whole_n, whole_same, t.0 / t.2 as f64, t.1 / t.2 as f64, f(whole.index("total")));
        same_seed = json!({ "against": file.display().to_string(), "against_source": other["source"], "against_generation": other["generation"], "cells": rows, "pooled": all });
    }
    text += &format!("\nChoosers are counted by {}. By {} there are {} of {}.", o.lead.rule(), o.lead.other().rule(), pooled_summary[if o.lead == Lead::Strict { "choosers_old" } else { "choosers_strict" }], pooled_summary["populations"]);
    text += "\nUse --json for every population, every path, the signatures and the definitions.";

    let mut v = json!({
        "source": source,
        "generation": generation,
        "lead": o.lead.name(),
        "predators_kept": o.predators,
        "only": o.only.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<String, Value>>(),
        "definitions": definitions(o.lead),
        "cells": cell_rows,
        "pooled": pooled_summary,
        "between_cells": between,
        "populations": if o.summary {
            kept.iter()
                .map(|p| {
                    let mut p = (*p).clone();
                    if let Some(m) = p.as_object_mut() {
                        m.remove("wiring");
                        m.remove("wiring_generation0");
                    }
                    p
                })
                .collect::<Vec<Value>>()
        } else {
            kept.iter().map(|p| (*p).clone()).collect::<Vec<Value>>()
        },
    });
    if !same_seed.is_null() {
        v["same_seed"] = same_seed;
    }
    Ok((v, text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use em_engine::config::Config;
    use em_engine::runner::Options;
    use std::sync::Arc;

    fn one_brain(arch: &str) -> (Layout, Vec<f32>, Senses) {
        let cfg = Config::from_yaml(&format!("name: t\npopulation: 4\nlifetime_ticks: 10\ngenerations: 1\nbrain: {{ architecture: {arch}, max_hidden: 8 }}\n")).unwrap();
        let mut run = Run::new(Arc::new(cfg), 0);
        run.begin_generation();
        let l = run.brain.layout().clone();
        (l.clone(), run.states[..l.state_len].to_vec(), Senses::of(&run.world.body.layout))
    }

    /// The paths of each brain, and the matrices on none.
    #[test]
    fn paths_of_each_brain() {
        let names = |arch: &str| {
            let (l, _, _) = one_brain(arch);
            let c = chains(&l);
            (c.names, c.dead.iter().map(|&mi| l.matrices[mi].name).collect::<Vec<_>>())
        };
        assert_eq!(names("reflex"), (vec!["obs>act".to_string()], vec![]));
        assert_eq!(names("recurrent"), (vec!["obs>hidden>hidden>act".to_string(), "obs>hidden>act".to_string()], vec![]));
        assert_eq!(names("plastic"), (vec!["obs>hidden>act".to_string()], vec![]));
        let (paths, dead) = names("insect");
        assert_eq!(paths, vec!["obs>state>state>act", "obs>state>act", "obs>assoc>valence>act", "obs>act"]);
        assert_eq!(dead, vec!["inside>reward"]);
    }

    /// Reordering hidden units and flipping their signs changes every
    /// weight they touch and leaves the wiring maps alone.
    #[test]
    fn maps_do_not_depend_on_the_order_or_sign_of_hidden_units() {
        let (l, st, _) = one_brain("recurrent");
        let h = l.groups[1].len;
        let perm: Vec<usize> = (0..h).map(|i| (i * 3 + 1) % h).collect();
        let sign = |i: usize| if i % 3 == 0 { -1.0f32 } else { 1.0 };
        let mut moved = st.clone();
        for m in &l.matrices {
            for c in 0..m.cols {
                for r in 0..m.rows {
                    // Unit i of the old brain is unit perm[i] of the new one.
                    let (mut r2, mut c2, mut s) = (r, c, 1.0);
                    if m.dst == 1 {
                        r2 = perm[r];
                        s *= sign(r);
                    }
                    if m.src == 1 {
                        c2 = perm[c];
                        s *= sign(c);
                    }
                    moved[m.offset + c2 * m.rows + r2] = s * st[m.offset + c * m.rows + r];
                }
            }
        }
        assert_ne!(moved, st);
        let (a, b) = (wiring(&l, &st, 1), wiring(&l, &moved, 1));
        assert_eq!(a.maps.len(), 3);
        for ((na, ma), (nb, mb)) in a.maps.iter().zip(&b.maps) {
            assert_eq!(na, nb);
            assert!(ma.iter().any(|x| x.abs() > 1e-3), "{na} is empty");
            assert!(ma.iter().zip(mb).all(|(x, y)| (x - y).abs() < 1e-4), "{na} moved");
        }
        // The same holds for the valence and reward units of the insect
        // brain, which share an order: unit b of one gates unit b of the other.
        let (l, st, _) = one_brain("insect");
        let mut moved = st.clone();
        for m in l.matrices.iter().filter(|m| l.groups[m.dst].name == "valence" || l.groups[m.dst].name == "reward" || l.groups[m.src].name == "valence") {
            for c in 0..m.cols {
                for r in 0..m.rows {
                    let at = |r: usize, c: usize| m.offset + c * m.rows + r;
                    let to = if l.groups[m.src].name == "valence" { at(r, 1 - c) } else { at(1 - r, c) };
                    moved[to] = -st[at(r, c)];
                }
            }
        }
        let (a, b) = (wiring(&l, &st, 1), wiring(&l, &moved, 1));
        for ((na, ma), (_, mb)) in a.maps.iter().zip(&b.maps) {
            assert!(ma.iter().zip(mb).all(|(x, y)| (x - y).abs() < 1e-4), "{na} moved");
        }
        assert_eq!(a.grams.len(), 1);
        assert!(a.grams[0].2.iter().zip(&b.grams[0].2).all(|(x, y)| (x - y).abs() < 1e-5));
        assert!(a.grams[0].2.iter().any(|x| x.abs() > 1e-3));
    }

    /// A brain seen in a mirror, or with the cues swapped, is at distance 0.
    #[test]
    fn distance_allows_for_the_symmetries_of_the_world() {
        let (l, st, senses) = one_brain("reflex");
        let syms = symmetries(&senses);
        assert_eq!(syms.len(), 4);
        assert_eq!(syms[0].col, (0..senses.len).collect::<Vec<_>>());
        let w = wiring(&l, &st, 1);
        let total = &w.maps[0].1;
        for s in &syms {
            // Every laying is its own undoing here, with two cues.
            let (mut once, mut twice) = (Vec::new(), Vec::new());
            lay(total, senses.len, s, &mut once);
            lay(&once, senses.len, s, &mut twice);
            assert_eq!(&twice, total);
            let other = Wiring { maps: vec![("total".into(), once.clone())], grams: vec![] };
            let d = wiring_distance(&w, &other, senses.len, &syms);
            assert_eq!(d[0], ("total".to_string(), 0.0));
        }
        // The mirror moves ray 0 to the last ray and smell L to smell R, and
        // turns the other way.
        let mirror = &syms[2];
        assert!(mirror.mirror && mirror.col[0] == (senses.rays - 1) * senses.types && mirror.col[senses.smell] == senses.smell + 1);
        let mut m = Vec::new();
        lay(total, senses.len, mirror, &mut m);
        assert_eq!(m[mirror.col[0]], -total[0]);
        assert_eq!(m[senses.len + mirror.col[0]], total[senses.len]);
        // The cue swap moves cue 0 of a ray to cue 1 of the same ray.
        assert!(!syms[1].mirror && syms[1].col[0] == 1 && syms[1].col[1] == 0);
        let opposite: Vec<f64> = total.iter().map(|x| -x).collect();
        assert!((relative(total, &opposite) - 2.0).abs() < 1e-12);
        assert_eq!(relative(total, total), 0.0);
    }

    #[test]
    fn tables_and_the_shuffle_test() {
        let t = table(&["a", "a", "b", "a"]);
        assert_eq!(t["distinct"], 2);
        assert_eq!(t["commonest"], "a");
        assert_eq!(t["commonest_share"], 0.75);
        // Three of six pairs agree.
        assert_eq!(t["pair_agreement"], 0.5);
        assert_eq!(table(&["a", "b"])["effective_number"], 2.0);
        assert_eq!(table(&["a", "a"])["effective_number"], 1.0);
        // Two tables in the same order of pairs correlate fully.
        let pos: [f64; 5] = [0.0, 1.0, 3.0, 7.0, 15.0];
        let d: Vec<Vec<f64>> = pos.iter().map(|a| pos.iter().map(|b| (a - b).abs()).collect()).collect();
        let m = mantel(&d, &d, 500);
        assert_eq!(m["spearman_rho"], 1.0);
        assert!(m["p_two_sided"].as_f64().unwrap() < 0.05);
        assert_eq!(parse_only("world.fixity=0.75|0.5; brain.architecture=insect").unwrap(), vec![("world.fixity".to_string(), vec!["0.75".to_string(), "0.5".to_string()]), ("brain.architecture".to_string(), vec!["insect".to_string()])]);
        assert!(matches(&json!({ "world.fixity": "1.0" }), &parse_only("world.fixity=1").unwrap()));
        assert!(!matches(&json!({ "world.fixity": "0.5" }), &parse_only("world.fixity=1").unwrap()));
    }

    /// A small run from start to finish: every population is measured, a
    /// second call gives the same reply, and a saved reply compares the same.
    #[test]
    fn a_small_run_from_start_to_finish() {
        let cfg = Config::from_yaml(
            "
name: converge-test
world: { size: [32, 32], food_count: 96, fixity: 0.5 }
population: 32
lifetime_ticks: 150
generations: 6
brain: { architecture: insect, max_hidden: 8 }
log: { checkpoint_every: 3, replay_every: 0 }
",
        )
        .unwrap();
        let out = std::env::temp_dir().join(format!("em-converge-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let dir = runner::run_all(cfg, &out, &[0, 1, 2], &Options { threads: 2, ..Default::default() }).unwrap().0;
        let o = ConvergeOpt { threads: 2, shuffles: 50, ..Default::default() };
        let (v, text) = converge(&dir, &o).unwrap();
        assert_eq!(v, converge(&dir, &o).unwrap().0);
        assert!(text.contains("converge-test"));
        let pops = v["populations"].as_array().unwrap();
        assert_eq!(pops.len(), 3);
        for p in pops {
            assert_eq!(p["generation"], 6);
            // Plasticity and the four groups inside the insect brain.
            assert_eq!(p["lesions"].as_array().unwrap().len(), 5);
            assert_eq!(p["probe"]["lesions"].as_array().unwrap().len(), 5);
            assert_eq!(p["wiring"]["maps"].as_object().unwrap().len(), 5);
            assert_eq!(p["wiring"]["maps"]["total"].as_array().unwrap().len(), 3 * p["senses"]["len"].as_u64().unwrap() as usize);
            // A signature is given exactly when its rule applies.
            assert_eq!(p["choosing_signature"].is_string(), p["behaviour"]["chooser"] == true);
            assert_eq!(p["eating_signature"].is_string(), p["behaviour"]["eats"] == true);
        }
        let cell = &v["cells"][0];
        assert_eq!(cell["populations"], 3);
        assert_eq!(cell["all_pairs"]["pairs"], 3);
        let pairs = |k: &str| cell[k]["pairs"].as_u64().unwrap();
        assert_eq!(pairs("chooser_pairs") + pairs("other_pairs") + pairs("mixed_pairs"), 3);
        let total = &cell["all_pairs"]["wiring"]["total"];
        assert!(total["distance"].as_f64().unwrap() > 0.0 && total["distance_generation0"].as_f64().unwrap() > 0.0);
        assert!(cell["all_pairs"]["wiring"].get("gram inside>reward").is_some());
        // The home verdict is the one `em learners --home` gives.
        let (h, _) = learners::home(&dir, 1, &HomeOpt::default()).unwrap();
        let p1 = pops.iter().find(|p| p["seed"] == 1).unwrap();
        assert_eq!(p1["behaviour"]["chooser"], h["verdict"]["chooses_by_cue"]);
        // The stricter verdict leads. The list of populations keeps the old
        // rule under the old names and has the stricter one beside it.
        assert_eq!(p1["behaviour"]["chooser_strict"], h["verdict"]["chooses_by_cue_strict"]);
        assert_eq!(v["lead"], "strict");
        let counted = |v: &Value, key: &str| v["cells"][0][key].as_u64().unwrap();
        assert_eq!(counted(&v, "choosers"), counted(&v, "choosers_strict"));
        assert!(counted(&v, "choosers_strict") <= counted(&v, "choosers_old"));
        assert_eq!(counted(&v, "choosers_old"), v["populations"].as_array().unwrap().iter().filter(|p| p["behaviour"]["chooser"] == true).count() as u64);
        for p in v["populations"].as_array().unwrap() {
            assert_eq!(p["choosing_signature_strict"].is_string(), p["behaviour"]["chooser_strict"] == true);
            assert!(p["solution_strict"].is_string() && p["solution"].is_string());
        }
        // Asked to lead with the old verdict, it counts by the old rule.
        let (old, text) = converge(&dir, &ConvergeOpt { lead: Lead::Old, ..o_clone(&o) }).unwrap();
        assert_eq!((old["lead"].as_str(), counted(&old, "choosers")), (Some("old"), counted(&v, "choosers_old")));
        assert_eq!(old["populations"], v["populations"], "the populations are the same whichever verdict leads");
        assert!(text.contains("Choosers are counted by the old rule"));
        // A reply saved before the stricter rule has no strict fields. Read
        // back, it gives the same strict counts, worked out from its shares.
        let mut before_strict = v.clone();
        for p in before_strict["populations"].as_array_mut().unwrap() {
            let p = p.as_object_mut().unwrap();
            for key in ["choosing_signature_strict", "choosing_parts_strict", "solution_strict"] {
                p.remove(key);
            }
            p["behaviour"].as_object_mut().unwrap().remove("chooser_strict");
        }
        let legacy = out.join("legacy.json");
        std::fs::write(&legacy, serde_json::to_string(&before_strict).unwrap()).unwrap();
        let (read, _) = converge(&dir, &ConvergeOpt { from: Some(legacy), ..o_clone(&o) }).unwrap();
        assert_eq!(read["cells"][0]["choosers"], v["cells"][0]["choosers"]);
        assert_eq!(read["cells"][0]["solutions"], v["cells"][0]["solutions"]);
        assert_eq!(read["cells"][0]["choosing_signatures"], v["cells"][0]["choosing_signatures"]);
        assert!((p1["behaviour"]["worst_approach_share"].as_f64().unwrap() - h["verdict"]["worst_approach_share"].as_f64().unwrap()).abs() < 1e-6);
        // An earlier checkpoint, and a saved reply read back.
        let (early, _) = converge(&dir, &ConvergeOpt { generation: Some(3), ..o_clone(&o) }).unwrap();
        assert_eq!(early["populations"][0]["generation"], 3);
        let file = out.join("reply.json");
        std::fs::write(&file, serde_json::to_string(&v).unwrap()).unwrap();
        let (again, _) = converge(&dir, &ConvergeOpt { from: Some(file.clone()), ..o_clone(&o) }).unwrap();
        assert_eq!(again, v);
        // Against itself every seed is the same wiring with the same verdict.
        // Against an earlier checkpoint the line has moved.
        let (own, text) = converge(&dir, &ConvergeOpt { from: Some(file.clone()), against: Some(file.clone()), ..o_clone(&o) }).unwrap();
        assert!(text.contains("The same seed in"));
        let same = &own["same_seed"]["pooled"];
        assert_eq!((same["seeds"].as_u64(), same["same_verdict"].as_u64()), (Some(3), Some(3)));
        assert!(same["wiring"]["total"]["distance"].as_f64().unwrap() < 1e-9);
        assert!((same["wiring"]["total"]["convergence_index"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(same["wiring"]["total"]["distance_generation0"], cell["all_pairs"]["wiring"]["total"]["distance_generation0"]);
        let before = out.join("early.json");
        std::fs::write(&before, serde_json::to_string(&early).unwrap()).unwrap();
        let (moved, _) = converge(&dir, &ConvergeOpt { from: Some(file.clone()), against: Some(before), ..o_clone(&o) }).unwrap();
        assert_eq!(moved["same_seed"]["against_generation"], 3);
        assert_eq!(moved["same_seed"]["cells"][0]["seeds"], 3);
        assert!(moved["same_seed"]["pooled"]["wiring"]["total"]["distance"].as_f64().unwrap() > 0.0);
        assert!(again.get("same_seed").is_none());
        // A summary says the same about the cells and holds no maps.
        let file = out.join("reply.json");
        let (small, _) = converge(&dir, &ConvergeOpt { from: Some(file.clone()), summary: true, ..o_clone(&o) }).unwrap();
        assert_eq!(small["cells"], v["cells"]);
        assert!(small["populations"][0].get("wiring").is_none() && small["populations"][0]["behaviour"] == v["populations"][0]["behaviour"]);
        std::fs::write(&file, serde_json::to_string(&small).unwrap()).unwrap();
        assert!(converge(&dir, &ConvergeOpt { from: Some(file), ..o_clone(&o) }).is_err());
        let _ = std::fs::remove_dir_all(&out);
    }

    fn o_clone(o: &ConvergeOpt) -> ConvergeOpt {
        ConvergeOpt { generation: o.generation, threads: o.threads, quiet: o.quiet, only: o.only.clone(), from: o.from.clone(), shuffles: o.shuffles, summary: o.summary, against: o.against.clone(), lead: o.lead, predators: o.predators }
    }
}
