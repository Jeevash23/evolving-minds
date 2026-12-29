//! Learning measures over whole runs and sweeps: the home test, the probe
//! score of a saved population, and `em learners`, which counts learners in
//! every cell of a sweep.

use em_engine::config::Config;
use em_engine::{probe, runner, store, Run};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Thresholds of the home test, fixed before they were used to judge any
/// probe. A population chooses by cue when, in the worse of its worlds,
/// more than this share of its approaches in the second half of life go to
/// good food.
pub const CUE_SHARE: f64 = runner::HOME_CUE_SHARE;
/// The stricter verdict, with a reflex control. A reflex brain cannot
/// learn, yet some reflex populations pass `CUE_SHARE` by reacting to the
/// taste of the last bite. This is the seventh largest worst approach
/// share among 240 evolved reflex populations of worlds where the good
/// food changes, rounded up to two decimal places, so at most 1 in 40 of
/// them passes. The rule was fixed before the value was worked out (see
/// docs/DESIGN.md).
pub const CUE_SHARE_STRICT: f64 = runner::HOME_CUE_SHARE_STRICT;

/// Which verdict on choosing by cue a command leads with. The stricter
/// one is the headline. The old one can be asked for with `--verdict old`,
/// to draw an earlier write-up again with its own numbers. Both are always
/// computed and both are in every reply, under the field names they always
/// had.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Lead {
    #[default]
    Strict,
    Old,
}

impl Lead {
    pub fn parse(s: &str) -> Result<Lead, String> {
        match s {
            "strict" => Ok(Lead::Strict),
            "old" => Ok(Lead::Old),
            other => Err(format!("--verdict: '{other}' is not strict or old")),
        }
    }
    pub fn name(self) -> &'static str {
        if self == Lead::Strict { "strict" } else { "old" }
    }
    /// The other verdict, shown beside the lead.
    pub fn other(self) -> Lead {
        if self == Lead::Strict { Lead::Old } else { Lead::Strict }
    }
    /// The share of approaches a population has to pass.
    pub fn threshold(self) -> f64 {
        if self == Lead::Strict { CUE_SHARE_STRICT } else { CUE_SHARE }
    }
    /// The verdict's field in a home test's reply.
    pub fn field(self) -> &'static str {
        if self == Lead::Strict { "chooses_by_cue_strict" } else { "chooses_by_cue" }
    }
    /// A field built on the verdict, such as `learns_at_home`: the old
    /// name for the old verdict, and the name with `_strict` for the strict.
    pub fn of(self, field: &str) -> String {
        if self == Lead::Strict { format!("{field}_strict") } else { field.to_string() }
    }
    /// The rule in words.
    pub fn rule(self) -> String {
        if self == Lead::Strict { format!("the stricter rule, a share above {CUE_SHARE_STRICT}, which at most 1 reflex population in 40 passes") } else { format!("the old rule, a share above {CUE_SHARE}") }
    }
}
/// It eats well in every world when good bites minus bad bites per creature
/// is above this in the worse world.
pub const EATS_NET: f64 = 3.0;
/// Plasticity earns something when switching it off costs more than this
/// many net bites per creature, averaged over the worlds.
pub const GAIN_NET: f64 = 3.0;

/// Options of one home test. The default is the test as first fixed, on
/// the latest checkpoint.
#[derive(Clone, Copy, Debug, Default)]
pub struct HomeOpt {
    /// How many bites each food item holds. This also changes the config
    /// hash and so the life's random stream.
    pub bites: Option<u8>,
    /// The checkpoint to restore, by generation. None is the latest.
    pub generation: Option<u32>,
    /// A life in which only this share of food items pays what its cue
    /// says. The food, the creatures and the random stream stay the same.
    pub cue_reliability: Option<f64>,
    /// Add lives where the good food in the early part of life is another
    /// type than in the rest, as in a run whose `world.reliability` is
    /// below 1, and a verdict for the run's own mix of both kinds of life.
    pub switch: bool,
    /// Add lives with each group of units inside the brain silenced, as
    /// `em probe lesion` does for the probe. The verdict does not use them.
    pub parts: bool,
    /// The verdict the text leads with and the reply names as its headline.
    pub lead: Lead,
    /// Keep the run's predators in the test lives, as they were at the
    /// checkpoint. Off by default, so saved verdicts do not move.
    pub predators: bool,
}

/// The predators of a run at a checkpoint, for a test that keeps them.
pub struct Kept {
    /// "scripted", "bred" (brains bred between generations) or "living".
    pub kind: &'static str,
    /// How many the run had at the checkpoint.
    pub at_home: usize,
    /// One genome for each, where they have brains.
    pub genomes: Vec<f32>,
    /// What the checkpoint holds beyond the prey genomes.
    pub blob: Vec<u8>,
}

/// Put the run's predators into a restored run, as the checkpoint has
/// them. A checkpoint holds the genomes of predators that are bred, and
/// for an ecological run the whole world with its predators.
pub fn keep_predators(cfg: &Config, run: &mut Run, checkpoint: &Path, seed: u32) -> Result<Kept, String> {
    if cfg.predators.count == 0 {
        return Err("this run has no predators to keep in a test".into());
    }
    let c = store::read_checkpoint(checkpoint, &run.hash, seed)?;
    if !c.eco.is_empty() {
        run.restore_eco(&c.eco)?;
    }
    let pg = run.pred_genome_len();
    Ok(if cfg.predators.living.is_some() {
        let alive: Vec<usize> = (0..run.world.pred_alive.len()).filter(|&p| run.world.pred_alive[p]).collect();
        Kept { kind: "living", at_home: alive.len(), genomes: alive.iter().flat_map(|&p| run.pred_genomes[p * pg..(p + 1) * pg].iter().copied()).collect(), blob: c.eco }
    } else if cfg.predators.evolved {
        Kept { kind: "bred", at_home: cfg.predators.count, genomes: run.pred_genomes.clone(), blob: c.eco }
    } else {
        Kept { kind: "scripted", at_home: cfg.predators.count, genomes: Vec::new(), blob: c.eco }
    })
}

/// The generation a checkpoint file holds, from its name (gen-000100.ckpt).
pub(crate) fn checkpoint_gen(p: &Path) -> Option<u32> {
    p.file_stem()?.to_str()?.strip_prefix("gen-")?.parse().ok()
}

/// The generations at which a seed has a checkpoint, in order.
pub fn checkpoint_gens(dir: &Path, seed: u32) -> Vec<u32> {
    store::list_checkpoints(&runner::seed_dir(dir, seed)).iter().filter_map(|p| checkpoint_gen(p)).collect()
}

/// A checkpoint of one seed, restored: the latest, or the one at
/// `generation`. `bites` changes how many bites each food item holds, for
/// the home test only.
pub(crate) fn restore(dir: &Path, seed: u32, bites: Option<u8>, generation: Option<u32>) -> Result<(Arc<Config>, Run, PathBuf), String> {
    let (cfg, _) = runner::load_run(dir)?;
    let mut all = store::list_checkpoints(&runner::seed_dir(dir, seed));
    let path = match generation {
        None => all.pop().ok_or(format!("seed {seed}: no checkpoint yet"))?,
        Some(g) => all.iter().find(|p| checkpoint_gen(p) == Some(g)).cloned().ok_or_else(|| {
            let have: Vec<String> = all.iter().filter_map(|p| checkpoint_gen(p)).map(|g| g.to_string()).collect();
            format!("seed {seed}: no checkpoint at generation {g} (there are {})", if have.is_empty() { "none".into() } else { have.join(", ") })
        })?,
    };
    let hash = Run::new(Arc::new(cfg.clone()), seed).hash.clone();
    let mut cfg = cfg;
    if let Some(b) = bites {
        cfg.world.food_bites = b;
    }
    let cfg = Arc::new(cfg);
    let mut run = Run::new(cfg.clone(), seed);
    let c = store::read_checkpoint(&path, &hash, seed)?;
    if generation.is_some_and(|g| g != c.gen) {
        return Err(format!("{}: holds generation {}, not {}", path.display(), c.gen, generation.unwrap_or(0)));
    }
    run.restore(c.gen, c.genomes, c.parents, c.roots, c.good_early, c.good_late);
    // Behind a barrier, each creature starts a test life on its parent's side.
    run.restore_sides(&c.eco)?;
    Ok((cfg, run, path))
}

/// One more life in the run's own world for each good food type, intact and
/// with plasticity off. Returns the JSON reply of `em probe home` and its
/// text table. With `o.cue_reliability` set, the lives also report the
/// share of approaches to food whose cue is the good one, which is what a
/// population that follows the cue raises, and the verdict adds
/// `follows_cue`. With it unset the reply is the same as before it existed.
pub fn home(dir: &Path, seed: u32, o: &HomeOpt) -> Result<(Value, String), String> {
    if let Some(r) = o.cue_reliability {
        if !(0.0..=1.0).contains(&r) {
            return Err("cue reliability must be from 0 to 1".into());
        }
    }
    let (cfg, mut run, checkpoint) = restore(dir, seed, o.bites, o.generation)?;
    if let Some(r) = o.cue_reliability {
        run.world.set_cue_reliability(r);
    }
    // The run's own predators, where asked for. In a run with generations
    // that is the genomes of predators that are bred. In an ecological run
    // every test life is the epoch after the checkpoint, lived from the
    // saved world with everything in it.
    let kept = if o.predators { Some(keep_predators(&cfg, &mut run, &checkpoint, seed)?) } else { None };
    let whole_world = kept.as_ref().is_some_and(|_| cfg.ecological());
    let saved = if whole_world { Some(store::read_checkpoint(&checkpoint, &run.hash, seed)?) } else { None };
    let l = run.brain.layout().clone();
    let mut lesions = vec![("intact".to_string(), em_engine::brain::Lesion::None)];
    if !l.rates.is_empty() {
        lesions.push(("plasticity off".to_string(), em_engine::brain::Lesion::Plasticity));
    }
    if o.parts {
        for g in 1..l.groups.len() - 1 {
            lesions.push((format!("{} silenced", l.groups[g].name), em_engine::brain::Lesion::Group(g)));
        }
    }
    // Bites are counted for each creature of the life: every slot of a run
    // with generations, and those alive at the checkpoint of a saved world.
    let n = if whole_world { run.world.live.len().max(1) as f64 } else { run.n as f64 };
    // Without the run's predators the bites are those of the creatures that
    // hold the slots when they are counted, as they always were, so that no
    // saved verdict moves. In an ecological run that leaves out the bites of
    // creatures that died and were replaced. A saved world counts every bite.
    let bites = |w: &em_engine::world::World| -> [f64; 2] {
        if whole_world { w.eaten.map(|x| x as f64) } else { [&w.good_bites, &w.bad_bites].map(|v| v.iter().map(|&x| x as f64).sum()) }
    };
    let mut rows = Vec::new();
    let lying = o.cue_reliability.map(|r| format!(" where {:.0}% of food pays what its cue says", 100.0 * r)).unwrap_or_default();
    let switching = if o.switch { format!(", and lives where the good food changes after the first {:.0}% (reliability {})", 100.0 * cfg.world.early_fraction, cfg.steady_life()) } else { String::new() };
    let mut text = format!("seed {seed} generation {}  {} brain  {} creatures, one life in the home world{lying}{switching}\n{:<16} {:>5} {:>10} {:>10} {:>12} {:>12} {:>10}\n", run.gen, l.name, n as usize, "lesion", "good", "good bites", "bad bites", "bad, 1st half", "bad, 2nd half", "energy");
    // (good food early, good food in the rest of life). The usual lives
    // first, then the lives with a switch.
    let k = cfg.world.food_types as u8;
    let mut schedule: Vec<(u8, u8)> = (0..k).map(|g| (g, g)).collect();
    if o.switch {
        schedule.extend((0..k).flat_map(|g| (0..k).filter(move |&e| e != g).map(move |e| (e, g))));
    }
    for (name, lesion) in lesions {
        for &(early, good) in &schedule {
            if let Some(c) = &saved {
                // The saved world again, as it stood, for every life.
                run.restore(c.gen, c.genomes.clone(), c.parents.clone(), c.roots.clone(), c.good_early, c.good_late);
                run.restore_eco(&c.eco)?;
            }
            run.good_early = early;
            run.good_late = good;
            run.begin_generation();
            for st in run.states.chunks_exact_mut(l.state_len) {
                l.lesion(st, &lesion);
            }
            let half = run.world.lifetime / 2;
            let (mut g1, mut b1) = (0.0, 0.0);
            let mut f1 = [0u64; 2];
            let mut c1 = [0u64; 2];
            while run.world.tick < run.world.lifetime {
                if run.world.tick == half {
                    [g1, b1] = bites(&run.world);
                    f1 = run.world.arrivals;
                    c1 = run.world.cue_arrivals;
                }
                if whole_world {
                    // Creatures are born in a saved world. A newborn gets
                    // the same lesion as everyone else.
                    let before: Vec<i64> = run.eco.as_ref().map(|e| e.ids.clone()).unwrap_or_default();
                    run.step();
                    if let Some(eco) = &run.eco {
                        for i in (0..run.n).filter(|&i| eco.ids[i] != before[i]) {
                            l.lesion(&mut run.states[i * l.state_len..(i + 1) * l.state_len], &lesion);
                        }
                    }
                } else {
                    run.step();
                }
            }
            let [g, b] = bites(&run.world);
            let energy = run.world.total_energy() as f64 / 1e6 / n;
            // Of the food items a creature came up to, the share that pays
            // well. Good food is eaten up and bad food is left, so a creature
            // that goes to whatever is near scores one half or less. Above
            // that, it chose by the cue before tasting.
            let f = run.world.arrivals;
            let share = |g: u64, b: u64| if g + b == 0 { None } else { Some(g as f64 / (g + b) as f64) };
            let (s1, s2) = (share(f1[0], f1[1]), share(f[0] - f1[0], f[1] - f1[1]));
            text += &format!("{name:<16} {good:>5} {:>10.2} {:>10.2} {:>12.2} {:>12.2} {:>10.2}   approaches to good food {:.2} then {:.2}", g / n, b / n, b1 / n, (b - b1) / n, energy, s1.unwrap_or(f64::NAN), s2.unwrap_or(f64::NAN));
            let mut row = json!({ "lesion": name, "good_type": good, "good_bites": g / n, "bad_bites": b / n, "good_bites_first_half": g1 / n, "bad_bites_first_half": b1 / n, "good_bites_second_half": (g - g1) / n, "bad_bites_second_half": (b - b1) / n, "approach_good_share_first_half": s1, "approach_good_share_second_half": s2, "approaches": (f[0] + f[1]) as f64 / n, "mean_energy": energy });
            if early != good {
                text += &format!(", good food was {early} in the early part");
                row["switch"] = json!(true);
                row["early_good_type"] = json!(early);
            }
            if o.cue_reliability.is_some() {
                // The same approaches, counted by the cue the item shows.
                let c = run.world.cue_arrivals;
                let (q1, q2) = (share(c1[0], c1[1]), share(c[0] - c1[0], c[1] - c1[1]));
                text += &format!(", to the good cue {:.2} then {:.2}", q1.unwrap_or(f64::NAN), q2.unwrap_or(f64::NAN));
                row["cue_share_first_half"] = json!(q1);
                row["cue_share_second_half"] = json!(q2);
            }
            text += "\n";
            rows.push(row);
        }
    }
    let mut v = json!({ "seed": seed, "generation": run.gen, "architecture": l.name, "population": run.n, "food_bites": cfg.world.food_bites, "lives": rows });
    if let Some(k) = &kept {
        v["predators"] = json!({ "kept": true, "kind": k.kind, "at_home": k.at_home, "creatures_at_start": n as usize, "what": match k.kind {
            "scripted" => "Scripted predators are in every home life, so this option changes nothing for this run.",
            "bred" => "The predators of the test lives have the genomes the run's predators had at this checkpoint. Without the option they have the random genomes of generation 0.",
            _ => "Each test life is the epoch after the checkpoint, lived from the saved world with its predators, their energy and their brains as they were. Creatures are born and die in it. Bites are every bite of the epoch, for each creature alive at its start.",
        } });
        text = format!("with the run's {} {} predators kept in the test lives\n{text}", k.at_home, k.kind);
    }
    if let Some(r) = o.cue_reliability {
        v["cue_reliability"] = json!(r);
    }
    if o.switch {
        // The chance that a life of this run has one good food throughout:
        // world.reliability, or 1 - world.change_within where that is used.
        v["reliability"] = json!(cfg.steady_life());
    }
    let mut verdict = judge(&v);
    let (lead, other) = (o.lead, o.lead.other());
    // The headline: the lead verdict under one name, whichever it is.
    verdict["headline"] = json!({ "verdict": lead.name(), "threshold": lead.threshold(), "chooses_by_cue": verdict[lead.field()], "learns_at_home": verdict[lead.of("learns_at_home")] });
    text += &format!(
        "chooses by cue: {} (worst share {:.2}, by {})   eats well in every world: {} (worst net {:.2})   gain from plasticity: {}",
        verdict[lead.field()], verdict["worst_approach_share"].as_f64().unwrap_or(f64::NAN), lead.rule(), verdict["eats_well"], verdict["worst_net_bites"].as_f64().unwrap_or(f64::NAN),
        verdict["plasticity_gain"].as_f64().map(|g| format!("{g:+.2} net bites")).unwrap_or("no plasticity".into())
    );
    text += &format!("\nby {}, chooses by cue: {}", other.rule(), verdict[other.field()]);
    if o.cue_reliability.is_some() {
        text += &format!("   follows the cue: {} (worst share {:.2})", verdict["follows_cue"], verdict["worst_cue_share"].as_f64().unwrap_or(f64::NAN));
    }
    if o.switch {
        text += &format!(
            "\nafter a switch, chooses by cue: {} (worst share {:.2})   in its own world (reliability {}), chooses by cue: {} (worst share {:.2}), eats well: {} (worst net {:.2})",
            verdict[lead.of("learns_after_switch")], verdict["worst_switch_share"].as_f64().unwrap_or(f64::NAN), cfg.steady_life(),
            verdict[lead.of("chooses_by_cue_in_own_world")], verdict["own_world_share"].as_f64().unwrap_or(f64::NAN), verdict["eats_well_in_own_world"], verdict["own_world_net"].as_f64().unwrap_or(f64::NAN)
        );
        text += &format!("\nby {}, after a switch: {}   in its own world: {}", other.rule(), verdict[other.of("learns_after_switch")], verdict[other.of("chooses_by_cue_in_own_world")]);
    }
    v["verdict"] = verdict;
    Ok((v, text))
}

/// The home test's verdict on one population, from its lives.
pub fn judge(home: &Value) -> Value {
    let lives = home["lives"].as_array().cloned().unwrap_or_default();
    // The usual lives only. Lives with a switch are judged further down.
    let of = |lesion: &str| lives.iter().filter(|l| l["lesion"] == lesion && l.get("switch").is_none()).collect::<Vec<_>>();
    let net = |l: &Value| l["good_bites"].as_f64().unwrap_or(0.0) - l["bad_bites"].as_f64().unwrap_or(0.0);
    let intact = of("intact");
    let off = of("plasticity off");
    // A world with no approaches in the second half counts as a share of 0.
    let share = intact.iter().map(|l| l["approach_good_share_second_half"].as_f64().unwrap_or(0.0)).fold(f64::INFINITY, f64::min);
    let worst = intact.iter().map(|l| net(l)).fold(f64::INFINITY, f64::min);
    let gain = (!off.is_empty() && off.len() == intact.len()).then(|| intact.iter().zip(&off).map(|(a, b)| net(a) - net(b)).sum::<f64>() / intact.len() as f64);
    let mut v = json!({
        "worst_approach_share": share, "worst_net_bites": worst, "plasticity_gain": gain,
        "chooses_by_cue": share > CUE_SHARE, "chooses_by_cue_strict": share > CUE_SHARE_STRICT, "eats_well": worst > EATS_NET,
        "learns_at_home": share > CUE_SHARE || worst > EATS_NET,
        "learns_at_home_strict": share > CUE_SHARE_STRICT || worst > EATS_NET,
        "gains_from_plasticity": gain.is_some_and(|g| g > GAIN_NET),
    });
    // A life where cues can lie: does the population still go to the cue
    // that is usually good? Same threshold as choosing by cue, counted by
    // the cue an item shows instead of what it pays.
    if intact.iter().any(|l| l.get("cue_share_second_half").is_some()) {
        let cue = intact.iter().map(|l| l["cue_share_second_half"].as_f64().unwrap_or(0.0)).fold(f64::INFINITY, f64::min);
        v["worst_cue_share"] = json!(cue);
        v["follows_cue"] = json!(cue > CUE_SHARE);
    }
    // Lives where the good food changes after the early part. For each
    // good type of the later part, the switch lives are averaged, and the
    // run's own world is the usual life with weight `reliability` and the
    // switch lives with the rest. Same thresholds as above.
    let sw = |lesion: &str| lives.iter().filter(|l| l["lesion"] == lesion && l["switch"] == true).collect::<Vec<_>>();
    let (swi, swo) = (sw("intact"), sw("plasticity off"));
    if !swi.is_empty() {
        let r = home["reliability"].as_f64().unwrap_or(1.0);
        let s2 = |l: &Value| l["approach_good_share_second_half"].as_f64().unwrap_or(0.0);
        let mean = |xs: Vec<f64>| xs.iter().sum::<f64>() / xs.len().max(1) as f64;
        let late = |l: &Value| l["good_type"].as_u64();
        let worst = |f: &dyn Fn(&Value) -> f64, mix: f64| {
            intact
                .iter()
                .map(|u| {
                    let s = mean(swi.iter().filter(|l| late(l) == late(u)).map(|l| f(l)).collect());
                    mix * f(u) + (1.0 - mix) * s
                })
                .fold(f64::INFINITY, f64::min)
        };
        let (sw_share, own_share, own_net) = (worst(&s2, 0.0), worst(&s2, r), worst(&net, r));
        let gain = (swo.len() == swi.len()).then(|| swi.iter().zip(&swo).map(|(a, b)| net(a) - net(b)).sum::<f64>() / swi.len() as f64);
        v["worst_switch_share"] = json!(sw_share);
        v["learns_after_switch"] = json!(sw_share > CUE_SHARE);
        v["learns_after_switch_strict"] = json!(sw_share > CUE_SHARE_STRICT);
        v["chooses_by_cue_in_own_world_strict"] = json!(own_share > CUE_SHARE_STRICT);
        v["plasticity_gain_after_switch"] = json!(gain);
        v["own_world_share"] = json!(own_share);
        v["own_world_net"] = json!(own_net);
        v["chooses_by_cue_in_own_world"] = json!(own_share > CUE_SHARE);
        v["eats_well_in_own_world"] = json!(own_net > EATS_NET);
        v["learns_in_own_world"] = json!(own_share > CUE_SHARE || own_net > EATS_NET);
        v["learns_in_own_world_strict"] = json!(own_share > CUE_SHARE_STRICT || own_net > EATS_NET);
        if swo.len() == swi.len() && off.len() == intact.len() {
            v["gain_by_part"] = gain_by_part(&intact, &off, &swi, &swo);
        }
    }
    v
}

/// Where the gain from plasticity comes from, for a population tested with
/// switch lives. The population's preferred food is the type whose usual
/// life goes best with plasticity off, which is what it does untaught. For
/// usual lives and switch lives, and for the later good food being the
/// preferred one or another, the mean gain (intact minus plasticity off,
/// net bites per creature) in each half of life, and the share of
/// approaches to good food in the second half, intact and off. The switch
/// comes in the first half, so the second half is all after it.
fn gain_by_part(intact: &[&Value], off: &[&Value], swi: &[&Value], swo: &[&Value]) -> Value {
    let f = |l: &Value, k: &str| l[k].as_f64().unwrap_or(0.0);
    let net = |l: &Value| f(l, "good_bites") - f(l, "bad_bites");
    let net1 = |l: &Value| f(l, "good_bites_first_half") - f(l, "bad_bites_first_half");
    let net2 = |l: &Value| f(l, "good_bites_second_half") - f(l, "bad_bites_second_half");
    let s2 = |l: &Value| f(l, "approach_good_share_second_half");
    let late = |l: &Value| l["good_type"].as_u64();
    // The first type with the best net, so ties are settled the same way every time.
    let preferred = off.iter().fold(None::<&Value>, |best, l| match best {
        Some(b) if net(b) >= net(l) => Some(b),
        _ => Some(l),
    });
    let preferred = preferred.and_then(|l| late(l));
    let mean = |xs: Vec<f64>| if xs.is_empty() { Value::Null } else { json!(xs.iter().sum::<f64>() / xs.len() as f64) };
    let part = |a: &[&Value], b: &[&Value], innate: bool| {
        let pairs: Vec<(&Value, &Value)> = a.iter().zip(b).filter(|(x, _)| (late(x) == preferred) == innate).map(|(x, y)| (*x, *y)).collect();
        json!({
            "gain_first_half": mean(pairs.iter().map(|(x, y)| net1(x) - net1(y)).collect()),
            "gain_second_half": mean(pairs.iter().map(|(x, y)| net2(x) - net2(y)).collect()),
            "share_intact": mean(pairs.iter().map(|(x, _)| s2(x)).collect()),
            "share_off": mean(pairs.iter().map(|(_, y)| s2(y)).collect()),
        })
    };
    json!({
        "preferred_type": preferred,
        "usual_preferred": part(intact, off, true), "usual_other": part(intact, off, false),
        "switch_preferred": part(swi, swo, true), "switch_other": part(swi, swo, false),
    })
}

/// Medians of `gain_by_part` over populations, for a summary.
fn gain_by_part_medians(rs: &[&Value]) -> Value {
    let median = |mut xs: Vec<f64>| {
        xs.sort_by(|a, b| a.total_cmp(b));
        let n = xs.len();
        if n == 0 { Value::Null } else if n % 2 == 1 { json!(xs[n / 2]) } else { json!((xs[n / 2 - 1] + xs[n / 2]) / 2.0) }
    };
    let mut m = serde_json::Map::new();
    m.insert("populations".into(), json!(rs.len()));
    for kind in ["usual_preferred", "usual_other", "switch_preferred", "switch_other"] {
        let mut k = serde_json::Map::new();
        for x in ["gain_first_half", "gain_second_half", "share_intact", "share_off"] {
            k.insert(x.into(), median(rs.iter().filter_map(|r| r["home"]["gain_by_part"][kind][x].as_f64()).collect()));
        }
        m.insert(kind.into(), Value::Object(k));
    }
    Value::Object(m)
}

/// The learning probe of one version for a restored population. The
/// options that only exist to test the probe itself are left at their
/// defaults.
pub fn probe_for(cfg: &Config, run: &Run, version: u32) -> Result<probe::Learning, String> {
    if !(1..=2).contains(&version) {
        return Err("probe version must be 1 or 2".into());
    }
    Ok(probe::Learning::new(cfg, run.brain.as_ref(), run.n, version))
}

/// Probe a checkpoint of one seed, the latest unless `generation` is given.
pub fn score(dir: &Path, seed: u32, version: u32, generation: Option<u32>) -> Result<Value, String> {
    score_with(dir, seed, version, generation, false)
}

/// The same, and with `predators` the run's predators are in the arena of
/// the probe, at the number that keeps the home world's for its area.
pub fn score_with(dir: &Path, seed: u32, version: u32, generation: Option<u32>, predators: bool) -> Result<Value, String> {
    let (cfg, mut run, path) = restore(dir, seed, None, generation)?;
    // The creatures probed. Read before the predators are restored, which
    // in an ecological run brings the saved world's genomes with it.
    let genomes = run.genomes.clone();
    let mut p = if predators {
        let k = keep_predators(&cfg, &mut run, &path, seed)?;
        probe::Learning::with_predators(&cfg, run.brain.as_ref(), run.n, version, k.at_home, &k.genomes).map(|p| (p, Some(k)))?
    } else {
        (probe_for(&cfg, &run, version)?, None)
    };
    p.0.run(run.brain.as_ref(), &genomes, run.gen_key().derive(em_engine::key::tag::PROBE), cfg.bad_bite_at(run.gen));
    let mut v = json!({ "probe": p.0.version(), "seed": seed, "generation": run.gen, "checkpoint": path.display().to_string(), "population": run.n, "score": p.0.score() });
    if let (Some(k), Some((in_arena, caught, wanted))) = (&p.1, p.0.predators()) {
        v["predators"] = json!({ "kept": true, "kind": k.kind, "at_home": k.at_home, "in_arena": in_arena, "for_home_density": wanted, "caught": caught, "what": "The run's predators are in the arena, at the number that keeps the home world's for its area (for_home_density), up to 1,024. A creature that is caught makes no choice in that trial. With predators a brain with no memory no longer scores exactly zero, because they carry the pairing rounds over to the test." });
    }
    Ok(v)
}

/// Say in a reply which seeds have a log that cannot be read. `seeds` are
/// those a command got nothing from, each with its cell in a sweep. They
/// are listed under `seeds_unreadable`, and a line is added to the text
/// for each. With none of them damaged the reply is what it always was.
pub fn say_unreadable(v: &mut Value, text: &mut String, seeds: impl IntoIterator<Item = (Option<usize>, PathBuf, u32)>) {
    let mut list = Vec::new();
    for (cell, dir, seed) in seeds {
        let Some(why) = store::log_fault(&runner::seed_dir(&dir, seed)) else { continue };
        let mut one = json!({ "seed": seed, "error": why });
        let mut at = format!("seed {seed}");
        if let Some(c) = cell {
            one["cell"] = json!(c);
            at = format!("{at} of cell {c}");
        }
        if !text.ends_with('\n') {
            text.push('\n');
        }
        *text += &format!("The log of {at} cannot be read, so what it logged is missing here. {why}");
        list.push(one);
    }
    if !list.is_empty() {
        v["seeds_unreadable"] = Value::Array(list);
    }
}

/// Each seed's learning index as the run logged it: the mean over the last
/// tenth of the generations in which the probe ran.
fn run_index(dir: &Path, seed: u32) -> Option<(f64, f64)> {
    runner::run_index(dir, seed)
}

struct Group {
    cell: Option<usize>,
    settings: Value,
    dir: PathBuf,
    seeds: Vec<u32>,
}

/// Two-sided Fisher exact test of a/n against b/m.
pub fn fisher(a: u64, n: u64, b: u64, m: u64) -> f64 {
    // log of n choose k, summed in floating point. Exact enough for the
    // counts here (a few thousand at most).
    let lc = |n: u64, k: u64| -> f64 { (1..=k).map(|i| ((n - k + i) as f64).ln() - (i as f64).ln()).sum() };
    let (r, k, t) = (n, a + b, n + m);
    let p = |x: u64| (lc(r, x) + lc(t - r, k - x) - lc(t, k)).exp();
    let p0 = p(a);
    let lo = k.saturating_sub(t - r);
    let hi = r.min(k);
    (lo..=hi).map(p).filter(|&q| q <= p0 * (1.0 + 1e-9)).sum::<f64>().min(1.0)
}

/// Parse "a/n".
pub fn ratio(s: &str) -> Result<(u64, u64), String> {
    let (a, n) = s.split_once('/').ok_or(format!("'{s}': write counts as a/n, for example 25/80"))?;
    let (a, n): (u64, u64) = (a.trim().parse().map_err(|_| format!("'{s}': not a count"))?, n.trim().parse().map_err(|_| format!("'{s}': not a count"))?);
    if a > n || n == 0 {
        return Err(format!("'{s}': need 0 <= a <= n and n > 0"));
    }
    Ok((a, n))
}

/// Which checkpoints `em learners` looks at.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum At {
    /// The latest of each seed, the default.
    #[default]
    Latest,
    /// These generations, in order.
    Gens(Vec<u32>),
    /// Every checkpoint each seed has.
    All,
}

impl At {
    /// "all", or generations separated by commas.
    pub fn parse(s: &str) -> Result<At, String> {
        if s.trim() == "all" {
            return Ok(At::All);
        }
        let mut g = s.split(',').map(|x| x.trim().parse::<u32>().map_err(|_| format!("--at: cannot read '{x}'. Give generations such as 100,500,1000, or all"))).collect::<Result<Vec<_>, _>>()?;
        g.sort_unstable();
        g.dedup();
        Ok(At::Gens(g))
    }
}

pub struct LearnersOpt {
    pub threshold: f64,
    pub home: bool,
    pub versions: Vec<u32>,
    pub threads: usize,
    pub quiet: bool,
    /// Checkpoints to test. Anything but `Latest` reports each cell
    /// generation by generation, and how each seed's verdict moves.
    pub at: At,
    /// Give the home test a life where cues can lie.
    pub cue_reliability: Option<f64>,
    /// Add the home test's lives with a switch, and its verdict for the
    /// run's own world.
    pub switch: bool,
    /// The verdict the tables and the headline counts lead with.
    pub lead: Lead,
    /// Keep each run's predators in the home lives and the probe arenas.
    pub predators: bool,
}

/// How one yes-or-no measure moves through a seed's checkpoints, counted
/// over seeds. `seqs` holds each seed's (generation, verdict) in order.
fn trajectory(seqs: &[Vec<(u32, bool)>]) -> Value {
    let (mut ever, mut last, mut lost, mut kept, mut flips) = (0, 0, 0, 0, 0);
    let mut firsts = Vec::new();
    for seq in seqs.iter().filter(|s| !s.is_empty()) {
        let end = seq[seq.len() - 1].1;
        last += end as usize;
        if seq.windows(2).filter(|w| w[0].1 != w[1].1).count() >= 2 {
            flips += 1;
        }
        if let Some(i) = seq.iter().position(|x| x.1) {
            ever += 1;
            firsts.push(seq[i].0);
            kept += seq[i..].iter().all(|x| x.1) as usize;
            lost += !end as usize;
        }
    }
    firsts.sort_unstable();
    json!({
        "seeds": seqs.iter().filter(|s| !s.is_empty()).count(), "ever": ever, "at_last": last, "lost_by_last": lost, "kept_once_found": kept,
        "changed_twice_or_more": flips, "first_generation_median": firsts.get(firsts.len().saturating_sub(1) / 2).copied().filter(|_| !firsts.is_empty()), "first_generations": firsts,
    })
}

/// `em learners`: for a run folder or a sweep manifest, each seed's learning
/// index from the logs, and optionally the home test and the probe scores of
/// its final population, with counts per cell.
pub fn learners(target: &Path, o: &LearnersOpt) -> Result<(Value, String), String> {
    let mut groups = Vec::new();
    let source;
    if target.extension().is_some_and(|e| e == "json") {
        let sweep: em_engine::sweep::Sweep = serde_json::from_str(&std::fs::read_to_string(target).map_err(|e| format!("{}: {e}", target.display()))?).map_err(|e| format!("{}: {e}", target.display()))?;
        source = sweep.name.clone();
        for c in &sweep.cells {
            let dir = em_engine::sweep::cell_dir(target, &c.run_dir);
            let seeds = runner::load_run(&dir).map(|(_, m)| m.seeds).unwrap_or_else(|_| (0..sweep.seeds).collect());
            groups.push(Group { cell: Some(c.index), settings: json!(c.settings), dir, seeds });
        }
    } else {
        let (_, m) = runner::load_run(target)?;
        source = m.name.clone();
        groups.push(Group { cell: None, settings: json!({}), dir: target.to_path_buf(), seeds: m.seeds.clone() });
    }
    let heavy = o.home || !o.versions.is_empty();
    let timed = o.at != At::Latest;
    if timed && !heavy {
        return Err("--at needs --home or --score: the run index comes from the logs and does not change with the checkpoint".into());
    }
    // One job per seed and checkpoint, the checkpoints of a seed in order.
    let mut jobs: Vec<(usize, u32, Option<u32>)> = Vec::new();
    for (g, gr) in groups.iter().enumerate() {
        for &s in &gr.seeds {
            match &o.at {
                At::Latest => jobs.push((g, s, None)),
                At::Gens(v) => jobs.extend(v.iter().map(|&x| (g, s, Some(x)))),
                At::All => jobs.extend(checkpoint_gens(&gr.dir, s).into_iter().map(|x| (g, s, Some(x)))),
            }
        }
    }
    let ho = |generation: Option<u32>| HomeOpt { bites: None, generation, cue_reliability: o.cue_reliability, switch: o.switch, parts: false, lead: o.lead, predators: o.predators };
    let (lead, other) = (o.lead, o.lead.other());
    let done = std::sync::atomic::AtomicUsize::new(0);
    let rows = runner::parallel(jobs.len(), if heavy { o.threads } else { 1 }, |j| {
        let (g, seed, gen) = jobs[j];
        let dir = &groups[g].dir;
        let mut r = json!({ "seed": seed });
        if let Some(x) = gen {
            r["generation"] = json!(x);
        }
        if let Some(c) = groups[g].cell {
            r["cell"] = json!(c);
        }
        match run_index(dir, seed) {
            Some((idx, forage)) => {
                r["run_index"] = json!(idx);
                r["foraging_last5"] = json!(forage);
            }
            None => r["run_index"] = Value::Null,
        }
        if o.home {
            match home(dir, seed, &ho(gen)) {
                Ok((h, _)) => r["home"] = h["verdict"].clone(),
                Err(e) => r["home_error"] = json!(e),
            }
        }
        for &v in &o.versions {
            match score_with(dir, seed, v, gen, o.predators) {
                Ok(s) => r[format!("score_v{v}")] = s["score"]["index_mean"].clone(),
                Err(e) => r[format!("score_v{v}_error")] = json!(e),
            }
        }
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if heavy && !o.quiet && (k % 10 == 0 || k == jobs.len()) {
            eprintln!("{k} of {} populations done", jobs.len());
        }
        r
    });
    // Seeds with no index: not probed yet, or a log that cannot be read.
    let no_index = || {
        let mut v: Vec<(usize, u32)> = rows.iter().zip(&jobs).filter(|(r, _)| r["run_index"].is_null()).map(|(_, j)| (j.0, j.1)).collect();
        v.dedup();
        v.into_iter().map(|(g, seed)| (groups[g].cell, groups[g].dir.clone(), seed)).collect::<Vec<_>>()
    };
    let t = o.threshold;
    let count = |rs: &[&Value], f: &dyn Fn(&Value) -> bool| rs.iter().filter(|r| f(r)).count();
    let num = |r: &Value, k: &str| r[k].as_f64();
    let flag = |r: &Value, k: &str| r["home"][k] == true;
    let summarise = |rs: &[&Value]| {
        let idx: Vec<f64> = rs.iter().filter_map(|r| num(r, "run_index")).collect();
        let mut s = json!({
            "seeds": rs.len(), "seeds_with_index": idx.len(),
            "learners": idx.iter().filter(|&&x| x > t).count(), "wrong_way": idx.iter().filter(|&&x| x < -t).count(),
            "index_mean": if idx.is_empty() { Value::Null } else { json!(idx.iter().sum::<f64>() / idx.len() as f64) },
            "index_max": idx.iter().copied().reduce(f64::max),
        });
        if o.home {
            let cue: Vec<&Value> = rs.iter().copied().filter(|r| flag(r, "chooses_by_cue")).collect();
            let neither: Vec<&Value> = rs.iter().copied().filter(|r| r.get("home").is_some() && !flag(r, "learns_at_home")).collect();
            // The same counts by the stricter verdict.
            let home_strict = |r: &Value| flag(r, "chooses_by_cue_strict") || flag(r, "eats_well");
            let strict: Vec<&Value> = rs.iter().copied().filter(|r| flag(r, "chooses_by_cue_strict")).collect();
            let neither_strict: Vec<&Value> = rs.iter().copied().filter(|r| r.get("home").is_some() && !home_strict(r)).collect();
            s["home"] = json!({
                "chooses_by_cue": cue.len(), "chooses_by_cue_strict": strict.len(), "eats_well": count(rs, &|r| flag(r, "eats_well")), "learns_at_home": count(rs, &|r| flag(r, "learns_at_home")),
                "neither": neither.len(), "cue_and_gains_from_plasticity": count(&cue, &|r| flag(r, "gains_from_plasticity")),
                "index_learners_that_learn_at_home": count(rs, &|r| num(r, "run_index").is_some_and(|x| x > t) && flag(r, "learns_at_home")),
                "learns_at_home_strict": count(rs, &home_strict), "neither_strict": neither_strict.len(),
                "cue_strict_and_gains_from_plasticity": count(&strict, &|r| flag(r, "gains_from_plasticity")),
                "index_learners_that_learn_at_home_strict": count(rs, &|r| num(r, "run_index").is_some_and(|x| x > t) && home_strict(r)),
            });
            // The headline counts, by the lead verdict, under one name.
            s["home"]["headline"] = json!({ "verdict": lead.name(), "chooses_by_cue": s["home"][lead.field()], "neither": s["home"][lead.of("neither")], "learns_at_home": s["home"][lead.of("learns_at_home")] });
            if o.cue_reliability.is_some() {
                s["home"]["follows_cue"] = json!(count(rs, &|r| flag(r, "follows_cue")));
            }
            if o.switch {
                for k in ["learns_after_switch", "chooses_by_cue_in_own_world", "eats_well_in_own_world", "learns_in_own_world", "learns_after_switch_strict", "chooses_by_cue_in_own_world_strict"] {
                    s["home"][k] = json!(count(rs, &|r| flag(r, k)));
                }
                s["home"]["own_world_neither"] = json!(count(rs, &|r| r.get("home").is_some() && !flag(r, "learns_in_own_world")));
                s["home"]["own_world_neither_strict"] = json!(count(rs, &|r| r.get("home").is_some() && !(flag(r, "chooses_by_cue_in_own_world_strict") || flag(r, "eats_well_in_own_world"))));
                s["home"]["learns_in_own_world_strict"] = json!(count(rs, &|r| flag(r, "chooses_by_cue_in_own_world_strict") || flag(r, "eats_well_in_own_world")));
                // Where plasticity's gain comes from, over the populations
                // that gain more than GAIN_NET from it in the usual lives.
                let users: Vec<&Value> = rs.iter().copied().filter(|r| flag(r, "gains_from_plasticity")).collect();
                s["home"]["gain_by_part_median"] = gain_by_part_medians(&users);
            }
            for &v in &o.versions {
                let k = format!("score_v{v}");
                let hit = |r: &Value| num(r, &k).is_some_and(|x| x > t);
                s["home"][format!("v{v}_finds_cue_choosers")] = json!(count(&cue, &hit));
                s["home"][format!("v{v}_finds_strict_cue_choosers")] = json!(count(&cue, &|r| hit(r) && flag(r, "chooses_by_cue_strict")));
                s["home"][format!("v{v}_flags_neither")] = json!(count(&neither, &hit));
                s["home"][format!("v{v}_flags_neither_strict")] = json!(count(&neither_strict, &hit));
            }
        }
        for &v in &o.versions {
            let k = format!("score_v{v}");
            s[format!("v{v}")] = json!({ "learners": count(rs, &|r| num(r, &k).is_some_and(|x| x > t)), "wrong_way": count(rs, &|r| num(r, &k).is_some_and(|x| x < -t)) });
        }
        s
    };
    let u = |v: &Value| v.as_u64().map(|x| x.to_string()).unwrap_or("-".into());
    let set_text = |gr: &Group| gr.settings.as_object().map(|m| m.iter().map(|(k, v)| format!("{}={}", k.rsplit('.').next().unwrap_or(k), v.as_str().unwrap_or(""))).collect::<Vec<_>>().join(" ")).unwrap_or_default();
    let home_rules = || {
        if !o.home {
            return Value::Null;
        }
        let mut r = json!({ "lead": format!("The tables and the headline counts lead with the {} verdict, {}. The other verdict is beside it, and both are in every count under the names they always had.", lead.name(), lead.rule()), "chooses_by_cue": format!("approach share to good food in the second half of life > {CUE_SHARE} in the worse world"), "chooses_by_cue_strict": format!("the same share > {CUE_SHARE_STRICT}, a level that at most 1 in 40 evolved reflex populations passed in worlds where the good food changes, and a reflex brain cannot learn"), "eats_well": format!("good minus bad bites per creature > {EATS_NET} in the worse world"), "gains_from_plasticity": format!("net bites lost with plasticity off > {GAIN_NET}") });
        if let Some(c) = o.cue_reliability {
            r["cue_reliability"] = json!(c);
            r["follows_cue"] = json!(format!("approach share to food showing the good cue in the second half of life > {CUE_SHARE} in the worse world"));
        }
        if o.switch {
            r["learns_after_switch"] = json!(format!("in lives where the good food changes after the early part, approach share to the new good food in the second half of life > {CUE_SHARE} in the worse world"));
            r["own_world"] = json!(format!("each world's usual life weighted by the run's reliability and its switch lives by the rest. Chooses by cue when that share > {CUE_SHARE}, eats well when that net > {EATS_NET}, in the worse world"));
        }
        r
    };
    if timed {
        // Each measure as a yes or no for one population at one checkpoint.
        let mut measures: Vec<(String, Box<dyn Fn(&Value) -> bool + '_>)> = Vec::new();
        if o.home {
            for k in ["chooses_by_cue", "chooses_by_cue_strict", "eats_well", "learns_at_home"] {
                measures.push((k.into(), Box::new(move |r: &Value| r["home"][k] == true)));
            }
            if o.cue_reliability.is_some() {
                measures.push(("follows_cue".into(), Box::new(|r: &Value| r["home"]["follows_cue"] == true)));
            }
            if o.switch {
                for k in ["learns_after_switch", "chooses_by_cue_in_own_world"] {
                    measures.push((k.into(), Box::new(move |r: &Value| r["home"][k] == true)));
                }
            }
        }
        for &v in &o.versions {
            let k = format!("score_v{v}");
            measures.push((format!("v{v}_learner"), Box::new(move |r: &Value| r[&k].as_f64().is_some_and(|x| x > t))));
        }
        let rows_of = |gs: &[usize], keep: &dyn Fn(&(usize, u32, Option<u32>)) -> bool| -> Vec<&Value> { rows.iter().zip(&jobs).filter(|(_, j)| gs.contains(&j.0) && keep(j)).map(|(r, _)| r).collect() };
        let by_gen = |gs: &[usize]| -> Vec<Value> {
            let mut gens: Vec<u32> = jobs.iter().filter(|j| gs.contains(&j.0)).filter_map(|j| j.2).collect();
            gens.sort_unstable();
            gens.dedup();
            gens.iter()
                .map(|&x| {
                    let mut s = summarise(&rows_of(gs, &|j| j.2 == Some(x)));
                    s["generation"] = json!(x);
                    s
                })
                .collect()
        };
        let traj = |gs: &[usize]| -> Value {
            let mut m = serde_json::Map::new();
            for (name, f) in &measures {
                let seqs: Vec<Vec<(u32, bool)>> = gs.iter().flat_map(|&g| groups[g].seeds.iter().map(move |&seed| (g, seed))).map(|(g, seed)| rows.iter().zip(&jobs).filter(|(_, j)| j.0 == g && j.1 == seed).map(|(r, j)| (j.2.unwrap_or(0), f(r))).collect()).collect();
                m.insert(name.clone(), trajectory(&seqs));
            }
            Value::Object(m)
        };
        let mut head = format!("{:>4}  {:<40} {:>6} {:>5}", "cell", "settings", "gen", "seeds");
        if o.home {
            head += &format!(" {:>7} {:>7} {:>6} {:>8}", "cue", other.name(), "eats", "neither");
            if o.cue_reliability.is_some() {
                head += &format!(" {:>8}", "follows");
            }
            if o.switch {
                head += &format!(" {:>8} {:>8} {:>8} {:>8}", "switch", "own cue", "own eats", "own none");
            }
        }
        for &v in &o.versions {
            head += &format!(" {:>7}", format!("v{v}>{t}"));
        }
        let lying = o.cue_reliability.map(|r| format!(" Each life has {:.0}% of food paying what its cue says. Follows = goes to the good cue anyway.", 100.0 * r)).unwrap_or_default();
        let mut text = format!("{source}: the home test and probes at each checkpoint, counted in populations.{lying}
{head}
");
        let block = |text: &mut String, label: &str, set: &str, gens: &[Value], tr: &Value| {
            for (i, s) in gens.iter().enumerate() {
                let (a, b) = if i == 0 { (label, set) } else { ("", "") };
                let mut line = format!("{a:>4}  {b:<40} {:>6} {:>5}", u(&s["generation"]), u(&s["seeds"]));
                if o.home {
                    line += &format!(" {:>7} {:>7} {:>6} {:>8}", u(&s["home"][lead.field()]), u(&s["home"][other.field()]), u(&s["home"]["eats_well"]), u(&s["home"][lead.of("neither")]));
                    if o.cue_reliability.is_some() {
                        line += &format!(" {:>8}", u(&s["home"]["follows_cue"]));
                    }
                    if o.switch {
                        line += &format!(" {:>8} {:>8} {:>8} {:>8}", u(&s["home"][lead.of("learns_after_switch")]), u(&s["home"][lead.of("chooses_by_cue_in_own_world")]), u(&s["home"]["eats_well_in_own_world"]), u(&s["home"][lead.of("own_world_neither")]));
                    }
                }
                for &v in &o.versions {
                    line += &format!(" {:>7}", u(&s[format!("v{v}")]["learners"]));
                }
                *text += &line;
                *text += "\n";
            }
            for (name, m) in tr.as_object().into_iter().flatten() {
                *text += &format!(
                    "      {name}: ever {}, at the last {}, lost by the last {}, kept once found {}, changed twice or more {}, median first generation {}\n",
                    u(&m["ever"]), u(&m["at_last"]), u(&m["lost_by_last"]), u(&m["kept_once_found"]), u(&m["changed_twice_or_more"]), u(&m["first_generation_median"])
                );
            }
        };
        let mut cells = Vec::new();
        for (g, gr) in groups.iter().enumerate() {
            let (gens, tr) = (by_gen(&[g]), traj(&[g]));
            block(&mut text, &gr.cell.map(|c| c.to_string()).unwrap_or("-".into()), &set_text(gr), &gens, &tr);
            let mut c = json!({ "settings": gr.settings, "run_dir": gr.dir.display().to_string(), "by_generation": gens, "trajectory": tr });
            if let Some(i) = gr.cell {
                c["cell"] = json!(i);
            }
            cells.push(c);
        }
        let everything: Vec<usize> = (0..groups.len()).collect();
        let (gens, tr) = (by_gen(&everything), traj(&everything));
        if groups.len() > 1 {
            block(&mut text, "all", "", &gens, &tr);
        }
        let at = match &o.at {
            At::Gens(v) => json!(v),
            _ => json!("all"),
        };
        let mut v = json!({ "source": source, "threshold": t, "lead": lead.name(), "at": at, "home_rules": home_rules(), "cells": cells, "all": { "by_generation": gens, "trajectory": tr }, "seeds": rows });
        let mut text = text.trim_end().to_string();
        say_unreadable(&mut v, &mut text, no_index());
        return Ok((v, text));
    }
    let mut cells = Vec::new();
    let mut text = format!("{source}: learners are populations with index above {t}, wrong way below -{t}. Run index = the run's own probe, mean over its last tenth.\n");
    let mut head = format!("{:>4}  {:<40} {:>5} {:>8} {:>6}", "cell", "settings", "seeds", "learners", "wrong");
    if o.home {
        head += &format!(" {:>7} {:>7} {:>6} {:>8}", "cue", other.name(), "eats", "neither");
        if o.cue_reliability.is_some() {
            head += &format!(" {:>8}", "follows");
        }
        if o.switch {
            head += &format!(" {:>8} {:>8} {:>8} {:>8}", "switch", "own cue", "own eats", "own none");
        }
    }
    for &v in &o.versions {
        head += &format!(" {:>7}", format!("v{v}>{t}"));
    }
    text += &head;
    text += "\n";
    for (g, gr) in groups.iter().enumerate() {
        let rs: Vec<&Value> = rows.iter().zip(&jobs).filter(|(_, j)| j.0 == g).map(|(r, _)| r).collect();
        let s = summarise(&rs);
        let set = set_text(gr);
        let mut line = format!("{:>4}  {:<40} {:>5} {:>8} {:>6}", gr.cell.map(|c| c.to_string()).unwrap_or("-".into()), set, u(&s["seeds"]), u(&s["learners"]), u(&s["wrong_way"]));
        if o.home {
            line += &format!(" {:>7} {:>7} {:>6} {:>8}", u(&s["home"][lead.field()]), u(&s["home"][other.field()]), u(&s["home"]["eats_well"]), u(&s["home"][lead.of("neither")]));
            if o.cue_reliability.is_some() {
                line += &format!(" {:>8}", u(&s["home"]["follows_cue"]));
            }
            if o.switch {
                line += &format!(" {:>8} {:>8} {:>8} {:>8}", u(&s["home"][lead.of("learns_after_switch")]), u(&s["home"][lead.of("chooses_by_cue_in_own_world")]), u(&s["home"]["eats_well_in_own_world"]), u(&s["home"][lead.of("own_world_neither")]));
            }
        }
        for &v in &o.versions {
            line += &format!(" {:>7}", u(&s[format!("v{v}")]["learners"]));
        }
        text += &line;
        text += "\n";
        let mut c = json!({ "settings": gr.settings, "run_dir": gr.dir.display().to_string() });
        if let Some(i) = gr.cell {
            c["cell"] = json!(i);
        }
        if let (Some(a), Some(b)) = (c.as_object_mut(), s.as_object()) {
            a.extend(b.clone());
        }
        cells.push(c);
    }
    let all: Vec<&Value> = rows.iter().collect();
    let total = summarise(&all);
    text += &format!("all: {} populations, {} learners, {} wrong way", total["seeds"], total["learners"], total["wrong_way"]);
    if o.home {
        text += &format!(", {} choose by cue at home by {} ({} by {}), {} pass neither home measure", total["home"][lead.field()], lead.rule(), total["home"][other.field()], other.rule(), total["home"][lead.of("neither")]);
        if o.cue_reliability.is_some() {
            text += &format!(", {} follow the cue when it can lie", total["home"]["follows_cue"]);
        }
        if o.switch {
            text += &format!(", {} choose by cue after a switch, {} choose by cue and {} learn in their own world", total["home"][lead.of("learns_after_switch")], total["home"][lead.of("chooses_by_cue_in_own_world")], total["home"][lead.of("learns_in_own_world")]);
        }
        for &v in &o.versions {
            let found = if lead == Lead::Strict { format!("v{v}_finds_strict_cue_choosers") } else { format!("v{v}_finds_cue_choosers") };
            text += &format!("\n  v{v} finds {} of {} cue-choosers and flags {} of {} that pass neither", total["home"][found], total["home"][lead.field()], total["home"][lead.of(&format!("v{v}_flags_neither"))], total["home"][lead.of("neither")]);
        }
        if o.switch {
            // Where plasticity's gain comes from, cell by cell.
            let x = |v: &Value| v.as_f64().map(|x| format!("{x:+.2}")).unwrap_or("-".into());
            text += &format!("\n\nGain from plasticity by part of life, net bites per creature, median over the populations that gain more than {GAIN_NET} in the usual lives.\nPreferred = the food the population goes for with plasticity off. 1st/2nd = half of life. The switch comes in the first half.\n{:>4}  {:<40} {:>5} {:>17} {:>17} {:>17} {:>17}\n", "cell", "settings", "pops", "usual, preferred", "usual, other", "switch, preferred", "switch, other");
            let mut line = |label: String, set: String, m: &Value| {
                text += &format!("{label:>4}  {set:<40} {:>5}", u(&m["populations"]));
                for k in ["usual_preferred", "usual_other", "switch_preferred", "switch_other"] {
                    text += &format!(" {:>8}/{:<8}", x(&m[k]["gain_first_half"]), x(&m[k]["gain_second_half"]));
                }
                text += "\n";
            };
            for (g, gr) in groups.iter().enumerate() {
                let rs: Vec<&Value> = rows.iter().zip(&jobs).filter(|(_, j)| j.0 == g).map(|(r, _)| r).collect();
                line(gr.cell.map(|c| c.to_string()).unwrap_or("-".into()), set_text(gr), &summarise(&rs)["home"]["gain_by_part_median"]);
            }
            line("all".into(), String::new(), &total["home"]["gain_by_part_median"]);
            text = text.trim_end().to_string();
        }
    }
    let mut v = json!({
        "source": source, "threshold": t, "lead": lead.name(),
        "home_rules": home_rules(),
        "cells": cells, "all": total, "seeds": rows,
    });
    say_unreadable(&mut v, &mut text, no_index());
    Ok((v, text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use em_engine::runner::Options;

    /// A tiny insect-style run with checkpoints at 4, 8 and 12.
    fn tiny() -> PathBuf {
        let cfg = Config::from_yaml(
            "
name: home-time-test
world: { size: [32, 32], food_count: 96, fixity: 0.5 }
population: 48
lifetime_ticks: 200
generations: 12
brain: { architecture: insect, max_hidden: 8 }
log: { checkpoint_every: 4, replay_every: 0 }
",
        )
        .unwrap();
        let out = std::env::temp_dir().join(format!("em-learners-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        runner::run_all(cfg, &out, &[0, 1], &Options { threads: 2, ..Default::default() }).unwrap().0
    }

    #[test]
    fn home_through_time_and_with_lying_cues() {
        let dir = tiny();
        assert_eq!(checkpoint_gens(&dir, 0), vec![4, 8, 12]);
        // The default is the latest checkpoint, and naming it changes nothing.
        let (latest, _) = home(&dir, 0, &HomeOpt::default()).unwrap();
        let (named, _) = home(&dir, 0, &HomeOpt { generation: Some(12), ..Default::default() }).unwrap();
        assert_eq!(latest, named);
        let (early, _) = home(&dir, 0, &HomeOpt { generation: Some(4), ..Default::default() }).unwrap();
        assert_eq!(early["generation"], 4);
        assert!(home(&dir, 0, &HomeOpt { generation: Some(5), ..Default::default() }).is_err());
        // Honest cues through the new option: the same lives, and approaches
        // by cue equal approaches by payoff.
        let (honest, _) = home(&dir, 0, &HomeOpt { cue_reliability: Some(1.0), ..Default::default() }).unwrap();
        for (a, b) in latest["lives"].as_array().unwrap().iter().zip(honest["lives"].as_array().unwrap()) {
            for (k, v) in a.as_object().unwrap() {
                assert_eq!(&b[k], v, "{k}");
            }
            assert_eq!(b["cue_share_second_half"], b["approach_good_share_second_half"]);
        }
        assert_eq!(honest["verdict"]["follows_cue"], honest["verdict"]["chooses_by_cue"]);
        // The stricter verdict is the same share against a higher line, so
        // it can only take choosers away, and the old verdict is untouched.
        let share = honest["verdict"]["worst_approach_share"].as_f64().unwrap();
        assert_eq!(honest["verdict"]["chooses_by_cue"], share > CUE_SHARE);
        assert_eq!(honest["verdict"]["chooses_by_cue_strict"], share > CUE_SHARE_STRICT);
        assert!(CUE_SHARE == 0.5 && CUE_SHARE_STRICT == 0.6 && EATS_NET == 3.0 && GAIN_NET == 3.0, "saved results depend on the old thresholds");
        assert!(latest["verdict"].get("follows_cue").is_none() && latest.get("cue_reliability").is_none());
        // Lives with a switch leave the usual verdict alone. The tiny run
        // has reliability 1.0, so its own world is the usual life.
        let (sw, _) = home(&dir, 0, &HomeOpt { switch: true, ..Default::default() }).unwrap();
        let usual = latest["verdict"].as_object().unwrap();
        for (k, v) in usual {
            assert_eq!(&sw["verdict"][k], v, "{k}");
        }
        assert_eq!(sw["lives"].as_array().unwrap().len(), 2 * latest["lives"].as_array().unwrap().len());
        assert!(sw["lives"].as_array().unwrap().iter().filter(|l| l["switch"] == true).all(|l| l["early_good_type"] != l["good_type"]));
        assert_eq!(sw["verdict"]["own_world_share"], sw["verdict"]["worst_approach_share"]);
        assert_eq!(sw["verdict"]["chooses_by_cue_in_own_world"], sw["verdict"]["chooses_by_cue"]);
        assert_eq!(sw["verdict"]["eats_well_in_own_world"], sw["verdict"]["eats_well"]);
        // The breakdown of the gain from plasticity: the usual lives' halves
        // add up to the usual gain.
        let g = &sw["verdict"]["gain_by_part"];
        let half = |k: &str, h: &str| g[k][h].as_f64().unwrap();
        let total = half("usual_preferred", "gain_first_half") + half("usual_preferred", "gain_second_half") + half("usual_other", "gain_first_half") + half("usual_other", "gain_second_half");
        assert!((total / 2.0 - sw["verdict"]["plasticity_gain"].as_f64().unwrap()).abs() < 1e-9);
        // Every checkpoint through em learners: one row per seed and
        // checkpoint, and the last checkpoint agrees with the default.
        let o = |at| LearnersOpt { threshold: 0.1, home: true, versions: vec![], threads: 2, quiet: true, at, cue_reliability: None, switch: false, lead: Lead::Strict, predators: false };
        let (now, _) = learners(&dir, &o(At::Latest)).unwrap();
        let (all, _) = learners(&dir, &o(At::All)).unwrap();
        assert_eq!(all["seeds"].as_array().unwrap().len(), 6);
        let gens = all["cells"][0]["by_generation"].as_array().unwrap();
        assert_eq!(gens.iter().map(|g| g["generation"].as_u64().unwrap()).collect::<Vec<_>>(), vec![4, 8, 12]);
        assert_eq!(gens[2]["home"], now["cells"][0]["home"]);
        let tr = &all["cells"][0]["trajectory"]["chooses_by_cue"];
        assert_eq!(tr["at_last"], now["cells"][0]["home"]["chooses_by_cue"]);
        // The stricter count is beside the old one, never above it, and has
        // a trajectory of its own.
        let (old, strict) = (now["cells"][0]["home"]["chooses_by_cue"].as_u64().unwrap(), now["cells"][0]["home"]["chooses_by_cue_strict"].as_u64().unwrap());
        assert!(strict <= old && now["home_rules"]["chooses_by_cue_strict"].as_str().unwrap().contains("0.6"));
        assert_eq!(all["cells"][0]["trajectory"]["chooses_by_cue_strict"]["at_last"].as_u64(), Some(strict));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// `--predators`: a test keeps the run's own predators only when asked.
    /// With them, the home life of a generation the run lived is that very
    /// generation, bite for bite. Without them nothing has moved.
    #[test]
    fn tests_keep_the_runs_predators_only_when_asked() {
        let out = std::env::temp_dir().join(format!("em-keep-predators-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let yaml = |name: &str, predators: &str| format!("
name: {name}
world: {{ size: [32, 32], food_count: 96 }}
population: 64
lifetime_ticks: 200
generations: 12
brain: {{ architecture: recurrent, max_hidden: 6 }}
body: {{ social_vision: true }}
predators: {predators}
genome: {{ mutation_sigma: 0.05 }}
log: {{ checkpoint_every: 4, replay_every: 0 }}
");
        let make = |name: &str, predators: &str| runner::run_all(Config::from_yaml(&yaml(name, predators)).unwrap(), &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
        let at = |predators: bool| HomeOpt { generation: Some(8), predators, ..Default::default() };
        let logged = |dir: &Path, col: &str| store::read_cols(&runner::seed_dir(dir, 0).join("generations.parquet"), &[col]).unwrap().remove(0);
        // The home life with the good food the run itself had in generation 8.
        let own_life = |dir: &Path, v: &Value| {
            let good = logged(dir, "good_type_late")[8];
            v["lives"].as_array().unwrap().iter().find(|l| l["lesion"] == "intact" && l["good_type"].as_f64() == Some(good)).unwrap().clone()
        };

        // Predators with brains, bred between generations.
        let bred = make("keep-bred", "{ count: 5, evolved: true }");
        let (plain, _) = home(&bred, 0, &at(false)).unwrap();
        let (kept, text) = home(&bred, 0, &at(true)).unwrap();
        assert!(plain.get("predators").is_none() && text.starts_with("with the run's 5 bred predators kept"));
        assert_eq!((kept["predators"]["kind"].as_str(), kept["predators"]["at_home"].as_u64()), (Some("bred"), Some(5)));
        // Kept, the life is the run's own generation 8. Not kept, the
        // predators have the genomes of generation 0, and it is another life.
        let bites = logged(&bred, "mean_good_bites")[8];
        assert_eq!(own_life(&bred, &kept)["good_bites"].as_f64(), Some(bites), "the home life with the run's predators is the run's own generation");
        assert_ne!(own_life(&bred, &plain)["good_bites"].as_f64(), Some(bites));
        assert_eq!(home(&bred, 0, &at(true)).unwrap().0, kept, "the same test twice");
        // The probe with the run's predators in its arena, and without.
        let plain_score = score(&bred, 0, 2, None).unwrap();
        assert_eq!(score_with(&bred, 0, 2, None, false).unwrap(), plain_score);
        let with = score_with(&bred, 0, 2, None, true).unwrap();
        assert_eq!(with, score_with(&bred, 0, 2, None, true).unwrap());
        let p = &with["predators"];
        // The arena is far larger than the home world, so it holds more of them.
        assert!(p["kind"] == "bred" && p["at_home"] == 5 && p["in_arena"].as_u64().unwrap() > 5, "{p}");
        assert!(plain_score.get("predators").is_none() && with["score"]["choice_rate"].as_f64().unwrap() <= 1.0);
        assert!(score_with(&bred, 0, 1, None, true).unwrap_err().contains("second learning probe"));

        // Scripted predators are in every home life already.
        let scripted = make("keep-scripted", "{ count: 5 }");
        let (a, _) = home(&scripted, 0, &at(false)).unwrap();
        let (b, _) = home(&scripted, 0, &at(true)).unwrap();
        assert_eq!((a["lives"].clone(), b["predators"]["kind"].as_str()), (b["lives"].clone(), Some("scripted")));
        assert_eq!(own_life(&scripted, &a)["good_bites"].as_f64(), Some(logged(&scripted, "mean_good_bites")[8]));
        assert!(score_with(&scripted, 0, 2, None, true).unwrap()["predators"]["caught"].is_u64());

        // A run with no predators has none to keep.
        let none = make("keep-none", "{ count: 0 }");
        assert!(home(&none, 0, &at(true)).unwrap_err().contains("no predators"));

        // Predators that live in the world. Each test life is the epoch
        // after the checkpoint, from the saved world with everything in it.
        let eco = Config::from_yaml("name: keep-living\nmode: ecological\nworld: { size: [32, 32], food_count: 140, regrow_ticks: 50 }\npopulation: 128\nlifetime_ticks: 200\ngenerations: 9\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\nbody: { social_vision: true }\npredators: { count: 6, living: { slots: 24, architecture: reflex, start_energy: 20, catch_energy: 12, reproduce_at: 30, child_energy: 14 } }\nbrain: { architecture: recurrent, max_hidden: 6 }\ngenome: { mutation_sigma: 0.05 }\nlog: { checkpoint_every: 3, replay_every: 0 }\n").unwrap();
        let living = runner::run_all(eco, &out, &[0], &Options { threads: 2, ..Default::default() }).unwrap().0;
        let o = HomeOpt { generation: Some(6), predators: true, ..Default::default() };
        let (v, _) = home(&living, 0, &o).unwrap();
        assert_eq!(v["predators"]["kind"], "living");
        assert_eq!(v["predators"]["at_home"].as_f64(), Some(logged(&living, "predators_alive")[5]), "the predators alive when epoch 5 ended");
        assert_eq!(home(&living, 0, &o).unwrap().0, v, "the same saved world twice");
        assert!(v["lives"].as_array().unwrap().iter().all(|l| l["good_bites"].as_f64().unwrap() + l["bad_bites"].as_f64().unwrap() > 0.0));
        // The probe with living predators in its arena is left to a smoke
        // run. The arena of 128 creatures is a hundred times the area of
        // this small world, and so holds a hundred times its predators.
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn trajectories_count_finding_keeping_and_losing() {
        let s = |v: &[bool]| v.iter().enumerate().map(|(i, &b)| (100 * (i as u32 + 1), b)).collect::<Vec<_>>();
        let t = trajectory(&[s(&[false, true, true]), s(&[true, false, true]), s(&[false, true, false]), s(&[false, false, false]), vec![]]);
        assert_eq!(t["seeds"], 4);
        assert_eq!(t["ever"], 3);
        assert_eq!(t["at_last"], 2);
        assert_eq!(t["lost_by_last"], 1);
        assert_eq!(t["kept_once_found"], 1);
        assert_eq!(t["changed_twice_or_more"], 2);
        assert_eq!(t["first_generations"], json!([100, 200, 200]));
        assert_eq!(t["first_generation_median"], 200);
    }
}

/// Ranks from 1, with tied values sharing the mean of their ranks.
pub(crate) fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let mean = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = mean;
        }
        i = j + 1;
    }
    r
}

pub(crate) fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    if sxx == 0.0 || syy == 0.0 { f64::NAN } else { sxy / (sxx * syy).sqrt() }
}

/// Spearman rank correlation of two equal-length lists, with a two-sided p
/// value. The p value is exact (every ordering of the second list) up to 10
/// values, and from 200,000 fixed-seed random orderings above that.
pub fn spearman(x: &[f64], y: &[f64]) -> Result<(f64, f64, bool), String> {
    if x.len() != y.len() {
        return Err(format!("the two lists differ in length ({} and {})", x.len(), y.len()));
    }
    if x.len() < 3 {
        return Err("need at least 3 pairs".into());
    }
    let (rx, ry) = (ranks(x), ranks(y));
    let rho = pearson(&rx, &ry);
    if rho.is_nan() {
        return Err("one list has no spread, so its ranks are all tied".into());
    }
    let tol = 1e-12;
    let mut perm = ry.clone();
    let (mut hit, mut total) = (0u64, 0u64);
    let exact = x.len() <= 10;
    if exact {
        // Heap's algorithm over every ordering.
        let n = perm.len();
        let mut c = vec![0usize; n];
        let mut check = |p: &[f64]| {
            total += 1;
            if pearson(&rx, p).abs() >= rho.abs() - tol {
                hit += 1;
            }
        };
        check(&perm);
        let mut i = 0;
        while i < n {
            if c[i] < i {
                if i % 2 == 0 { perm.swap(0, i) } else { perm.swap(c[i], i) }
                check(&perm);
                c[i] += 1;
                i = 0;
            } else {
                c[i] = 0;
                i += 1;
            }
        }
    } else {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..200_000 {
            for i in (1..perm.len()).rev() {
                perm.swap(i, (next() % (i as u64 + 1)) as usize);
            }
            total += 1;
            if pearson(&rx, &perm).abs() >= rho.abs() - tol {
                hit += 1;
            }
        }
    }
    Ok((rho, hit as f64 / total as f64, exact))
}

/// Parse "1,2.5,3".
pub fn numbers(s: &str) -> Result<Vec<f64>, String> {
    s.split(',').map(|x| x.trim().parse::<f64>().map_err(|_| format!("'{x}' is not a number"))).collect()
}
