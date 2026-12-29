//! The gates the engine has to pass, as tests. The first four, with the
//! milestone labels they were set under:
//!
//!   M0.2  energy gained equals energy spent plus energy stored, every tick
//!   M0.3  foraging improves from random brains in at least 18 of 20 seeds
//!   M0.4  a rerun gives identical logs, on any thread count; a resumed run
//!         matches an uninterrupted one
//!   M2.1  the hand-coded agent passes the probe, the random agent scores at
//!         chance, and the reflex brain scores exactly zero

use em_engine::config::{Config, ARCHITECTURES};
use em_engine::runner::{self, Options};
use em_engine::session::{Action, Against, Check, Session};
use em_engine::{probe, store, Run};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn small(arch: &str) -> Config {
    Config::from_yaml(&format!(
        "
name: gate-{arch}
world: {{ size: [32, 32], food_count: 96, fixity: 0.5, reliability: 0.75 }}
population: 96
lifetime_ticks: 300
generations: 12
brain: {{ architecture: {arch}, max_hidden: 8, cost_per_neuron: 0.001, cost_per_synapse: 0.0001 }}
genome: {{ mutation_sigma: 0.05 }}
probes: [learning]
probe: {{ sample: 24, every_generations: 3 }}
log: {{ checkpoint_every: 4, replay_every: 6 }}
"
    ))
    .unwrap()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("em-gates-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Every reproducible output file under a run folder, with its bytes.
fn outputs(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, out);
            } else if p.file_name().unwrap() != "progress.json" {
                out.insert(p.strip_prefix(root).unwrap().display().to_string(), std::fs::read(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

fn assert_same(a: &BTreeMap<String, Vec<u8>>, b: &BTreeMap<String, Vec<u8>>, what: &str) {
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>(), "{what}: different files");
    for (name, bytes) in a {
        assert!(bytes == &b[name], "{what}: {name} differs");
    }
    assert!(a.keys().any(|k| k.ends_with("generations.parquet")) && a.keys().any(|k| k.ends_with("lineage.parquet")));
    assert!(a.keys().any(|k| k.ends_with(".ckpt")) && a.keys().any(|k| k.ends_with(".emr")));
}

#[test]
fn energy_balances_on_every_tick() {
    for arch in ARCHITECTURES {
        let mut run = Run::new(Arc::new(small(arch)), 3);
        for _ in 0..3 {
            run.begin_generation();
            let mut ticks = 0;
            while run.world.tick < run.world.lifetime {
                // Counted independently of the ledger, from the creatures.
                let before = run.world.total_energy();
                run.step();
                let l = run.world.ledger;
                let after = run.world.total_energy();
                assert!(l.balanced(), "{arch}: ledger does not add up at tick {ticks}: {l:?}");
                assert_eq!(l.stored_before, before, "{arch}: stored energy before tick {ticks}");
                assert_eq!(l.stored_after, after, "{arch}: stored energy after tick {ticks}");
                assert_eq!(l.gained, l.spent + (after - before), "{arch}: gained != spent + stored at tick {ticks}");
                ticks += 1;
            }
            assert!(run.world.total_gained > 0 && run.world.total_spent > 0, "{arch}: nothing happened");
            run.rank_by_energy();
            run.breed();
        }
    }
}

#[test]
fn same_config_and_seed_give_identical_bytes_on_any_thread_count() {
    for arch in ["recurrent", "insect"] {
        let cfg = small(arch);
        let seeds = [0, 1, 2, 3, 4, 5];
        let (a, b) = (tmp(&format!("det-a-{arch}")), tmp(&format!("det-b-{arch}")));
        let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
        let (db, _) = runner::run_all(cfg, &b, &seeds, &Options { threads: 5, ..Default::default() }).unwrap();
        assert_same(&outputs(&da), &outputs(&db), arch);
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }
}

#[test]
fn resumed_run_matches_uninterrupted_run() {
    for arch in ["recurrent", "plastic"] {
        let cfg = small(arch);
        let seeds = [0, 1];
        let (a, b) = (tmp(&format!("res-a-{arch}")), tmp(&format!("res-b-{arch}")));
        let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options::default()).unwrap();
        // Interrupted between checkpoints (they fall on 4 and 8), then
        // again, then finished.
        let (db, p) = runner::run_all(cfg, &b, &seeds, &Options { stop_at: Some(6), ..Default::default() }).unwrap();
        assert!(p.iter().all(|p| !p.complete && p.generation == 6));
        runner::resume(&db, &Options { stop_at: Some(9), ..Default::default() }).unwrap();
        let p = runner::resume(&db, &Options::default()).unwrap();
        assert!(p.iter().all(|p| p.complete));
        assert_same(&outputs(&da), &outputs(&db), arch);
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }
}

#[test]
fn foraging_improves_from_random_brains_in_18_of_20_seeds() {
    let cfg = Config::load(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../configs/forage-small.yaml"))).unwrap();
    let mut cfg = cfg;
    cfg.probes.clear();
    cfg.log.replay_every = 0;
    cfg.log.lineage = false;
    let cfg = Arc::new(cfg);
    let improved = runner::parallel(20, 0, |seed| {
        let mut run = Run::new(cfg.clone(), seed as u32);
        let mut foraging = Vec::new();
        for _ in 0..cfg.generations {
            run.begin_generation();
            run.run_life(None);
            foraging.push(run.stats((0.0, 0.0), None, None).foraging);
            run.rank_by_energy();
            run.breed();
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (first, last) = (mean(&foraging[..5]), mean(&foraging[foraging.len() - 5..]));
        eprintln!("seed {seed:2}: foraging {first:7.2} -> {last:7.2}");
        last > first + 1.0
    });
    let n = improved.iter().filter(|&&b| b).count();
    assert!(n >= 18, "foraging improved in only {n} of 20 seeds");
}

#[test]
fn learning_probe_is_calibrated() {
    let c = probe::calibrate(&small("recurrent"), 2048);
    assert_eq!(c.oracle.index_mean, 1.0, "the hand-coded agent must pass");
    assert!(c.random_at_chance, "random agents must score at chance: {c:?}");
    assert_eq!(c.reflex_max_abs_index, 0.0, "reflex brains must score zero");
    assert_eq!(c.reflex_max_abs_shift, 0.0, "reflex brains must score zero");
    assert!(c.pass);
}

#[test]
fn predators_catch_prey_and_the_books_still_balance() {
    let mut cfg = small("recurrent");
    cfg.name = "gate-predators".into();
    cfg.predators.count = 4;
    cfg.predators.confusion = 1.0;
    cfg.body.social_vision = true;
    cfg.brain.cost_per_neuron = 0.0;
    cfg.brain.cost_per_synapse = 0.0;
    cfg.validate().unwrap();
    let mut run = Run::new(Arc::new(cfg.clone()), 1);
    assert_eq!(run.brain.layout().obs, run.world.body.layout.len);
    assert_eq!(run.world.body.layout.len, 7 * 2 + 2 + 4 + 2 * 7, "two more values per ray");
    let (mut caught, mut seen_other, mut seen_pred) = (0, false, false);
    for _ in 0..2 {
        run.begin_generation();
        while run.world.tick < run.world.lifetime {
            let before = run.world.total_energy();
            run.step();
            let l = run.world.ledger;
            assert!(l.balanced(), "ledger does not add up: {l:?}");
            assert_eq!(l.stored_before, before);
            assert_eq!(l.stored_after, run.world.total_energy());
            let o = run.world.body.layout.clone();
            for &i in &run.world.live {
                let row = &run.world.obs[i as usize * o.len..(i as usize + 1) * o.len];
                seen_other |= row[o.others.unwrap()..o.predators.unwrap()].iter().any(|&v| v > 0.0);
                seen_pred |= row[o.predators.unwrap()..].iter().any(|&v| v > 0.0);
            }
        }
        caught += run.world.caught;
        run.rank_by_energy();
        run.breed();
    }
    assert!(caught > 0, "predators caught nothing");
    assert!(seen_other && seen_pred, "creatures must be able to see each other and predators");
    // And a whole run with predators repeats exactly.
    let (a, b) = (tmp("pred-a"), tmp("pred-b"));
    let (da, _) = runner::run_all(cfg.clone(), &a, &[0, 1], &Options { threads: 1, ..Default::default() }).unwrap();
    let (db, _) = runner::run_all(cfg, &b, &[0, 1], &Options { threads: 2, ..Default::default() }).unwrap();
    assert_same(&outputs(&da), &outputs(&db), "predators");
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn evolving_predators_and_ecological_replays_reproduce() {
    // Predators with brains, in an ecological world: the hardest case for
    // exact replay, because genomes, identities and two sets of brains all
    // change inside an epoch.
    let mut cfg = eco();
    cfg.name = "gate-coevolve".into();
    cfg.body.social_vision = true;
    cfg.predators.count = 4;
    cfg.predators.evolved = true;
    cfg.log.replay_every = 4;
    cfg.validate().unwrap();
    let (a, b) = (tmp("coev-a"), tmp("coev-b"));
    let (da, pa) = runner::run_all(cfg.clone(), &a, &[0, 1], &Options::default()).unwrap();
    assert!(pa.iter().all(|p| p.complete));
    let (db, _) = runner::run_all(cfg, &b, &[0, 1], &Options { stop_at: Some(5), ..Default::default() }).unwrap();
    runner::resume(&db, &Options::default()).unwrap();
    assert_same(&outputs(&da), &outputs(&db), "coevolution");
    // An ecological replay opens and matches the recorded run tick for tick.
    let replay = store::replay_path(&runner::seed_dir(&da, 0), 8);
    let mut s = Session::from_replay(&replay, None).unwrap();
    assert!(s.run.eco.is_some() && !s.run.pred_genomes.is_empty());
    s.seek(200);
    assert_eq!(s.check(), Check::Verified, "an ecological replay must match its recorded hashes");
    s.seek(60);
    let at_60 = s.run.world.digest();
    s.seek(150);
    s.seek(60);
    assert_eq!(s.run.world.digest(), at_60, "scrubbing an ecological replay must be exact");
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}

/// A life lived again from a checkpoint is the one the run lived. It is
/// checked against the log where the log has it, and says so where not.
#[test]
fn a_life_from_a_checkpoint_is_held_against_the_log() {
    let mut hunted = eco();
    hunted.name = "gate-relive-eco".into();
    hunted.body.social_vision = true;
    hunted.predators.count = 4;
    hunted.predators.evolved = true;
    hunted.log.replay_every = 3;
    let mut plain = small("recurrent");
    plain.log.checkpoint_every = 2;
    plain.log.replay_every = 2;
    for cfg in [plain, hunted] {
        let out = tmp(&format!("relive-{}", cfg.name));
        let (last, every) = (cfg.generations, cfg.log.checkpoint_every);
        let (dir, _) = runner::run_all(cfg, &out, &[0, 1], &Options::default()).unwrap();
        let sdir = runner::seed_dir(&dir, 0);
        for gen in [every, 2 * every] {
            let mut s = Session::from_checkpoint(&dir, 0, Some(gen), None).unwrap();
            assert!(s.is_relived() && s.run.gen == gen);
            assert_eq!(s.check(), Check::Relived(Against::NotYet));
            s.seek(100);
            let mut r = Session::from_replay(&store::replay_path(&sdir, gen), None).unwrap();
            r.seek(100);
            assert_eq!(s.run.world.digest(), r.run.world.digest(), "generation {gen} is another world than its replay");
            s.seek(s.lifetime());
            assert_eq!(s.check(), Check::Relived(Against::Same), "generation {gen}");
            // An intervention makes it a branch, and taking it back undoes that.
            s.seek(50);
            s.intervene(Action::DropFood { x: 1.0, y: 1.0, cue: 0 });
            assert_eq!(s.check(), Check::Branch(50));
            s.clear_interventions();
            assert_eq!(s.check(), Check::Relived(Against::Same));
        }
        // The one after the last is in the checkpoint only.
        let mut s = Session::from_checkpoint(&dir, 0, None, None).unwrap();
        s.seek(s.lifetime());
        assert_eq!((s.run.gen, s.check()), (last, Check::Relived(Against::NotLogged)));
        s.next_generation();
        assert!(!s.is_relived() && s.check() == Check::None);
        assert!(Session::from_checkpoint(&dir, 0, Some(1), None).err().unwrap().contains("no checkpoint at generation 1"));
        // The log of another seed is not this life, and a broken one is said.
        let log = sdir.join("generations.parquet");
        std::fs::copy(runner::seed_dir(&dir, 1).join("generations.parquet"), &log).unwrap();
        let mut s = Session::from_checkpoint(&dir, 0, Some(every), None).unwrap();
        s.seek(s.lifetime());
        assert_eq!(s.check(), Check::Relived(Against::Differs));
        std::fs::write(&log, "no").unwrap();
        assert_eq!(Session::from_checkpoint(&dir, 0, Some(every), None).unwrap().check(), Check::Relived(Against::NoLog));
        let _ = std::fs::remove_dir_all(&out);
    }
}

/// Every bite of a life is kept with who took it, also after going back in
/// time, and the shares made from them are those of the counts.
#[test]
fn bites_are_kept_by_tick_and_by_creature() {
    for cfg in [small("plastic"), eco()] {
        let mut s = Session::live(cfg, 3, None).unwrap();
        s.seek(120);
        s.seek(40);
        s.seek(s.lifetime());
        let w = &s.run.world;
        assert_eq!((s.bites_hist.len(), s.food_hist.len()), (s.lifetime() as usize + 1, s.lifetime() as usize + 1));
        assert_eq!(s.bites_hist.last(), Some(&w.eaten));
        assert!(w.eaten[0] > 50 && w.eaten[1] > 50, "too few bites to test with: {:?}", w.eaten);
        for slot in w.live.iter().map(|&i| i as usize) {
            let mine = |good| s.bites.iter().filter(|b| b.who == s.who(slot) && b.good == good).count() as u32;
            assert_eq!((mine(true), mine(false)), (w.good_bites[slot], w.bad_bites[slot]), "slot {slot}");
        }
        let t = s.lifetime();
        let (now, then) = (s.bites_hist[t as usize], s.bites_hist[t as usize - 60]);
        let (good, bad) = (now[0] - then[0], now[1] - then[1]);
        assert_eq!(s.good_share(t, 60, &[]), Some((good as f64 / (good + bad) as f64) as f32));
        // Someone who takes whatever comes: all the food there, at the start.
        let food = s.food_hist[0].unwrap();
        assert!((0.3..0.7).contains(&food), "{food}");
    }
}

/// A creature that bites, dies and is replaced within one tick keeps that
/// bite: the bites listed are all the bites the world counted.
#[test]
fn a_bite_in_a_creatures_last_tick_is_listed_when_its_slot_is_filled_again() {
    let cfg = Config::from_yaml(
        "
name: last-bite-test
mode: ecological
world: { size: [32, 32], food_count: 500, regrow_ticks: 20, fixity: 1.0 }
population: 48
lifetime_ticks: 400
generations: 1
brain: { architecture: reflex }
ecology: { reproduce_at: 40, child_energy: 20, max_age: 150 }
",
    )
    .unwrap();
    let mut s = Session::live(cfg, 0, None).unwrap();
    s.seek(s.lifetime());
    let listed = [true, false].map(|good| s.bites.iter().filter(|b| b.good == good).count() as u64);
    assert_eq!(listed, s.run.world.eaten, "good and bad bites");
}

/// Known counts of bites and a change of the good food at tick 40.
#[test]
fn a_share_of_bites_starts_again_when_the_good_food_changes() {
    let mut cfg = small("reflex");
    (cfg.lifetime_ticks, cfg.world.early_fraction, cfg.world.reliability) = (100, 0.4, 0.0);
    let mut s = Session::live(cfg, 1, None).unwrap();
    assert_ne!(s.run.world.good_early, s.run.world.good_late, "with no reliability the early food always lies");
    let changes = s.changes();
    assert_eq!(changes, [40]);
    // Two good bites a tick up to the change, and two bad ones from then on.
    s.bites_hist = (0..=100u64).map(|t| [2 * t.min(40), 2 * t.saturating_sub(40)]).collect();
    let share = |t| s.good_share(t, 20, &changes);
    assert_eq!((share(4), share(5), share(40)), (None, Some(1.0), Some(1.0)), "ten bites are the fewest");
    assert_eq!((share(44), share(45), share(100)), (None, Some(0.0), Some(0.0)), "no bite from before the change counts");
    assert_eq!(s.good_share(50, 20, &[]), Some(0.5), "without the change the window would mix them");
}

/// The instrument lives a life to its end, goes back and shows it again. What
/// it shows then is the same life, tick by tick, also with predators that
/// have brains, which hold a state of their own.
#[test]
fn a_life_shown_again_is_the_same_life() {
    let mut hunted = small("recurrent");
    hunted.body.social_vision = true;
    hunted.predators.count = 4;
    hunted.predators.evolved = true;
    let mut both = eco();
    both.brain.architecture = "recurrent".into();
    both.body.social_vision = true;
    (both.predators.count, both.predators.evolved) = (4, true);
    let mut living = living_predators();
    living.predators.living.as_mut().unwrap().architecture = "recurrent".into();
    for (name, cfg) in [("plain", small("insect")), ("hunted", hunted), ("both", both), ("living", living)] {
        cfg.validate().unwrap();
        let mut s = Session::live(cfg, 2, None).unwrap();
        let world = |s: &Session| (s.run.world.digest(), s.run.world.eaten, s.run.world.live.len(), s.run.pred_states.clone());
        let mut first = vec![world(&s)];
        while s.step() {
            first.push(world(&s));
        }
        for from in [0, 150] {
            s.rebuild(from);
            for t in from..=s.lifetime() {
                assert!(world(&s) == first[t as usize], "{name}: tick {t} is another one after going back to {from}");
                s.step();
            }
        }
    }
}

fn eco() -> Config {
    Config::from_yaml(
        "
name: gate-eco
mode: ecological
world: { size: [32, 32], food_count: 120, fixity: 0.5 }
population: 96
lifetime_ticks: 200
generations: 10
brain: { architecture: recurrent, max_hidden: 8 }
genome: { mutation_sigma: 0.05 }
ecology: { reproduce_at: 45, child_energy: 20, max_age: 500 }
probes: [learning]
probe: { sample: 24, every_generations: 2 }
log: { checkpoint_every: 3 }
",
    )
    .unwrap()
}

#[test]
fn ecological_mode_balances_energy_and_has_births_and_deaths() {
    let mut run = Run::new(Arc::new(eco()), 2);
    let (mut births, mut deaths, mut lost, mut arrived) = (0, 0, 0, 0);
    for _ in 0..6 {
        run.begin_generation();
        while run.world.tick < run.world.lifetime {
            let before = run.world.total_energy();
            run.step();
            let l = run.world.ledger;
            assert!(l.balanced(), "ledger does not add up: {l:?}");
            assert_eq!(l.stored_before, before);
            assert_eq!(l.stored_after, run.world.total_energy(), "stored energy after births and deaths");
            lost += l.lost;
            arrived += l.arrived;
        }
        let e = run.eco.as_ref().unwrap();
        births += e.births;
        deaths += e.deaths;
        run.eco_rows(false);
        run.end_epoch();
    }
    assert!(births > 0 && deaths > 0, "births {births}, deaths {deaths}");
    assert!(lost >= 0 && arrived >= 0);
    let ids = &run.eco.as_ref().unwrap().ids;
    let mut alive: Vec<i64> = run.world.live.iter().map(|&i| ids[i as usize]).collect();
    alive.sort_unstable();
    alive.dedup();
    assert_eq!(alive.len(), run.world.live.len(), "every living creature has its own identity");
}

#[test]
fn ecological_runs_repeat_and_resume_exactly() {
    let cfg = eco();
    let (a, b, c) = (tmp("eco-a"), tmp("eco-b"), tmp("eco-c"));
    let seeds = [0, 1, 2];
    let (da, pa) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
    assert!(pa.iter().all(|p| p.complete));
    let (db, _) = runner::run_all(cfg.clone(), &b, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
    let (dc, pc) = runner::run_all(cfg, &c, &seeds, &Options { stop_at: Some(5), ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| !p.complete));
    runner::resume(&dc, &Options::default()).unwrap();
    let (oa, ob, oc) = (outputs(&da), outputs(&db), outputs(&dc));
    assert!(oa.keys().any(|k| k.ends_with("lineage.parquet")) && oa.keys().any(|k| k.ends_with(".ckpt")));
    assert!(oa == ob, "two ecological runs of the same config differ");
    assert!(oa == oc, "a resumed ecological run differs from an uninterrupted one");
    for d in [a, b, c] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn compressed_genomes_are_short_and_reproducible() {
    let mut cfg = small("recurrent");
    cfg.name = "gate-compressed".into();
    cfg.genome.encoding = "compressed".into();
    cfg.genome.compressed_size = 24;
    let run = Run::new(Arc::new(cfg.clone()), 0);
    assert_eq!(run.genome_len(), 24);
    assert!(run.state_len() > 200, "the developed brain is still a full brain");
    let (a, b) = (tmp("comp-a"), tmp("comp-b"));
    let (da, pa) = runner::run_all(cfg.clone(), &a, &[0, 1, 2], &Options { threads: 1, ..Default::default() }).unwrap();
    let (db, _) = runner::run_all(cfg, &b, &[0, 1, 2], &Options { threads: 3, ..Default::default() }).unwrap();
    assert!(pa.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&db), "compressed");
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn memory_reversal_and_detour_probes_are_calibrated() {
    let c = em_engine::battery::calibrate(&small("recurrent"), 1024);
    assert!(c.oracle_passes, "the hand-coded agent must pass all three: {:?}", c.oracle);
    assert!(c.random_at_chance, "random agents must sit at chance: {:?}", c.random);
    assert_eq!(c.reflex_max_abs_memory, 0.0, "reflex brains must score zero on memory");
    assert_eq!(c.reflex_max_abs_reversal, 0.0, "reflex brains must score zero on reversal");
    assert!(c.random.detour_success < 0.2 && c.random.detour_success < c.random.detour_open_success, "the barrier must make the detour hard for random agents");
}

#[test]
fn probes_do_not_affect_the_run() {
    let mut with = small("recurrent");
    with.name = "x".into();
    with.probes = vec!["learning".into(), "memory".into(), "reversal".into(), "detour".into()];
    let mut without = with.clone();
    without.probes.clear();
    // Same root key for both, so any difference comes from the probe itself.
    let mut a = Run::new(Arc::new(with), 1);
    let mut b = Run::new(Arc::new(without), 1);
    b.root = a.root;
    b.reseed_from_root();
    for _ in 0..3 {
        for r in [&mut a, &mut b] {
            r.begin_generation();
            r.run_life(None);
            r.run_probe();
            r.run_battery();
            r.rank_by_energy();
            r.breed();
        }
        assert!(a.genomes == b.genomes, "running the probe changed evolution");
    }
}

#[test]
fn replay_verifies_and_interventions_branch_reproducibly() {
    let cfg = small("recurrent");
    let out = tmp("replay");
    let (dir, _) = runner::run_all(cfg, &out, &[0], &Options::default()).unwrap();
    let replay = store::replay_path(&runner::seed_dir(&dir, 0), 6);
    let log = out.join("log.jsonl");

    let mut s = Session::from_replay(&replay, Some(log.clone())).unwrap();
    s.seek(300);
    assert_eq!(s.check(), Check::Verified, "replay must match the recorded hashes on every tick");
    s.seek(120);
    let recorded = s.run.world.digest();

    // Scrubbing back and forth lands on the same state.
    s.seek(250);
    s.seek(120);
    assert_eq!(s.run.world.digest(), recorded);
    assert!(!log.exists(), "only looking must write nothing beside the run");

    // Branch: knock out a neuron and drop food, then run on.
    s.set_watch(Some(5));
    s.intervene(Action::Knockout { creature: 5, group: 1, unit: 2 });
    s.intervene(Action::DropFood { x: 3.0, y: 4.0, cue: 1 });
    s.seek(260);
    assert_eq!(s.check(), Check::Branch(120));
    let kinds: Vec<String> = std::fs::read_to_string(&log).unwrap().lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["kind"].as_str().unwrap().to_string()).collect();
    assert_eq!(kinds, ["session", "knockout", "drop_food"]);
    let branch = s.run.world.digest();
    assert!(s.trace.len() > 0);
    let l = s.run.brain.layout();
    let unit = em_engine::session::TRACE_HEAD + l.obs + 2;
    let (mut before, mut after) = (0, 0);
    for i in 0..s.trace.len() {
        if s.trace.first_tick as usize + i >= 120 {
            assert_eq!(s.trace.row(i)[unit], 0.0, "a knocked-out unit must stay silent");
            after += 1;
        } else {
            before += (s.trace.row(i)[unit] != 0.0) as usize;
        }
    }
    assert!(before > 0 && after > 0, "the unit was active before the knockout");

    // Rewinding and replaying gives the same branch, and so does a fresh
    // session that only has the replay and the log.
    s.seek(50);
    s.seek(260);
    assert_eq!(s.run.world.digest(), branch);
    let mut t = Session::from_replay(&replay, None).unwrap();
    assert_eq!(t.load_interventions(&log).unwrap(), 2);
    t.seek(260);
    assert_eq!(t.run.world.digest(), branch);

    // Without the interventions it is the recorded run again.
    t.clear_interventions();
    t.seek(300);
    assert_eq!(t.check(), Check::Verified);
    let _ = std::fs::remove_dir_all(&out);
}

/// Cue reliability: about the stated share of food items pay what their cue
/// says, the books still balance, and the default leaves every item honest.
#[test]
fn cue_reliability_miscues_the_stated_share_of_food() {
    let honest = Run::new(Arc::new(small("reflex")), 1);
    let mut cfg = small("reflex");
    cfg.world.cue_reliability = 0.75;
    let mut run = Run::new(Arc::new(cfg), 1);
    let (mut wrong, mut seen) = (0usize, 0usize);
    for _ in 0..4 {
        run.begin_generation();
        while run.world.tick < run.world.lifetime {
            run.step();
            assert!(run.world.ledger.balanced());
        }
        let f = run.world.fx.len();
        wrong += (0..f).filter(|&j| run.world.miscued(j)).count();
        seen += f;
        run.rank_by_energy();
        run.breed();
    }
    let share = wrong as f64 / seen as f64;
    assert!((share - 0.25).abs() < 0.06, "miscued share {share}");
    let mut h = honest;
    h.begin_generation();
    assert!((0..h.world.fx.len()).all(|j| !h.world.miscued(j)));
}

#[test]
fn cue_arrivals_match_arrivals_and_lying_cues_keep_the_food() {
    // With honest cues, approaches counted by cue are approaches counted by
    // what the food pays.
    let mut run = Run::new(Arc::new(small("reflex")), 2);
    run.begin_generation();
    while run.world.tick < run.world.lifetime {
        run.step();
    }
    assert!(run.world.arrivals[0] + run.world.arrivals[1] > 0);
    assert_eq!(run.world.cue_arrivals, run.world.arrivals);
    // Setting cue reliability on a world changes which items lie and
    // nothing else: same food in the same places, same stream.
    let mut honest = Run::new(Arc::new(small("reflex")), 2);
    let mut lying = Run::new(Arc::new(small("reflex")), 2);
    lying.world.set_cue_reliability(0.75);
    honest.begin_generation();
    lying.begin_generation();
    assert_eq!((&honest.world.fx, &honest.world.fy, &honest.world.ftype), (&lying.world.fx, &lying.world.fy, &lying.world.ftype));
    assert_eq!((&honest.world.x, &honest.world.y), (&lying.world.x, &lying.world.y));
    let f = lying.world.fx.len();
    let wrong = (0..f).filter(|&j| lying.world.miscued(j)).count();
    assert!(wrong > 0 && wrong < f / 2, "{wrong} of {f} miscued");
    while lying.world.tick < lying.world.lifetime {
        lying.step();
        assert!(lying.world.ledger.balanced());
    }
    let (a, c) = (lying.world.arrivals, lying.world.cue_arrivals);
    assert_eq!(a[0] + a[1], c[0] + c[1]);
    assert_ne!(a, c);
}

fn small_v2(arch: &str) -> Config {
    let mut c = small(arch);
    c.probe.version = 2;
    c.validate().unwrap();
    c
}

/// The calibration of learning-v2, where the creature finds and bites the
/// food itself: the hand-coded agent passes, random agents score at chance
/// and reflex brains score exactly zero.
#[test]
fn learning_probe_v2_is_calibrated() {
    let c = probe::calibrate(&small_v2("recurrent"), 2048);
    assert_eq!(c.probe, "learning-v2");
    assert_eq!(c.oracle.index_mean, 1.0, "the hand-coded agent must pass: {c:?}");
    assert_eq!(c.oracle.sampled, 1.0, "the hand-coded agent must find the food in every pairing");
    assert!(c.random_at_chance, "random agents must score at chance: {c:?}");
    assert_eq!(c.reflex_max_abs_index, 0.0, "reflex brains must score zero");
    assert_eq!(c.reflex_max_abs_shift, 0.0, "reflex brains must score zero");
    assert!(c.pass);
}

/// learning-v2 runs in a world of its own. It must give the same scores
/// every time and leave evolution exactly as it was.
#[test]
fn learning_probe_v2_repeats_and_does_not_affect_the_run() {
    for arch in ["recurrent", "plastic", "insect"] {
        let with = small_v2(arch);
        let mut without = with.clone();
        without.probes.clear();
        let mut a = Run::new(Arc::new(with.clone()), 1);
        let mut a2 = Run::new(Arc::new(with), 1);
        let mut b = Run::new(Arc::new(without), 1);
        b.root = a.root;
        b.reseed_from_root();
        let mut scored = 0;
        for _ in 0..4 {
            let mut scores = Vec::new();
            for r in [&mut a, &mut a2, &mut b] {
                r.begin_generation();
                r.run_life(None);
                scores.push(r.run_probe().map(|s| (s.index_mean.to_bits(), s.shift_mean.to_bits(), s.bias_mean.to_bits(), s.sampled.to_bits())));
                r.rank_by_energy();
                r.breed();
            }
            assert_eq!(scores[0], scores[1], "{arch}: learning-v2 gave two different scores for the same population");
            scored += scores[0].is_some() as u32;
            assert!(a.genomes == b.genomes, "{arch}: running learning-v2 changed evolution");
        }
        assert!(scored > 0, "{arch}: the probe never ran");
    }
}

/// Configs written before `probe.version` existed must keep their meaning
/// and their hash.
#[test]
fn probe_version_defaults_to_one_and_stays_out_of_old_hashes() {
    let c = small("recurrent");
    assert_eq!(c.probe.version, 1);
    assert!(!c.canonical().contains("\"version\""), "probe.version leaked into the frozen form of an old config");
    assert_ne!(c.hash().hex(), small_v2("recurrent").hash().hex());
}

/// A new config that runs the learning probe and does not name a version
/// gets learning-v2. The same text read as a frozen config from an old run
/// folder still means version 1, and a file that says version 1 keeps the
/// hash it always had.
#[test]
fn new_configs_get_probe_version_two_and_old_ones_keep_their_hash() {
    let text = small("recurrent").to_yaml();
    assert!(!text.contains("version"));
    let new = Config::from_yaml_new(&text).unwrap();
    assert_eq!(new.probe.version, 2);
    assert_eq!(new.hash().hex(), small_v2("recurrent").hash().hex());
    let frozen = Config::from_yaml(&text).unwrap();
    assert_eq!(frozen.probe.version, 1);
    assert_eq!(frozen.hash().hex(), small("recurrent").hash().hex());
    let said = text.replacen("probe:\n", "probe:\n  version: 1\n", 1);
    assert_ne!(said, text);
    assert_eq!(Config::from_yaml_new(&said).unwrap().hash().hex(), small("recurrent").hash().hex());
    let mut no_probe = small("recurrent");
    no_probe.probes.clear();
    let t = no_probe.to_yaml();
    assert_eq!(Config::from_yaml_new(&t).unwrap().hash().hex(), Config::from_yaml(&t).unwrap().hash().hex());
}

/// The mutation that can switch a gene off (`genome.zero_rate`). Left at 0
/// it is not in the frozen config and changes no byte of a child genome.
/// Set, live genes go to exactly zero at that rate, genes that are off
/// stay off or come back at the same rate, brains use fewer synapses, and
/// a run still repeats on any thread count and resumes exactly.
#[test]
fn zero_rate_switches_genes_off_and_on_and_stays_out_of_old_runs() {
    use em_engine::evolve::mutate;
    use em_engine::key::Key;
    let base = small("recurrent");
    assert_eq!(base.genome.zero_rate, 0.0);
    assert!(!base.canonical().contains("zero_rate"), "genome.zero_rate leaked into the frozen form of an old config");

    // One birth. The first half of the parent's genes are live, the rest off.
    let n = 20_000;
    let parent: Vec<f32> = (0..n).map(|i| if i < n / 2 { 1.0 + i as f32 * 1e-4 } else { 0.0 }).collect();
    let key = Key(0x5eed).derive(7);
    let mut plain = vec![0.0f32; n];
    key.stream().add_gauss(&parent, base.genome.mutation_sigma, &mut plain);
    let mut child = vec![9.0f32; n];
    mutate(&base.genome, key, &parent, &mut child);
    assert!(child.iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits()), "at a rate of 0 a child must be its parent plus noise, bit for bit");
    let mut g = base.genome.clone();
    g.zero_rate = 0.25;
    mutate(&g, key, &parent, &mut child);
    let (live, off) = child.split_at(n / 2);
    let gone = live.iter().filter(|&&v| v == 0.0).count() as f64 / live.len() as f64;
    let back = off.iter().filter(|&&v| v != 0.0).count() as f64 / off.len() as f64;
    assert!((gone - 0.25).abs() < 0.02, "{gone} of live genes were switched off, wanted about 0.25");
    assert!((back - 0.25).abs() < 0.02, "{back} of genes that were off came back, wanted about 0.25");
    assert!(live.iter().zip(&plain[..n / 2]).all(|(a, b)| *a == 0.0 || a.to_bits() == b.to_bits()), "a live gene that was not switched keeps its noise");

    // A compressed genome has no gene that is a synapse.
    let mut bad = base.clone();
    bad.genome.zero_rate = 0.01;
    bad.genome.encoding = "compressed".into();
    assert!(bad.validate().is_err());

    // Whole runs.
    let mut cfg = base.clone();
    cfg.name = "gate-zero".into();
    cfg.genome.zero_rate = 0.02;
    cfg.validate().unwrap();
    assert_ne!(cfg.hash().hex(), base.hash().hex());
    let (a, b, c) = (tmp("zero-a"), tmp("zero-b"), tmp("zero-c"));
    let (da, pa) = runner::run_all(cfg.clone(), &a, &[0, 1, 2], &Options { threads: 1, ..Default::default() }).unwrap();
    let (db, _) = runner::run_all(cfg.clone(), &b, &[0, 1, 2], &Options { threads: 3, ..Default::default() }).unwrap();
    assert!(pa.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&db), "zero rate, threads");
    let (dc, pc) = runner::run_all(cfg, &c, &[0, 1, 2], &Options { stop_at: Some(5), ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| !p.complete));
    runner::resume(&dc, &Options::default()).unwrap();
    assert_same(&outputs(&da), &outputs(&dc), "zero rate, resumed");
    // Brains hold fewer synapses than at the start, and without the
    // mutation they hold every one.
    let used = |dir: &Path| store::read_cols(&runner::seed_dir(dir, 0).join("generations.parquet"), &["synapses_used"]).unwrap().remove(0);
    let with = used(&da);
    assert!(with.last().unwrap() < &(with[0] * 0.95), "synapses in use went from {} to {}", with[0], with.last().unwrap());
    let d = tmp("zero-d");
    let (dd, _) = runner::run_all(base, &d, &[0], &Options::default()).unwrap();
    let without = used(&dd);
    assert_eq!(without[0], *without.last().unwrap(), "with no way to lose a synapse the count must not move");
    for dir in [a, b, c, d] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// The homing probe. A hand-coded agent that counts its own steps gets
/// home every time, random agents and reflex brains do not, a run that
/// asks for the probe logs it and still repeats and resumes exactly, and
/// a run that does not ask keeps the columns it always had.
#[test]
fn homing_probe_is_calibrated_and_stays_out_of_other_runs() {
    let c = em_engine::battery::calibrate(&small("recurrent"), 1024);
    assert!(c.pass);
    assert_eq!((c.oracle.homing_success, c.oracle.homing_outbound), (1.0, 1.0), "the hand-coded agent must get home in every trial");
    assert!(c.oracle.homing_index > 0.99, "and end where it started: {}", c.oracle.homing_index);
    for (who, s) in [("random agents", &c.random), ("reflex brains", &c.reflex)] {
        assert!(s.homing_success < 0.02 && s.homing_index.abs() < 0.03, "{who} must not pass for homing: success {}, index {}", s.homing_success, s.homing_index);
    }
    let mut cfg = small("recurrent");
    cfg.name = "gate-homing".into();
    cfg.probes = vec!["learning".into(), "homing".into()];
    cfg.validate().unwrap();
    let (a, b) = (tmp("home-a"), tmp("home-b"));
    let (da, pa) = runner::run_all(cfg.clone(), &a, &[0, 1], &Options { threads: 1, ..Default::default() }).unwrap();
    assert!(pa.iter().all(|p| p.complete));
    let (db, _) = runner::run_all(cfg, &b, &[0, 1], &Options { stop_at: Some(5), threads: 2, ..Default::default() }).unwrap();
    runner::resume(&db, &Options::default()).unwrap();
    assert_same(&outputs(&da), &outputs(&db), "homing, resumed");
    let log = |dir: &Path, col: &str| store::read_cols(&runner::seed_dir(dir, 0).join("generations.parquet"), &[col]).unwrap().remove(0);
    let homing = log(&da, "homing_index_mean");
    assert_eq!(homing.len(), 12);
    assert!(homing[0].is_finite() && homing[3].is_finite() && homing[1].is_nan(), "probed every third generation");
    // A run that does not ask for the probe has no such column.
    let plain = tmp("home-c");
    let (dc, _) = runner::run_all(small("recurrent"), &plain, &[0], &Options::default()).unwrap();
    assert!(log(&dc, "homing_index_mean").is_empty() && log(&dc, "foraging").len() == 12);
    for dir in [a, b, plain] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// `world.regions`. Off by default and out of the frozen config. With two
/// regions every bite is paid for by the half of the world its food lies
/// in, the books still balance, and both cues are good food somewhere.
#[test]
fn two_food_regions_pay_by_place_and_stay_out_of_old_runs() {
    use em_engine::body::{decode_action, ACT, NO_FOOD};
    let plain = small("reflex");
    assert_eq!(plain.world.regions, 1);
    assert!(!plain.canonical().contains("regions"), "the default must stay out of the frozen config");
    let mut two = small("reflex");
    two.world.regions = 2;
    assert!(two.canonical().contains("\"regions\":2") && two.hash() != plain.hash());
    let mut three = two.clone();
    three.world.regions = 3;
    assert!(three.validate().is_err(), "more regions than food types");
    let mut gpu = small("recurrent");
    gpu.world.regions = 2;
    gpu.brain.backend = "gpu".into();
    assert!(gpu.validate().unwrap_err().contains("cpu backend only"));

    for mode in ["generational", "ecological"] {
        let mut cfg = two.clone();
        cfg.mode = mode.into();
        cfg.probes.clear();
        // The schedule stays put, so each half keeps its good cue.
        cfg.world.fixity = 1.0;
        cfg.world.reliability = 1.0;
        let mut run = Run::new(Arc::new(cfg), 4);
        // Good bites by [region][food type], counted here from what each
        // creature touched and chose, not from the engine's own rule.
        let mut paid = [[0u64; 2]; 2];
        let mut bad_total = 0u64;
        for _ in 0..3 {
            run.begin_generation();
            let half = run.world.body.w * 0.5;
            while run.world.tick < run.world.lifetime {
                run.think();
                let w = &run.world;
                let base = w.good_now();
                let mut left = w.famount.clone();
                let (mut good, mut bad) = (0u64, 0u64);
                for &i in &w.live {
                    let i = i as usize;
                    let f = w.touch[i];
                    let eat = decode_action(&w.act[i * ACT..(i + 1) * ACT]).2;
                    if eat && f != NO_FOOD && left[f as usize] > 0 {
                        let f = f as usize;
                        left[f] -= 1;
                        let region = (w.fx[f] >= half) as usize;
                        assert_eq!(w.region_of(w.fx[f]) as usize, region);
                        if w.ftype[f] == (base + region as u8) % 2 {
                            good += 1;
                            paid[region][w.ftype[f] as usize] += 1;
                        } else {
                            bad += 1;
                        }
                    }
                }
                // Births during `settle` clear the counts of the slot they
                // fill, so the counts are compared through the ledger.
                let (e_bite, e_bad) = (em_engine::config::micro(run.cfg.world.bite_energy), run.world.bad_bite());
                run.settle();
                let l = run.world.ledger;
                assert!(l.balanced(), "ledger does not add up with regions: {l:?}");
                assert_eq!((l.gained, l.bad_food), (good as i64 * e_bite, bad as i64 * e_bad), "{mode}: bites paid by place");
                bad_total += bad;
            }
            if run.eco.is_some() {
                run.eco_rows(false);
                run.end_epoch();
            } else {
                run.rank_by_energy();
                run.breed();
            }
        }
        // Each cue was good food in one half and never in the other.
        let base = run.good_late as usize;
        assert!(paid[0][base] > 0 && paid[1][1 - base] > 0, "{mode}: {paid:?}");
        assert_eq!((paid[0][1 - base], paid[1][base]), (0, 0), "{mode}: {paid:?}");
        assert!(bad_total > 0);
    }
}

/// `genome.diet`. Off by default and out of the frozen config. With it a
/// bite pays by the diet of the creature that eats it, the two shares of a
/// diet add up to one, the gene is inherited, the books balance, and runs
/// repeat and resume exactly with the diet columns in their log.
#[test]
fn a_heritable_diet_pays_by_the_eater_and_stays_out_of_old_runs() {
    use em_engine::body::{decode_action, ACT, NO_FOOD};
    use em_engine::config::micro;
    let mut plain = small("recurrent");
    plain.world.fixity = 1.0;
    plain.world.reliability = 1.0;
    plain.probes.clear();
    assert!(!plain.genome.diet && !plain.canonical().contains("diet"), "the default must stay out of the frozen config");
    let mut diet = plain.clone();
    diet.genome.diet = true;
    assert!(diet.validate().is_ok() && diet.canonical().contains("\"diet\":true") && diet.hash() != plain.hash());
    // A diet takes the good food type out of the world, so settings that
    // move the world's good type are refused, and so is the gpu backend.
    for wrong in [|c: &mut Config| c.world.fixity = 0.5, |c: &mut Config| c.world.regions = 2, |c: &mut Config| c.world.cue_reliability = 0.9, |c: &mut Config| c.brain.backend = "gpu".into()] {
        let mut c = diet.clone();
        wrong(&mut c);
        assert!(c.validate().is_err());
    }
    let g_plain = Run::new(Arc::new(plain.clone()), 0).genome_len();

    for mode in ["generational", "ecological"] {
        let mut cfg = diet.clone();
        cfg.mode = mode.into();
        let (e_bite, e_bad) = (micro(cfg.world.bite_energy), micro(cfg.world.bad_bite_energy));
        let sigma = cfg.genome.mutation_sigma;
        let mut run = Run::new(Arc::new(cfg), 5);
        let g = run.genome_len();
        assert_eq!(g, g_plain + 1, "one more gene");
        let (mut gained, mut cost) = (0i64, 0i64);
        for _ in 0..3 {
            run.begin_generation();
            for i in 0..run.n {
                // The two shares of a diet add up to one.
                let (a, b) = (run.world.diet_pay(i, 0), run.world.diet_pay(i, 1));
                assert!((a.0 + b.0 - e_bite).abs() <= 1 && (a.1 + b.1 - e_bad).abs() <= 1, "{a:?} {b:?}");
                assert!(run.world.diet[i] > 0.0 && run.world.diet[i] < 1.0);
            }
            while run.world.tick < run.world.lifetime {
                run.think();
                let w = &run.world;
                let mut left = w.famount.clone();
                let (mut gain, mut bad) = (0i64, 0i64);
                for &i in &w.live {
                    let i = i as usize;
                    let f = w.touch[i];
                    if decode_action(&w.act[i * ACT..(i + 1) * ACT]).2 && f != NO_FOOD && left[f as usize] > 0 {
                        left[f as usize] -= 1;
                        // Worked out here from the genome, not by the world.
                        let s0 = 0.5 * (1.0 + em_engine::detmath::squash(run.genomes[(i + 1) * g - 1])) as f64;
                        let s = if w.ftype[f as usize] == 0 { s0 } else { 1.0 - s0 };
                        gain += (e_bite as f64 * s).round() as i64;
                        bad += (e_bad as f64 * (1.0 - s)).round() as i64;
                    }
                }
                run.settle();
                let l = run.world.ledger;
                assert!(l.balanced(), "ledger does not add up with a diet: {l:?}");
                assert_eq!((l.gained, l.bad_food), (gain, bad), "{mode}: bites paid by diet");
                gained += gain;
                cost += bad;
            }
            if run.eco.is_some() {
                run.eco_rows(false);
                run.end_epoch();
            } else {
                let before = run.genomes.clone();
                run.rank_by_energy();
                run.breed();
                // The diet gene is inherited with the same noise as any gene.
                for (child, &p) in run.parents.iter().enumerate() {
                    let (c, p) = (run.genomes[(child + 1) * g - 1], before[(p as usize + 1) * g - 1]);
                    assert!((c - p).abs() < 8.0 * sigma, "child {c} parent {p}");
                }
            }
        }
        assert!(gained > 0 && cost > 0, "{mode}: gained {gained}, cost {cost}");
    }

    // Exact repeat and resume, with the diet in the log. A run without a
    // diet has no such columns.
    let (a, b, c) = (tmp("diet-a"), tmp("diet-b"), tmp("diet-c"));
    let seeds = [0, 1];
    let (da, _) = runner::run_all(diet.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
    let (db, _) = runner::run_all(diet.clone(), &b, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
    assert_same(&outputs(&da), &outputs(&db), "diet, 1 thread against 3");
    runner::run_all(diet.clone(), &c, &seeds, &Options { threads: 2, stop_at: Some(5), ..Default::default() }).unwrap();
    let (dc, pc) = runner::run_all(diet.clone(), &c, &seeds, &Options { threads: 2, ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&dc), "diet, resumed against uninterrupted");
    let log = |dir: &Path, col: &str| store::read_cols(&runner::seed_dir(dir, 0).join("generations.parquet"), &[col]).unwrap().remove(0);
    let (mean, spread) = (log(&da, "diet_mean"), log(&da, "diet_spread"));
    assert_eq!((mean.len(), spread.len()), (12, 12));
    assert!(mean.iter().all(|m| *m > 0.0 && *m < 1.0) && spread.iter().all(|s| *s > 0.0 && *s < 0.5));
    let (dp, _) = runner::run_all(plain, &tmp("diet-plain"), &[0], &Options { threads: 1, ..Default::default() }).unwrap();
    assert!(log(&dp, "diet_mean").is_empty() && log(&dp, "foraging").len() == 12);
    for d in [a, b, c, tmp("diet-plain")] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// `world.change_between` and `world.change_within`. Off by default and
/// out of the frozen config. Each sets how often its own kind of change
/// happens and leaves the other alone, which fixity and reliability do not.
#[test]
fn change_between_generations_and_inside_a_life_are_set_apart() {
    let mut plain = small("reflex");
    plain.world.fixity = 1.0;
    plain.world.reliability = 1.0;
    plain.probes.clear();
    plain.population = 8;
    assert!(!plain.canonical().contains("change_"), "the defaults must stay out of the frozen config");
    let with = |between: f64, within: f64| {
        let mut c = plain.clone();
        c.world.change_between = between;
        c.world.change_within = within;
        c
    };
    assert_eq!(with(0.0, 0.0).hash(), plain.hash());
    assert!(with(0.25, 0.0).canonical().contains("\"change_between\":0.25") && !with(0.25, 0.0).canonical().contains("change_within"));
    // They replace fixity and reliability, so a config that sets both is refused.
    let mut both = with(0.25, 0.25);
    both.world.fixity = 0.5;
    assert!(both.validate().unwrap_err().contains("replace world.fixity"));
    assert!(with(1.5, 0.0).validate().is_err());

    // The schedule of many generations, without living them. Returns the
    // share of generations whose life starts on another good food than the
    // last one ended on, the share whose good food changes inside the
    // life, and the share with both.
    let rates = |cfg: Config| {
        let mut run = Run::new(Arc::new(cfg), 3);
        let gens = 6000;
        let (mut between, mut within, mut both) = (0u32, 0u32, 0u32);
        for _ in 0..gens {
            let end = run.good_late;
            run.breed();
            let (b, w) = (run.good_early != end, run.good_late != run.good_early);
            between += b as u32;
            within += w as u32;
            both += (b && w) as u32;
        }
        (between as f64 / gens as f64, within as f64 / gens as f64, both as f64 / gens as f64)
    };
    let near = |x: f64, want: f64| (x - want).abs() < 0.025;
    // One kind of change alone never causes the other.
    let (b, w, _) = rates(with(0.25, 0.0));
    assert!(near(b, 0.25) && w == 0.0, "between only: {b} {w}");
    let (b, w, _) = rates(with(0.0, 0.25));
    assert!(b == 0.0 && near(w, 0.25), "within only: {b} {w}");
    // Together each keeps its own rate, and they fall together by chance only.
    let (b, w, bw) = rates(with(0.5, 0.25));
    assert!(near(b, 0.5) && near(w, 0.25) && near(bw, 0.125), "both: {b} {w} {bw}");
    // The old settings mix the two. With fixity 1.0, where the good food
    // "never changes between generations", a reliability of 0.5 makes half
    // of all lives start on another good food than the last one ended on.
    let mut old = plain.clone();
    old.world.reliability = 0.5;
    let (b, w, _) = rates(old);
    assert!(near(b, 0.5) && near(w, 0.5), "fixity 1.0, reliability 0.5: {b} {w}");
    // And the default world never changes at all.
    assert_eq!(rates(plain), (0.0, 0.0, 0.0));
}

fn living_predators() -> Config {
    Config::from_yaml(
        "
name: gate-living-predators
mode: ecological
world: { size: [32, 32], food_count: 140, regrow_ticks: 50 }
population: 128
lifetime_ticks: 200
generations: 8
ecology: { reproduce_at: 45, child_energy: 20, max_age: 500 }
body: { social_vision: true }
predators:
  count: 6
  range: 8
  living: { slots: 24, architecture: reflex, start_energy: 20, catch_energy: 12, basal_per_tick: 0.05, reproduce_at: 30, child_energy: 14 }
brain: { architecture: recurrent, max_hidden: 6, cost_per_neuron: 0.001, cost_per_synapse: 0.0001 }
genome: { mutation_sigma: 0.05 }
log: { checkpoint_every: 3, replay_every: 4 }
",
    )
    .unwrap()
}

/// `predators.living`. Off by default and out of the frozen config.
/// Predators then have energy of their own, starve, breed from what they
/// catch and carry a brain of their own kind. The books balance on every
/// tick with their energy in them, and runs repeat and resume exactly.
#[test]
fn predators_that_live_in_the_world_balance_the_books_and_reproduce() {
    let old = eco();
    assert!(old.predators.living.is_none() && !old.canonical().contains("living"));
    let cfg = living_predators();
    assert!(cfg.canonical().contains("\"living\":{"));
    // It needs an ecological world where creatures can be seen.
    let mut wrong = cfg.clone();
    wrong.mode = "generational".into();
    assert!(wrong.validate().unwrap_err().contains("predators.living needs mode ecological"));
    let mut wrong = cfg.clone();
    wrong.body.social_vision = false;
    assert!(wrong.validate().is_err());

    let mut run = Run::new(Arc::new(cfg.clone()), 3);
    // A brain of their own kind, with a genome of its own length.
    assert_eq!((run.brain.layout().name, run.pred_layout().name), ("recurrent", "reflex"));
    assert_ne!(run.pred_genome_len(), run.genome_len());
    assert_eq!((run.world.pred.len(), run.pred_genomes.len()), (24, 24 * run.pred_genome_len()));
    let (mut births, mut deaths, mut caught, mut caught_energy, mut most, mut fewest) = (0, 0, 0u64, 0i64, 0usize, usize::MAX);
    for epoch in 0..8 {
        run.begin_generation();
        if epoch == 0 {
            assert_eq!(run.world.pred_alive_count(), 6, "the founders");
            assert_eq!(run.world.pred_energy.iter().sum::<i64>(), 6 * 20_000_000);
        }
        while run.world.tick < run.world.lifetime {
            let before = run.world.total_energy();
            run.step();
            let l = run.world.ledger;
            assert!(l.balanced(), "ledger does not add up with living predators: {l:?}");
            assert_eq!(l.stored_before, before);
            assert_eq!(l.stored_after, run.world.total_energy(), "stored energy with predators in it");
            caught_energy += l.caught_energy;
            // An empty slot holds no energy, and a living predator some.
            for p in 0..24 {
                assert_eq!(run.world.pred_alive[p], run.world.pred_energy[p] > 0, "slot {p}");
            }
            most = most.max(run.world.pred_alive_count());
            fewest = fewest.min(run.world.pred_alive_count());
        }
        let pe = run.pred.as_ref().unwrap();
        births += pe.births;
        deaths += pe.deaths;
        caught += run.world.caught as u64;
        // What the log will say of this epoch.
        let row = run.stats((0.0, 0.0), None, None);
        use em_engine::evolve::extra;
        assert_eq!(row.extra[extra::PRED_POPULATION], run.world.pred_alive_count() as f64);
        assert_eq!((row.extra[extra::PRED_BIRTHS], row.extra[extra::PRED_DEATHS]), (pe.births as f64, pe.deaths as f64));
        run.eco_rows(false);
        run.end_epoch();
    }
    assert!(births > 0 && deaths > 0 && caught > 0, "predator births {births}, deaths {deaths}, catches {caught}");
    assert_eq!(caught_energy, caught as i64 * 12_000_000, "every catch gave the same energy");
    assert!(fewest >= 1 && most <= 24 && most > 6, "between {fewest} and {most} predators alive");
    // Every living predator has an identity of its own, and was born after its parent.
    let pe = run.pred.as_ref().unwrap();
    let mut ids: Vec<i64> = (0..24).filter(|&p| run.world.pred_alive[p]).map(|p| pe.ids[p]).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), run.world.pred_alive_count());
    assert!((0..24).filter(|&p| run.world.pred_alive[p]).all(|p| pe.parent_ids[p] < pe.ids[p]));

    // Exact repeat on any thread count, and exact resume from a checkpoint
    // that holds predators in the middle of their lives.
    let (a, b, c) = (tmp("living-a"), tmp("living-b"), tmp("living-c"));
    let seeds = [0, 1];
    let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
    let (db, _) = runner::run_all(cfg.clone(), &b, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
    assert_same(&outputs(&da), &outputs(&db), "living predators, 1 thread against 3");
    runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 2, stop_at: Some(4), ..Default::default() }).unwrap();
    let (dc, pc) = runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 2, ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&dc), "living predators, resumed against uninterrupted");
    assert!(outputs(&da).keys().any(|k| k.ends_with("predators.compact")));
    let log = |col: &str| store::read_cols(&runner::seed_dir(&da, 0).join("generations.parquet"), &[col]).unwrap().remove(0);
    assert_eq!(log("predators_alive").len(), 8);
    assert!(log("predator_births").iter().sum::<f64>() > 0.0 && log("predator_mean_energy").iter().all(|e| *e > 0.0));
    // A replay of such an epoch verifies tick for tick.
    let replay = store::list_checkpoints(&runner::seed_dir(&da, 0));
    assert!(!replay.is_empty());
    let emr = runner::seed_dir(&da, 0).join("replays").join("gen-000004.emr");
    let mut s = Session::from_replay(&emr, None).unwrap();
    s.seek(200);
    assert_eq!(s.check(), Check::Verified, "a replay with living predators must match its recorded hashes");
    for d in [a, b, c] {
        let _ = std::fs::remove_dir_all(d);
    }
}

fn growing() -> Config {
    Config::from_yaml(
        "
name: gate-grow
world: { size: [32, 32], food_count: 96, fixity: 1.0 }
population: 96
lifetime_ticks: 200
generations: 12
brain: { architecture: grow, max_hidden: 12, start_hidden: 3, cost_per_neuron: 0.002, cost_per_synapse: 0.0002 }
genome: { mutation_sigma: 0.05, structure_rate: 0.3, zero_rate: 0.01 }
log: { checkpoint_every: 4, replay_every: 6 }
",
    )
    .unwrap()
}

/// The `grow` brain, added through the registry. Its number of units is
/// inherited and changes by three structural mutations. A copied unit
/// leaves the brain doing what it did. More units cost more energy. The
/// four first brains and old configs are untouched.
#[test]
fn a_brain_that_can_grow_changes_its_units_and_pays_for_them() {
    use em_engine::brain;
    use em_engine::config::micro;
    use em_engine::key::Key;
    // It is one of the registered brains and not one of the first four.
    assert_eq!(ARCHITECTURES, ["reflex", "recurrent", "plastic", "insect"]);
    assert!(brain::registered().iter().any(|n| n == "grow"));
    assert!(brain::register("grow", brain::grow::factory()).is_err(), "the name is taken");
    let old = small("recurrent");
    assert!(!old.canonical().contains("start_hidden") && !old.canonical().contains("structure_rate"));
    let cfg = growing();
    assert!(cfg.canonical().contains("\"structure_rate\":0.3") && cfg.canonical().contains("\"start_hidden\":3"));
    for wrong in [|c: &mut Config| c.brain.architecture = "recurrent".into(), |c: &mut Config| c.genome.encoding = "compressed".into(), |c: &mut Config| c.brain.backend = "gpu".into(), |c: &mut Config| c.brain.start_hidden = 13] {
        let mut c = cfg.clone();
        c.genome.zero_rate = 0.0;
        wrong(&mut c);
        assert!(c.validate().is_err());
    }

    let run = Run::new(Arc::new(cfg.clone()), 1);
    let b = run.brain.as_ref();
    let l = b.layout().clone();
    let (g, s, h) = (l.genome_len, l.state_len, 12usize);
    let masks = |genome: &[f32]| genome[g - h..].to_vec();
    let on = |genome: &[f32]| masks(genome).iter().filter(|&&m| m != 0.0).count();
    let develop = |genome: &[f32]| {
        let mut state = vec![0.0f32; s];
        b.develop(genome, &[Key(7)], &mut state);
        state
    };
    // Generation 0: three units each, and only those are wired and paid for.
    for row in run.genomes.chunks_exact(g) {
        assert_eq!(masks(row), [vec![1.0; 3], vec![0.0; 9]].concat());
        let st = develop(row);
        assert_eq!(b.units(&st), Some(3));
        let used = b.structure(&st);
        assert!(used.neurons_used <= 3 && used.synapses_used <= (3 * l.obs + 3 * 3 + 3 * 3) as u32, "{used:?}");
    }

    // Many births from one parent. Each kind of structural mutation
    // happens, the mask stays exact, and the last unit is never removed.
    let parent = run.genomes[..g].to_vec();
    let (mut switched_on, mut copied, mut removed, mut same) = (0, 0, 0, 0);
    let mut lineage = parent.clone();
    for k in 0..600u64 {
        let key = Key(1000 + k);
        let mut child = vec![0.0f32; g];
        em_engine::evolve::mutate(&cfg.genome, key, &lineage, &mut child);
        let plain = {
            // The child as it would be with no structural mutation.
            let mut c = child.clone();
            c[g - h..].copy_from_slice(&lineage[g - h..]);
            c
        };
        b.restructure(&cfg.genome, key.derive(16), &lineage, &mut child);
        assert!(masks(&child).iter().all(|&m| m == 0.0 || m == 1.0), "the mask is exact");
        let (before, after) = (on(&lineage), on(&child));
        assert!(after >= 1 && after <= h);
        match after as i64 - before as i64 {
            0 => same += 1,
            -1 => removed += 1,
            1 => {
                // Does the brain still do what it did? Then the new unit is a copy.
                let (mut sa, mut sb) = (develop(&plain), develop(&child));
                let mut worst = 0.0f32;
                for t in 0..30u64 {
                    let obs: Vec<f32> = (0..l.obs).map(|j| Key(t).derive(j as u64).f32()).collect();
                    let (mut aa, mut ab) = (vec![0.0f32; 3], vec![0.0f32; 3]);
                    b.step(&mut sa, &[0], &obs, &mut aa);
                    b.step(&mut sb, &[0], &obs, &mut ab);
                    worst = aa.iter().zip(&ab).map(|(x, y)| (x - y).abs()).fold(worst, f32::max);
                }
                if worst < 1e-4 {
                    copied += 1;
                } else {
                    switched_on += 1;
                }
                // One more unit costs more to run.
                let cost = |st: &[f32]| b.cost(st, micro(0.002), micro(0.0002));
                assert!(cost(&develop(&child)) > cost(&develop(&plain)), "a new unit has a price");
            }
            d => panic!("the number of units changed by {d} in one birth"),
        }
        lineage = child;
    }
    assert!(switched_on > 20 && copied > 20 && removed > 20 && same > 100, "switched on {switched_on}, copied {copied}, removed {removed}, unchanged {same}");
    // With a rate of 0 nothing structural ever happens.
    let mut still = cfg.genome.clone();
    still.structure_rate = 0.0;
    for k in 0..200u64 {
        let mut child = vec![0.0f32; g];
        em_engine::evolve::mutate(&still, Key(k), &parent, &mut child);
        b.restructure(&still, Key(k).derive(16), &parent, &mut child);
        assert_eq!(masks(&child), masks(&parent));
    }

    // A whole run: the books balance, and the number of units moves.
    let mut run = Run::new(Arc::new(cfg.clone()), 2);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..6 {
        run.begin_generation();
        while run.world.tick < run.world.lifetime {
            run.step();
            assert!(run.world.ledger.balanced(), "ledger does not add up with the grow brain: {:?}", run.world.ledger);
        }
        let row = run.stats((0.0, 0.0), None, None);
        use em_engine::evolve::extra;
        assert!(row.extra[extra::UNITS_MEAN] >= 1.0 && row.extra[extra::UNITS_MAX] <= 12.0 && row.extra[extra::UNITS_MEAN] <= row.extra[extra::UNITS_MAX]);
        for i in 0..run.n {
            seen.insert(run.brain.units(&run.states[i * s..(i + 1) * s]).unwrap());
        }
        run.rank_by_energy();
        run.breed();
    }
    assert!(seen.len() >= 3, "creatures with {seen:?} units");

    // Exact repeat and resume, with the units in the log.
    let (a, c) = (tmp("grow-a"), tmp("grow-c"));
    let seeds = [0, 1];
    let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
    runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, stop_at: Some(5), ..Default::default() }).unwrap();
    let (dc, pc) = runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&dc), "grow, resumed on 3 threads against uninterrupted on 1");
    let log = |col: &str| store::read_cols(&runner::seed_dir(&da, 0).join("generations.parquet"), &[col]).unwrap().remove(0);
    let (mean, most) = (log("units_mean"), log("units_max"));
    assert_eq!((mean.len(), mean[0], most[0]), (12, 3.0, 3.0), "generation 0 has the starting units");
    assert!(mean.iter().any(|m| *m != 3.0), "the number of units never moved: {mean:?}");
    // A replay verifies, and a run of an older brain has no such column.
    let mut s = Session::from_replay(&store::replay_path(&runner::seed_dir(&da, 0), 6), None).unwrap();
    s.seek(200);
    assert_eq!(s.check(), Check::Verified);
    for d in [a, c] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// A rate for each of the three structural mutations, in place of the one
/// rate they shared. Off by default, and the shared rate means what it
/// meant.
#[test]
fn the_three_structural_mutations_can_have_a_rate_each() {
    use em_engine::key::Key;
    let shared = growing();
    for key in ["structure_on_rate", "structure_copy_rate", "structure_remove_rate"] {
        assert!(!shared.canonical().contains(key), "{key} is in the frozen form of a config that does not set it");
    }
    let rates = |on: f32, copy: f32, remove: f32| {
        let mut c = growing();
        c.genome.structure_rate = 0.0;
        (c.genome.structure_on_rate, c.genome.structure_copy_rate, c.genome.structure_remove_rate) = (on, copy, remove);
        c
    };
    let cfg = rates(0.1, 0.2, 0.05);
    assert!(cfg.validate().is_ok());
    assert!(cfg.canonical().contains("\"structure_on_rate\":0.1") && cfg.canonical().contains("\"structure_copy_rate\":0.2") && cfg.canonical().contains("\"structure_remove_rate\":0.05"));
    assert!(!cfg.canonical().contains("\"structure_rate\""));
    // Refused: with the shared rate as well, on a brain of fixed size, a
    // rate outside 0 to 1, and three that add up to more than 1.
    for wrong in [|c: &mut Config| c.genome.structure_rate = 0.1, |c: &mut Config| c.brain.architecture = "recurrent".into(), |c: &mut Config| c.genome.structure_copy_rate = -0.1, |c: &mut Config| c.genome.structure_on_rate = 0.8] {
        let mut c = cfg.clone();
        c.genome.zero_rate = 0.0;
        wrong(&mut c);
        assert!(c.validate().is_err());
    }

    // Births from one parent with 3 of 12 units. `count` gives how many
    // children gained a unit, lost one, and kept the number.
    let run = Run::new(Arc::new(cfg.clone()), 1);
    let b = run.brain.as_ref();
    let (g, h) = (b.layout().genome_len, 12usize);
    let parent = run.genomes[..g].to_vec();
    let on = |genome: &[f32]| genome[g - h..].iter().filter(|&&m| m != 0.0).count() as i64;
    assert_eq!(on(&parent), 3);
    let births = 4000u64;
    let count = |c: &Config| {
        let (mut more, mut fewer, mut same) = (0u64, 0u64, 0u64);
        for k in 0..births {
            let key = Key(5000 + k);
            let mut child = vec![0.0f32; g];
            em_engine::evolve::mutate(&c.genome, key, &parent, &mut child);
            b.restructure(&c.genome, key.derive(16), &parent, &mut child);
            match on(&child) - 3 {
                1 => more += 1,
                -1 => fewer += 1,
                0 => same += 1,
                d => panic!("the number of units changed by {d} in one birth"),
            }
        }
        (more, fewer, same)
    };
    let near = |got: u64, rate: f64| (got as f64 - rate * births as f64).abs() < 4.0 * (rate * (1.0 - rate) * births as f64).sqrt() + 1.0;
    // Each rate alone does its one thing, at its own rate.
    let (more, fewer, _) = count(&rates(0.25, 0.0, 0.0));
    assert!(near(more, 0.25) && fewer == 0, "switching on alone: {more} gained, {fewer} lost");
    let (more, fewer, _) = count(&rates(0.0, 0.4, 0.0));
    assert!(near(more, 0.4) && fewer == 0, "copying alone: {more} gained, {fewer} lost");
    let (more, fewer, _) = count(&rates(0.0, 0.0, 0.15));
    assert!(more == 0 && near(fewer, 0.15), "removing alone: {more} gained, {fewer} lost");
    // Together: a unit is gained at the two rates added, and lost at the third.
    let (more, fewer, same) = count(&cfg);
    assert!(near(more, 0.3) && near(fewer, 0.05) && same == births - more - fewer, "together: {more} gained, {fewer} lost");
    // A brain that only ever removes ends with one unit and keeps it.
    let only_remove = rates(0.0, 0.0, 1.0);
    let mut line = parent.clone();
    for k in 0..10u64 {
        let mut child = vec![0.0f32; g];
        em_engine::evolve::mutate(&only_remove.genome, Key(k), &line, &mut child);
        b.restructure(&only_remove.genome, Key(k).derive(16), &line, &mut child);
        line = child;
    }
    assert_eq!(on(&line), 1);

    // A whole run repeats and resumes exactly.
    let (a, c) = (tmp("grow-rates-a"), tmp("grow-rates-c"));
    let seeds = [0, 1];
    let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
    runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, stop_at: Some(5), ..Default::default() }).unwrap();
    let (dc, pc) = runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&dc), "separate rates, resumed on 3 threads against uninterrupted on 1");
    let mean = store::read_cols(&runner::seed_dir(&da, 0).join("generations.parquet"), &["units_mean"]).unwrap().remove(0);
    assert!(mean[0] == 3.0 && mean.iter().any(|m| *m != 3.0), "the number of units never moved: {mean:?}");
    for d in [a, c] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// `grow-plastic`: the plastic brain with a number of units that is
/// inherited. A unit that does not exist cannot be learned back into
/// existence, a copied unit leaves the brain doing and learning what it
/// did, and the plastic brain itself is as it was.
#[test]
fn a_plastic_brain_that_can_grow_keeps_what_a_copied_unit_did_and_learned() {
    use em_engine::brain;
    use em_engine::config::micro;
    use em_engine::key::Key;
    assert_eq!(ARCHITECTURES, ["reflex", "recurrent", "plastic", "insect"]);
    assert!(brain::registered().iter().any(|n| n == "grow-plastic"));
    assert!(brain::register("grow-plastic", brain::grow_plastic::factory()).is_err(), "the name is taken");
    let rates = |on: f32, copy: f32, remove: f32| {
        let mut c = growing();
        c.name = "gate-grow-plastic".into();
        c.brain.architecture = "grow-plastic".into();
        c.genome.structure_rate = 0.0;
        (c.genome.structure_on_rate, c.genome.structure_copy_rate, c.genome.structure_remove_rate) = (on, copy, remove);
        c
    };
    let cfg = rates(0.1, 0.2, 0.1);
    assert!(cfg.validate().is_ok());
    for wrong in [|c: &mut Config| c.genome.encoding = "compressed".into(), |c: &mut Config| c.brain.backend = "gpu".into(), |c: &mut Config| c.brain.start_hidden = 13] {
        let mut c = cfg.clone();
        c.genome.zero_rate = 0.0;
        wrong(&mut c);
        assert!(c.validate().is_err());
    }
    // The shared rate works on this brain too.
    let mut shared = cfg.clone();
    (shared.genome.structure_on_rate, shared.genome.structure_copy_rate, shared.genome.structure_remove_rate, shared.genome.structure_rate) = (0.0, 0.0, 0.0, 0.3);
    assert!(shared.validate().is_ok());

    let run = Run::new(Arc::new(cfg.clone()), 1);
    let b = run.brain.as_ref();
    let l = b.layout().clone();
    let (g, s, h) = (l.genome_len, l.state_len, 12usize);
    assert!(l.name == "grow-plastic" && !l.rates.is_empty(), "it is a plastic brain, with learning rates that can be switched off");
    // The plastic brain of the same size: the same state, and a genome
    // that is shorter by the mask.
    let mut plain_cfg = cfg.clone();
    plain_cfg.brain.architecture = "plastic".into();
    (plain_cfg.genome.structure_on_rate, plain_cfg.genome.structure_copy_rate, plain_cfg.genome.structure_remove_rate) = (0.0, 0.0, 0.0);
    plain_cfg.brain.start_hidden = 0;
    let plastic = Run::new(Arc::new(plain_cfg), 1);
    let pl = plastic.brain.layout().clone();
    assert_eq!((pl.genome_len + h, pl.state_len), (g, s));
    let masks = |genome: &[f32]| genome[g - h..].to_vec();
    let on = |genome: &[f32]| masks(genome).iter().filter(|&&m| m != 0.0).count();
    let develop = |genome: &[f32]| {
        let mut state = vec![0.0f32; s];
        b.develop(genome, &[Key(7)], &mut state);
        state
    };
    let sense = |t: u64| -> Vec<f32> { (0..l.obs).map(|j| Key(t).derive(j as u64).f32()).collect() };

    // Generation 0: three units each, and only those are wired and paid for.
    for row in run.genomes.chunks_exact(g).take(16) {
        assert_eq!(masks(row), [vec![1.0; 3], vec![0.0; 9]].concat());
        let st = develop(row);
        assert_eq!(b.units(&st), Some(3));
        let used = b.structure(&st);
        assert!(used.neurons_used <= 3 && used.synapses_used <= (3 * l.obs + 3 * 3) as u32, "{used:?}");
    }
    // With every unit switched on it is the plastic brain, step for step.
    {
        let mut all = run.genomes[..g].to_vec();
        all[g - h..].fill(1.0);
        let (mut sa, mut sb) = (develop(&all), vec![0.0f32; s]);
        plastic.brain.develop(&all[..g - h], &[Key(7)], &mut sb);
        assert_eq!(sa, sb);
        for t in 0..50u64 {
            let (mut aa, mut ab) = (vec![0.0f32; 3], vec![0.0f32; 3]);
            b.step(&mut sa, &[0], &sense(t), &mut aa);
            plastic.brain.step(&mut sb, &[0], &sense(t), &mut ab);
            assert!(aa == ab && sa == sb, "with every unit on, tick {t} differs from the plastic brain");
        }
    }
    // A life does not learn a unit into existence: after 400 ticks the
    // brain still has three units and uses no more synapses than it could.
    {
        let mut st = develop(&run.genomes[..g]);
        let before = b.structure(&st);
        for t in 0..400u64 {
            let mut act = vec![0.0f32; 3];
            b.step(&mut st, &[0], &sense(t), &mut act);
        }
        let after = b.structure(&st);
        assert_eq!(b.units(&st), Some(3));
        assert!(after.synapses_used <= (3 * l.obs + 3 * 3) as u32 && after.neurons_used <= 3, "before {before:?}, after {after:?}");
    }

    // The largest difference between two brains' actions over a life of
    // 400 ticks with the same senses.
    let apart = |x: &[f32], y: &[f32]| {
        let (mut sa, mut sb) = (develop(x), develop(y));
        let mut worst = 0.0f32;
        for t in 0..400u64 {
            let (mut aa, mut ab) = (vec![0.0f32; 3], vec![0.0f32; 3]);
            b.step(&mut sa, &[0], &sense(t), &mut aa);
            b.step(&mut sb, &[0], &sense(t), &mut ab);
            worst = aa.iter().zip(&ab).map(|(p, q)| (p - q).abs()).fold(worst, f32::max);
        }
        worst
    };
    let cost = |genome: &[f32]| b.cost(&develop(genome), micro(0.002), micro(0.0002));
    let parent = run.genomes[..g].to_vec();
    let child_of = |c: &Config, k: u64| {
        let key = Key(9000 + k);
        let mut child = vec![0.0f32; g];
        em_engine::evolve::mutate(&c.genome, key, &parent, &mut child);
        let mut plain = child.clone();
        plain[g - h..].copy_from_slice(&parent[g - h..]);
        b.restructure(&c.genome, key.derive(16), &parent, &mut child);
        assert!(masks(&child).iter().all(|&m| m == 0.0 || m == 1.0), "the mask is exact");
        (plain, child)
    };
    // Copies: the brain does and learns exactly what it did, for a whole
    // life, weights at the clip or not. The copy reads what a unit that
    // exists reads, and it has a price.
    let copies = rates(0.0, 1.0, 0.0);
    let read = l.matrices[0].clone();
    for k in 0..200u64 {
        let (plain, child) = child_of(&copies, k);
        assert_eq!(on(&child), 4);
        assert!(cost(&child) > cost(&plain), "a copied unit has a price");
        assert_eq!(apart(&plain, &child), 0.0, "birth {k}: a copy changed what the brain does");
        let v = (0..h).find(|&u| masks(&child)[u] != masks(&plain)[u]).unwrap();
        let reads = |genome: &[f32], u: usize| (0..read.cols).map(|j| genome[read.offset + j * read.rows + u]).collect::<Vec<f32>>();
        assert!((0..3).any(|u| reads(&child, u) == reads(&child, v)), "the new unit reads what none of the old ones reads");
    }
    // A unit switched on is new: most change what the brain does.
    let fresh = rates(1.0, 0.0, 0.0);
    let changed = (0..200u64).filter(|&k| {
        let (plain, child) = child_of(&fresh, k);
        assert!(on(&child) == 4 && cost(&child) > cost(&plain));
        apart(&plain, &child) > 1e-3
    });
    assert!(changed.count() >= 150);
    // A unit removed costs less, and the last one stays.
    let fewer = rates(0.0, 0.0, 1.0);
    for k in 0..50u64 {
        let (plain, child) = child_of(&fewer, k);
        assert!(on(&child) == 2 && cost(&child) < cost(&plain));
    }

    // A whole run: the books balance, and the number of units moves.
    let mut run = Run::new(Arc::new(cfg.clone()), 2);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..6 {
        run.begin_generation();
        while run.world.tick < run.world.lifetime {
            run.step();
            assert!(run.world.ledger.balanced(), "ledger does not add up with the grow-plastic brain: {:?}", run.world.ledger);
        }
        for i in 0..run.n {
            seen.insert(run.brain.units(&run.states[i * s..(i + 1) * s]).unwrap());
        }
        run.rank_by_energy();
        run.breed();
    }
    assert!(seen.len() >= 3, "creatures with {seen:?} units");

    // Exact repeat and resume, with the units in the log, and a replay.
    let (a, c) = (tmp("grow-plastic-a"), tmp("grow-plastic-c"));
    let seeds = [0, 1];
    let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
    runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, stop_at: Some(5), ..Default::default() }).unwrap();
    let (dc, pc) = runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&dc), "grow-plastic, resumed on 3 threads against uninterrupted on 1");
    let log = |col: &str| store::read_cols(&runner::seed_dir(&da, 0).join("generations.parquet"), &[col]).unwrap().remove(0);
    let (mean, most) = (log("units_mean"), log("units_max"));
    assert_eq!((mean.len(), mean[0], most[0]), (12, 3.0, 3.0), "generation 0 has the starting units");
    assert!(mean.iter().any(|m| *m != 3.0), "the number of units never moved: {mean:?}");
    let mut session = Session::from_replay(&store::replay_path(&runner::seed_dir(&da, 0), 6), None).unwrap();
    session.seek(200);
    assert_eq!(session.check(), Check::Verified);
    for d in [a, c] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// `world.regrow_in_region`: an eaten item regrows in the region it was
/// eaten in. The number of items of each food type in each region then
/// stays what it was when the food was laid out, in both modes. Off by
/// default, where food regrows anywhere and a run is what it always was.
#[test]
fn food_regrows_in_the_region_it_was_eaten_in() {
    use em_engine::world::World;
    // The same config three times: without the setting, with it false, and with it true.
    let with = |mode: &str, setting: &str| {
        let mut c = Config::from_yaml(&format!(
            "
name: gate-regrow
world: {{ size: [32, 32], food_count: 120, fixity: 1.0, regions: 2{setting} }}
population: 96
lifetime_ticks: 300
generations: 12
brain: {{ architecture: recurrent, max_hidden: 8 }}
genome: {{ mutation_sigma: 0.05 }}
ecology: {{ reproduce_at: 45, child_energy: 20, max_age: 500 }}
log: {{ checkpoint_every: 4, replay_every: 6 }}
"
        ))
        .unwrap();
        c.mode = mode.into();
        c
    };
    let (plain, off, on) = (with("ecological", ""), with("ecological", ", regrow_in_region: false"), with("ecological", ", regrow_in_region: true"));
    assert!(!plain.world.regrow_in_region && !plain.canonical().contains("regrow_in_region"), "the default must stay out of the frozen config");
    assert!(off.canonical() == plain.canonical() && off.hash() == plain.hash(), "the setting at false is the config without it");
    assert!(on.canonical().contains("\"regrow_in_region\":true") && on.hash() != plain.hash());
    // With one region there is nothing for it to do, and the gpu backend
    // does not take regions at all.
    let mut one = on.clone();
    one.world.regions = 1;
    assert!(one.validate().unwrap_err().contains("regions above 1"));
    let mut gpu = with("generational", ", regrow_in_region: true");
    gpu.brain.backend = "gpu".into();
    assert!(gpu.validate().unwrap_err().contains("cpu backend only"));

    // Items by [region][food type], eaten or standing. An eaten item
    // waits where it was eaten until it regrows.
    let table = |w: &World| {
        let mut t = [[0u32; 2]; 2];
        for j in 0..w.fx.len() {
            t[w.region_of(w.fx[j]) as usize][w.ftype[j] as usize] += 1;
        }
        t
    };
    // One life or epoch, checked at every tick: (items that regrew, ticks
    // at which the table was not the one the life began with).
    let live = |run: &mut Run| {
        let start = table(&run.world);
        let (mut regrown, mut moved) = (0u32, 0u32);
        while run.world.tick < run.world.lifetime {
            let before = run.world.fx.clone();
            run.step();
            assert!(run.world.ledger.balanced(), "ledger does not add up: {:?}", run.world.ledger);
            regrown += before.iter().zip(&run.world.fx).filter(|(a, b)| a != b).count() as u32;
            moved += (table(&run.world) != start) as u32;
            for j in 0..run.world.fx.len() {
                assert!(run.world.fx[j] >= 0.0 && run.world.fx[j] < run.world.body.w && run.world.fy[j] >= 0.0 && run.world.fy[j] < run.world.body.h, "food item {j} is outside the world");
            }
        }
        (start, regrown, moved)
    };

    // Ecological, 15 epochs of one continuing world, 4,500 ticks. The table
    // of the first tick is the table of every later one.
    for seed in [3, 4] {
        let mut run = Run::new(Arc::new(on.clone()), seed);
        let (mut first, mut regrown) = (None, 0);
        for _ in 0..15 {
            run.begin_generation();
            let (start, n, moved) = live(&mut run);
            assert_eq!(moved, 0, "seed {seed}: an item changed region");
            assert_eq!(*first.get_or_insert(start), start, "seed {seed}: the table changed between epochs");
            regrown += n;
            run.eco_rows(false);
            run.end_epoch();
        }
        let t = first.unwrap();
        println!("ecological seed {seed}: {regrown} items regrew, table {t:?}");
        assert!(regrown > 300, "seed {seed}: only {regrown} items regrew, so the test saw too little");
        assert!(t.iter().flatten().all(|&n| n >= 15) && t.iter().flatten().sum::<u32>() == 120, "the food was not laid out over both regions: {t:?}");
    }
    // The same world without the setting: food changes region as it
    // regrows, which is what the setting is for.
    {
        let mut run = Run::new(Arc::new(plain.clone()), 3);
        let mut moved = 0;
        for _ in 0..15 {
            run.begin_generation();
            moved += live(&mut run).2;
            run.eco_rows(false);
            run.end_epoch();
        }
        println!("without the setting the table differed from its start at {moved} of 4500 ticks");
        assert!(moved > 1000, "without the setting the table should not stand still, and it moved at only {moved} ticks");
    }
    // Generations: every life lays its food out afresh, and inside a life
    // the table stands still.
    {
        let mut run = Run::new(Arc::new(with("generational", ", regrow_in_region: true")), 5);
        let mut regrown = 0;
        for _ in 0..6 {
            run.begin_generation();
            let (_, n, moved) = live(&mut run);
            assert_eq!(moved, 0, "an item changed region inside a life");
            regrown += n;
            run.rank_by_energy();
            run.breed();
        }
        println!("generations: {regrown} items regrew in 6 lives");
        assert!(regrown > 100, "only {regrown} items regrew");
    }

    // Exact repeat and resume in both modes, and a replay that verifies.
    for mode in ["ecological", "generational"] {
        let cfg = with(mode, ", regrow_in_region: true");
        let (a, c) = (tmp(&format!("regrow-{mode}-a")), tmp(&format!("regrow-{mode}-c")));
        let seeds = [0, 1];
        let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
        runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, stop_at: Some(5), ..Default::default() }).unwrap();
        let (dc, pc) = runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
        assert!(pc.iter().all(|p| p.complete));
        assert_same(&outputs(&da), &outputs(&dc), &format!("regrow in region, {mode}, resumed on 3 threads against uninterrupted on 1"));
        if mode == "generational" {
            let mut s = Session::from_replay(&store::replay_path(&runner::seed_dir(&da, 0), 6), None).unwrap();
            s.seek(250);
            assert_eq!(s.check(), Check::Verified);
        }
        for d in [a, c] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
    // A run that names the setting as false writes the bytes of a run
    // that does not name it.
    {
        let (a, b) = (tmp("regrow-plain"), tmp("regrow-off"));
        let (da, _) = runner::run_all(plain.clone(), &a, &[0], &Options { threads: 1, ..Default::default() }).unwrap();
        let (db, _) = runner::run_all(off.clone(), &b, &[0], &Options { threads: 1, ..Default::default() }).unwrap();
        assert_same(&outputs(&da), &outputs(&db), "the setting at false against the setting left out");
        for d in [a, b] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// `world.good_with_diet`: a diet together with the world's good food. A
/// bite pays by the diet only where and when the world says its type is
/// food, and is a bad bite for everyone otherwise. Off by default, and a
/// diet alone means what it meant.
#[test]
fn a_diet_in_a_world_with_good_food_needs_both() {
    use em_engine::body::{decode_action, ACT, NO_FOOD};
    use em_engine::config::micro;
    let mut diet = small("recurrent");
    diet.world.fixity = 1.0;
    diet.world.reliability = 1.0;
    diet.probes.clear();
    diet.genome.diet = true;
    assert!(diet.validate().is_ok() && !diet.canonical().contains("good_with_diet"));
    // Without the setting, regions and a changing good food are still refused.
    let mut refused = diet.clone();
    refused.world.regions = 2;
    assert!(refused.validate().unwrap_err().contains("world.good_with_diet"));
    // And the setting means nothing without a diet.
    let mut alone = small("recurrent");
    alone.world.good_with_diet = true;
    assert!(alone.validate().unwrap_err().contains("needs genome.diet"));

    let mut both = diet.clone();
    both.world.good_with_diet = true;
    both.world.regions = 2;
    both.world.change_between = 0.5;
    both.world.change_within = 0.5;
    both.world.cue_reliability = 0.9;
    assert!(both.validate().is_ok() && both.canonical().contains("\"good_with_diet\":true"));
    let mut fixity = diet.clone();
    fixity.world.good_with_diet = true;
    fixity.world.fixity = 0.5;
    assert!(fixity.validate().is_ok(), "a diet with a good food that changes by fixity");

    for mode in ["generational", "ecological"] {
        let mut cfg = both.clone();
        cfg.mode = mode.into();
        let (e_bite, e_bad) = (micro(cfg.world.bite_energy), micro(cfg.world.bad_bite_energy));
        let mut run = Run::new(Arc::new(cfg), 6);
        let g = run.genome_len();
        // Bites of food that is food here, and of food that is not.
        let (mut food, mut not_food, mut lied) = (0u64, 0u64, 0u64);
        for _ in 0..3 {
            run.begin_generation();
            let half = run.world.body.w * 0.5;
            while run.world.tick < run.world.lifetime {
                run.think();
                let w = &run.world;
                let base = w.good_now();
                let mut left = w.famount.clone();
                let (mut gain, mut bad) = (0i64, 0i64);
                for &i in &w.live {
                    let i = i as usize;
                    let f = w.touch[i];
                    if decode_action(&w.act[i * ACT..(i + 1) * ACT]).2 && f != NO_FOOD && left[f as usize] > 0 {
                        let f = f as usize;
                        left[f] -= 1;
                        // Worked out here: the world's say, then the diet's.
                        let here = (base + (w.fx[f] >= half) as u8) % 2;
                        let is_food = (w.ftype[f] == here) != w.miscued(f);
                        lied += w.miscued(f) as u64;
                        if is_food {
                            let s0 = 0.5 * (1.0 + em_engine::detmath::squash(run.genomes[(i + 1) * g - 1])) as f64;
                            let s = if w.ftype[f] == 0 { s0 } else { 1.0 - s0 };
                            gain += (e_bite as f64 * s).round() as i64;
                            bad += (e_bad as f64 * (1.0 - s)).round() as i64;
                            food += 1;
                        } else {
                            bad += e_bad;
                            not_food += 1;
                        }
                    }
                }
                run.settle();
                let l = run.world.ledger;
                assert!(l.balanced(), "ledger does not add up: {l:?}");
                assert_eq!((l.gained, l.bad_food), (gain, bad), "{mode}: a bite pays by the world and the diet together");
            }
            if run.eco.is_some() {
                run.eco_rows(false);
                run.end_epoch();
            } else {
                run.rank_by_energy();
                run.breed();
            }
        }
        assert!(food > 0 && not_food > 0 && lied > 0, "{mode}: {food} bites of food, {not_food} of what is not food here, {lied} of lying items");
    }

    // The control that the setting makes possible: one region and one good
    // food that never changes. Only that food type ever gives anything.
    let mut one = diet.clone();
    one.world.good_with_diet = true;
    let mut run = Run::new(Arc::new(one), 2);
    run.begin_generation();
    let good = run.world.good_now();
    let mut gained_from = [0i64; 2];
    while run.world.tick < run.world.lifetime {
        run.think();
        let w = &run.world;
        let eaters: Vec<(usize, u8)> = w.live.iter().map(|&i| i as usize).filter(|&i| decode_action(&w.act[i * ACT..(i + 1) * ACT]).2 && w.touch[i] != NO_FOOD).map(|i| (i, w.ftype[w.touch[i] as usize])).collect();
        let before: Vec<i64> = eaters.iter().map(|&(i, _)| run.world.energy[i]).collect();
        let types: std::collections::BTreeSet<u8> = eaters.iter().map(|e| e.1).collect();
        run.settle();
        // A tick where every bite was of one type says what that type gave.
        if types.len() == 1 {
            gained_from[*types.iter().next().unwrap() as usize] += run.world.ledger.gained;
        }
        let _ = before;
    }
    assert!(gained_from[good as usize] > 0, "the good food gave nothing");
    assert_eq!(gained_from[1 - good as usize], 0, "the other food type gave energy in a world where it is never food");

    // Exact repeat and resume with everything on.
    let (a, c) = (tmp("dietworld-a"), tmp("dietworld-c"));
    let (da, _) = runner::run_all(both.clone(), &a, &[0, 1], &Options { threads: 1, ..Default::default() }).unwrap();
    runner::run_all(both.clone(), &c, &[0, 1], &Options { threads: 3, stop_at: Some(5), ..Default::default() }).unwrap();
    let (dc, pc) = runner::run_all(both, &c, &[0, 1], &Options { threads: 3, ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&dc), "diet in a world with good food, resumed on 3 threads against uninterrupted on 1");
    for d in [a, c] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// `world.barrier_leak`: a barrier between food regions. A move that would
/// take a creature into another region goes through with the chance of the
/// leak, a child starts on its parent's side, and at 0 no creature and no
/// line of descent changes region. Off by default, and a run without it is
/// what it always was.
#[test]
fn a_barrier_between_food_regions_leaks_as_much_as_it_is_set_to() {
    use em_engine::evolve::extra;
    let read_wide = |width: u32, world: &str, log: &str| {
        Config::from_yaml(&format!(
            "
name: gate-barrier
world: {{ size: [{width}, 32], food_count: 120, fixity: 1.0, bad_bite_energy: 0.5, regions: 2{world} }}
population: 96
lifetime_ticks: 300
generations: 12
brain: {{ architecture: recurrent, max_hidden: 8 }}
genome: {{ mutation_sigma: 0.05 }}
ecology: {{ reproduce_at: 30, child_energy: 14, max_age: 500 }}
log: {{ checkpoint_every: 4, replay_every: 6{log} }}
"
        ))
    };
    let read = |world: &str, log: &str| read_wide(32, world, log);
    let with = |mode: &str, world: &str, log: &str| {
        let mut c = read(world, log).unwrap();
        c.mode = mode.into();
        c
    };
    let plain = with("ecological", "", "");
    let open = with("ecological", ", barrier_leak: 1.0", ", region_crossings: false");
    assert!(plain.world.barrier_leak == 1.0 && !plain.canonical().contains("barrier_leak") && !plain.canonical().contains("region_crossings"), "the defaults must stay out of the frozen config");
    assert!(open.canonical() == plain.canonical() && open.hash() == plain.hash(), "a leak of 1 is the config without a barrier");
    let leaky = with("ecological", ", barrier_leak: 0.3", "");
    assert!(leaky.canonical().contains("\"barrier_leak\":0.3") && leaky.hash() != plain.hash() && leaky.validate().is_ok());
    let counted = with("ecological", "", ", region_crossings: true");
    assert!(counted.canonical().contains("\"region_crossings\":true") && counted.hash() != plain.hash() && counted.validate().is_ok());
    // A barrier needs a boundary to stand on, a chance is from 0 to 1, and
    // the gpu backend does not take regions at all.
    for (setting, says) in [(", barrier_leak: 1.5", "from 0 to 1"), (", barrier_leak: -0.1", "from 0 to 1")] {
        assert!(read(setting, "").unwrap_err().contains(says));
    }
    let mut one = leaky.clone();
    one.world.regions = 1;
    assert!(one.validate().unwrap_err().contains("world.barrier_leak needs world.regions above 1"));
    let mut one = counted.clone();
    one.world.regions = 1;
    assert!(one.validate().unwrap_err().contains("log.region_crossings needs world.regions above 1"));
    let mut gpu = with("generational", ", barrier_leak: 0.3", "");
    gpu.brain.backend = "gpu".into();
    assert!(gpu.validate().unwrap_err().contains("cpu backend only"));

    // An ecological world for 15 epochs. Returns the crossings and the
    // moves held back, by the world's own count. At every tick each
    // creature is in the region of its line, where `lines` says so: a
    // newborn takes the region its parent is in, and a newcomer the one
    // it lands in. Without `lines` the test counts the changes of region
    // itself and sets them beside the world's count.
    let live = |cfg: &Config, seed: u32, lines: bool| {
        let mut run = Run::new(Arc::new(cfg.clone()), seed);
        let n = run.n;
        let (mut crossings, mut held, mut seen, mut births, mut level) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut region_of_id: BTreeMap<i64, u8> = BTreeMap::new();
        for _ in 0..15 {
            run.begin_generation();
            while run.world.tick < run.world.lifetime {
                let before: Vec<(i64, bool, u8)> = (0..n).map(|i| (run.eco.as_ref().unwrap().ids[i], run.world.alive(i), run.world.region_of(run.world.x[i]))).collect();
                run.step();
                assert!(run.world.ledger.balanced(), "ledger does not add up: {:?}", run.world.ledger);
                let eco = run.eco.as_ref().unwrap();
                for i in 0..n {
                    let here = run.world.region_of(run.world.x[i]);
                    assert!(run.world.x[i] >= 0.0 && run.world.x[i] < run.world.body.w, "creature {i} is outside the world");
                    if eco.ids[i] == before[i].0 {
                        // The same creature as a tick ago. A dead one stays where it fell.
                        if before[i].1 {
                            seen += (here != before[i].2) as u64;
                        }
                        if lines && run.world.alive(i) {
                            let home = *region_of_id.entry(eco.ids[i]).or_insert(before[i].2);
                            assert_eq!(here, home, "seed {seed}: creature {} changed region", eco.ids[i]);
                        }
                    } else if lines {
                        // Born on this tick, beside its parent or as a newcomer.
                        let home = match eco.parent_ids[i] {
                            -1 => here,
                            p => {
                                births += 1;
                                let slot = (0..n).find(|&k| eco.ids[k] == p).expect("a parent outlives the tick its child is born on");
                                assert_eq!(here, run.world.region_of(run.world.x[slot]), "seed {seed}: a child was born across the barrier from its parent");
                                // A child whose place would have been across is born level with its parent.
                                level += (run.world.x[i] == run.world.x[slot]) as u64;
                                region_of_id[&p]
                            }
                        };
                        assert_eq!(here, home, "seed {seed}: a child left the region of its line");
                        region_of_id.insert(eco.ids[i], home);
                    }
                }
            }
            let row = run.stats((0.0, 0.0), None, None);
            assert_eq!((row.extra[extra::REGION_CROSSINGS], row.extra[extra::REGION_HELD]), (run.world.crossings as f64, run.world.held as f64), "the logged row is not the world's count");
            crossings += run.world.crossings;
            held += run.world.held;
            run.eco_rows(false);
            run.end_epoch();
        }
        (crossings, held, seen, births, level)
    };

    // A leak of 0: no creature changes region and no line does, in 4,500
    // ticks of each of two seeds, and the barrier was pushed against.
    // The second world is 8 wide, so that every birth is near a boundary
    // and many children would have been born across one.
    for (width, seed) in [(32, 3), (32, 4), (8, 3), (8, 4)] {
        let mut cfg = read_wide(width, ", barrier_leak: 0.0", "").unwrap();
        cfg.mode = "ecological".into();
        let (crossings, held, _, births, level) = live(&cfg, seed, true);
        println!("leak 0, width {width}, seed {seed}: {crossings} crossings, {held} moves held back, {births} births checked, {level} of them level with the parent");
        assert_eq!(crossings, 0, "seed {seed}: a creature crossed a closed barrier");
        assert!(held > 300 && births > 20, "width {width}, seed {seed}: the barrier was pushed against only {held} times with {births} births, so the test saw too little");
        assert!(width != 8 || level > 5, "width {width}, seed {seed}: only {level} children were born level with a parent at the barrier");
    }
    // Between 0 and 1 the share of attempts that go through is the leak,
    // the test's own count of changes of region is the world's but for a
    // creature it cannot see. The runs are different runs with different
    // populations, so their raw counts are not set against each other here.
    for (setting, leak) in [(", barrier_leak: 0.6", 0.6), (", barrier_leak: 0.3", 0.3), (", barrier_leak: 0.1", 0.1), (", barrier_leak: 0.02", 0.02)] {
        let (mut crossings, mut held) = (0, 0);
        for seed in [3, 4] {
            let (c, h, seen, _, _) = live(&with("ecological", setting, ""), seed, false);
            // The test cannot see the last move of a creature that died on
            // the tick it crossed and whose slot went to a newborn at once.
            assert!(seen <= c && c - seen <= 2 + c / 100, "leak {leak}, seed {seed}: the world counted {c} crossings and the test saw {seen}");
            crossings += c;
            held += h;
        }
        let share = crossings as f64 / (crossings + held) as f64;
        println!("leak {leak}: {crossings} crossings, {held} held back, share through {share:.4}");
        assert!(crossings + held > 1500, "leak {leak}: only {} attempts", crossings + held);
        assert!((share - leak).abs() < 0.2 * leak + 0.01, "leak {leak}: {share:.4} of the attempts went through");
    }
    // Without a barrier, counting changes nothing in the world: the run
    // that counts is the plain run tick for tick, and nothing is held.
    {
        let (mut a, mut b) = (Run::new(Arc::new(plain.clone()), 3), Run::new(Arc::new(counted.clone()), 3));
        // The config hash seeds a run, so give both the same root.
        b.root = a.root;
        b.reseed_from_root();
        let mut crossings = 0;
        for _ in 0..6 {
            a.begin_generation();
            b.begin_generation();
            while a.world.tick < a.world.lifetime {
                a.step();
                b.step();
                assert_eq!(a.world.digest(), b.world.digest(), "counting crossings changed the world");
            }
            assert!(a.world.crossings == 0 && b.world.held == 0);
            crossings += b.world.crossings;
            for r in [&mut a, &mut b] {
                r.eco_rows(false);
                r.end_epoch();
            }
        }
        println!("no barrier: {crossings} crossings in 6 epochs of one seed");
        assert!(crossings > 100, "an open world had only {crossings} crossings in 6 epochs");
        assert!(store::gen_fields(&plain).extra.is_empty() && store::gen_fields(&counted).extra == vec![extra::REGION_CROSSINGS, extra::REGION_HELD] && store::gen_fields(&leaky).extra == vec![extra::REGION_CROSSINGS, extra::REGION_HELD]);
    }

    // Generations. Every creature starts its life in the region its parent
    // ended in, and at a leak of 0 it never leaves the region of its
    // ancestor of generation 0.
    {
        let mut run = Run::new(Arc::new(with("generational", ", barrier_leak: 0.0", "")), 5);
        let n = run.n;
        let mut first: Vec<u8> = Vec::new();
        let mut held = 0;
        for gen in 0..8 {
            run.begin_generation();
            let start: Vec<u8> = (0..n).map(|i| run.world.region_of(run.world.x[i])).collect();
            if gen == 0 {
                assert!(run.sides.iter().all(|&s| s == em_engine::world::NO_SIDE));
                assert!(start.iter().any(|&r| r == 0) && start.iter().any(|&r| r == 1), "generation 0 should be scattered over both regions");
                first = start.clone();
            } else {
                assert_eq!(start, run.sides, "a creature did not start on the side it was given");
            }
            while run.world.tick < run.world.lifetime {
                run.step();
                for i in 0..n {
                    assert_eq!(run.world.region_of(run.world.x[i]), first[run.roots[i] as usize], "generation {gen}: creature {i} is not in the region of its first ancestor");
                }
            }
            assert_eq!(run.world.crossings, 0);
            held += run.world.held;
            let ends: Vec<u8> = (0..n).map(|i| run.world.region_of(run.world.x[i])).collect();
            run.rank_by_energy();
            run.breed();
            for i in 0..n {
                assert_eq!(run.sides[i], ends[run.parents[i] as usize], "a child was not given its parent's side");
            }
        }
        println!("generations, leak 0: {held} moves held back in 8 lives");
        assert!(held > 100, "only {held} moves were held back");
    }

    // Exact repeat and resume in both modes, on other thread counts, and a
    // replay that verifies. A run with generations keeps the sides in its
    // checkpoints and replays.
    for mode in ["ecological", "generational"] {
        let cfg = with(mode, ", barrier_leak: 0.3", "");
        let (a, c) = (tmp(&format!("barrier-{mode}-a")), tmp(&format!("barrier-{mode}-c")));
        let seeds = [0, 1];
        let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
        runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, stop_at: Some(5), ..Default::default() }).unwrap();
        let (dc, pc) = runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
        assert!(pc.iter().all(|p| p.complete));
        assert_same(&outputs(&da), &outputs(&dc), &format!("barrier, {mode}, resumed on 3 threads against uninterrupted on 1"));
        let cols = store::read_cols(&runner::seed_dir(&da, 0).join("generations.parquet"), &["region_crossings", "region_held"]).unwrap();
        assert!(cols[0].len() == 12 && cols[0].iter().sum::<f64>() > 0.0 && cols[1].iter().sum::<f64>() > 0.0, "{mode}: the log should hold the crossings and the moves held back: {cols:?}");
        if mode == "generational" {
            let mut s = Session::from_replay(&store::replay_path(&runner::seed_dir(&da, 0), 6), None).unwrap();
            s.seek(250);
            assert_eq!(s.check(), Check::Verified);
        }
        for d in [a, c] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
    // A run that names a leak of 1 writes the bytes of a run that names no barrier.
    {
        let (a, b) = (tmp("barrier-plain"), tmp("barrier-open"));
        let (da, _) = runner::run_all(plain.clone(), &a, &[0], &Options { threads: 1, ..Default::default() }).unwrap();
        let (db, _) = runner::run_all(open.clone(), &b, &[0], &Options { threads: 1, ..Default::default() }).unwrap();
        assert_same(&outputs(&da), &outputs(&db), "a leak of 1 against no barrier named");
        for d in [a, b] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// `world.ramp_start`: a ramp of the bad bite that starts late. The cost
/// stays where it began until that generation or epoch, moves to its final
/// value over `ramp_generations`, and holds. At 0 the ramp starts at once,
/// as it always did.
#[test]
fn a_ramp_of_the_bad_bite_can_start_late() {
    use em_engine::config::micro;
    let read = |ramp: &str| {
        Config::from_yaml(&format!(
            "
name: gate-ramp
world: {{ size: [32, 32], food_count: 96, fixity: 1.0, bad_bite_energy: 2.5, bad_bite_energy_final: 0.5{ramp} }}
population: 64
lifetime_ticks: 60
generations: 12
brain: {{ architecture: recurrent, max_hidden: 8 }}
ecology: {{ reproduce_at: 45, child_energy: 20, max_age: 500 }}
log: {{ checkpoint_every: 4, replay_every: 0 }}
"
        ))
    };
    let with = |mode: &str, ramp: &str| {
        let mut c = read(ramp).unwrap();
        c.mode = mode.into();
        c
    };
    let early = with("generational", ", ramp_generations: 4");
    let named = with("generational", ", ramp_generations: 4, ramp_start: 0");
    assert!(!early.canonical().contains("ramp_start") && named.canonical() == early.canonical() && named.hash() == early.hash(), "a start of 0 is the config without one");
    let late = with("generational", ", ramp_generations: 4, ramp_start: 3");
    assert!(late.canonical().contains("\"ramp_start\":3") && late.hash() != early.hash() && late.validate().is_ok());
    assert!(read(", ramp_start: 3").unwrap_err().contains("world.ramp_start needs world.ramp_generations above 0"));
    // The ramp that starts at once is the straight line it always was.
    for g in 0..12u32 {
        let line = 2.5 + (0.5 - 2.5) * (g as f64 / 4.0).min(1.0);
        assert_eq!(early.bad_bite_at(g), line, "generation {g}");
    }
    // Late: flat until the start, a straight line over the ramp, flat after.
    let want = [2.5, 2.5, 2.5, 2.5, 2.0, 1.5, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5];
    for (g, &w) in want.iter().enumerate() {
        assert_eq!(late.bad_bite_at(g as u32), w, "generation {g}");
    }
    assert_eq!(late.bad_bite_at(u32::MAX), 0.5);
    // A step: one generation of ramp.
    let step = with("generational", ", ramp_generations: 1, ramp_start: 5");
    for g in 0..12u32 {
        assert_eq!(step.bad_bite_at(g), if g <= 5 { 2.5 } else { 0.5 }, "generation {g}");
    }
    // The world of every generation and of every epoch has that cost.
    for mode in ["generational", "ecological"] {
        let mut run = Run::new(Arc::new(with(mode, ", ramp_generations: 4, ramp_start: 3")), 2);
        for (g, &w) in want.iter().enumerate() {
            run.begin_generation();
            assert_eq!(run.world.bad_bite(), micro(w), "{mode}, generation {g}");
            run.run_life(None);
            if mode == "ecological" {
                run.eco_rows(false);
                run.end_epoch();
            } else {
                run.rank_by_energy();
                run.breed();
            }
        }
        // Resumed from a checkpoint in the middle of the ramp, the run is
        // the run that was never stopped.
        let cfg = with(mode, ", ramp_generations: 4, ramp_start: 3");
        let (a, c) = (tmp(&format!("ramp-{mode}-a")), tmp(&format!("ramp-{mode}-c")));
        let (da, _) = runner::run_all(cfg.clone(), &a, &[0], &Options { threads: 1, ..Default::default() }).unwrap();
        runner::run_all(cfg.clone(), &c, &[0], &Options { stop_at: Some(5), ..Default::default() }).unwrap();
        let (dc, pc) = runner::run_all(cfg, &c, &[0], &Options::default()).unwrap();
        assert!(pc.iter().all(|p| p.complete));
        let (oa, oc) = (outputs(&da), outputs(&dc));
        assert_eq!(oa.keys().collect::<Vec<_>>(), oc.keys().collect::<Vec<_>>());
        assert!(oa.iter().all(|(name, bytes)| bytes == &oc[name]), "{mode}: a run resumed inside the ramp differs from one that was not stopped");
        for d in [a, c] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// `genome.diet` with three and four food types. A creature has one share
/// for each type, from one gene for each. No share is negative and they
/// add up to one, no type is favoured, an even diet and a diet of one type
/// alone are both reached by small mutations, a bite pays by the share of
/// its type, the books balance, the log has a mean share for each type,
/// and runs repeat and resume exactly. With two food types nothing moved.
#[test]
fn a_diet_over_three_and_four_food_types_shares_them_all() {
    use em_engine::body::{decode_action, ACT, NO_FOOD};
    use em_engine::brain::diet::{self, GENE_RANGE, SLACK};
    use em_engine::config::micro;
    use em_engine::evolve::{extra, mutate_with};
    use em_engine::key::Key;

    // The shares, worked out another way: halve the gap around the cut
    // until what is left above it adds up to one.
    let slow = |genes: &[f32]| -> Vec<f64> {
        let k = genes.len();
        let v: Vec<f64> = genes.iter().map(|&z| 1.0 / k as f64 + z as f64 / GENE_RANGE as f64).collect();
        let (mut lo, mut hi) = (v.iter().copied().fold(f64::INFINITY, f64::min) - 1.0, v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if v.iter().map(|x| (x - mid).max(0.0)).sum::<f64>() > 1.0 { lo = mid } else { hi = mid }
        }
        v.iter().map(|x| (x - hi).max(0.0)).collect()
    };
    let shares = |genes: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; genes.len()];
        diet::shares(genes, &mut out);
        out
    };
    assert_eq!((diet::genes(2), diet::genes(3), diet::genes(4)), (1, 3, 4));
    for k in [3usize, 4] {
        let even = 1.0 / k as f32;
        // Equal genes are an even diet, whatever they are.
        for z in [0.0f32, -2.0, 0.7, 40.0] {
            assert!(shares(&vec![z; k]).iter().all(|s| (s - even).abs() < 1e-6), "{k} types, genes all {z}");
        }
        // A gene that is the range above every other is that type alone.
        for j in 0..k {
            let mut z = vec![-0.4f32; k];
            z[j] = -0.4 + GENE_RANGE;
            let s = shares(&z);
            assert!((0..k).all(|t| if t == j { (s[t] - 1.0).abs() < 1e-6 } else { s[t].abs() < 1e-6 }), "{k} types, a diet of type {j}: {s:?}");
            z[j] += 5.0;
            assert!((shares(&z)[j] - 1.0).abs() < 1e-6, "farther out is still that type alone");
        }
        // Random genes, as generation 0 draws them. No share is negative,
        // they add up to one, they agree with the slow way, and no food
        // type is favoured: turning the genes round turns the shares round,
        // and the mean share of every type is the even one.
        let mut mean = vec![0.0f64; k];
        let draws = 20_000;
        let zero = vec![0.0f32; k];
        for d in 0..draws {
            let mut z = vec![0.0f32; k];
            Key(0xd1e7).derive(k as u64).derive(d).stream().add_gauss(&zero, 0.5, &mut z);
            let s = shares(&z);
            assert!(s.iter().all(|&x| (0.0..=1.0).contains(&x)) && (s.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{z:?} gives {s:?}");
            assert!(s.iter().zip(slow(&z)).all(|(&a, b)| (a as f64 - b).abs() < 1e-6), "{z:?}: {s:?} against {:?}", slow(&z));
            let mut turned = z.clone();
            turned.rotate_left(1);
            let mut back = shares(&turned);
            back.rotate_right(1);
            assert!(s.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-6), "a type is favoured: {s:?} against {back:?}");
            // The genes brought back say the same diet and stay in reach.
            // A type with a share has the gene of its share, and bringing
            // them back again changes nothing.
            let mut held = z.clone();
            diet::hold(&mut held);
            assert!(shares(&held).iter().zip(&s).all(|(a, b)| (a - b).abs() < 1e-6));
            assert!(held.iter().all(|&h| h >= -GENE_RANGE / k as f32 - SLACK - 1e-5 && h <= GENE_RANGE * (1.0 - 1.0 / k as f32) + 1e-5), "{held:?}");
            assert!(held.iter().zip(&s).all(|(&h, &x)| if x > 0.0 { (h - GENE_RANGE * (x - even)).abs() < 1e-5 } else { h <= -GENE_RANGE / k as f32 + 1e-5 }), "{held:?} for {s:?}");
            let mut again = held.clone();
            diet::hold(&mut again);
            assert!(again.iter().zip(&held).all(|(a, b)| (a - b).abs() < 1e-5), "{held:?} then {again:?}");
            for (m, &x) in mean.iter_mut().zip(&s) {
                *m += x as f64 / draws as f64;
            }
        }
        assert!(mean.iter().all(|m| (m - 1.0 / k as f64).abs() < 0.005), "{k} types at generation 0: mean shares {mean:?}");

        // Mutation. A step of one gene moves no share by more than the
        // step over the range, and the diet genes take the noise every gene
        // takes. A line that keeps the child whenever it has more of one
        // type gets to that type alone, and from there back to an even diet.
        let mut cfg = small("recurrent");
        cfg.genome.mutation_sigma = 0.05;
        let (pad, g) = (5usize, 5 + k);
        for j in 0..k {
            let mut line = vec![0.0f32; g];
            let (mut steps, mut moved, mut most) = (0u64, 0.0f64, 0.0f32);
            while shares(&line[pad..])[j] < 1.0 {
                let mut child = vec![0.0f32; g];
                mutate_with(&cfg.genome, k, Key(77).derive(j as u64).derive(steps), &line, &mut child);
                let (a, b) = (shares(&line[pad..]), shares(&child[pad..]));
                let step = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                moved += step as f64;
                most = most.max(step);
                // The genes before the diet took the same noise and nothing else.
                assert!(child[..pad].iter().zip(&line[..pad]).all(|(c, p)| (c - p).abs() < 8.0 * 0.05));
                if b[j] > a[j] {
                    line = child;
                }
                steps += 1;
                assert!(steps < 5_000, "{k} types: no diet of type {j} alone after {steps} births");
            }
            // A share moves by about the noise over the range at a birth.
            let mean_step = moved / steps as f64;
            assert!(mean_step > 0.005 && mean_step < 0.03 && most < 8.0 * 0.05 / GENE_RANGE * 2.0, "{k} types: a birth moves a share by {mean_step} on average, {most} at most");
            assert!(steps < 1_000, "{k} types: {steps} births to a diet of type {j} alone");
            // A line that stays on that type alone drifts no farther than
            // the slack below the point where another share would come
            // back. Most of its children are then on that type alone too,
            // where with no slack only one in so many types would be.
            for d in 0..3_000u64 {
                let mut child = vec![0.0f32; g];
                mutate_with(&cfg.genome, k, Key(79).derive(j as u64).derive(d), &line, &mut child);
                if shares(&child[pad..])[j] == 1.0 {
                    line = child;
                }
                assert!(line[pad..].iter().all(|&z| z >= -GENE_RANGE / k as f32 - SLACK - 1e-5), "{:?}", &line[pad..]);
            }
            let pure = (0..1_000u64).filter(|&d| {
                let mut child = vec![0.0f32; g];
                mutate_with(&cfg.genome, k, Key(80).derive(j as u64).derive(d), &line, &mut child);
                shares(&child[pad..])[j] == 1.0
            }).count();
            assert!(pure > 600, "{k} types: {pure} of 1000 children of a line on type {j} alone are on it alone");
            // And the way back to an even diet is open, for a line that
            // keeps every child whose smallest share is no smaller.
            let least = |z: &[f32]| shares(z).iter().copied().fold(1.0f32, f32::min);
            let mut back = 0u64;
            while least(&line[pad..]) < even - 0.02 {
                let mut child = vec![0.0f32; g];
                mutate_with(&cfg.genome, k, Key(78).derive(j as u64).derive(back), &line, &mut child);
                if least(&child[pad..]) >= least(&line[pad..]) {
                    line = child;
                }
                back += 1;
                assert!(back < 100_000, "{k} types: no way back to an even diet from type {j}, at {:?}", shares(&line[pad..]));
            }
        }
        // Genes that switch off leave the diet genes alone.
        let mut switching = cfg.genome.clone();
        switching.zero_rate = 0.5;
        let parent: Vec<f32> = (0..g).map(|i| 0.1 * i as f32 - 0.3).collect();
        let (mut plain_child, mut switched_child) = (vec![0.0f32; g], vec![0.0f32; g]);
        mutate_with(&cfg.genome, k, Key(9), &parent, &mut plain_child);
        mutate_with(&switching, k, Key(9), &parent, &mut switched_child);
        assert_eq!(plain_child[pad..], switched_child[pad..]);
        assert!(switched_child[..pad].iter().any(|&c| c == 0.0) || plain_child[..pad] != switched_child[..pad] || pad == 0);
    }

    let mut plain = small("recurrent");
    plain.world.fixity = 1.0;
    plain.world.reliability = 1.0;
    plain.probes.clear();
    for k in [3usize, 4] {
        let mut base = plain.clone();
        base.world.food_types = k;
        let g_plain = Run::new(Arc::new(base.clone()), 0).genome_len();
        let mut cfg = base.clone();
        cfg.genome.diet = true;
        assert!(cfg.validate().is_ok() && cfg.diet_genes() == k, "{:?}", cfg.validate());
        assert_eq!(store::gen_fields(&cfg).extra, std::iter::once(extra::DIET_SPREAD).chain((0..k).map(|t| extra::DIET_SHARE_0 + t)).collect::<Vec<_>>());
        // Regions and a good food that changes still need world.good_with_diet,
        // and the gpu backend is still refused.
        for wrong in [|c: &mut Config| c.world.regions = 3, |c: &mut Config| c.world.fixity = 0.5, |c: &mut Config| c.brain.backend = "gpu".into()] {
            let mut c = cfg.clone();
            wrong(&mut c);
            assert!(c.validate().is_err());
        }
        for mode in ["generational", "ecological"] {
            let mut c = cfg.clone();
            c.mode = mode.into();
            let (e_bite, e_bad) = (micro(c.world.bite_energy), micro(c.world.bad_bite_energy));
            let sigma = c.genome.mutation_sigma;
            let mut run = Run::new(Arc::new(c), 5);
            let g = run.genome_len();
            assert_eq!(g, g_plain + k, "one more gene for each food type");
            let (mut gained, mut cost) = (0i64, 0i64);
            let mut eaten = vec![0u64; k];
            for _ in 0..3 {
                run.begin_generation();
                for i in 0..run.n {
                    // What the bites of every type give adds up to one bite.
                    let pays: Vec<(i64, i64)> = (0..k).map(|t| run.world.diet_pay(i, t as u8)).collect();
                    assert!((pays.iter().map(|p| p.0).sum::<i64>() - e_bite).abs() <= k as i64 && (pays.iter().map(|p| p.1).sum::<i64>() - (k as i64 - 1) * e_bad).abs() <= k as i64, "{pays:?}");
                    let own = shares(&run.genomes[(i + 1) * g - k..(i + 1) * g]);
                    assert!((0..k).all(|t| run.world.diet_share(i, t) == own[t]) && run.world.diet[i] == own[0]);
                }
                while run.world.tick < run.world.lifetime {
                    run.think();
                    let w = &run.world;
                    let mut left = w.famount.clone();
                    let (mut gain, mut bad) = (0i64, 0i64);
                    for &i in &w.live {
                        let i = i as usize;
                        let f = w.touch[i];
                        if decode_action(&w.act[i * ACT..(i + 1) * ACT]).2 && f != NO_FOOD && left[f as usize] > 0 {
                            left[f as usize] -= 1;
                            // Worked out here from the genome, not by the world.
                            let s = shares(&run.genomes[(i + 1) * g - k..(i + 1) * g])[w.ftype[f as usize] as usize] as f64;
                            gain += (e_bite as f64 * s).round() as i64;
                            bad += (e_bad as f64 * (1.0 - s)).round() as i64;
                            eaten[w.ftype[f as usize] as usize] += 1;
                        }
                    }
                    run.settle();
                    let l = run.world.ledger;
                    assert!(l.balanced(), "ledger does not add up with a diet over {k} types: {l:?}");
                    assert_eq!((l.gained, l.bad_food), (gain, bad), "{mode}, {k} types: bites paid by diet");
                    gained += gain;
                    cost += bad;
                }
                if run.eco.is_some() {
                    run.eco_rows(false);
                    run.end_epoch();
                } else {
                    let before = run.genomes.clone();
                    run.rank_by_energy();
                    run.breed();
                    // A child's shares are its parent's, moved by no more
                    // than the noise over the range, and its diet genes are held.
                    for (child, &p) in run.parents.iter().enumerate() {
                        let (c, p) = (&run.genomes[(child + 1) * g - k..(child + 1) * g], &before[(p as usize + 1) * g - k..(p as usize + 1) * g]);
                        assert!(shares(c).iter().zip(shares(p)).all(|(a, b)| (a - b).abs() < 8.0 * sigma * (k as f32).sqrt() / GENE_RANGE), "child {c:?} parent {p:?}");
                        assert!(c == p || c.iter().all(|&z| z >= -GENE_RANGE / k as f32 - SLACK - 1e-5 && z <= GENE_RANGE * (1.0 - 1.0 / k as f32) + 1e-5), "{c:?}");
                    }
                }
            }
            assert!(gained > 0 && cost > 0 && eaten.iter().all(|&e| e > 0), "{mode}, {k} types: gained {gained}, cost {cost}, eaten {eaten:?}");
        }

        // Exact repeat and resume, with a mean share for each type in the
        // log, and no column for a type the world does not have.
        let (a, b, c) = (tmp(&format!("diet{k}-a")), tmp(&format!("diet{k}-b")), tmp(&format!("diet{k}-c")));
        let seeds = [0, 1];
        let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
        let (db, _) = runner::run_all(cfg.clone(), &b, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
        assert_same(&outputs(&da), &outputs(&db), "diet over more types, 1 thread against 3");
        runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 2, stop_at: Some(5), ..Default::default() }).unwrap();
        let (dc, pc) = runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 2, ..Default::default() }).unwrap();
        assert!(pc.iter().all(|p| p.complete));
        assert_same(&outputs(&da), &outputs(&dc), "diet over more types, resumed against uninterrupted");
        let log = |dir: &Path, col: &str| store::read_cols(&runner::seed_dir(dir, 0).join("generations.parquet"), &[col]).unwrap().remove(0);
        let by_type: Vec<Vec<f64>> = (0..k).map(|t| log(&da, &format!("diet_share_{t}"))).collect();
        let spread = log(&da, "diet_spread");
        assert!(by_type.iter().all(|s| s.len() == 12) && spread.len() == 12);
        for gen in 0..12 {
            assert!((by_type.iter().map(|s| s[gen]).sum::<f64>() - 1.0).abs() < 1e-6 && by_type.iter().all(|s| s[gen] > 0.0 && s[gen] < 1.0));
            assert!(spread[gen] > 0.0 && spread[gen] < 0.62);
        }
        assert!(log(&da, "diet_mean").is_empty() && (k == 4 || log(&da, "diet_share_3").is_empty()));

        // With the world's good food as well, in a world with a region for
        // every food type. The same bytes on any thread count.
        let mut both = cfg.clone();
        both.name = format!("gate-diet{k}-world");
        both.world.good_with_diet = true;
        both.world.regions = k;
        both.world.change_between = 0.5;
        assert!(both.validate().is_ok(), "{:?}", both.validate());
        let (w1, w3) = (tmp(&format!("diet{k}-w1")), tmp(&format!("diet{k}-w3")));
        let (d1, _) = runner::run_all(both.clone(), &w1, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
        let (d3, _) = runner::run_all(both, &w3, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
        assert_same(&outputs(&d1), &outputs(&d3), "diet over more types with good food, 1 thread against 3");
        for d in [a, b, c, w1, w3] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
    // Two food types still take one gene, and a run with them logs what it did.
    let mut two = plain.clone();
    two.genome.diet = true;
    assert_eq!((two.diet_genes(), store::gen_fields(&two).extra), (1, vec![extra::DIET_MEAN, extra::DIET_SPREAD]));
    assert_eq!(Run::new(Arc::new(two), 0).genome_len(), Run::new(Arc::new(plain.clone()), 0).genome_len() + 1);
    assert_eq!(plain.diet_genes(), 0);
}

/// `log.probe_controls`. Off by default and out of the frozen config, so a
/// run that lists the detour and homing probes writes the files it always
/// did. With it the log has the controls the battery works out for those
/// two probes, they are the battery's own numbers, nothing else in the run
/// moves, and runs repeat and resume exactly.
#[test]
fn the_controls_of_detour_and_homing_can_be_logged() {
    use em_engine::evolve::{extra, GenRow, EXTRA};
    let mut plain = small("recurrent");
    plain.probes = ["learning", "memory", "reversal", "detour", "homing"].iter().map(|p| p.to_string()).collect();
    assert!(plain.validate().is_ok() && !plain.log.probe_controls && !plain.canonical().contains("probe_controls"), "the default must stay out of the frozen config");
    assert!(store::gen_fields(&plain).extra.is_empty());
    let mut on = plain.clone();
    on.log.probe_controls = true;
    assert!(on.validate().is_ok() && on.canonical().contains("\"probe_controls\":true") && on.hash() != plain.hash());
    assert_eq!(store::gen_fields(&on).extra, vec![extra::DETOUR_OPEN_SUCCESS, extra::DETOUR_EFFICIENCY, extra::HOMING_SUCCESS, extra::HOMING_OUTBOUND]);
    // Each probe brings its own two columns, and a run with neither is refused.
    let with = |probes: &[&str]| {
        let mut c = on.clone();
        c.probes = probes.iter().map(|p| p.to_string()).collect();
        c
    };
    assert_eq!(store::gen_fields(&with(&["detour"])).extra, vec![extra::DETOUR_OPEN_SUCCESS, extra::DETOUR_EFFICIENCY]);
    assert_eq!(store::gen_fields(&with(&["learning", "homing"])).extra, vec![extra::HOMING_SUCCESS, extra::HOMING_OUTBOUND]);
    assert!(with(&["learning", "memory", "reversal"]).validate().unwrap_err().contains("log.probe_controls"));
    assert_eq!(&extra::NAMES[extra::DETOUR_OPEN_SUCCESS..=extra::HOMING_OUTBOUND], ["detour_open_success_mean", "detour_efficiency_mean", "homing_success_mean", "homing_outbound_mean"]);

    // The same lives with and without the setting, on one root. Every
    // measure a run always logged is the same bits, the genomes are the
    // same after each breeding, and the four new measures are the
    // battery's own in a generation it ran and empty in the others.
    let mut a = Run::new(Arc::new(plain.clone()), 4);
    let mut b = Run::new(Arc::new(on.clone()), 4);
    b.root = a.root;
    b.reseed_from_root();
    let always = |r: &GenRow| format!("{:?}", GenRow { extra: [0.0; EXTRA], ..*r });
    let same = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
    let (mut ran, mut skipped) = (0, 0);
    for gen in 0..7u32 {
        a.begin_generation();
        b.begin_generation();
        a.run_life(None);
        b.run_life(None);
        let (pa, pb) = (a.run_probe(), b.run_probe());
        let (ba, bb) = (a.run_battery(), b.run_battery());
        let (ra, rb) = (a.stats((0.0, 0.0), pa, ba), b.stats((0.0, 0.0), pb, bb));
        assert_eq!(always(&ra), always(&rb), "generation {gen}: a logged measure moved");
        assert!(ra.extra.iter().all(|x| x.is_nan()), "a run without the setting has none of them");
        let got = [rb.extra[extra::DETOUR_OPEN_SUCCESS], rb.extra[extra::DETOUR_EFFICIENCY], rb.extra[extra::HOMING_SUCCESS], rb.extra[extra::HOMING_OUTBOUND]];
        match bb {
            Some(s) => {
                assert!(same(got[0], s.detour_open_success) && same(got[1], s.detour_efficiency) && same(got[2], s.homing_success) && same(got[3], s.homing_outbound), "generation {gen}: {got:?} against {s:?}");
                assert!((0.0..=1.0).contains(&got[0]) && (0.0..=1.0).contains(&got[2]) && (0.0..=1.0).contains(&got[3]) && (got[1].is_nan() || (got[1] > 0.0 && got[1] <= 1.0)), "{got:?}");
                assert!(same(rb.detour_success_mean, s.detour_success) && same(rb.homing_index_mean, s.homing_index));
                ran += 1;
            }
            None => {
                assert!(got.iter().all(|x| x.is_nan()), "generation {gen} had no battery: {got:?}");
                skipped += 1;
            }
        }
        a.rank_by_energy();
        b.rank_by_energy();
        a.breed();
        b.breed();
        assert!(a.genomes == b.genomes, "generation {gen}: the setting changed who bred");
    }
    assert_eq!((ran, skipped), (3, 4), "the battery runs every third generation");

    // Exact repeat and resume, with the columns in the log. A run without
    // the setting has no such columns.
    let (d1, d3, dr, dp) = (tmp("controls-1"), tmp("controls-3"), tmp("controls-r"), tmp("controls-plain"));
    let seeds = [0, 1];
    let (r1, _) = runner::run_all(on.clone(), &d1, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
    let (r3, _) = runner::run_all(on.clone(), &d3, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
    assert_same(&outputs(&r1), &outputs(&r3), "probe controls, 1 thread against 3");
    runner::run_all(on.clone(), &dr, &seeds, &Options { threads: 2, stop_at: Some(5), ..Default::default() }).unwrap();
    let (rr, pr) = runner::run_all(on.clone(), &dr, &seeds, &Options { threads: 2, ..Default::default() }).unwrap();
    assert!(pr.iter().all(|p| p.complete));
    assert_same(&outputs(&r1), &outputs(&rr), "probe controls, resumed against uninterrupted");
    let log = |dir: &Path, col: &str| store::read_cols(&runner::seed_dir(dir, 0).join("generations.parquet"), &[col]).unwrap().remove(0);
    for col in ["detour_open_success_mean", "homing_success_mean", "homing_outbound_mean"] {
        let v = log(&r1, col);
        assert_eq!(v.len(), 12, "{col}");
        for (gen, x) in v.iter().enumerate() {
            assert_eq!(x.is_nan(), gen % 3 != 0, "{col} at generation {gen}: {x}");
        }
    }
    assert_eq!(log(&r1, "detour_efficiency_mean").len(), 12);
    let (rp, _) = runner::run_all(plain, &dp, &[0], &Options { threads: 1, ..Default::default() }).unwrap();
    assert!(log(&rp, "detour_open_success_mean").is_empty() && log(&rp, "homing_outbound_mean").is_empty() && log(&rp, "detour_success_mean").len() == 12);
    for d in [d1, d3, dr, dp] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// `battery::train`, behind `em probe train --probe NAME`. Each probe of
/// the battery can be the fitness. The rows are of that probe alone, the
/// same call gives the same rows and genomes, and selection on detour
/// success raises it.
#[test]
fn a_brain_can_be_trained_on_any_probe_of_the_battery() {
    use em_engine::battery::{self, PROBES};
    let cfg = small("recurrent");
    let n = cfg.population;
    let g = Run::new(Arc::new(cfg.clone()), 0).genome_len();
    assert_eq!(PROBES, ["memory", "reversal", "detour", "homing", "detour2", "homing2", "side"]);
    for (which, probe) in PROBES.iter().enumerate() {
        let mut seen = 0;
        let (rows, genomes) = battery::train(&cfg, probe, 3, 6, |_| seen += 1).unwrap();
        assert_eq!((rows.len(), seen, genomes.len()), (6, 6, n * g), "{probe}");
        let (again, genomes_again) = battery::train(&cfg, probe, 3, 6, |_| {}).unwrap();
        assert!(format!("{rows:?}") == format!("{again:?}") && genomes == genomes_again, "{probe}: the same call gave another answer");
        let (other, _) = battery::train(&cfg, probe, 4, 6, |_| {}).unwrap();
        assert!(format!("{rows:?}") != format!("{other:?}"), "{probe}: another seed gave the same rows");
        for (gen, r) in rows.iter().enumerate() {
            assert_eq!(r.generation as usize, gen);
            assert!(r.best_index >= r.median_index && r.best_index >= r.mean_index && r.best_index <= 1.0 && r.mean_index >= -1.0, "{probe}: {r:?}");
            // The mean is the battery's score of the population, and only
            // the probe trained on was run.
            let s = r.score;
            let own = [s.memory_index, s.reversal_index, s.detour_success, s.homing_index, s.detour2_index, s.homing2_index, s.side_index];
            assert!((own[which] - r.mean_index).abs() < 1e-9, "{probe}: {r:?}");
            assert!(own.iter().enumerate().all(|(k, x)| x.is_nan() == (k != which)), "{probe}: {own:?}");
        }
    }
    assert!(battery::train(&cfg, "learning", 0, 2, |_| {}).unwrap_err().contains("no probe 'learning'"));
    // Selection does something: detour success of the population goes up.
    let (rows, _) = battery::train(&cfg, "detour", 0, 40, |_| {}).unwrap();
    let mean = |r: &[battery::TrainRow]| r.iter().map(|x| x.mean_index).sum::<f64>() / r.len() as f64;
    assert!(mean(&rows[35..]) > mean(&rows[..5]) + 0.05, "detour success from {:.3} to {:.3}", mean(&rows[..5]), mean(&rows[35..]));
}

/// A run on 1 thread against 3, and stopped and resumed against one that
/// was not. Returns the folder of the first, for its log.
fn repeats_and_resumes(cfg: &Config, name: &str) -> PathBuf {
    let (a, b, c) = (tmp(&format!("{name}-a")), tmp(&format!("{name}-b")), tmp(&format!("{name}-c")));
    let seeds = [0, 1];
    let (da, _) = runner::run_all(cfg.clone(), &a, &seeds, &Options { threads: 1, ..Default::default() }).unwrap();
    let (db, _) = runner::run_all(cfg.clone(), &b, &seeds, &Options { threads: 3, ..Default::default() }).unwrap();
    assert_same(&outputs(&da), &outputs(&db), &format!("{name}, 1 thread against 3"));
    runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 2, stop_at: Some(5), ..Default::default() }).unwrap();
    let (dc, pc) = runner::run_all(cfg.clone(), &c, &seeds, &Options { threads: 2, ..Default::default() }).unwrap();
    assert!(pc.iter().all(|p| p.complete));
    assert_same(&outputs(&da), &outputs(&dc), &format!("{name}, resumed against uninterrupted"));
    for d in [b, c] {
        let _ = std::fs::remove_dir_all(d);
    }
    da
}

fn logged(dir: &Path, col: &str) -> Vec<f64> {
    store::read_cols(&runner::seed_dir(dir, 0).join("generations.parquet"), &[col]).unwrap().remove(0)
}

/// `world.food_shown_ticks` and `world.food_hidden_ticks`, the memory
/// world. Off by default and out of the frozen config. While food is
/// hidden every creature senses an empty world, hidden food is still
/// bitten and pays, the books balance, and runs repeat and resume exactly.
#[test]
fn food_that_is_hidden_is_not_sensed_and_can_still_be_bitten() {
    let mut plain = small("recurrent");
    plain.probes.clear();
    assert!(plain.world.food_hidden_ticks == 0 && !plain.canonical().contains("food_hidden") && !plain.canonical().contains("food_shown"), "the default must stay out of the frozen config");
    let mut cfg = plain.clone();
    cfg.world.food_shown_ticks = 20;
    cfg.world.food_hidden_ticks = 30;
    assert!(cfg.validate().is_ok() && cfg.canonical().contains("\"food_hidden_ticks\":30") && cfg.hash() != plain.hash());
    for wrong in [|c: &mut Config| c.world.food_shown_ticks = 0, |c: &mut Config| c.world.food_hidden_ticks = 0, |c: &mut Config| c.brain.backend = "gpu".into()] {
        let mut c = cfg.clone();
        wrong(&mut c);
        assert!(c.validate().is_err());
    }
    for mode in ["generational", "ecological"] {
        let mut c = cfg.clone();
        c.mode = mode.into();
        let mut run = Run::new(Arc::new(c), 2);
        let inside = run.world.body.layout.inside;
        let o_n = run.world.body.layout.len;
        // What a creature senses of the outside in a world with no food.
        let mut empty = vec![0.0f32; o_n];
        let mut s = run.world.body.sense();
        run.world.body.begin(&mut s);
        run.world.body.finish(&mut s, &mut empty);
        let (mut hidden_ticks, mut shown_ticks, mut seen, mut touched_hidden, mut gained_hidden) = (0, 0, 0u64, 0u64, 0i64);
        for _ in 0..2 {
            run.begin_generation();
            while run.world.tick < run.world.lifetime {
                let tick = run.world.tick;
                let hidden = tick % 50 >= 20;
                assert_eq!(run.world.food_hidden_now(), hidden, "tick {tick}");
                run.think();
                let w = &run.world;
                for &i in &w.live {
                    let i = i as usize;
                    let outside = &w.obs[i * o_n..i * o_n + inside];
                    if hidden {
                        assert!(outside == &empty[..inside], "{mode}, tick {tick}: creature {i} senses food that is hidden");
                        touched_hidden += (w.touch[i] != em_engine::body::NO_FOOD) as u64;
                    } else {
                        seen += (outside != &empty[..inside]) as u64;
                    }
                }
                run.settle();
                let l = run.world.ledger;
                assert!(l.balanced(), "{mode}, tick {tick}: {l:?}");
                if hidden {
                    hidden_ticks += 1;
                    gained_hidden += l.gained;
                } else {
                    shown_ticks += 1;
                }
            }
            if run.eco.is_some() {
                run.eco_rows(false);
                run.end_epoch();
            } else {
                run.rank_by_energy();
                run.breed();
            }
        }
        assert_eq!((hidden_ticks, shown_ticks), (360, 240), "{mode}: 300 ticks of 20 shown and 30 hidden, twice");
        assert!(seen > 1000 && touched_hidden > 0 && gained_hidden > 0, "{mode}: seen {seen}, touched while hidden {touched_hidden}, gained while hidden {gained_hidden}");
    }
    let mut eco = cfg.clone();
    eco.mode = "ecological".into();
    eco.name = "gate-hidden-eco".into();
    for c in [&cfg, &eco] {
        let d = repeats_and_resumes(c, &format!("hidden-{}", c.mode));
        assert_eq!(logged(&d, "foraging").len(), 12);
        let _ = std::fs::remove_dir_all(d);
    }
}

/// `world.walls`, the detour world. Off by default and out of the frozen
/// config. A move that would cross a wall is held and felt as a bump, no
/// other move is, a bump costs no energy beyond the move, the walls are
/// laid out afresh for each generation or epoch, and runs repeat and
/// resume exactly with the bumps in their log.
#[test]
fn walls_that_cannot_be_seen_hold_a_move_and_are_felt() {
    use em_engine::body::{decode_action, ACT};
    let mut plain = small("recurrent");
    plain.probes.clear();
    assert!(plain.world.walls == 0 && !plain.canonical().contains("wall"), "the default must stay out of the frozen config");
    let mut cfg = plain.clone();
    cfg.world.walls = 48;
    assert!(cfg.validate().is_ok() && cfg.canonical().contains("\"walls\":48") && !cfg.canonical().contains("wall_length") && cfg.hash() != plain.hash());
    for wrong in [|c: &mut Config| c.world.wall_length = 16.0, |c: &mut Config| c.world.wall_length = 0.0, |c: &mut Config| c.world.walls = 5000, |c: &mut Config| c.brain.backend = "gpu".into()] {
        let mut c = cfg.clone();
        wrong(&mut c);
        assert!(c.validate().is_err());
    }
    let mut alone = plain.clone();
    alone.world.wall_length = 3.0;
    assert!(alone.validate().unwrap_err().contains("world.wall_length needs world.walls"));
    assert_eq!(store::gen_fields(&cfg).extra, vec![em_engine::evolve::extra::WALL_BUMPS]);

    for mode in ["generational", "ecological"] {
        let mut c = cfg.clone();
        c.mode = mode.into();
        let mut run = Run::new(Arc::new(c), 3);
        let (bw, bh, speed) = (run.world.body.w, run.world.body.h, run.world.body.max_speed);
        let (mut bumps, mut moves) = (0u64, 0u64);
        let mut laid: Vec<Vec<[f32; 3]>> = Vec::new();
        for _ in 0..3 {
            run.begin_generation();
            let walls = run.world.walls.clone();
            assert!(walls.len() == 48 && walls.iter().all(|w| w[0] >= 0.0 && w[0] < bw && w[1] >= 0.0 && w[1] < bh && (w[2] == 0.0 || w[2] == 1.0)));
            assert!(walls.iter().any(|w| w[2] == 0.0) && walls.iter().any(|w| w[2] == 1.0), "some upright and some level");
            // Whether a step crosses a wall, worked out here another way:
            // by where the two ends of the step lie around the wall's line.
            let crosses = |x: f32, y: f32, dx: f32, dy: f32| {
                let short = |d: f32, size: f32| if d > 0.5 * size { d - size } else if d < -0.5 * size { d + size } else { d };
                walls.iter().any(|w| {
                    let (ox, oy) = (short(x - w[0], bw), short(y - w[1], bh));
                    let (a, along, da, dalong) = if w[2] == 1.0 { (ox, oy, dx, dy) } else { (oy, ox, dy, dx) };
                    let b = a + da;
                    (a < 0.0) != (b < 0.0) && (along + dalong * (a / (a - b))).abs() <= 2.0
                })
            };
            let mut here = 0u64;
            while run.world.tick < run.world.lifetime {
                run.think();
                let w = &run.world;
                let before: Vec<(usize, f32, f32, f32, i64)> = w.live.iter().map(|&i| i as usize).map(|i| (i, w.x[i], w.y[i], decode_action(&w.act[i * ACT..(i + 1) * ACT]).1, w.energy[i])).collect();
                run.settle();
                let w = &run.world;
                assert!(w.ledger.balanced(), "{mode}: {:?}", w.ledger);
                for &(i, x, y, thrust, _) in &before {
                    // The heading has turned whether the move was held or not.
                    let (dx, dy) = (w.hx[i] * thrust * speed, w.hy[i] * thrust * speed);
                    let moved = w.x[i] != x || w.y[i] != y;
                    if crosses(x, y, dx, dy) {
                        assert!(!moved && w.damage[i] == 1.0, "{mode}: creature {i} went through a wall");
                        here += 1;
                    } else {
                        assert!(moved == (thrust > 0.0) || (dx == 0.0 && dy == 0.0), "{mode}: creature {i} was held with no wall in its way");
                        moves += moved as u64;
                    }
                }
                assert_eq!(w.bumps, here, "{mode}: the world's count of bumps");
            }
            bumps += here;
            let row = run.stats((0.0, 0.0), None, None);
            assert_eq!(row.extra[em_engine::evolve::extra::WALL_BUMPS], here as f64);
            laid.push(walls);
            if run.eco.is_some() {
                run.eco_rows(false);
                run.end_epoch();
            } else {
                run.rank_by_energy();
                run.breed();
            }
        }
        // A creature at a wall keeps pushing, so bumps are not rare.
        assert!(bumps > 200 && moves > bumps, "{mode}: {bumps} bumps in {moves} moves");
        assert!(laid[0] != laid[1] && laid[1] != laid[2], "{mode}: the walls are laid out afresh each time");
    }
    let mut eco = cfg.clone();
    eco.mode = "ecological".into();
    eco.name = "gate-walls-eco".into();
    for c in [&cfg, &eco] {
        let d = repeats_and_resumes(c, &format!("walls-{}", c.mode));
        let b = logged(&d, "wall_bumps");
        assert!(b.len() == 12 && b.iter().all(|x| *x > 0.0), "{b:?}");
        let _ = std::fs::remove_dir_all(d);
    }
    assert!(logged(&repeats_and_resumes(&plain, "walls-plain"), "wall_bumps").is_empty());
}

/// `world.nest_radius`, the homing world. Off by default and out of the
/// frozen config. A bite is held and becomes the creature's own only
/// within the radius of where it started its life or was born, away from
/// home no bite raises its energy, what it holds is lost with it, the
/// books balance, and runs repeat and resume exactly.
#[test]
fn a_bite_is_held_until_the_creature_is_home() {
    use em_engine::evolve::extra;
    let mut plain = small("recurrent");
    plain.probes.clear();
    assert!(plain.world.nest_radius == 0.0 && !plain.canonical().contains("nest"), "the default must stay out of the frozen config");
    let mut cfg = plain.clone();
    cfg.world.nest_radius = 4.0;
    assert!(cfg.validate().is_ok() && cfg.canonical().contains("\"nest_radius\":4.0") && cfg.hash() != plain.hash());
    for wrong in [|c: &mut Config| c.world.nest_radius = 16.0, |c: &mut Config| c.world.nest_radius = -1.0, |c: &mut Config| c.brain.backend = "gpu".into()] {
        let mut c = cfg.clone();
        wrong(&mut c);
        assert!(c.validate().is_err());
    }
    assert_eq!(store::gen_fields(&cfg).extra, vec![extra::NEST_BANKED]);
    for mode in ["generational", "ecological"] {
        let mut c = cfg.clone();
        c.mode = mode.into();
        let mut run = Run::new(Arc::new(c), 6);
        let (bw, bh, n) = (run.world.body.w, run.world.body.h, run.n);
        let short = |d: f32, size: f32| if d > 0.5 * size { d - size } else if d < -0.5 * size { d + size } else { d };
        let (mut banked_all, mut bitten_all, mut tasted_away, mut came_home) = (0i64, 0i64, 0u64, 0u64);
        let mut known: Vec<i64> = vec![-1; n];
        for gen in 0..3 {
            run.begin_generation();
            if run.eco.is_none() {
                // A life starts at home with nothing held.
                assert!(run.world.nest_x == run.world.x && run.world.nest_y == run.world.y && run.world.carry.iter().all(|&c| c == 0));
            }
            let mut gained = 0i64;
            while run.world.tick < run.world.lifetime {
                run.think();
                let w = &run.world;
                // A creature seen for the first time is at home and holds nothing.
                if let Some(eco) = &run.eco {
                    for &i in &w.live {
                        let i = i as usize;
                        if eco.ids[i] != known[i] {
                            known[i] = eco.ids[i];
                            assert!(gen > 0 || w.tick > 0 || w.carry[i] == 0);
                            if w.tick > 0 {
                                assert!(w.nest_x[i] == w.x[i] && w.nest_y[i] == w.y[i] && w.carry[i] == 0, "{mode}: a newborn's home is where it was born");
                            }
                        }
                    }
                }
                let before: Vec<(usize, i64, i64, f32, f32)> = w.live.iter().map(|&i| i as usize).map(|i| (i, w.energy[i], w.carry[i], w.nest_x[i], w.nest_y[i])).collect();
                run.settle();
                let w = &run.world;
                let l = w.ledger;
                assert!(l.balanced(), "{mode}: {l:?}");
                gained += l.gained;
                for &(i, energy, carry, hx, hy) in &before {
                    if run.eco.as_ref().is_some_and(|e| e.ids[i] != known[i]) || !w.alive(i) {
                        continue;
                    }
                    assert!(w.nest_x[i] == hx && w.nest_y[i] == hy, "{mode}: a home moved");
                    let (dx, dy) = (short(w.nest_x[i] - w.x[i], bw), short(w.nest_y[i] - w.y[i], bh));
                    if dx * dx + dy * dy <= 16.0 {
                        assert_eq!(w.carry[i], 0, "{mode}: creature {i} is home and still holds a bite");
                        came_home += (carry > 0) as u64;
                    } else {
                        assert!(w.carry[i] >= carry && w.energy[i] <= energy, "{mode}: creature {i} gained away from home");
                        tasted_away += (w.carry[i] > carry && w.taste[i] == 1.0) as u64;
                    }
                }
            }
            let w = &run.world;
            assert_eq!(gained, w.banked, "{mode}: all the energy gained was brought home");
            if run.eco.is_none() {
                // Nobody is born or replaced in a life, so every bite is
                // either home or still held when the life ends.
                assert_eq!(w.bitten, w.banked + w.carry.iter().sum::<i64>(), "{mode}");
                assert!(w.carry.iter().sum::<i64>() > 0, "{mode}: something is always left out there");
            }
            let row = run.stats((0.0, 0.0), None, None);
            assert!((row.extra[extra::NEST_BANKED] - w.banked as f64 / w.bitten as f64).abs() < 1e-12);
            let per = if run.eco.is_some() { w.live.len().max(1) } else { n } as f64;
            assert!((row.foraging - (w.banked - w.total_bad) as f64 / 1e6 / per).abs() < 1e-9, "{mode}: foraging counts what came home: {} against {}", row.foraging, (w.banked - w.total_bad) as f64 / 1e6 / per);
            banked_all += w.banked;
            bitten_all += w.bitten;
            if run.eco.is_some() {
                run.eco_rows(false);
                run.end_epoch();
            } else {
                run.rank_by_energy();
                run.breed();
            }
        }
        assert!(banked_all > 0 && bitten_all > banked_all && tasted_away > 0 && came_home > 0, "{mode}: bitten {bitten_all}, home {banked_all}, tasted away {tasted_away}, came home {came_home}");
    }
    let mut eco = cfg.clone();
    eco.mode = "ecological".into();
    eco.name = "gate-nest-eco".into();
    for c in [&cfg, &eco] {
        let d = repeats_and_resumes(c, &format!("nest-{}", c.mode));
        let b = logged(&d, "nest_banked_share");
        assert!(b.len() == 12 && b.iter().any(|x| *x > 0.0), "{b:?}");
        let _ = std::fs::remove_dir_all(d);
    }
}

/// Detour-v2 and homing-v2, the probes `detour2` and `homing2`. The
/// hand-coded agents score 1, random agents sit at chance, and every
/// reflex brain scores exactly zero, with random weights and through
/// training on the probe itself, while it learns to reach the food and to
/// go out. A run lists them beside the first versions, logs their columns,
/// and repeats and resumes exactly. A run that does not list them keeps
/// the files it always had.
#[test]
fn the_second_detour_and_homing_probes_give_a_reflex_exactly_zero() {
    use em_engine::battery::{self, VERSIONS2};
    use em_engine::evolve::extra;
    let cfg = small("recurrent");
    let c = battery::calibrate2(&cfg, 1024);
    assert_eq!(c.probes, VERSIONS2);
    assert!(c.pass, "{c:?}");
    assert_eq!((c.oracle.detour2_index, c.oracle.detour2_found, c.oracle.detour2_success), (1.0, 1.0, 1.0), "the hand-coded agent must go round the open side in every later trial");
    assert!(c.oracle.homing2_index > 0.99 && c.oracle.homing2_outbound == 1.0 && c.oracle.homing2_success == 1.0, "and the homer must get home in every trial: {:?}", c.oracle);
    assert_eq!((c.reflex_max_abs_detour2, c.reflex_max_abs_homing2), (0.0, 0.0), "no reflex brain may score at all");
    assert!(c.random.detour2_index.abs() < 0.03 && c.random.homing2_index.abs() < 0.03, "{:?}", c.random);
    // The first four probes are not run with them, and their scores stay
    // out of a reply that did not ask for the second versions.
    assert!(c.reflex.memory_index.is_nan() && c.reflex.detour_success.is_nan());
    let first = battery::calibrate(&cfg, 64);
    let reply = serde_json::to_string(&first.random).unwrap();
    assert!(!reply.contains("detour2") && !reply.contains("homing2"), "{reply}");
    assert!(serde_json::to_string(&c.random).unwrap().contains("\"detour2_index\""));

    // A reflex brain trained on each. Its score is zero in every creature
    // of every generation, while what a reflex can learn goes up.
    let reflex = small("reflex");
    for (probe, gens) in [("detour2", 60), ("homing2", 60)] {
        let (rows, _) = battery::train(&reflex, probe, 1, gens, |_| {}).unwrap();
        for r in &rows {
            assert!(r.best_index == 0.0 && r.mean_index == 0.0 && r.median_index == 0.0, "{probe}: a reflex brain scored {r:?}");
        }
        let (start, end) = (&rows[0].score, &rows[gens as usize - 1].score);
        let (from, to) = if probe == "detour2" { (start.detour2_found, end.detour2_found) } else { (start.homing2_outbound, end.homing2_outbound) };
        assert!(to > from + 0.2, "{probe}: selection on the tie-break did nothing, {from:.3} to {to:.3}");
    }
    // A brain with a memory is not held at zero.
    let (rows, _) = battery::train(&cfg, "detour2", 1, 12, |_| {}).unwrap();
    assert!(rows.iter().any(|r| r.best_index != 0.0), "no recurrent brain scored on detour-v2 at all");

    // In a run.
    let mut plain = small("recurrent");
    plain.probes = ["learning", "detour", "homing"].iter().map(|p| p.to_string()).collect();
    let mut on = plain.clone();
    on.name = "gate-probes-v2".into();
    on.probes.extend(["detour2".to_string(), "homing2".to_string()]);
    assert!(on.validate().is_ok() && on.hash() != plain.hash());
    assert!(store::gen_fields(&plain).extra.is_empty());
    assert_eq!(store::gen_fields(&on).extra, vec![extra::DETOUR2_INDEX, extra::DETOUR2_FOUND, extra::DETOUR2_SUCCESS, extra::HOMING2_INDEX, extra::HOMING2_SHARE, extra::HOMING2_SUCCESS, extra::HOMING2_OUTBOUND]);
    assert_eq!(&extra::NAMES[extra::DETOUR2_INDEX..=extra::HOMING2_OUTBOUND], ["detour2_index_mean", "detour2_found_mean", "detour2_success_mean", "homing2_index_mean", "homing2_share_mean", "homing2_success_mean", "homing2_outbound_mean"]);
    let dir = repeats_and_resumes(&on, "probes-v2");
    for col in ["detour2_index_mean", "detour2_found_mean", "detour2_success_mean", "homing2_index_mean", "homing2_share_mean", "homing2_success_mean", "homing2_outbound_mean"] {
        let v = logged(&dir, col);
        assert_eq!(v.len(), 12, "{col}");
        for (gen, x) in v.iter().enumerate() {
            assert_eq!(x.is_nan(), gen % 3 != 0, "{col} at generation {gen}: {x}");
            assert!(x.is_nan() || (-1.0..=1.0).contains(x), "{col} at generation {gen}: {x}");
        }
    }
    assert_eq!(logged(&dir, "detour_success_mean").len(), 12, "the first versions are logged beside them");
    let _ = std::fs::remove_dir_all(dir);
}

/// Reversal with its control. `ReversalRule::LearnedThenReversed` selects
/// on the smaller of the reversal index and the score before the swap, the
/// rule before it is still there and gives the rows it always gave, and
/// `log.reversal_before_swap` puts the score before the swap in the log
/// of a run. Off by default and out of the frozen config.
#[test]
fn reversal_training_needs_the_first_lesson_and_the_log_can_hold_it() {
    use em_engine::battery::{self, Battery, ReversalRule};
    use em_engine::evolve::extra;
    let cfg = small("plastic");
    // The two rules on one population: the new one is never above either part.
    let run = Run::new(Arc::new(cfg.clone()), 5);
    let mut b = Battery::with(&cfg, run.brain.as_ref(), run.n, [false, true, false, false]);
    b.run(run.brain.as_ref(), &run.genomes, run.gen_key());
    let mut differ = 0;
    for i in 0..run.n {
        let (old, _) = b.fitness(1, i);
        let (new, tie) = b.fitness_by(1, i, ReversalRule::LearnedThenReversed);
        let (rev, before) = (b.reversal[i] as f64, b.before_swap[i] as f64);
        assert_eq!((old, b.fitness_by(1, i, ReversalRule::Index).0), (rev, rev));
        assert_eq!((new, tie), (rev.min(before), 0.5 * (rev + before)));
        differ += (new != old) as usize;
    }
    assert!(differ > 0, "the two rules agreed on every creature of a random population");
    // Training by each rule. The old rule through `train` is what it was.
    let (by_old, _) = battery::train(&cfg, "reversal", 2, 8, |_| {}).unwrap();
    let (by_old_named, _) = battery::train_by(&cfg, "reversal", ReversalRule::Index, 2, 8, |_| {}).unwrap();
    let (by_new, _) = battery::train_by(&cfg, "reversal", ReversalRule::LearnedThenReversed, 2, 8, |_| {}).unwrap();
    assert_eq!(format!("{by_old:?}"), format!("{by_old_named:?}"));
    assert_ne!(format!("{by_old:?}"), format!("{by_new:?}"));
    for r in &by_new {
        // The best creature by the new rule is no better than the best by its parts allow.
        assert!(r.best_index <= 1.0 && r.best_index >= r.median_index, "{r:?}");
    }
    // The rule changes nothing for another probe.
    let (m1, _) = battery::train_by(&cfg, "memory", ReversalRule::Index, 2, 4, |_| {}).unwrap();
    let (m2, _) = battery::train_by(&cfg, "memory", ReversalRule::LearnedThenReversed, 2, 4, |_| {}).unwrap();
    assert_eq!(format!("{m1:?}"), format!("{m2:?}"));

    // The log.
    let mut plain = small("recurrent");
    plain.probes = ["learning", "reversal"].iter().map(|p| p.to_string()).collect();
    assert!(!plain.log.reversal_before_swap && !plain.canonical().contains("reversal_before_swap"), "the default must stay out of the frozen config");
    let mut on = plain.clone();
    on.name = "gate-before-swap".into();
    on.log.reversal_before_swap = true;
    assert!(on.validate().is_ok() && on.canonical().contains("\"reversal_before_swap\":true"));
    assert_eq!(store::gen_fields(&on).extra, vec![extra::REVERSAL_BEFORE_SWAP]);
    let mut wrong = on.clone();
    wrong.probes = vec!["learning".into()];
    assert!(wrong.validate().unwrap_err().contains("log.reversal_before_swap"));
    let dir = repeats_and_resumes(&on, "before-swap");
    let (v, index) = (logged(&dir, "reversal_before_swap_mean"), logged(&dir, "reversal_index_mean"));
    assert_eq!((v.len(), index.len()), (12, 12));
    for (gen, x) in v.iter().enumerate() {
        assert_eq!(x.is_nan(), gen % 3 != 0, "generation {gen}: {x}");
        assert!(x.is_nan() || (-1.0..=1.0).contains(x));
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// `log.hidden_bites` and `log.nest_near_bites`. Off by default and out
/// of the frozen config, refused in a world they say nothing about, and
/// they change nothing in the world: the same lives give the same bites
/// with and without them. The shares are the world's own counts.
#[test]
fn the_bites_in_the_dark_and_the_bites_at_home_can_be_logged() {
    use em_engine::evolve::extra;
    let mut plain = small("recurrent");
    plain.probes.clear();
    assert!(!plain.canonical().contains("hidden_bites") && !plain.canonical().contains("nest_near_bites"), "the defaults must stay out of the frozen config");
    for wrong in [|c: &mut Config| c.log.hidden_bites = true, |c: &mut Config| c.log.nest_near_bites = true] {
        let mut c = plain.clone();
        wrong(&mut c);
        assert!(c.validate().is_err(), "a setting was taken in a world it says nothing about");
    }
    let mut dark = plain.clone();
    dark.name = "gate-hidden-bites".into();
    (dark.world.food_shown_ticks, dark.world.food_hidden_ticks) = (20, 30);
    let mut nest = plain.clone();
    nest.name = "gate-nest-near".into();
    nest.world.nest_radius = 4.0;
    for (base, set, column, at) in [
        (dark, (|c: &mut Config| c.log.hidden_bites = true) as fn(&mut Config), "food_hidden_bites_share", extra::HIDDEN_BITES),
        (nest, |c: &mut Config| c.log.nest_near_bites = true, "nest_bitten_near_share", extra::NEST_NEAR),
    ] {
        for mode in ["generational", "ecological"] {
            let mut off = base.clone();
            off.mode = mode.into();
            let mut on = off.clone();
            set(&mut on);
            assert!(on.validate().is_ok() && on.hash() != off.hash(), "{column}");
            assert_eq!(store::gen_fields(&on).extra.last(), Some(&at));
            assert!(!store::gen_fields(&off).extra.contains(&at));
            assert_eq!(extra::NAMES[at], column);
            // The same lives on one root, with and without the setting.
            let mut a = Run::new(Arc::new(off), 3);
            let mut b = Run::new(Arc::new(on.clone()), 3);
            b.root = a.root;
            b.reseed_from_root();
            for gen in 0..3 {
                a.begin_generation();
                b.begin_generation();
                a.run_life(None);
                b.run_life(None);
                let (ra, rb) = (a.stats((0.0, 0.0), None, None), b.stats((0.0, 0.0), None, None));
                assert!(ra.foraging.to_bits() == rb.foraging.to_bits() && ra.mean_good_bites.to_bits() == rb.mean_good_bites.to_bits() && a.world.eaten == b.world.eaten, "{column}, {mode}, generation {gen}: the setting changed a life");
                assert!(ra.extra[at].is_nan(), "a run without the setting has no such measure");
                let (w, x) = (&b.world, rb.extra[at]);
                assert!((0.0..=1.0).contains(&x), "{column}, {mode}, generation {gen}: {x}");
                if at == extra::HIDDEN_BITES {
                    assert_eq!(x, w.hidden_bites as f64 / (w.eaten[0] + w.eaten[1]) as f64);
                    // Food is hidden for 3 ticks in 5, and is bitten then too.
                    assert!(w.hidden_bites > 0 && w.hidden_bites < w.eaten[0] + w.eaten[1], "{mode}: {} of {:?}", w.hidden_bites, w.eaten);
                } else {
                    assert_eq!(x, w.bitten_near as f64 / w.bitten as f64);
                    assert!(w.bitten_near > 0 && w.bitten_near <= w.bitten, "{mode}: {} of {}", w.bitten_near, w.bitten);
                }
                if a.eco.is_none() {
                    a.rank_by_energy();
                    b.rank_by_energy();
                    a.breed();
                    b.breed();
                    assert!(a.genomes == b.genomes, "{column}: the setting changed who bred");
                }
            }
            let dir = repeats_and_resumes(&on, &format!("{column}-{mode}"));
            let v = logged(&dir, column);
            assert!(v.len() == 12 && v.iter().all(|x| (0.0..=1.0).contains(x)), "{column}, {mode}: {v:?}");
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// One life of a run, tick by tick, with `each` called after every tick,
/// then the end of the generation or epoch.
fn live_one(run: &mut Run, mut each: impl FnMut(&Run)) {
    run.begin_generation();
    while run.world.tick < run.world.lifetime {
        run.think();
        run.settle();
        each(run);
    }
    if run.eco.is_some() {
        run.eco_rows(false);
        run.end_epoch();
    } else {
        run.rank_by_energy();
        run.breed();
    }
}

/// `world.held_ticks`. Off by default and out of the frozen config, and
/// refused outside a memory world. While creatures are held none turns or
/// moves, to the bit, and they still bite. In the other ticks they move.
/// Runs repeat and resume exactly.
#[test]
fn creatures_held_while_food_is_shown_neither_turn_nor_move() {
    let mut plain = small("recurrent");
    plain.probes.clear();
    (plain.world.food_shown_ticks, plain.world.food_hidden_ticks) = (4, 12);
    assert!(plain.world.held_ticks == 0 && !plain.canonical().contains("held_ticks"), "the default must stay out of the frozen config");
    let mut cfg = plain.clone();
    cfg.name = "gate-held".into();
    cfg.world.held_ticks = 6;
    assert!(cfg.validate().is_ok() && cfg.canonical().contains("\"held_ticks\":6") && cfg.hash() != plain.hash());
    for wrong in [|c: &mut Config| c.world.held_ticks = 16, |c: &mut Config| (c.world.food_shown_ticks, c.world.food_hidden_ticks) = (0, 0)] {
        let mut c = cfg.clone();
        wrong(&mut c);
        assert!(c.validate().unwrap_err().contains("world.held_ticks"));
    }
    for mode in ["generational", "ecological"] {
        let mut c = cfg.clone();
        c.mode = mode.into();
        let mut run = Run::new(Arc::new(c), 3);
        let (mut still_ticks, mut moved, mut bites_held) = (0u64, 0u64, 0u64);
        for _ in 0..2 {
            run.begin_generation();
            while run.world.tick < run.world.lifetime {
                run.think();
                let w = &run.world;
                let held = w.tick % 16 < 6;
                let before: Vec<(usize, [u32; 4])> = w.live.iter().map(|&i| i as usize).map(|i| (i, [w.x[i].to_bits(), w.y[i].to_bits(), w.hx[i].to_bits(), w.hy[i].to_bits()])).collect();
                let eaten = w.eaten[0] + w.eaten[1];
                let ids = run.eco.as_ref().map(|e| e.ids.clone());
                run.settle();
                let w = &run.world;
                for &(i, was) in &before {
                    // A slot that got a newborn in this tick is another creature.
                    if !w.alive(i) || ids.as_ref().is_some_and(|ids| run.eco.as_ref().unwrap().ids[i] != ids[i]) {
                        continue;
                    }
                    let now = [w.x[i].to_bits(), w.y[i].to_bits(), w.hx[i].to_bits(), w.hy[i].to_bits()];
                    if held {
                        assert_eq!(now, was, "{mode}: creature {i} turned or moved while held");
                        still_ticks += 1;
                    } else {
                        moved += (now != was) as u64;
                    }
                }
                if held {
                    bites_held += w.eaten[0] + w.eaten[1] - eaten;
                }
            }
            if run.eco.is_some() {
                run.eco_rows(false);
                run.end_epoch();
            } else {
                run.rank_by_energy();
                run.breed();
            }
        }
        assert!(still_ticks > 0 && moved > 0 && bites_held > 0, "{mode}: held {still_ticks}, moved {moved}, bites while held {bites_held}");
    }
    let dir = repeats_and_resumes(&cfg, "held");
    assert_eq!(logged(&dir, "foraging").len(), 12);
    let _ = std::fs::remove_dir_all(dir);
}

/// `world.pockets` and `world.pocket_hand`. Off by default and out of the
/// frozen config. Every food item lies in the middle of a pocket of its
/// own, the walls of a pocket are where its shape says and no two pockets
/// overlap, an eaten item grows back somewhere else and its pocket goes
/// with it, pinwheel pockets all have one hand and both hands come up,
/// and runs repeat and resume exactly in both modes.
#[test]
fn every_food_item_lies_in_a_pocket_of_walls_that_goes_with_it() {
    use em_engine::evolve::extra;
    let mut plain = small("recurrent");
    plain.probes.clear();
    plain.world.food_count = 12;
    assert!(!plain.world.pockets && !plain.canonical().contains("pocket"), "the defaults must stay out of the frozen config");
    let mut cfg = plain.clone();
    cfg.name = "gate-pockets".into();
    (cfg.world.pockets, cfg.world.wall_length) = (true, 2.5);
    assert!(cfg.validate().is_ok() && cfg.canonical().contains("\"pockets\":true") && cfg.hash() != plain.hash());
    assert_eq!(store::gen_fields(&cfg).extra, vec![extra::WALL_BUMPS]);
    for wrong in [|c: &mut Config| c.world.food_count = 96, |c: &mut Config| c.world.walls = 8, |c: &mut Config| c.world.wall_length = 9.0, |c: &mut Config| c.world.regions = 2, |c: &mut Config| c.brain.backend = "gpu".into()] {
        let mut c = cfg.clone();
        wrong(&mut c);
        assert!(c.validate().is_err(), "a pocket world that cannot be was taken");
    }
    let mut hand = plain.clone();
    hand.world.pocket_hand = true;
    assert!(hand.validate().unwrap_err().contains("world.pocket_hand"));
    hand = cfg.clone();
    hand.name = "gate-pocket-hand".into();
    hand.world.pocket_hand = true;
    assert!(hand.validate().is_ok() && hand.canonical().contains("\"pocket_hand\":true") && hand.hash() != cfg.hash());
    assert_eq!((cfg.pocket_span(), hand.pocket_span()), (2.5, 3.75));
    let h = 1.25f32;
    for (c, pinwheel) in [(&cfg, false), (&hand, true)] {
        for mode in ["generational", "ecological"] {
            let mut c = c.clone();
            c.mode = mode.into();
            let span = c.pocket_span();
            let mut run = Run::new(Arc::new(c), 4);
            let (bw, bh) = (run.world.body.w, run.world.body.h);
            let short = move |d: f32, size: f32| if d > 0.5 * size { d - size } else if d < -0.5 * size { d + size } else { d };
            let per = if pinwheel { 4 } else { 3 };
            let (mut hands, mut opens, mut moved, mut bumps) = ([0u32; 2], [0u32; 4], 0u32, 0u64);
            for gen in 0..6 {
                let mut was: Vec<(f32, f32, u8)> = Vec::new();
                live_one(&mut run, |run| {
                    let w = &run.world;
                    assert_eq!(w.walls.len(), w.fx.len() * per);
                    // The walls of every pocket stand round its food item.
                    for j in 0..w.fx.len() {
                        let mut sides = [false; 4];
                        for wall in &w.walls[j * per..(j + 1) * per] {
                            let (dx, dy) = (short(wall[0] - w.fx[j], bw), short(wall[1] - w.fy[j], bh));
                            // Out from the middle across the wall, and along it.
                            let (out, along) = if wall[2] != 0.0 { (dx, dy) } else { (dy, dx) };
                            let side = if wall[2] != 0.0 { if out > 0.0 { 0 } else { 2 } } else if out > 0.0 { 1 } else { 3 };
                            assert!(!sides[side], "{mode}: two walls on one side of the pocket of item {j}");
                            sides[side] = true;
                            if pinwheel {
                                assert!((out.abs() - 1.25 * h).abs() < 1e-3 && (along.abs() - 0.5 * h).abs() < 1e-3, "{mode}, item {j}: a blade at {out} out and {along} along");
                                // The hand: which way the blade is shifted.
                                let (nx, ny) = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][side];
                                let turn: f32 = if wall[2] != 0.0 { along * nx } else { -along * ny };
                                assert_eq!(turn.signum(), w.hand, "{mode}: the pocket of item {j} has another hand than the world says");
                            } else {
                                assert!((out.abs() - h).abs() < 1e-3 && along.abs() < 1e-3, "{mode}, item {j}: a side at {out} out and {along} along");
                            }
                        }
                        if !pinwheel && w.tick == 1 {
                            opens[sides.iter().position(|s| !s).unwrap()] += 1;
                        }
                        // No pocket overlaps another.
                        for o in 0..j {
                            let (dx, dy) = (short(w.fx[j] - w.fx[o], bw), short(w.fy[j] - w.fy[o], bh));
                            assert!(dx.abs() >= span - 1e-3 || dy.abs() >= span - 1e-3, "{mode}, generation {gen}: the pockets of items {o} and {j} overlap");
                        }
                    }
                    if w.tick == 1 {
                        hands[(w.hand > 0.0) as usize] += 1;
                    }
                    // An item that was used up and is back is somewhere else.
                    for (j, &(x, y, left)) in was.iter().enumerate() {
                        if left == 0 && w.famount[j] > 0 {
                            assert!(x != w.fx[j] || y != w.fy[j], "{mode}: item {j} grew back where it was eaten");
                            moved += 1;
                        }
                    }
                    was = (0..w.fx.len()).map(|j| (w.fx[j], w.fy[j], w.famount[j])).collect();
                    bumps = bumps.max(w.bumps);
                });
            }
            assert!(moved > 0 && bumps > 0, "{mode}: {moved} items grew back, at most {bumps} bumps in a life");
            assert!(hands[0] > 0 && hands[1] > 0, "{mode}: six generations had one hand only, {hands:?}");
            if !pinwheel {
                assert!(opens.iter().all(|&o| o > 5), "{mode}: the open sides are not spread over the four, {opens:?}");
            }
            if mode == "generational" || pinwheel {
                let mut c = run.cfg.as_ref().clone();
                c.name = format!("{}-{mode}", c.name);
                let dir = repeats_and_resumes(&c, &format!("pockets-{pinwheel}-{mode}"));
                let b = logged(&dir, "wall_bumps");
                assert!(b.len() == 12 && b[0] > 0.0, "{b:?}");
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }
}

/// `world.nest_sites` and `world.nest_clear`. Off by default and out of
/// the frozen config. Every creature's home is one of the nests, a life
/// with generations starts within one unit of it, a newborn's home is the
/// nest nearest to where it is born, no food item ever lies within the
/// clear distance of a nest, and so no bite is taken within the nest
/// radius. Runs repeat and resume exactly in both modes.
#[test]
fn nests_are_laid_out_and_no_food_grows_near_them() {
    let mut plain = small("recurrent");
    plain.probes.clear();
    plain.world.nest_radius = 3.0;
    assert!(plain.world.nest_sites == 0 && !plain.canonical().contains("nest_sites") && !plain.canonical().contains("nest_clear"), "the defaults must stay out of the frozen config");
    let mut cfg = plain.clone();
    cfg.name = "gate-nest-sites".into();
    (cfg.world.nest_sites, cfg.world.nest_clear) = (3, 5.0);
    cfg.log.nest_near_bites = true;
    assert!(cfg.validate().is_ok() && cfg.canonical().contains("\"nest_sites\":3") && cfg.canonical().contains("\"nest_clear\":5.0"));
    for wrong in [|c: &mut Config| c.world.nest_radius = 0.0, |c: &mut Config| c.world.nest_sites = 0, |c: &mut Config| c.world.nest_clear = 9.0, |c: &mut Config| c.world.regions = 2] {
        let mut c = cfg.clone();
        c.log.nest_near_bites = false;
        wrong(&mut c);
        assert!(c.validate().is_err(), "a nest world that cannot be was taken");
    }
    for mode in ["generational", "ecological"] {
        let mut c = cfg.clone();
        c.mode = mode.into();
        let mut run = Run::new(Arc::new(c), 2);
        let (bw, bh) = (run.world.body.w, run.world.body.h);
        let short = move |d: f32, size: f32| if d > 0.5 * size { d - size } else if d < -0.5 * size { d + size } else { d };
        let (mut regrown, mut banked) = (0u64, 0i64);
        for gen in 0..3 {
            let mut was: Vec<u8> = Vec::new();
            live_one(&mut run, |run| {
                let w = &run.world;
                assert_eq!(w.sites.len(), 3);
                for &i in &w.live {
                    let i = i as usize;
                    // Its home is a nest: the nearest one, or in a run with
                    // generations the one its slot was given.
                    let at = w.sites.iter().position(|s| s[0] == w.nest_x[i] && s[1] == w.nest_y[i]).unwrap_or_else(|| panic!("{mode}: the home of creature {i} is no nest"));
                    if mode == "generational" {
                        assert_eq!(at, i % 3);
                    }
                }
                for j in 0..w.fx.len() {
                    for s in &w.sites {
                        let (dx, dy) = (short(w.fx[j] - s[0], bw), short(w.fy[j] - s[1], bh));
                        assert!(dx * dx + dy * dy >= 25.0, "{mode}, generation {gen}: food item {j} lies {} from a nest", (dx * dx + dy * dy).sqrt());
                    }
                }
                regrown += (0..was.len()).filter(|&j| was[j] == 0 && w.famount[j] > 0).count() as u64;
                was = w.famount.clone();
                assert_eq!(w.bitten_near, 0, "{mode}: a bite was taken within the nest radius");
                banked = w.banked;
            });
            if gen == 0 && mode == "generational" {
                // Where the life after this one starts: at home.
                run.begin_generation();
                let w = &run.world;
                for i in 0..run.n {
                    let (dx, dy) = (short(w.x[i] - w.nest_x[i], bw), short(w.y[i] - w.nest_y[i], bh));
                    assert!(dx.abs() <= 1.0 + 1e-4 && dy.abs() <= 1.0 + 1e-4, "creature {i} starts {dx}, {dy} from its home");
                }
                run.rank_by_energy();
                run.breed();
            }
        }
        assert!(regrown > 0, "{mode}: no food grew back");
        let _ = banked;
        let mut c = run.cfg.as_ref().clone();
        c.name = format!("gate-nest-sites-{mode}");
        let dir = repeats_and_resumes(&c, &format!("nest-sites-{mode}"));
        let near = logged(&dir, "nest_bitten_near_share");
        assert!(near.len() == 12 && near.iter().all(|x| x.is_nan() || *x == 0.0), "{near:?}");
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// Training on several probes at once. A creature is probed on every probe
/// named and selected on one number made of its scores. With one probe in
/// the list it is the training on that probe alone, generation for
/// generation, so nothing about the single training changed.
#[test]
fn training_on_several_probes_selects_on_all_of_them_and_one_alone_is_what_it_was() {
    use em_engine::battery::{self, Combine, ReversalRule};
    let rule = ReversalRule::LearnedThenReversed;
    let cfg = small_v2("recurrent");
    // One probe in the list is the single training, by any rule that has
    // one order for one score.
    let (alone, kept) = battery::train_by(&cfg, "memory", rule, 3, 5, |_| {}).unwrap();
    for combine in [Combine::Min, Combine::Mean, Combine::Rank] {
        let (many, kept_many) = battery::train_many(&cfg, &["memory"], rule, combine, 3, 5, |_| {}).unwrap();
        assert_eq!(kept, kept_many, "{combine:?}");
        for (a, m) in alone.iter().zip(&many) {
            assert_eq!((a.best_index, a.mean_index, a.median_index), (m.own[0].best, m.own[0].mean, m.own[0].median));
            assert_eq!(format!("{:?}", a.score), format!("{:?}", m.score.unwrap()));
            assert!(m.learning.is_none());
        }
    }
    let (learn, kept) = probe::train(&cfg, 3, 4, |_| {});
    let (many, kept_many) = battery::train_many(&cfg, &["learning"], rule, Combine::Min, 3, 4, |_| {}).unwrap();
    assert_eq!(kept, kept_many);
    for (a, m) in learn.iter().zip(&many) {
        assert_eq!(format!("{:?}", (a.best_index, a.mean_index, a.median_index)), format!("{:?}", (m.own[0].best, m.learning.unwrap().index_mean, m.learning.unwrap().index_median)));
        assert!(m.score.is_none());
    }

    // Several at once. The rows hold every probe named, in the order named.
    let names = ["learning", "memory", "reversal", "detour2", "homing2"];
    let mut by = Vec::new();
    for combine in [Combine::Min, Combine::Mean, Combine::Rank] {
        let (rows, kept) = battery::train_many(&cfg, &names, rule, combine, 1, 6, |_| {}).unwrap();
        let (again, kept_again) = battery::train_many(&cfg, &names, rule, combine, 1, 6, |_| {}).unwrap();
        assert_eq!(kept, kept_again, "training twice gave two populations");
        assert_eq!(format!("{rows:?}"), format!("{again:?}"));
        assert_eq!(kept.len(), cfg.population * Run::new(Arc::new(cfg.clone()), 0).genome_len());
        for r in &rows {
            assert_eq!(r.own.iter().map(|o| o.probe.as_str()).collect::<Vec<_>>(), names);
            let s = r.score.unwrap();
            assert!(r.learning.is_some() && !s.memory_index.is_nan() && !s.reversal_before_swap.is_nan() && !s.detour2_found.is_nan() && !s.homing2_outbound.is_nan());
            assert!(s.detour_success.is_nan() && s.homing_index.is_nan(), "a probe that was not named was run");
            // No creature's smallest score is above its mean score, and
            // none is above the best on any one probe.
            assert!(r.smallest.best <= r.average.best + 1e-12 && r.smallest.mean <= r.average.mean + 1e-12);
            for o in &r.own {
                assert!(r.smallest.best <= o.best + 1e-12 && o.of_first <= o.best, "{r:?}");
            }
            match combine {
                // The ties inside a probe are broken at a thousandth.
                Combine::Min => assert!((r.fitness.best - r.smallest.best).abs() <= 1e-3 && (r.fitness.mean - r.smallest.mean).abs() <= 1e-3),
                Combine::Mean => assert!((r.fitness.mean - r.average.mean).abs() <= 1e-3),
                Combine::Rank => assert!(r.fitness.best <= 1.0 && r.fitness.median >= 0.0 && r.fitness.best >= r.fitness.median),
            }
        }
        by.push(format!("{kept:?}"));
    }
    assert!(by[0] != by[1] && by[0] != by[2] && by[1] != by[2], "two rules bred the same population");
    // The rule for reversal reaches the list.
    let (a, _) = battery::train_many(&cfg, &["memory", "reversal"], ReversalRule::Index, Combine::Min, 1, 4, |_| {}).unwrap();
    let (b, _) = battery::train_many(&cfg, &["memory", "reversal"], rule, Combine::Min, 1, 4, |_| {}).unwrap();
    assert_ne!(format!("{a:?}"), format!("{b:?}"));
    // What it refuses.
    assert!(battery::train_many(&cfg, &["memory", "memory"], rule, Combine::Min, 0, 1, |_| {}).unwrap_err().contains("twice"));
    assert!(battery::train_many(&cfg, &["memory", "smell"], rule, Combine::Min, 0, 1, |_| {}).unwrap_err().contains("no probe 'smell'"));
    assert!(battery::train_many(&cfg, &[], rule, Combine::Min, 0, 1, |_| {}).is_err());
}

/// The side probe, side-v1: where the food was, over a few ticks. A food
/// is shown to one side while the creature is held, hidden, and after a
/// delay the creature is scored on whether it is nearer to where the food
/// was than to the mirrored point. A brain with no memory scores exactly
/// zero, in calibration, in training and in a run. A probe of its own,
/// off unless a config lists it.
#[test]
fn the_side_probe_gives_a_reflex_exactly_zero_and_shows_the_food_that_is_good() {
    use em_engine::battery::{self, Battery, ReversalRule, PROBES, SIDE_DELAYS, SIDE_VERSION};
    use em_engine::evolve::extra;
    let cfg = small("recurrent");
    let c = battery::calibrate_side(&cfg, 1024);
    assert_eq!((c.probe, c.delays), (SIDE_VERSION, SIDE_DELAYS));
    assert!(c.pass, "{c:?}");
    assert_eq!((c.oracle.side_by_delay, c.oracle.side_other, c.oracle.side_moved), ([1.0; 4], 1.0, 1.0), "the hand-coded agent must go to the side the food was on after every move");
    assert_eq!(c.reflex_max_abs_side, 0.0, "no reflex brain may score at all");
    assert!(c.reflex.side_moved > 0.2, "the reflex brains that scored zero must have moved: {:?}", c.reflex);
    assert!(c.random.side_index.abs() < 0.03 && c.random.side_other.abs() < 0.03, "{:?}", c.random);
    // The other probes are not run with it, and its scores stay out of a
    // reply that did not ask for it.
    assert!(c.reflex.memory_index.is_nan() && c.reflex.detour2_index.is_nan());
    let first = serde_json::to_string(&battery::calibrate(&cfg, 64).random).unwrap();
    let second = serde_json::to_string(&battery::calibrate2(&cfg, 64).random).unwrap();
    assert!(!first.contains("side") && !second.contains("side"), "{first} {second}");
    assert!(serde_json::to_string(&c.random).unwrap().contains("\"side_by_delay\""));

    // The food shown is the battery's `cue`, and the control is the other
    // type. One population by both. The scores are within range and the
    // two foods do not give the same numbers.
    let run = Run::new(Arc::new(cfg.clone()), 4);
    let mut only = [false; PROBES.len()];
    only[PROBES.iter().position(|p| *p == "side").unwrap()] = true;
    let mut by_cue = Vec::new();
    for cue in [0u8, 1] {
        let mut b = Battery::with_all(&cfg, run.brain.as_ref(), run.n, only);
        b.cue = cue;
        b.run(run.brain.as_ref(), &run.genomes, run.gen_key());
        for i in 0..run.n {
            assert!(b.side_at[i].iter().all(|v| (-1.0..=1.0).contains(v)) && (-1.0..=1.0).contains(&b.side_other[i]) && (0.0..=1.0).contains(&b.side_moved[i]));
            let (index, tie) = b.fitness_by(6, i, ReversalRule::Index);
            assert_eq!((index, tie), (b.side_at[i].iter().map(|&m| m as f64).sum::<f64>() / 4.0, 0.0));
        }
        by_cue.push(format!("{:?}", b.side_at));
    }
    assert_ne!(by_cue[0], by_cue[1], "the food type shown made no difference to any creature");

    // Trained on it, a reflex brain is at zero in every creature of every
    // generation, and a brain with a memory learns it.
    let (rows, _) = battery::train(&small("reflex"), "side", 1, 40, |_| {}).unwrap();
    for r in &rows {
        assert!(r.best_index == 0.0 && r.mean_index == 0.0 && r.median_index == 0.0 && r.score.side_other == 0.0, "a reflex brain scored {r:?}");
    }
    let (rows, _) = battery::train(&cfg, "side", 1, 40, |_| {}).unwrap();
    let last = rows.last().unwrap();
    assert!(last.best_index > 0.5 && last.mean_index > rows[0].mean_index + 0.1, "a recurrent brain did not learn the side probe: {last:?}");

    // In a run.
    let mut plain = small("recurrent");
    plain.probes = vec!["memory".to_string()];
    let mut on = plain.clone();
    on.name = "gate-side".into();
    on.probes.push("side".to_string());
    assert!(on.validate().is_ok() && on.hash() != plain.hash());
    assert!(store::gen_fields(&plain).extra.is_empty());
    assert_eq!(store::gen_fields(&on).extra, (extra::SIDE_INDEX..=extra::SIDE_MOVED).collect::<Vec<_>>());
    let cols = ["side_index_mean", "side_delay_1_mean", "side_delay_3_mean", "side_delay_5_mean", "side_delay_9_mean", "side_other_mean", "side_moved_mean"];
    assert_eq!(&extra::NAMES[extra::SIDE_INDEX..=extra::SIDE_MOVED], cols);
    let dir = repeats_and_resumes(&on, "side");
    for col in cols {
        let v = logged(&dir, col);
        assert_eq!(v.len(), 12, "{col}");
        for (gen, x) in v.iter().enumerate() {
            assert_eq!(x.is_nan(), gen % 3 != 0, "{col} at generation {gen}: {x}");
            assert!(x.is_nan() || (-1.0..=1.0).contains(x), "{col} at generation {gen}: {x}");
        }
    }
    let (index, by_delay) = (logged(&dir, "side_index_mean"), ["side_delay_1_mean", "side_delay_3_mean", "side_delay_5_mean", "side_delay_9_mean"].map(|c| logged(&dir, c)));
    for gen in (0..12).step_by(3) {
        let mean = by_delay.iter().map(|d| d[gen]).sum::<f64>() / 4.0;
        assert!((index[gen] - mean).abs() < 1e-12, "the index is the mean of the four delays");
    }
    assert_eq!(logged(&dir, "memory_index_mean").len(), 12);
    let _ = std::fs::remove_dir_all(dir);
    // A reflex brain in a run is at zero in every probed generation.
    let mut reflex = on.clone();
    reflex.brain.architecture = "reflex".into();
    reflex.name = "gate-side-reflex".into();
    reflex.validate().unwrap();
    let dir = tmp("side-reflex");
    let (d, _) = runner::run_all(reflex, &dir, &[0], &Options { threads: 1, ..Default::default() }).unwrap();
    for col in ["side_index_mean", "side_other_mean"] {
        assert!(logged(&d, col).iter().step_by(3).all(|x| *x == 0.0), "{col} of a reflex brain in a run");
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// `probe.lived`, a lived start for memory, reversal, detour, homing and
/// the second detour and homing probes. Every place where one of them
/// would start from a newborn brain it starts from the brain as the side
/// probe's short life left it. Off by default and out of the frozen
/// config. A brain with no memory scores what it scores without it, to
/// the bit, so every exact zero holds. A brain whose memory is in its
/// weights is read differently. The side probe is not touched.
#[test]
fn a_lived_start_leaves_a_brain_with_no_memory_where_it_was_and_reads_a_plastic_brain_anew() {
    use em_engine::battery::{self, Battery, ReversalRule, Start, PROBES};
    use em_engine::config::LIVED_PROBES;
    let plain = small("plastic");
    assert!(!plain.probe.lived && !plain.canonical().contains("lived"), "the default must stay out of the frozen config");
    let mut on = plain.clone();
    on.name = "gate-lived".into();
    on.probes = ["memory", "reversal", "detour2"].iter().map(|p| p.to_string()).collect();
    let before = on.hash();
    on.probe.lived = true;
    assert!(on.validate().is_ok() && on.canonical().contains("\"lived\":true") && on.hash() != before);
    let mut wrong = on.clone();
    wrong.probes = vec!["learning".to_string(), "side".to_string()];
    assert!(wrong.validate().unwrap_err().contains("probe.lived"));
    assert_eq!(LIVED_PROBES, PROBES[..6]);

    // One population by both starts, on all seven probes.
    let all = [true; 7];
    let both = |arch: &str| {
        let cfg = small(arch);
        let run = Run::new(Arc::new(cfg.clone()), 6);
        [false, true].map(|lived| {
            let mut b = Battery::with_all(&cfg, run.brain.as_ref(), run.n, all);
            assert_eq!(b.start, Start::Newborn);
            b.start = if lived { Start::Lived } else { Start::Newborn };
            b.run(run.brain.as_ref(), &run.genomes, run.gen_key());
            let each: Vec<String> = (0..run.n).map(|i| format!("{:?}", (0..7).map(|p| b.fitness_by(p, i, ReversalRule::LearnedThenReversed)).collect::<Vec<_>>())).collect();
            (format!("{:?}", b.score()), each, format!("{:?}{:?}{:?}", b.side_at, b.side_other, b.side_moved))
        })
    };
    // A reflex brain has nothing a life can change. Every score of every
    // creature is the same by both starts.
    let [newborn, lived] = both("reflex");
    assert_eq!(newborn, lived, "a lived start moved a reflex brain");
    // A plastic brain is not the brain it was born with. The side probe,
    // which always has the life, is the same by both.
    let [newborn, lived] = both("plastic");
    assert_eq!(newborn.2, lived.2, "the side probe changed with the start of the others");
    assert_ne!(newborn.0, lived.0, "a lived start made no difference to a plastic population");
    assert!(newborn.1.iter().zip(&lived.1).filter(|(a, b)| a != b).count() > plain.population / 10);
    // And the setting in the config is what the battery takes.
    let run = Run::new(Arc::new(on.clone()), 6);
    assert_eq!(Battery::new(&on, run.brain.as_ref(), 8).unwrap().start, Start::Lived);

    // Calibration with a lived start: every reflex brain at exactly zero
    // on the four probes that have a zero, and random agents at chance.
    let mut cal = small("recurrent");
    cal.probe.lived = true;
    let (c, c2) = (battery::calibrate(&cal, 512), battery::calibrate2(&cal, 512));
    assert!(c.reflex_is_zero && c.random_at_chance, "{c:?}");
    assert!(c2.reflex_is_zero && c2.random_at_chance, "{c2:?}");
    assert_eq!((c.reflex_max_abs_memory, c.reflex_max_abs_reversal, c2.reflex_max_abs_detour2, c2.reflex_max_abs_homing2), (0.0, 0.0, 0.0, 0.0));
    // The agents are the same as without it, so the reflex brains' other
    // scores are too.
    let (n, n2) = (battery::calibrate(&small("recurrent"), 512), battery::calibrate2(&small("recurrent"), 512));
    assert_eq!(format!("{:?}{:?}", c.reflex, c2.reflex), format!("{:?}{:?}", n.reflex, n2.reflex));

    // Training. The population bred does not depend on the start for a
    // reflex brain, and a plastic brain can be trained with a lived start.
    let mut reflex = small("reflex");
    let (a, ga) = battery::train_by(&reflex, "detour", ReversalRule::Index, 2, 5, |_| {}).unwrap();
    reflex.probe.lived = true;
    let (b, gb) = battery::train_by(&reflex, "detour", ReversalRule::Index, 2, 5, |_| {}).unwrap();
    assert!(format!("{a:?}") == format!("{b:?}") && ga == gb, "a lived start changed the training of a reflex brain");
    let mut plastic = small("plastic");
    let (a, _) = battery::train_by(&plastic, "memory", ReversalRule::Index, 2, 5, |_| {}).unwrap();
    plastic.probe.lived = true;
    let (b, _) = battery::train_by(&plastic, "memory", ReversalRule::Index, 2, 5, |_| {}).unwrap();
    assert_ne!(format!("{a:?}"), format!("{b:?}"));
    let (m, _) = battery::train_many(&plastic, &["memory", "side"], ReversalRule::LearnedThenReversed, battery::Combine::Min, 2, 3, |_| {}).unwrap();
    assert_eq!(m.len(), 3);

    // In a run.
    let dir = repeats_and_resumes(&on, "lived");
    for col in ["memory_index_mean", "reversal_index_mean", "detour2_index_mean", "detour2_found_mean"] {
        let v = logged(&dir, col);
        assert_eq!(v.len(), 12, "{col}");
        for (gen, x) in v.iter().enumerate() {
            assert_eq!(x.is_nan(), gen % 3 != 0, "{col} at generation {gen}: {x}");
            assert!(x.is_nan() || (-1.0..=1.0).contains(x), "{col} at generation {gen}: {x}");
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// `probe.varied_age`, a start of varied age, and a start of its own for a
/// probe in a list. With a varied start every creature lives a life in the
/// arena and each trial, or each set of trials scored against one another,
/// starts from its brain at an age drawn afresh between zero and the
/// bound. Off by default and out of the frozen config. A brain with no
/// memory scores what it scores from birth, to the bit, at any age. An age
/// of zero is a newborn.
#[test]
fn a_start_of_varied_age_keeps_every_zero_and_a_probe_in_a_list_can_have_its_own_start() {
    use em_engine::battery::{self, Battery, Combine, ReversalRule, Start, VARIED_AGES, VARIED_BOUND};
    let rule = ReversalRule::LearnedThenReversed;
    let plain = small("plastic");
    assert!(plain.probe.varied_age == 0 && !plain.canonical().contains("varied_age"), "the default must stay out of the frozen config");
    let mut on = plain.clone();
    on.name = "gate-varied".into();
    on.probes = ["memory", "detour2", "side"].iter().map(|p| p.to_string()).collect();
    let before = on.hash();
    on.probe.varied_age = 40;
    assert!(on.validate().is_ok() && on.canonical().contains("\"varied_age\":40") && on.hash() != before);
    assert_eq!(Start::of(&on), Start::Varied(40));
    let mut wrong = on.clone();
    wrong.probe.lived = true;
    assert!(wrong.validate().unwrap_err().contains("two starts"));
    let mut wrong = on.clone();
    wrong.probes = vec!["learning".to_string()];
    assert!(wrong.validate().unwrap_err().contains("probe.varied_age"));
    let mut alone = on.clone();
    alone.probes = vec!["side".to_string()];
    assert!(alone.validate().is_ok(), "the side probe can have a start of varied age");

    // One population by several starts, on all seven probes.
    let scores = |arch: &str, start: Start, key: u64| {
        let cfg = small(arch);
        let run = Run::new(Arc::new(cfg.clone()), 6);
        let mut b = Battery::with_all(&cfg, run.brain.as_ref(), run.n, [true; 7]);
        b.start = start;
        b.run(run.brain.as_ref(), &run.genomes, run.gen_key().derive(key));
        let six: Vec<String> = (0..run.n).map(|i| format!("{:?}", (0..6).map(|p| b.fitness_by(p, i, rule)).collect::<Vec<_>>())).collect();
        (six, format!("{:?}{:?}{:?}", b.side_at, b.side_other, b.side_moved), b.ages().to_vec())
    };
    // A reflex brain is the same brain at every age.
    let newborn = scores("reflex", Start::Newborn, 1);
    for start in [Start::Varied(50), Start::Age(37), Start::Age(0), Start::Lived] {
        let s = scores("reflex", start, 1);
        assert_eq!((&s.0, &s.1), (&newborn.0, &newborn.1), "{start:?} moved a reflex brain");
    }
    // An age of zero is a newborn for the six probes that start from birth.
    // The side probe at an age of zero is not the side probe as it is,
    // which has its short life.
    let newborn = scores("plastic", Start::Newborn, 1);
    let zero = scores("plastic", Start::Age(0), 1);
    assert_eq!(newborn.0, zero.0);
    assert_ne!(newborn.1, zero.1);
    assert_eq!(zero.2, vec![0]);
    // A plastic brain is another brain at another age.
    let old = scores("plastic", Start::Age(80), 1);
    assert!(old.0.iter().zip(&newborn.0).filter(|(a, b)| a != b).count() > plain.population / 10);
    let varied = scores("plastic", Start::Varied(50), 1);
    assert_ne!(varied.0, newborn.0);
    assert_ne!(varied.1, newborn.1, "the side probe takes the varied start too");
    // The ages: zero, then seven between 1 and the bound, the same for
    // one key and others for another.
    assert_eq!((varied.2.len(), varied.2[0]), (VARIED_AGES, 0));
    assert!(varied.2[1..].iter().all(|&a| (1..=50).contains(&a)), "{:?}", varied.2);
    assert_eq!(scores("plastic", Start::Varied(50), 1).2, varied.2);
    assert_ne!(scores("plastic", Start::Varied(50), 2).2, varied.2);

    // Calibration: every reflex brain at exactly zero on every probe that
    // has a zero, the side probe included, and random agents at chance.
    let mut cal = small("recurrent");
    cal.probe.varied_age = 60;
    let (c, c2, cs) = (battery::calibrate(&cal, 512), battery::calibrate2(&cal, 512), battery::calibrate_side(&cal, 512));
    assert!(c.reflex_is_zero && c.random_at_chance && c2.reflex_is_zero && c2.random_at_chance && cs.reflex_is_zero && cs.random_at_chance, "{c:?} {c2:?} {cs:?}");

    // Training with it. A reflex brain is trained as from birth.
    let mut reflex = small("reflex");
    let (a, ga) = battery::train_by(&reflex, "detour", ReversalRule::Index, 2, 5, |_| {}).unwrap();
    reflex.probe.varied_age = 30;
    let (b, gb) = battery::train_by(&reflex, "detour", ReversalRule::Index, 2, 5, |_| {}).unwrap();
    assert!(format!("{a:?}") == format!("{b:?}") && ga == gb);

    // A start of its own for a probe in a list. One probe three ways and
    // the side probe, in the order named.
    let names = ["memory", "memory@lived", "memory@varied", "side"];
    let (rows, kept) = battery::train_many(&plain, &names, rule, Combine::Min, 3, 4, |_| {}).unwrap();
    assert_eq!(kept.len(), plain.population * Run::new(Arc::new(plain.clone()), 0).genome_len());
    let (alone, _) = battery::train_many(&plain, &["memory", "side"], rule, Combine::Min, 3, 1, |_| {}).unwrap();
    for r in &rows {
        assert_eq!(r.own.iter().map(|o| o.probe.as_str()).collect::<Vec<_>>(), names);
        // The usual start is from birth, and its score is `score`. The
        // other two starts have an entry each.
        assert!(!r.score.unwrap().memory_index.is_nan() && !r.score.unwrap().side_index.is_nan());
        assert_eq!(r.score_by_start.iter().map(|s| s.start.as_str()).collect::<Vec<_>>(), ["lived", "varied"]);
        assert!(r.score_by_start.iter().all(|s| !s.score.memory_index.is_nan() && s.score.side_index.is_nan()));
    }
    // Generation 0 is one population, so a probe scores in the list what
    // it scores without the others.
    assert_eq!(format!("{:?}{:?}", rows[0].own[0], rows[0].own[3]), format!("{:?}{:?}", alone[0].own[0], alone[0].own[1]));
    assert_eq!(format!("{:?}", rows[0].score), format!("{:?}", alone[0].score));
    assert!(alone[0].score_by_start.is_empty());
    assert_ne!(format!("{:?}", rows[0].own[0]).replace("memory", ""), format!("{:?}", rows[0].own[1]).replace("memory@lived", ""));
    // With no bound given, `@varied` has the usual one.
    assert_eq!(VARIED_BOUND, 100);
    // The same start twice, a start for the learning probe and a start
    // that does not exist are refused. The side probe from birth and with
    // its life are one start.
    for (list, what) in [(vec!["memory", "memory@newborn"], "twice"), (vec!["side", "side@lived"], "twice"), (vec!["side@newborn", "side"], "twice"), (vec!["learning@lived", "memory"], "one start"), (vec!["memory@old"], "@newborn, @lived or @varied")] {
        assert!(battery::train_many(&plain, &list, rule, Combine::Min, 0, 1, |_| {}).unwrap_err().contains(what), "{list:?}");
    }
    // The usual start can be another, and `score` goes with it.
    let mut lived = plain.clone();
    lived.probe.lived = true;
    let (rows, _) = battery::train_many(&lived, &["memory", "memory@newborn"], rule, Combine::Mean, 3, 2, |_| {}).unwrap();
    assert_eq!(rows[0].score_by_start.iter().map(|s| s.start.as_str()).collect::<Vec<_>>(), ["newborn"]);
    assert_eq!(rows[0].score_by_start[0].score.memory_index, alone[0].score.unwrap().memory_index, "one population from birth, by two routes");
    assert!(rows[0].score.unwrap().memory_index != alone[0].score.unwrap().memory_index || rows[0].own[0].best != rows[0].own[1].best);

    // In a run.
    let dir = repeats_and_resumes(&on, "varied");
    for col in ["memory_index_mean", "detour2_index_mean", "side_index_mean", "side_delay_5_mean"] {
        let v = logged(&dir, col);
        assert_eq!(v.len(), 12, "{col}");
        for (gen, x) in v.iter().enumerate() {
            assert_eq!(x.is_nan(), gen % 3 != 0, "{col} at generation {gen}: {x}");
            assert!(x.is_nan() || (-1.0..=1.0).contains(x), "{col} at generation {gen}: {x}");
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// Plasticity switched off in a part of the battery, a lesion reading of a
/// saved population. `Life` sets every learning rate to zero in the life
/// before the trials and gives the born rates back for the trials.
/// `Trials` sets them to zero in the trials only. A brain with no learning
/// rates scores the same with either, to the bit. A plastic brain, whose
/// only memory is its weights, is a newborn again after a life without
/// plasticity, and has no memory at all in trials without it.
#[test]
fn plasticity_off_in_the_battery_leaves_a_brain_without_learning_rates_where_it_was() {
    use em_engine::battery::{Battery, PlasticityOff, ReversalRule, Start};
    let rule = ReversalRule::LearnedThenReversed;
    let scores = |arch: &str, start: Start, off: Option<PlasticityOff>| {
        let cfg = small(arch);
        let run = Run::new(Arc::new(cfg.clone()), 6);
        let mut b = Battery::with_all(&cfg, run.brain.as_ref(), run.n, [true; 7]);
        assert_eq!(b.plasticity_off, None, "off unless asked for");
        b.start = start;
        b.plasticity_off = off;
        b.run(run.brain.as_ref(), &run.genomes, run.gen_key());
        let six: Vec<Vec<(f64, f64)>> = (0..run.n).map(|i| (0..6).map(|p| b.fitness_by(p, i, rule)).collect()).collect();
        (six, format!("{:?}{:?}{:?}", b.side_at, b.side_other, b.side_moved), format!("{:?}", b.score()))
    };
    // No learning rates, nothing to switch off: the same by every start.
    for arch in ["reflex", "recurrent"] {
        assert!(Run::new(Arc::new(small(arch)), 0).brain.layout().rates.is_empty());
        for start in [Start::Newborn, Start::Lived, Start::Varied(40), Start::Age(60)] {
            let intact = scores(arch, start, None);
            for off in [PlasticityOff::Life, PlasticityOff::Trials] {
                assert_eq!(scores(arch, start, Some(off)), intact, "{arch} {start:?} {off:?}");
            }
        }
    }
    // A plastic brain. With plasticity off in the trials it has nothing to
    // remember with, so every probe that gives a brain with no memory
    // exactly zero gives it exactly zero, at any age.
    assert!(!Run::new(Arc::new(small("plastic")), 0).brain.layout().rates.is_empty());
    for start in [Start::Newborn, Start::Age(80)] {
        let (six, side, _) = scores("plastic", start, Some(PlasticityOff::Trials));
        for creature in &six {
            for p in [0, 1, 4, 5] {
                assert_eq!(creature[p].0, 0.0, "probe {p} at {start:?}: {creature:?}");
            }
        }
        let cfg = small("plastic");
        let zero = format!("{:?}{:?}", vec![[0.0f32; 4]; cfg.population], vec![0.0f32; cfg.population]);
        assert!(side.starts_with(&zero), "the side probe of a plastic brain with plasticity off in the trials");
    }
    // With plasticity off in the life its weights are as it was born, and
    // nothing else in it changes with age. So at any age the six probes
    // that start from birth score what a newborn scores.
    let newborn = scores("plastic", Start::Newborn, None);
    let frozen = scores("plastic", Start::Age(80), Some(PlasticityOff::Life));
    assert_eq!(frozen.0, newborn.0, "a plastic brain aged without plasticity is not the newborn");
    let aged = scores("plastic", Start::Age(80), None);
    assert_ne!(aged.0, newborn.0);
    // From birth there is no life, so `Life` changes only the side probe,
    // which always has one.
    let life = scores("plastic", Start::Newborn, Some(PlasticityOff::Life));
    assert_eq!(life.0, newborn.0);
    assert_ne!(life.1, newborn.1);
    // The insect-style brain has both a state and a learning rate, and
    // the lesion reaches it.
    let (a, b) = (scores("insect", Start::Age(80), None), scores("insect", Start::Age(80), Some(PlasticityOff::Trials)));
    assert_ne!(a.2, b.2, "plasticity off in the trials changed nothing in an insect-style population");
}

#[test]
fn a_config_with_numbers_no_world_can_have_is_refused() {
    let base = "name: odd\npopulation: 32\nlifetime_ticks: 60\ngenerations: 2\nbrain: { architecture: recurrent, max_hidden: 6 }\n";
    let with = |more: &str| Config::from_yaml(&format!("{base}{more}\n"));
    assert!(with("").is_ok());
    // Not a number, and without end. The setting is named.
    for (more, names) in [
        ("energy: { basal_per_tick: .nan }", "energy.basal_per_tick"),
        ("energy: { start: .inf }", "energy.start"),
        ("world: { bite_energy: -.inf }", "world.bite_energy"),
        ("world: { size: [64, .inf] }", "world.size"),
        ("genome: { mutation_sigma: .nan }", "genome.mutation_sigma"),
        ("genome: { mutation_sigma: 1.0e+300 }", "genome.mutation_sigma"),
        ("selection: { parent_fraction: .nan }", "selection.parent_fraction"),
        ("body: { max_speed: .nan }", "body.max_speed"),
    ] {
        let said = with(more).expect_err(more);
        assert!(said.contains(names), "{more}: {said}");
    }
    // Costs that would pay, and spreads below zero.
    let living = "mode: ecological\nbody: { social_vision: true }\npredators: { count: 2, living: { ";
    for (more, names) in [
        ("energy: { basal_per_tick: -1 }".to_string(), "energy.basal_per_tick"),
        ("energy: { move_per_tick: -0.01 }".into(), "energy.move_per_tick"),
        ("genome: { mutation_sigma: -1 }".into(), "genome.mutation_sigma"),
        ("genome: { init_sigma: -0.5 }".into(), "genome.init_sigma"),
        (format!("{living}basal_per_tick: -0.1 }} }}"), "predators.living.basal_per_tick"),
        (format!("{living}move_per_tick: -0.1 }} }}"), "predators.living.move_per_tick"),
    ] {
        let said = with(&more).expect_err(&more);
        assert!(said.contains(names), "{more}: {said}");
    }
    for cost in ["cost_per_neuron", "cost_per_synapse"] {
        let said = Config::from_yaml(&base.replace("max_hidden: 6", &format!("max_hidden: 6, {cost}: -0.001"))).expect_err(cost);
        assert!(said.contains(&format!("brain.{cost}")), "{said}");
    }
    // Zero is a cost and a spread like any other.
    assert!(with("energy: { basal_per_tick: 0, move_per_tick: 0 }\ngenome: { mutation_sigma: 0, init_sigma: 0 }").is_ok());
    // The learning probe needs a creature to probe.
    for version in [1, 2] {
        assert!(with(&format!("probes: [learning]\nprobe: {{ version: {version}, sample: 0 }}")).unwrap_err().contains("probe.sample"));
    }
    assert!(with("probe: { sample: 0 }").is_ok(), "nothing is probed, so nothing is asked of the sample");
    // The name is part of the folder's name.
    for name in ["''", "' '", "../../evil", "a/b", "'a\\b'", "a..b"] {
        let said = Config::from_yaml(&base.replace("name: odd", &format!("name: {name}"))).expect_err(name);
        assert!(said.contains("name"), "{name}: {said}");
    }
}

#[test]
fn no_config_in_the_project_has_such_numbers_or_names() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs");
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let read = if name.ends_with(".sweep.yaml") {
            em_engine::sweep::load(&p, std::path::Path::new("runs")).map(|_| ())
        } else if name.ends_with(".yaml") {
            Config::load(&p).map(|_| ())
        } else {
            continue;
        };
        // A config may be refused for another reason, such as a brain that
        // only a program of its own has.
        if let Err(e) = read {
            assert!(!["finite", "below 0", "probe.sample", "folder"].iter().any(|w| e.contains(w)), "{name}: {e}");
        }
        n += 1;
    }
    assert!(n > 30, "{n} configs were read");
}
