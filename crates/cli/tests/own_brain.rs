//! A brain added from outside the engine must behave like a built-in one:
//! energy balances, runs repeat on any thread count and resume exactly,
//! the probes run on it, and it can be recorded and lesioned.

#[path = "../examples/own_brain.rs"]
mod own_brain;

use em_engine::runner::{self, Options};
use em_engine::{Config, Run};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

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

#[test]
fn a_brain_added_from_outside_runs_like_a_built_in_one() {
    // Before it is registered, a config that names it is refused.
    let yaml = "
name: own-brain-test
world: { size: [32, 32], food_count: 96, fixity: 0.5 }
population: 64
lifetime_ticks: 160
generations: 8
brain: { architecture: leaky, max_hidden: 6, cost_per_neuron: 0.001, cost_per_synapse: 0.0001 }
probes: [learning, memory]
probe: { version: 2, sample: 16, every_generations: 2 }
log: { checkpoint_every: 4, replay_every: 4 }
";
    assert!(Config::from_yaml(yaml).unwrap_err().contains("unknown brain.architecture 'leaky'"));
    own_brain::register();
    assert!(em_engine::brain::register("leaky", Arc::new(|c: &Config, o: &em_engine::body::ObsLayout| Box::new(own_brain::Leaky::new(o, c.brain.max_hidden, 0.0)) as Box<dyn em_engine::brain::Brain>)).is_err(), "a name can be taken once");
    assert!(em_engine::brain::register("insect", Arc::new(|c: &Config, o: &em_engine::body::ObsLayout| Box::new(own_brain::Leaky::new(o, c.brain.max_hidden, 0.0)) as Box<dyn em_engine::brain::Brain>)).is_err(), "and not a built-in one");
    let cfg = Config::from_yaml(yaml).unwrap();

    // Energy gained equals energy spent plus energy stored, on every tick.
    let mut run = Run::new(Arc::new(cfg.clone()), 3);
    for _ in 0..2 {
        run.begin_generation();
        while run.world.tick < run.world.lifetime {
            let before = run.world.total_energy();
            run.step();
            let l = run.world.ledger;
            assert!(l.balanced() && l.gained == l.spent + (run.world.total_energy() - before));
        }
        run.rank_by_energy();
        run.breed();
    }

    // The same bytes on any thread count, and after a stop and a resume.
    let base = std::env::temp_dir().join(format!("em-own-brain-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (a, pa) = runner::run_all(cfg.clone(), &base.join("a"), &[0, 1, 2], &Options { threads: 1, ..Default::default() }).unwrap();
    assert!(pa.iter().all(|p| p.complete));
    let (b, _) = runner::run_all(cfg.clone(), &base.join("b"), &[0, 1, 2], &Options { threads: 3, ..Default::default() }).unwrap();
    let (c, _) = runner::run_all(cfg, &base.join("c"), &[0, 1, 2], &Options { stop_at: Some(5), ..Default::default() }).unwrap();
    runner::resume(&c, &Options::default()).unwrap();
    let (oa, ob, oc) = (outputs(&a), outputs(&b), outputs(&c));
    assert!(oa.keys().any(|k| k.ends_with(".emr")) && oa == ob && oa == oc, "a run with an added brain must repeat and resume exactly");

    // It is recorded like any other brain, and its group can be silenced.
    let opt = |lesion: &str| em_cli::record::RecordOpt { generation: Some(4), lesion: lesion.into(), weights_every: 100 };
    let (rec, _) = em_cli::record::record(&a, 0, &base.join("rec"), &opt("none")).unwrap();
    assert_eq!(rec["matches_log"], true);
    assert_eq!((rec["brain"].as_str(), rec["groups"][1]["name"].as_str(), rec["groups"][1]["len"].as_u64()), (Some("leaky"), Some("hidden"), Some(6)));
    em_cli::record::record(&a, 0, &base.join("cut"), &opt("hidden")).unwrap();
    let units = std::fs::read(base.join("cut").join("units.npy")).unwrap();
    let head = 10 + u16::from_le_bytes([units[8], units[9]]) as usize;
    assert!(units.len() > head && units[head..].chunks_exact(4).all(|v| f32::from_le_bytes(v.try_into().unwrap()) == 0.0), "a silenced group must be silent");
    let _ = std::fs::remove_dir_all(&base);
}
