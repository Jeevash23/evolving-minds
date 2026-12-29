//! What `em` says when it is asked for something it cannot do, and that it
//! then does nothing. Every test runs the program as a person would.

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

/// A folder of its own for one test, with a small config in it.
struct Place(PathBuf);

impl Place {
    fn new(name: &str) -> Place {
        let dir = std::env::temp_dir().join(format!("em-command-line-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("small.yaml"), "name: small\nseeds: 3\nworld: { size: [32, 32], food_count: 64 }\npopulation: 32\nlifetime_ticks: 60\ngenerations: 6\nbrain: { architecture: recurrent, max_hidden: 6 }\nprobes: [learning]\nprobe: { version: 2, sample: 32 }\nlog: { checkpoint_every: 2, replay_every: 0 }\n").unwrap();
        Place(dir)
    }
    fn em(&self, args: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_em")).args(args.split(' ')).current_dir(&self.0).output().unwrap()
    }
    /// The JSON reply of a command that must work.
    fn ask(&self, args: &str) -> Value {
        let out = self.em(&format!("{args} --json --quiet"));
        assert!(out.status.success(), "em {args}: {}", String::from_utf8_lossy(&out.stdout));
        serde_json::from_slice(&out.stdout).unwrap()
    }
    /// What a command that must fail says.
    fn refused(&self, args: &str) -> String {
        let out = self.em(&format!("{args} --json"));
        assert_eq!(out.status.code(), Some(1), "em {args} was not refused: {}", String::from_utf8_lossy(&out.stdout));
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        v["error"].as_str().unwrap().to_string()
    }
    /// Files and folders here, by name.
    fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
        v.sort();
        v
    }
    fn path(&self, p: &str) -> PathBuf {
        self.0.join(p)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The run folder a `run` reply names, as the commands take it.
fn folder(reply: &Value) -> String {
    reply["run_dir"].as_str().unwrap().to_string()
}

#[test]
fn a_mistyped_option_runs_nothing() {
    let p = Place::new("options");
    for (args, says) in [("run small.yaml --sedes 1 --stop-at 1", "--sedes"), ("run small.yaml --dry-run", "--dry-run"), ("run small.yaml --seed 0 --out", "--out wants a value")] {
        let said = p.refused(args);
        assert!(said.contains(says), "{args}: {said}");
        assert_eq!(p.names(), ["small.yaml"], "em {args} wrote something");
    }
    let run = folder(&p.ask("run small.yaml --seed 0"));
    assert!(p.refused(&format!("report {run} --seed 9")).contains("--seed"));
    // A learning probe there is none of.
    assert!(p.refused(&format!("learners {run} --score 1,3")).contains("Got '3'"));
    assert!(p.ask(&format!("learners {run} --score 1,2")).to_string().contains("score_v2"));
}

#[test]
fn the_version_is_told() {
    let p = Place::new("version");
    let v = p.ask("--version");
    assert_eq!((v["version"].as_str(), v["engine_version"].as_str()), (Some(env!("CARGO_PKG_VERSION")), Some(em_engine::config::ENGINE_VERSION)));
    let out = p.em("--version");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(text.lines().count() == 1 && text.contains(em_engine::config::ENGINE_VERSION), "{text}");
}

#[test]
fn a_copied_run_is_not_resumed_into_another_folder() {
    let p = Place::new("resume");
    let run = folder(&p.ask("run small.yaml --seeds 2 --stop-at 4"));
    let copy = |to: &str| assert!(Command::new("cp").args(["-r", &run, to]).current_dir(&p.0).status().unwrap().success());
    copy("runs/copy");
    let name = run.rsplit('/').next().unwrap().to_string();
    let said = p.refused("resume runs/copy");
    assert!(said.contains(&name), "the message must name the folder: {said}");
    let at = |dir: &str| p.ask(&format!("status {dir}"))["seeds"][0]["generation"].as_u64().unwrap();
    assert_eq!((at("runs/copy"), at(&run)), (4, 4), "nothing may be written");
    // Under its own name a copy carries on, and the first run stays.
    std::fs::create_dir(p.path("elsewhere")).unwrap();
    copy("elsewhere");
    assert_eq!(p.ask(&format!("resume elsewhere/{name}/"))["seeds_complete"], 2);
    assert_eq!((at(&format!("elsewhere/{name}")), at(&run)), (6, 4));
    // So does a run named by the folder one is in.
    let out = Command::new(env!("CARGO_BIN_EXE_em")).args(["resume", ".", "--json", "--quiet"]).current_dir(p.path(&run)).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    assert_eq!(at(&run), 6);
}

#[test]
fn the_learning_probe_reads_the_checkpoint_it_is_asked_for() {
    let p = Place::new("checkpoint");
    let run = folder(&p.ask("run small.yaml --seed 0"));
    // The run probed all 32 creatures in every generation, so a reading of
    // the same population is the number in its log.
    let logged = p.ask(&format!("series {run} --col learning_index_mean"))["seeds"]["0"].as_array().unwrap().clone();
    for gen in [0, 2, 4] {
        let v = p.ask(&format!("probe score {run} --checkpoint {gen}"));
        assert_eq!(v["generation"], gen);
        assert!((v["score"]["index_mean"].as_f64().unwrap() - logged[gen].as_f64().unwrap()).abs() < 1e-9, "generation {gen}: {} and {}", v["score"]["index_mean"], logged[gen]);
    }
    assert_eq!(p.ask(&format!("probe score {run}"))["generation"], 6, "the latest without the option");
    p.refused(&format!("probe score {run} --checkpoint 3"));

    // The same with the run's predators in the arena.
    let small = std::fs::read_to_string(p.path("small.yaml")).unwrap();
    std::fs::write(p.path("hunted.yaml"), small.replace("name: small", "name: hunted") + "body: { social_vision: true }\npredators: { count: 2, evolved: true }\n").unwrap();
    let run = folder(&p.ask("run hunted.yaml --seed 0"));
    assert_eq!(p.ask(&format!("probe score {run} --predators --checkpoint 2"))["generation"], 2);
    assert_eq!(p.ask(&format!("probe score {run} --predators"))["generation"], 6);
    assert!(p.refused(&format!("probe score {run} --predators --checkpoint 0")).contains("started from"));
}
