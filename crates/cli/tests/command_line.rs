//! What `em` says when it is asked for something it cannot do, and that it
//! then does nothing. Every test runs the program as a person would.

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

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

#[test]
fn a_seed_with_a_damaged_log_is_named() {
    let p = Place::new("damaged");
    std::fs::write(p.path("pair.sweep.yaml"), "name: pair\nbase: small.yaml\nseeds: 2\naxes:\n  world.fixity: [1.0, 0.5]\n").unwrap();
    p.ask("sweep pair.sweep.yaml");
    let cell = p.ask("sweep pair.sweep.yaml --dry-run")["sweep"]["cells"][1]["run_dir"].as_str().unwrap().to_string();
    let commands = |ask: &dyn Fn(&str)| {
        ask(&format!("report {cell}"));
        ask("report runs/pair.sweep.json");
        ask(&format!("learners {cell}"));
        ask("learners runs/pair.sweep.json");
        ask("learners runs/pair.sweep.json --score 2 --at 2,4");
    };
    commands(&|c| assert!(p.ask(c).get("seeds_unreadable").is_none(), "em {c}: every log can be read"));
    let log = p.path(&cell).join("seed-001/generations.parquet");
    let whole = std::fs::read(&log).unwrap();
    std::fs::write(&log, &whole[..500]).unwrap();
    commands(&|c| {
        let v = p.ask(c);
        let bad = v["seeds_unreadable"].as_array().unwrap_or_else(|| panic!("em {c} says nothing of the damaged log"));
        assert!(bad.len() == 1 && bad[0]["seed"] == 1 && bad[0]["error"].as_str().unwrap().contains("generations.parquet"), "em {c}: {bad:?}");
        assert_eq!(bad[0]["cell"].as_u64(), c.contains(".json").then_some(1), "em {c}");
        let text = String::from_utf8_lossy(&p.em(c).stdout).to_string();
        assert!(text.contains("The log of seed 1"), "em {c}: {text}");
    });
    // A seed that has not come as far as a log is no fault.
    std::fs::remove_file(&log).unwrap();
    commands(&|c| assert!(p.ask(c).get("seeds_unreadable").is_none(), "em {c}: a log that is not there yet"));
}

/// Damage of any kind gives a reply that is JSON and names the seed. Some of
/// it makes the Parquet reader panic, which used to end the program.
#[test]
fn damage_anywhere_in_a_log_is_said() {
    let p = Place::new("damage");
    let run = folder(&p.ask("run small.yaml --seeds 2"));
    let log = p.path(&run).join("seed-001/generations.parquet");
    let whole = std::fs::read(&log).unwrap();
    let mut named = 0;
    for at in 300..560 {
        let mut bad = whole.clone();
        bad[at] = 255;
        std::fs::write(&log, &bad).unwrap();
        let c = if at % 2 == 0 { "report" } else { "series" };
        let out = p.em(&format!("{c} {run} --json --quiet"));
        let v: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("em {c}, damaged at {at}: {e}. {:?}", out.status));
        assert!(out.status.success(), "em {c}, damaged at {at}: {v}");
        named += v.get("seeds_unreadable").is_some() as usize;
    }
    // The file has no checksums, so damage that only changes a number passes.
    assert!(named > 60, "{named} of 260");
}

#[test]
fn a_finished_seed_with_a_damaged_log_is_not_called_complete() {
    let p = Place::new("finished");
    let run = folder(&p.ask("run small.yaml --seeds 2"));
    let log = p.path(&run).join("seed-001/generations.parquet");
    let whole = std::fs::read(&log).unwrap();
    std::fs::write(&log, &whole[..400]).unwrap();
    let damaged = std::fs::read(&log).unwrap();
    for c in ["run small.yaml --seeds 2".to_string(), format!("resume {run}")] {
        let v = p.ask(&c);
        assert_eq!((v["complete"].as_bool(), v["seeds_complete"].as_u64(), v["seeds_unreadable"][0]["seed"].as_u64()), (Some(false), Some(1), Some(1)), "em {c}: {v}");
        let text = String::from_utf8_lossy(&p.em(&c).stdout).to_string();
        assert!(text.contains("1 of 2 seeds complete") && text.contains("The log of seed 1") && text.contains("not lived again"), "{text}");
    }
    assert_eq!(std::fs::read(&log).unwrap(), damaged, "nothing may be written");
    // The series of the other seed is there, and this one is named.
    let v = p.ask(&format!("series {run} --col foraging"));
    assert!(v["seeds"].get("0").is_some() && v["seeds"].get("1").is_none() && v["seeds_unreadable"][0]["seed"] == 1, "{v}");
    std::fs::write(p.path(&run).join("seed-000/generations.parquet"), "no").unwrap();
    assert!(p.refused(&format!("series {run} --col foraging")).contains("no log of this run can be read"));
    // Of a sweep too.
    std::fs::write(p.path("pair.sweep.yaml"), "name: pair\nbase: small.yaml\nseeds: 2\naxes:\n  world.fixity: [1.0, 0.5]\n").unwrap();
    let v = p.ask("sweep pair.sweep.yaml");
    assert_eq!((v["complete"].as_bool(), v["runs_complete"].as_u64()), (Some(true), Some(4)));
    std::fs::write(p.path(v["sweep"]["cells"][1]["run_dir"].as_str().unwrap()).join("seed-000/generations.parquet"), "no").unwrap();
    let v = p.ask("sweep pair.sweep.yaml");
    assert_eq!((v["complete"].as_bool(), v["runs_complete"].as_u64(), v["seeds_unreadable"][0]["cell"].as_u64(), v["seeds_unreadable"][0]["seed"].as_u64()), (Some(false), Some(3), Some(1), Some(0)));
}

#[test]
fn a_job_starts_where_there_is_no_systemd_session() {
    use std::io::{BufRead, BufReader, Write};
    let p = Place::new("no-session");
    // The server, with no session bus to reach.
    let mut server = Command::new(env!("CARGO_BIN_EXE_em")).arg("mcp").current_dir(&p.0).env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent/bus").env("XDG_RUNTIME_DIR", "/nonexistent").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut to = server.stdin.take().unwrap();
    let mut from = BufReader::new(server.stdout.take().unwrap()).lines();
    let mut call = |tool: &str, arguments: Value| -> Result<Value, String> {
        writeln!(to, "{}", serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": tool, "arguments": arguments } })).unwrap();
        // Every line is a reply. A job that wrote here would break the next.
        let v: Value = serde_json::from_str(&from.next().unwrap().unwrap()).unwrap();
        let text = v["result"]["content"][0]["text"].as_str().unwrap().to_string();
        if v["result"]["isError"] == true { Err(text) } else { Ok(serde_json::from_str(&text).unwrap()) }
    };
    let v = call("start_run", serde_json::json!({ "config": "small.yaml", "seeds": 1 })).unwrap();
    assert!(v["started"] == true && v["process"].as_u64().is_some() && v["note"].as_str().unwrap().contains("no systemd user session"), "{v}");
    let done = (0..200).any(|_| {
        std::thread::sleep(std::time::Duration::from_millis(100));
        call("run_status", serde_json::json!({ "run_dir": v["run_dir"] })).is_ok_and(|s| s["seeds_complete"] == 1)
    });
    assert!(done, "the job did not run to its end");
    // A copied run is refused at once, not by a job nobody hears from.
    assert!(Command::new("cp").args(["-r", v["run_dir"].as_str().unwrap(), "runs/copy"]).current_dir(&p.0).status().unwrap().success());
    assert!(call("resume_run", serde_json::json!({ "run_dir": "runs/copy" })).unwrap_err().contains("belongs in a folder named"));
    // A second job on the same run folder is refused while the first works.
    let small = std::fs::read_to_string(p.path("small.yaml")).unwrap();
    std::fs::write(p.path("long.yaml"), small.replace("name: small", "name: long").replace("generations: 6", "generations: 1000000")).unwrap();
    let first = call("start_run", serde_json::json!({ "config": "long.yaml", "seeds": 1 })).unwrap()["process"].to_string();
    let second = call("start_run", serde_json::json!({ "config": "long.yaml", "seeds": 1 }));
    let stopped = Command::new("kill").arg(&first).status().unwrap();
    assert!(second.unwrap_err().contains("at work already") && stopped.success());
    drop(to);
    server.wait().unwrap();
}
