//! `em mcp`: a Model Context Protocol server on stdin and stdout, so an AI
//! agent can use the engine as a set of tools. Each tool runs the same
//! command a person would type and returns its JSON.

use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

fn tool(name: &str, about: &str, props: Value, required: &[&str]) -> Value {
    json!({ "name": name, "description": about, "inputSchema": { "type": "object", "properties": props, "required": required } })
}

fn tools() -> Value {
    let s = |d: &str| json!({ "type": "string", "description": d });
    let n = |d: &str| json!({ "type": "integer", "description": d });
    json!([
        tool("list_runs", "List every run folder under runs/ with its progress.", json!({}), &[]),
        tool("list_configs", "List the config and sweep files under configs/.", json!({}), &[]),
        tool("check_config", "Parse and validate a config file. Returns its frozen form and hash.", json!({ "config": s("path to a config YAML") }), &["config"]),
        tool("start_run", "Start a run in the background. Returns at once with the run folder and the job name. Poll with run_status.", json!({ "config": s("path to a config YAML"), "seeds": n("how many seeds (default: the config's)"), "backend": s("cpu or gpu (default: the config's)") }), &["config"]),
        tool("plan_sweep", "Expand a sweep file into its cells without running anything.", json!({ "sweep": s("path to a sweep YAML") }), &["sweep"]),
        tool("start_sweep", "Start every cell and seed of a sweep in the background.", json!({ "sweep": s("path to a sweep YAML"), "seeds": n("seeds per cell (default: the sweep's)"), "backend": s("cpu or gpu") }), &["sweep"]),
        tool("stop_job", "Stop a background job started by start_run or start_sweep. It can be resumed from its last checkpoint.", json!({ "job": s("the job name returned when it was started") }), &["job"]),
        tool("resume_run", "Carry on an unfinished run in the background.", json!({ "run_dir": s("the run folder") }), &["run_dir"]),
        tool("run_status", "Progress of each seed of a run.", json!({ "run_dir": s("the run folder") }), &["run_dir"]),
        tool("report", "Summary read back from the saved logs. Give a run folder, or a runs/NAME.sweep.json file for one row per cell.", json!({ "path": s("run folder or sweep manifest") }), &["path"]),
        tool("label_run", "Give a run a display name, a note, or pin it. The run folder is never renamed.", json!({ "run_dir": s("the run folder"), "name": s("display name"), "note": s("free text"), "pinned": json!({ "type": "boolean" }) }), &["run_dir"]),
        tool("trash_run", "Move a run to runs/.trash, or every cell of a sweep when given its runs/NAME.sweep.json. Nothing is deleted. Undo with restore_run.", json!({ "run_dir": s("the run folder, or runs/NAME.sweep.json for a whole sweep") }), &["run_dir"]),
        tool("list_trash", "Runs in the trash.", json!({}), &[]),
        tool("restore_run", "Put a trashed run back, or every trashed cell of a sweep.", json!({ "name": s("folder name as shown by list_trash, or runs/NAME.sweep.json for a whole sweep") }), &["name"]),
        tool("learners", "Count learners in a run, or in every cell of a sweep, from the learning index the run logged. Optionally add the home test and probe scores of each final population (minutes for a big sweep). The home test gives two verdicts on choosing by cue. The stricter one leads (approach share above 0.6, which at most 1 in 40 reflex populations passes) and the old one (above 0.5) is beside it. Each cell's home counts have a headline block by the lead verdict.", json!({ "predators": json!({ "type": "boolean", "description": "keep the run's predators in the test lives and the probe arena, as they were at the checkpoint. Off by default" }), "verdict": s("strict or old. Which verdict on choosing by cue to lead with. The stricter one (a share of approaches above 0.6) is the default and the headline. old (above 0.5) is the verdict earlier versions led with. Both are in every reply"), "path": s("a run folder or a sweep manifest runs/NAME.sweep.json"), "home": json!({ "type": "boolean", "description": "also run the home test on every final population" }), "score": s("probe versions to score every final population with, for example \"2\" or \"1,2\""), "threshold": json!({ "type": "number", "description": "index above which a population counts as a learner (default 0.1)" }), "at": s("checkpoints to test instead of the latest, for example \"100,500,1000\" or \"all\". Needs home or score. Reports each cell generation by generation and how each seed's verdict moves"), "cue_reliability": json!({ "type": "number", "description": "with home: give each home life cues that only this share of food obeys" }), "switch": json!({ "type": "boolean", "description": "with home: add lives where the good food changes after the early part, and a verdict for each run's own world" }) }), &["path"]),
        tool("probe_home", "Give the latest population of a run (or the one at an earlier checkpoint) one more life in its own world, for each food type, intact and with plasticity off. Reports bites, approaches by cue and the gain from plasticity, leading with the stricter verdict on choosing by cue, set by a reflex control, with the old one beside it.", json!({ "predators": json!({ "type": "boolean", "description": "keep the run's predators in the test lives and the probe arena, as they were at the checkpoint. Off by default" }), "verdict": s("strict or old. Which verdict on choosing by cue to lead with. The stricter one (a share of approaches above 0.6) is the default and the headline. old (above 0.5) is the verdict earlier versions led with. Both are in every reply"), "run_dir": s("the run folder"), "seed": n("which seed (default: the first)"), "checkpoint": n("generation of the checkpoint to use (default: the latest)"), "cue_reliability": json!({ "type": "number", "description": "give a life where only this share of food pays what its cue says" }), "switch": json!({ "type": "boolean", "description": "add lives where the good food changes after the early part, and a verdict for the run's own world" }) }), &["run_dir"]),
        tool("selfcheck", "Run a fixed set of small runs that cover every brain, both modes, predators, every probe and every option, and hash every file they write. With `against`, compare with a saved reference such as results/determinism/golden.json and report any file that differs. With `as_sim` set to sim-2 and `against` results/determinism/golden-sim-2.json, check that this build still writes the bytes of that older simulation number.", json!({ "against": s("a reference made by an earlier selfcheck"), "as_sim": s("an older simulation number to write as, such as sim-2") }), &[]),
        tool("figures", "Draw every figure and table listed in a figures YAML file from the saved logs: an SVG for each, with a CSV of exactly the numbers drawn. Kinds are grid (a sweep over its axes), curves (a run, or one panel per cell of a sweep) and table.", json!({ "verdict": s("strict or old. Which verdict on choosing by cue to lead with. The stricter one (a share of approaches above 0.6) is the default and the headline. old (above 0.5) is the verdict earlier versions led with. Both are in every reply"), "spec": s("path to the figures YAML file") }), &["spec"]),
        tool("record", "Live one generation of a run again from a checkpoint and write what every creature sensed, did and held in its brain, tick by tick, as NumPy .npy arrays with a layout.json. Predators with brains are written too (pred_obs, pred_act, pred_units, pred_state0, pred_genomes), and where they live in the world their energy, identity and births. Returns the layout and where the files are. About 100 MB for 256 creatures and 1,600 ticks.", json!({ "run_dir": s("the run folder"), "seed": n("which seed (default: the first)"), "checkpoint": n("generation to live, which must have a checkpoint (default: the latest)"), "lesion": s("none, plasticity, or the name of a group of units to silence"), "weights_every": n("ticks between snapshots of the weights that change in life (default 100)"), "out": s("folder to write to (default: inside the run, seed-NNN/recordings/gen-GGGGGG)") }), &["run_dir"]),
        tool("openness", "Open-endedness measures of a run, or of the chosen seeds of every cell of a sweep (give runs/NAME.sweep.json and seeds), read back from what it saved: lineages that last a window of steps and how evenly they share the future, how far back the common ancestor of each population is, change and novelty between checkpoints, and the share of the brain in use. The lineage comes from lineage.parquet, or from lineage.compact where the run's config set log.compact_lineage, or from lineage.relived where the relive tool stored one, and an ecological run that is not finished is read as it stood at its latest checkpoint. Where predators live in the world (predators.living) each seed also has the same lineage measures for the predators, under 'predators'. The reply defines every measure under 'definitions'.", json!({ "run_dir": s("the run folder"), "seed": n("which seed (default: every seed)"), "window": n("steps a lineage must last to count (default: a tenth of the run)"), "seeds": s("several seeds, as N for seeds 0 to N-1 or A..B for A to B-1"), "relive": json!({ "type": "boolean", "description": "live a seed again to rebuild a lineage the run did not keep. Takes about as long as the seed took to run" }), "out": s("also write the reply to this file") }), &["run_dir"]),
        tool("relive", "Live the seeds of a run, or of every cell of a sweep, again once and store who descends from whom as lineage.relived in each seed's folder, so that openness reads it from then on with no reliving. For runs that kept no lineage. Each second life is held to every saved checkpoint. Nothing the run wrote is changed, and seeds that already have a lineage are passed over. It takes about as long as the seeds took to run, so it starts in the background and returns a job name. The reply is written to `out` when it ends.", json!({ "path": s("a run folder or a sweep manifest runs/NAME.sweep.json"), "seeds": s("which seeds, as N for seeds 0 to N-1 or A..B for A to B-1 (default: every seed)"), "threads": n("threads to use (default: all)"), "out": s("where to write the reply when the job ends (default: runs/NAME.relive.json)") }), &["path"]),
        tool("converge", "The seeds of a cell as replays of one world. Measures every final population three ways (what it does in the home test, which parts of its brain it needs, how it is wired at birth as products of weights along each path from senses to actions) and compares the populations of each cell: signature tables, wiring distances that do not depend on the order of hidden units, a convergence index against generation 0, and distances between cells. Minutes for a big sweep. The reply defines every measure under 'definitions'.", json!({ "predators": json!({ "type": "boolean", "description": "keep the run's predators in the test lives and the probe arena, as they were at the checkpoint. Off by default" }), "verdict": s("strict or old. Which verdict on choosing by cue to lead with. The stricter one (a share of approaches above 0.6) is the default and the headline. old (above 0.5) is the verdict earlier versions led with. Both are in every reply"), "path": s("a run folder or a sweep manifest runs/NAME.sweep.json"), "checkpoint": n("generation of the checkpoint to measure (default: the latest)"), "only": s("keep only cells with these settings, for example \"world.fixity=0.75|0.5;brain.architecture=insect\""), "from": s("compare the populations of a reply saved earlier with out, instead of measuring"), "against": s("another saved reply, such as one measured at an earlier checkpoint: each population is laid beside the same seed in it"), "summary": json!({ "type": "boolean", "description": "leave the wiring maps of each population out of the reply, which makes it small" }), "out": s("also write the reply to this file") }), &[]),
        tool("niches", "In which worlds each living creature of a checkpoint can make a living. Gives every creature test lives with each food type good and no births, and reports the share that live on one cue only, on several or on none, and how many such ways are present. For an ecological run with food regions (world.regions) it also sorts the creatures by the region they were in, and gives the share of specialists found where their cue pays. For a run with a heritable diet (genome.diet) a test world grows one food type only, and the reply adds the spread of diets over the creatures, type by type where the diet is over three or four food types.", json!({ "run_dir": s("the run folder"), "seed": n("which seed (default: every seed)"), "checkpoint": n("generation of the checkpoint to test (default: the latest)"), "lives": n("test lives in each world (default 4)"), "lines": n("for an ecological run with a lineage: trace every creature to its ancestor this many epochs back and set the lines of descent beside the kinds"), "out": s("also write the reply to this file") }), &["run_dir"]),
        tool("probe_lesion", "Switch off each part of the brain in turn and run the learning probe again, on the latest checkpoint of a run.", json!({ "run_dir": s("the run folder"), "seed": n("which seed (default: the first)"), "probe_version": n("1 for learning-v1 (food delivered), 2 for learning-v2 (the creature bites for itself). Default 2") }), &["run_dir"]),
        tool("probe_calibrate", "Check the learning probe and every probe of the battery against agents whose scores are known. A hand-coded agent must pass, random agents must score at chance and reflex brains must score exactly zero.", json!({ "varied_age": n("start every trial of every battery probe at an age drawn afresh between 0, a newborn, and this many ticks. Not with lived"), "lived": json!({ "type": "boolean", "description": "start each trial of memory, reversal, detour, homing, detour2 and homing2 from a brain that has lived a short life, not from a newborn. Off by default. The side probe always has this start and the learning probes never do" }), "config": s("path to a config YAML"), "probe_version": n("1 for learning-v1 (food delivered), 2 for learning-v2 (the creature bites for itself). Default: the config's own, which is 2 when a config leaves it out") }), &["config"]),
        tool("probe_train", "Train a brain directly on a probe with the evolutionary optimiser, or on several probes at once. The fitness is each creature's score on that probe, the learning probe unless another is named. With a list of probes every creature is probed on each and selected on one number made of its scores.", json!({ "varied_age": n("start every trial of every battery probe at an age drawn afresh between 0, a newborn, and this many ticks. Not with lived"), "lived": json!({ "type": "boolean", "description": "start each trial of memory, reversal, detour, homing, detour2 and homing2 from a brain that has lived a short life, not from a newborn. Off by default. The side probe always has this start and the learning probes never do" }), "config": s("path to a config YAML"), "probe": s("learning (the default), memory, reversal, detour, homing, detour2 (detour-v2), homing2 (homing-v2) or side (side-v1, where the food was). A probe of the battery can be given a start of its own in a list, as in memory,memory@lived,detour2@varied. Or a list of two or more with commas between, as in learning,memory,reversal, to train on all of them at once"), "combine": s("with a list of probes: min (the default, a creature is selected on the smallest of its scores), mean (on their mean) or rank (on the smallest of its ranks in the generation, which no scale of a probe enters)"), "fitness": s("with probe reversal: learned-then-reversed (the default, the smaller of the reversal index and the score before the swap) or index (the index alone, the older rule)"), "arch": s("reflex, recurrent, plastic, insect, grow or grow-plastic, or a brain a program of your own registered"), "generations": n("default 200"), "seed": n("which seed (default 0)"), "save": s("a file to keep the trained population in, best first, to seed runs with through genome.init_from"), "probe_version": n("1 for learning-v1 (food delivered), 2 for learning-v2 (the creature bites for itself). Default: the config's own, which is 2 when a config leaves it out") }), &["config"]),
        tool("probe_score", "Run the learning probe on a checkpoint of a run, the latest if none is named. With probe, run probes of the battery on every creature of a checkpoint, whether or not the run listed them.", json!({ "plasticity_off": s("with probe, a lesion reading: life (learning rates zero in the life before the trials and as born in them) or trials (zero in the trials only). A brain with no learning rates scores the same with it"), "varied_age": n("start every trial of every battery probe at an age drawn afresh between 0, a newborn, and this many ticks. Not with lived"), "age": n("with probe: start every trial from a brain exactly this many ticks old. Not with lived or varied_age"), "genomes": s("with probe and a config file as run_dir: a population kept by probe_train with save, to score in place of a run's checkpoint"), "lived": json!({ "type": "boolean", "description": "start each trial of memory, reversal, detour, homing, detour2 and homing2 from a brain that has lived a short life, not from a newborn. Off by default. The side probe always has this start and the learning probes never do" }), "probe": s("a list of battery probes with commas between, from memory, reversal, detour, homing, detour2, homing2 and side. Runs them in place of the learning probe"), "checkpoint": n("which checkpoint, by generation (default: the latest). 0 is the population the run started from"), "predators": json!({ "type": "boolean", "description": "keep the run's predators in the test lives and the probe arena, as they were at the checkpoint. Off by default" }), "run_dir": s("the run folder"), "seed": n("which seed (default: the first)"), "probe_version": n("1 for learning-v1 (food delivered), 2 for learning-v2 (the creature bites for itself). Default 2") }), &["run_dir"]),
        tool("bench", "Measure creature-steps per second.", json!({ "worlds": s("comma list, default 1,64"), "ticks": n("ticks per world"), "arch": s("brain, or 'all'"), "backend": s("cpu or gpu") }), &[]),
        tool("gpu", "Which graphics card the gpu backend would use.", json!({}), &[]),
        tool("screenshot", "Draw a screen of the app to a PNG with no window, and return the path. Read the PNG to see it.", json!({
            "out": s("where to write the PNG"),
            "replay": s("a replay file (.emr) to open in the instrument"),
            "run_dir": s("a run folder to open"),
            "screen": s("runs, run, instrument, lineage or launch"),
            "sweep": s("a sweep to open on its grid, by name, e.g. demo"),
            "runs": s("a folder of runs to look in instead of runs/, e.g. /tmp/other-runs"),
            "converge": s("an em converge reply to read for the sweep grid's Alike measures (keys 5, 6 and 7), instead of runs/NAME.converge.json"),
            "live": s("a config to watch live in the instrument from generation 0, e.g. to see food regions or diets"),
            "keys": s("keys to press first, e.g. 'c' or 'down enter'"),
            "click": s("points to click first, as 'X,Y X,Y'"),
            "seed": n("seed to highlight"),
            "commands": s("instrument commands separated by semicolons, e.g. 'goto 150; select best; view follow'"),
            "theme": s("light or dark"),
        }), &["out"]),
    ])
}

fn root() -> PathBuf {
    std::env::current_dir().unwrap_or_default()
}

/// Run this same program with the given arguments and return its JSON.
fn em(args: &[String]) -> Result<Value, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let out = Command::new(exe).args(args).args(["--json", "--quiet"]).output().map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let v: Value = serde_json::from_str(text.trim()).map_err(|_| format!("unexpected output: {}{}", text, String::from_utf8_lossy(&out.stderr)))?;
    match v.get("error").and_then(Value::as_str) {
        Some(e) => Err(e.to_string()),
        None => Ok(v),
    }
}

/// Start a command that outlives this one, as a unit of the user's systemd
/// where there is one. Without systemd, or with no user session for it to
/// reach (a container, a bare ssh login), it is started as an ordinary
/// process, and its number is returned.
fn background(job: &str, args: &[String]) -> Result<Option<u32>, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let _ = Command::new("systemctl").args(["--user", "reset-failed", job]).output();
    let run = Command::new("systemd-run").args(["--user", "--collect", "-q", "--unit", job, "-p", "MemoryMax=8G", "-p", "MemorySwapMax=1G"]).arg(format!("--working-directory={}", root().display())).arg("--").arg(&exe).args(args).output();
    if let Ok(o) = run {
        if o.status.success() {
            return Ok(None);
        }
        let why = String::from_utf8_lossy(&o.stderr).trim().to_string();
        // Any other refusal stands, such as a unit of this name at work.
        if !no_user_session(&why) {
            return Err(why);
        }
    }
    // systemd refuses a second unit of the same name. The same is done here,
    // because two programs must not write one run folder.
    static AT_WORK: Mutex<Vec<(String, Child)>> = Mutex::new(Vec::new());
    let mut jobs = AT_WORK.lock().unwrap();
    jobs.retain_mut(|j| matches!(j.1.try_wait(), Ok(None)));
    if let Some((_, child)) = jobs.iter().find(|j| j.0 == job) {
        return Err(format!("{job} is at work already, as process {}", child.id()));
    }
    // The replies of this server go to stdout, so the job must not write there.
    let child = Command::new(&exe).args(args).current_dir(root()).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().map_err(|e| e.to_string())?;
    let id = child.id();
    jobs.push((job.to_string(), child));
    Ok(Some(id))
}

/// Whether `systemd-run --user` failed because it has no session to talk to.
fn no_user_session(stderr: &str) -> bool {
    stderr.contains("bus") && (stderr.contains("Failed to connect") || stderr.contains("Failed to create bus connection"))
}

/// The reply of a tool that started a job.
fn started(job: &str, process: Option<u32>, more: Value) -> Value {
    let mut v = json!({ "started": true, "job": job });
    if let Some(id) = process {
        v["process"] = json!(id);
        v["note"] = json!(format!("There is no systemd user session here, so the job runs as the ordinary process {id}. stop_job cannot stop it. To stop it, end that process."));
    }
    for (k, x) in more.as_object().into_iter().flatten() {
        v[k] = x.clone();
    }
    v
}

fn job_name(what: &str) -> String {
    let clean: String = what.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '-' }).collect();
    format!("em-run-{clean}")
}

fn call(name: &str, a: &Value) -> Result<Value, String> {
    let text = |k: &str| a.get(k).and_then(Value::as_str).map(String::from);
    let need = |k: &str| text(k).ok_or(format!("missing '{k}'"));
    let num = |k: &str| a.get(k).and_then(Value::as_i64);
    let mut extra = Vec::new();
    for (key, flag) in [("seeds", "--seeds"), ("generations", "--generations"), ("ticks", "--ticks"), ("seed", "--seed"), ("probe_version", "--probe-version"), ("checkpoint", "--checkpoint"), ("varied_age", "--varied-age"), ("age", "--age")] {
        if let Some(v) = num(key) {
            extra.extend([flag.to_string(), v.to_string()]);
        }
    }
    for (key, flag) in [("backend", "--backend"), ("arch", "--arch"), ("worlds", "--worlds"), ("verdict", "--verdict"), ("probe", "--probe"), ("fitness", "--fitness"), ("combine", "--combine"), ("save", "--save"), ("genomes", "--genomes"), ("plasticity_off", "--plasticity-off")] {
        if let Some(v) = text(key) {
            extra.extend([flag.to_string(), v]);
        }
    }
    if let Some(v) = a.get("cue_reliability").and_then(Value::as_f64) {
        extra.extend(["--cue-reliability".to_string(), v.to_string()]);
    }
    if a.get("switch").and_then(Value::as_bool) == Some(true) {
        extra.push("--switch".to_string());
    }
    if a.get("predators").and_then(Value::as_bool) == Some(true) {
        extra.push("--predators".to_string());
    }
    if a.get("lived").and_then(Value::as_bool) == Some(true) {
        extra.push("--lived".to_string());
    }
    let with = |head: &[&str]| -> Vec<String> { head.iter().map(|s| s.to_string()).chain(extra.iter().cloned()).collect() };
    match name {
        "list_runs" => {
            let mut runs = Vec::new();
            if let Ok(dir) = std::fs::read_dir(root().join("runs")) {
                for e in dir.flatten().filter(|e| e.path().join("manifest.json").is_file()) {
                    runs.push(em(&["status".into(), e.path().display().to_string()]).unwrap_or_else(|err| json!({ "run_dir": e.path().display().to_string(), "error": err })));
                }
            }
            Ok(json!({ "runs": runs }))
        }
        "list_configs" => {
            let mut names: Vec<String> = std::fs::read_dir(root().join("configs")).map(|d| d.flatten().map(|e| format!("configs/{}", e.file_name().to_string_lossy())).filter(|n| n.ends_with(".yaml")).collect()).unwrap_or_default();
            names.sort();
            Ok(json!({ "configs": names.iter().filter(|n| !n.ends_with(".sweep.yaml")).collect::<Vec<_>>(), "sweeps": names.iter().filter(|n| n.ends_with(".sweep.yaml")).collect::<Vec<_>>() }))
        }
        "check_config" => em(&["config".into(), need("config")?]),
        "start_run" => {
            let config = need("config")?;
            let mut cfg = em_engine::Config::load_new(Path::new(&config))?;
            if let Some(b) = text("backend") {
                cfg.brain.backend = b;
                cfg.validate()?;
            }
            let dir = em_engine::runner::run_dir(&root().join("runs"), &cfg);
            let job = job_name(&dir.file_name().unwrap_or_default().to_string_lossy());
            let mut args = with(&["run", &config]);
            args.push("--quiet".into());
            let process = background(&job, &args)?;
            Ok(started(&job, process, json!({ "run_dir": dir.display().to_string(), "next": "poll run_status with this run_dir. Use report when it is complete" })))
        }
        "relive" => {
            let path = need("path")?;
            let name = Path::new(&path).file_name().unwrap_or_default().to_string_lossy().replace(".sweep.json", "");
            let out = text("out").unwrap_or(format!("runs/{name}.relive.json"));
            let job = job_name(&format!("relive-{name}"));
            let mut args = vec!["relive".to_string(), path, "--quiet".into(), "--out".into(), out.clone()];
            if let Some(v) = text("seeds") {
                args.extend(["--seeds".to_string(), v]);
            }
            if let Some(v) = num("threads") {
                args.extend(["--threads".to_string(), v.to_string()]);
            }
            let process = background(&job, &args)?;
            Ok(started(&job, process, json!({ "out": out, "next": "the job ends when every seed has been lived again. Read the reply from the out file, then call openness" })))
        }
        "plan_sweep" => em(&["sweep".into(), need("sweep")?, "--dry-run".into()]),
        "start_sweep" => {
            let sweep = need("sweep")?;
            let plan = em(&["sweep".into(), sweep.clone(), "--dry-run".into()])?;
            let name = plan["sweep"]["name"].as_str().unwrap_or("sweep").to_string();
            let job = job_name(&format!("sweep-{name}"));
            let mut args = with(&["sweep", &sweep]);
            args.push("--quiet".into());
            let process = background(&job, &args)?;
            Ok(started(&job, process, json!({ "manifest": format!("runs/{name}.sweep.json"), "cells": plan["sweep"]["cells"].as_array().map_or(0, Vec::len), "next": "poll report with the manifest path" })))
        }
        "stop_job" => {
            let job = need("job")?;
            let o = Command::new("systemctl").args(["--user", "stop", &job]).output().map_err(|e| e.to_string())?;
            if o.status.success() { Ok(json!({ "stopped": job })) } else { Err(String::from_utf8_lossy(&o.stderr).trim().to_string()) }
        }
        "resume_run" => {
            let dir = need("run_dir")?;
            // Said here, because a job that is refused later says it to nobody.
            em_engine::runner::resumable(Path::new(&dir))?;
            let job = job_name(&Path::new(&dir).file_name().unwrap_or_default().to_string_lossy());
            let process = background(&job, &["resume".into(), dir.clone(), "--quiet".into()])?;
            Ok(started(&job, process, json!({ "run_dir": dir })))
        }
        "run_status" => em(&["status".into(), need("run_dir")?]),
        "report" => em(&["report".into(), need("path")?]),
        "label_run" => {
            let mut args = vec!["label".to_string(), need("run_dir")?];
            for (key, flag) in [("name", "--name"), ("note", "--note")] {
                if let Some(v) = text(key) {
                    args.extend([flag.to_string(), v]);
                }
            }
            if let Some(p) = a.get("pinned").and_then(Value::as_bool) {
                args.extend(["--pin".to_string(), p.to_string()]);
            }
            em(&args)
        }
        "trash_run" => em(&["trash".into(), need("run_dir")?]),
        "list_trash" => em(&["trash".into(), "--list".into()]),
        "restore_run" => em(&["restore".into(), need("name")?]),
        "probe_lesion" => em(&with(&["probe", "lesion", &need("run_dir")?])),
        "selfcheck" => {
            let mut args = vec!["selfcheck".to_string()];
            if let Some(v) = text("against") {
                args.extend(["--against".to_string(), v]);
            }
            if let Some(v) = text("as_sim") {
                args.extend(["--as".to_string(), v]);
            }
            em(&args)
        }
        "figures" => {
            let mut args = vec!["figures".to_string(), need("spec")?];
            if let Some(v) = text("verdict") {
                args.extend(["--verdict".to_string(), v]);
            }
            em(&args)
        }
        "record" => {
            let mut args = vec!["record".to_string(), need("run_dir")?];
            for (key, flag) in [("lesion", "--lesion"), ("out", "--out")] {
                if let Some(v) = text(key) {
                    args.extend([flag.to_string(), v]);
                }
            }
            for (key, flag) in [("seed", "--seed"), ("checkpoint", "--checkpoint"), ("weights_every", "--weights-every")] {
                if let Some(v) = num(key) {
                    args.extend([flag.to_string(), v.to_string()]);
                }
            }
            em(&args)
        }
        "probe_home" => em(&with(&["probe", "home", &need("run_dir")?])),
        "openness" => {
            let mut args = vec!["openness".to_string(), need("run_dir")?];
            for (key, flag) in [("seed", "--seed"), ("window", "--window")] {
                if let Some(v) = num(key) {
                    args.extend([flag.to_string(), v.to_string()]);
                }
            }
            if let Some(v) = text("seeds") {
                args.extend(["--seeds".to_string(), v]);
            }
            if a.get("relive").and_then(Value::as_bool) == Some(true) {
                args.push("--relive".into());
            }
            if let Some(v) = text("out") {
                args.extend(["--out".to_string(), v]);
            }
            em(&args)
        }
        "converge" => {
            let mut args = vec!["converge".to_string()];
            if let Some(v) = text("path") {
                args.push(v);
            }
            for (key, flag) in [("only", "--only"), ("from", "--from"), ("against", "--against"), ("out", "--out")] {
                if let Some(v) = text(key) {
                    args.extend([flag.to_string(), v]);
                }
            }
            if let Some(v) = num("checkpoint") {
                args.extend(["--checkpoint".to_string(), v.to_string()]);
            }
            if a.get("summary").and_then(Value::as_bool) == Some(true) {
                args.push("--summary".into());
            }
            if a.get("predators").and_then(Value::as_bool) == Some(true) {
                args.push("--predators".into());
            }
            if let Some(v) = text("verdict") {
                args.extend(["--verdict".to_string(), v]);
            }
            em(&args)
        }
        "niches" => {
            let mut args = vec!["niches".to_string(), need("run_dir")?];
            for (key, flag) in [("seed", "--seed"), ("checkpoint", "--checkpoint"), ("lives", "--lives"), ("lines", "--lines")] {
                if let Some(v) = num(key) {
                    args.extend([flag.to_string(), v.to_string()]);
                }
            }
            if let Some(v) = text("out") {
                args.extend(["--out".to_string(), v]);
            }
            em(&args)
        }
        "learners" => {
            let mut args = vec!["learners".to_string(), need("path")?, "--quiet".into()];
            if a.get("home").and_then(Value::as_bool) == Some(true) {
                args.push("--home".into());
            }
            if let Some(v) = text("score") {
                args.extend(["--score".to_string(), v]);
            }
            if let Some(v) = a.get("threshold").and_then(Value::as_f64) {
                args.extend(["--threshold".to_string(), v.to_string()]);
            }
            if let Some(v) = text("at") {
                args.extend(["--at".to_string(), v]);
            }
            if let Some(v) = a.get("cue_reliability").and_then(Value::as_f64) {
                args.extend(["--cue-reliability".to_string(), v.to_string()]);
            }
            if a.get("switch").and_then(Value::as_bool) == Some(true) {
                args.push("--switch".to_string());
            }
            if let Some(v) = text("verdict") {
                args.extend(["--verdict".to_string(), v]);
            }
            if a.get("predators").and_then(Value::as_bool) == Some(true) {
                args.push("--predators".to_string());
            }
            em(&args)
        }
        "probe_calibrate" => em(&with(&["probe", "calibrate", &need("config")?])),
        "probe_train" => em(&with(&["probe", "train", &need("config")?])),
        "probe_score" => em(&with(&["probe", "score", &need("run_dir")?])),
        "bench" => {
            if text("worlds").is_none() {
                extra.extend(["--worlds".to_string(), "1,64".to_string()]);
            }
            let args: Vec<String> = ["bench".to_string()].into_iter().chain(extra.iter().cloned()).collect();
            em(&args)
        }
        "gpu" => em(&["gpu".into()]),
        "screenshot" => {
            let out = need("out")?;
            let view = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("em-view"))).filter(|p| p.is_file()).ok_or("em-view is not built. Run: cargo build --release")?;
            let mut args: Vec<String> = Vec::new();
            if let Some(r) = text("replay") {
                args.push(r);
            }
            for (key, flag) in [("runs", "--runs"), ("converge", "--converge"), ("live", "--live"), ("run_dir", "--run"), ("sweep", "--sweep"), ("screen", "--screen"), ("commands", "--do"), ("theme", "--theme"), ("keys", "--keys"), ("click", "--click")] {
                if let Some(v) = text(key) {
                    args.extend([flag.to_string(), v]);
                }
            }
            if let Some(s) = num("seed") {
                args.extend(["--seed".to_string(), s.to_string()]);
            }
            args.extend(["--screenshot".to_string(), out.clone()]);
            let o = Command::new(view).args(&args).current_dir(root()).output().map_err(|e| e.to_string())?;
            if o.status.success() { Ok(json!({ "png": out, "log": String::from_utf8_lossy(&o.stderr).trim() })) } else { Err(String::from_utf8_lossy(&o.stderr).trim().to_string()) }
        }
        other => Err(format!("no tool '{other}'")),
    }
}

/// Serve until stdin closes. One JSON-RPC message per line.
pub fn serve() {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines().map_while(Result::ok) {
        let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
        let Some(id) = msg.get("id").cloned() else { continue };
        let reply = match msg["method"].as_str().unwrap_or("") {
            "initialize" => json!({
                "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or("2024-11-05"),
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "evolving-minds", "version": env!("CARGO_PKG_VERSION") },
                "instructions": "Tools for the Evolving Minds artificial life engine. Paths are relative to the project folder. Long work runs in the background: start it, then poll. AGENTS.md in the project says how the tools fit together.",
            }),
            "ping" => json!({}),
            "tools/list" => json!({ "tools": tools() }),
            "tools/call" => {
                let r = call(msg["params"]["name"].as_str().unwrap_or(""), &msg["params"]["arguments"]);
                let (text, bad) = match r {
                    Ok(v) => (serde_json::to_string_pretty(&v).unwrap_or_default(), false),
                    Err(e) => (e, true),
                };
                json!({ "content": [{ "type": "text", "text": text }], "isError": bad })
            }
            other => {
                let _ = writeln!(out, "{}", json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": format!("no method '{other}'") } }));
                let _ = out.flush();
                continue;
            }
        };
        let _ = writeln!(out, "{}", json!({ "jsonrpc": "2.0", "id": id, "result": reply }));
        let _ = out.flush();
    }
}
