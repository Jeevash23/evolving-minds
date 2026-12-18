//! `em selfcheck`: does this build, on this machine, give the same bytes
//! as the reference?
//!
//! A fixed set of small runs covers every brain, both modes, predators,
//! the compressed genome, the mutation that switches genes off and all
//! the probes. Every output file is hashed. With `--against FILE` the
//! hashes are compared with a saved reference, and the command fails if
//! any file differs. The reference in `results/determinism/` was made on
//! an x86_64 Linux machine, so passing it on another machine shows that a
//! run there is the same run.

use em_engine::config::{self, Config};
use em_engine::runner::{self, Options};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

const WORLD: &str = "world: { size: [32, 32], food_count: 96, fixity: 0.5, reliability: 0.75 }\npopulation: 64\nlifetime_ticks: 160\ngenerations: 6\nlog: { checkpoint_every: 3, replay_every: 3 }\n";

/// Name, and what is added to the shared world for this case.
const CASES: [(&str, &str); 40] = [
    ("reflex", "brain: { architecture: reflex }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("recurrent", "brain: { architecture: recurrent, max_hidden: 8, cost_per_neuron: 0.001, cost_per_synapse: 0.0001 }\nprobes: [learning]\nprobe: { version: 1, sample: 16, every_generations: 2 }\n"),
    ("plastic", "brain: { architecture: plastic, max_hidden: 8 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("insect", "brain: { architecture: insect, max_hidden: 8 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("battery", "brain: { architecture: insect, max_hidden: 8 }\nprobes: [learning, memory, reversal, detour, homing]\nprobe: { version: 2, sample: 12, every_generations: 3 }\n"),
    ("compressed", "brain: { architecture: recurrent, max_hidden: 8 }\ngenome: { encoding: compressed, compressed_size: 24 }\n"),
    ("zero-rate", "brain: { architecture: recurrent, max_hidden: 8, cost_per_synapse: 0.0001 }\ngenome: { zero_rate: 0.02 }\n"),
    ("predators", "brain: { architecture: recurrent, max_hidden: 8 }\nbody: { social_vision: true }\npredators: { count: 4 }\n"),
    ("ecological", "mode: ecological\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("ecological-predators", "mode: ecological\nbrain: { architecture: recurrent, max_hidden: 8 }\nbody: { social_vision: true }\npredators: { count: 4, evolved: true }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    // Cases added with sim-3 and later. The ten above are the cases of the
    // sim-2 reference and must stay as they are.
    ("regions", "mode: ecological\nworld: { regions: 2 }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("change", "world: { fixity: 1.0, reliability: 1.0, change_between: 0.5, change_within: 0.5 }\nbrain: { architecture: plastic, max_hidden: 8 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("compact-lineage", "brain: { architecture: recurrent, max_hidden: 8 }\nselection: { elites: 1 }\nlog: { lineage: false, compact_lineage: true }\n"),
    ("compact-lineage-ecological", "mode: ecological\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\nlog: { compact_lineage: true }\n"),
    ("living-predators", "mode: ecological\nbrain: { architecture: recurrent, max_hidden: 8, cost_per_synapse: 0.0001 }\nbody: { social_vision: true }\npredators: { count: 4, living: { slots: 12, architecture: reflex, start_energy: 20, catch_energy: 12, reproduce_at: 30, child_energy: 14 } }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("grow", "brain: { architecture: grow, max_hidden: 8, start_hidden: 2, cost_per_neuron: 0.001, cost_per_synapse: 0.0001 }\ngenome: { structure_rate: 0.3, zero_rate: 0.02 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("grow-rates", "brain: { architecture: grow, max_hidden: 8, start_hidden: 2, cost_per_neuron: 0.001, cost_per_synapse: 0.0001 }\ngenome: { structure_on_rate: 0.1, structure_copy_rate: 0.2, structure_remove_rate: 0.05, zero_rate: 0.02 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("grow-plastic", "brain: { architecture: grow-plastic, max_hidden: 8, start_hidden: 2, cost_per_neuron: 0.001, cost_per_synapse: 0.0001 }\ngenome: { structure_on_rate: 0.1, structure_copy_rate: 0.2, structure_remove_rate: 0.05, zero_rate: 0.02 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("regrow-in-region", "mode: ecological\nworld: { regions: 2, regrow_in_region: true }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("regrow-in-region-generations", "world: { regions: 2, regrow_in_region: true }\nbrain: { architecture: recurrent, max_hidden: 8 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("barrier", "mode: ecological\nworld: { regions: 2, regrow_in_region: true, barrier_leak: 0.3 }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("barrier-generations", "world: { regions: 2, barrier_leak: 0.3 }\nbrain: { architecture: recurrent, max_hidden: 8 }\nselection: { elites: 1 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("ramp-start", "mode: ecological\nworld: { bad_bite_energy: 2.5, bad_bite_energy_final: 0.5, ramp_start: 2, ramp_generations: 2, regions: 2 }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\nlog: { region_crossings: true }\n"),
    ("diet-in-world", "mode: ecological\nworld: { fixity: 1.0, reliability: 1.0, bad_bite_energy: 1.0, regions: 2, change_between: 0.5, change_within: 0.5, cue_reliability: 0.9, good_with_diet: true }\nbrain: { architecture: recurrent, max_hidden: 8 }\ngenome: { diet: true }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("diet", "mode: ecological\nworld: { fixity: 1.0, reliability: 1.0, bad_bite_energy: 1.0 }\nbrain: { architecture: recurrent, max_hidden: 8 }\ngenome: { diet: true }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("diet-three", "mode: ecological\nworld: { food_types: 3, fixity: 1.0, reliability: 1.0, bad_bite_energy: 1.0 }\nbrain: { architecture: recurrent, max_hidden: 8 }\ngenome: { diet: true }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("hidden-food", "world: { food_shown_ticks: 15, food_hidden_ticks: 25 }\nbrain: { architecture: recurrent, max_hidden: 8 }\nprobes: [learning, memory]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("walls", "mode: ecological\nworld: { walls: 24, wall_length: 3.0 }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("nest", "mode: ecological\nworld: { nest_radius: 3.0 }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("diet-four-in-world", "world: { food_types: 4, fixity: 1.0, reliability: 1.0, bad_bite_energy: 1.0, regions: 2, change_between: 0.5, good_with_diet: true }\nbrain: { architecture: recurrent, max_hidden: 8 }\ngenome: { diet: true, zero_rate: 0.02 }\nselection: { elites: 1 }\nprobes: [learning]\nprobe: { version: 2, sample: 16, every_generations: 2 }\n"),
    ("probes-v2", "brain: { architecture: insect, max_hidden: 8 }\nprobes: [learning, reversal, detour, homing, detour2, homing2]\nprobe: { version: 2, sample: 12, every_generations: 3 }\nlog: { probe_controls: true, reversal_before_swap: true }\n"),
    ("hidden-bites", "world: { food_shown_ticks: 15, food_hidden_ticks: 25 }\nbrain: { architecture: recurrent, max_hidden: 8 }\nlog: { hidden_bites: true }\n"),
    ("nest-near-bites", "mode: ecological\nworld: { nest_radius: 3.0 }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\nlog: { nest_near_bites: true }\n"),
    ("held", "world: { food_shown_ticks: 5, food_hidden_ticks: 15, held_ticks: 7 }\nbrain: { architecture: recurrent, max_hidden: 8 }\nlog: { hidden_bites: true }\n"),
    ("pockets", "world: { food_count: 24, pockets: true, wall_length: 2.5 }\nbrain: { architecture: recurrent, max_hidden: 8 }\nprobes: [detour2]\nprobe: { sample: 12, every_generations: 3 }\n"),
    ("pocket-hand", "mode: ecological\nworld: { food_count: 12, pockets: true, wall_length: 2.5, pocket_hand: true }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\n"),
    ("nest-sites", "mode: ecological\nworld: { nest_radius: 3.0, nest_sites: 3, nest_clear: 5.0 }\nbrain: { architecture: recurrent, max_hidden: 8 }\necology: { reproduce_at: 45, child_energy: 20, max_age: 500 }\nlog: { nest_near_bites: true }\n"),
    ("side", "world: { food_shown_ticks: 2, food_hidden_ticks: 8, held_ticks: 2 }\nbrain: { architecture: recurrent, max_hidden: 8 }\nprobes: [memory, side]\nprobe: { sample: 12, every_generations: 3 }\n"),
    ("lived", "brain: { architecture: plastic, max_hidden: 8 }\nprobes: [learning, memory, reversal, detour, homing, detour2, homing2, side]\nprobe: { version: 2, sample: 12, every_generations: 3, lived: true }\nlog: { probe_controls: true, reversal_before_swap: true }\n"),
    ("varied", "brain: { architecture: plastic, max_hidden: 8 }\nprobes: [learning, memory, reversal, detour, homing, detour2, homing2, side]\nprobe: { version: 2, sample: 12, every_generations: 3, varied_age: 60 }\nlog: { probe_controls: true, reversal_before_swap: true }\n"),
];

/// The config of a case: the shared world with the case's settings laid
/// over it. A case may add to a section the shared world already has,
/// such as `world`.
fn case_config(name: &str, extra: &str) -> Result<Config, String> {
    use serde_yaml::Value as Y;
    fn lay(under: &mut Y, over: Y) {
        match (under, over) {
            (Y::Mapping(a), Y::Mapping(b)) => {
                for (k, v) in b {
                    match a.get_mut(&k) {
                        Some(slot) => lay(slot, v),
                        None => {
                            a.insert(k, v);
                        }
                    }
                }
            }
            (slot, v) => *slot = v,
        }
    }
    let mut cfg: Y = serde_yaml::from_str(&format!("name: selfcheck-{name}\n{WORLD}")).map_err(|e| e.to_string())?;
    lay(&mut cfg, serde_yaml::from_str(extra).map_err(|e| e.to_string())?);
    Config::from_yaml(&serde_yaml::to_string(&cfg).map_err(|e| e.to_string())?)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Every reproducible file under a run folder, by its path inside it.
fn hashes(root: &Path, dir: &Path, out: &mut BTreeMap<String, String>) -> Result<(), String> {
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        if p.is_dir() {
            hashes(root, &p, out)?;
        } else if p.file_name().is_some_and(|n| n != "progress.json") {
            let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            out.insert(p.strip_prefix(root).unwrap_or(&p).display().to_string().replace('\\', "/"), hex(&Sha256::digest(&bytes)));
        }
    }
    Ok(())
}

/// Run the cases and hash what they wrote. Returns the JSON reply of `em
/// selfcheck`, its text, and whether it matched the reference (true if
/// there was none to match).
///
/// `as_sim` stamps the files with an older simulation number, such as
/// "sim-2", and runs only the cases its reference holds. It shows that
/// this build still writes the bytes of that number for a config that asks
/// for nothing newer.
pub fn selfcheck(against: Option<&Path>, as_sim: Option<&str>) -> Result<(Value, String, bool), String> {
    let mut want = Value::Null;
    if let Some(path) = against {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        want = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if let Some(sim) = as_sim {
        if against.is_none() {
            return Err("--as needs --against FILE, the reference of that simulation number".into());
        }
        config::write_as(sim)?;
    }
    let version = config::version();
    // Under --as only the cases of the older reference are run.
    let cases_run: Vec<(&str, &str)> = CASES.iter().copied().filter(|(name, _)| as_sim.is_none() || !want["cases"][*name].is_null()).collect();
    let base = std::env::temp_dir().join(format!("em-selfcheck-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let mut cases = Map::new();
    let mut all = Sha256::new();
    for &(name, extra) in &cases_run {
        let cfg = case_config(name, extra).map_err(|e| format!("selfcheck case {name}: {e}"))?;
        let dir = base.join(name);
        let (run_dir, progress) = runner::run_all(cfg, &dir, &[0, 1], &Options { threads: 2, ..Default::default() })?;
        if !progress.iter().all(|p| p.complete) {
            return Err(format!("selfcheck case {name} did not finish"));
        }
        let mut files = BTreeMap::new();
        hashes(&run_dir, &run_dir, &mut files)?;
        let mut h = Sha256::new();
        for (path, hash) in &files {
            h.update(format!("{path} {hash}\n"));
        }
        let digest = hex(&h.finalize());
        all.update(format!("{name} {digest}\n"));
        cases.insert(name.to_string(), json!({ "digest": digest, "files": files }));
    }
    let _ = std::fs::remove_dir_all(&base);
    let digest = hex(&all.finalize());

    let mut differences: Vec<String> = Vec::new();
    let mut reference = Value::Null;
    if let Some(path) = against {
        if want["engine_version"] != version.as_str() {
            let older = want["engine_version"].as_str().and_then(|v| v.rsplit(' ').next().filter(|_| config::reads(v))).map(|sim| format!(" To check that this build still writes the bytes of {sim}: em selfcheck --as {sim} --against {}.", path.display())).unwrap_or_default();
            return Err(format!("{} was made by {}, and this program is {version}. Make a new reference with: em selfcheck --out {}.{older}", path.display(), want["engine_version"].as_str().unwrap_or("another version"), path.display()));
        }
        for &(name, _) in &cases_run {
            let (here, there) = (&cases[name]["files"], &want["cases"][name]["files"]);
            let empty = Map::new();
            let (here, there) = (here.as_object().unwrap_or(&empty), there.as_object().unwrap_or(&empty));
            for (file, hash) in here {
                match there.get(file) {
                    Some(h) if h == hash => {}
                    Some(_) => differences.push(format!("{name}/{file} differs")),
                    None => differences.push(format!("{name}/{file} is not in the reference")),
                }
            }
            differences.extend(there.keys().filter(|f| !here.contains_key(*f)).map(|f| format!("{name}/{f} is in the reference and was not written here")));
        }
        reference = json!({ "file": path.display().to_string(), "digest": want["digest"], "machine": want["machine"] });
    }
    let matches = against.map(|_| differences.is_empty());
    let machine = format!("{} {}", std::env::consts::ARCH, std::env::consts::OS);
    let files: usize = cases.values().map(|c| c["files"].as_object().map_or(0, Map::len)).sum();
    let mut text = format!("{version} on {machine}: {} runs of {} cases, {files} files\ndigest {digest}\n", cases_run.len() * 2, cases_run.len());
    if as_sim.is_some() {
        text = format!("{} writing as {version}\n{text}", config::ENGINE_VERSION);
    }
    text += &match matches {
        None => "Nothing to compare with. Save this as a reference with --out FILE, or compare with --against FILE.".to_string(),
        Some(true) => format!("Every file is byte for byte the same as the reference made on {}.", reference["machine"].as_str().unwrap_or("another machine")),
        Some(false) => format!("{} files differ from the reference:\n  {}", differences.len(), differences.iter().take(12).cloned().collect::<Vec<_>>().join("\n  ")),
    };
    let reply = json!({ "engine_version": version, "built_as": config::ENGINE_VERSION, "machine": machine, "digest": digest, "cases": cases, "reference": reference, "matches": matches, "differences": differences });
    Ok((reply, text, matches != Some(false)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The check agrees with itself, and notices a file that is not the
    /// same as the reference says.
    #[test]
    fn selfcheck_matches_itself_and_catches_a_difference() {
        let (first, _, ok) = selfcheck(None, None).unwrap();
        assert!(ok && first["matches"].is_null());
        let dir = std::env::temp_dir().join(format!("em-selfcheck-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let reference = dir.join("golden.json");
        std::fs::write(&reference, serde_json::to_string(&first).unwrap()).unwrap();
        let (again, _, ok) = selfcheck(Some(&reference), None).unwrap();
        assert!(ok && again["matches"] == true && again["digest"] == first["digest"]);
        // Change one hash in the reference: the check must fail and name the file.
        let mut wrong = first.clone();
        let file = wrong["cases"]["insect"]["files"].as_object().unwrap().keys().next().unwrap().clone();
        wrong["cases"]["insect"]["files"][&file] = json!("0000");
        std::fs::write(&reference, serde_json::to_string(&wrong).unwrap()).unwrap();
        let (bad, text, ok) = selfcheck(Some(&reference), None).unwrap();
        assert!(!ok && bad["matches"] == false && text.contains(&format!("insect/{file} differs")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
