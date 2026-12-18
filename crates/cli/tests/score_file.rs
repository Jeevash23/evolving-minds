//! A population kept in a file by `em probe train --save` has no world. It
//! is read by `em probe score CONFIG --genomes FILE` as it was trained,
//! with food type 0, whatever the seed, the brain and the config. An
//! earlier version took the first good food a run of that config and seed
//! would draw, type 0 or 1 by chance, so a population trained on the side
//! probe could be read on the food it was not trained on. This test keeps
//! that from coming back.

use em_engine::{Config, Run};
use serde_json::Value;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

fn em(args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_em")).args(args).args(["--json", "--quiet"]).output().unwrap();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{args:?}: {e}: {}", String::from_utf8_lossy(&out.stderr)));
    assert!(out.status.success() && v.get("error").is_none(), "{args:?}: {v}");
    v
}

#[test]
fn a_population_from_a_file_is_read_with_the_food_it_was_trained_on() {
    let base = std::env::temp_dir().join(format!("em-score-file-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    // Two configs, so two hashes and two sets of draws.
    let yaml = |name: &str, size: u32| format!("name: {name}\nworld: {{ size: [{size}, {size}], food_count: 96, fixity: 1.0 }}\npopulation: 32\nlifetime_ticks: 120\ngenerations: 4\nbrain: {{ architecture: recurrent, max_hidden: 8 }}\n");
    let configs: Vec<String> = [("score-file-a", 32), ("score-file-b", 36)]
        .iter()
        .map(|(name, size)| {
            let p = base.join(format!("{name}.yaml"));
            std::fs::write(&p, yaml(name, *size)).unwrap();
            p.display().to_string()
        })
        .collect();
    let seeds = ["0", "1", "2", "3", "4", "5", "6", "7"];
    let (mut ones, mut reads) = (0, 0);
    for arch in ["recurrent", "plastic", "insect"] {
        for cfg in &configs {
            // A population trained on the side probe, and the last row of
            // its training reply.
            let file = base.join(format!("{arch}-{}.bin", Path::new(cfg).file_stem().unwrap().to_string_lossy())).display().to_string();
            let trained = em(&["probe", "train", cfg, "--probe", "side", "--arch", arch, "--generations", "12", "--seed", "3", "--save", &file]);
            let last = trained["final"]["score"]["side_index"].as_f64().unwrap();
            let other = trained["final"]["score"]["side_other"].as_f64().unwrap();
            for seed in seeds {
                // What a run of this config, brain and seed would draw as
                // its first good food. The reading must not follow it.
                let mut c = Config::load_new(Path::new(cfg)).unwrap();
                c.brain.architecture = arch.into();
                c.validate().unwrap();
                ones += Run::new(Arc::new(c), seed.parse().unwrap()).good_late as usize;
                let read = em(&["probe", "score", cfg, "--arch", arch, "--genomes", &file, "--probe", "side,memory", "--seed", seed]);
                reads += 1;
                assert_eq!(read["good_food"], 0, "{arch} {cfg} seed {seed}: read with another food than it was trained on");
                let (side, side_other) = (read["score"]["side_index"].as_f64().unwrap(), read["score"]["side_other"].as_f64().unwrap());
                if arch == "insect" {
                    // The insect-style brain draws its wiring from the
                    // creature's key, which the reading does not share
                    // with the training, so the score is near and not the
                    // same. It must still be the trained food's score.
                    assert!((side - last).abs() < (side - other).abs() || (last - other).abs() < 0.05, "{arch} {cfg} seed {seed}: side {side}, training {last}, its control {other}");
                } else {
                    // Nothing in a recurrent or a plastic brain is drawn,
                    // so the reading is the last row of the training, but
                    // for the order the creatures are added up in.
                    assert!((side - last).abs() < 1e-9 && (side_other - other).abs() < 1e-9, "{arch} {cfg} seed {seed}: side {side} and {side_other}, training {last} and {other}");
                }
                // The other starts read the same food.
                for flags in [["--age", "20"], ["--varied-age", "30"]] {
                    assert_eq!(em(&["probe", "score", cfg, "--arch", arch, "--genomes", &file, "--probe", "side", "--seed", seed, flags[0], flags[1]])["good_food"], 0);
                }
            }
        }
    }
    // The test bites: a run would have drawn type 1 for a good share of
    // these, and every one of those was a wrong reading before.
    assert!(ones * 4 > reads && ones * 4 < reads * 3, "{ones} of {reads} draws are type 1");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn a_run_folder_is_read_with_the_runs_own_good_food() {
    // A run has a world, and its checkpoint is read with the food that is
    // good in it, as the run's own log has it.
    let base = std::env::temp_dir().join(format!("em-score-run-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let cfg = base.join("score-run.yaml");
    std::fs::write(&cfg, "name: score-run\nworld: { size: [32, 32], food_count: 96, fixity: 1.0 }\npopulation: 32\nlifetime_ticks: 120\ngenerations: 3\nbrain: { architecture: recurrent, max_hidden: 8 }\nprobes: [side]\nprobe: { sample: 32, every_generations: 1 }\nlog: { checkpoint_every: 3, replay_every: 0 }\n").unwrap();
    let out = base.join("runs").display().to_string();
    let run = em(&["run", &cfg.display().to_string(), "--seeds", "6", "--threads", "2", "--out", &out]);
    let dir = run["run_dir"].as_str().unwrap().to_string();
    let mut seen = [false; 2];
    for seed in 0..6u32 {
        let read = em(&["probe", "score", &dir, "--seed", &seed.to_string(), "--probe", "side"]);
        let c = Config::load(&Path::new(&dir).join("config.yaml")).unwrap();
        let good = Run::new(Arc::new(c), seed).good_late;
        // With fixity 1 the good food of a seed never changes.
        assert_eq!(read["good_food"], good, "seed {seed}");
        seen[good as usize] = true;
    }
    assert!(seen[0] && seen[1], "six seeds drew one food only, so the test shows nothing");
    let _ = std::fs::remove_dir_all(&base);
}
