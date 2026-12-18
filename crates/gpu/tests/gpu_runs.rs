//! Whole runs on the GPU backend: they must repeat exactly on the same
//! card, and a resumed run must match an uninterrupted one.

use em_engine::runner::{self, Options};
use em_engine::Config;
use std::collections::BTreeMap;
use std::path::Path;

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
fn gpu_runs_repeat_and_resume_exactly() {
    if em_gpu::adapter_name().is_none() {
        eprintln!("no GPU here, skipping");
        return;
    }
    for arch in ["recurrent", "plastic", "insect"] {
        let cfg = Config::from_yaml(&format!(
            "
name: gpu-gate-{arch}
world: {{ size: [32, 32], food_count: 96, fixity: 0.5 }}
population: 96
lifetime_ticks: 200
generations: 8
brain: {{ architecture: {arch}, max_hidden: 8, backend: gpu }}
genome: {{ mutation_sigma: 0.05 }}
probes: [learning]
probe: {{ sample: 24, every_generations: 2 }}
log: {{ checkpoint_every: 3, replay_every: 4 }}
"
        ))
        .unwrap();
        let base = std::env::temp_dir().join(format!("em-gpu-gate-{}-{arch}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let opt = |stop_at| Options { fleet: Some(em_gpu::factory()), stop_at, ..Default::default() };
        let seeds = [0, 1, 2, 3, 4];
        let (a, pa) = runner::run_all(cfg.clone(), &base.join("a"), &seeds, &opt(None)).unwrap();
        assert!(pa.iter().all(|p| p.complete));
        let (b, _) = runner::run_all(cfg.clone(), &base.join("b"), &seeds, &Options { threads: 2, ..opt(None) }).unwrap();
        let (c, pc) = runner::run_all(cfg, &base.join("c"), &seeds, &opt(Some(5))).unwrap();
        assert!(pc.iter().all(|p| !p.complete && p.generation == 5));
        runner::resume(&c, &opt(None)).unwrap();
        let (oa, ob, oc) = (outputs(&a), outputs(&b), outputs(&c));
        assert!(oa.keys().any(|k| k.ends_with("generations.parquet")) && oa.keys().any(|k| k.ends_with(".emr")));
        assert!(oa == ob, "{arch}: two GPU runs of the same config and seeds differ");
        assert!(oa == oc, "{arch}: a resumed GPU run differs from an uninterrupted one");
        let _ = std::fs::remove_dir_all(&base);
    }
}
