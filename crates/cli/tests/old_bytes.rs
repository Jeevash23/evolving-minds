//! The promise behind raising the simulation number: a config that asks
//! for nothing newer still gives the bytes of sim-2, the oldest number
//! this build reproduces. The program is run as a child, because writing
//! as an older number is set for a whole process.

use std::path::Path;
use std::process::Command;

#[test]
fn this_build_still_writes_the_bytes_of_sim_2() {
    let reference = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../results/determinism/golden-sim-2.json");
    let out = Command::new(env!("CARGO_BIN_EXE_em")).args(["selfcheck", "--as", "sim-2", "--against"]).arg(&reference).arg("--json").output().unwrap();
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(out.status.success() && v["matches"] == true, "{}", v["differences"]);
    assert_eq!(v["engine_version"], "em-engine 0.1.0 sim-2");
    assert_eq!(v["cases"].as_object().unwrap().len(), 10, "the ten cases of the sim-2 reference");
    // A number this build does not reproduce is refused.
    let out = Command::new(env!("CARGO_BIN_EXE_em")).args(["selfcheck", "--as", "sim-1", "--against"]).arg(&reference).arg("--json").output().unwrap();
    assert!(!out.status.success());
}

#[test]
fn files_of_older_simulation_numbers_are_read() {
    use em_engine::config::{reads, ENGINE_VERSION, OLDEST_SIM, SIM};
    assert!(reads(ENGINE_VERSION) && reads("em-engine 0.1.0 sim-2"));
    assert!(!reads("em-engine 0.1.0 sim-1") && !reads(&format!("em-engine 0.1.0 sim-{}", SIM + 1)) && !reads("em-engine 0.2.0 sim-2"));
    assert!(OLDEST_SIM == 2 && ENGINE_VERSION.ends_with(&format!("sim-{SIM}")));
    // Release 0.1.0 stamped its runs so. Later releases of the same engine
    // write the same stamp, or they could not read or resume those runs.
    assert_eq!(ENGINE_VERSION, "em-engine 0.1.0 sim-18");
}
