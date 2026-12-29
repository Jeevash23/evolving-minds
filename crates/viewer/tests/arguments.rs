//! What `em-view` says when it is asked for something that is not there.

use std::process::{Command, Output};

fn view(at: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_em-view")).current_dir(at).args(args).env("XDG_CONFIG_HOME", at).output().unwrap()
}

/// A sweep or a run that does not exist is an error, and draws nothing.
#[test]
fn a_missing_sweep_or_run_is_refused() {
    let at = std::env::temp_dir().join(format!("em-view-arguments-{}", std::process::id()));
    std::fs::create_dir_all(at.join("configs")).unwrap();
    std::fs::create_dir_all(at.join("runs")).unwrap();
    std::fs::write(at.join("runs/real.sweep.json"), "not json").unwrap();
    let said = |o: &Output| String::from_utf8_lossy(&o.stderr).to_string();
    let o = view(&at, &["--sweep", "nosuch", "--screenshot", "no.png"]);
    assert_eq!(o.status.code(), Some(1), "{}", said(&o));
    assert!(said(&o).contains("no sweep 'nosuch'") && said(&o).contains("real"), "{}", said(&o));
    let o = view(&at, &["--run", "nosuch", "--screenshot", "no.png"]);
    assert_eq!(o.status.code(), Some(1), "{}", said(&o));
    assert!(!at.join("no.png").exists());
    let _ = std::fs::remove_dir_all(at);
}
