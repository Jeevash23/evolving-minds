//! The GPU brains must do what the CPU brains do. The CPU is the reference.

use em_engine::fleet::FleetBrain;
use em_engine::{Config, Run};
use std::sync::Arc;

fn compare(arch: &str) {
    let cfg = Config::from_yaml(&format!(
        "
name: gpu-check-{arch}
world: {{ size: [32, 32], food_count: 96 }}
population: 200
lifetime_ticks: 60
generations: 1
brain: {{ architecture: {arch}, max_hidden: 16 }}
"
    ))
    .unwrap();
    let Ok(mut gpu) = em_gpu::GpuFleet::new(&cfg, 200) else {
        eprintln!("no GPU here, skipping");
        return;
    };
    eprintln!("{arch} on {}", gpu.adapter);
    let mut run = Run::new(Arc::new(cfg), 4);
    run.begin_generation();
    let n = run.n;
    let s = run.state_len();
    let mut states = vec![0.0f32; run.states.len()];
    let mut act = vec![0.0f32; n * 3];
    let (mut worst, mut differing, mut total, mut state_worst) = (0.0f32, 0usize, 0usize, 0.0f32);
    for _ in 0..60 {
        // Both brains start each tick from the same state and see the same
        // observation, so this measures one step. (Left to run freely, a
        // recurrent brain amplifies rounding differences over time, as any
        // chaotic system does.) The world then follows the CPU.
        gpu.load(0, &run.states).unwrap();
        run.world.sense();
        gpu.write_obs(0, &run.world.obs);
        gpu.run(n).unwrap();
        gpu.read_act(0, &mut act);
        run.brain.step(&mut run.states, &run.world.live, &run.world.obs, &mut run.world.act);
        for &i in &run.world.live {
            for k in 0..3 {
                let (a, b) = (act[i as usize * 3 + k], run.world.act[i as usize * 3 + k]);
                worst = worst.max((a - b).abs());
                differing += (a.to_bits() != b.to_bits()) as usize;
                total += 1;
            }
        }
        gpu.read_states(0, &mut states).unwrap();
        for &i in &run.world.live {
            for k in i as usize * s..(i as usize + 1) * s {
                state_worst = state_worst.max((states[k] - run.states[k]).abs());
            }
        }
        run.world.act_and_settle();
    }
    eprintln!("{arch}: {differing} of {total} actions differ in their bits, largest one-step action gap {worst:e}, largest one-step state gap {state_worst:e}");
    assert!(worst < 1e-4 && state_worst < 1e-4, "{arch}: GPU and CPU brains disagree");
}

#[test]
fn recurrent_matches_cpu() {
    compare("recurrent");
}

#[test]
fn plastic_matches_cpu() {
    compare("plastic");
}

#[test]
fn insect_matches_cpu() {
    compare("insect");
}

/// The seams: states spread over several buffers and loaded a few rows at
/// a time, and the fleet stepped as two halves that are collected out of
/// order. Every creature must still get its own state, observations and
/// actions.
fn compare_split(arch: &str) {
    let cfg = Config::from_yaml(&format!(
        "
name: gpu-split-{arch}
world: {{ size: [32, 32], food_count: 96 }}
population: 200
lifetime_ticks: 20
generations: 1
brain: {{ architecture: {arch}, max_hidden: 16 }}
"
    ))
    .unwrap();
    // 200 creatures in buffers of 70, loaded 33 rows at a time.
    let Ok(mut gpu) = em_gpu::GpuFleet::with_limits(&cfg, 200, 70, 33) else {
        eprintln!("no GPU here, skipping");
        return;
    };
    let mut run = Run::new(Arc::new(cfg), 9);
    run.begin_generation();
    let (n, s) = (run.n, run.state_len());
    let o = run.world.body.layout.len;
    let mut states = vec![0.0f32; run.states.len()];
    let mut act = vec![0.0f32; n * 3];
    let (mut worst, mut state_worst) = (0.0f32, 0.0f32);
    // The halves meet at creature 90, inside the second buffer.
    let halves = [(0usize, 90usize), (90, 110)];
    for _ in 0..20 {
        gpu.load(0, &run.states).unwrap();
        run.world.sense();
        for &(first, count) in &halves {
            gpu.write_obs(first, &run.world.obs[first * o..(first + count) * o]);
            gpu.submit(first, count).unwrap();
        }
        // Collected in the other order than submitted.
        for &(first, count) in halves.iter().rev() {
            gpu.collect(first, count).unwrap();
            gpu.read_act(first, &mut act[first * 3..(first + count) * 3]);
        }
        run.brain.step(&mut run.states, &run.world.live, &run.world.obs, &mut run.world.act);
        for &i in &run.world.live {
            for k in 0..3 {
                worst = worst.max((act[i as usize * 3 + k] - run.world.act[i as usize * 3 + k]).abs());
            }
        }
        // Read back in two pieces that do not line up with anything.
        gpu.read_states(0, &mut states[..57 * s]).unwrap();
        gpu.read_states(57, &mut states[57 * s..]).unwrap();
        for &i in &run.world.live {
            for k in i as usize * s..(i as usize + 1) * s {
                state_worst = state_worst.max((states[k] - run.states[k]).abs());
            }
        }
        run.world.act_and_settle();
    }
    eprintln!("{arch}, split: largest one-step action gap {worst:e}, largest one-step state gap {state_worst:e}");
    assert!(worst < 1e-4 && state_worst < 1e-4, "{arch}: GPU and CPU brains disagree when the fleet is split");
}

#[test]
fn recurrent_matches_cpu_when_split() {
    compare_split("recurrent");
}

#[test]
fn plastic_matches_cpu_when_split() {
    compare_split("plastic");
}

#[test]
fn insect_matches_cpu_when_split() {
    compare_split("insect");
}
