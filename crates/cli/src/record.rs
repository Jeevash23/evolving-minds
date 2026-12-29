//! `em record`: one generation, or one epoch of an ecological run, lived
//! again from a checkpoint, with what every creature sensed, did and held
//! in its brain written out tick by tick, for analysis outside the engine.
//! The food, and any predators, are written too.
//!
//! The life is the run's own. A checkpoint holds the genomes about to live
//! generation G, and every draw of that life comes from the config hash,
//! the seed and G, so the recording is that generation as the run lived
//! it. Where the run logged the generation, the recording is checked
//! against the log.
//!
//! The arrays are NumPy `.npy` files, which any language reads, beside a
//! `layout.json` that says what each axis and each column is.

use em_engine::body::ACT;
use em_engine::brain::Lesion;
use em_engine::config::ENGINE_VERSION;
use em_engine::{runner, store};
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// The recording format. Raised when an array changes its meaning.
pub const FORMAT: u32 = 1;

pub struct RecordOpt {
    /// The checkpoint to live from, by generation. None is the latest.
    pub generation: Option<u32>,
    /// "none", "plasticity", or the name of a group of units to silence.
    pub lesion: String,
    /// Ticks between snapshots of the weights that change during life.
    pub weights_every: u32,
}

/// An `.npy` file written a block at a time. The shape is known before the
/// first block, so nothing is held in memory.
struct Npy {
    out: BufWriter<File>,
    left: usize,
    name: &'static str,
}

impl Npy {
    fn create(dir: &Path, name: &'static str, descr: &str, shape: &[usize]) -> Result<Npy, String> {
        let path = dir.join(format!("{name}.npy"));
        let file = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        let tuple = if dims.len() == 1 { format!("({},)", dims[0]) } else { format!("({})", dims.join(", ")) };
        let mut head = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {tuple}, }}");
        // The header ends in a newline and the data starts on a multiple of 64.
        while (10 + head.len() + 1) % 64 != 0 {
            head.push(' ');
        }
        head.push('\n');
        let mut out = BufWriter::with_capacity(1 << 20, file);
        out.write_all(b"\x93NUMPY\x01\x00").and_then(|_| out.write_all(&(head.len() as u16).to_le_bytes())).and_then(|_| out.write_all(head.as_bytes())).map_err(|e| e.to_string())?;
        let width = descr[2..].parse::<usize>().unwrap_or(1);
        Ok(Npy { out, left: shape.iter().product::<usize>() * width, name })
    }

    fn bytes(&mut self, b: &[u8]) -> Result<(), String> {
        self.left = self.left.checked_sub(b.len()).ok_or(format!("{}.npy: more data than its shape", self.name))?;
        self.out.write_all(b).map_err(|e| format!("{}.npy: {e}", self.name))
    }

    fn f32s(&mut self, v: &[f32]) -> Result<(), String> {
        // Little-endian, as the header says, on any machine.
        if cfg!(target_endian = "little") {
            // SAFETY: f32 has no padding and any bit pattern of it is valid as bytes.
            self.bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
        } else {
            v.iter().try_for_each(|x| self.bytes(&x.to_le_bytes()))
        }
    }

    fn i64s(&mut self, v: &[i64]) -> Result<(), String> {
        v.iter().try_for_each(|x| self.bytes(&x.to_le_bytes()))
    }

    fn finish(mut self) -> Result<(), String> {
        if self.left != 0 {
            return Err(format!("{}.npy: {} bytes short of its shape", self.name, self.left));
        }
        self.out.flush().map_err(|e| format!("{}.npy: {e}", self.name))
    }
}

fn array(name: &str, dtype: &str, shape: &[usize], what: &str) -> Value {
    json!({ "name": name, "file": format!("{name}.npy"), "dtype": dtype, "shape": shape, "what": what })
}

/// Live one generation, or one epoch of an ecological run, again and
/// write it to `out`. Returns the JSON reply of `em record` and its text.
pub fn record(dir: &Path, seed: u32, out: &Path, o: &RecordOpt) -> Result<(Value, String), String> {
    let (mut run, checkpoint) = runner::at_checkpoint(dir, seed, o.generation)?;
    let cfg = run.cfg.clone();
    let ecological = cfg.ecological();
    let l = run.brain.layout().clone();
    let lesion = match o.lesion.as_str() {
        "" | "none" => Lesion::None,
        "plasticity" => {
            if l.rates.is_empty() {
                return Err(format!("the {} brain has no plasticity to switch off", l.name));
            }
            Lesion::Plasticity
        }
        name => {
            let inner = &l.groups[1..l.groups.len() - 1];
            let at = inner.iter().position(|g| g.name == name).ok_or(format!("no group '{name}' in the {} brain. Its groups are {}", l.name, inner.iter().map(|g| g.name).collect::<Vec<_>>().join(", ")))?;
            Lesion::Group(at + 1)
        }
    };
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;

    run.begin_generation();
    // The walls as the life begins. In a world of pockets they go with
    // the food as it grows back, so they are taken before the first tick.
    let walls_at_start = run.world.walls.clone();
    for st in run.states.chunks_exact_mut(l.state_len) {
        l.lesion(st, &lesion);
    }
    let (n, s, obs_n, ticks) = (run.n, l.state_len, l.obs, run.world.lifetime as usize);
    let (food_n, pred_n, genome_n) = (run.world.fx.len(), run.world.pred.len(), run.genome_len());
    // Units inside the brain, group after group, and the weights that can
    // change during life, matrix after matrix.
    let groups: Vec<(usize, usize, usize)> = l.groups[1..l.groups.len() - 1].iter().filter_map(|g| g.act.map(|at| (at, g.len))).scan(0, |start, (at, len)| {
        let here = *start;
        *start += len;
        Some((at, len, here))
    }).collect();
    let units_n: usize = groups.iter().map(|g| g.1).sum();
    let moving: Vec<(usize, usize, usize)> = l.matrices.iter().filter(|m| m.plastic || m.eta.is_some()).scan(0, |start, m| {
        let here = *start;
        *start += m.rows * m.cols;
        Some((m.offset, m.rows * m.cols, here))
    }).collect();
    let moving_n: usize = moving.iter().map(|m| m.1).sum();
    let every = o.weights_every.max(1) as usize;
    let shots: Vec<usize> = if moving_n == 0 { Vec::new() } else { (0..=ticks).filter(|t| t % every == 0 || *t == ticks).collect() };

    let f = "<f4";
    let mut a_obs = Npy::create(out, "obs", f, &[ticks, n, obs_n])?;
    let mut a_units = Npy::create(out, "units", f, &[ticks, n, units_n])?;
    let mut a_act = Npy::create(out, "act", f, &[ticks, n, ACT])?;
    let mut a_energy = Npy::create(out, "energy", f, &[ticks, n])?;
    let mut a_pos = Npy::create(out, "pos", f, &[ticks, n, 2])?;
    let mut a_heading = Npy::create(out, "heading", f, &[ticks, n, 2])?;
    let mut a_alive = Npy::create(out, "alive", "|u1", &[ticks, n])?;
    let mut a_bites = Npy::create(out, "bites", "|u1", &[ticks, n, 2])?;
    let mut a_good = Npy::create(out, "good_food", "|u1", &[ticks])?;
    let mut a_state0 = Npy::create(out, "state0", f, &[n, s])?;
    let mut a_genomes = Npy::create(out, "genomes", f, &[n, genome_n])?;
    let mut a_weights = Npy::create(out, "weights", f, &[shots.len(), n, moving_n])?;
    let mut a_food_pos = Npy::create(out, "food_pos", f, &[ticks, food_n, 2])?;
    let mut a_food_type = Npy::create(out, "food_type", "|u1", &[ticks, food_n])?;
    let mut a_food_left = Npy::create(out, "food_left", "|u1", &[ticks, food_n])?;
    // In a homing world: what each creature holds from its bites, and its home.
    let mut a_nest = if run.world.has_nest() { Some((Npy::create(out, "carried", f, &[ticks, n])?, Npy::create(out, "nest", f, &[ticks, n, 2])?)) } else { None };
    let mut a_pred = if pred_n > 0 { Some((Npy::create(out, "pred_pos", f, &[ticks, pred_n, 2])?, Npy::create(out, "pred_rest", "|u1", &[ticks, pred_n])?)) } else { None };
    // Predators with brains: what each sensed, chose and held in its
    // brain. Where they live in the world, also who is alive, with what
    // energy and under which identity.
    let pl = run.pred_layout().clone();
    let (pg, ps) = (pl.genome_len, pl.state_len);
    let brained = !run.pred_genomes.is_empty();
    let living = run.pred.is_some();
    let pred_groups: Vec<(usize, usize, usize)> = pl.groups[1..pl.groups.len() - 1].iter().filter_map(|g| g.act.map(|at| (at, g.len))).scan(0, |start, (at, len)| {
        let here = *start;
        *start += len;
        Some((at, len, here))
    }).collect();
    let pred_units_n: usize = pred_groups.iter().map(|g| g.1).sum();
    let mut a_pbrain = if brained {
        let mut state0 = Npy::create(out, "pred_state0", f, &[pred_n, ps])?;
        state0.f32s(&run.pred_states)?;
        state0.finish()?;
        let mut genomes = Npy::create(out, "pred_genomes", f, &[pred_n, pg])?;
        genomes.f32s(&run.pred_genomes)?;
        genomes.finish()?;
        Some((Npy::create(out, "pred_obs", f, &[ticks, pred_n, obs_n])?, Npy::create(out, "pred_act", f, &[ticks, pred_n, ACT])?, Npy::create(out, "pred_units", f, &[ticks, pred_n, pred_units_n])?))
    } else {
        None
    };
    let mut a_plife = if living { Some((Npy::create(out, "pred_alive", "|u1", &[ticks, pred_n])?, Npy::create(out, "pred_energy", f, &[ticks, pred_n])?, Npy::create(out, "pred_id", "<i8", &[ticks, pred_n])?)) } else { None };
    let (mut pborn_tick, mut pborn_slot, mut pborn_id, mut pborn_parent): (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) = Default::default();
    let (mut pborn_state, mut pborn_genome): (Vec<f32>, Vec<f32>) = Default::default();
    let mut a_id = if ecological { Some(Npy::create(out, "id", "<i8", &[ticks, n])?) } else { None };
    a_state0.f32s(&run.states)?;
    a_genomes.f32s(&run.genomes)?;

    let snapshot = |states: &[f32], a: &mut Npy, row: &mut Vec<f32>| -> Result<(), String> {
        for st in states.chunks_exact(s) {
            row.clear();
            for &(at, len, _) in &moving {
                row.extend_from_slice(&st[at..at + len]);
            }
            a.f32s(row)?;
        }
        Ok(())
    };
    let pair = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).flat_map(|(&x, &y)| [x, y]).collect() };
    let (mut row, mut scratch) = (Vec::with_capacity(n * units_n), Vec::with_capacity(moving_n));
    // Creatures born while an ecological epoch is recorded.
    let (mut born_tick, mut born_slot, mut born_id, mut born_parent): (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) = Default::default();
    let (mut born_state, mut born_genome): (Vec<f32>, Vec<f32>) = Default::default();
    for t in 0..ticks {
        if shots.contains(&t) {
            snapshot(&run.states, &mut a_weights, &mut scratch)?;
        }
        // The world as it stands when the creatures sense it.
        let w = &run.world;
        if w.fx.len() != food_n {
            return Err("the number of food items changed during the life, which a recording cannot hold".into());
        }
        a_good.bytes(&[w.good_now()])?;
        a_food_pos.f32s(&pair(&w.fx, &w.fy))?;
        a_food_type.bytes(&w.ftype)?;
        a_food_left.bytes(&w.famount)?;
        if let Some((pos, rest)) = &mut a_pred {
            pos.f32s(&w.pred.iter().flat_map(|p| [p[0], p[1]]).collect::<Vec<f32>>())?;
            rest.bytes(&w.pred_rest.iter().map(|&r| (r > 0) as u8).collect::<Vec<u8>>())?;
        }
        let alive: Vec<u8> = (0..n).map(|i| w.alive(i) as u8).collect();
        a_alive.bytes(&alive)?;
        a_energy.f32s(&w.energy.iter().map(|&e| (e as f64 / 1e6) as f32).collect::<Vec<f32>>())?;
        a_pos.f32s(&pair(&w.x, &w.y))?;
        if let Some((carried, nest)) = &mut a_nest {
            carried.f32s(&w.carry.iter().map(|&e| (e as f64 / 1e6) as f32).collect::<Vec<f32>>())?;
            nest.f32s(&pair(&w.nest_x, &w.nest_y))?;
        }
        a_heading.f32s(&pair(&w.hx, &w.hy))?;
        let ids: Vec<i64> = run.eco.as_ref().map(|e| e.ids.clone()).unwrap_or_default();
        if let Some(a) = &mut a_id {
            a.i64s(&ids.iter().zip(&alive).map(|(&id, &on)| if on == 1 { id } else { -1 }).collect::<Vec<i64>>())?;
        }
        let before: Vec<(u32, u32)> = w.good_bites.iter().copied().zip(w.bad_bites.iter().copied()).collect();
        let pred_ids: Vec<i64> = run.pred.as_ref().map(|p| p.ids.clone()).unwrap_or_default();
        if let Some((alive, energy, id)) = &mut a_plife {
            alive.bytes(&w.pred_alive.iter().map(|&a| a as u8).collect::<Vec<u8>>())?;
            energy.f32s(&w.pred_energy.iter().map(|&e| (e as f64 / 1e6) as f32).collect::<Vec<f32>>())?;
            id.i64s(&pred_ids.iter().zip(&w.pred_alive).map(|(&id, &on)| if on { id } else { -1 }).collect::<Vec<i64>>())?;
        }

        run.think();
        a_obs.f32s(&run.world.obs)?;
        a_act.f32s(&run.world.act)?;
        if let Some((obs, act, units)) = &mut a_pbrain {
            obs.f32s(&run.pred_obs)?;
            act.f32s(&run.pred_out)?;
            row.clear();
            for st in run.pred_states.chunks_exact(ps) {
                for &(at, len, _) in &pred_groups {
                    row.extend_from_slice(&st[at..at + len]);
                }
            }
            units.f32s(&row)?;
        }
        row.clear();
        for st in run.states.chunks_exact(s) {
            for &(at, len, _) in &groups {
                row.extend_from_slice(&st[at..at + len]);
            }
        }
        a_units.f32s(&row)?;

        // The bites are read before the dead are replaced, or a creature that
        // bites and is replaced in one tick would lose that bite.
        let bites: Vec<u8> = run.settle_with(|w| before.iter().enumerate().flat_map(|(i, &(g, b))| [(w.good_bites[i] - g) as u8, (w.bad_bites[i] - b) as u8]).collect());
        a_bites.bytes(&bites)?;
        if let Some(eco) = &run.eco {
            for i in 0..n {
                if eco.ids[i] != ids[i] && run.world.alive(i) {
                    l.lesion(&mut run.states[i * s..(i + 1) * s], &lesion);
                    born_tick.push(t as i64 + 1);
                    born_slot.push(i as i64);
                    born_id.push(eco.ids[i]);
                    born_parent.push(eco.parent_ids[i]);
                    born_state.extend_from_slice(&run.states[i * s..(i + 1) * s]);
                    born_genome.extend_from_slice(&run.genomes[i * genome_n..(i + 1) * genome_n]);
                }
            }
        }
        if let Some(pe) = &run.pred {
            for p in 0..pred_n {
                if pe.ids[p] != pred_ids[p] && run.world.pred_alive[p] {
                    pborn_tick.push(t as i64 + 1);
                    pborn_slot.push(p as i64);
                    pborn_id.push(pe.ids[p]);
                    pborn_parent.push(pe.parent_ids[p]);
                    pborn_state.extend_from_slice(&run.pred_states[p * ps..(p + 1) * ps]);
                    pborn_genome.extend_from_slice(&run.pred_genomes[p * pg..(p + 1) * pg]);
                }
            }
        }
    }
    if shots.contains(&ticks) {
        snapshot(&run.states, &mut a_weights, &mut scratch)?;
    }
    for a in [a_obs, a_units, a_act, a_energy, a_pos, a_heading, a_alive, a_bites, a_good, a_state0, a_genomes, a_weights, a_food_pos, a_food_type, a_food_left] {
        a.finish()?;
    }
    let nests = a_nest.is_some();
    if let Some((carried, nest)) = a_nest {
        carried.finish()?;
        nest.finish()?;
    }
    if let Some((pos, rest)) = a_pred {
        pos.finish()?;
        rest.finish()?;
    }
    if let Some((obs, act, units)) = a_pbrain {
        obs.finish()?;
        act.finish()?;
        units.finish()?;
    }
    let pred_births = pborn_tick.len();
    if let Some((alive, energy, id)) = a_plife {
        alive.finish()?;
        energy.finish()?;
        id.finish()?;
        for (name, values) in [("pred_birth_tick", &pborn_tick), ("pred_birth_slot", &pborn_slot), ("pred_birth_id", &pborn_id), ("pred_birth_parent", &pborn_parent)] {
            let mut a = Npy::create(out, name, "<i8", &[pred_births])?;
            a.i64s(values)?;
            a.finish()?;
        }
        for (name, values, width) in [("pred_birth_state", &pborn_state, ps), ("pred_birth_genome", &pborn_genome, pg)] {
            let mut a = Npy::create(out, name, f, &[pred_births, width])?;
            a.f32s(values)?;
            a.finish()?;
        }
    }
    let births = born_tick.len();
    if let Some(a) = a_id {
        a.finish()?;
        for (name, values) in [("birth_tick", &born_tick), ("birth_slot", &born_slot), ("birth_id", &born_id), ("birth_parent", &born_parent)] {
            let mut a = Npy::create(out, name, "<i8", &[births])?;
            a.i64s(values)?;
            a.finish()?;
        }
        for (name, values, width) in [("birth_state", &born_state, s), ("birth_genome", &born_genome, genome_n)] {
            let mut a = Npy::create(out, name, f, &[births, width])?;
            a.f32s(values)?;
            a.finish()?;
        }
    }

    // The life against the run's own log of this generation, if it has one.
    let stats = run.stats((0.0, 0.0), None, None);
    let logged = runner::logged_life(dir, seed, run.gen).ok().flatten();
    let lived = runner::life_of(&run);
    let matches = match (&logged, &lesion) {
        (Some(log), Lesion::None) => Some(runner::same_life(log, &lived)),
        _ => None,
    };
    if matches == Some(false) {
        return Err(format!("the recorded life does not match the run's log of generation {}: survivors, good bites, bad bites and foraging are {lived:?} here and {:?} in the log. Was the run made by another engine version?", run.gen, logged.unwrap()));
    }

    let obs_names: Vec<String> = (0..obs_n).map(|i| run.world.body.layout.label(i)).collect();
    let group_rows: Vec<Value> = l.groups.iter().enumerate().map(|(gi, g)| {
        let units_start = g.act.and_then(|at| groups.iter().find(|x| x.0 == at).map(|x| x.2));
        json!({ "index": gi, "name": g.name, "len": g.len, "units_start": units_start, "state_offset": g.act, "gain_offset": g.gain })
    }).collect();
    let matrix_rows: Vec<Value> = l.matrices.iter().map(|m| {
        let weights_start = moving.iter().find(|x| x.0 == m.offset).map(|x| x.2);
        json!({ "name": m.name, "rows": m.rows, "cols": m.cols, "src": l.groups[m.src].name, "src_start": m.src_start, "dst": l.groups[m.dst].name, "state_offset": m.offset, "rate_offset": m.eta, "changes_in_life": weights_start.is_some(), "weights_start": weights_start })
    }).collect();
    let who = if ecological { "slot" } else { "creature" };
    let mut arrays = vec![
        array("obs", "float32", &[ticks, n, obs_n], "what each creature sensed at each tick. Columns are named in obs_names"),
        array("units", "float32", &[ticks, n, units_n], "activity of every unit inside the brain after it thought about that tick's senses. Groups sit side by side, see groups[].units_start"),
        array("act", "float32", &[ticks, n, ACT], "the action chosen: turn, thrust, bite"),
        array("energy", "float32", &[ticks, n], "energy held when sensing"),
        array("pos", "float32", &[ticks, n, 2], "x and y when sensing. The world wraps"),
        array("heading", "float32", &[ticks, n, 2], "unit vector of the heading when sensing"),
        array("alive", "uint8", &[ticks, n], &format!("1 while the {who} holds a living creature. Rows of a dead creature mean nothing")),
        array("bites", "uint8", &[ticks, n, 2], "good bites and bad bites taken in that tick, after acting"),
        array("good_food", "uint8", &[ticks], "the food type that pays at each tick"),
        array("state0", "float32", &[n, s], if ecological { "every weight, bias and rule parameter of each brain when the recording starts, after any lesion. Creatures born later are in birth_state" } else { "every weight, bias and rule parameter of each brain at birth, after any lesion. See matrices[].state_offset. A matrix is stored column by column" }),
        array("genomes", "float32", &[n, genome_n], "the genome each brain was developed from"),
        array("weights", "float32", &[shots.len(), n, moving_n], "the weights that change during life, at the ticks in weight_ticks. See matrices[].weights_start"),
        array("food_pos", "float32", &[ticks, food_n, 2], "x and y of every food item when the creatures sensed"),
        array("food_type", "uint8", &[ticks, food_n], "the type of each food item, which is the cue it shows"),
        array("food_left", "uint8", &[ticks, food_n], "bites left in each food item. 0 is an item used up and waiting to grow again, which cannot be seen"),
    ];
    if pred_n > 0 {
        arrays.push(array("pred_pos", "float32", &[ticks, pred_n, 2], "x and y of every predator when the creatures sensed"));
        arrays.push(array("pred_rest", "uint8", &[ticks, pred_n], "1 while a predator rests after a catch"));
    }
    if brained {
        arrays.push(array("pred_obs", "float32", &[ticks, pred_n, obs_n], "what each predator sensed at each tick, in the columns of obs_names. Prey show on the rays for other creatures"));
        arrays.push(array("pred_act", "float32", &[ticks, pred_n, ACT], "what each predator's brain chose: turn, thrust, and a third value that is not used"));
        arrays.push(array("pred_units", "float32", &[ticks, pred_n, pred_units_n], "activity of every unit inside each predator's brain. Groups sit side by side, see predator_brain.groups[].units_start"));
        arrays.push(array("pred_state0", "float32", &[pred_n, ps], "every weight and parameter of each predator's brain when the recording starts. See predator_brain.matrices[].state_offset"));
        arrays.push(array("pred_genomes", "float32", &[pred_n, pg], "the genome each predator's brain was developed from"));
    }
    if living {
        arrays.push(array("pred_alive", "uint8", &[ticks, pred_n], "1 while the slot holds a living predator. Rows of an empty slot mean nothing"));
        arrays.push(array("pred_energy", "float32", &[ticks, pred_n], "energy each predator held when sensing"));
        arrays.push(array("pred_id", "int64", &[ticks, pred_n], "the identity of the predator in each slot, or -1 for an empty slot"));
        arrays.push(array("pred_birth_tick", "int64", &[pred_births], "for each predator born during the recording, the first tick it senses"));
        arrays.push(array("pred_birth_slot", "int64", &[pred_births], "the slot it was born into"));
        arrays.push(array("pred_birth_id", "int64", &[pred_births], "its identity"));
        arrays.push(array("pred_birth_parent", "int64", &[pred_births], "the identity of its parent, or -1 for a newcomer"));
        arrays.push(array("pred_birth_state", "float32", &[pred_births, ps], "its brain at birth, laid out as pred_state0"));
        arrays.push(array("pred_birth_genome", "float32", &[pred_births, pg], "its genome"));
    }
    if ecological {
        arrays.push(array("id", "int64", &[ticks, n], "the identity of the creature in each slot, or -1 for an empty slot. A slot is used again after a death, so follow a creature by its id"));
        arrays.push(array("birth_tick", "int64", &[births], "for each creature born during the recording, the first tick it senses"));
        arrays.push(array("birth_slot", "int64", &[births], "the slot it was born into"));
        arrays.push(array("birth_id", "int64", &[births], "its identity"));
        arrays.push(array("birth_parent", "int64", &[births], "the identity of its parent"));
        arrays.push(array("birth_state", "float32", &[births, s], "its brain at birth, laid out as state0"));
        arrays.push(array("birth_genome", "float32", &[births, genome_n], "its genome"));
    }
    let tidy = |x: f64| (x * 1e6).round() / 1e6;
    let mut layout = json!({
        "format": FORMAT,
        "engine_version": ENGINE_VERSION,
        "run_dir": dir.display().to_string(),
        "config": cfg.name,
        "config_hash": run.hash.hex(),
        "seed": seed,
        "generation": run.gen,
        "mode": if ecological { "ecological" } else { "generational" },
        "checkpoint": checkpoint.display().to_string(),
        "lesion": if lesion == Lesion::None { "none" } else { o.lesion.as_str() },
        "brain": l.name,
        "ticks": ticks,
        "creatures": n,
        "food_items": food_n,
        "predators": pred_n,
        "predators_live_in_the_world": living,
        "predator_births": pred_births,
        "predator_brain": if brained {
            json!({
                "name": pl.name,
                "groups": pl.groups.iter().enumerate().map(|(gi, g)| json!({ "index": gi, "name": g.name, "len": g.len, "units_start": g.act.and_then(|at| pred_groups.iter().find(|x| x.0 == at).map(|x| x.2)), "state_offset": g.act, "gain_offset": g.gain })).collect::<Vec<Value>>(),
                "matrices": pl.matrices.iter().map(|m| json!({ "name": m.name, "rows": m.rows, "cols": m.cols, "src": pl.groups[m.src].name, "src_start": m.src_start, "dst": pl.groups[m.dst].name, "state_offset": m.offset, "rate_offset": m.eta })).collect::<Vec<Value>>(),
            })
        } else {
            Value::Null
        },
        "births": births,
        "diet": cfg.genome.diet,
        "world": { "size": cfg.world.size, "food_types": cfg.world.food_types, "regions": cfg.world.regions, "good_early_by_region": (0..cfg.world.regions as u8).map(|r| run.world.good_in(run.good_early, r)).collect::<Vec<u8>>(), "good_late_by_region": (0..cfg.world.regions as u8).map(|r| run.world.good_in(run.good_late, r)).collect::<Vec<u8>>() },
        "good_early": run.good_early,
        "good_late": run.good_late,
        "obs_names": obs_names,
        "act_names": ["turn", "thrust", "bite"],
        "groups": group_rows,
        "matrices": matrix_rows,
        "rates": l.rates,
        "weight_ticks": shots,
        "arrays": arrays,
        "lived": { "survivors": stats.survivors, "mean_good_bites": tidy(stats.mean_good_bites), "mean_bad_bites": tidy(stats.mean_bad_bites), "foraging": tidy(stats.foraging) },
        "matches_log": matches,
    });
    // A diet over three or four food types is one gene for each type, the
    // last genes of the genome in the order of the types.
    if cfg.diet_genes() > 1 {
        layout["diet_genes"] = json!(cfg.diet_genes());
    }
    // The three worlds that ask for an ability. Each is named only where
    // the run has it, so every other recording has the layout it always had.
    if cfg.world.food_hidden_ticks > 0 {
        layout["world"]["food_shown_ticks"] = json!(cfg.world.food_shown_ticks);
        layout["world"]["food_hidden_ticks"] = json!(cfg.world.food_hidden_ticks);
    }
    if cfg.world.held_ticks > 0 {
        layout["world"]["held_ticks"] = json!(cfg.world.held_ticks);
    }
    if cfg.world.pockets {
        layout["world"]["pockets"] = json!(true);
        layout["world"]["pocket_hand"] = json!(cfg.world.pocket_hand);
        layout["world"]["hand"] = json!(if run.world.hand > 0.0 { "left" } else { "right" });
    }
    if cfg.world.nest_sites > 0 {
        layout["world"]["nest_clear"] = json!(cfg.world.nest_clear);
        layout["world"]["nest_sites"] = run.world.sites.iter().map(|p| json!({ "x": p[0], "y": p[1] })).collect::<Vec<Value>>().into();
    }
    if cfg.world.walls > 0 || cfg.world.pockets {
        layout["world"]["wall_length"] = json!(cfg.world.wall_length);
        layout["world"]["walls"] = walls_at_start.iter().map(|w| json!({ "x": w[0], "y": w[1], "upright": w[2] != 0.0 })).collect::<Vec<Value>>().into();
    }
    if nests {
        layout["world"]["nest_radius"] = json!(cfg.world.nest_radius);
        if let Some(list) = layout["arrays"].as_array_mut() {
            list.push(array("carried", "float32", &[ticks, n], "energy a creature holds from its bites and has not brought home, when sensing"));
            list.push(array("nest", "float32", &[ticks, n, 2], "x and y of the home of the creature in each slot"));
        }
    }
    store::write_atomic(&out.join("layout.json"), serde_json::to_string_pretty(&layout).unwrap().as_bytes())?;
    let size: u64 = std::fs::read_dir(out).map(|d| d.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()).unwrap_or(0);
    let span = if ecological { "epoch" } else { "generation" };
    let check = match matches {
        Some(true) => format!("It matches the run's log of that {span} exactly."),
        _ if lesion != Lesion::None => "A lesioned life is not in the run's log, so there is nothing to check it against.".to_string(),
        _ => format!("The run did not log this {span} (it is the one after the last), so there is nothing to check it against."),
    };
    let extra = match (ecological, pred_n) {
        (true, _) => format!(", {births} born during it"),
        (false, 0) => String::new(),
        (false, p) => format!(", {p} predators"),
    };
    let text = format!(
        "recorded {span} {} of seed {seed}: {n} {}, {ticks} ticks, {} brain{}{extra}\n  {} alive at the end, {:.2} good bites and {:.2} bad bites a creature, foraging {:.2}\n  {check}\n  {} MB in {}\n  Read it with numpy.load, or with the evolving_minds Python package: Recording(\"{}\")",
        run.gen,
        if ecological { "slots" } else { "creatures" },
        l.name,
        if lesion == Lesion::None { String::new() } else { format!(", lesion {}", o.lesion) },
        stats.survivors,
        stats.mean_good_bites,
        stats.mean_bad_bites,
        stats.foraging,
        size / 1_000_000,
        out.display(),
        out.display()
    );
    let mut reply = layout;
    reply["out"] = json!(out.display().to_string());
    reply["bytes"] = json!(size);
    Ok((reply, text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use em_engine::config::Config;
    use em_engine::runner::Options;
    use std::path::PathBuf;

    /// An `.npy` file as (shape, bytes of data), read the way NumPy reads it.
    fn npy(path: &Path) -> (Vec<usize>, Vec<u8>) {
        let b = std::fs::read(path).unwrap();
        assert_eq!(&b[..8], b"\x93NUMPY\x01\x00", "{}", path.display());
        let head_len = u16::from_le_bytes([b[8], b[9]]) as usize;
        assert_eq!((10 + head_len) % 64, 0, "the data must start on a multiple of 64 bytes");
        let head = std::str::from_utf8(&b[10..10 + head_len]).unwrap();
        assert!(head.ends_with('\n') && head.contains("'fortran_order': False"));
        let shape = head.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
        (shape.split(',').filter_map(|d| d.trim().parse().ok()).collect(), b[10 + head_len..].to_vec())
    }

    fn files(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir).unwrap().flatten().map(|e| (e.file_name().to_string_lossy().to_string(), std::fs::read(e.path()).unwrap())).collect();
        v.sort();
        v
    }

    /// A recording is the run's own generation, has the shapes its layout
    /// states, repeats byte for byte, and with plasticity off the weights
    /// that change in life stand still.
    #[test]
    fn a_recording_is_the_runs_own_life_and_reads_as_numpy() {
        let cfg = Config::from_yaml(
            "
name: record-test
world: { size: [32, 32], food_count: 96, fixity: 0.5 }
population: 40
lifetime_ticks: 150
generations: 8
brain: { architecture: insect, max_hidden: 8 }
log: { checkpoint_every: 4, replay_every: 0 }
",
        )
        .unwrap();
        let base: PathBuf = std::env::temp_dir().join(format!("em-record-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = runner::run_all(cfg, &base.join("runs"), &[0], &Options { threads: 1, ..Default::default() }).unwrap().0;
        let opt = |lesion: &str| RecordOpt { generation: Some(4), lesion: lesion.into(), weights_every: 50 };
        let (a, b, c) = (base.join("a"), base.join("b"), base.join("c"));
        let (reply, _) = record(&dir, 0, &a, &opt("none")).unwrap();
        // Generation 4 was lived and logged by the run. The recording is it.
        assert_eq!(reply["matches_log"], true);
        assert_eq!(reply["generation"], 4);
        assert_eq!(reply["weight_ticks"], json!([0, 50, 100, 150]));
        for arr in reply["arrays"].as_array().unwrap() {
            let (shape, data) = npy(&a.join(arr["file"].as_str().unwrap()));
            let want: Vec<usize> = arr["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
            assert_eq!(shape, want, "{}", arr["name"]);
            let width = if arr["dtype"] == "float32" { 4 } else { 1 };
            assert_eq!(data.len(), want.iter().product::<usize>() * width, "{}", arr["name"]);
        }
        // Bites in the arrays add up to the bites in the summary.
        let (shape, bites) = npy(&a.join("bites.npy"));
        let good: usize = bites.chunks_exact(2).map(|p| p[0] as usize).sum();
        assert!((good as f64 / shape[1] as f64 - reply["lived"]["mean_good_bites"].as_f64().unwrap()).abs() < 1e-5);
        // The same again gives the same bytes.
        record(&dir, 0, &b, &opt("none")).unwrap();
        assert!(files(&a) == files(&b), "two recordings of one generation differ");
        // With plasticity off no weight moves, and there is no log to match.
        let (cut, _) = record(&dir, 0, &c, &opt("plasticity")).unwrap();
        assert_eq!(cut["matches_log"], Value::Null);
        let (shape, w) = npy(&c.join("weights.npy"));
        let one = shape[1] * shape[2] * 4;
        assert!(shape[0] == 4 && one > 0 && w.chunks_exact(one).all(|s| s == &w[..one]), "weights moved with plasticity off");
        let (_, moved) = npy(&a.join("weights.npy"));
        assert!(moved.chunks_exact(one).any(|s| s != &moved[..one]), "weights never moved in an intact life");
        // The latest checkpoint is the population after the last generation.
        let (last, _) = record(&dir, 0, &base.join("d"), &RecordOpt { generation: None, lesion: "none".into(), weights_every: 50 }).unwrap();
        assert_eq!((last["generation"].as_u64(), &last["matches_log"]), (Some(8), &Value::Null));
        assert!(record(&dir, 0, &base.join("e"), &opt("no-such-group")).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The hardest case: an ecological world with predators that have
    /// brains. The recorded epoch is the run's own, slots carry identities,
    /// and every creature born during it is written with its brain.
    #[test]
    fn an_ecological_epoch_with_evolving_predators_is_recorded() {
        let cfg = Config::from_yaml(
            "
name: record-eco-test
mode: ecological
world: { size: [32, 32], food_count: 120, fixity: 0.5 }
population: 96
lifetime_ticks: 200
generations: 9
brain: { architecture: recurrent, max_hidden: 8 }
body: { social_vision: true }
predators: { count: 4, evolved: true }
genome: { mutation_sigma: 0.05 }
ecology: { reproduce_at: 45, child_energy: 20, max_age: 500 }
log: { checkpoint_every: 3, replay_every: 0 }
",
        )
        .unwrap();
        let base: PathBuf = std::env::temp_dir().join(format!("em-record-eco-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = runner::run_all(cfg, &base.join("runs"), &[0], &Options { threads: 1, ..Default::default() }).unwrap().0;
        let opt = RecordOpt { generation: Some(6), lesion: "none".into(), weights_every: 100 };
        let (a, b) = (base.join("a"), base.join("b"));
        let (reply, _) = record(&dir, 0, &a, &opt).unwrap();
        assert_eq!(reply["matches_log"], true, "epoch 6 was lived and logged by the run");
        assert_eq!((reply["mode"].as_str(), reply["predators"].as_u64(), reply["food_items"].as_u64()), (Some("ecological"), Some(4), Some(120)));
        let ints = |name: &str| -> (Vec<usize>, Vec<i64>) {
            let (shape, data) = npy(&a.join(format!("{name}.npy")));
            (shape, data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let (shape, ids) = ints("id");
        assert_eq!(shape, vec![200, 96]);
        let births = reply["births"].as_u64().unwrap() as usize;
        assert!(births > 0, "nobody was born in the recorded epoch, so the test shows nothing");
        let (_, ticks) = ints("birth_tick");
        let (_, slots) = ints("birth_slot");
        let (_, born) = ints("birth_id");
        assert_eq!((ticks.len(), slots.len(), born.len()), (births, births, births));
        // A newborn holds its slot from the first tick it senses.
        for k in 0..births {
            if (ticks[k] as usize) < 200 {
                assert_eq!(ids[ticks[k] as usize * 96 + slots[k] as usize], born[k], "birth {k}");
            }
        }
        let state_len = reply["arrays"].as_array().unwrap().iter().find(|x| x["name"] == "state0").unwrap()["shape"][1].as_u64().unwrap() as usize;
        assert_eq!(npy(&a.join("birth_state.npy")).0, vec![births, state_len]);
        assert_eq!(npy(&a.join("pred_pos.npy")).0, vec![200, 4, 2]);
        assert_eq!(npy(&a.join("food_pos.npy")).0, vec![200, 120, 2]);
        // Predators with brains are recorded like the prey. These are bred
        // between epochs and share the prey's brain.
        let obs_n = reply["obs_names"].as_array().unwrap().len();
        assert_eq!((reply["predator_brain"]["name"].as_str(), reply["predators_live_in_the_world"].as_bool()), (Some("recurrent"), Some(false)));
        assert_eq!(npy(&a.join("pred_obs.npy")).0, vec![200, 4, obs_n]);
        assert_eq!(npy(&a.join("pred_units.npy")).0, vec![200, 4, 8]);
        assert_eq!(npy(&a.join("pred_state0.npy")).0, vec![4, state_len]);
        assert!(!a.join("pred_alive.npy").exists());
        record(&dir, 0, &b, &opt).unwrap();
        assert!(files(&a) == files(&b), "two recordings of one epoch differ");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Every bite of an ecological epoch is in the recording, those of a
    /// creature that bites, dies and is replaced within one tick included.
    #[test]
    fn a_bite_in_a_creatures_last_tick_is_recorded_when_its_slot_is_filled_again() {
        let cfg = Config::from_yaml(
            "
name: record-last-bite-test
mode: ecological
world: { size: [32, 32], food_count: 500, regrow_ticks: 20, fixity: 1.0 }
population: 48
lifetime_ticks: 200
generations: 9
brain: { architecture: reflex }
ecology: { reproduce_at: 40, child_energy: 20, max_age: 150 }
log: { checkpoint_every: 3, replay_every: 0 }
",
        )
        .unwrap();
        let base: PathBuf = std::env::temp_dir().join(format!("em-record-last-bite-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = runner::run_all(cfg, &base.join("runs"), &[0], &Options { threads: 1, ..Default::default() }).unwrap().0;
        let out = base.join("rec");
        record(&dir, 0, &out, &RecordOpt { generation: Some(6), lesion: "none".into(), weights_every: 200 }).unwrap();
        let (shape, bites) = npy(&out.join("bites.npy"));
        let (ticks, n) = (shape[0], shape[1]);
        let recorded = [0, 1].map(|k| bites.iter().skip(k).step_by(2).map(|&b| b as u64).sum::<u64>());

        // The same epoch lived beside it. The world counts every bite, and
        // the slots hold what is left of them when the dead are replaced.
        let (mut run, _) = runner::at_checkpoint(&dir, 0, Some(6)).unwrap();
        run.begin_generation();
        let mut last = 0;
        for t in 0..ticks {
            let ids = run.eco.as_ref().unwrap().ids.clone();
            let before = run.world.eaten;
            let held: Vec<u32> = (0..n).map(|i| run.world.good_bites[i] + run.world.bad_bites[i]).collect();
            run.think();
            run.settle();
            let taken: u64 = (0..2).map(|k| run.world.eaten[k] - before[k]).sum();
            let kept: u64 = (0..n).filter(|&i| run.eco.as_ref().unwrap().ids[i] == ids[i]).map(|i| (run.world.good_bites[i] + run.world.bad_bites[i] - held[i]) as u64).sum();
            last += taken - kept;
            let row: u64 = bites[t * n * 2..(t + 1) * n * 2].iter().map(|&b| b as u64).sum();
            assert_eq!(row, taken, "bites of tick {t}");
        }
        assert!(last > 0, "no creature bit in the tick it was replaced in, so the test shows nothing");
        assert_eq!(recorded, run.world.eaten, "good and bad bites of the epoch");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Predators that live in the world are a second population: recorded
    /// with their energy, identity and births, read by `em openness` from
    /// their own lineage, and left out of the test lives of `em niches`.
    #[test]
    fn predators_that_live_in_the_world_are_recorded_and_have_a_lineage() {
        let cfg = Config::from_yaml(
            "
name: record-living-test
mode: ecological
world: { size: [32, 32], food_count: 140, regrow_ticks: 50 }
population: 128
lifetime_ticks: 200
generations: 9
ecology: { reproduce_at: 45, child_energy: 20, max_age: 500 }
body: { social_vision: true }
predators: { count: 6, range: 8, living: { slots: 24, architecture: reflex, start_energy: 20, catch_energy: 12, reproduce_at: 30, child_energy: 14 } }
brain: { architecture: recurrent, max_hidden: 6 }
genome: { mutation_sigma: 0.05 }
log: { checkpoint_every: 3, replay_every: 0 }
",
        )
        .unwrap();
        let base: PathBuf = std::env::temp_dir().join(format!("em-record-living-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = runner::run_all(cfg.clone(), &base.join("runs"), &[0], &Options { threads: 1, ..Default::default() }).unwrap().0;
        let out = base.join("rec");
        let (reply, _) = record(&dir, 0, &out, &RecordOpt { generation: Some(6), lesion: "none".into(), weights_every: 100 }).unwrap();
        assert_eq!(reply["matches_log"], true, "epoch 6 with living predators equals its log");
        assert_eq!((reply["predators"].as_u64(), reply["predators_live_in_the_world"].as_bool(), reply["predator_brain"]["name"].as_str()), (Some(24), Some(true), Some("reflex")));
        let ints = |name: &str| -> Vec<i64> { npy(&out.join(format!("{name}.npy"))).1.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect() };
        let floats = |name: &str| -> Vec<f32> { npy(&out.join(format!("{name}.npy"))).1.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let (shape, alive) = npy(&out.join("pred_alive.npy"));
        assert_eq!(shape, vec![200, 24]);
        let (energy, ids) = (floats("pred_energy"), ints("pred_id"));
        // A slot is empty exactly where it has no identity and no energy.
        for k in 0..200 * 24 {
            assert_eq!(alive[k] == 1, ids[k] >= 0, "slot {k}");
            assert_eq!(alive[k] == 1, energy[k] > 0.0, "slot {k}");
        }
        assert!(alive.iter().any(|&a| a == 1) && alive.iter().any(|&a| a == 0));
        // A newborn predator holds its slot from the first tick it senses.
        let births = reply["predator_births"].as_u64().unwrap() as usize;
        let (ticks, slots, born) = (ints("pred_birth_tick"), ints("pred_birth_slot"), ints("pred_birth_id"));
        assert_eq!((ticks.len(), slots.len(), born.len()), (births, births, births));
        for k in 0..births {
            if (ticks[k] as usize) < 200 {
                assert_eq!(ids[ticks[k] as usize * 24 + slots[k] as usize], born[k], "predator birth {k}");
            }
        }
        let width = |name: &str| reply["arrays"].as_array().unwrap().iter().find(|x| x["name"] == name).unwrap()["shape"][1].as_u64().unwrap() as usize;
        assert_eq!(npy(&out.join("pred_birth_state.npy")).0, vec![births, width("pred_state0")]);
        assert_ne!(width("pred_genomes"), width("genomes"), "a genome of their own");

        // The predators' own lineage, read by em openness and held to the
        // numbers of predators the run logged.
        let o = crate::openness::OpennessOpt { seed: Some(0), seeds: None, window: Some(2), relive: false, threads: 1, quiet: true };
        let (v, text) = crate::openness::openness(&dir, &o).unwrap();
        let p = &v["seeds"][0]["predators"];
        assert_eq!(p["lineage"], "predators.compact");
        let logged = store::read_cols(&runner::seed_dir(&dir, 0).join("generations.parquet"), &["predators_alive", "predator_births"]).unwrap();
        let series = |key: &str| p["series"][key].as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect::<Vec<f64>>();
        assert_eq!(series("alive"), logged[0]);
        // Founders, the births the log counted, and any newcomers.
        assert!(p["creatures"].as_f64().unwrap() >= 6.0 + logged[1].iter().sum::<f64>());
        for (g, n) in series("persistent").iter().enumerate() {
            assert!(*n <= logged[0][g], "epoch {g}: {n} lasting of {} alive", logged[0][g]);
        }
        assert!(text.contains("predators:") && v["summary"][0]["predators"]["alive_mean"].as_f64().unwrap() >= 1.0);
        // The same run stopped early is read too, both populations.
        let (part, _) = runner::run_all(cfg, &base.join("part"), &[0], &Options { threads: 1, stop_at: Some(6), ..Default::default() }).unwrap();
        let (early, _) = crate::openness::openness(&part, &o).unwrap();
        assert_eq!(early["seeds"][0]["predators"]["series"]["alive"].as_array().unwrap().len(), 6);
        assert_eq!(early["seeds"][0]["predators"]["series"]["alive"].as_array().unwrap()[..6], p["series"]["alive"].as_array().unwrap()[..6]);
        // Test lives of em niches have no predators in them.
        let (n, _) = crate::niches::niches(&dir, &crate::niches::NichesOpt { seed: Some(0), generation: None, lives: 1, threads: 1, lines: None }).unwrap();
        assert!(n["seeds"][0]["creatures"].as_u64().unwrap() > 0);
        let _ = std::fs::remove_dir_all(&base);
    }
}
