//! Everything that touches disk: journals, checkpoints, replays, Parquet.
//!
//! Every format here is written byte by byte by this file (or, for Parquet,
//! by a pinned pure-Rust writer with fixed settings). No timestamps, host
//! names or map orderings get in, so the same run gives the same bytes.

use crate::config::{self, Config, ConfigHash, ENGINE_VERSION};
use crate::evolve::{GenRow, LineageRow, Run};
use crate::key::hash64;
use parquet::basic::Compression;
use parquet::data_type::{ByteArray, ByteArrayType, DoubleType, Int64Type};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub type Res<T> = Result<T, String>;

pub fn err<T>(what: impl std::fmt::Display, e: impl std::fmt::Display) -> Res<T> {
    Err(format!("{what}: {e}"))
}

/// Write a file so that a crash never leaves half of it behind.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Res<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes).or_else(|e| err(tmp.display(), e))?;
    fs::rename(&tmp, path).or_else(|e| err(path.display(), e))
}

// ---- little-endian byte buffers ----

#[derive(Default)]
pub struct Out(pub Vec<u8>);

impl Out {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn bytes(&mut self, v: &[u8]) {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
    }
    pub fn f32s(&mut self, v: &[f32]) {
        self.u64(v.len() as u64);
        for x in v {
            self.0.extend_from_slice(&x.to_bits().to_le_bytes());
        }
    }
    pub fn u32s(&mut self, v: &[u32]) {
        self.u64(v.len() as u64);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    pub fn u64s(&mut self, v: &[u64]) {
        self.u64(v.len() as u64);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    /// Append a hash of everything so far, so damage is noticed on load.
    pub fn seal(mut self) -> Vec<u8> {
        let h = hash64(&self.0);
        self.u64(h);
        self.0
    }
}

pub struct In<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> In<'a> {
    /// Read plain bytes that carry no magic and no hash of their own.
    pub fn raw(b: &'a [u8]) -> In<'a> {
        In { b, at: 0 }
    }

    /// Check the trailing hash and the magic, then read from after the magic.
    pub fn open(b: &'a [u8], magic: &[u8]) -> Res<In<'a>> {
        if b.len() < magic.len() + 8 || &b[..magic.len()] != magic {
            return Err("not a file of the expected kind".into());
        }
        let (body, tail) = b.split_at(b.len() - 8);
        if hash64(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
            return Err("file is damaged (hash mismatch)".into());
        }
        Ok(In { b: body, at: magic.len() })
    }
    pub fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let s = self.b.get(self.at..self.at + n).ok_or("file is truncated")?;
        self.at += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> Res<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn bytes(&mut self) -> Res<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }
    pub fn f32s(&mut self) -> Res<Vec<f32>> {
        let n = self.u64()? as usize;
        Ok(self.take(n * 4)?.chunks_exact(4).map(|c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap()))).collect())
    }
    pub fn u32s(&mut self) -> Res<Vec<u32>> {
        let n = self.u64()? as usize;
        Ok(self.take(n * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    pub fn u64s(&mut self) -> Res<Vec<u64>> {
        let n = self.u64()? as usize;
        Ok(self.take(n * 8)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

// ---- journals: append-only rows, turned into Parquet at each checkpoint ----

/// Fields of a generation row in every run. A run that asks for the homing
/// probe, or for an option with measures of its own, writes more, so every
/// other run keeps the files it always had.
const GEN_FIELDS: usize = 23;

/// Which fields a generation row of a config has beyond the 23 of every
/// run: the homing score, then the optional measures by their index in
/// `GenRow::extra`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GenLayout {
    pub homing: bool,
    pub extra: Vec<usize>,
}

impl GenLayout {
    pub fn fields(&self) -> usize {
        GEN_FIELDS + self.homing as usize + self.extra.len()
    }
}

/// The fields a generation row of this config has.
pub fn gen_fields(cfg: &Config) -> GenLayout {
    use crate::evolve::extra;
    let mut more = Vec::new();
    if cfg.genome.diet && cfg.world.food_types == 2 {
        more.extend([extra::DIET_MEAN, extra::DIET_SPREAD]);
    } else if cfg.genome.diet {
        more.push(extra::DIET_SPREAD);
        more.extend((0..cfg.world.food_types).map(|k| extra::DIET_SHARE_0 + k));
    }
    if cfg.predators.living.is_some() {
        more.extend([extra::PRED_POPULATION, extra::PRED_BIRTHS, extra::PRED_DEATHS, extra::PRED_ENERGY]);
    }
    if crate::brain::grow::grows(&cfg.brain.architecture) {
        more.extend([extra::UNITS_MEAN, extra::UNITS_MAX]);
    }
    if cfg.counts_crossings() {
        more.extend([extra::REGION_CROSSINGS, extra::REGION_HELD]);
    }
    if cfg.world.walls > 0 || cfg.world.pockets {
        more.push(extra::WALL_BUMPS);
    }
    if cfg.world.nest_radius > 0.0 {
        more.push(extra::NEST_BANKED);
    }
    if cfg.log.probe_controls && cfg.wants_probe("detour") {
        more.extend([extra::DETOUR_OPEN_SUCCESS, extra::DETOUR_EFFICIENCY]);
    }
    if cfg.log.probe_controls && cfg.wants_probe("homing") {
        more.extend([extra::HOMING_SUCCESS, extra::HOMING_OUTBOUND]);
    }
    if cfg.wants_probe("detour2") {
        more.extend([extra::DETOUR2_INDEX, extra::DETOUR2_FOUND, extra::DETOUR2_SUCCESS]);
    }
    if cfg.wants_probe("homing2") {
        more.extend([extra::HOMING2_INDEX, extra::HOMING2_SHARE, extra::HOMING2_SUCCESS, extra::HOMING2_OUTBOUND]);
    }
    if cfg.wants_probe("side") {
        more.extend([extra::SIDE_INDEX, extra::SIDE_DELAY, extra::SIDE_DELAY + 1, extra::SIDE_DELAY + 2, extra::SIDE_DELAY + 3, extra::SIDE_OTHER, extra::SIDE_MOVED]);
    }
    if cfg.log.reversal_before_swap {
        more.push(extra::REVERSAL_BEFORE_SWAP);
    }
    if cfg.log.hidden_bites {
        more.push(extra::HIDDEN_BITES);
    }
    if cfg.log.nest_near_bites {
        more.push(extra::NEST_NEAR);
    }
    GenLayout { homing: cfg.wants_probe("homing"), extra: more }
}
const LIN_FIELDS: usize = 7;

fn gen_bits(r: &GenRow, layout: &GenLayout) -> Vec<u64> {
    let mut v = gen_base(r).to_vec();
    if layout.homing {
        v.push(r.homing_index_mean.to_bits());
    }
    v.extend(layout.extra.iter().map(|&k| r.extra[k].to_bits()));
    v
}

fn gen_base(r: &GenRow) -> [u64; GEN_FIELDS] {
    [
        r.generation as u64, r.population as u64, r.survivors as u64, r.mean_energy.to_bits(), r.max_energy.to_bits(),
        r.foraging.to_bits(), r.mean_good_bites.to_bits(), r.mean_bad_bites.to_bits(), r.good_early as u64, r.good_late as u64,
        r.energy_gained.to_bits(), r.energy_spent.to_bits(), r.neurons_used.to_bits(), r.synapses_used.to_bits(),
        r.learning_index_mean.to_bits(), r.learning_index_median.to_bits(), r.learning_shift_mean.to_bits(), r.innate_bias_mean.to_bits(),
        r.memory_index_mean.to_bits(), r.reversal_index_mean.to_bits(), r.detour_success_mean.to_bits(),
        r.caught.to_bits(), r.neighbours.to_bits(),
    ]
}

fn gen_from(b: &[u64], layout: &GenLayout) -> GenRow {
    let f = f64::from_bits;
    let mut more = [f64::NAN; crate::evolve::EXTRA];
    for (at, &k) in layout.extra.iter().enumerate() {
        more[k] = f(b[GEN_FIELDS + layout.homing as usize + at]);
    }
    GenRow {
        generation: b[0] as i64, population: b[1] as i64, survivors: b[2] as i64, mean_energy: f(b[3]), max_energy: f(b[4]),
        foraging: f(b[5]), mean_good_bites: f(b[6]), mean_bad_bites: f(b[7]), good_early: b[8] as i64, good_late: b[9] as i64,
        energy_gained: f(b[10]), energy_spent: f(b[11]), neurons_used: f(b[12]), synapses_used: f(b[13]),
        learning_index_mean: f(b[14]), learning_index_median: f(b[15]), learning_shift_mean: f(b[16]), innate_bias_mean: f(b[17]),
        memory_index_mean: f(b[18]), reversal_index_mean: f(b[19]), detour_success_mean: f(b[20]),
        caught: f(b[21]), neighbours: f(b[22]),
        homing_index_mean: if layout.homing { f(b[GEN_FIELDS]) } else { f64::NAN },
        extra: more,
    }
}

fn lin_bits(r: &LineageRow) -> [u64; LIN_FIELDS] {
    [r.id as u64, r.parent_id as u64, r.generation as u64, r.birth_tick as u64, r.death_tick as u64, r.genome_hash as u64, r.final_energy.to_bits()]
}

fn lin_from(b: &[u64]) -> LineageRow {
    LineageRow { id: b[0] as i64, parent_id: b[1] as i64, generation: b[2] as i64, birth_tick: b[3] as i64, death_tick: b[4] as i64, genome_hash: b[5] as i64, final_energy: f64::from_bits(b[6]) }
}

pub struct Journal {
    path: PathBuf,
    file: File,
    fields: usize,
    pub rows: u64,
    buf: Vec<u8>,
}

impl Journal {
    /// Open a journal and cut it back to `rows` rows (0 starts it afresh).
    pub fn open(path: &Path, fields: usize, rows: u64) -> Res<Journal> {
        let file = OpenOptions::new().create(true).read(true).append(true).open(path).or_else(|e| err(path.display(), e))?;
        let len = file.metadata().or_else(|e| err(path.display(), e))?.len();
        let want = rows * fields as u64 * 8;
        if len < want {
            return Err(format!("{}: shorter than its checkpoint says", path.display()));
        }
        file.set_len(want).or_else(|e| err(path.display(), e))?;
        Ok(Journal { path: path.to_path_buf(), file, fields, rows, buf: Vec::new() })
    }
    fn push(&mut self, bits: &[u64]) {
        for b in bits {
            self.buf.extend_from_slice(&b.to_le_bytes());
        }
        self.rows += 1;
    }
    pub fn flush(&mut self) -> Res<()> {
        self.file.write_all(&self.buf).or_else(|e| err(self.path.display(), e))?;
        self.buf.clear();
        Ok(())
    }
    fn read(&self) -> Res<Vec<u64>> {
        let mut bytes = Vec::new();
        File::open(&self.path).and_then(|mut f| f.read_to_end(&mut bytes)).or_else(|e| err(self.path.display(), e))?;
        bytes.truncate(self.rows as usize * self.fields * 8);
        Ok(bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

pub struct Journals {
    pub gens: Journal,
    pub lineage: Journal,
    layout: GenLayout,
}

impl Journals {
    pub fn open(dir: &Path, layout: GenLayout, gen_rows: u64, lineage_rows: u64) -> Res<Journals> {
        Ok(Journals { gens: Journal::open(&dir.join("generations.journal"), layout.fields(), gen_rows)?, lineage: Journal::open(&dir.join("lineage.journal"), LIN_FIELDS, lineage_rows)?, layout })
    }
    pub fn add(&mut self, row: &GenRow, lineage: &[LineageRow]) -> Res<()> {
        self.gens.push(&gen_bits(row, &self.layout));
        for l in lineage {
            self.lineage.push(&lin_bits(l));
        }
        self.gens.flush()?;
        self.lineage.flush()
    }
    pub fn gen_rows(&self) -> Res<Vec<GenRow>> {
        Ok(self.gens.read()?.chunks_exact(self.gens.fields).map(|b| gen_from(b, &self.layout)).collect())
    }
    pub fn lineage_rows(&self) -> Res<Vec<LineageRow>> {
        Ok(self.lineage.read()?.chunks_exact(LIN_FIELDS).map(lin_from).collect())
    }
    pub fn remove(self) {
        let _ = fs::remove_file(&self.gens.path);
        let _ = fs::remove_file(&self.lineage.path);
    }
}

// ---- Parquet ----

pub enum Col<'a> {
    I64(&'a str, Vec<i64>),
    F64(&'a str, Vec<f64>),
    /// NaN is written as null.
    F64Opt(&'a str, Vec<f64>),
    Str(&'a str, Vec<String>),
}

pub fn write_parquet(path: &Path, cols: Vec<Col>) -> Res<()> {
    let p = |e: parquet::errors::ParquetError| format!("{}: {e}", path.display());
    let mut schema = String::from("message schema {\n");
    for c in &cols {
        schema += &match c {
            Col::I64(n, _) => format!("  REQUIRED INT64 {n};\n"),
            Col::F64(n, _) => format!("  REQUIRED DOUBLE {n};\n"),
            Col::F64Opt(n, _) => format!("  OPTIONAL DOUBLE {n};\n"),
            Col::Str(n, _) => format!("  REQUIRED BYTE_ARRAY {n} (UTF8);\n"),
        };
    }
    schema += "}";
    let schema = Arc::new(parse_message_type(&schema).map_err(p)?);
    let props = WriterProperties::builder().set_compression(Compression::SNAPPY).set_created_by(config::version()).build();
    let tmp = path.with_extension("tmp");
    let file = File::create(&tmp).or_else(|e| err(tmp.display(), e))?;
    let mut w = SerializedFileWriter::new(file, schema, Arc::new(props)).map_err(p)?;
    let mut rg = w.next_row_group().map_err(p)?;
    for c in &cols {
        let mut col = rg.next_column().map_err(p)?.ok_or("parquet: column count mismatch")?;
        match c {
            Col::I64(_, v) => col.typed::<Int64Type>().write_batch(v, None, None),
            Col::F64(_, v) => col.typed::<DoubleType>().write_batch(v, None, None),
            Col::F64Opt(_, v) => {
                let def: Vec<i16> = v.iter().map(|x| !x.is_nan() as i16).collect();
                let vals: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
                col.typed::<DoubleType>().write_batch(&vals, Some(&def), None)
            }
            Col::Str(_, v) => {
                let vals: Vec<ByteArray> = v.iter().map(|s| ByteArray::from(s.as_str())).collect();
                col.typed::<ByteArrayType>().write_batch(&vals, None, None)
            }
        }
        .map_err(p)?;
        col.close().map_err(p)?;
    }
    rg.close().map_err(p)?;
    w.close().map_err(p)?;
    fs::rename(&tmp, path).or_else(|e| err(path.display(), e))
}

pub fn write_generations(path: &Path, cfg: &Config, hash: &ConfigHash, seed: u32, rows: &[GenRow]) -> Res<()> {
    let n = rows.len();
    let i = |f: fn(&GenRow) -> i64| rows.iter().map(f).collect::<Vec<_>>();
    let f = |f: fn(&GenRow) -> f64| rows.iter().map(f).collect::<Vec<_>>();
    let mut cols = vec![
            Col::Str("run", vec![cfg.name.clone(); n]),
            Col::Str("config_hash", vec![hash.hex(); n]),
            Col::I64("seed", vec![seed as i64; n]),
            Col::I64("generation", i(|r| r.generation)),
            Col::I64("population", i(|r| r.population)),
            Col::I64("survivors", i(|r| r.survivors)),
            Col::F64("mean_energy", f(|r| r.mean_energy)),
            Col::F64("max_energy", f(|r| r.max_energy)),
            Col::F64("foraging", f(|r| r.foraging)),
            Col::F64("mean_good_bites", f(|r| r.mean_good_bites)),
            Col::F64("mean_bad_bites", f(|r| r.mean_bad_bites)),
            Col::I64("good_type_early", i(|r| r.good_early)),
            Col::I64("good_type_late", i(|r| r.good_late)),
            Col::F64("energy_gained", f(|r| r.energy_gained)),
            Col::F64("energy_spent", f(|r| r.energy_spent)),
            Col::F64("neurons_used", f(|r| r.neurons_used)),
            Col::F64("synapses_used", f(|r| r.synapses_used)),
            Col::F64("caught", f(|r| r.caught)),
            Col::F64("neighbours", f(|r| r.neighbours)),
            Col::F64Opt("learning_index_mean", f(|r| r.learning_index_mean)),
            Col::F64Opt("learning_index_median", f(|r| r.learning_index_median)),
            Col::F64Opt("learning_shift_mean", f(|r| r.learning_shift_mean)),
            Col::F64Opt("innate_bias_mean", f(|r| r.innate_bias_mean)),
            Col::F64Opt("memory_index_mean", f(|r| r.memory_index_mean)),
            Col::F64Opt("reversal_index_mean", f(|r| r.reversal_index_mean)),
            Col::F64Opt("detour_success_mean", f(|r| r.detour_success_mean)),
    ];
    // Only a run that asks for the homing probe has this column.
    if cfg.wants_probe("homing") {
        cols.push(Col::F64Opt("homing_index_mean", f(|r| r.homing_index_mean)));
    }
    // Measures of options that only some runs turn on.
    for k in gen_fields(cfg).extra {
        cols.push(Col::F64Opt(crate::evolve::extra::NAMES[k], rows.iter().map(|r| r.extra[k]).collect()));
    }
    write_parquet(path, cols)
}

pub fn write_lineage(path: &Path, seed: u32, rows: &[LineageRow]) -> Res<()> {
    let i = |f: fn(&LineageRow) -> i64| rows.iter().map(f).collect::<Vec<_>>();
    write_parquet(
        path,
        vec![
            Col::I64("seed", vec![seed as i64; rows.len()]),
            Col::I64("id", i(|r| r.id)),
            Col::I64("parent_id", i(|r| r.parent_id)),
            Col::I64("generation", i(|r| r.generation)),
            Col::I64("birth_tick", i(|r| r.birth_tick)),
            Col::I64("death_tick", i(|r| r.death_tick)),
            Col::I64("genome_hash", i(|r| r.genome_hash)),
            Col::F64("final_energy", rows.iter().map(|r| r.final_energy).collect()),
        ],
    )
}

// ---- checkpoints ----

const CKPT_MAGIC: &[u8] = b"EMCK\x01";
const REPLAY_MAGIC: &[u8] = b"EMRP\x01";

/// The state at the start of a generation. Brain states are not stored:
/// at a generation boundary they are exactly `develop(genome, key)`.
pub struct Checkpoint {
    pub gen: u32,
    pub good_early: u8,
    pub good_late: u8,
    pub gen_rows: u64,
    pub lineage_rows: u64,
    pub genomes: Vec<f32>,
    pub parents: Vec<i32>,
    pub roots: Vec<u32>,
    /// The world and brain states of an ecological run. Empty otherwise.
    pub eco: Vec<u8>,
    /// Length of the body of the compact lineage when this was written. 0
    /// without one.
    pub compact_bytes: u64,
    /// The same for the lineage of predators that live in the world.
    pub pred_compact_bytes: u64,
}

fn header(o: &mut Out, magic: &[u8], hash: &ConfigHash, seed: u32) {
    o.0.extend_from_slice(magic);
    o.bytes(config::version().as_bytes());
    o.0.extend_from_slice(&hash.0);
    o.u32(seed);
}

fn check_header(i: &mut In, hash: Option<&ConfigHash>, seed: Option<u32>) -> Res<(ConfigHash, u32)> {
    let version = String::from_utf8_lossy(i.bytes()?).to_string();
    if !config::reads(&version) {
        return Err(format!("written by '{version}', this is '{ENGINE_VERSION}'"));
    }
    let h = ConfigHash(i.take(32)?.try_into().unwrap());
    let s = i.u32()?;
    if hash.is_some_and(|x| *x != h) || seed.is_some_and(|x| x != s) {
        return Err("belongs to a different config or seed".into());
    }
    Ok((h, s))
}

pub fn checkpoint_path(dir: &Path, gen: u32) -> PathBuf {
    dir.join("checkpoints").join(format!("gen-{gen:06}.ckpt"))
}

pub fn write_checkpoint(dir: &Path, run: &Run, gen_rows: u64, lineage_rows: u64, compact_bytes: Option<u64>, pred_compact_bytes: Option<u64>) -> Res<()> {
    let mut o = Out::default();
    header(&mut o, CKPT_MAGIC, &run.hash, run.seed);
    o.u32(run.gen);
    o.u8(run.good_early);
    o.u8(run.good_late);
    o.u64(gen_rows);
    o.u64(lineage_rows);
    o.f32s(&run.genomes);
    o.u32s(&run.parents.iter().map(|&p| p as u32).collect::<Vec<_>>());
    o.u32s(&run.roots);
    let eco = run.eco_blob();
    o.u64(eco.len() as u64);
    o.0.extend_from_slice(&eco);
    // Only a run that keeps a compact lineage has this field, so every
    // other checkpoint is the bytes it always was.
    // The predators' lineage comes second, so a run with one writes the
    // first field too, as 0 if it keeps no compact lineage of the prey.
    if compact_bytes.is_some() || pred_compact_bytes.is_some() {
        o.u64(compact_bytes.unwrap_or(0));
    }
    if let Some(n) = pred_compact_bytes {
        o.u64(n);
    }
    write_atomic(&checkpoint_path(dir, run.gen), &o.seal())
}

pub fn read_checkpoint(path: &Path, hash: &ConfigHash, seed: u32) -> Res<Checkpoint> {
    let bytes = fs::read(path).or_else(|e| err(path.display(), e))?;
    let mut i = In::open(&bytes, CKPT_MAGIC).or_else(|e| err(path.display(), e))?;
    check_header(&mut i, Some(hash), Some(seed)).or_else(|e| err(path.display(), e))?;
    let mut c = Checkpoint {
        gen: i.u32()?,
        good_early: i.u8()?,
        good_late: i.u8()?,
        gen_rows: i.u64()?,
        lineage_rows: i.u64()?,
        genomes: i.f32s()?,
        parents: i.u32s()?.into_iter().map(|p| p as i32).collect(),
        roots: i.u32s()?,
        eco: Vec::new(),
        compact_bytes: 0,
        pred_compact_bytes: 0,
    };
    // Checkpoints written before ecological mode end here.
    if let Ok(n) = i.u64() {
        c.eco = i.take(n as usize)?.to_vec();
    }
    if let Ok(n) = i.u64() {
        c.compact_bytes = n;
    }
    if let Ok(n) = i.u64() {
        c.pred_compact_bytes = n;
    }
    Ok(c)
}

/// The generation a checkpoint file holds, from its name (gen-000100.ckpt).
pub fn checkpoint_gen(p: &Path) -> Option<u32> {
    p.file_stem()?.to_str()?.strip_prefix("gen-")?.parse().ok()
}

/// Checkpoint files in a seed folder, oldest first.
pub fn list_checkpoints(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir.join("checkpoints"))
        .map(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "ckpt")).collect())
        .unwrap_or_default();
    v.sort();
    v
}

// ---- replays ----

/// A replay is a recipe plus a proof. The recipe is the config and the state
/// at the start of the generation, from which the viewer re-runs the world
/// with the engine itself. The proof is one state hash per tick, so the
/// viewer can show that what it draws is what happened in the run.
pub struct Replay {
    pub cfg: Config,
    pub hash: ConfigHash,
    pub seed: u32,
    pub gen: u32,
    pub good_early: u8,
    pub good_late: u8,
    pub genomes: Vec<f32>,
    pub parents: Vec<i32>,
    pub roots: Vec<u32>,
    pub digests: Vec<u64>,
    /// What the run held at the start of this generation beyond the prey
    /// genomes (see `Run::eco_blob`). Empty for a plain generational run.
    pub extra: Vec<u8>,
}

pub fn replay_path(dir: &Path, gen: u32) -> PathBuf {
    dir.join("replays").join(format!("gen-{gen:06}.emr"))
}

/// Call after the generation has been lived and before `breed`.
pub fn write_replay(dir: &Path, run: &Run, digests: &[u64], extra: &[u8]) -> Res<()> {
    let mut o = Out::default();
    header(&mut o, REPLAY_MAGIC, &run.hash, run.seed);
    o.bytes(run.cfg.canonical().as_bytes());
    o.u32(run.gen);
    o.u8(run.good_early);
    o.u8(run.good_late);
    o.f32s(&run.genomes);
    o.u32s(&run.parents.iter().map(|&p| p as u32).collect::<Vec<_>>());
    o.u32s(&run.roots);
    o.u64s(digests);
    o.u64(extra.len() as u64);
    o.0.extend_from_slice(extra);
    write_atomic(&replay_path(dir, run.gen), &o.seal())
}

pub fn read_replay(path: &Path) -> Res<Replay> {
    let bytes = fs::read(path).or_else(|e| err(path.display(), e))?;
    let mut i = In::open(&bytes, REPLAY_MAGIC).or_else(|e| err(path.display(), e))?;
    let (hash, seed) = check_header(&mut i, None, None).or_else(|e| err(path.display(), e))?;
    let cfg: Config = serde_json::from_slice(i.bytes()?).or_else(|e| err(path.display(), e))?;
    if cfg.hash() != hash {
        return err(path.display(), "config does not match its hash");
    }
    let mut r = Replay {
        cfg,
        hash,
        seed,
        gen: i.u32()?,
        good_early: i.u8()?,
        good_late: i.u8()?,
        genomes: i.f32s()?,
        parents: i.u32s()?.into_iter().map(|p| p as i32).collect(),
        roots: i.u32s()?,
        digests: i.u64s()?,
        extra: Vec::new(),
    };
    // Replays written before ecological mode end here.
    if let Ok(n) = i.u64() {
        r.extra = i.take(n as usize)?.to_vec();
    }
    Ok(r)
}

// ---- saved populations ----

const GENOMES_MAGIC: &[u8] = b"EMGN\x01";

/// Save a set of genomes of length `g` each, to start other runs from.
pub fn write_genomes(path: &Path, g: usize, genomes: &[f32]) -> Res<()> {
    let mut o = Out::default();
    o.0.extend_from_slice(GENOMES_MAGIC);
    o.u32(g as u32);
    o.f32s(genomes);
    write_atomic(path, &o.seal())
}

/// Returns the genome length and the genomes.
pub fn read_genomes(path: &Path) -> Res<(usize, Vec<f32>)> {
    let bytes = fs::read(path).or_else(|e| err(path.display(), e))?;
    let mut i = In::open(&bytes, GENOMES_MAGIC).or_else(|e| err(path.display(), e))?;
    let g = i.u32()? as usize;
    let genomes = i.f32s()?;
    if g == 0 || genomes.is_empty() || genomes.len() % g != 0 {
        return err(path.display(), "not a whole number of genomes");
    }
    Ok((g, genomes))
}

// ---- reading logs back ----

thread_local! {
    /// This thread is inside `guarded`.
    static GUARDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Read a Parquet file. The reader panics on some damaged files instead of
/// giving an error, and here that becomes an error like any other.
fn guarded<T>(path: &Path, read: impl FnOnce() -> Res<T>) -> Res<T> {
    let before = GUARDED.replace(true);
    let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(read));
    GUARDED.set(before);
    done.unwrap_or_else(|why| {
        let why = why.downcast_ref::<String>().map(String::as_str).or(why.downcast_ref::<&str>().copied()).unwrap_or("no reason given");
        err(path.display(), format!("the file is damaged ({why})"))
    })
}

/// Make a panic end the program at once, on whichever thread it happens,
/// except inside a reader that turns it into an error. For programs to call
/// as they start.
pub fn stop_on_panic() {
    let say = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if !GUARDED.get() {
            say(info);
            std::process::abort();
        }
    }));
}

/// Read the numeric columns of a Parquet file written by this module.
/// Nulls come back as NaN. Text columns are skipped.
pub fn read_table(path: &Path) -> Res<Vec<std::collections::BTreeMap<String, f64>>> {
    guarded(path, || table(path))
}

fn table(path: &Path) -> Res<Vec<std::collections::BTreeMap<String, f64>>> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use parquet::record::Field;
    let file = File::open(path).or_else(|e| err(path.display(), e))?;
    let reader = SerializedFileReader::new(file).or_else(|e| err(path.display(), e))?;
    let mut rows = Vec::new();
    for row in reader.get_row_iter(None).or_else(|e| err(path.display(), e))? {
        let row = row.or_else(|e| err(path.display(), e))?;
        let mut map = std::collections::BTreeMap::new();
        for (name, field) in row.get_column_iter() {
            let v = match field {
                Field::Long(v) => *v as f64,
                Field::Double(v) => *v,
                Field::Null => f64::NAN,
                _ => continue,
            };
            map.insert(name.clone(), v);
        }
        rows.push(map);
    }
    Ok(rows)
}

/// What is wrong with the log in this seed's folder, or None if it can be
/// read. A seed with no log yet has not come that far, which is no fault.
pub fn log_fault(seed_dir: &Path) -> Option<String> {
    let log = seed_dir.join("generations.parquet");
    if log.exists() { read_cols(&log, &[]).err() } else { None }
}

/// Read chosen numeric columns of a Parquet file as plain vectors, in the
/// order asked for. Much lighter than `read_table` for big files.
pub fn read_cols(path: &Path, names: &[&str]) -> Res<Vec<Vec<f64>>> {
    guarded(path, || cols(path, names))
}

fn cols(path: &Path, names: &[&str]) -> Res<Vec<Vec<f64>>> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use parquet::record::Field;
    let file = File::open(path).or_else(|e| err(path.display(), e))?;
    let reader = SerializedFileReader::new(file).or_else(|e| err(path.display(), e))?;
    let mut out = vec![Vec::new(); names.len()];
    for row in reader.get_row_iter(None).or_else(|e| err(path.display(), e))? {
        let row = row.or_else(|e| err(path.display(), e))?;
        for (name, field) in row.get_column_iter() {
            if let Some(k) = names.iter().position(|n| n == name) {
                out[k].push(match field {
                    Field::Long(v) => *v as f64,
                    Field::Double(v) => *v,
                    _ => f64::NAN,
                });
            }
        }
    }
    Ok(out)
}

// ---- the compact lineage ----

const COMPACT_MAGIC: &[u8] = b"EMLC\x01";
const COMPACT_HEADER: usize = 5 + 4 + 32 + 4 + 1 + 4 + 1;
const DEATH: u64 = 1 << 63;

pub fn compact_path(dir: &Path) -> PathBuf {
    dir.join("lineage.compact")
}

/// The lineage of predators that live in the world (`predators.living`).
/// It is always kept, in the compact form of an ecological run, because a
/// predator has no row in the lineage of the prey.
pub fn pred_compact_path(dir: &Path) -> PathBuf {
    dir.join("predators.compact")
}

/// `lineage.compact`: who descends from whom, and nothing else. It is
/// written only when a config sets `log.compact_lineage`.
///
/// The file is a fixed header and then a body that is only ever added to.
/// A checkpoint notes how long the body was, and a run that is carried on
/// cuts it back to there. That makes it the same bytes whether or not the
/// run was interrupted, with no journal behind it.
///
/// - A run with generations adds, for each generation from 1 on, the slot
///   of the parent of each of its creatures, in slot order, as one byte
///   each (two with more than 256 creatures, four with more than 65,536).
///   Generation 0 has no parents and nothing is written for it.
/// - An ecological run adds two small whole numbers for each birth and
///   each death, in the order they happened. The first is the ticks since
///   the event before, doubled, plus one for a death. The second says who.
///   For a birth it is how many creatures were born after the parent, the
///   newborn among them (0 for a newcomer with no parent). For a death it
///   is how many creatures were born after the one that died. Ids are not
///   stored: the creatures of the first epoch are 0 up to the number of
///   slots, and every birth takes the next id. Each number is written
///   seven bits to a byte, lowest first, with the top bit set on every
///   byte but its last.
pub struct Compact {
    path: PathBuf,
    file: File,
    head: CompactHead,
    /// Length of the body in bytes.
    pub bytes: u64,
    // Where an ecological body stands: the tick of its last event and the
    // id the next birth takes.
    last_tick: i64,
    next_id: i64,
}

/// What the header of a compact lineage says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompactHead {
    pub ecological: bool,
    /// Slots of the run.
    pub n: usize,
    /// Bytes of one parent slot in a run with generations.
    pub slot_bytes: usize,
}

impl CompactHead {
    pub fn of(cfg: &Config) -> CompactHead {
        let n = cfg.population;
        CompactHead { ecological: cfg.ecological(), n, slot_bytes: if n <= 256 { 1 } else if n <= 65_536 { 2 } else { 4 } }
    }
    /// The header of the predators' lineage. The predators of the first
    /// epoch are 0 up to `predators.count`.
    pub fn of_predators(cfg: &Config) -> CompactHead {
        CompactHead { ecological: true, n: cfg.predators.count, slot_bytes: 1 }
    }
}

fn put_number(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push(v as u8 | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

fn take_number(b: &[u8], at: &mut usize) -> Option<u64> {
    let (mut v, mut shift) = (0u64, 0u32);
    loop {
        let byte = *b.get(*at)?;
        *at += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
}

/// Walk the births and deaths of an ecological body up to and including
/// tick `end`, calling `birth(parent_id, tick)` and `death(id, tick)`.
/// Returns the tick of the last event read and the id the next birth takes.
fn walk_events(body: &[u8], n: i64, end: i64, mut birth: impl FnMut(i64, i64), mut death: impl FnMut(i64, i64)) -> Res<(i64, i64)> {
    let (mut at, mut tick, mut next) = (0usize, 0i64, n);
    while at < body.len() {
        let (Some(a), Some(who)) = (take_number(body, &mut at), take_number(body, &mut at)) else { return Err("the compact lineage ends inside an event".into()) };
        let t = tick + (a >> 1) as i64;
        if t > end {
            break;
        }
        tick = t;
        if a & 1 == 1 {
            death(next - 1 - who as i64, tick);
        } else {
            birth(if who == 0 { -1 } else { next - who as i64 }, tick);
            next += 1;
        }
    }
    Ok((tick, next))
}

impl Compact {
    /// A birth and a death as the engine hands them over: the parent's id
    /// (-1 for none) or the id of the dead, and the tick.
    pub fn birth(parent_id: i64, tick: i64) -> [u64; 2] {
        [(parent_id + 1) as u64, tick as u64]
    }
    pub fn death(id: i64, tick: i64) -> [u64; 2] {
        [id as u64, tick as u64 | DEATH]
    }

    /// Open the compact lineage of a seed and cut its body back to `bytes`
    /// bytes, which starts it afresh at 0.
    pub fn open(dir: &Path, cfg: &Config, hash: &ConfigHash, seed: u32, bytes: u64) -> Res<Compact> {
        Self::open_at(compact_path(dir), CompactHead::of(cfg), hash, seed, bytes)
    }

    /// The same for any compact lineage, such as the predators'.
    pub fn open_at(path: PathBuf, head: CompactHead, hash: &ConfigHash, seed: u32, bytes: u64) -> Res<Compact> {
        let file = OpenOptions::new().create(true).read(true).append(true).open(&path).or_else(|e| err(path.display(), e))?;
        let len = file.metadata().or_else(|e| err(path.display(), e))?.len();
        let (mut last_tick, mut next_id) = (0, head.n as i64);
        if bytes == 0 {
            file.set_len(0).or_else(|e| err(path.display(), e))?;
            let mut o = Out::default();
            o.0.extend_from_slice(COMPACT_MAGIC);
            o.u32(config::sim_now());
            o.0.extend_from_slice(&hash.0);
            o.u32(seed);
            o.u8(head.ecological as u8);
            o.u32(head.n as u32);
            o.u8(head.slot_bytes as u8);
            (&file).write_all(&o.0).or_else(|e| err(path.display(), e))?;
        } else {
            if len < COMPACT_HEADER as u64 + bytes {
                return Err(format!("{}: shorter than its checkpoint says", path.display()));
            }
            file.set_len(COMPACT_HEADER as u64 + bytes).or_else(|e| err(path.display(), e))?;
            if head.ecological {
                // Find where the body stands, to carry on from there.
                let all = fs::read(&path).or_else(|e| err(path.display(), e))?;
                (last_tick, next_id) = walk_events(&all[COMPACT_HEADER..], head.n as i64, i64::MAX, |_, _| {}, |_, _| {}).or_else(|e| err(path.display(), e))?;
            }
        }
        Ok(Compact { path, file, head, bytes, last_tick, next_id })
    }

    /// Add the parents of one generation, by slot.
    pub fn add_parents(&mut self, parents: &[i32]) -> Res<()> {
        let mut buf = Vec::with_capacity(parents.len() * self.head.slot_bytes);
        for &p in parents {
            buf.extend_from_slice(&(p as u32).to_le_bytes()[..self.head.slot_bytes]);
        }
        self.write(&buf)
    }

    /// Add the births and deaths of one epoch, as `birth` and `death` made them.
    pub fn add_events(&mut self, events: &[[u64; 2]]) -> Res<()> {
        let mut buf = Vec::with_capacity(events.len() * 3);
        for e in events {
            let (died, tick) = (e[1] & DEATH != 0, (e[1] & !DEATH) as i64);
            put_number(&mut buf, ((tick - self.last_tick) as u64) << 1 | died as u64);
            self.last_tick = tick;
            if died {
                put_number(&mut buf, (self.next_id - 1 - e[0] as i64) as u64);
            } else {
                let parent = e[0] as i64 - 1;
                put_number(&mut buf, if parent < 0 { 0 } else { (self.next_id - parent) as u64 });
                self.next_id += 1;
            }
        }
        self.write(&buf)
    }

    fn write(&mut self, buf: &[u8]) -> Res<()> {
        self.bytes += buf.len() as u64;
        self.file.write_all(buf).or_else(|e| err(self.path.display(), e))
    }
}

/// A compact lineage rebuilt after the fact, by living a seed again (`em
/// relive`). It has the format of `lineage.compact` and another name, so
/// it is plain that the run did not write it, and no file the run froze is
/// touched.
pub fn relived_path(dir: &Path) -> PathBuf {
    dir.join("lineage.relived")
}

/// Write the parents of every generation from 1 on as a compact lineage,
/// in one piece. `sim` is the simulation number of the run it belongs to,
/// so a build that reads the run also reads this.
pub fn write_relived(dir: &Path, cfg: &Config, hash: &ConfigHash, seed: u32, sim: u32, parents: &[Vec<i32>]) -> Res<u64> {
    let head = CompactHead::of(cfg);
    if head.ecological {
        return Err("a compact lineage is rebuilt for runs with generations only".into());
    }
    let mut o = Out::default();
    o.0.extend_from_slice(COMPACT_MAGIC);
    o.u32(sim);
    o.0.extend_from_slice(&hash.0);
    o.u32(seed);
    o.u8(0);
    o.u32(head.n as u32);
    o.u8(head.slot_bytes as u8);
    for generation in parents {
        if generation.len() != head.n {
            return Err("a generation of parents does not have one for each creature".into());
        }
        for &p in generation {
            o.0.extend_from_slice(&(p as u32).to_le_bytes()[..head.slot_bytes]);
        }
    }
    write_atomic(&relived_path(dir), &o.0)?;
    Ok(o.0.len() as u64)
}

/// One creature of a compact lineage, in order of id.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompactRow {
    pub id: i64,
    pub parent_id: i64,
    pub generation: i64,
    pub birth_tick: i64,
    /// -1 for a creature of an ecological run with no death on record.
    pub death_tick: i64,
}

/// Read a compact lineage back as one row for each creature. `steps` is
/// how many generations or epochs to read, which lets an unfinished run be
/// read up to what its log holds. `life` is the config's lifetime in ticks.
pub fn read_compact(dir: &Path, hash: &ConfigHash, seed: u32, steps: usize, life: i64) -> Res<(CompactHead, Vec<CompactRow>)> {
    read_compact_at(&compact_path(dir), hash, seed, steps, life)
}

/// The same for any compact lineage, such as the predators'.
pub fn read_compact_at(path: &Path, hash: &ConfigHash, seed: u32, steps: usize, life: i64) -> Res<(CompactHead, Vec<CompactRow>)> {
    let path = path.to_path_buf();
    let bytes = fs::read(&path).or_else(|e| err(path.display(), e))?;
    if bytes.len() < COMPACT_HEADER || &bytes[..5] != COMPACT_MAGIC {
        return err(path.display(), "not a compact lineage");
    }
    let mut i = In::raw(&bytes[5..COMPACT_HEADER]);
    let sim = i.u32()?;
    if !(config::OLDEST_SIM..=config::SIM).contains(&sim) {
        return err(path.display(), format!("written by sim-{sim}, this is '{ENGINE_VERSION}'"));
    }
    if i.take(32)? != hash.0 || i.u32()? != seed {
        return err(path.display(), "belongs to a different config or seed");
    }
    let head = CompactHead { ecological: i.u8()? != 0, n: i.u32()? as usize, slot_bytes: i.u8()? as usize };
    let body = &bytes[COMPACT_HEADER..];
    let n = head.n as i64;
    let mut rows: Vec<CompactRow> = Vec::new();
    if !head.ecological {
        let width = head.n * head.slot_bytes;
        if steps > 0 && body.len() < (steps - 1) * width {
            return err(path.display(), format!("holds {} generations of parents, and {} were asked for", body.len() / width.max(1), steps - 1));
        }
        for g in 0..steps as i64 {
            for slot in 0..n {
                let parent = if g == 0 {
                    -1
                } else {
                    let at = (g as usize - 1) * width + slot as usize * head.slot_bytes;
                    let mut b = [0u8; 4];
                    b[..head.slot_bytes].copy_from_slice(&body[at..at + head.slot_bytes]);
                    (g - 1) * n + u32::from_le_bytes(b) as i64
                };
                rows.push(CompactRow { id: g * n + slot, parent_id: parent, generation: g, birth_tick: g * life, death_tick: (g + 1) * life });
            }
        }
        return Ok((head, rows));
    }
    // The creatures of the first epoch, then one more for every birth.
    rows.extend((0..n).map(|id| CompactRow { id, parent_id: -1, generation: 0, birth_tick: 0, death_tick: -1 }));
    let rows = std::cell::RefCell::new(rows);
    let mut lost = None;
    walk_events(
        body,
        n,
        steps as i64 * life,
        |parent_id, tick| {
            let mut r = rows.borrow_mut();
            let id = r.len() as i64;
            r.push(CompactRow { id, parent_id, generation: (tick - 1).max(0) / life, birth_tick: tick, death_tick: -1 });
        },
        |id, tick| match rows.borrow_mut().get_mut(id as usize) {
            Some(row) => row.death_tick = tick,
            None => lost = Some(id),
        },
    )
    .or_else(|e| err(path.display(), e))?;
    if let Some(id) = lost {
        return err(path.display(), format!("holds a death of creature {id}, which was never born"));
    }
    Ok((head, rows.into_inner()))
}
