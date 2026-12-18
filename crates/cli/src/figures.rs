//! `em figures`: every figure and table of a write-up, drawn again from
//! the saved logs with one command.
//!
//! A small YAML file lists the figures. Each one names a sweep or a run
//! and what to show of it. The command writes an SVG for each, and beside
//! it a CSV of exactly the numbers that were drawn, so a figure can be
//! checked against its data.
//!
//! ```yaml
//! out: figures                  # folder beside this file
//! figures:
//!   - name: grid-learners
//!     kind: grid                # a sweep on a grid over its axes
//!     sweep: runs/learning-grid.sweep.json
//!     measure: learners         # learners, index or foraging
//!   - name: grid-index
//!     kind: curves              # one panel per cell, a line per seed
//!     sweep: runs/learning-grid.sweep.json
//!     column: learning_index_mean
//!   - name: one-run
//!     kind: curves
//!     run: runs/forage-small-1f12917cc988
//!     column: foraging
//!   - name: grid-table
//!     kind: table               # Markdown and CSV, one row per cell
//!     sweep: runs/learning-grid.sweep.json
//!   - name: grid-choosers
//!     kind: grid
//!     sweep: runs/learning-grid.sweep.json
//!     measure: choosers         # populations that choose by cue at home
//!     learners: runs/grid-home.json   # a saved reply of em learners --home
//! ```
//!
//! The home test is not in a run's logs, so a figure of choosers is drawn
//! from a saved reply of `em learners --home`. It leads with the stricter
//! verdict and shows the old one beside it. `verdict: old` at the top of
//! the file, or `--verdict old` on the command line, leads with the old
//! one, to draw a write-up made with the old verdict as it was.
//!
//! The SVG is written by hand, with fixed decimals, so the same logs give
//! the same bytes. Nothing here draws from memory: every mark is read from
//! a run's Parquet log.

use crate::learners::Lead;
use em_engine::runner::{self, LEARNER_INDEX};
use em_engine::store;
use em_engine::sweep::{self, Sweep};
use serde::Deserialize;
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    #[serde(default = "default_out")]
    out: String,
    /// The verdict on choosing by cue to lead with: strict or old.
    #[serde(default)]
    verdict: Option<String>,
    figures: Vec<Fig>,
}

fn default_out() -> String {
    "figures".into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fig {
    name: String,
    kind: String,
    #[serde(default)]
    sweep: Option<String>,
    #[serde(default)]
    run: Option<String>,
    #[serde(default)]
    measure: Option<String>,
    #[serde(default)]
    column: Option<String>,
    #[serde(default)]
    title: Option<String>,
    /// A saved reply of `em learners --home` on the same sweep, for the
    /// measure `choosers` and for chooser counts in a table.
    #[serde(default)]
    learners: Option<String>,
}

// ---- the look ----

const INK: &str = "#15171c";
const MUTED: &str = "#6b7280";
const RULE: &str = "#d9dce3";
const PAPER: &str = "#ffffff";
/// The ends of the one colour ramp, light to dark.
const LOW: [f64; 3] = [243.0, 245.0, 250.0];
const HIGH: [f64; 3] = [38.0, 66.0, 138.0];
const SEED: &str = "#2a4a9a";
const WRONG: &str = "#c2410c";
const FONT: &str = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif";

fn ramp(t: f64) -> String {
    let t = t.clamp(0.0, 1.0);
    let c = |k: usize| (LOW[k] + (HIGH[k] - LOW[k]) * t).round() as u8;
    format!("#{:02x}{:02x}{:02x}", c(0), c(1), c(2))
}

/// An SVG built up as text. Coordinates are written with two decimals.
struct Svg {
    w: f64,
    h: f64,
    body: String,
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

impl Svg {
    fn new() -> Svg {
        Svg { w: 0.0, h: 0.0, body: String::new() }
    }
    fn grow(&mut self, x: f64, y: f64) {
        self.w = self.w.max(x);
        self.h = self.h.max(y);
    }
    fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, fill: &str, stroke: Option<&str>, r: f64) {
        self.grow(x + w, y + h);
        let edge = stroke.map_or(String::new(), |s| format!(" stroke=\"{s}\" stroke-width=\"1\""));
        let _ = writeln!(self.body, "<rect x=\"{x:.2}\" y=\"{y:.2}\" width=\"{w:.2}\" height=\"{h:.2}\" rx=\"{r:.1}\" fill=\"{fill}\"{edge}/>");
    }
    fn line(&mut self, a: (f64, f64), b: (f64, f64), stroke: &str, width: f64) {
        self.grow(a.0.max(b.0), a.1.max(b.1));
        let _ = writeln!(self.body, "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{stroke}\" stroke-width=\"{width:.2}\"/>", a.0, a.1, b.0, b.1);
    }
    fn dot(&mut self, x: f64, y: f64, r: f64, fill: &str, opacity: f64) {
        let _ = writeln!(self.body, "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{r:.2}\" fill=\"{fill}\" fill-opacity=\"{opacity:.2}\"/>");
    }
    /// `anchor` is start, middle or end. `weight` is 400 or 600.
    #[allow(clippy::too_many_arguments)]
    fn text(&mut self, x: f64, y: f64, s: &str, size: f64, anchor: &str, fill: &str, weight: u32) {
        let wide = s.chars().count() as f64 * size * 0.56;
        self.grow(x + if anchor == "start" { wide } else if anchor == "middle" { wide * 0.5 } else { 0.0 }, y + size * 0.3);
        let _ = writeln!(self.body, "<text x=\"{x:.2}\" y=\"{y:.2}\" font-size=\"{size:.1}\" text-anchor=\"{anchor}\" fill=\"{fill}\" font-weight=\"{weight}\">{}</text>", esc(s));
    }
    fn path(&mut self, points: &[(f64, f64)], stroke: &str, width: f64, opacity: f64) {
        if points.len() < 2 {
            return;
        }
        let mut d = String::with_capacity(points.len() * 12);
        for (k, p) in points.iter().enumerate() {
            let _ = write!(d, "{}{:.1} {:.1}", if k == 0 { "M" } else { "L" }, p.0, p.1);
        }
        let _ = writeln!(self.body, "<path d=\"{d}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{width:.2}\" stroke-opacity=\"{opacity:.2}\" stroke-linejoin=\"round\"/>");
    }
    fn finish(self, pad: f64) -> String {
        let (w, h) = (self.w + pad, self.h + pad);
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.0} {h:.0}\" width=\"{w:.0}\" height=\"{h:.0}\" font-family=\"{FONT}\" style=\"font-variant-numeric: tabular-nums\">\n<rect width=\"100%\" height=\"100%\" fill=\"{PAPER}\"/>\n{}</svg>\n",
            self.body
        )
    }
}

fn num(v: f64, digits: usize) -> String {
    if !v.is_finite() {
        return "--".into();
    }
    let s = format!("{v:.digits$}");
    // A value that rounds to zero is written without a sign.
    if s.trim_start_matches('-').chars().all(|c| c == '0' || c == '.') { s.trim_start_matches('-').to_string() } else { s }
}

/// A logged column in words, for titles and captions.
fn words(column: &str) -> String {
    match column {
        "foraging" => "foraging (mean net energy from food per creature)".into(),
        "learning_index_mean" => "learning index".into(),
        "innate_bias_mean" => "innate bias".into(),
        "synapses_used" => "share of synapses in use".into(),
        "neurons_used" => "share of neurons in use".into(),
        "survivors" => "survivors".into(),
        other => other.replace('_', " "),
    }
}

fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().collect::<String>() + c.as_str())
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

// ---- data ----

/// One cell of a sweep with what each of its seeds logged.
struct CellData {
    dir: PathBuf,
    settings: Vec<(String, String)>,
    at: Vec<usize>,
    seeds: Vec<u32>,
    index: Vec<f64>,
    foraging: Vec<f64>,
    /// The cell's number in the sweep.
    cell: usize,
    /// The worst approach share of each seed in the home test, the number
    /// both verdicts on choosing by cue look at. Empty unless a saved
    /// reply of `em learners --home` was given.
    shares: Vec<f64>,
}

/// Put the home test of a saved `em learners --home` reply into the cells.
fn add_home(sw: &mut SweepData, reply: &Path) -> Result<(), String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(reply).map_err(|e| format!("{}: {e}", reply.display()))?).map_err(|e| format!("{}: {e}", reply.display()))?;
    let seeds = v["seeds"].as_array().ok_or(format!("{}: not a reply of em learners", reply.display()))?;
    let mut found = 0;
    for s in seeds {
        let (Some(cell), Some(share)) = (s["cell"].as_u64(), s["home"]["worst_approach_share"].as_f64()) else { continue };
        if let Some(c) = sw.cells.iter_mut().find(|c| c.cell == cell as usize) {
            c.shares.push(share);
            found += 1;
        }
    }
    if found == 0 {
        return Err(format!("{}: holds no home test of this sweep's cells. Make it with em learners runs/NAME.sweep.json --home --out FILE", reply.display()));
    }
    Ok(())
}

/// Choosers among some shares, by a verdict.
fn choosers(shares: &[f64], lead: Lead) -> usize {
    shares.iter().filter(|&&x| x > lead.threshold()).count()
}

struct SweepData {
    name: String,
    axes: Vec<(String, Vec<String>)>,
    cells: Vec<CellData>,
}

fn load_sweep(manifest: &Path) -> Result<SweepData, String> {
    let text = std::fs::read_to_string(manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let sw: Sweep = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let (axes, at) = sweep::axes(&sw.cells);
    let folder = manifest.parent().unwrap_or(Path::new("."));
    let cells = sw
        .cells
        .iter()
        .zip(at)
        .map(|(c, at)| {
            let dir = folder.join(Path::new(&c.run_dir).file_name().unwrap_or_default());
            let seeds = runner::load_run(&dir).map(|(_, m)| m.seeds).unwrap_or_default();
            let (index, foraging) = seeds.iter().filter_map(|&s| runner::run_index(&dir, s)).unzip();
            CellData { dir, settings: c.settings.iter().map(|(k, v)| (k.clone(), v.clone())).collect(), at, seeds, index, foraging, cell: c.index, shares: Vec::new() }
        })
        .collect();
    Ok(SweepData { name: sw.name, axes, cells })
}

/// Rows, columns and outer blocks of a sweep laid on a grid: the last
/// axis runs across, the one before it runs down, and the rest give one
/// block for each of their values.
struct Lay {
    rows: usize,
    cols: usize,
    blocks: Vec<Vec<usize>>,
}

fn lay(axes: &[(String, Vec<String>)]) -> Lay {
    let n = axes.len();
    let mut blocks: Vec<Vec<usize>> = vec![Vec::new()];
    for axis in &axes[..n.saturating_sub(2)] {
        blocks = blocks.iter().flat_map(|b| (0..axis.1.len()).map(move |v| b.iter().copied().chain([v]).collect())).collect();
    }
    Lay { rows: if n >= 2 { axes[n - 2].1.len() } else { 1 }, cols: if n >= 1 { axes[n - 1].1.len() } else { 1 }, blocks }
}

fn place(axes: &[(String, Vec<String>)], block: &[usize], r: usize, c: usize) -> Vec<usize> {
    let mut p = block.to_vec();
    if axes.len() >= 2 {
        p.push(r);
    }
    if !axes.is_empty() {
        p.push(c);
    }
    p
}

fn block_title(axes: &[(String, Vec<String>)], block: &[usize]) -> String {
    block.iter().enumerate().map(|(a, &v)| format!("{} {}", axes[a].0, axes[a].1[v])).collect::<Vec<_>>().join("  ·  ")
}

fn csv_cell(s: &str) -> String {
    if s.contains([',', '"', '\n']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
}

/// The table behind a grid: one row per cell, the same numbers the app's
/// grid and `em learners` give.
fn sweep_table(sw: &SweepData, lead: Lead) -> (Vec<String>, Vec<Vec<String>>) {
    let keys: Vec<String> = sw.cells.first().map(|c| c.settings.iter().map(|s| s.0.clone()).collect()).unwrap_or_default();
    let mut head: Vec<String> = keys.iter().map(|k| k.rsplit('.').next().unwrap_or(k).to_string()).collect();
    head.extend(["seeds", "learners", "wrong_way", "index_mean", "foraging_mean"].map(String::from));
    // With a home test: choosers by the lead verdict, then by the other.
    let home = sw.cells.iter().any(|c| !c.shares.is_empty());
    if home {
        head.extend(["home_tested".to_string(), format!("choosers_{}", lead.name()), format!("choosers_{}", lead.other().name())]);
    }
    let rows = sw
        .cells
        .iter()
        .map(|c| {
            let mut r: Vec<String> = c.settings.iter().map(|s| s.1.clone()).collect();
            let learners = c.index.iter().filter(|&&x| x > LEARNER_INDEX).count();
            let wrong = c.index.iter().filter(|&&x| x < -LEARNER_INDEX).count();
            r.extend([c.index.len().to_string(), learners.to_string(), wrong.to_string(), num(mean(&c.index), 4), num(mean(&c.foraging), 3)]);
            if home {
                r.extend([c.shares.len().to_string(), choosers(&c.shares, lead).to_string(), choosers(&c.shares, lead.other()).to_string()]);
            }
            r
        })
        .collect();
    (head, rows)
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    store::write_atomic(path, text.as_bytes())
}

fn to_csv(head: &[String], rows: &[Vec<String>]) -> String {
    let line = |r: &[String]| r.iter().map(|c| csv_cell(c)).collect::<Vec<_>>().join(",");
    let mut out = line(head) + "\n";
    for r in rows {
        out += &(line(r) + "\n");
    }
    out
}

// ---- figures ----

/// A sweep on a grid over its axes: one tile per cell, coloured by the
/// measure, with a dot for each seed.
fn grid(sw: &SweepData, measure: &str, title: Option<&str>, lead: Lead) -> Result<String, String> {
    if !["learners", "index", "foraging", "choosers"].contains(&measure) {
        return Err(format!("grid: no measure '{measure}' (learners, index, foraging or choosers)"));
    }
    // A count of the seeds of a cell, or of choosers among its home tests.
    let counts = measure == "learners" || measure == "choosers";
    let what = |c: &CellData| -> Option<f64> {
        match measure {
            "learners" => (!c.index.is_empty()).then(|| c.index.iter().filter(|&&x| x > LEARNER_INDEX).count() as f64 / c.index.len() as f64),
            "index" => (!c.index.is_empty()).then(|| mean(&c.index)),
            "choosers" => (!c.shares.is_empty()).then(|| choosers(&c.shares, lead) as f64 / c.shares.len() as f64),
            _ => (!c.foraging.is_empty()).then(|| mean(&c.foraging)),
        }
    };
    let dots = |c: &'_ CellData| -> Vec<f64> {
        match measure {
            "foraging" => c.foraging.clone(),
            "choosers" => c.shares.clone(),
            _ => c.index.clone(),
        }
    };
    let values: Vec<f64> = sw.cells.iter().filter_map(what).collect();
    let (vmin, vmax) = (values.iter().copied().fold(f64::INFINITY, f64::min), values.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (lo, hi) = if counts { (0.0, vmax.max(0.0)) } else { (vmin, vmax) };
    let heat = |v: f64| if hi > lo { (v - lo) / (hi - lo) } else if counts { 0.0 } else { 0.5 };
    let all: Vec<f64> = sw.cells.iter().flat_map(|c| dots(c)).collect();
    let (mut dlo, mut dhi) = (all.iter().copied().fold(f64::INFINITY, f64::min), all.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    if measure == "choosers" {
        // A share of approaches, from none to all.
        (dlo, dhi) = (0.0, 1.0);
    } else if measure != "foraging" {
        dlo = dlo.min(-0.2);
        dhi = dhi.max(0.2);
    }

    let axes = &sw.axes;
    let n = axes.len();
    let l = lay(axes);
    let (cw, ch, gap, label_w, head_h) = (112.0, 62.0, 4.0, if n >= 2 { 78.0 } else { 0.0 }, if n >= 1 { 38.0 } else { 0.0 });
    let totals = l.rows > 1 && l.cols > 1 && counts;
    let block_w = label_w + l.cols as f64 * (cw + gap) + if totals { 70.0 } else { 0.0 };
    let title_h = if n > 2 { 24.0 } else { 0.0 };
    let block_h = title_h + head_h + l.rows as f64 * (ch + gap) + if totals { 30.0 } else { 0.0 };
    let per_row = l.blocks.len().min(if block_w > 520.0 { 1 } else { 2 });
    let mut svg = Svg::new();
    let top = 44.0;
    let default_title = match measure {
        "learners" => format!("{}: learners among the seeds of each cell", sw.name),
        "index" => format!("{}: mean learning index of each cell", sw.name),
        "choosers" => format!("{}: populations that choose by cue at home, by {}", sw.name, if lead == Lead::Strict { "the stricter verdict" } else { "the old verdict" }),
        _ => format!("{}: mean foraging of each cell", sw.name),
    };
    svg.text(16.0, 26.0, title.unwrap_or(&default_title), 14.0, "start", INK, 600);
    let cell_at = |p: &[usize]| sw.cells.iter().find(|c| c.at == p);
    let count = |cells: &[&CellData]| -> (usize, usize) {
        if measure == "choosers" {
            return (cells.iter().map(|c| choosers(&c.shares, lead)).sum(), cells.iter().map(|c| c.shares.len()).sum());
        }
        let idx = cells.iter().flat_map(|c| c.index.iter());
        (idx.clone().filter(|&&x| x > LEARNER_INDEX).count(), idx.count())
    };
    for (b, block) in l.blocks.iter().enumerate() {
        let bx = 16.0 + (b % per_row) as f64 * (block_w + 40.0);
        let mut y = top + (b / per_row) as f64 * (block_h + 34.0);
        if n > 2 {
            svg.text(bx, y + 12.0, &block_title(axes, block), 12.0, "start", INK, 600);
            y += title_h;
        }
        let gx = bx + label_w;
        if n >= 1 {
            let span = l.cols as f64 * (cw + gap) - gap;
            svg.text(gx + span * 0.5, y + 10.0, &axes[n - 1].0, 10.5, "middle", MUTED, 400);
            for c in 0..l.cols {
                svg.text(gx + c as f64 * (cw + gap) + cw * 0.5, y + 28.0, &axes[n - 1].1[c], 12.0, "middle", INK, 600);
            }
            if n >= 2 {
                svg.text(bx, y + 28.0, &axes[n - 2].0, 10.5, "start", MUTED, 400);
            }
            if totals {
                svg.text(gx + l.cols as f64 * (cw + gap) + 28.0, y + 28.0, "all", 10.5, "middle", MUTED, 400);
            }
            y += head_h;
        }
        for r in 0..l.rows {
            let ty = y + r as f64 * (ch + gap);
            if n >= 2 {
                svg.text(bx, ty + ch * 0.5 + 4.0, &axes[n - 2].1[r], 12.0, "start", INK, 600);
            }
            let mut row_cells = Vec::new();
            for c in 0..l.cols {
                let tx = gx + c as f64 * (cw + gap);
                let Some(cell) = cell_at(&place(axes, block, r, c)) else {
                    svg.rect(tx, ty, cw, ch, PAPER, Some(RULE), 3.0);
                    continue;
                };
                row_cells.push(cell);
                let Some(v) = what(cell) else {
                    svg.rect(tx, ty, cw, ch, PAPER, Some(RULE), 3.0);
                    svg.text(tx + 10.0, ty + 24.0, "no data", 10.5, "start", MUTED, 400);
                    continue;
                };
                let t = heat(v);
                let dark = t > 0.4;
                let ink = if dark { "#ffffff" } else { INK };
                svg.rect(tx, ty, cw, ch, &ramp(t), None, 3.0);
                let (big, small) = match measure {
                    "learners" => {
                        let (k, of) = count(&[cell]);
                        (k.to_string(), format!("of {of}"))
                    }
                    "index" => (num(v, 3), format!("{} seeds", cell.index.len())),
                    // The lead verdict large, the other verdict beside it.
                    "choosers" => (choosers(&cell.shares, lead).to_string(), format!("of {} · {} {}", cell.shares.len(), choosers(&cell.shares, lead.other()), lead.other().name())),
                    _ => (num(v, 1), format!("{} seeds", cell.foraging.len())),
                };
                svg.text(tx + 10.0, ty + 26.0, &big, 19.0, "start", ink, 600);
                svg.text(tx + 14.0 + big.len() as f64 * 11.0, ty + 26.0, &small, 10.5, "start", if dark { "#dfe5f5" } else { MUTED }, 400);
                // One dot per seed along a scale shared by the whole figure.
                let (x0, x1, dy) = (tx + 10.0, tx + cw - 10.0, ty + ch - 14.0);
                let px = |v: f64| x0 + ((v - dlo) / (dhi - dlo).max(1e-12)).clamp(0.0, 1.0) * (x1 - x0);
                svg.line((x0, dy), (x1, dy), if dark { "#8fa2d6" } else { RULE }, 1.0);
                if measure == "choosers" {
                    // The line a share has to pass, tall for the lead
                    // verdict and short for the other.
                    svg.line((px(lead.threshold()), dy - 5.0), (px(lead.threshold()), dy + 5.0), if dark { "#ffffff" } else { INK }, 1.0);
                    svg.line((px(lead.other().threshold()), dy - 3.0), (px(lead.other().threshold()), dy + 3.0), if dark { "#c5cfee" } else { MUTED }, 1.0);
                } else if measure != "foraging" {
                    svg.line((px(0.0), dy - 4.0), (px(0.0), dy + 4.0), if dark { "#c5cfee" } else { MUTED }, 1.0);
                }
                for &d in &dots(cell) {
                    let col = if measure == "choosers" {
                        // Dark above the lead's line, pale below it.
                        if d > lead.threshold() {
                            if dark { "#ffffff" } else { INK }
                        } else if dark {
                            "#c5cfee"
                        } else {
                            "#8b93a7"
                        }
                    } else if measure == "foraging" || (-LEARNER_INDEX..=LEARNER_INDEX).contains(&d) {
                        if dark { "#c5cfee" } else { "#8b93a7" }
                    } else if d < -LEARNER_INDEX {
                        WRONG
                    } else if dark {
                        "#ffffff"
                    } else {
                        INK
                    };
                    svg.dot(px(d), dy, 1.9, col, 0.9);
                }
            }
            if totals {
                let (k, of) = count(&row_cells);
                svg.text(gx + l.cols as f64 * (cw + gap) + 28.0, ty + ch * 0.5 + 4.0, &format!("{k} of {of}"), 11.0, "middle", MUTED, 400);
            }
        }
        if totals {
            let ty = y + l.rows as f64 * (ch + gap) + 16.0;
            svg.text(bx, ty, "all", 10.5, "start", MUTED, 400);
            let mut whole = Vec::new();
            for c in 0..l.cols {
                let col: Vec<&CellData> = (0..l.rows).filter_map(|r| cell_at(&place(axes, block, r, c))).collect();
                let (k, of) = count(&col);
                svg.text(gx + c as f64 * (cw + gap) + cw * 0.5, ty, &format!("{k} of {of}"), 11.0, "middle", MUTED, 400);
                whole.extend(col);
            }
            let (k, of) = count(&whole);
            svg.text(gx + l.cols as f64 * (cw + gap) + 28.0, ty, &format!("{k} of {of}"), 11.0, "middle", MUTED, 400);
        }
    }
    let note = match measure {
        "learners" => "A learner is a seed whose learning index, from its run's own probe over the last tenth of the run, is above 0.1. A dot is one seed on that index. Orange learns the wrong way round.",
        "index" => "The learning index is each run's own probe, averaged over the last tenth of the run. A dot is one seed.",
        "choosers" if lead == Lead::Strict => "A chooser is a population whose share of approaches to good food, in the second half of life in the worse of its home worlds, is above 0.6. A dot is one seed on that share. The short tick is the old line of 0.5, and the small count is by it.",
        "choosers" => "A chooser is a population whose share of approaches to good food, in the second half of life in the worse of its home worlds, is above 0.5, the old verdict. A dot is one seed on that share. The short tick is the stricter line of 0.6, and the small count is by it.",
        _ => "Foraging is mean net energy from food per creature, over each seed's last five generations. A dot is one seed.",
    };
    let foot = svg.h + 22.0;
    svg.text(16.0, foot, note, 10.0, "start", MUTED, 400);
    Ok(svg.finish(16.0))
}

/// A tick spacing of 1, 2 or 5 times a power of ten that gives about `want` ticks.
fn tick_step(span: f64, want: f64) -> f64 {
    let raw = (span / want).max(1e-12);
    let pow = 10f64.powf(raw.log10().floor());
    let m = raw / pow;
    pow * if m < 1.5 { 1.0 } else if m < 3.5 { 2.0 } else if m < 7.5 { 5.0 } else { 10.0 }
}

/// A logged series thinned to at most `keep` points: the mean of each
/// bucket of generations, at the bucket's middle. Gaps (generations with
/// no probe) are left out.
fn thin(series: &[f64], keep: usize) -> Vec<(f64, f64)> {
    let size = series.len().div_ceil(keep.max(1)).max(1);
    series
        .chunks(size)
        .enumerate()
        .filter_map(|(k, chunk)| {
            let v: Vec<f64> = chunk.iter().copied().filter(|x| x.is_finite()).collect();
            (!v.is_empty()).then(|| (k as f64 * size as f64 + (chunk.len() as f64 - 1.0) * 0.5, mean(&v)))
        })
        .collect()
}

fn run_series(dir: &Path, column: &str) -> Result<Vec<Vec<f64>>, String> {
    let (_, m) = runner::load_run(dir)?;
    let mut out = Vec::new();
    for &seed in &m.seeds {
        if let Ok(mut c) = store::read_cols(&runner::seed_dir(dir, seed).join("generations.parquet"), &[column]) {
            out.push(c.remove(0));
        }
    }
    if out.iter().all(|s| s.iter().all(|x| !x.is_finite())) {
        return Err(format!("{}: no column '{column}' with values in this run's logs", dir.display()));
    }
    Ok(out)
}

/// The mean over seeds at each generation, leaving out seeds with no value there.
fn mean_line(seeds: &[Vec<f64>]) -> Vec<f64> {
    let n = seeds.iter().map(Vec::len).max().unwrap_or(0);
    (0..n).map(|g| mean(&seeds.iter().filter_map(|s| s.get(g).copied()).filter(|x| x.is_finite()).collect::<Vec<_>>())).collect()
}

/// Curves across generations. A run gives one panel. A sweep gives one
/// panel per cell on the grid of its axes, all on one scale. Each panel has
/// a thin line per seed and a dark line for their mean.
fn curves(panels: &[(String, Vec<usize>, Vec<Vec<f64>>)], axes: &[(String, Vec<String>)], column: &str, title: &str) -> (String, String) {
    let n = axes.len();
    let l = lay(axes);
    let single = panels.len() == 1 && n == 0;
    let (pw, ph) = if single { (620.0, 300.0) } else { (210.0, 120.0) };
    let (gap_x, gap_y, left, head_h) = (18.0, 32.0, 56.0, if n >= 1 { 34.0 } else { 0.0 });
    let thinned: Vec<Vec<Vec<(f64, f64)>>> = panels.iter().map(|p| p.2.iter().map(|s| thin(s, 160)).collect()).collect();
    let means: Vec<Vec<(f64, f64)>> = panels.iter().map(|p| thin(&mean_line(&p.2), 160)).collect();
    let ys: Vec<f64> = thinned.iter().flatten().flatten().map(|p| p.1).collect();
    let (ymin, ymax) = (ys.iter().copied().fold(f64::INFINITY, f64::min), ys.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let step = tick_step((ymax - ymin).max(1e-9), 3.0);
    let (y0, y1) = ((ymin / step).floor() * step, (ymax / step).ceil() * step);
    let gens = panels.iter().flat_map(|p| p.2.iter().map(Vec::len)).max().unwrap_or(1).max(2) as f64;
    let digits = if step >= 1.0 { 0 } else if step >= 0.1 { 1 } else if step >= 0.01 { 2 } else { 3 };

    let mut svg = Svg::new();
    svg.text(16.0, 26.0, title, 14.0, "start", INK, 600);
    let title_h = if n > 2 { 24.0 } else { 0.0 };
    let block_h = title_h + head_h + l.rows as f64 * (ph + gap_y);
    for (b, block) in l.blocks.iter().enumerate() {
        let mut y = 44.0 + b as f64 * (block_h + 20.0);
        if n > 2 {
            svg.text(16.0, y + 12.0, &block_title(axes, block), 12.0, "start", INK, 600);
            y += title_h;
        }
        let gx = 16.0 + left + if n >= 2 { 44.0 } else { 0.0 };
        if n >= 1 {
            let span = l.cols as f64 * (pw + gap_x) - gap_x;
            svg.text(gx + span * 0.5, y + 10.0, &axes[n - 1].0, 10.5, "middle", MUTED, 400);
            for c in 0..l.cols {
                svg.text(gx + c as f64 * (pw + gap_x) + pw * 0.5, y + 27.0, &axes[n - 1].1[c], 12.0, "middle", INK, 600);
            }
            if n >= 2 {
                svg.text(16.0, y + 27.0, &axes[n - 2].0, 10.5, "start", MUTED, 400);
            }
            y += head_h;
        }
        for r in 0..l.rows {
            let py = y + r as f64 * (ph + gap_y);
            if n >= 2 {
                svg.text(16.0, py + ph * 0.5 + 4.0, &axes[n - 2].1[r], 12.0, "start", INK, 600);
            }
            for c in 0..l.cols {
                let px = gx + c as f64 * (pw + gap_x);
                let Some(k) = panels.iter().position(|p| p.1 == place(axes, block, r, c)) else { continue };
                let sx = |g: f64| px + g / (gens - 1.0) * pw;
                let sy = |v: f64| py + ph - (v - y0) / (y1 - y0).max(1e-12) * ph;
                // Rules at the ticks, with labels on the first column only.
                let mut v = y0;
                while v <= y1 + step * 0.5 {
                    svg.line((px, sy(v)), (px + pw, sy(v)), RULE, if v.abs() < step * 1e-6 { 1.2 } else { 0.6 });
                    if c == 0 {
                        svg.text(px - 6.0, sy(v) + 3.5, &num(v, digits), 9.5, "end", MUTED, 400);
                    }
                    v += step;
                }
                for s in &thinned[k] {
                    svg.path(&s.iter().map(|p| (sx(p.0), sy(p.1))).collect::<Vec<_>>(), SEED, 0.7, 0.28);
                }
                svg.path(&means[k].iter().map(|p| (sx(p.0), sy(p.1))).collect::<Vec<_>>(), INK, 1.6, 1.0);
                if r == l.rows - 1 {
                    svg.text(px, py + ph + 13.0, "0", 9.5, "start", MUTED, 400);
                    svg.text(px + pw, py + ph + 13.0, &format!("{}", gens as u64), 9.5, "end", MUTED, 400);
                }
            }
        }
    }
    let foot = svg.h + 20.0;
    svg.text(16.0, foot, &format!("{} against generation. A thin line is one seed and the dark line is their mean.{}", capital(&words(column)), if panels.len() > 1 { " All panels share one scale." } else { "" }), 10.0, "start", MUTED, 400);
    // The data: the mean line of every panel, generation by generation.
    let mut head = vec!["generation".to_string()];
    head.extend(panels.iter().map(|p| if p.0.is_empty() { "mean".to_string() } else { p.0.clone() }));
    let lines: Vec<Vec<f64>> = panels.iter().map(|p| mean_line(&p.2)).collect();
    let rows: Vec<Vec<String>> = (0..gens as usize).map(|g| std::iter::once(g.to_string()).chain(lines.iter().map(|l| l.get(g).map_or(String::new(), |v| if v.is_finite() { format!("{v:.6}") } else { String::new() }))).collect()).collect();
    (svg.finish(16.0), to_csv(&head, &rows))
}

/// Draw every figure of a spec file. Returns the JSON reply of `em
/// figures` and its text.
///
/// `lead` is the verdict on choosing by cue asked for on the command line.
/// It wins over the spec's own `verdict`, and with neither the stricter
/// verdict leads.
pub fn figures(spec_path: &Path, lead: Option<Lead>) -> Result<(Value, String), String> {
    let text = std::fs::read_to_string(spec_path).map_err(|e| format!("{}: {e}", spec_path.display()))?;
    let spec: Spec = serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", spec_path.display()))?;
    let lead = match (lead, &spec.verdict) {
        (Some(l), _) => l,
        (None, Some(v)) => Lead::parse(v).map_err(|_| format!("{}: verdict must be strict or old", spec_path.display()))?,
        (None, None) => Lead::Strict,
    };
    // A sweep, with the home test of a saved reply where a figure names one.
    let sweep_of = |f: &Fig, manifest: &Path| -> Result<SweepData, String> {
        let mut sw = load_sweep(manifest)?;
        if let Some(reply) = &f.learners {
            add_home(&mut sw, Path::new(reply))?;
        }
        Ok(sw)
    };
    let out = spec_path.parent().unwrap_or(Path::new(".")).join(&spec.out);
    let mut done = Vec::new();
    let mut said = String::new();
    for f in &spec.figures {
        if f.name.is_empty() || f.name.contains(['/', '\\']) {
            return Err(format!("figure name '{}' must be a plain file name", f.name));
        }
        let need_sweep = || f.sweep.as_deref().map(Path::new).ok_or(format!("{}: a {} needs `sweep: runs/NAME.sweep.json`", f.name, f.kind));
        let mut files = Vec::new();
        let mut put = |ext: &str, body: &str| -> Result<(), String> {
            let p = out.join(format!("{}.{ext}", f.name));
            write(&p, body)?;
            files.push(p.display().to_string());
            Ok(())
        };
        match f.kind.as_str() {
            "grid" => {
                let sw = sweep_of(f, need_sweep()?)?;
                let measure = f.measure.as_deref().unwrap_or("learners");
                if measure == "choosers" && f.learners.is_none() {
                    return Err(format!("{}: the measure choosers needs `learners: FILE`, a saved reply of em learners --home on this sweep", f.name));
                }
                put("svg", &grid(&sw, measure, f.title.as_deref(), lead)?)?;
                let (head, rows) = sweep_table(&sw, lead);
                put("csv", &to_csv(&head, &rows))?;
            }
            "table" => {
                let sw = sweep_of(f, need_sweep()?)?;
                let (head, rows) = sweep_table(&sw, lead);
                let mut md = format!("| {} |\n| {} |\n", head.join(" | "), head.iter().map(|_| "---").collect::<Vec<_>>().join(" | "));
                for r in &rows {
                    md += &format!("| {} |\n", r.join(" | "));
                }
                put("md", &md)?;
                put("csv", &to_csv(&head, &rows))?;
            }
            "curves" => {
                let column = f.column.as_deref().unwrap_or("foraging");
                let (panels, axes, default_title) = match (&f.sweep, &f.run) {
                    (Some(s), None) => {
                        let sw = load_sweep(Path::new(s))?;
                        let mut panels = Vec::new();
                        for c in &sw.cells {
                            let label = c.settings.iter().filter(|s| sw.cells.iter().any(|o| o.settings.iter().any(|t| t.0 == s.0 && t.1 != s.1))).map(|s| format!("{}={}", s.0.rsplit('.').next().unwrap_or(&s.0), s.1)).collect::<Vec<_>>().join(" ");
                            if !c.seeds.is_empty() {
                                panels.push((label, c.at.clone(), run_series(&c.dir, column)?));
                            }
                        }
                        (panels, sw.axes.clone(), format!("{}: {}", sw.name, words(column)))
                    }
                    (None, Some(r)) => {
                        let dir = Path::new(r);
                        let name = runner::load_run(dir)?.1.name;
                        (vec![(String::new(), Vec::new(), run_series(dir, column)?)], Vec::new(), format!("{name}: {}", words(column)))
                    }
                    _ => return Err(format!("{}: curves need either `sweep:` or `run:`", f.name)),
                };
                if panels.is_empty() {
                    return Err(format!("{}: nothing on disk to draw", f.name));
                }
                let (svg, csv) = curves(&panels, &axes, column, f.title.as_deref().unwrap_or(&default_title));
                put("svg", &svg)?;
                put("csv", &csv)?;
            }
            other => return Err(format!("{}: no kind '{other}' (grid, curves or table)", f.name)),
        }
        said += &format!("  {:<28} {:<7} {}\n", f.name, f.kind, files.iter().map(|p| Path::new(p).file_name().unwrap_or_default().to_string_lossy().to_string()).collect::<Vec<_>>().join(", "));
        done.push(json!({ "name": f.name, "kind": f.kind, "files": files }));
    }
    let text = format!("{} figures written to {}\n{said}", done.len(), out.display());
    Ok((json!({ "spec": spec_path.display().to_string(), "out": out.display().to_string(), "verdict": lead.name(), "figures": done }), text.trim_end().to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use em_engine::runner::Options;

    /// A spec with every kind of figure is drawn from a small sweep, the
    /// files are whole SVG and CSV, and drawing again gives the same bytes.
    #[test]
    fn figures_are_drawn_from_logs_and_repeat_exactly() {
        let base: PathBuf = std::env::temp_dir().join(format!("em-figures-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("configs")).unwrap();
        std::fs::write(base.join("configs/fig-base.yaml"), "name: fig\nworld: { size: [32, 32], food_count: 96 }\npopulation: 40\nlifetime_ticks: 120\ngenerations: 12\nbrain: { architecture: insect, max_hidden: 8 }\nprobes: [learning]\nprobe: { sample: 16, every_generations: 3 }\nlog: { checkpoint_every: 12, replay_every: 0 }\n").unwrap();
        std::fs::write(base.join("configs/fig.sweep.yaml"), "name: fig\nbase: fig-base.yaml\nseeds: 3\naxes:\n  world.fixity: [1.0, 0.5]\n  world.reliability: [1.0, 0.75]\n").unwrap();
        let runs = base.join("runs");
        let sw = sweep::load(&base.join("configs/fig.sweep.yaml"), &runs).unwrap();
        sweep::run(&sw, &runs, 3, &Options { threads: 2, ..Default::default() }).unwrap();
        let manifest = sweep::manifest_path(&runs, "fig");
        let one = Path::new(&sw.cells[0].run_dir).file_name().unwrap().to_string_lossy().to_string();
        let spec = base.join("figures.yaml");
        std::fs::write(&spec, format!("figures:\n  - {{ name: g, kind: grid, sweep: {m} }}\n  - {{ name: gi, kind: grid, sweep: {m}, measure: index }}\n  - {{ name: c, kind: curves, sweep: {m}, column: foraging }}\n  - {{ name: r, kind: curves, run: {r}, column: learning_index_mean }}\n  - {{ name: t, kind: table, sweep: {m} }}\n", m = manifest.display(), r = runs.join(&one).display())).unwrap();
        let (reply, _) = figures(&spec, None).unwrap();
        assert_eq!(reply["figures"].as_array().unwrap().len(), 5);
        let read = |name: &str| std::fs::read_to_string(base.join("figures").join(name)).unwrap();
        for name in ["g.svg", "gi.svg", "c.svg", "r.svg"] {
            let svg = read(name);
            assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>") && !svg.contains("NaN") && !svg.contains("inf"), "{name}");
        }
        // The grid's table has one row per cell and the numbers of the logs.
        let table = read("g.csv");
        let rows: Vec<&str> = table.lines().collect();
        assert_eq!(rows[0], "fixity,reliability,seeds,learners,wrong_way,index_mean,foraging_mean");
        assert_eq!(rows.len(), 5);
        let first: Vec<&str> = rows[1].split(',').collect();
        let dir = runs.join(&one);
        let logged: Vec<f64> = (0..3).filter_map(|s| runner::run_index(&dir, s)).map(|x| x.0).collect();
        assert_eq!(first[2], "3");
        assert_eq!(first[5], format!("{:.4}", mean(&logged)));
        assert!(read("t.md").lines().count() == 6 && read("c.csv").lines().count() == 13);
        // Four panels in the sweep's curves, one in the run's.
        assert_eq!(read("c.csv").lines().next().unwrap().split(',').count(), 5);
        assert_eq!(read("r.csv").lines().next().unwrap(), "generation,mean");
        let before: Vec<String> = ["g.svg", "c.svg", "r.svg", "t.md", "g.csv"].iter().map(|n| read(n)).collect();
        figures(&spec, None).unwrap();
        let after: Vec<String> = ["g.svg", "c.svg", "r.svg", "t.md", "g.csv"].iter().map(|n| read(n)).collect();
        assert!(before == after, "drawing the same logs twice gave different bytes");
        // Mistakes are said plainly.
        std::fs::write(&spec, "figures:\n  - { name: x, kind: pie, sweep: nowhere }\n").unwrap();
        assert!(figures(&spec, None).unwrap_err().contains("no kind 'pie'"));
        // Choosers at home, from a saved reply of em learners --home. The
        // stricter verdict leads, with the old one beside it, and the old
        // one leads when asked for, by the spec or by the command line.
        let o = crate::learners::LearnersOpt { threshold: 0.1, home: true, versions: vec![], threads: 2, quiet: true, at: Default::default(), cue_reliability: None, switch: false, lead: Lead::Strict, predators: false };
        let (home, _) = crate::learners::learners(&manifest, &o).unwrap();
        let saved = base.join("home.json");
        std::fs::write(&saved, serde_json::to_string(&home).unwrap()).unwrap();
        let write_spec = |verdict: &str| std::fs::write(&spec, format!("{verdict}figures:\n  - {{ name: h, kind: grid, sweep: {m}, measure: choosers, learners: {s} }}\n  - {{ name: ht, kind: table, sweep: {m}, learners: {s} }}\n", m = manifest.display(), s = saved.display())).unwrap();
        write_spec("");
        let (reply, _) = figures(&spec, None).unwrap();
        assert_eq!(reply["verdict"], "strict");
        let (strict_svg, strict_csv) = (read("h.svg"), read("h.csv"));
        assert!(strict_svg.contains("by the stricter verdict") && strict_svg.contains(" old</text>"));
        let head = strict_csv.lines().next().unwrap();
        assert!(head.ends_with("home_tested,choosers_strict,choosers_old"), "{head}");
        let col = |csv: &str, name: &str| -> Vec<u64> {
            let at = csv.lines().next().unwrap().split(',').position(|h| h == name).unwrap();
            csv.lines().skip(1).map(|l| l.split(',').nth(at).unwrap().parse().unwrap()).collect()
        };
        // The counts are those of the reply, cell by cell.
        let cells = home["cells"].as_array().unwrap();
        assert_eq!(col(&strict_csv, "choosers_strict"), cells.iter().map(|c| c["home"]["chooses_by_cue_strict"].as_u64().unwrap()).collect::<Vec<_>>());
        assert_eq!(col(&strict_csv, "choosers_old"), cells.iter().map(|c| c["home"]["chooses_by_cue"].as_u64().unwrap()).collect::<Vec<_>>());
        assert_eq!(col(&strict_csv, "home_tested"), vec![3; 4]);
        write_spec("verdict: old\n");
        assert_eq!(figures(&spec, None).unwrap().0["verdict"], "old");
        let old_svg = read("h.svg");
        assert!(old_svg.contains("by the old verdict") && old_svg.contains(" strict</text>") && old_svg != strict_svg);
        assert!(read("h.csv").lines().next().unwrap().ends_with("home_tested,choosers_old,choosers_strict"));
        assert!(read("ht.md").contains("choosers_old"));
        // The command line wins over the file.
        assert_eq!(figures(&spec, Some(Lead::Strict)).unwrap().0["verdict"], "strict");
        assert_eq!(read("h.svg"), strict_svg);
        std::fs::write(&spec, format!("figures:\n  - {{ name: x, kind: grid, sweep: {}, measure: choosers }}\n", manifest.display())).unwrap();
        assert!(figures(&spec, None).unwrap_err().contains("needs `learners: FILE`"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
