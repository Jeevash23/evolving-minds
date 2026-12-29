//! The sweep screen: every cell of a sweep on a grid over its axes.
//!
//! The last axis runs across and the one before it runs down. Axes before
//! those make one small grid for each of their values. A tile shows what
//! the seeds of its cell logged about themselves, on the measure chosen
//! above the grid. The tiles marked "all" pool the seeds of a row, of a
//! column, or of the whole grid.

use super::overview::{band, curve, figure};
use super::*;
use crate::data::{Alike, Curve, SweepCell, SweepData, Tested, Way};
use em_engine::runner::{HOME_CUE_SHARE, HOME_CUE_SHARE_STRICT, LEARNER_INDEX};

/// The measures a tile can show, each with the line that explains it.
pub(super) const MEASURES: [(&str, &str); 7] = [
    ("Learners", "Seeds whose learning index is above 0.1. The index is each run's own probe, averaged over its last tenth. A dot is one seed"),
    ("Learning index", "Mean learning index over the seeds of a cell, from each run's own probe. A dot is one seed"),
    ("Foraging, last 5", "Mean net energy from food per creature, over each seed's last five generations. A dot is one seed"),
    ("Progress", "Generations done, of those asked for, over all the seeds of a cell, and how many seeds are finished"),
    // How alike the seeds of a cell ended, read from an em converge reply.
    ("Alike: behaviour", "Seeds of a cell that choose by the good cue in the home test, and how many pairs of seeds share a verdict, from em converge. A dot is one seed, at its share of approaches to good food, and a seed right of the line chooses. The stricter verdict leads, a share above 0.6, with the count by the old line of 0.5 under it. v leads with the old one"),
    ("Alike: parts", "Pairs of seeds of a cell that need the same parts of the brain for what they do, from em converge. The small number is how many such solutions there are. Click a cell for its seeds and what each needs"),
    ("Alike: wiring", "Convergence index of born wiring over the pairs of seeds of a cell, from em converge. 1 is the same wiring and 0 is no closer than two random starts"),
];

/// The first of the measures that come from a converge reply.
const ALIKE: usize = 4;

/// What the tiles show over the generations, for the measures that every
/// generation has. The first two are about one number, the index.
const OVER_TIME: [&str; 3] = [
    "Learning index. The line is the median of the seeds of a cell and the band their middle half. A learner ends above the broken line at 0.1. The large number counts the learners at the end. Every tile has the same scale",
    "Learning index. The line is the median of the seeds of a cell and the band their middle half. A learner ends above the broken line at 0.1. The large number is the mean of the seeds at the end. Every tile has the same scale",
    "Mean net energy from food per creature. The line is the median of the seeds of a cell and the band their middle half. The large number is the mean of the seeds at the end. Every tile has the same scale",
];

const TILE_H: f32 = 80.0;
const TOTAL_W: f32 = 116.0;
const TOTAL_H: f32 = 46.0;
const TILE_GAP: f32 = 8.0;
const BLOCK_GAP: f32 = 40.0;

/// What some cells say on one measure.
struct Reading {
    big: String,
    small: String,
    /// A second line under those two, where a tile has room for one.
    more: String,
    /// The number a tile is coloured by, before it is put on the sweep's
    /// scale. None when there is nothing to show yet.
    value: Option<f64>,
}

/// A tile chosen for comparing: what it is and its count, of learners or,
/// on the measure of behaviour, of populations that choose by cue.
#[derive(Clone, PartialEq)]
pub(super) struct Pick {
    key: u64,
    what: String,
    count: u64,
    seeds: u64,
}

/// Two-sided Fisher exact test of a/n against b/m. The same sum as
/// `em fisher` (crates/cli/src/learners.rs), so the app and the command
/// give the same p value.
fn fisher(a: u64, n: u64, b: u64, m: u64) -> f64 {
    let lc = |n: u64, k: u64| -> f64 { (1..=k).map(|i| ((n - k + i) as f64).ln() - (i as f64).ln()).sum() };
    let (r, k, t) = (n, a + b, n + m);
    let p = |x: u64| (lc(r, x) + lc(t - r, k - x) - lc(t, k)).exp();
    let p0 = p(a);
    let lo = k.saturating_sub(t - r);
    let hi = r.min(k);
    (lo..=hi).map(p).filter(|&q| q <= p0 * (1.0 + 1e-9)).sum::<f64>().min(1.0)
}

fn counts(cells: &[&SweepCell]) -> (u64, u64) {
    let index = cells.iter().flat_map(|c| c.index.iter());
    (index.clone().filter(|&&x| x > LEARNER_INDEX).count() as u64, index.count() as u64)
}

fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

fn seeds_text(n: usize) -> String {
    if n == 1 { "1 seed".to_string() } else { format!("{n} seeds") }
}

/// The dots of a tile: a value for each seed, the ends of the scale, and
/// the line a seed has to pass to count, if there is one. On the learning
/// index zero is marked too, and seeds that learn the wrong way round.
#[derive(Clone, Copy)]
struct Strip<'a> {
    values: &'a [f64],
    /// Which seed each is, and the run they are of.
    seeds: &'a [u32],
    dir: &'a Path,
    ends: (f64, f64),
    line: Option<f64>,
    index: bool,
}

/// The curve of a tile, on the scale that all tiles share.
#[derive(Clone, Copy)]
struct Drawn<'a> {
    curve: &'a Curve,
    ends: (f64, f64),
    generations: usize,
    /// What a generation is called.
    step: &'static str,
    line: Option<f64>,
    /// The generation pointed at, in any of the tiles.
    at: Option<usize>,
    /// The numbers of the axes stand beside the tiles of the first column
    /// and under those of the last row.
    first: bool,
    last: bool,
}

/// A tile the keyboard can go to: where it is, from the top of the grid,
/// and what Enter and Space do there.
pub(super) struct Target {
    at: Rect,
    click: Option<Click>,
    pick: Option<Pick>,
    total: bool,
}

/// The tile next to `from` in a direction: the nearest one that lies that
/// way, with a step aside counted as three steps ahead.
fn beside(tiles: &[Rect], from: usize, dir: (f32, f32)) -> Option<usize> {
    let mid = |r: &Rect| (r.x + r.w * 0.5, r.y + r.h * 0.5);
    let (x, y) = mid(tiles.get(from)?);
    let cost = |r: &Rect| {
        let (dx, dy) = (mid(r).0 - x, mid(r).1 - y);
        let ahead = dx * dir.0 + dy * dir.1;
        let aside = (dx * dir.1 - dy * dir.0).abs();
        (ahead > 4.0).then_some(ahead + 3.0 * aside)
    };
    tiles.iter().enumerate().filter_map(|(i, r)| cost(r).map(|c| (c, i))).min_by(|a, b| a.0.total_cmp(&b.0)).map(|b| b.1)
}

/// A path as one word for a shell.
fn quoted(p: &Path) -> String {
    let s = p.display().to_string();
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "/._-+=:@".contains(c)) { s } else { format!("'{}'", s.replace('\'', "'\\''")) }
}

/// How one tile is drawn.
struct Tile<'a> {
    reading: &'a Reading,
    /// Strength of the fill, 0 to 1. None draws an open tile, for totals.
    heat: Option<f32>,
    /// One dot per seed.
    strip: Option<Strip<'a>>,
    /// The measure over the generations, in place of the dots.
    drawn: Option<Drawn<'a>>,
    /// A progress bar instead of dots.
    bar: Option<f32>,
    /// The cell is not finished: how far it is, and whether it is at work.
    /// Drawn as a thin line along the foot of the tile.
    partial: Option<(f32, bool)>,
    click: Option<Click>,
    tip: String,
    key: u64,
    /// What choosing this tile for a comparison would add.
    pick: Option<Pick>,
}

impl Shell {
    pub fn open_sweep(&mut self, name: String) {
        if self.sweep_name.as_ref() != Some(&name) {
            self.picks.clear();
            self.parts = None;
        }
        self.sweep_name = Some(name);
        self.show_trash = false;
        self.go(Screen::Sweep);
    }

    /// Keys of the sweep screen. True if the key was used.
    pub(super) fn sweep_key(&mut self, key: Key) -> bool {
        match key {
            // Tiles chosen for comparing hold the counts of the measure and
            // the verdict they were chosen under, so a change lets them go.
            Key::Char('m') => self.act(Click::Measure((self.measure + 1) % MEASURES.len() as u8)),
            Key::Char(ch @ '1'..='7') => self.act(Click::Measure(ch as u8 - b'1')),
            Key::Char('c') if self.parts.is_none() => self.act(Click::Compare),
            Key::Char('t') if self.parts.is_none() && (self.measure as usize) < OVER_TIME.len() => self.act(Click::Curves),
            // Which verdict on choosing by cue leads: the stricter, or the old.
            Key::Char('v') => {
                self.old_verdict = !self.old_verdict;
                self.picks.clear();
            }
            Key::Esc if self.parts.is_some() => self.act(Click::Parts(None)),
            Key::Esc if self.compare => self.act(Click::Compare),
            Key::Delete => match self.sweep_name.clone() {
                Some(name) => self.act(Click::TrashSweep(name)),
                None => return false,
            },
            Key::PageUp => self.scroll = (self.scroll - self.view_h * 0.8).max(0.0),
            Key::PageDown => self.scroll += self.view_h * 0.8,
            Key::Up | Key::Down | Key::Left | Key::Right => {
                // Pools of cells can be reached only while comparing. There
                // is nothing else to do with one.
                let open: Vec<usize> = (0..self.tiles.len()).filter(|&i| self.compare || !self.tiles[i].total).collect();
                let rects: Vec<Rect> = open.iter().map(|&i| self.tiles[i].at).collect();
                let at = open.iter().position(|&i| i == self.tile_at);
                let dir = match key {
                    Key::Up => (0.0, -1.0),
                    Key::Down => (0.0, 1.0),
                    Key::Left => (-1.0, 0.0),
                    _ => (1.0, 0.0),
                };
                let to = match at {
                    // The first press shows where the keyboard is.
                    Some(k) if self.keyed => beside(&rects, k, dir).unwrap_or(k),
                    Some(k) => k,
                    None => 0,
                };
                let Some(&tile) = open.get(to) else { return true };
                self.tile_at = tile;
                self.keyed = true;
                let r = self.tiles[tile].at;
                self.scroll = self.scroll.min(r.y - 48.0).max(r.y + r.h + 8.0 - self.view_h).max(0.0);
            }
            Key::Enter | Key::Char(' ') if self.keyed => {
                let Some(tile) = self.tiles.get(self.tile_at) else { return false };
                let (click, pick) = (tile.click.clone(), tile.pick.clone());
                if self.compare || matches!(key, Key::Char(' ')) {
                    match pick.filter(|p| p.seeds > 0) {
                        Some(p) => {
                            self.compare = true;
                            self.act(Click::Pick(p));
                        }
                        None => self.say("There is nothing to count in that tile"),
                    }
                } else if let Some(click) = click {
                    self.act(click);
                }
            }
            _ => return false,
        }
        true
    }

    /// Move every cell of a sweep to the trash, as one step that Undo
    /// takes back.
    pub(super) fn sweep_to_trash(&mut self, name: String) -> Result<String, String> {
        let cells: Vec<Arc<RunInfo>> = self.runs.iter().filter(|r| !self.gone.contains(&r.dir) && r.sweep.as_ref().is_some_and(|s| s.0 == name)).cloned().collect();
        if cells.is_empty() {
            return Err("That sweep has no runs on disk".into());
        }
        if cells.iter().any(|r| r.active) {
            return Err("This sweep is at work. Stop it first, then move it to the trash".into());
        }
        let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
        for r in &cells {
            match data::trash_run(&r.dir) {
                Ok(to) => moved.push((to, r.dir.clone())),
                Err(e) => {
                    // All or nothing: put back what had already gone.
                    for (to, _) in &moved {
                        let _ = data::restore_run(to);
                    }
                    self.reload_trash();
                    return Err(e);
                }
            }
        }
        self.gone.extend(moved.iter().map(|m| m.1.clone()));
        if self.run_dir.as_ref().is_some_and(|d| moved.iter().any(|m| m.1 == *d)) {
            self.run_dir = None;
        }
        let n = moved.len();
        self.undo = moved;
        self.offer_undo = true;
        if matches!(self.screen, Screen::Sweep | Screen::Run | Screen::Lineage) {
            self.go(Screen::Runs);
        }
        self.reload_trash();
        Ok(format!("Moved the sweep {name} to the trash, {}", if n == 1 { "1 cell".to_string() } else { format!("{n} cells") }))
    }

    /// The line on the worst approach share that the lead verdict draws.
    fn lead_line(&self) -> f64 {
        if self.old_verdict {
            HOME_CUE_SHARE
        } else {
            HOME_CUE_SHARE_STRICT
        }
    }

    /// What Compare counts on a measure: (how many, of how many). On the
    /// measure of behaviour it is the populations that choose by cue at
    /// home by the lead verdict, which is what its tiles show. On every
    /// other measure it is learners by the run's own probe.
    fn compared(&self, measure: usize, cells: &[&SweepCell]) -> (u64, u64) {
        if measure != 4 {
            return counts(cells);
        }
        cells.iter().filter_map(|c| c.alike.as_ref()).fold((0, 0), |(k, n), a| (k + a.by_line(self.lead_line()).0, n + if a.shares.is_empty() { a.populations } else { a.shares.len() as u64 }))
    }

    /// The name of what Compare counts on a measure.
    fn compared_name(&self, measure: usize) -> &'static str {
        match (measure, self.old_verdict) {
            (4, false) => "populations that choose by cue at home, by the stricter verdict",
            (4, true) => "populations that choose by cue at home, by the old verdict",
            _ => "learners",
        }
    }

    /// What a set of cells says on a measure, with their seeds pooled.
    fn reading(&self, measure: usize, cells: &[&SweepCell]) -> Reading {
        let nothing = |small: &str| Reading { big: "--".into(), small: small.into(), more: String::new(), value: None };
        if measure >= ALIKE {
            // em converge compares the seeds inside one cell, so a pool of
            // cells has no number of its own.
            let [cell] = cells else { return nothing("cells only") };
            let no_reply = self.sweep.as_ref().is_some_and(|s| s.converge.is_none());
            let Some(a) = &cell.alike else { return nothing(if no_reply { "no reply yet" } else { "not in the reply" }) };
            let pct = |x: f64| if x.is_nan() { "--".to_string() } else { format!("{:.0}%", 100.0 * x) };
            return match measure {
                4 => {
                    // Both verdicts from the seeds' own shares. The lead
                    // one is large and the other is beside it.
                    let (lead, other, name) = if self.old_verdict { (HOME_CUE_SHARE, HOME_CUE_SHARE_STRICT, "strict line") } else { (HOME_CUE_SHARE_STRICT, HOME_CUE_SHARE, "old line") };
                    let ((k, agree), (k_other, _)) = (a.by_line(lead), a.by_line(other));
                    let n = if a.shares.is_empty() { a.populations } else { a.shares.len() as u64 };
                    // Seeds that all fail the test agree too, so how many
                    // choose comes first.
                    let big = if k == 0 { "None".to_string() } else { k.to_string() };
                    Reading { big, small: format!("of {n} choose"), more: format!("{} of pairs agree · {name} {k_other}", pct(agree)), value: (n > 0).then_some(k as f64 / n as f64) }
                }
                5 => {
                    let none = a.by_line(self.lead_line()).0 == 0;
                    Reading { big: pct(a.solution_agreement), small: format!("{} {}", num(a.solutions, 1), if a.solutions == 1.0 { "solution" } else { "solutions" }), more: if none { "none choose".into() } else { String::new() }, value: (!a.solution_agreement.is_nan()).then_some(a.solution_agreement) }
                }
                _ => Reading { more: String::new(), big: if a.wiring.is_nan() { "--".into() } else { num(a.wiring, 3) }, small: format!("distance {}", num(a.wiring_distance, 2)), value: (!a.wiring.is_nan()).then_some(a.wiring) },
            };
        }
        let started = cells.iter().any(|c| c.seeds > 0);
        if measure == 3 {
            let (mut done, mut want, mut complete, mut total) = (0u64, 0u64, 0usize, 0usize);
            for cell in cells {
                if let Some(info) = self.runs.iter().find(|r| r.dir == cell.dir) {
                    let (d, w) = info.progress();
                    done += d;
                    want += w;
                    if let Some(s) = &info.status {
                        complete += s.seeds_complete;
                        total += s.seeds_total;
                    }
                }
            }
            if want == 0 {
                return nothing("not started");
            }
            return Reading { big: format!("{}%", done * 100 / want), small: format!("{complete} of {total} seeds"), more: String::new(), value: Some(done as f64 / want as f64) };
        }
        let index: Vec<f64> = cells.iter().flat_map(|c| c.index.iter().copied()).collect();
        let forage: Vec<f64> = cells.iter().flat_map(|c| c.foraging.iter().copied()).collect();
        let n = if measure == 2 { forage.len() } else { index.len() };
        if n == 0 {
            // Folders of a sweep are made at its start. A cell with no
            // generation done yet is waiting for its turn.
            let moved = cells.iter().any(|c| self.runs.iter().find(|r| r.dir == c.dir).is_some_and(|r| r.progress().0 > 0));
            return nothing(if !started { "not started" } else if !moved { "waiting" } else if measure == 2 { "nothing logged" } else { "not probed" });
        }
        match measure {
            0 => {
                let learners = index.iter().filter(|&&x| x > LEARNER_INDEX).count();
                let wrong = index.iter().filter(|&&x| x < -LEARNER_INDEX).count();
                let small = if wrong > 0 { format!("of {n} · {wrong} wrong way") } else { format!("of {n}") };
                Reading { big: learners.to_string(), small, more: String::new(), value: Some(learners as f64 / n as f64) }
            }
            1 => {
                let m = mean(&index).unwrap_or(0.0);
                Reading { big: num(m, 3), small: seeds_text(n), more: String::new(), value: Some(m) }
            }
            _ => {
                let m = mean(&forage).unwrap_or(0.0);
                Reading { big: num(m, 2), small: seeds_text(n), more: String::new(), value: Some(m) }
            }
        }
    }

    /// Everything known about some cells, in words, for a tooltip.
    fn account(&self, what: &str, cells: &[&SweepCell], opens: bool) -> String {
        if self.measure as usize >= ALIKE {
            // How alike the seeds of this cell ended, in words.
            let [cell] = cells else { return format!("{what}. em converge compares the seeds inside one cell, so there is no number for several cells together") };
            let Some(a) = &cell.alike else { return format!("{what}. This cell is not in the converge reply") };
            let ((strict, strict_agree), (old, old_agree)) = (a.by_line(HOME_CUE_SHARE_STRICT), a.by_line(HOME_CUE_SHARE));
            let mut s = format!("{what}. By the stricter verdict {strict} of {} seeds choose by cue at home and {:.0}% of pairs of seeds share a verdict. By the old verdict {old} choose and {:.0}% of pairs agree. ", a.shares.len(), 100.0 * strict_agree, 100.0 * old_agree);
            s += if a.by_old_rule { "The reply compared parts and wiring by the old verdict. " } else { "The reply compared parts and wiring by the stricter verdict. " };
            s += &format!("{:.0}% of pairs share a solution, a verdict with the parts of the brain it needs. The seeds divide into {} solutions, and the commonest holds {:.0}% of them", 100.0 * a.solution_agreement, num(a.solutions, 1), 100.0 * a.commonest_share);
            if !a.commonest.is_empty() {
                s += &format!(" ({})", a.commonest);
            }
            s += &format!(". Born wiring: index {}, distance {}", num(a.wiring, 3), num(a.wiring_distance, 2));
            if self.measure == 5 && !a.tested.is_empty() {
                s += ". Click for its seeds and the parts each of them needs";
            } else if opens {
                s += ". Click to open the run";
            }
            return s;
        }
        let index: Vec<f64> = cells.iter().flat_map(|c| c.index.iter().copied()).collect();
        let forage: Vec<f64> = cells.iter().flat_map(|c| c.foraging.iter().copied()).collect();
        let last = if cells.iter().any(|c| c.eco) { "over the last five epochs" } else { "over the last five generations" };
        // A seed whose log is damaged is in none of these numbers.
        let lost: usize = cells.iter().map(|c| c.unread).sum();
        let lost = if lost > 0 { format!(". The logs of {} cannot be read and are left out", seeds_text(lost)) } else { String::new() };
        if index.is_empty() && forage.is_empty() {
            return format!("{what}. Nothing logged yet{lost}");
        }
        if index.is_empty() {
            return format!("{what}. Foraging {} {last}. The learning probe has not run{lost}{}", num(mean(&forage).unwrap_or(0.0), 2), if opens { ". Click to open the run" } else { "" });
        }
        let learners = index.iter().filter(|&&x| x > LEARNER_INDEX).count();
        let wrong = index.iter().filter(|&&x| x < -LEARNER_INDEX).count();
        let mut s = format!("{what}. {learners} of {} seeds are learners", index.len());
        if wrong > 0 {
            s += &format!(", {wrong} learn the wrong way round");
        }
        s += &format!(". Mean index {}, foraging {} {last}", num(mean(&index).unwrap_or(0.0), 3), num(mean(&forage).unwrap_or(0.0), 2));
        s += &lost;
        if opens {
            s += ". Click to open the run";
        }
        s
    }

    fn tile(&mut self, c: &mut Canvas, r: Rect, tile: Tile) {
        let t = c.t;
        let hot = self.hot(r);
        // While comparing, a click chooses the tile instead of opening it.
        let focus = self.keyed && self.tile_at == self.tiles.len();
        self.tiles.push(Target { at: Rect { y: r.y - self.grid_top, ..r }, click: tile.click.clone(), pick: tile.pick.clone(), total: tile.heat.is_none() });
        let pick = tile.pick.filter(|p| self.compare && p.seeds > 0);
        let click = if self.compare { pick.clone().map(Click::Pick) } else { tile.click };
        let chosen = self.picks.iter().position(|p| pick.as_ref().is_some_and(|q| q.key == p.key));
        let k = c.anim(tile.key, if hot && click.is_some() { 1.0 } else { 0.0 });
        let known = tile.reading.value.is_some();
        match tile.heat {
            // Nothing at all to fill in: nobody does what the tile counts.
            Some(x) if known && x >= 0.0 => c.rect(r.x, r.y, r.w, r.h, mix(t.surface, t.text3, 0.04 + 0.40 * x)),
            Some(_) => c.rect(r.x, r.y, r.w, r.h, t.surface),
            None => {}
        }
        let edge = if tile.heat.is_some() { mix(t.border, t.text2, k) } else { mix(alpha(t.border, 0.7), t.text3, k) };
        c.outline(r.x, r.y, r.w, r.h, 0.0, 1.0 + 0.5 * k, edge);
        let total = tile.heat.is_none();
        if focus {
            // Where the keyboard is: a ring in ink, a step outside the tile.
            c.outline(r.x - 4.0, r.y - 4.0, r.w + 8.0, r.h + 8.0, RADIUS, 2.0, t.text);
        }
        if let Some(i) = chosen {
            // A or B, on a ring in the colour of the thing under study.
            c.outline(r.x - 1.0, r.y - 1.0, r.w + 2.0, r.h + 2.0, 0.0, 2.0, t.mark);
            let (bx, by) = (r.x + r.w - 15.0, r.y + if total { r.h * 0.5 } else { 15.0 });
            c.disc(bx, by, 9.0, t.mark);
            c.label_mid(bx, by - c.ch * 0.5, if i == 0 { "A" } else { "B" }, Font::UiBold, t.bg);
        }
        let (font, top) = if total { (Font::UiBold, r.y + (r.h - c.ch) * 0.5) } else { (Font::Figure, r.y + 11.0) };
        let ink = if !known { t.text3 } else if total { t.text2 } else { t.text };
        let e = c.label(r.x + 12.0, top, &tile.reading.big, font, ink);
        // The value at the generation pointed at, on the right.
        let mut right = r.x + r.w - if chosen.is_some() { 34.0 } else { 16.0 };
        if let Some(d) = tile.drawn {
            if let Some(v) = d.at.and_then(|g| d.curve.near(g)).map(|g| d.curve.middle[g]) {
                let said = figure(v, (d.ends.1 - d.ends.0) * 0.1, false);
                c.text_right(right + 4.0, r.y + 17.0, &said, t.mark);
                right -= c.measure(&said, Font::Mono) + 6.0;
            }
        }
        let room = right - e;
        if room > 24.0 {
            // A narrow total has room for a count only, or for nothing. The
            // tooltip says the rest.
            let whole = tile.reading.small.as_str();
            let said = if !total || c.measure(whole, Font::UiSmall) <= room { whole } else if whole.starts_with("of ") { whole.split(" · ").next().unwrap_or("") } else { "" };
            let small = c.fit(said, Font::UiSmall, room);
            c.label(e + 7.0, if total { top + 1.0 } else { top + 7.0 }, &small, Font::UiSmall, if total { t.text3 } else { t.text2 });
        }
        if !total && !tile.reading.more.is_empty() {
            // A narrow tile keeps the first of the two things said.
            let whole = tile.reading.more.as_str();
            let said = if c.measure(whole, Font::UiSmall) <= r.w - 20.0 { whole } else { whole.split(" · ").next().unwrap_or("") };
            c.label(r.x + 12.0, r.y + 37.0, &c.fit(said, Font::UiSmall, r.w - 20.0), Font::UiSmall, t.text2);
        }
        let (x0, x1, y) = (r.x + 12.0, r.x + r.w - 12.0, r.y + r.h - 15.0);
        if let Some(d) = tile.drawn {
            self.over_time(c, r, &d);
        }
        if let Some(Strip { values, ends: (lo, hi), line, index, .. }) = tile.strip {
            let px = |v: f64| x0 + ((v - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) as f32 * (x1 - x0);
            c.line((x0, y), (x1, y), 1.0, alpha(t.text3, 0.35));
            if index {
                c.line((px(0.0), y - 5.0), (px(0.0), y + 5.0), 1.0, alpha(t.text3, 0.7));
            }
            if let Some(line) = line {
                let k = if index { 3.0 } else { 6.0 };
                c.line((px(line), y - k), (px(line), y + k), 1.0, alpha(t.text3, if index { 0.5 } else { 0.9 }));
            }
            for &v in values {
                let col = match line {
                    None => alpha(t.text2, 0.7),
                    Some(line) if v > line => t.text,
                    Some(line) if index && v < -line => t.warning,
                    Some(_) => alpha(t.text3, 0.75),
                };
                c.disc(px(v), y, 2.3, col);
            }
        }
        if let Some((frac, busy)) = tile.partial {
            let (bx, bw) = (r.x + 8.0, r.w - 16.0);
            c.round(bx, r.y + r.h - 5.0, bw, 2.0, 1.0, alpha(t.text3, 0.3));
            if frac > 0.0 {
                c.round(bx, r.y + r.h - 5.0, (bw * frac.min(1.0)).max(2.0), 2.0, 1.0, if busy { t.success } else { t.warning });
            }
        }
        if let Some(frac) = tile.bar {
            let col = if frac >= 1.0 { t.text3 } else { t.success };
            self.progress(c, tile.key ^ 0x51, x0, y - 3.0, x1 - x0, frac, col);
        }
        if hot && !tile.tip.is_empty() {
            self.hint(tile.key ^ 0x7f, &tile.tip);
        }
        if let Some(click) = click {
            self.hits.push((r, click));
        }
        // A dot opens the run at its seed. The nearest one is meant.
        if let Some(s) = tile.strip.filter(|_| hot && !self.compare) {
            let (lo, hi) = s.ends;
            let px = |v: f64| x0 + ((v - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) as f32 * (x1 - x0);
            let (mx, my) = (self.mouse.0 - self.side, self.mouse.1);
            let near = s.values.iter().zip(s.seeds).map(|(&v, &seed)| ((px(v) - mx).abs(), v, seed)).min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, v, seed)) = near.filter(|n| n.0 < 7.0 && (my - y).abs() < 8.0) {
                c.disc(px(v), y, 3.6, t.mark);
                self.hint(tile.key ^ (seed as u64 + 1), &format!("Seed {seed}, at {}. Click to open the run at this seed", num(v, 3)));
                self.hits.push((Rect { x: mx - 7.0, y: y - 8.0, w: 14.0, h: 16.0 }, Click::OpenSeed(s.dir.to_path_buf(), seed)));
            }
        }
    }

    /// The curve of one tile: the median of its seeds inside the band of the
    /// middle half of them.
    fn over_time(&mut self, c: &mut Canvas, r: Rect, d: &Drawn) {
        let t = c.t;
        let g = Rect { x: r.x + 10.0, y: r.y + 44.0, w: r.w - 20.0, h: r.h - 56.0 };
        let (lo, hi) = d.ends;
        let px = |gen: usize| g.x + g.w * gen as f32 / (d.generations.max(2) - 1) as f32;
        let py = |v: f64| g.y + g.h - g.h * ((v - lo) / (hi - lo).max(1e-12)) as f32;
        let zero = lo < 0.0 && hi > 0.0;
        for (v, ink) in [(lo, alpha(t.border, 0.8)), (hi, alpha(t.border, 0.8))].into_iter().chain(zero.then_some((0.0, t.border_strong))) {
            c.rect(g.x, py(v), g.w, 1.0, ink);
        }
        if let Some(line) = d.line {
            let mut x = g.x;
            while x < g.x + g.w {
                c.rect(x, py(line), 3.0f32.min(g.x + g.w - x), 1.0, t.text3);
                x += 6.0;
            }
        }
        band(c, &d.curve.half, px, py, alpha(t.text, 0.15));
        curve(c, &d.curve.middle, px, py, g.w, t.text, 1.5);
        if d.first {
            let mut said = vec![lo, hi];
            if zero && (py(0.0) - py(lo)).abs() > 13.0 && (py(0.0) - py(hi)).abs() > 13.0 {
                said.push(0.0);
            }
            for v in said {
                c.label_right(r.x - 6.0, py(v) - c.ch * 0.5, &figure(v, hi - lo, false), Font::MonoSmall, t.text3);
            }
        }
        if d.last {
            let y = r.y + r.h + 4.0;
            let end = (d.generations.max(2) - 1).to_string();
            c.label(g.x, y, "0", Font::MonoSmall, t.text3);
            c.label_right(g.x + g.w, y, &end, Font::MonoSmall, t.text3);
            if g.w > c.measure(&end, Font::MonoSmall) * 2.0 + c.measure(d.step, Font::UiSmall) + 24.0 {
                c.label_mid(g.x + g.w * 0.5, y, d.step, Font::UiSmall, t.text3);
            }
        }
        if let Some(at) = d.at.and_then(|at| d.curve.near(at)) {
            c.rect(px(at), g.y - 2.0, 1.0, g.h + 4.0, alpha(t.mark, 0.8));
            c.disc(px(at), py(d.curve.middle[at]), 3.0, t.mark);
        }
        self.plots.push(g);
    }

    /// The line beside the measures while comparing: what to do next, or
    /// the test of the two tiles chosen.
    fn comparison(&self) -> (String, bool) {
        let m = (self.measure as usize).min(MEASURES.len() - 1);
        // Learners are what Compare always counted and need no word. On
        // the measure of behaviour the line says that it counts choosers.
        let (name, on) = (self.compared_name(m), if m == 4 { " on choosers" } else { "" });
        let one = |p: &Pick| format!("{} of {} ({})", p.count, p.seeds, p.what);
        match self.picks.as_slice() {
            [] => (format!("Click two tiles to compare their counts of {name}. The tiles marked all count too"), false),
            [a] => (format!("A {}. Now click a second tile", one(a)), false),
            [a, b, ..] => {
                let p = fisher(a.count, a.seeds, b.count, b.seeds);
                let p = if p < 0.0001 { format!("{p:.1e}") } else { format!("{p:.4}") };
                (format!("Fisher exact p = {p}{on}  ·  A {}  ·  B {}", one(a), one(b)), true)
            }
        }
    }

    pub(super) fn draw_sweep(&mut self, c: &mut Canvas, w: f32, h: f32) {
        let t = c.t;
        let full = w - 2.0 * PAD;
        let name = self.sweep_name.clone().unwrap_or_default();
        let Some(sw) = self.sweep.clone() else {
            let top = self.header(c, if name.is_empty() { "Sweep" } else { &name }, "A sweep on a grid over its axes", full);
            let wrong = self.sweep_error.clone().filter(|e| e.0 == name);
            let (title, text) = match wrong {
                _ if name.is_empty() => ("No sweep open", "Open one from the list of runs. Point at a sweep and press its grid button, or choose it with the arrow keys and press g.".to_string()),
                Some((_, e)) => ("This sweep cannot be shown", format!("{}{}.", e[..1].to_uppercase(), &e[1..])),
                None => ("Reading the sweep", "Every seed of every cell is read from its logs. A large sweep takes a few seconds.".to_string()),
            };
            self.blank(c, Rect { x: 0.0, y: top, w, h: h - top }, title, &text);
            return;
        };
        let sw: &SweepData = &sw;
        let axes = &sw.axes;
        let by: Vec<&str> = axes.iter().map(|a| a.0.as_str()).collect();
        let mut sub = format!("Sweep · {} · {} each", if sw.cells.len() == 1 { "1 cell".to_string() } else { format!("{} cells", sw.cells.len()) }, seeds_text(sw.seeds as usize));
        if !by.is_empty() {
            sub += &format!(" · {}", by.join(" × "));
        }
        let bw = c.measure("Move to trash", Font::UiBold) + 30.0;
        let top = self.header(c, &sw.name, &sub, full - bw - 20.0);
        self.button(c, w - PAD - bw, 26.0, Some(bw), "Move to trash", Click::TrashSweep(sw.name.clone()), Kind::Secondary, true);

        // The measure, and what it means.
        let m = (self.measure as usize).min(MEASURES.len() - 1);
        // They go on in a second row where the window is narrow.
        let (mut x, mut ty) = (PAD + 3.0, top);
        for (k, (label, _)) in MEASURES.iter().enumerate() {
            let wide = c.measure(label, Font::UiSmall) + 24.0;
            if x + wide > PAD + full && x > PAD + 3.0 {
                (x, ty) = (PAD + 3.0, ty + CONTROL);
            }
            let r = Rect { x, y: ty + 3.0, w: wide, h: CONTROL - 6.0 };
            let on = c.anim(id("measure", k as u64), if m == k { 1.0 } else { 0.0 });
            let hot = c.anim(id("measurehot", k as u64), if self.hot(r) { 1.0 } else { 0.0 });
            if on > 0.02 {
                c.rect(r.x + 8.0, r.y + r.h - 2.0, (r.w - 16.0) * on, 2.0, t.text);
            }
            c.label_mid(r.x + r.w * 0.5, r.y + (r.h - c.ch) * 0.5, label, Font::UiSmall, mix(t.text3, t.text, on.max(hot)));
            self.hits.push((r, Click::Measure(k as u8)));
            if self.hot(r) {
                self.hint(id("measuretip", k as u64), &format!("{}  ({})", MEASURES[k].1, k + 1));
            }
            x += wide;
        }
        // One cell of the measure of parts, seed by seed, in place of the grid.
        if let Some(cell) = self.parts.clone().and_then(|dir| sw.cells.iter().find(|cell| cell.dir == dir)) {
            if let Some(a) = cell.alike.as_ref().filter(|a| m == 5 && !a.tested.is_empty()) {
                let back = c.measure("Back to the grid", Font::UiBold) + 30.0;
                if x + 12.0 + back > PAD + full {
                    (x, ty) = (PAD - 12.0, ty + CONTROL + 4.0);
                }
                self.button(c, x + 12.0, ty, Some(back), "Back to the grid", Click::Parts(None), Kind::Secondary, true);
                let what = axes.iter().zip(&cell.at).map(|(axis, &v)| format!("{} {}", axis.0, axis.1[v])).collect::<Vec<_>>().join(" · ");
                let on_disk = self.runs.iter().any(|r| r.dir == cell.dir && r.error.is_none());
                return self.draw_parts(c, Rect { x: PAD, y: ty + CONTROL + 12.0, w: full, h: h - ty - CONTROL - 24.0 }, if what.is_empty() { &sw.name } else { &what }, a, on_disk.then_some(cell.dir.as_path()));
            }
        }
        let bw = c.measure("Compare", Font::UiBold) + 30.0;
        if x + 12.0 + bw > PAD + full {
            (x, ty) = (PAD - 12.0, ty + CONTROL + 4.0);
        }
        let cx = x + 12.0;
        self.button(c, cx, ty, Some(bw), "Compare", Click::Compare, if self.compare { Kind::Primary } else { Kind::Secondary }, true);
        if self.hot(Rect { x: cx, y: ty, w: bw, h: CONTROL }) {
            self.hint(id("compare", m as u64), &format!("Choose two tiles and test their counts of {} against each other  (c)", self.compared_name(m)));
        }
        let tw = c.measure("Over generations", Font::UiBold) + 30.0;
        let timed = m < OVER_TIME.len();
        let mut tx = cx + bw + 10.0;
        if tx + tw > PAD + full {
            (tx, ty) = (PAD, ty + CONTROL + 6.0);
        }
        self.button(c, tx, ty, Some(tw), "Over generations", Click::Curves, if self.curves && timed { Kind::Primary } else { Kind::Secondary }, timed);
        if self.hot(Rect { x: tx, y: ty, w: tw, h: CONTROL }) {
            self.hint(id("curves", timed as u64), if timed { "Draw the measure of every cell over the generations  (t)" } else { "This measure is of the end of a run only" });
        }
        let drawn = self.curves && timed;
        // Under them, on lines of its own: the comparison, or what the
        // tiles show, or the command that makes what is missing.
        let sweep_json = data::sweep_file(&self.root, &sw.name);
        let command = |more: &str| format!("em converge {} --summary{more} --out {}", quoted(sweep_json.strip_prefix(&self.root).unwrap_or(&sweep_json)), quoted(sw.converge_wanted.strip_prefix(&self.root).unwrap_or(&sw.converge_wanted)));
        let (line, strong, command) = if self.compare {
            let (line, result) = self.comparison();
            (line, result, None)
        } else if m >= ALIKE && sw.converge.is_none() {
            (format!("{}. There is no reply of em converge for this sweep yet. This makes one, in {}.", MEASURES[m].1, Self::tidy(&self.root)), false, Some(command("")))
        } else if m == 5 && sw.cells.iter().filter_map(|c| c.alike.as_ref()).any(|a| a.by_old_rule != self.old_verdict) {
            // Solutions are counted by the rule the reply was made with.
            let (made, other, wanted) = if self.old_verdict { ("the stricter", "the old", " --verdict old") } else { ("the old", "the stricter", "") };
            (format!("{}. This reply was counted by {made} verdict. This makes one by {other} verdict, in its place.", MEASURES[m].1), false, Some(command(wanted)))
        } else {
            (format!("{}.", if drawn { OVER_TIME[m] } else { MEASURES[m].1 }), false, None)
        };
        let mut y = ty + CONTROL + 12.0;
        let (font, ink) = if strong { (Font::Ui, t.text) } else { (Font::UiSmall, t.text2) };
        for said in wrap(c, &line, font, full - 8.0) {
            c.label(PAD, y, &said, font, ink);
            y += 18.0;
        }
        if let Some(command) = command {
            // The command is set whole, so that it can be read and copied.
            let copy = c.measure("Copy", Font::UiBold) + 30.0;
            let lines = wrap(c, &command, Font::Mono, full - copy - 40.0);
            let bh = (lines.len() as f32 * 18.0 + 14.0).max(CONTROL + 8.0);
            c.rect(PAD, y + 6.0, full, bh, t.well);
            for (i, said) in lines.iter().enumerate() {
                c.text(PAD + 14.0, y + 6.0 + (bh - lines.len() as f32 * 18.0) * 0.5 + i as f32 * 18.0, said, t.text);
            }
            self.button(c, PAD + full - copy - 4.0, y + 6.0 + (bh - CONTROL) * 0.5, Some(copy), "Copy", Click::Copy(command), Kind::Secondary, true);
            y += bh + 8.0;
        }

        // Every cell on its own, to set the scale of the colours.
        let each: Vec<Reading> = sw.cells.iter().map(|cell| self.reading(m, &[cell])).collect();
        let values: Vec<f64> = each.iter().filter_map(|r| r.value).collect();
        let (vmin, vmax) = (values.iter().copied().fold(f64::INFINITY, f64::min), values.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let (lo, hi) = match m {
            0 => (0.0, vmax.max(0.0)),
            // Shares of seeds, of pairs and of work done run from none to all.
            3 | 4 | 5 => (0.0, 1.0),
            6 => (vmin.min(0.0), vmax.max(0.05)),
            _ => (vmin, vmax),
        };
        // On the measures of the home test a tile where none choose is bare.
        let lead = self.lead_line();
        let bare = |cell: &SweepCell| m == 4 && cell.alike.as_ref().is_some_and(|a| a.by_line(lead).0 == 0);
        let heat = |v: Option<f64>| v.map_or(0.0, |v| if hi > lo { ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32 } else if m == 0 { 0.0 } else { 0.5 });
        // The scale of the dots: the same for every tile of the sweep.
        fn dots_of(cell: &SweepCell, m: usize) -> &[f64] {
            match m {
                0 | 1 => &cell.index,
                2 => &cell.foraging,
                4 => cell.alike.as_ref().map_or(&[], |a| a.shares.as_slice()),
                _ => &[],
            }
        }
        fn seeds_of(cell: &SweepCell, m: usize) -> &[u32] {
            match m {
                0 | 1 => &cell.seeds_of[0],
                2 => &cell.seeds_of[1],
                4 => cell.alike.as_ref().map_or(&[], |a| a.seeds.as_slice()),
                _ => &[],
            }
        }
        let dots = |cell| dots_of(cell, m);
        // The scale of the curves, from the bands of all cells.
        let of = (m == 2) as usize;
        let bands = || sw.cells.iter().flat_map(|c| c.curves[of].half.iter().flatten().copied()).filter(|v| !v.is_nan());
        let (mut clo, mut chi) = (bands().fold(0.0, f64::min), bands().fold(0.0, f64::max));
        if m < 2 {
            chi = chi.max(1.2 * LEARNER_INDEX);
        }
        if chi - clo < 1e-9 {
            (clo, chi) = (clo - 0.5, chi + 0.5);
        }
        let generations = sw.cells.iter().map(|c| c.curves[of].middle.len()).max().unwrap_or(0);
        let step = if sw.cells.iter().any(|c| c.eco) { "epoch" } else { "generation" };
        let gutter = if drawn { [clo, chi, 0.0].iter().map(|&v| c.measure(&figure(v, chi - clo, false), Font::MonoSmall)).fold(0.0, f32::max) + 10.0 } else { 0.0 };
        let all: Vec<f64> = sw.cells.iter().flat_map(|c| dots(c).iter().copied()).collect();
        let (mut dlo, mut dhi) = (all.iter().copied().fold(f64::INFINITY, f64::min), all.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        if m < 2 {
            dlo = dlo.min(-0.2);
            dhi = dhi.max(0.2);
        }
        if m == 4 {
            // A share of approaches, from none to all.
            (dlo, dhi) = (0.0, 1.0);
        }

        // Layout. Columns are the last axis, rows the one before.
        let n = axes.len();
        let cols = if n >= 1 { axes[n - 1].1.len() } else { 1 };
        let rows = if n >= 2 { axes[n - 2].1.len() } else { 1 };
        let outer = n.saturating_sub(2);
        let mut blocks: Vec<Vec<usize>> = vec![Vec::new()];
        for axis in &axes[..outer] {
            blocks = blocks.iter().flat_map(|b| (0..axis.1.len()).map(move |v| b.iter().copied().chain([v]).collect())).collect();
        }
        let totals = rows > 1 && cols > 1;
        let label_w = if n >= 2 { axes[n - 2].1.iter().map(|v| c.measure(v, Font::Ui)).fold(c.measure(&axes[n - 2].0, Font::UiSmall), f32::max) + 18.0 } else { 0.0 } + gutter;
        let fixed = label_w + (cols - 1) as f32 * TILE_GAP + if totals { TILE_GAP + 6.0 + TOTAL_W } else { 0.0 };
        let min_tile = 104.0;
        let mut per_row = blocks.len();
        while per_row > 1 && per_row as f32 * (fixed + cols as f32 * min_tile) + (per_row - 1) as f32 * BLOCK_GAP > full {
            per_row -= 1;
        }
        let room = (full - (per_row - 1) as f32 * BLOCK_GAP) / per_row as f32;
        let tile_w = ((room - fixed) / cols as f32).clamp(56.0, if drawn { 340.0 } else { 210.0 });
        let block_w = fixed + cols as f32 * tile_w;
        let title_h = if outer > 0 { 30.0 } else { 0.0 };
        let head_h = if n >= 1 { 44.0 } else { 0.0 };
        let lines = blocks.len().div_ceil(per_row);
        let (lt, lb) = (y + 14.0, h - 12.0);
        let axis_h = if drawn { 22.0 } else { 0.0 };
        let around = title_h + head_h + axis_h - TILE_GAP + if totals { 6.0 + TILE_GAP + TOTAL_H } else { 0.0 };
        // Curves take what height there is.
        let tile_h = if drawn { ((((lb - lt) + BLOCK_GAP) / lines as f32 - BLOCK_GAP - around) / rows as f32 - TILE_GAP).clamp(112.0, 190.0).floor() } else { TILE_H };
        let block_h = around + rows as f32 * (tile_h + TILE_GAP);
        let content = lines as f32 * (block_h + BLOCK_GAP) - BLOCK_GAP;
        let view = (lb - lt).max(40.0);
        self.view_h = view;
        self.scroll = self.scroll.clamp(0.0, (content - view).max(0.0));
        let at = c.ease(id("gridscroll", 0), self.scroll, 0.14).round();
        self.scrollbar(c, w - 12.0, lt, view, self.scroll as usize, view as usize, content as usize);
        c.clip(0.0, lt, w, view);
        self.view = (lt, lb);
        let from = self.hits.len();
        self.tiles.clear();
        let seen = self.mouse.1 >= lt && self.mouse.1 <= lb;
        let pointed = if drawn && seen { self.hover_gen(generations) } else { None };
        self.plots.clear();
        self.grid_top = lt - at;
        // The line a seed has to pass, marked on its dots.
        let pass = match m {
            0 | 1 => Some(LEARNER_INDEX),
            4 => Some(lead),
            _ => None,
        };
        let find = |place: &[usize]| sw.cells.iter().position(|cell| cell.at == place);
        for (b, outer_at) in blocks.iter().enumerate() {
            let bx = PAD + (b % per_row) as f32 * (block_w + BLOCK_GAP);
            let mut y = lt + (b / per_row) as f32 * (block_h + BLOCK_GAP) - at;
            let said: Vec<String> = outer_at.iter().enumerate().map(|(a, &v)| format!("{} {}", axes[a].0, axes[a].1[v])).collect();
            if outer > 0 {
                c.label(bx, y + 4.0, &c.fit(&said.join("  ·  "), Font::UiBold, block_w), Font::UiBold, t.text);
                y += title_h;
            }
            let gx = bx + label_w;
            let col_x = |k: usize| gx + k as f32 * (tile_w + TILE_GAP);
            let total_x = gx + cols as f32 * (tile_w + TILE_GAP) + 6.0;
            if n >= 1 {
                // The column axis over its values, the row axis in the corner.
                let span = cols as f32 * (tile_w + TILE_GAP) - TILE_GAP;
                c.label_mid(gx + span * 0.5, y, &c.fit(&axes[n - 1].0, Font::UiSmall, span), Font::UiSmall, t.text3);
                for k in 0..cols {
                    c.label_mid(col_x(k) + tile_w * 0.5, y + 19.0, &c.fit(&axes[n - 1].1[k], Font::UiBold, tile_w), Font::UiBold, t.text2);
                }
                if n >= 2 {
                    c.label(bx, y + 20.0, &axes[n - 2].0, Font::UiSmall, t.text3);
                }
                if totals {
                    c.label_mid(total_x + TOTAL_W * 0.5, y + 20.0, "all", Font::UiSmall, t.text3);
                }
                y += head_h;
            }
            // The cells of this block, by row and column.
            let place = |r: usize, k: usize| -> Vec<usize> {
                let mut p = outer_at.clone();
                if n >= 2 {
                    p.push(r);
                }
                if n >= 1 {
                    p.push(k);
                }
                p
            };
            let pool = |r: Option<usize>, k: Option<usize>| -> Vec<&SweepCell> {
                let mut v = Vec::new();
                for rr in 0..rows {
                    for kk in 0..cols {
                        if r.is_none_or(|r| r == rr) && k.is_none_or(|k| k == kk) {
                            if let Some(i) = find(&place(rr, kk)) {
                                v.push(&sw.cells[i]);
                            }
                        }
                    }
                }
                v
            };
            let salt = id(&sw.name, 500 + b as u64);
            for r in 0..rows {
                let ty = y + r as f32 * (tile_h + TILE_GAP);
                let row_said = if n >= 2 { format!("{} {}", axes[n - 2].0, axes[n - 2].1[r]) } else { String::new() };
                if n >= 2 {
                    c.label(bx, ty + (tile_h - c.ch) * 0.5, &axes[n - 2].1[r], Font::Ui, t.text2);
                }
                for k in 0..cols {
                    let rect = Rect { x: col_x(k), y: ty, w: tile_w, h: tile_h };
                    let key = salt ^ id("tile", (r * 1000 + k) as u64);
                    let mut what = said.clone();
                    if n >= 2 {
                        what.push(row_said.clone());
                    }
                    if n >= 1 {
                        what.push(format!("{} {}", axes[n - 1].0, axes[n - 1].1[k]));
                    }
                    let what = if what.is_empty() { sw.name.clone() } else { what.join(" · ") };
                    match find(&place(r, k)) {
                        Some(i) => {
                            let cell = &sw.cells[i];
                            let info = self.runs.iter().find(|x| x.dir == cell.dir && x.error.is_none()).cloned();
                            let on_disk = info.is_some();
                            // A cell that is not finished says so: its numbers can still move.
                            let partial = info.as_ref().filter(|x| !x.complete() && m != 3).map(|x| {
                                let (done, want) = x.progress();
                                // At work means its files moved a moment ago, not only that its sweep is running.
                                (done as f32 / want.max(1) as f32, x.active && x.modified.elapsed().is_ok_and(|d| d.as_secs() < 60))
                            });
                            let strip = (m != 3 && !drawn && !dots(cell).is_empty()).then(|| Strip { values: dots(cell), seeds: seeds_of(cell, m), dir: &cell.dir, ends: (dlo, dhi), line: pass, index: m < 2 });
                            let time = drawn.then(|| Drawn { curve: &cell.curves[of], ends: (clo, chi), generations, step, line: (m < 2).then_some(LEARNER_INDEX), at: pointed, first: k == 0, last: r + 1 == rows });
                            let bar = (m == 3).then(|| each[i].value.unwrap_or(0.0) as f32);
                            let mut tip = self.account(&what, &[cell], on_disk && !self.compare);
                            if let Some((frac, busy)) = partial {
                                tip = if frac > 0.0 { format!("{} and {:.0}% done. {tip}", if busy { "At work" } else { "Stopped" }, 100.0 * frac) } else { format!("Waiting for its turn. {tip}") };
                            }
                            if let Some(g) = pointed.filter(|_| drawn).and_then(|g| cell.curves[of].near(g)) {
                                tip = format!("{} {g}, {}. {tip}", if cell.eco { "Epoch" } else { "Generation" }, at_generation(&cell.curves[of], g, chi - clo));
                            }
                            let (count, seeds) = self.compared(m, &[cell]);
                            self.tile(c, rect, Tile { reading: &each[i], heat: Some(if bare(cell) || drawn { -1.0 } else { heat(each[i].value) }), strip, drawn: time, bar, partial, click: if m == 5 && cell.alike.as_ref().is_some_and(|a| !a.tested.is_empty()) { Some(Click::Parts(Some(cell.dir.clone()))) } else { on_disk.then(|| Click::OpenRun(cell.dir.clone())) }, tip, key, pick: Some(Pick { key, what, count, seeds }) });
                        }
                        None => {
                            let none = Reading { big: "--".into(), small: "no such cell".into(), more: String::new(), value: None };
                            self.tile(c, rect, Tile { reading: &none, heat: Some(if drawn { -1.0 } else { 0.0 }), strip: None, drawn: None, bar: None, partial: None, click: None, tip: String::new(), key, pick: None });
                        }
                    }
                }
                if totals {
                    let cells = pool(Some(r), None);
                    let reading = self.reading(m, &cells);
                    let what = said.iter().cloned().chain([format!("{row_said}, every {}", axes[n - 1].0)]).collect::<Vec<_>>().join(" · ");
                    let tip = self.account(&what, &cells, false);
                    let (count, seeds) = self.compared(m, &cells);
                    let key = salt ^ id("rowall", r as u64);
                    self.tile(c, Rect { x: total_x, y: ty + (tile_h - TOTAL_H) * 0.5, w: TOTAL_W, h: TOTAL_H }, Tile { reading: &reading, heat: None, strip: None, drawn: None, bar: None, partial: None, click: None, tip, key, pick: Some(Pick { key, what, count, seeds }) });
                }
            }
            if totals {
                let ty = y + rows as f32 * (tile_h + TILE_GAP) + axis_h + 6.0;
                c.label(bx, ty + (TOTAL_H - c.ch) * 0.5, "all", Font::UiSmall, t.text3);
                for k in 0..cols {
                    let cells = pool(None, Some(k));
                    let reading = self.reading(m, &cells);
                    let what = said.iter().cloned().chain([format!("{} {}, every {}", axes[n - 1].0, axes[n - 1].1[k], axes[n - 2].0)]).collect::<Vec<_>>().join(" · ");
                    let tip = self.account(&what, &cells, false);
                    let (count, seeds) = self.compared(m, &cells);
                    let key = salt ^ id("colall", k as u64);
                    self.tile(c, Rect { x: col_x(k), y: ty, w: tile_w, h: TOTAL_H }, Tile { reading: &reading, heat: None, strip: None, drawn: None, bar: None, partial: None, click: None, tip, key, pick: Some(Pick { key, what, count, seeds }) });
                }
                let cells = pool(None, None);
                let reading = self.reading(m, &cells);
                let what = if said.is_empty() { "the whole sweep".to_string() } else { format!("{}, every cell", said.join(" · ")) };
                let tip = self.account(&what, &cells, false);
                let (count, seeds) = self.compared(m, &cells);
                let key = salt ^ id("all", 0);
                self.tile(c, Rect { x: total_x, y: ty, w: TOTAL_W, h: TOTAL_H }, Tile { reading: &reading, heat: None, strip: None, drawn: None, bar: None, partial: None, click: None, tip, key, pick: Some(Pick { key, what, count, seeds }) });
            }
        }
        self.clamp_hits(from, lt, lb);
        self.view = (f32::MIN, f32::MAX);
        c.unclip();
    }
}

/// The seeds of a cell gathered by what they do and need, choosers before
/// eaters and the larger group first, each with its seeds in order.
fn by_way(tested: &[Tested], line: f64) -> Vec<(Way, Vec<&Tested>)> {
    let mut groups: Vec<(Way, Vec<&Tested>)> = Vec::new();
    for t in tested {
        let way = t.way(line);
        match groups.iter_mut().find(|g| g.0 == way) {
            Some(g) => g.1.push(t),
            None => groups.push((way, vec![t])),
        }
    }
    let rank = |w: &Way| match w {
        Way::Chooses(_) => 0,
        Way::Eats(_) => 1,
        Way::Neither => 2,
    };
    groups.sort_by(|a, b| rank(&a.0).cmp(&rank(&b.0)).then(b.1.len().cmp(&a.1.len())).then(a.1[0].seed.cmp(&b.1[0].seed)));
    groups
}

/// Which population of each seed was tested, in words.
fn tested_at(tested: &[Tested]) -> String {
    let all: Vec<u64> = tested.iter().filter_map(|t| t.generation).collect();
    match (all.iter().min(), all.iter().max()) {
        (Some(a), Some(b)) if a == b => format!("The population of each seed at generation {a}"),
        (Some(a), Some(b)) => format!("The population of each seed at one checkpoint, from generation {a} to {b},"),
        _ => "The population of each seed at one checkpoint".into(),
    }
}

/// What a curve says of one generation, and of how many seeds it says it.
fn at_generation(q: &Curve, g: usize, range: f64) -> String {
    let v = |x: &[f64]| figure(x[g], range * 0.1, false);
    if q.seeds[g] == 1 {
        return format!("{} in 1 seed", v(&q.middle));
    }
    format!("median {} of {}, middle half {} to {}", v(&q.middle), seeds_text(q.seeds[g]), v(&q.half[0]), v(&q.half[1]))
}

/// Height of a row of the table of parts.
const PART_ROW: f32 = 24.0;

impl Shell {
    /// Which parts of the brain each seed of a cell needs: a row for each
    /// seed and a column for each part silenced, with seeds that need the
    /// same parts together. The numbers are those of `em converge`.
    fn draw_parts(&mut self, c: &mut Canvas, r: Rect, what: &str, a: &Alike, dir: Option<&Path>) {
        let t = c.t;
        let line = self.lead_line();
        let groups = by_way(&a.tested, line);
        let parts: Vec<&str> = a.tested[0].without.iter().map(|p| p.0.as_str()).collect();
        let of = tested_at(&a.tested);
        let text = if parts.is_empty() { format!("{what}. {of} in the home test, measured once. This brain has no part to silence.") } else { format!("{what}. {of} in the home test, with its brain whole and with one part silenced. Each was measured once. A filled box is a part the seed needs. Without it a seed that chooses is no longer above {line}, and a seed that only eats gets less than half its net bites.") };
        let mut y = r.y;
        for said in wrap(c, &text, Font::UiSmall, r.w - 8.0) {
            c.label(r.x, y, &said, Font::UiSmall, t.text2);
            y += 18.0;
        }
        y += 14.0;
        // Two blocks of columns, one for each of the two numbers.
        let (first, gap) = (72.0, 28.0);
        let n = parts.len() + 1;
        let col = ((r.w - first - gap) / (2 * n) as f32).clamp(44.0, (310.0 / n as f32).max(92.0)).floor();
        let left = [r.x + first, r.x + first + n as f32 * col + gap];
        let count = |chooses: bool| groups.iter().filter(|g| matches!(g.0, Way::Chooses(_)) == chooses && g.0 != Way::Neither).map(|g| g.1.len()).sum::<usize>();
        let needed = |chooses: bool, k: usize| {
            let has = |w: &Way| matches!((w, chooses), (Way::Chooses(p), true) | (Way::Eats(p), false) if p.contains(&k));
            groups.iter().filter(|g| has(&g.0)).map(|g| g.1.len()).sum::<usize>()
        };
        for (block, (title, who)) in [("Share of approaches to good food, worse life", "choose"), ("Net bites a creature", "only eat")].into_iter().enumerate() {
            let (x, wide) = (left[block], n as f32 * col);
            c.label(x, y, &c.fit(title, Font::UiBold, wide), Font::UiBold, t.text);
            c.rect(x, y + 20.0, wide, 1.0, t.border_strong);
            for (k, name) in std::iter::once("whole").chain(parts.iter().copied()).enumerate() {
                c.label_right(x + (k + 1) as f32 * col - 8.0, y + 26.0, &c.fit(name, Font::UiSmall, col - 6.0), Font::UiSmall, t.text2);
            }
            // How many of those that choose, or that only eat, need each part.
            let of = count(block == 0);
            let long = format!("{of} {who}");
            let said = if c.measure(&long, Font::UiSmall) <= col - 4.0 { long } else { format!("of {of}") };
            c.label_right(x + col - 8.0, y + 44.0, &said, Font::UiSmall, t.text3);
            for k in 0..parts.len() {
                let said = if of == 0 { "–".to_string() } else { needed(block == 0, k).to_string() };
                c.text_right(x + (k + 2) as f32 * col - 8.0, y + 44.0, &said, t.text);
            }
        }
        c.label(r.x, y + 26.0, "seed", Font::UiSmall, t.text2);
        if !parts.is_empty() {
            c.label(r.x, y + 44.0, "needed by", Font::UiSmall, t.text3);
        }
        y += 68.0;

        // The rows, under a heading for each group.
        let head = 30.0;
        // No minus sign on a nought.
        let num = |v: f64, digits: usize| num(if v.abs() < 0.5 * 0.1f64.powi(digits as i32) { 0.0 } else { v }, digits);
        let content = groups.iter().map(|g| head + g.1.len() as f32 * PART_ROW + 8.0).sum::<f32>();
        let (lt, view) = (y, (r.y + r.h - y).max(40.0));
        self.view_h = view;
        self.scroll = self.scroll.clamp(0.0, (content - view).max(0.0));
        let at = c.ease(id("partscroll", 0), self.scroll, 0.14).round();
        self.scrollbar(c, r.x + r.w + PAD - 12.0, lt, view, self.scroll as usize, view as usize, content as usize);
        c.clip(0.0, lt, r.x + r.w + PAD, view);
        self.view = (lt, lt + view);
        let from = self.hits.len();
        self.tiles.clear();
        self.grid_top = lt - at;
        let mut y = lt - at;
        let end = left[1] + n as f32 * col;
        for (way, seeds) in &groups {
            let names = |p: &[usize]| if p.is_empty() { "needs no single part".to_string() } else { format!("needs {}", p.iter().map(|&k| parts[k]).collect::<Vec<_>>().join(", ")) };
            let (kind, needs) = match way {
                Way::Chooses(p) => ("Chooses".to_string(), names(p)),
                Way::Eats(p) => ("Only eats".to_string(), names(p)),
                Way::Neither => ("Neither chooses nor eats well".to_string(), String::new()),
            };
            c.rect(r.x, y, end - r.x, 1.0, t.border);
            let e = c.label(r.x, y + 8.0, &kind, Font::UiBold, t.text);
            let e = c.label(e + 8.0, y + 8.0, &c.fit(&needs, Font::Ui, end - e - 90.0), Font::Ui, t.text2);
            c.label(e + if needs.is_empty() { 2.0 } else { 10.0 }, y + 9.0, &seeds_text(seeds.len()), Font::UiSmall, t.text3);
            y += head;
            for s in seeds {
                let row = Rect { x: r.x, y, w: end - r.x, h: PART_ROW };
                y += PART_ROW;
                let click = dir.map(|d| Click::OpenSeed(d.to_path_buf(), s.seed));
                let focus = self.keyed && self.tile_at == self.tiles.len();
                self.tiles.push(Target { at: Rect { y: row.y - self.grid_top, ..row }, click: click.clone(), pick: None, total: false });
                if row.y + row.h < lt || row.y > lt + view {
                    continue;
                }
                if self.hot(row) && click.is_some() {
                    c.rect(row.x, row.y, row.w, row.h, t.hover);
                }
                if focus {
                    c.outline(row.x, row.y, row.w, row.h, RADIUS, 1.5, t.text);
                }
                let ty = row.y + (row.h - c.ch) * 0.5;
                c.text(r.x + 6.0, ty, &format!("{:03}", s.seed), t.text2);
                for (block, x) in left.into_iter().enumerate() {
                    let (whole, digits) = if block == 0 { (s.share, 2) } else { (s.net, 1) };
                    // The numbers a seed is judged by are in ink.
                    let (judged, need): (bool, &[usize]) = match (way, block) {
                        (Way::Chooses(p), 0) | (Way::Eats(p), 1) => (true, p),
                        _ => (false, &[]),
                    };
                    let ink = if judged { t.text } else { t.text3 };
                    c.text_right(x + col - 8.0, ty, &num(whole, digits), ink);
                    for (k, p) in s.without.iter().enumerate() {
                        let right = x + (k + 2) as f32 * col - 8.0;
                        let said = num(if block == 0 { p.1 } else { p.2 }, digits);
                        if need.contains(&k) {
                            let wide = c.measure(&said, Font::Mono);
                            c.rect(right - wide - 5.0, row.y + 3.0, wide + 10.0, row.h - 6.0, t.text);
                            c.text_right(right, ty, &said, t.bg);
                        } else {
                            c.text_right(right, ty, &said, ink);
                        }
                    }
                }
                if let Some(click) = click {
                    self.hits.push((row, click));
                }
            }
            y += 8.0;
        }
        self.clamp_hits(from, lt, lt + view);
        self.view = (f32::MIN, f32::MAX);
        c.unclip();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use em_engine::sweep::Cell;

    /// The grid's converge view reads a saved `em converge` reply. The
    /// fixture is the summary reply of `em converge` on the demo sweep
    /// (`configs/demo.sweep.yaml`), four cells of four seeds.
    #[test]
    fn a_converge_reply_is_read_cell_by_cell() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/demo-converge.json");
        let cells = crate::data::load_converge(&file).expect("the saved reply");
        assert_eq!(cells.len(), 4);
        assert!(cells.keys().all(|name| name.starts_with("demo-architecture_")));
        for a in cells.values() {
            assert_eq!((a.populations, a.shares.len()), (4, 4));
            // The reply leads with the stricter verdict, and both verdicts
            // are read off the same shares.
            assert!(!a.by_old_rule);
            assert_eq!(a.choosers, a.by_line(HOME_CUE_SHARE_STRICT).0);
            assert!(a.by_line(HOME_CUE_SHARE_STRICT).0 <= a.by_line(HOME_CUE_SHARE).0);
            assert!(a.wiring.is_finite());
        }
        assert!(crate::data::load_converge(Path::new("no such file")).is_none());
        assert_eq!((crate::data::openness_window(1000), crate::data::openness_window(60), crate::data::openness_window(4)), (10, 6, 1));
    }

    /// The table of parts says what the reply says of every population, by
    /// both verdicts, and gathers the seeds into as many solutions. In this
    /// reply some seeds choose and need parts. In that of the demo none does.
    #[test]
    fn the_parts_a_seed_needs_are_those_of_the_reply() {
        let at = |name: &str| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(name);
        let mut boxed = 0;
        for name in ["parts-converge.json", "demo-converge.json"] {
            let reply: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(at(name)).unwrap()).unwrap();
            let cells = crate::data::load_converge(&at(name)).unwrap();
            for cell in reply["cells"].as_array().unwrap() {
                let a = &cells[Path::new(cell["run_dir"].as_str().unwrap()).file_name().unwrap().to_str().unwrap()];
                let listed: Vec<&serde_json::Value> = reply["populations"].as_array().unwrap().iter().filter(|p| p["cell"] == cell["cell"]).collect();
                assert_eq!(a.tested.len(), listed.len());
                for (t, p) in a.tested.iter().zip(&listed) {
                    let names = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().trim_end_matches(" silenced").trim_end_matches(" off").to_string()).collect::<Vec<_>>();
                    let mine = |k: &[usize]| k.iter().map(|&k| t.without[k].0.clone()).collect::<Vec<_>>();
                    for (line, end) in [(HOME_CUE_SHARE, ""), (HOME_CUE_SHARE_STRICT, "_strict")] {
                        let (chooses, eats) = (p["behaviour"][format!("chooser{end}")] == true, p["behaviour"]["eats"] == true);
                        match t.way(line) {
                            Way::Chooses(k) => {
                                assert!(chooses);
                                assert_eq!(mine(&k), names(&p[format!("choosing_parts{end}")]));
                                boxed += k.len();
                            }
                            Way::Eats(k) => {
                                assert!(!chooses && eats);
                                assert_eq!(mine(&k), names(&p["eating_parts"]));
                            }
                            Way::Neither => assert!(!chooses && !eats),
                        }
                    }
                }
                let groups = by_way(&a.tested, HOME_CUE_SHARE_STRICT);
                let share = |g: &(Way, Vec<&Tested>)| g.1.len() as f64 / a.tested.len() as f64;
                let effective = groups.iter().map(|g| -share(g) * share(g).ln()).sum::<f64>().exp();
                assert!((effective - a.solutions).abs() < 1e-5, "{effective} solutions and not {}", a.solutions);
            }
        }
        assert!(boxed > 0, "no population of these replies chooses and needs a part");
    }

    #[test]
    fn fisher_matches_the_command() {
        assert!((fisher(25, 80, 33, 80) - 0.2496).abs() < 5e-5);
        assert!((fisher(0, 40, 12, 40) - 0.0002).abs() < 5e-5);
        assert!((fisher(7, 40, 7, 40) - 1.0).abs() < 1e-9);
    }

    /// The arrows go from tile to tile of a grid with pools beside it, and
    /// stop at its edges.
    #[test]
    fn arrows_find_the_tile_beside() {
        // Two rows of three, and a pool at the end of each row.
        let tiles: Vec<Rect> = (0..8).map(|i| Rect { x: (i % 4) as f32 * 110.0, y: (i / 4) as f32 * 88.0 + if i % 4 == 3 { 17.0 } else { 0.0 }, w: 100.0, h: if i % 4 == 3 { 46.0 } else { 80.0 } }).collect();
        let go = |from, dir| beside(&tiles, from, dir);
        let (left, right, up, down) = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0));
        assert_eq!((go(0, right), go(1, right), go(2, right), go(3, right)), (Some(1), Some(2), Some(3), None));
        assert_eq!((go(1, down), go(5, up), go(5, left), go(4, left)), (Some(5), Some(1), Some(4), None));
        assert_eq!((go(3, down), go(7, left), go(0, up)), (Some(7), Some(6), None));
    }

    /// A command that is copied is one the shell reads as it was meant.
    #[test]
    fn paths_are_quoted_when_they_need_it() {
        assert_eq!(quoted(Path::new("runs/demo.sweep.json")), "runs/demo.sweep.json");
        assert_eq!(quoted(Path::new("/a b/it's.json")), "'/a b/it'\\''s.json'");
    }

    fn cell(index: usize, settings: &[(&str, &str)]) -> Cell {
        Cell { index, name: String::new(), settings: settings.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), config_hash: String::new(), run_dir: String::new(), config: None }
    }

    /// Going back from the seeds of a cell lands on that cell.
    #[test]
    fn going_back_from_a_cell_lands_on_it() {
        let mut shell = Shell::new(std::env::temp_dir(), Default::default());
        (shell.tile_at, shell.scroll) = (7, 120.0);
        shell.act(Click::Parts(Some("a".into())));
        assert_eq!((shell.tile_at, shell.scroll), (0, 0.0));
        shell.tile_at = 3;
        shell.act(Click::Parts(None));
        assert_eq!((shell.tile_at, shell.scroll, shell.parts.is_none()), (7, 120.0, true));
    }

    /// The readout of a curve says how many seeds it is of, and the table of
    /// parts which generation it tested.
    #[test]
    fn a_reading_says_what_it_is_of() {
        let q = Curve { middle: vec![2.0, -1.0], half: [vec![1.0, -1.0], vec![3.0, -1.0]], seeds: vec![4, 1] };
        assert_eq!(at_generation(&q, 0, 10.0), "median 2.00 of 4 seeds, middle half 1.00 to 3.00");
        assert_eq!(at_generation(&q, 1, 10.0), "-1.00 in 1 seed");
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parts-converge.json");
        let reply: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let mut tested = crate::data::load_converge(&file).unwrap().into_values().next().unwrap().tested;
        assert_eq!(tested_at(&tested), format!("The population of each seed at generation {}", reply["populations"][0]["generation"]));
        tested[0].generation = Some(3);
        assert!(tested_at(&tested).contains("from generation 3 to "));
    }

    /// Axes come out slowest first, a setting that never changes is not an
    /// axis, and settings that change together are one axis.
    #[test]
    fn axes_are_read_off_the_cells() {
        let mut cells = Vec::new();
        for (a, arch) in ["insect", "plastic"].iter().enumerate() {
            for (f, fix) in ["1.0", "0.5"].iter().enumerate() {
                for (r, rel) in ["1.0", "0.75", "0.5"].iter().enumerate() {
                    cells.push(cell(a * 6 + f * 3 + r, &[("brain.architecture", arch), ("world.fixity", fix), ("world.reliability", rel), ("generations", "300"), ("brain.cost_per_neuron", ["0.0", "0.1"][f]), ("base", "configs/x.yaml")]));
                }
            }
        }
        let (axes, at) = crate::data::sweep_axes(&cells);
        let names: Vec<&str> = axes.iter().map(|a| a.0.as_str()).collect();
        assert_eq!(names, ["architecture", "cost per neuron + fixity", "reliability"]);
        assert_eq!(axes[1].1, ["0.0 / 1.0", "0.1 / 0.5"]);
        assert_eq!(axes[2].1, ["1.0", "0.75", "0.5"]);
        assert_eq!(at[0], [0, 0, 0]);
        assert_eq!(at[11], [1, 1, 2]);
        assert_eq!(at[4], [0, 1, 1]);
    }
}
