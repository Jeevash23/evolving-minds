//! The sweep screen: every cell of a sweep on a grid over its axes.
//!
//! The last axis runs across and the one before it runs down. Axes before
//! those make one small grid for each of their values. A tile shows what
//! the seeds of its cell logged about themselves, on the measure chosen
//! above the grid. The tiles marked "all" pool the seeds of a row, of a
//! column, or of the whole grid.

use super::*;
use crate::data::{SweepCell, SweepData};
use em_engine::runner::{HOME_CUE_SHARE, HOME_CUE_SHARE_STRICT, LEARNER_INDEX};

/// The measures a tile can show, each with the line that explains it.
pub(super) const MEASURES: [(&str, &str); 7] = [
    ("Learners", "Seeds whose learning index is above 0.1. The index is each run's own probe, averaged over its last tenth. A dot is one seed"),
    ("Learning index", "Mean learning index over the seeds of a cell, from each run's own probe. A dot is one seed"),
    ("Foraging", "Mean net energy from food per creature, over each seed's last five generations. A dot is one seed"),
    ("Progress", "Generations done, of those asked for, over all the seeds of a cell, and how many seeds are finished"),
    // How alike the seeds of a cell ended, read from an em converge reply.
    ("Alike: behaviour", "Pairs of seeds of a cell that end with the same verdict in the home test, chooser or not, from em converge. A dot is one seed, at its share of approaches to good food. The stricter verdict leads, a share above 0.6, with the count by the old line of 0.5 beside it. v leads with the old one"),
    ("Alike: parts", "Pairs of seeds of a cell that need the same parts of the brain for what they do, from em converge. The small number is how many such solutions the seeds divide into"),
    ("Alike: wiring", "Convergence index of born wiring over the pairs of seeds of a cell, from em converge. 1 is the same wiring and 0 is no closer than two random starts"),
];

/// The first of the measures that come from a converge reply.
const ALIKE: usize = 4;

const TILE_H: f32 = 80.0;
const TOTAL_W: f32 = 116.0;
const TOTAL_H: f32 = 46.0;
const TILE_GAP: f32 = 8.0;
const BLOCK_GAP: f32 = 40.0;

/// What some cells say on one measure.
struct Reading {
    big: String,
    small: String,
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

/// How one tile is drawn.
struct Tile<'a> {
    reading: &'a Reading,
    /// Strength of the fill, 0 to 1. None draws an open tile, for totals.
    heat: Option<f32>,
    /// One dot per seed: the values, the ends of the scale, and whether
    /// the scale is the learning index (which marks zero and colours
    /// learners).
    strip: Option<(&'a [f64], f64, f64, bool)>,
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
            Key::Char('c') => self.act(Click::Compare),
            // Which verdict on choosing by cue leads: the stricter, or the old.
            Key::Char('v') => {
                self.old_verdict = !self.old_verdict;
                self.picks.clear();
            }
            Key::Esc if self.compare => self.act(Click::Compare),
            Key::Delete => match self.sweep_name.clone() {
                Some(name) => self.act(Click::TrashSweep(name)),
                None => return false,
            },
            Key::Up => self.scroll = (self.scroll - 84.0).max(0.0),
            Key::Down => self.scroll += 84.0,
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
        let nothing = |small: &str| Reading { big: "--".into(), small: small.into(), value: None };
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
                    let (lead, other, name) = if self.old_verdict { (HOME_CUE_SHARE, HOME_CUE_SHARE_STRICT, "strict") } else { (HOME_CUE_SHARE_STRICT, HOME_CUE_SHARE, "old") };
                    let ((k, agree), (k_other, _)) = (a.by_line(lead), a.by_line(other));
                    let n = if a.shares.is_empty() { a.populations } else { a.shares.len() as u64 };
                    Reading { big: pct(agree), small: format!("{k} of {n} choose · {k_other} {name}"), value: (!agree.is_nan()).then_some(agree) }
                }
                5 => Reading { big: pct(a.solution_agreement), small: format!("{} solutions", num(a.solutions, 1)), value: (!a.solution_agreement.is_nan()).then_some(a.solution_agreement) },
                _ => Reading { big: if a.wiring.is_nan() { "--".into() } else { num(a.wiring, 3) }, small: format!("distance {}", num(a.wiring_distance, 2)), value: (!a.wiring.is_nan()).then_some(a.wiring) },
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
            return Reading { big: format!("{}%", done * 100 / want), small: format!("{complete} of {total} seeds"), value: Some(done as f64 / want as f64) };
        }
        let index: Vec<f64> = cells.iter().flat_map(|c| c.index.iter().copied()).collect();
        let n = index.len();
        if n == 0 {
            // Folders of a sweep are made at its start. A cell with no
            // generation done yet is waiting for its turn.
            let moved = cells.iter().any(|c| self.runs.iter().find(|r| r.dir == c.dir).is_some_and(|r| r.progress().0 > 0));
            return nothing(if !started { "not started" } else if moved { "not probed" } else { "waiting" });
        }
        match measure {
            0 => {
                let learners = index.iter().filter(|&&x| x > LEARNER_INDEX).count();
                let wrong = index.iter().filter(|&&x| x < -LEARNER_INDEX).count();
                let small = if wrong > 0 { format!("of {n} · {wrong} wrong way") } else { format!("of {n}") };
                Reading { big: learners.to_string(), small, value: Some(learners as f64 / n as f64) }
            }
            1 => {
                let m = mean(&index).unwrap_or(0.0);
                Reading { big: num(m, 3), small: seeds_text(n), value: Some(m) }
            }
            _ => {
                let forage: Vec<f64> = cells.iter().flat_map(|c| c.foraging.iter().copied()).collect();
                let m = mean(&forage).unwrap_or(0.0);
                Reading { big: num(m, 2), small: seeds_text(n), value: Some(m) }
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
            if opens {
                s += ". Click to open the run";
            }
            return s;
        }
        let index: Vec<f64> = cells.iter().flat_map(|c| c.index.iter().copied()).collect();
        let forage: Vec<f64> = cells.iter().flat_map(|c| c.foraging.iter().copied()).collect();
        if index.is_empty() {
            return format!("{what}. Nothing probed yet");
        }
        let learners = index.iter().filter(|&&x| x > LEARNER_INDEX).count();
        let wrong = index.iter().filter(|&&x| x < -LEARNER_INDEX).count();
        let mut s = format!("{what}. {learners} of {} seeds are learners", index.len());
        if wrong > 0 {
            s += &format!(", {wrong} learn the wrong way round");
        }
        s += &format!(". Mean index {}, foraging {}", num(mean(&index).unwrap_or(0.0), 3), num(mean(&forage).unwrap_or(0.0), 2));
        if opens {
            s += ". Click to open the run";
        }
        s
    }

    fn tile(&mut self, c: &mut Canvas, r: Rect, tile: Tile) {
        let t = c.t;
        let hot = self.hot(r);
        // While comparing, a click chooses the tile instead of opening it.
        let pick = tile.pick.filter(|p| self.compare && p.seeds > 0);
        let click = if self.compare { pick.clone().map(Click::Pick) } else { tile.click };
        let chosen = self.picks.iter().position(|p| pick.as_ref().is_some_and(|q| q.key == p.key));
        let k = c.anim(tile.key, if hot && click.is_some() { 1.0 } else { 0.0 });
        let known = tile.reading.value.is_some();
        match tile.heat {
            Some(x) if known => c.rect(r.x, r.y, r.w, r.h, mix(t.surface, t.text3, 0.04 + 0.40 * x)),
            Some(_) => c.rect(r.x, r.y, r.w, r.h, t.surface),
            None => {}
        }
        let edge = if tile.heat.is_some() { mix(t.border, t.text2, k) } else { mix(alpha(t.border, 0.7), t.text3, k) };
        c.outline(r.x, r.y, r.w, r.h, 0.0, 1.0 + 0.5 * k, edge);
        let total = tile.heat.is_none();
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
        let room = r.x + r.w - e - if chosen.is_some() { 34.0 } else { 16.0 };
        if room > 24.0 {
            // A narrow total has room for a count only, or for nothing. The
            // tooltip says the rest.
            let whole = tile.reading.small.as_str();
            let said = if !total || c.measure(whole, Font::UiSmall) <= room { whole } else if whole.starts_with("of ") { whole.split(" · ").next().unwrap_or("") } else { "" };
            let small = c.fit(said, Font::UiSmall, room);
            c.label(e + 7.0, if total { top + 1.0 } else { top + 7.0 }, &small, Font::UiSmall, if total { t.text3 } else { t.text2 });
        }
        let (x0, x1, y) = (r.x + 12.0, r.x + r.w - 12.0, r.y + r.h - 17.0);
        if let Some((values, lo, hi, index)) = tile.strip {
            let px = |v: f64| x0 + ((v - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0) as f32 * (x1 - x0);
            c.line((x0, y), (x1, y), 1.0, alpha(t.text3, 0.35));
            if index {
                // Zero, and the line a seed has to pass to count as a learner.
                c.line((px(0.0), y - 5.0), (px(0.0), y + 5.0), 1.0, alpha(t.text3, 0.7));
                c.line((px(LEARNER_INDEX), y - 3.0), (px(LEARNER_INDEX), y + 3.0), 1.0, alpha(t.text3, 0.5));
            }
            for &v in values {
                let col = if !index {
                    alpha(t.text2, 0.7)
                } else if v > LEARNER_INDEX {
                    t.text
                } else if v < -LEARNER_INDEX {
                    t.warning
                } else {
                    alpha(t.text3, 0.75)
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
        let widths: Vec<f32> = MEASURES.iter().map(|n| c.measure(n.0, Font::UiSmall) + 24.0).collect();
        let seg = widths.iter().sum::<f32>() + 6.0;
        let mut x = PAD + 3.0;
        for (k, (label, _)) in MEASURES.iter().enumerate() {
            let r = Rect { x, y: top + 3.0, w: widths[k], h: CONTROL - 6.0 };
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
            x += widths[k];
        }
        let cx = PAD + seg + 12.0;
        let after = self.button(c, cx, top, None, "Compare", Click::Compare, if self.compare { Kind::Primary } else { Kind::Secondary }, true);
        if self.hot(Rect { x: cx, y: top, w: after - cx, h: CONTROL }) {
            self.hint(id("compare", m as u64), &format!("Choose two tiles and test their counts of {} against each other  (c)", self.compared_name(m)));
        }
        let (line, result) = if self.compare {
            self.comparison()
        } else if m >= ALIKE && sw.converge.is_none() {
            // Nothing to show yet. Say how to make the reply.
            (format!("No reply yet. Run: em converge runs/{}.sweep.json --summary --out {}", sw.name, sw.converge_wanted.strip_prefix(&self.root).unwrap_or(&sw.converge_wanted).display()), false)
        } else if m == 5 && sw.cells.iter().filter_map(|c| c.alike.as_ref()).any(|a| a.by_old_rule != self.old_verdict) {
            // Solutions are counted by the rule the reply was made with.
            // Kept short, so that the command is not cut off.
            let (made, other, wanted) = if self.old_verdict { ("the stricter", "the old", " --verdict old") } else { ("the old", "the stricter", "") };
            (format!("Counted by {made} verdict. For {other}: em converge runs/{}.sweep.json --summary{wanted} --out FILE", sw.name), false)
        } else {
            (MEASURES[m].1.to_string(), false)
        };
        let said = c.fit(&line, if result { Font::Ui } else { Font::UiSmall }, w - PAD - after - 16.0);
        c.label(after + 16.0, top + (CONTROL - c.ch) * 0.5, &said, if result { Font::Ui } else { Font::UiSmall }, if result { t.text } else { t.text3 });
        // A line that did not fit can be read whole by resting on it.
        if said != line && self.hot(Rect { x: after + 16.0, y: top, w: w - PAD - after - 16.0, h: CONTROL }) {
            self.hint(id("measureline", m as u64), &line);
        }

        // Every cell on its own, to set the scale of the colours.
        let each: Vec<Reading> = sw.cells.iter().map(|cell| self.reading(m, &[cell])).collect();
        let values: Vec<f64> = each.iter().filter_map(|r| r.value).collect();
        let (vmin, vmax) = (values.iter().copied().fold(f64::INFINITY, f64::min), values.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let (lo, hi) = match m {
            0 => (0.0, vmax.max(0.0)),
            // Shares of pairs and of work done run from none to all.
            3 | 4 | 5 => (0.0, 1.0),
            6 => (vmin.min(0.0), vmax.max(0.05)),
            _ => (vmin, vmax),
        };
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
        let dots = |cell| dots_of(cell, m);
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
        let label_w = if n >= 2 { axes[n - 2].1.iter().map(|v| c.measure(v, Font::Ui)).fold(c.measure(&axes[n - 2].0, Font::UiSmall), f32::max) + 18.0 } else { 0.0 };
        let fixed = label_w + (cols - 1) as f32 * TILE_GAP + if totals { TILE_GAP + 6.0 + TOTAL_W } else { 0.0 };
        let min_tile = 104.0;
        let mut per_row = blocks.len();
        while per_row > 1 && per_row as f32 * (fixed + cols as f32 * min_tile) + (per_row - 1) as f32 * BLOCK_GAP > full {
            per_row -= 1;
        }
        let room = (full - (per_row - 1) as f32 * BLOCK_GAP) / per_row as f32;
        let tile_w = ((room - fixed) / cols as f32).clamp(56.0, 210.0);
        let block_w = fixed + cols as f32 * tile_w;
        let title_h = if outer > 0 { 30.0 } else { 0.0 };
        let head_h = if n >= 1 { 44.0 } else { 0.0 };
        let block_h = title_h + head_h + rows as f32 * (TILE_H + TILE_GAP) - TILE_GAP + if totals { 6.0 + TILE_GAP + TOTAL_H } else { 0.0 };
        let lines = blocks.len().div_ceil(per_row);

        let (lt, lb) = (top + CONTROL + 22.0, h - 12.0);
        let content = lines as f32 * (block_h + BLOCK_GAP) - BLOCK_GAP;
        let view = (lb - lt).max(40.0);
        self.scroll = self.scroll.clamp(0.0, (content - view).max(0.0));
        let at = c.ease(id("gridscroll", 0), self.scroll, 0.14).round();
        self.scrollbar(c, w - 12.0, lt, view, self.scroll as usize, view as usize, content as usize);
        c.clip(0.0, lt, w, view);
        self.view = (lt, lb);
        let from = self.hits.len();
        let find = |place: &[usize]| sw.cells.iter().position(|cell| cell.at == place);
        for (b, outer_at) in blocks.iter().enumerate() {
            let bx = PAD + (b % per_row) as f32 * (block_w + BLOCK_GAP);
            let mut y = lt + (b / per_row) as f32 * (block_h + BLOCK_GAP) - at;
            if y > lb || y + block_h < lt {
                continue;
            }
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
                let ty = y + r as f32 * (TILE_H + TILE_GAP);
                let row_said = if n >= 2 { format!("{} {}", axes[n - 2].0, axes[n - 2].1[r]) } else { String::new() };
                if n >= 2 {
                    c.label(bx, ty + (TILE_H - c.ch) * 0.5, &axes[n - 2].1[r], Font::Ui, t.text2);
                }
                for k in 0..cols {
                    let rect = Rect { x: col_x(k), y: ty, w: tile_w, h: TILE_H };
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
                            let strip = (m != 3 && !dots(cell).is_empty()).then(|| (dots(cell), dlo, dhi, m < 2));
                            let bar = (m == 3).then(|| each[i].value.unwrap_or(0.0) as f32);
                            let mut tip = self.account(&what, &[cell], on_disk && !self.compare);
                            if let Some((frac, busy)) = partial {
                                tip = if frac > 0.0 { format!("{} and {:.0}% done. {tip}", if busy { "At work" } else { "Stopped" }, 100.0 * frac) } else { format!("Waiting for its turn. {tip}") };
                            }
                            let (count, seeds) = self.compared(m, &[cell]);
                            self.tile(c, rect, Tile { reading: &each[i], heat: Some(heat(each[i].value)), strip, bar, partial, click: on_disk.then(|| Click::OpenRun(cell.dir.clone())), tip, key, pick: Some(Pick { key, what, count, seeds }) });
                        }
                        None => {
                            let none = Reading { big: "--".into(), small: "no such cell".into(), value: None };
                            self.tile(c, rect, Tile { reading: &none, heat: Some(0.0), strip: None, bar: None, partial: None, click: None, tip: String::new(), key, pick: None });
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
                    self.tile(c, Rect { x: total_x, y: ty + (TILE_H - TOTAL_H) * 0.5, w: TOTAL_W, h: TOTAL_H }, Tile { reading: &reading, heat: None, strip: None, bar: None, partial: None, click: None, tip, key, pick: Some(Pick { key, what, count, seeds }) });
                }
            }
            if totals {
                let ty = y + rows as f32 * (TILE_H + TILE_GAP) + 6.0;
                c.label(bx, ty + (TOTAL_H - c.ch) * 0.5, "all", Font::UiSmall, t.text3);
                for k in 0..cols {
                    let cells = pool(None, Some(k));
                    let reading = self.reading(m, &cells);
                    let what = said.iter().cloned().chain([format!("{} {}, every {}", axes[n - 1].0, axes[n - 1].1[k], axes[n - 2].0)]).collect::<Vec<_>>().join(" · ");
                    let tip = self.account(&what, &cells, false);
                    let (count, seeds) = self.compared(m, &cells);
                    let key = salt ^ id("colall", k as u64);
                    self.tile(c, Rect { x: col_x(k), y: ty, w: tile_w, h: TOTAL_H }, Tile { reading: &reading, heat: None, strip: None, bar: None, partial: None, click: None, tip, key, pick: Some(Pick { key, what, count, seeds }) });
                }
                let cells = pool(None, None);
                let reading = self.reading(m, &cells);
                let what = if said.is_empty() { "the whole sweep".to_string() } else { format!("{}, every cell", said.join(" · ")) };
                let tip = self.account(&what, &cells, false);
                let (count, seeds) = self.compared(m, &cells);
                let key = salt ^ id("all", 0);
                self.tile(c, Rect { x: total_x, y: ty, w: TOTAL_W, h: TOTAL_H }, Tile { reading: &reading, heat: None, strip: None, bar: None, partial: None, click: None, tip, key, pick: Some(Pick { key, what, count, seeds }) });
            }
        }
        self.clamp_hits(from, lt, lb);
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

    #[test]
    fn fisher_matches_the_command() {
        assert!((fisher(25, 80, 33, 80) - 0.2496).abs() < 5e-5);
        assert!((fisher(0, 40, 12, 40) - 0.0002).abs() < 5e-5);
        assert!((fisher(7, 40, 7, 40) - 1.0).abs() < 1e-9);
    }

    fn cell(index: usize, settings: &[(&str, &str)]) -> Cell {
        Cell { index, name: String::new(), settings: settings.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), config_hash: String::new(), run_dir: String::new(), config: None }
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
