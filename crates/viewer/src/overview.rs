//! The Overview: the curves of one run across generations, beside the
//! list of its seeds.
//!
//! With a few seeds each has its own thin line and the strong one is their
//! mean. With many, the strong line is their median, inside a band that
//! holds the middle half of them, and a paler one that holds them all.

use super::*;
use crate::data::{counts, MANY};

/// The least height of a plot before the column of plots scrolls.
const PLOT_H: f32 = 112.0;
/// Height of one seed in the list.
pub(super) const SEED_ROW: f32 = 30.0;

/// The measured values of a series that have to be drawn so that nothing
/// is lost: of those that share a column of pixels, the lowest and the
/// highest, in the order they were measured. `column` says where on the
/// axis a generation falls.
pub(super) fn thin(v: &[f64], column: impl Fn(usize) -> i32) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    // The column at work, and its lowest and highest value so far.
    let mut now: Option<(i32, usize, usize)> = None;
    let close = |out: &mut Vec<usize>, lo: usize, hi: usize| {
        out.push(lo.min(hi));
        if lo != hi {
            out.push(lo.max(hi));
        }
    };
    for g in (0..v.len()).filter(|&g| !v[g].is_nan()) {
        let at = column(g);
        match &mut now {
            Some((col, lo, hi)) if *col == at => {
                if v[g] < v[*lo] {
                    *lo = g;
                }
                if v[g] > v[*hi] {
                    *hi = g;
                }
            }
            _ => {
                if let Some((_, lo, hi)) = now.replace((at, g, g)) {
                    close(&mut out, lo, hi);
                }
            }
        }
    }
    if let Some((_, lo, hi)) = now {
        close(&mut out, lo, hi);
    }
    out
}

/// Draw a band between two series over the generations. The band of a column
/// of pixels runs from the lowest low to the highest high in it.
pub(super) fn band(c: &mut Canvas, [low, high]: &[Vec<f64>; 2], px: impl Fn(usize) -> f32, py: impl Fn(f64) -> f32, ink: Color) {
    let column = |g: usize| px(g) as i32;
    let mut last: Option<(f32, f32, f32)> = None;
    for part in (0..low.len()).filter(|&i| !low[i].is_nan()).collect::<Vec<_>>().chunk_by(|&a, &b| column(a) == column(b)) {
        let bottom = part.iter().map(|&i| low[i]).fold(f64::MAX, f64::min);
        let top = part.iter().map(|&i| high[i]).fold(f64::MIN, f64::max);
        let p = (px(part[0]), py(top), py(bottom));
        if let Some(q) = last {
            c.tri((q.0, q.1), (p.0, p.1), (p.0, p.2), ink);
            c.tri((q.0, q.1), (p.0, p.2), (q.0, q.2), ink);
        }
        last = Some(p);
    }
}

/// Draw a series as a line through every value that has to be seen.
pub(super) fn curve(c: &mut Canvas, v: &[f64], px: impl Fn(usize) -> f32, py: impl Fn(f64) -> f32, room: f32, col: Color, width: f32) {
    let points = thin(v, |g| px(g) as i32);
    // A line with a peak in every column would fill in if it were thick.
    let width = if points.len() as f32 > room * 0.8 { width.min(1.1) } else { width };
    for pair in points.windows(2) {
        c.line((px(pair[0]), py(v[pair[0]])), (px(pair[1]), py(v[pair[1]])), width, col);
    }
    // A single measured point is a dot, or it would not be seen.
    if let [only] = points[..] {
        c.disc(px(only), py(v[only]), width + 0.7, col);
    }
}

/// The generation nearest to `g` in which this series was measured.
pub(super) fn measured_near(v: &[f64], g: usize) -> Option<usize> {
    (0..v.len()).filter(|&i| !v[i].is_nan()).min_by_key(|&i| i.abs_diff(g))
}

/// A value of a series, with as many digits as its range on the axis
/// needs. A count is a whole number, unless it is a mean of several.
pub(super) fn figure(v: f64, range: f64, count: bool) -> String {
    if v.is_nan() {
        return "–".into();
    }
    if count {
        return if v.fract() == 0.0 { format!("{v:.0}") } else { format!("{v:.1}") };
    }
    let digits = (2.0 - range.max(1e-9).log10().floor()).clamp(0.0, 3.0) as usize;
    let s = format!("{v:.digits$}");
    // No minus sign on a nought.
    if s.trim_start_matches(['-', '0', '.']).is_empty() { s.trim_start_matches('-').to_string() } else { s }
}

/// The lowest and highest value a run ever measured of a series.
fn range_of(run: &RunData, k: usize) -> Option<(f64, f64)> {
    let all = run.seeds.iter().flat_map(|s| s.series[k].iter().copied()).filter(|v| !v.is_nan());
    let (lo, hi) = all.fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v), b.max(v)));
    (lo <= hi).then_some((lo, hi))
}

/// Whether a series is written in whole numbers: it counts something, or
/// its ends are whole and far apart, as with a depth in generations.
fn whole(k: usize, least: f64, most: f64) -> bool {
    counts(k) || (least.fract() == 0.0 && most.fract() == 0.0 && most - least >= 4.0)
}

/// How a plot is drawn, which is the same for every plot of the screen.
struct Look {
    /// Room for the numbers of the value axis, left of the curves.
    gutter: f32,
    /// Generation under the mouse, and where that is along the axis.
    hover: Option<(usize, f32)>,
    /// A seed pointed at in the list.
    seed: Option<u32>,
    /// This is the one plot shown, at full size.
    big: bool,
    step: &'static str,
}

impl Shell {
    /// Title and explanation of a series.
    fn series_name(run: &RunData, k: usize) -> (String, String) {
        let (name, about) = SERIES[k].1.split_once("  ").unwrap_or((SERIES[k].1, ""));
        let mut title = name.to_string();
        if let Some(first) = title.get_mut(0..1) {
            first.make_ascii_uppercase();
        }
        // The openness panel says how long a line must last to count.
        let about = if SERIES[k].0 == "openness:persistent" { format!("{about}, with a window of {} steps", run.window) } else { about.to_string() };
        (title, about)
    }

    /// One plot of a series, inside a card.
    fn plot(&mut self, c: &mut Canvas, r: Rect, run: &RunData, k: usize, look: &Look) {
        let t = c.t;
        c.card(r.x, r.y, r.w, r.h, RADIUS);
        let (title, about) = Self::series_name(run, k);
        // The title enlarges the plot, or puts it back.
        let right = r.x + r.w - 14.0;
        let e = c.label(r.x + 16.0, r.y + 10.0, &c.fit(&title, Font::UiBold, r.w - 60.0), Font::UiBold, t.text);
        let head = Rect { x: r.x + 1.0, y: r.y + 1.0, w: r.w - 2.0, h: 29.0 };
        let over = self.hot(head);
        glyph(c, if look.big { 6 } else { 5 }, right - 6.0, r.y + 18.0, if over { t.text } else { alpha(t.text3, 0.7) });
        if over {
            self.hint(id("enlarge", k as u64), if look.big { "Back to every measure  (Esc)" } else { "Show this one large" });
        }
        self.hits.push((head, Click::Enlarge(if look.big { None } else { Some(k) })));
        let right = right - 22.0;

        // The area the curves are drawn in.
        let g = Rect { x: r.x + 16.0 + look.gutter, y: r.y + 38.0, w: r.w - 32.0 - look.gutter, h: r.h - 52.0 };
        let Some((least, most)) = range_of(run, k) else {
            c.label(e + 10.0, r.y + 10.0, &c.fit(&about, Font::UiSmall, right - e - 10.0), Font::UiSmall, t.text3);
            // Logs are written at checkpoints, so a young run has no curves yet.
            let nothing_yet = run.seeds.iter().all(|s| s.series[0].is_empty());
            c.label_mid(g.x + g.w * 0.5, g.y + g.h * 0.5 - c.ch * 0.5, if run.openness_pending && SERIES[k].0.starts_with("openness:") { "Asking em openness" } else if nothing_yet { "Curves appear at the first checkpoint" } else { "Not measured in this run" }, Font::UiSmall, t.text3);
            return;
        };
        let (mut lo, mut hi) = (least, most);
        // A series that barely moves is drawn flat, not blown up to fill
        // the plot, which would make noise look like a signal.
        let slack = 0.02 * hi.abs().max(lo.abs()).max(0.05);
        let flat = hi - lo < slack;
        if flat {
            let mid = (hi + lo) * 0.5;
            (lo, hi) = (mid - slack * 0.5, mid + slack * 0.5);
        }
        // The scale eases when new data moves it.
        let lo = c.ease(id("plo", k as u64), lo as f32, 0.3) as f64;
        let hi = c.ease(id("phi", k as u64), hi as f32, 0.3) as f64;
        let gens = run.generations.max(2);
        let px = |gen: usize| g.x + g.w * gen as f32 / (gens - 1) as f32;
        let py = |v: f64| g.y + g.h - g.h * ((v - lo) / (hi - lo).max(1e-12)) as f32;

        // The value axis: a line and a number at the lowest and the highest
        // value, and at zero when it lies between them.
        let count = whole(k, least, most);
        let mut marks: Vec<(f64, bool)> = if flat { vec![((least + most) * 0.5, false)] } else { vec![(least, false), (most, false)] };
        if least < 0.0 && most > 0.0 && !flat {
            marks.push((0.0, true));
        }
        for &(v, zero) in &marks {
            let y = py(v);
            c.rect(g.x, y, g.w, 1.0, if zero { t.border_strong } else { alpha(t.border, 0.8) });
            if !zero || (y - py(least)).abs() > 13.0 && (y - py(most)).abs() > 13.0 {
                c.label_right(g.x - 8.0, y - c.ch * 0.5, &figure(v, most - least, count), Font::MonoSmall, t.text3);
            }
        }

        let column = |gen: usize| px(gen) as i32;
        let curve = |c: &mut Canvas, v: &[f64], col: Color, width: f32| curve(c, v, px, py, g.w, col, width);
        let chosen = self.seed.and_then(|sd| run.seeds.iter().find(|s| s.seed == sd));
        let main: &[f64] = chosen.map_or(&run.middle[k], |s| &s.series[k]);
        match &run.spread {
            Some(spread) => {
                for (of, ink) in [(&spread[k].all, 0.05), (&spread[k].half, if chosen.is_some() { 0.09 } else { 0.15 })] {
                    band(c, of, px, py, alpha(t.text, ink));
                }
                if chosen.is_some() {
                    curve(c, &run.middle[k], alpha(t.text3, 0.8), 1.0);
                }
            }
            None => {
                for s in run.seeds.iter().filter(|s| Some(s.seed) != self.seed) {
                    curve(c, &s.series[k], alpha(t.text3, if chosen.is_some() { 0.35 } else { 0.6 }), 1.0);
                }
                // A soft wash under the main curve, down to zero or the floor.
                let base = py(0.0f64.clamp(lo, hi));
                for pair in thin(main, column).windows(2) {
                    let (q, p) = ((px(pair[0]), py(main[pair[0]])), (px(pair[1]), py(main[pair[1]])));
                    c.tri(q, p, (p.0, base), alpha(t.text, 0.05));
                    c.tri(q, (p.0, base), (q.0, base), alpha(t.text, 0.05));
                }
            }
        }
        curve(c, main, t.text, 1.6);
        if let Some(s) = look.seed.filter(|&s| Some(s) != self.seed).and_then(|sd| run.seeds.iter().find(|s| s.seed == sd)) {
            curve(c, &s.series[k], t.mark, 1.3);
        }

        let mut end = right;
        if let Some((gen, f)) = look.hover {
            let x = g.x + g.w * f;
            c.rect(x, g.y - 4.0, 1.0, g.h + 8.0, alpha(t.mark, 0.8));
            // Probes run every few generations. The readout names the one
            // the value was measured in, which may not be the one pointed at.
            // As much of it is said as there is room for beside the title.
            let said = match measured_near(main, gen) {
                Some(i) => {
                    c.disc(px(i), py(main[i]), 3.5, t.mark);
                    c.ring(px(i), py(main[i]), 5.5, 1.5, t.surface);
                    let say = |v: f64| figure(v, (most - least) * 0.1, count);
                    let (value, short) = (say(main[i]), format!("{} {i}   {}", look.step, say(main[i])));
                    match &run.spread {
                        Some(s) if chosen.is_none() => vec![format!("{short}  ({} to {})", say(s[k].half[0][i]), say(s[k].half[1][i])), short, value],
                        _ => vec![short, value],
                    }
                }
                None => vec!["not measured".to_string()],
            };
            let room = right - e - 12.0;
            let text = said.iter().find(|s| c.measure(s, Font::Mono) <= room).or(said.last()).cloned().unwrap_or_default();
            end = right - c.measure(&text, Font::Mono) - 12.0;
            c.text_right(right, r.y + 10.0, &text, t.mark);
        }
        if end - e > 60.0 {
            c.label(e + 10.0, r.y + 10.0, &c.fit(&about, Font::UiSmall, end - e - 10.0), Font::UiSmall, t.text3);
        }
    }

    /// Keys of the Overview that act on the open run.
    pub(super) fn run_key(&mut self, key: Key) -> bool {
        let Some(dir) = self.run_dir.clone() else { return false };
        match key {
            Key::Char('r') => self.act(Click::Rename(dir)),
            Key::Char('n') => self.act(Click::Note(dir)),
            Key::Char('p') => self.act(Click::Pin(dir)),
            Key::Delete => self.act(Click::Trash(dir)),
            Key::Char('a') => self.act(Click::AddSeeds(0)),
            Key::Char('+') if self.add > 0 => self.act(Click::AddSeeds(1)),
            Key::Char('-') if self.add > 0 => self.act(Click::AddSeeds(-1)),
            Key::Enter if self.add > 0 => self.act(Click::AddGo),
            Key::Up | Key::Down | Key::Enter => {
                let Some(run) = self.run.clone() else { return false };
                let entry = |s: Option<u32>| s.and_then(|s| run.seeds.iter().position(|d| d.seed == s)).map_or(0, |i| i + 1);
                match key {
                    Key::Enter if self.keyed => self.act(Click::Seed(self.seed_at.checked_sub(1).and_then(|i| run.seeds.get(i)).map(|s| s.seed))),
                    Key::Enter => return false,
                    // The first press shows where the keyboard is.
                    _ if !self.keyed => self.seed_at = entry(self.seed),
                    Key::Up => self.seed_at = self.seed_at.saturating_sub(1),
                    _ => self.seed_at = (self.seed_at + 1).min(run.seeds.len()),
                }
                self.keyed = true;
                self.reveal(Pane::Seeds, self.seed_at as f32 * SEED_ROW, SEED_ROW);
            }
            Key::Esc if self.add > 0 => self.add = 0,
            Key::Esc if self.big.is_some() => self.big = None,
            _ => return false,
        }
        true
    }

    pub(super) fn draw_run(&mut self, c: &mut Canvas, w: f32, h: f32) {
        let t = c.t;
        let Some(info) = self.info() else {
            let name = self.run_dir.as_ref().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().to_string());
            let top = self.header(c, name.as_deref().map_or("Run", |n| split_name(n).0), "Curves across generations for every seed", w - 2.0 * PAD);
            let (title, text) = match &self.run_dir {
                // A folder that is there is being read. One that is not is
                // the folder of a run that was started a moment ago.
                Some(d) if d.join("manifest.json").is_file() => ("Reading the run", format!("From {}.", Self::tidy(d))),
                Some(_) => ("Starting", "The run appears here as soon as its first files are written.".to_string()),
                None => ("No run open", "Pick one from Runs, or start one from New run.".to_string()),
            };
            self.blank(c, Rect { x: 0.0, y: top, w, h: h - top }, title, &text);
            return;
        };
        let (state, col) = self.state(&t, &info);
        let (done, want) = info.progress();
        let hash = split_name(&info.name).1;
        let label = self.label(&info);
        let name = data::title(&info.name, &label).to_string();
        // Actions on the right, then the title takes what is left.
        let mut bx = w - PAD;
        let lw = c.measure("Lineage", Font::UiBold) + 30.0;
        bx -= lw;
        self.button(c, bx, 26.0, Some(lw), "Lineage", Click::Nav(Screen::Lineage), Kind::Secondary, true);
        if info.active {
            let sw = c.measure("Stop", Font::UiBold) + 30.0;
            bx -= sw + 10.0;
            self.button(c, bx, 26.0, Some(sw), "Stop", Click::Stop, Kind::Danger, true);
        } else if !info.complete() {
            let sw = c.measure("Resume", Font::UiBold) + 30.0;
            bx -= sw + 10.0;
            self.button(c, bx, 26.0, Some(sw), "Resume", Click::Resume, Kind::Primary, true);
        }
        // More seeds for the same config: the run grows, nothing is redone.
        if !info.active && info.error.is_none() {
            if self.add == 0 {
                let sw = c.measure("Add seeds", Font::UiBold) + 30.0;
                bx -= sw + 10.0;
                let r = Rect { x: bx, y: 26.0, w: sw, h: CONTROL };
                self.button(c, bx, 26.0, Some(sw), "Add seeds", Click::AddSeeds(0), Kind::Secondary, true);
                if self.hot(r) {
                    self.hint(id("addseeds", 0), "Run more seeds of this same config  (a)");
                }
            } else {
                let go = format!("Add {}", if self.add == 1 { "1 seed".to_string() } else { format!("{} seeds", self.add) });
                let gw = c.measure("Add 99 seeds", Font::UiBold) + 30.0;
                bx -= gw + 10.0;
                self.button(c, bx, 26.0, Some(gw), &go, Click::AddGo, Kind::Primary, true);
                bx -= 30.0 + 6.0;
                self.button(c, bx, 26.0, Some(30.0), "+", Click::AddSeeds(1), Kind::Secondary, self.add < 99);
                bx -= 30.0 + 4.0;
                self.button(c, bx, 26.0, Some(30.0), "-", Click::AddSeeds(-1), Kind::Secondary, self.add > 1);
            }
        }
        bx = self.tools(c, bx - 12.0, 28.0, &info, &label, 1);
        let room = (bx - PAD - 150.0).max(120.0);
        let what = format!("{} brain · config {} · {} of {} {} over all seeds{}", info.arch, hash, done, want, if info.eco { "epochs" } else { "generations" }, if info.eco { " · ecological: no generations, creatures are born and die as the world runs" } else { "" });
        // A renamed run still says which folder it is.
        let what = if label.name.is_empty() { what } else { format!("{} · {what}", info.name) };
        let what = if label.note.is_empty() { what } else { format!("{}  ·  {what}", label.note) };
        let typing = self.edit.as_ref().filter(|e| e.field == Field::Name(info.dir.clone()) || e.field == Field::Note(info.dir.clone())).map(|e| (e.text.clone(), matches!(e.field, Field::Name(_))));
        let top = match typing {
            Some((text, true)) => {
                self.field(c, Rect { x: PAD - 10.0, y: 15.0, w: room.min(460.0) + 150.0, h: 32.0 }, &text, "A name for this run", true);
                c.label(PAD, 51.0, &c.fit(&what, Font::Ui, room), Font::Ui, t.text2);
                88.0
            }
            Some((text, false)) => {
                c.label(PAD, TITLE_Y, &c.fit(&name, Font::Title, room), Font::Title, t.text);
                self.field(c, Rect { x: PAD - 10.0, y: 46.0, w: (room + 150.0).min(680.0), h: 30.0 }, &text, "A note about this run", true);
                88.0
            }
            None => {
                let top = self.header(c, &name, &what, room);
                let mut tx = PAD + c.measure(&c.fit(&name, Font::Title, room), Font::Title) + 14.0;
                if label.pinned {
                    glyph(c, 0, tx + 4.0, 33.0, t.accent);
                    tx += 20.0;
                }
                self.pill(c, tx, 23.0, state, col);
                top
            }
        };

        let body = h - top - 20.0;
        let Some(run) = self.run.clone() else {
            let n = info.status.as_ref().map_or(0, |s| s.seeds_total);
            let text = info.error.clone().unwrap_or_else(|| format!("The logs of {} are being read.", if n == 1 { "1 seed".to_string() } else { format!("{n} seeds") }));
            self.blank(c, Rect { x: 0.0, y: top, w, h: body }, if info.error.is_some() { "This run cannot be read" } else { "Reading the curves" }, &text);
            return;
        };

        // Seeds, in a card on the left.
        let lw = 252.0;
        let many = run.seeds.len() > MANY;
        c.card(PAD, top, lw, body, RADIUS);
        c.label(PAD + 16.0, top + 14.0, "Seeds", Font::UiBold, t.text);
        c.label_right(PAD + lw - 16.0, top + 14.0, last_foraging(info.eco), Font::UiSmall, t.text3);
        let row = SEED_ROW;
        let status = info.status.as_ref();
        let progress = |seed: u32| status.and_then(|st| st.seeds.iter().find(|p| p.seed == seed));
        // On a finished run a bar shows the seed's foraging, from zero to
        // the best seed. While it is at work a bar shows how far a seed is.
        let values: Vec<f64> = run.seeds.iter().filter_map(|s| progress(s.seed)).map(|p| p.foraging).filter(|v| v.is_finite()).collect();
        let (vlo, vhi) = values.iter().fold((0.0f64, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
        let list = Rect { x: PAD + 1.0, y: top + 40.0, w: lw - 2.0, h: body - 48.0 };
        let entries = run.seeds.len() + 1;
        let (y0, from) = self.begin_pane(c, Pane::Seeds, list, entries as f32 * row, PAD + lw - 8.0);
        // Entry 0 is "all seeds", then one entry per seed.
        let chosen_at = self.seed.and_then(|sd| run.seeds.iter().position(|s| s.seed == sd)).map_or(0, |i| i + 1);
        let hy = c.anim(id("seedsel", 0), chosen_at as f32 * row);
        c.round(PAD + 6.0, y0 + hy, lw - 12.0, row - 2.0, RADIUS, t.selected);
        c.rect(PAD + 6.0, y0 + hy + 6.0, 2.0, row - 14.0, t.mark);
        let mut pointed = None;
        for entry in 0..entries {
            let y = y0 + entry as f32 * row;
            if y + row < list.y || y > list.y + list.h {
                continue;
            }
            let r = Rect { x: PAD + 6.0, y, w: lw - 12.0, h: row - 2.0 };
            let chosen = entry == chosen_at;
            let k = c.anim(id("seedrow", entry as u64), if self.hot(r) && !chosen { 1.0 } else { 0.0 });
            if k > 0.01 {
                c.round(r.x, r.y, r.w, r.h, RADIUS, alpha(t.hover, k));
            }
            let ty = y + (row - 2.0 - c.ch) * 0.5;
            let ink = if chosen { t.text } else { t.text2 };
            let focus = self.keyed && self.seed_at == entry;
            if focus {
                c.outline(r.x, r.y, r.w - 4.0, r.h, RADIUS, 1.5, t.text);
            }
            if entry == 0 {
                c.label(PAD + 18.0, ty, "All seeds", if chosen { Font::UiBold } else { Font::Ui }, ink);
                c.label_right(PAD + lw - 16.0, ty, if many { "median" } else { "mean" }, Font::UiSmall, t.text3);
                self.hits.push((r, Click::Seed(None)));
                continue;
            }
            let s = &run.seeds[entry - 1];
            if self.hot(r) || focus {
                pointed = Some(s.seed);
            }
            c.text(PAD + 18.0, ty, &format!("{:03}", s.seed), ink);
            if let Some(why) = &s.fault {
                c.label(PAD + 58.0, ty, "log cannot be read", Font::UiSmall, t.warning);
                if self.hot(r) {
                    self.hint(id("fault", s.seed as u64), &format!("What this seed logged is missing from the curves. {why}"));
                }
                self.hits.push((r, Click::Seed(Some(s.seed))));
                continue;
            }
            let (bx, by, bw) = (PAD + 58.0, ty + c.ch * 0.5 - 3.0, 84.0);
            match progress(s.seed) {
                Some(p) if info.complete() => {
                    if p.foraging.is_finite() && vhi > vlo {
                        let at = |v: f64| bx + bw * ((v - vlo) / (vhi - vlo)) as f32;
                        let (a, b) = (at(p.foraging.min(0.0)), at(p.foraging.max(0.0)));
                        c.rect(bx, by + 2.0, bw, 1.0, t.border);
                        c.rect(a, by + 1.0, (b - a).max(1.0), 3.0, ink);
                    }
                    c.text_right(PAD + lw - 16.0, ty, &num(p.foraging, 2), ink);
                }
                Some(p) => {
                    let frac = p.generation as f32 / p.generations.max(1) as f32;
                    let tone = if p.complete { t.text3 } else if info.active { t.success } else { t.warning };
                    self.progress(c, id(&info.name, 100 + s.seed as u64), bx, by, bw, frac, tone);
                    c.text_right(PAD + lw - 16.0, ty, &num(p.foraging, 2), ink);
                }
                None => {
                    c.label(bx, ty, "waiting", Font::UiSmall, t.text3);
                }
            }
            self.hits.push((r, Click::Seed(Some(s.seed))));
        }
        self.end_pane(c, list, from);

        // The frozen config, in a card on the right, when there is room.
        let rw = if w > 1240.0 { 286.0 } else { 0.0 };
        if rw > 0.0 {
            let x = w - PAD - rw;
            c.card(x, top, rw, body, RADIUS);
            let e = c.label(x + 16.0, top + 14.0, "Config", Font::UiBold, t.text);
            c.label(e + 8.0, top + 14.0, "frozen", Font::UiSmall, t.text3);
            let mut y = top + 44.0;
            let step = c.line_h(Font::MonoSmall) + 2.0;
            for line in run.yaml.lines() {
                if y + step > top + body - 10.0 {
                    break;
                }
                match line.split_once(':') {
                    Some((k, v)) => {
                        let e = c.label(x + 16.0, y, &format!("{k}:"), Font::MonoSmall, t.text3);
                        c.label(e, y, &c.fit(v, Font::MonoSmall, x + rw - 14.0 - e), Font::MonoSmall, t.text);
                    }
                    None => {
                        c.label(x + 16.0, y, line, Font::MonoSmall, t.text);
                    }
                }
                y += step;
            }
        }

        // Curves across generations.
        let px = PAD + lw + GAP;
        let pw = w - px - PAD - if rw > 0.0 { rw + GAP } else { 0.0 };
        // Only what this run measured is plotted, or the one plot that was
        // enlarged. Up to five plots stack in one column. More than that go
        // in two, where there is room for two.
        self.big = self.big.filter(|k| run.shown.contains(k));
        let shown = self.big.map_or(run.shown.clone(), |k| vec![k]);
        let cols = if shown.len() > 5 && pw >= 614.0 { 2 } else { 1 };
        let rows = shown.len().div_ceil(cols);
        let step = if info.eco { "epoch" } else { "generation" };
        let (marks, saved) = self.tree_seed().and_then(|sd| run.seeds.iter().find(|s| s.seed == sd)).map(|s| (s.replays.clone(), s.checkpoints.clone())).unwrap_or_default();
        // What the lines are, and what a click does, under the plots.
        let key = match (many, self.seed) {
            (true, None) => format!("The strong line is the median of {} seeds. The inner band holds the middle half of them and the outer one all of them.", run.seeds.len()),
            (true, Some(s)) => format!("The strong line is seed {s} and the thin one the median of {} seeds. The inner band holds the middle half of them and the outer one all of them.", run.seeds.len()),
            (false, None) if run.seeds.len() > 1 => "The strong line is the mean. Each thin line is one seed.".to_string(),
            (false, Some(s)) if run.seeds.len() > 1 => format!("The strong line is seed {s}. Each thin line is another seed."),
            _ => String::new(),
        };
        let of = self.tree_seed().unwrap_or(0);
        let click = "Click a curve to open the nearest in the instrument.";
        let mut hint = match (marks.is_empty(), saved.is_empty()) {
            (false, false) => format!("{key} On the axis the triangles are the replays of seed {of} and the dots its checkpoints. {click}"),
            (false, true) => format!("{key} The triangles on the axis are the replays of seed {of}. {click}"),
            (true, false) => format!("{key} The dots on the axis are the checkpoints of seed {of}. {click}"),
            (true, true) => format!("{key} This seed has no replay and no checkpoint yet."),
        };
        // Why the openness panel is missing, when it is.
        if let Some(note) = &run.openness_note {
            hint += &format!(" {note}.");
        }
        let mut said = wrap(c, hint.trim(), Font::UiSmall, pw - 32.0);
        said.truncate(4);
        let foot = 30.0 + said.len() as f32 * 17.0;
        let area = Rect { x: px, y: top, w: pw, h: (body - foot).max(80.0) };
        let each = ((area.h + 8.0) / rows as f32).floor().max(if rows > 1 { PLOT_H } else { 0.0 });
        let col_w = (pw - (cols - 1) as f32 * GAP) / cols as f32;
        let gens = run.generations.max(2);
        // One gutter for every plot, so that their axes line up.
        let gutter = shown.iter().filter_map(|&k| range_of(&run, k).map(|(a, b)| [a, b].map(|v| c.measure(&figure(v, b - a, whole(k, a, b)), Font::MonoSmall)))).flatten().fold(0.0, f32::max) + 8.0;
        let hover = self.hover_gen(run.generations).map(|g| {
            let g = g.min(gens - 1);
            // The crosshair glides to the generation under the mouse.
            (g, c.ease(id("cross", 0), g as f32 / (gens - 1) as f32, 0.07))
        });
        let look = Look { gutter, hover, seed: pointed, big: self.big.is_some(), step };
        self.plots.clear();
        let tall = rows as f32 * each - 8.0;
        let (y0, from) = self.begin_pane(c, Pane::Plots, area, tall, px + pw + 6.0);
        for (n, &k) in shown.iter().enumerate() {
            let r = Rect { x: px + (n / rows) as f32 * (col_w + GAP), y: y0 + (n % rows) as f32 * each, w: col_w, h: each - 8.0 };
            let curves = Rect { x: r.x + 16.0 + gutter, y: r.y + 30.0, w: r.w - 32.0 - gutter, h: r.h - 30.0 };
            self.hits.push((curves, Click::Plot));
            self.plot(c, r, &run, k, &look);
            self.plots.push(curves);
        }
        self.end_pane(c, area, from);
        self.plots.retain(|p| p.y < area.y + area.h);
        // A generation axis under each column, with the replays of the
        // chosen seed marked.
        let ay = top + tall.min(area.h) + 8.0;
        let every = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 250.0, 500.0].into_iter().find(|e| gens as f32 / e <= ((col_w - gutter) / 60.0).clamp(2.0, 12.0)).unwrap_or(1000.0);
        for col in 0..cols {
            let (x0, w0) = (px + col as f32 * (col_w + GAP) + 16.0 + gutter, col_w - 32.0 - gutter);
            let gx = |g: f32| x0 + w0 * g / (gens - 1) as f32;
            // What the axis counts stands at its end, in place of a number.
            let word = c.measure(step, Font::UiSmall);
            c.label(x0 + w0 - word, ay + 7.0, step, Font::UiSmall, t.text3);
            let mut g = 0.0;
            while g < gens as f32 {
                c.rect(gx(g), ay, 1.0, 5.0, t.border_strong);
                if gx(g) + 16.0 < x0 + w0 - word {
                    c.label_mid(gx(g), ay + 7.0, &format!("{g:.0}"), Font::MonoSmall, t.text3);
                }
                g += every;
            }
            // The last checkpoint holds the generation after the last one
            // lived, so it lies just past the end of the curves.
            for &m in &saved {
                c.disc(gx(m as f32).min(x0 + w0 + 10.0), ay - 3.0, 1.6, t.text2);
            }
            for &m in &marks {
                let x = gx(m as f32);
                c.tri((x - 4.0, ay - 6.0), (x + 4.0, ay - 6.0), (x, ay + 1.0), t.text2);
            }
        }
        for (i, line) in said.iter().enumerate() {
            c.label(px + 16.0, ay + 24.0 + i as f32 * 17.0, line, Font::UiSmall, t.text3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thousand generations measured every fifth, as in the h1 runs, on
    /// plots of the widths the app draws. No column of pixels loses its
    /// lowest or its highest value, wherever the measured points fall.
    #[test]
    fn thinning_keeps_every_peak() {
        let v: Vec<f64> = (0..1000).map(|g| if g % 5 == 0 { ((g * 7919) % 1009) as f64 / 1009.0 - 0.3 } else { f64::NAN }).collect();
        let measured: Vec<usize> = (0..1000).filter(|g| g % 5 == 0).collect();
        for width in [60, 187, 410, 1200] {
            let column = |g: usize| (g * width / 999) as i32;
            let kept = thin(&v, column);
            assert!(kept.windows(2).all(|w| w[0] < w[1]) && kept.iter().all(|g| measured.contains(g)));
            for part in measured.chunk_by(|&a, &b| column(a) == column(b)) {
                let best = |f: fn(f64, f64) -> f64, of: &mut dyn Iterator<Item = usize>| of.map(|g| v[g]).reduce(f).unwrap();
                let mut mine = kept.iter().copied().filter(|&g| column(g) == column(part[0])).collect::<Vec<_>>().into_iter();
                assert!(mine.len() <= 2);
                let (lo, hi) = (best(f64::min, &mut mine.clone()), best(f64::max, &mut mine));
                assert_eq!((lo, hi), (best(f64::min, &mut part.iter().copied()), best(f64::max, &mut part.iter().copied())));
            }
            // With room for every point, every point is drawn.
            assert!(width < 1000 || kept == measured);
        }
        assert!(thin(&[f64::NAN; 4], |g| g as i32).is_empty());
        assert_eq!(thin(&[f64::NAN, 2.0], |g| g as i32), [1]);
    }

    #[test]
    fn the_readout_names_the_generation_measured() {
        let v = [0.1, f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.2];
        assert_eq!((measured_near(&v, 1), measured_near(&v, 4), measured_near(&v, 9)), (Some(0), Some(5), Some(5)));
        assert_eq!(measured_near(&[f64::NAN], 0), None);
    }

    #[test]
    fn numbers_have_the_digits_they_need() {
        assert_eq!((figure(201.0, 50.0, true), figure(200.5, 50.0, true)), ("201".into(), "200.5".into()));
        assert_eq!((figure(-0.0123, 0.2, false), figure(21.456, 25.0, false), figure(-0.00001, 0.2, false)), ("-0.012".into(), "21.5".into(), "0.000".into()));
    }
}
