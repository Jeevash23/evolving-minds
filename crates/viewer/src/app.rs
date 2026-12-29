//! The instrument: what is on screen and what every key does. It knows
//! nothing about windows or GPUs. It turns a `Session` into a draw list and
//! turns keys, clicks and commands into calls on the session.

use crate::critter::{self, Look, Species};
use crate::draw::{alpha, mix, Canvas, Color, Font};
use crate::theme::Theme;
use em_engine::body::{ACT, INSIDE};
use em_engine::config::MICRO;
use em_engine::session::{Action, Against, Check, Session, TRACE_HEAD};

const SPEEDS: [f32; 10] = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0];

const COMMANDS: [(&str, &str); 20] = [
    ("goto", "<tick>  move to a tick"),
    ("speed", "<ticks per second>"),
    ("select", "<slot> | best | none  choose a creature, or: select predator <slot> | best"),
    ("unit", "<group> <index>  choose a unit of the selected brain"),
    ("knockout", "silence the chosen unit from this tick on"),
    ("restore", "undo the knockout of the chosen unit"),
    ("food", "[cue] [x y]  drop food (at the mouse if no position)"),
    ("mark", "bookmark this tick"),
    ("clear", "remove all interventions, back to the recorded run"),
    ("next", "live to the end, breed, start the next generation"),
    ("play", "start playing"),
    ("pause", "stop playing"),
    ("rays", "show or hide vision rays"),
    ("trail", "show or hide the trail"),
    ("lineage", "colour by lineage or by energy"),
    ("help", "list the keys"),
    ("view", "[world | follow | ride | 3d | 2d]  which camera, and flat or three-quarter"),
    ("zoom", "<times>  magnify the world view (1 is the whole world)"),
    ("panel", "<pixels>  scroll the panel beside the world down this far"),
    ("quit", "close the viewer"),
];

/// The few keys worth a place on screen. The rest are on the ? card.
const KEYS: &str = "Space play   ← → step   B select   K knock out   V view   ? all keys";

/// Every key of the instrument, for the ? card, by what it is about.
pub const HELP: [(&str, &[(&str, &str)]); 5] = [
    ("Time", &[("Space", "play or pause"), ("Left, Right", "one tick. Shift 10, Ctrl 100"), ("Home, End", "the first and the last tick"), ("[ and ]", "slower and faster"), ("m", "bookmark this tick"), (", and .", "the bookmark before and after"), ("PgUp, PgDn", "the kept generation before and after"), ("n", "live on into the next generation")]),
    ("Good bites on the timeline", &[("good bites", "share that paid, over a twentieth of a life"), ("good food", "share of the food there that pays"), ("chosen", "its own bites, good above, bad below")]),
    ("Creature and brain", &[("click, Tab", "choose a creature or a predator"), ("b", "the creature with most energy"), ("Up, Down", "choose a unit of its brain"), ("k", "knock the unit out, or restore it"), ("Esc", "let the unit go, then the creature")]),
    ("World", &[("f", "drop food at the mouse"), ("1 to 4", "which food to drop"), ("c", "take back every intervention")]),
    ("View", &[("v", "whole world, follow, or ride along"), ("3", "flat, or in three dimensions"), ("wheel, z", "zoom, and back to no zoom"), ("a d w s", "turn and tilt the 3D view"), ("r, t", "vision rays, trail"), ("l", "colour by lineage or by energy"), (":", "type a command")]),
];

/// How far a food item has grown back, from 0 to 1. An item that has only
/// just come back is still growing. One that was never eaten, which has
/// no time of regrowth, is whole from the first tick of the life.
fn grown(whole: bool, regrown_at: u32, tick: u32, frac: f32) -> f32 {
    if whole && regrown_at > 0 && regrown_at <= tick {
        ((tick - regrown_at) as f32 + frac).min(8.0) / 8.0
    } else {
        1.0
    }
}

/// One fact about a creature: what it is, its value and the colour of
/// that, and a dot before the value if it has a colour of its own.
struct Fact<'a> {
    label: &'a str,
    value: String,
    col: Color,
    dot: Option<Color>,
}

fn fact(label: &str, value: impl Into<String>, col: Color) -> Fact<'_> {
    Fact { label, value: value.into(), col, dot: None }
}

/// Set facts side by side, on as many lines as they need. Returns the y
/// under them.
fn facts(c: &mut Canvas, x: f32, y: f32, width: f32, all: &[Fact]) -> f32 {
    let (t, row) = (c.t, c.ch + 4.0);
    let (mut xx, mut y) = (x, y);
    for f in all {
        // A fact with no value is a word by itself.
        let before = if f.value.is_empty() { 0.0 } else { c.measure(f.label, Font::UiSmall) + 6.0 } + if f.dot.is_some() { 14.0 } else { 0.0 };
        let value = c.fit(&f.value, Font::Mono, width - before);
        let need = if f.value.is_empty() { c.measure(f.label, Font::UiSmall) } else { before + c.measure(&value, Font::Mono) };
        if xx > x && xx + need > x + width {
            (xx, y) = (x, y + row);
        }
        if f.value.is_empty() {
            c.label(xx, y, f.label, Font::UiSmall, f.col);
        } else {
            let mut e = c.label(xx, y, f.label, Font::UiSmall, t.text3) + 6.0;
            if let Some(dot) = f.dot {
                c.disc(e + 4.0, y + c.ch * 0.5, 4.0, dot);
                e += 14.0;
            }
            c.text(e, y, &value, f.col);
        }
        xx += need + 16.0;
    }
    y + row
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Key {
    Char(char),
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    Tab,
    Enter,
    Esc,
    Backspace,
    Delete,
    PageUp,
    PageDown,
    F(u8),
}

#[derive(Clone, Copy)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}
impl Rect {
    pub fn has(&self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
}

pub struct App {
    pub s: Session,
    pub playing: bool,
    speed: usize,
    acc: f32,
    unit: Option<(usize, usize)>,
    cue: u8,
    marks: Vec<u32>,
    rays: bool,
    trail: bool,
    by_lineage: bool,
    palette: Option<String>,
    msg: String,
    mouse: (f32, f32),
    scrubbing: bool,
    world_rect: Rect,
    time_rect: Rect,
    unit_hits: Vec<(Rect, usize, usize)>,
    pub quit: bool,
    /// The command "help" asked for the ? card, which the shell draws.
    pub want_help: bool,
    /// 0 whole world, 1 follow the selected creature, 2 ride along with it
    /// (its heading points up).
    view: usize,
    /// Magnification of each view.
    zoom: [f32; 3],
    /// Where the whole-world view is centred when zoomed in.
    center: (f32, f32),
    /// The camera as drawn, eased towards its target every frame:
    /// centre, zoom, and the world direction that points up on screen.
    cam: (f32, f32, f32, (f32, f32)),
    /// Poses one tick ago, so motion between ticks can be drawn smoothly.
    prev: Vec<[f32; 4]>,
    prev_tick: u32,
    /// The frame clock, for breathing and blinking. It runs while paused.
    time: f32,
    /// How lately each creature had a good bite and a bad one: 1 just now,
    /// fading to 0 over about a second of real time.
    fx: Vec<[f32; 2]>,
    /// The tilted, three-quarter view. `elev` is the camera's elevation
    /// above the ground as drawn, eased: a quarter turn is the flat view.
    pub three_d: bool,
    /// Save the 2D/3D choice between sessions.
    pub persist: bool,
    elev: f32,
    /// In the whole-world diorama: how far it is turned, and its tilt.
    orbit: f32,
    tilt: f32,
    /// A press on the world that may turn into a drag.
    press: Option<(f32, f32)>,
    dragged: bool,
    toggle_rect: Rect,
    /// How far the inspector is scrolled, and how tall its content is.
    insp_scroll: f32,
    insp_height: f32,
    insp_rect: Rect,
    /// The predator the inspector shows, by slot. A creature and a
    /// predator are never both chosen.
    pub hunter: Option<usize>,
}

/// Below this height the timeline leaves out the lane of energy.
const SHORT: f32 = 640.0;

/// The ticks that a share of good bites is taken over: a twentieth of the
/// life, and not so few that hardly a bite falls in them.
fn bite_window(life: u32) -> u32 {
    (life / 20).clamp(10, 100)
}

const FLAT: f32 = std::f32::consts::FRAC_PI_2;

const VIEWS: [&str; 3] = ["Whole world", "Following", "Riding along"];



impl App {
    pub fn new(mut s: Session) -> App {
        // Live the whole generation once. This fills the timeline and, for
        // a replay, checks every tick against the recorded hashes.
        s.seek(s.lifetime());
        s.rebuild(0);
        let (bw, bh) = (s.run.world.body.w, s.run.world.body.h);
        App {
            // Following shows about four sense ranges across, riding about three.
            three_d: false, persist: false, elev: FLAT, orbit: 0.0, tilt: 0.62, press: None, dragged: false, toggle_rect: Rect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 },
            insp_scroll: 0.0, insp_height: 0.0, insp_rect: Rect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 }, hunter: None,
            view: 0, zoom: [1.0, (bw / (s.run.world.body.range * 4.0)).max(1.5), (bw / (s.run.world.body.range * 3.0)).max(2.0)], center: (bw * 0.5, bh * 0.5), cam: (bw * 0.5, bh * 0.5, 1.0, (0.0, 1.0)), prev: Vec::new(), prev_tick: u32::MAX, time: 0.0, fx: Vec::new(),
            s, playing: false, speed: 4, acc: 0.0, unit: None, cue: 0, marks: Vec::new(), rays: true, trail: true, by_lineage: true,
            palette: None, msg: String::new(), mouse: (-1.0, -1.0), scrubbing: false,
            world_rect: Rect { x: 0.0, y: 0.0, w: 1.0, h: 1.0 }, time_rect: Rect { x: 0.0, y: 0.0, w: 1.0, h: 1.0 }, unit_hits: Vec::new(), quit: false, want_help: false,
        }
    }

    pub fn update(&mut self, dt: f32) {
        self.time += dt.min(0.1);
        let fade = (-dt.min(0.1) * 2.6).exp();
        self.fx.resize(self.s.run.n, [0.0; 2]);
        for f in &mut self.fx {
            f[0] *= fade;
            f[1] *= fade;
        }
        if !self.playing {
            return;
        }
        self.acc += SPEEDS[self.speed] * dt.min(0.1);
        while self.acc >= 1.0 {
            self.acc -= 1.0;
            let w = &self.s.run.world;
            self.prev.clear();
            self.prev.extend((0..w.n).map(|i| [w.x[i], w.y[i], w.hx[i], w.hy[i]]));
            self.prev_tick = w.tick;
            if !self.s.step() {
                self.playing = false;
                self.acc = 0.0;
                break;
            }
            let w = &self.s.run.world;
            for &i in &w.live {
                let i = i as usize;
                if w.taste[i] >= 1.0 {
                    self.fx[i][0] = 1.0;
                }
                if w.damage[i] >= 1.0 {
                    self.fx[i][1] = 1.0;
                }
            }
        }
    }

    fn seek(&mut self, t: i64) {
        let t = t.clamp(0, self.s.lifetime() as i64) as u32;
        if t != self.s.tick() {
            self.s.seek(t);
        }
    }

    fn unit_label(&self, group: usize, unit: usize) -> String {
        let l = self.s.run.brain.layout();
        if group == 0 {
            self.s.run.world.body.layout.label(unit)
        } else {
            format!("{}[{}]", l.groups[group].name, unit)
        }
    }

    fn select(&mut self, c: Option<usize>) {
        self.s.set_watch(c);
        self.hunter = None;
        if c.is_none() {
            self.unit = None;
        }
    }

    /// Choose a predator for the inspector, or none. A creature that was
    /// chosen is let go.
    fn select_hunter(&mut self, p: Option<usize>) {
        self.s.set_watch(None);
        self.unit = None;
        self.hunter = p;
        self.insp_scroll = 0.0;
    }

    /// The predator that has caught most, among those alive.
    fn best_hunter(&self) -> Option<usize> {
        let w = &self.s.run.world;
        (0..w.pred.len()).filter(|&p| w.pred_alive[p]).max_by_key(|&p| (w.pred_caught[p], w.pred_energy[p], std::cmp::Reverse(p)))
    }

    fn best(&self) -> usize {
        let w = &self.s.run.world;
        (0..w.n).max_by_key(|&i| (w.energy[i], std::cmp::Reverse(i))).unwrap_or(0)
    }

    fn cycle(&mut self, step: i64) {
        let n = self.s.run.n as i64;
        let start = self.s.watch.map_or(if step > 0 { -1 } else { 0 }, |c| c as i64);
        for k in 1..=n {
            let c = (start + step * k).rem_euclid(n) as usize;
            if self.s.run.world.alive(c) {
                self.select(Some(c));
                return;
            }
        }
    }

    fn move_unit(&mut self, step: i64) {
        let l = self.s.run.brain.layout();
        let units: Vec<(usize, usize)> = (0..l.groups.len() - 1).flat_map(|g| (0..l.groups[g].len).map(move |u| (g, u))).collect();
        let at = self.unit.and_then(|u| units.iter().position(|&x| x == u)).map_or(l.obs as i64, |i| i as i64 + step);
        self.unit = Some(units[at.rem_euclid(units.len() as i64) as usize]);
    }

    /// Run a command. Everything the keys do is also a command, so the
    /// viewer can be scripted with --do.
    pub fn command(&mut self, line: &str) -> Result<String, String> {
        let mut it = line.split_whitespace();
        let Some(name) = it.next() else { return Ok(String::new()) };
        let args: Vec<&str> = it.collect();
        let num = |i: usize, what: &str| -> Result<f32, String> { args.get(i).ok_or(format!("{name}: needs {what}"))?.parse::<f32>().map_err(|_| format!("{name}: '{}' is not a number", args[i])) };
        // A unique prefix is enough.
        let matches: Vec<&str> = COMMANDS.iter().map(|c| c.0).filter(|c| c.starts_with(name)).collect();
        let name = match matches.as_slice() {
            [one] => *one,
            _ if COMMANDS.iter().any(|c| c.0 == name) => name,
            [] => return Err(format!("no command '{name}'")),
            many => return Err(format!("'{name}' could be: {}", many.join(", "))),
        };
        match name {
            "goto" => {
                self.seek(num(0, "a tick")? as i64);
                Ok(format!("tick {}", self.s.tick()))
            }
            "speed" => {
                let v = num(0, "ticks per second")?;
                self.speed = (0..SPEEDS.len()).min_by(|&a, &b| (SPEEDS[a] - v).abs().total_cmp(&(SPEEDS[b] - v).abs())).unwrap();
                Ok(format!("{} ticks per second", SPEEDS[self.speed]))
            }
            "select" => match args.first().copied() {
                Some("predator") => {
                    let pred_n = self.s.run.world.pred.len();
                    if pred_n == 0 {
                        return Err("this world has no predators".into());
                    }
                    let p = match args.get(1).copied() {
                        Some("best") | None => self.best_hunter().ok_or("no predator is alive")?,
                        Some(text) => text.parse::<usize>().ok().filter(|&p| p < pred_n).ok_or(format!("predator slots go from 0 to {}", pred_n - 1))?,
                    };
                    self.select_hunter(Some(p));
                    Ok(format!("selected predator {p}"))
                }
                Some("best") | None => {
                    let b = self.best();
                    self.select(Some(b));
                    Ok(format!("selected slot {b}, the highest energy"))
                }
                Some("none") => {
                    self.select(None);
                    Ok("nothing selected".into())
                }
                Some(_) => {
                    let c = num(0, "a slot")? as usize;
                    if c >= self.s.run.n {
                        return Err(format!("slots go from 0 to {}", self.s.run.n - 1));
                    }
                    self.select(Some(c));
                    Ok(format!("selected slot {c}"))
                }
            },
            "unit" => {
                let (g, u) = (num(0, "a group number")? as usize, num(1, "a unit index")? as usize);
                let l = self.s.run.brain.layout();
                if g >= l.groups.len() - 1 || u >= l.groups[g].len {
                    return Err("no such unit".into());
                }
                self.unit = Some((g, u));
                Ok(format!("unit {}", self.unit_label(g, u)))
            }
            "knockout" | "restore" => {
                let c = self.s.watch.ok_or("select a creature first")?;
                let (g, u) = self.unit.ok_or("choose a unit first (click it, or use ↑ ↓)")?;
                let l = self.s.run.brain.layout();
                if name == "restore" && l.groups[g].gain.is_none() {
                    return Err("a cut sense cannot be restored. Use clear, or go back before the cut".into());
                }
                if l.groups[g].gain.is_none() && g != 0 {
                    return Err("this unit has no gain to switch off".into());
                }
                let (creature, group, unit) = (c as u32, g as u32, u as u32);
                self.s.intervene(if name == "knockout" { Action::Knockout { creature, group, unit } } else { Action::Restore { creature, group, unit } });
                Ok(format!("{name} {} of slot {c} at tick {} (logged)", self.unit_label(g, u), self.s.tick()))
            }
            "food" => {
                let cue = match args.first() {
                    Some(_) => num(0, "a cue number")? as u8,
                    None => self.cue,
                };
                let (x, y) = if args.len() >= 3 { (num(1, "x")?, num(2, "y")?) } else { self.mouse_world().ok_or("put the mouse over the world, or give x and y")? };
                self.s.intervene(Action::DropFood { x, y, cue });
                Ok(format!("dropped cue {cue} food at ({x:.1}, {y:.1}) at tick {} (logged)", self.s.tick()))
            }
            "mark" => {
                let t = self.s.tick();
                if !self.marks.contains(&t) {
                    self.marks.push(t);
                    self.marks.sort_unstable();
                }
                Ok(format!("marked tick {t}"))
            }
            "clear" => {
                self.s.clear_interventions();
                Ok("interventions removed".into())
            }
            "next" => {
                self.s.next_generation();
                self.marks.clear();
                let t = self.s.lifetime();
                self.s.seek(t);
                self.s.rebuild(0);
                Ok(format!("generation {}", self.s.run.gen))
            }
            "play" | "pause" => {
                self.playing = name == "play";
                Ok(String::new())
            }
            "rays" => {
                self.rays = !self.rays;
                Ok(String::new())
            }
            "trail" => {
                self.trail = !self.trail;
                Ok(String::new())
            }
            "panel" => {
                self.insp_scroll = args.first().and_then(|a| a.parse::<f32>().ok()).ok_or("panel wants a number of pixels")?.max(0.0);
                Ok(String::new())
            }
            "view" => {
                if let Some(mode @ ("3d" | "2d")) = args.first().copied() {
                    self.set_3d(mode == "3d");
                    return Ok(format!("{} view", if self.three_d { "three-quarter (3D)" } else { "flat (2D)" }));
                }
                self.view = match args.first().copied() {
                    Some("world") => 0,
                    Some("follow") => 1,
                    Some("ride") => 2,
                    None => (self.view + 1) % 3,
                    Some(other) => return Err(format!("no view '{other}' (world, follow, ride, 3d, 2d)")),
                };
                if self.view > 0 && self.s.watch.is_none() {
                    let b = self.best();
                    self.select(Some(b));
                }
                Ok(format!("view: {}", VIEWS[self.view].to_lowercase()))
            }
            "zoom" => {
                let z = num(0, "a magnification")?.clamp(1.0, 12.0);
                self.zoom[self.view] = z;
                if self.view == 0 && z <= 1.0 {
                    let b = &self.s.run.world.body;
                    self.center = (b.w * 0.5, b.h * 0.5);
                }
                Ok(format!("zoom {z:.1}"))
            }
            "lineage" => {
                self.by_lineage = !self.by_lineage;
                Ok(if self.by_lineage { "colour shows lineage" } else { "colour shows energy" }.into())
            }
            "help" => {
                self.want_help = true;
                Ok(String::new())
            }
            "quit" => {
                self.quit = true;
                Ok(String::new())
            }
            _ => unreachable!(),
        }
    }

    fn run(&mut self, line: &str) {
        self.msg = match self.command(line) {
            Ok(m) => m,
            Err(e) => format!("! {e}"),
        };
    }

    /// Whether a command is being typed.
    pub fn typing(&self) -> bool {
        self.palette.is_some()
    }

    pub fn key(&mut self, key: Key, shift: bool, ctrl: bool) {
        if let Some(text) = &mut self.palette {
            match key {
                Key::Char(c) => text.push(c),
                Key::Backspace => {
                    text.pop();
                }
                Key::Esc => self.palette = None,
                Key::Enter => {
                    let line = self.palette.take().unwrap();
                    self.run(&line);
                }
                _ => {}
            }
            return;
        }
        let jump = if ctrl { 100 } else if shift { 10 } else { 1 };
        let t = self.s.tick() as i64;
        match key {
            Key::Char(' ') => self.playing = !self.playing,
            Key::Left => self.seek(t - jump),
            Key::Right => self.seek(t + jump),
            Key::Home => self.seek(0),
            Key::End => self.seek(i64::MAX),
            Key::Up => self.move_unit(-1),
            Key::Down => self.move_unit(1),
            Key::Tab => self.cycle(if shift { -1 } else { 1 }),
            Key::Esc => {
                if self.unit.take().is_none() {
                    self.select(None);
                }
            }
            Key::Char('[') => self.speed = self.speed.saturating_sub(1),
            Key::Char(']') => self.speed = (self.speed + 1).min(SPEEDS.len() - 1),
            Key::Char(':') | Key::Char('/') => self.palette = Some(String::new()),
            Key::Char(',') => {
                if let Some(&m) = self.marks.iter().rev().find(|&&m| (m as i64) < t) {
                    self.seek(m as i64);
                }
            }
            Key::Char('.') => {
                if let Some(&m) = self.marks.iter().find(|&&m| (m as i64) > t) {
                    self.seek(m as i64);
                }
            }
            Key::Char('3') => {
                let on = !self.three_d;
                self.run(if on { "view 3d" } else { "view 2d" });
            }
            Key::Char('a') if self.three_d => self.orbit -= 0.3,
            Key::Char('d') if self.three_d => self.orbit += 0.3,
            Key::Char('w') if self.three_d => self.tilt = (self.tilt + 0.1).min(1.3),
            Key::Char('s') if self.three_d => self.tilt = (self.tilt - 0.1).max(0.22),
            Key::Char(c @ '1'..='4') => {
                self.cue = (c as u8 - b'1').min(self.s.run.world.body.types as u8 - 1);
                self.msg = format!("food cue {}", self.cue);
            }
            Key::Char('k') => {
                let silenced = self.s.watch.zip(self.unit).is_some_and(|(c, (g, u))| self.gain(c, g, u) == Some(0.0));
                self.run(if silenced { "restore" } else { "knockout" });
            }
            Key::Char(c) => {
                let cmd = match c {
                    'b' => "select best",
                    'f' => "food",
                    'm' => "mark",
                    'n' => "next",
                    'c' => "clear",
                    'r' => "rays",
                    't' => "trail",
                    'l' => "lineage",
                    'v' => "view",
                    'z' => "zoom 1",
                    '?' => "help",
                    'q' => "quit",
                    _ => return,
                };
                self.run(cmd);
            }
            _ => {}
        }
    }

    fn gain(&self, c: usize, g: usize, u: usize) -> Option<f32> {
        let l = self.s.run.brain.layout();
        l.groups[g].gain.map(|o| self.s.run.states[c * l.state_len + o + u])
    }

    /// Pixels per world unit in the world view right now.
    pub fn set_3d(&mut self, on: bool) {
        self.three_d = on;
        if self.persist {
            crate::theme::save_flag("view3d", on);
        }
    }

    /// Is the world drawn tilted right now (including while it eases)?
    fn tilted(&self) -> bool {
        self.elev < FLAT - 0.02
    }

    /// A world position in the camera's ground frame: to the right, away.
    fn ground(&self, x: f32, y: f32) -> (f32, f32) {
        let b = &self.s.run.world.body;
        // The whole-world diorama is one slab and does not wrap.
        let (dx, dy) = if self.view == 0 && self.tilted() { (x - self.cam.0, y - self.cam.1) } else { b.offset(self.cam.0, self.cam.1, x, y) };
        let up = self.cam.3;
        (dx * up.1 - dy * up.0, dx * up.0 + dy * up.1)
    }

    /// Where the camera's focus sits on screen, and its distance from the
    /// focus in world units.
    fn lens(&self) -> (f32, f32, f32) {
        let r = self.world_rect;
        let lean = ((FLAT - self.elev) / 1.0).clamp(0.0, 1.0);
        // The whole-world diorama stands further back, so the island fits.
        let back = if self.view == 0 { 1.0 + 0.9 * lean } else { 1.0 };
        (r.x + r.w * 0.5, r.y + r.h * (0.5 + if self.view == 0 { 0.06 } else { 0.17 } * lean), 0.95 * back * r.w / self.world_scale())
    }

    /// Pixels per world unit at one unit of depth. Standing back in the
    /// whole-world diorama also makes everything a little smaller.
    fn focal(&self) -> f32 {
        let lean = ((FLAT - self.elev) / 1.0).clamp(0.0, 1.0);
        0.95 * self.world_rect.w * if self.view == 0 { 1.0 + 0.35 * lean } else { 1.0 }
    }

    /// A point of the camera's ground frame, `z` above the ground, to the
    /// screen: its position, pixels per world unit there, and its depth.
    /// A flat camera (elevation a quarter turn) gives the 2D view exactly.
    fn project(&self, v: (f32, f32), z: f32) -> Option<((f32, f32), f32, f32)> {
        let (cx, cy, l) = self.lens();
        let (se, ce) = self.elev.sin_cos();
        let (ry, rz) = (v.1 + l * ce, z - l * se);
        let depth = ry * ce - rz * se;
        if depth < 0.12 * l {
            return None;
        }
        let s = self.focal() / depth;
        Some(((cx + v.0 * s, cy - (ry * se + rz * ce) * s), s, depth))
    }

    /// The point of the ground under a screen position, in the camera's
    /// ground frame. None above the horizon.
    fn unproject(&self, sx: f32, sy: f32) -> Option<(f32, f32)> {
        let (cx, cy, l) = self.lens();
        let f = self.focal();
        let (a, b) = ((sx - cx) / f, (cy - sy) / f);
        let (se, ce) = self.elev.sin_cos();
        // The ray through that pixel: right * a + up * b + forward.
        let (dy, dz) = (b * se + ce, b * ce - se);
        if dz > -1e-3 {
            return None;
        }
        let t = l * se / -dz;
        Some((a * t, -l * ce + dy * t))
    }

    fn world_scale(&self) -> f32 {
        self.world_rect.w / self.s.run.world.body.w * self.cam.2
    }

    /// World position to screen position, through the camera.
    fn to_screen(&self, x: f32, y: f32) -> (f32, f32) {
        let r = self.world_rect;
        let (dx, dy) = self.s.run.world.body.offset(self.cam.0, self.cam.1, x, y);
        let up = self.cam.3;
        let k = self.world_scale();
        (r.x + r.w * 0.5 + (dx * up.1 - dy * up.0) * k, r.y + r.h * 0.5 - (dx * up.0 + dy * up.1) * k)
    }

    fn mouse_world(&self) -> Option<(f32, f32)> {
        let r = self.world_rect;
        let b = &self.s.run.world.body;
        if !r.has(self.mouse.0, self.mouse.1) {
            return None;
        }
        let k = self.world_scale();
        let (vx, vy) = if self.tilted() { self.unproject(self.mouse.0, self.mouse.1)? } else { ((self.mouse.0 - r.x - r.w * 0.5) / k, -(self.mouse.1 - r.y - r.h * 0.5) / k) };
        let up = self.cam.3;
        Some(((self.cam.0 + vx * up.1 + vy * up.0).rem_euclid(b.w), (self.cam.1 - vx * up.0 + vy * up.1).rem_euclid(b.h)))
    }

    /// Mouse wheel over the world: zoom. In the whole-world view the point
    /// under the mouse stays where it is.
    pub fn wheel(&mut self, dy: f32) {
        if self.insp_rect.has(self.mouse.0, self.mouse.1) {
            let most = (self.insp_height - self.insp_rect.h).max(0.0);
            self.insp_scroll = (self.insp_scroll - dy.signum() * 48.0).clamp(0.0, most);
            return;
        }
        if self.tilted() {
            if self.world_rect.has(self.mouse.0, self.mouse.1) {
                self.zoom[self.view] = (self.zoom[self.view] * 1.18f32.powf(dy.signum())).clamp(1.0, 12.0);
            }
            return;
        }
        let Some((wx, wy)) = self.mouse_world() else { return };
        let v = self.view;
        let z = (self.zoom[v] * 1.18f32.powf(dy.signum())).clamp(1.0, 12.0);
        self.zoom[v] = z;
        if v == 0 {
            let b = &self.s.run.world.body;
            if z <= 1.0 {
                self.center = (b.w * 0.5, b.h * 0.5);
            } else {
                let r = self.world_rect;
                let k = r.w / b.w * z;
                self.center = ((wx - (self.mouse.0 - r.x - r.w * 0.5) / k).rem_euclid(b.w), (wy + (self.mouse.1 - r.y - r.h * 0.5) / k).rem_euclid(b.h));
                self.cam.0 = self.center.0;
                self.cam.1 = self.center.1;
                self.cam.2 = z;
            }
        }
    }

    /// Pose of a creature for drawing: between the last tick and this one
    /// while playing, so motion is smooth at any speed.
    fn pose(&self, i: usize) -> (f32, f32, f32, f32) {
        let w = &self.s.run.world;
        let now = (w.x[i], w.y[i], w.hx[i], w.hy[i]);
        if !self.playing || w.tick != self.prev_tick.wrapping_add(1) || i >= self.prev.len() {
            return now;
        }
        let (p, f) = (self.prev[i], self.acc.clamp(0.0, 1.0));
        let (dx, dy) = w.body.offset(p[0], p[1], now.0, now.1);
        let (hx, hy) = (p[2] + (now.2 - p[2]) * f, p[3] + (now.3 - p[3]) * f);
        let n = (hx * hx + hy * hy).sqrt().max(1e-6);
        ((p[0] + dx * f).rem_euclid(w.body.w), (p[1] + dy * f).rem_euclid(w.body.h), hx / n, hy / n)
    }

    /// Move the camera towards where the current view wants it.
    fn aim(&mut self, dt: f32) {
        let b = self.s.run.world.body.clone();
        let followed = if self.view > 0 { self.s.watch } else { None };
        let three = self.three_d;
        let (tx, ty, up) = match followed {
            Some(i) => {
                let (x, y, hx, hy) = self.pose(i);
                // In 3D the camera sits behind the creature. Riding along,
                // it looks at a point ahead, over the creature's shoulder.
                let ahead = if three && self.view == 2 { b.range * 0.3 } else { 0.0 };
                (x + hx * ahead, y + hy * ahead, if self.view == 2 || three { (hx, hy) } else { (0.0, 1.0) })
            }
            None if three && self.view == 0 => (self.center.0, self.center.1, (self.orbit.sin(), self.orbit.cos())),
            None => (self.center.0, self.center.1, (0.0, 1.0)),
        };
        let want = if !three { FLAT } else { [self.tilt, 0.5, 0.3][self.view] };
        // A screenshot has no time: jump straight there.
        let a = if dt <= 0.0 { 1.0 } else { 1.0 - (-dt * 9.0).exp() };
        let (dx, dy) = b.offset(self.cam.0, self.cam.1, tx, ty);
        self.cam.0 = (self.cam.0 + dx * a).rem_euclid(b.w);
        self.cam.1 = (self.cam.1 + dy * a).rem_euclid(b.h);
        self.cam.2 += (self.zoom[self.view] - self.cam.2) * a;
        self.elev += (want - self.elev) * a;
        let (ux, uy) = (self.cam.3 .0 + (up.0 - self.cam.3 .0) * a, self.cam.3 .1 + (up.1 - self.cam.3 .1) * a);
        let n = (ux * ux + uy * uy).sqrt();
        self.cam.3 = if n < 1e-3 { up } else { (ux / n, uy / n) };
    }

    fn scrub(&mut self) {
        let r = self.time_rect;
        let f = ((self.mouse.0 - r.x) / r.w).clamp(0.0, 1.0);
        self.seek((f * self.s.lifetime() as f32).round() as i64);
    }

    pub fn mouse_move(&mut self, x: f32, y: f32) {
        if let Some((px, py)) = self.press {
            // Dragging the diorama turns and tilts it.
            if (x - px).abs() + (y - py).abs() > 5.0 {
                self.dragged = true;
            }
            if self.dragged && self.view == 0 {
                self.orbit += (x - self.mouse.0) * 0.008;
                self.tilt = (self.tilt + (y - self.mouse.1) * 0.005).clamp(0.22, 1.3);
            }
        }
        self.mouse = (x, y);
        if self.scrubbing {
            self.scrub();
        }
    }

    pub fn mouse_up(&mut self) {
        if self.press.take().is_some() && !self.dragged {
            self.pick();
        }
        self.dragged = false;
        self.scrubbing = false;
    }

    pub fn mouse_down(&mut self, x: f32, y: f32) {
        self.mouse = (x, y);
        if let Some(&(_, g, u)) = self.unit_hits.iter().find(|h| h.0.has(x, y) && self.insp_rect.has(x, y)) {
            self.unit = Some((g, u));
        } else if self.time_rect.has(x, y) {
            self.scrubbing = true;
            self.playing = false;
            self.scrub();
        } else if self.toggle_rect.has(x, y) {
            let on = !self.three_d;
            self.run(if on { "view 3d" } else { "view 2d" });
        } else if self.tilted() && self.world_rect.has(x, y) {
            // A click selects, a drag turns the view: wait for the release.
            self.press = Some((x, y));
            self.dragged = false;
        } else if let Some((wx, wy)) = self.mouse_world() {
            let w = &self.s.run.world;
            let reach = 14.0 / self.world_scale();
            let near = (0..w.n)
                .map(|i| {
                    let (dx, dy) = w.body.offset(wx, wy, w.x[i], w.y[i]);
                    (dx * dx + dy * dy + if w.alive(i) { 0.0 } else { 0.3 }, i)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .filter(|n| n.0 < reach * reach);
            // A predator under the mouse, by the rule of `pick`: it is
            // chosen over a creature that is dead, over one that is
            // farther from the mouse, and whenever the mouse is well
            // inside its body. A predator is drawn larger than a creature.
            let grasp = 1.2 * reach;
            let hunter = (0..w.pred.len())
                .filter(|&p| w.pred_alive[p])
                .map(|p| {
                    let (dx, dy) = w.body.offset(wx, wy, w.pred[p][0], w.pred[p][1]);
                    (dx * dx + dy * dy, p)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .filter(|h| h.0 < grasp * grasp);
            match (near, hunter) {
                (Some(n), Some(h)) if !w.alive(n.1) || h.0 < (0.5 * grasp).powi(2) || h.0 < n.0 => self.select_hunter(Some(h.1)),
                (None, Some(h)) => self.select_hunter(Some(h.1)),
                _ => self.select(near.map(|n| n.1)),
            }
        }
    }

    /// Select the creature drawn nearest the mouse in the tilted view.
    fn pick(&mut self) {
        let w = &self.s.run.world;
        let (mx, my) = self.mouse;
        let near = (0..w.n)
            .filter_map(|i| {
                let (p, s, _) = self.project(self.ground(w.x[i], w.y[i]), 0.35)?;
                let d2 = (p.0 - mx).powi(2) + (p.1 - my).powi(2);
                (d2 < (0.7 * s).max(14.0).powi(2)).then_some((d2 + if w.alive(i) { 0.0 } else { 400.0 }, i))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        // A predator under the mouse. (distance squared, slot, whether the
        // mouse is well inside its body.)
        let hunter = (0..w.pred.len())
            .filter(|&p| w.pred_alive[p])
            .filter_map(|p| {
                let (at, s, _) = self.project(self.ground(w.pred[p][0], w.pred[p][1]), 0.35)?;
                let d2 = (at.0 - mx).powi(2) + (at.1 - my).powi(2);
                let reach = (1.1 * s).max(16.0);
                (d2 < reach.powi(2)).then_some((d2, p, d2 < (0.5 * reach).powi(2)))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        // A predator rests on the creature it caught, and a creature it is
        // about to catch is beside it. So the predator is chosen over a
        // creature that is dead, over one that is farther from the mouse,
        // and whenever the mouse is well inside the predator's body.
        match (near, hunter) {
            (Some(n), Some(h)) if !w.alive(n.1) || h.2 || h.0 < n.0 => self.select_hunter(Some(h.1)),
            (None, Some(h)) => self.select_hunter(Some(h.1)),
            _ => self.select(near.map(|n| n.1)),
        }
    }

    // ---- drawing ----

    /// Draw the instrument into a `w` x `h` area. The caller clears the
    /// canvas and sets its offset.
    pub fn draw(&mut self, c: &mut Canvas, w: f32, h: f32) {
        self.unit_hits.clear();
        let (bar, foot, time_h) = (40.0, 30.0, if h < SHORT { 112.0 } else { 138.0 });
        let side = (h - bar - foot - time_h).min(w * 0.56).max(100.0);
        self.world_rect = Rect { x: 0.0, y: bar, w: side, h: side };
        let t = c.t;
        c.rect(0.0, 0.0, w, h, t.bg);
        self.aim(c.dt);
        // The inhabitants breathe and blink even while time stands still.
        {
            c.moving = true;
        }
        self.draw_world(c);
        // Anything that spilled past the square world is covered again.
        c.rect(0.0, bar + side, side, (h - foot - time_h - bar - side).max(0.0), t.bg);
        // The inspector scrolls when a brain is too big for it.
        let ir = Rect { x: side + 1.0, y: bar, w: w - side - 1.0, h: h - bar - foot - time_h };
        self.insp_rect = ir;
        if self.hunter.is_some_and(|p| p >= self.s.run.world.pred.len()) {
            self.hunter = None;
        }
        if self.s.watch.is_none() && self.hunter.is_none() {
            self.insp_scroll = 0.0;
            self.insp_height = 0.0;
            self.draw_inspector(c, ir);
        } else {
            // The height is known once the panel has been drawn.
            if self.insp_height > 0.0 {
                self.insp_scroll = self.insp_scroll.clamp(0.0, (self.insp_height - ir.h).max(0.0));
            }
            let at = c.ease(crate::draw::id("inspscroll", 0), self.insp_scroll, 0.12);
            c.clip(ir.x, ir.y, ir.w, ir.h);
            self.draw_inspector(c, Rect { y: ir.y - at, h: 100_000.0, ..ir });
            if self.insp_height > ir.h + 1.0 {
                let size = (ir.h * ir.h / self.insp_height).max(28.0);
                let top = ir.y + (ir.h - size) * at / (self.insp_height - ir.h);
                c.round(ir.x + ir.w - 7.0, ir.y + 2.0, 4.0, ir.h - 4.0, 2.0, alpha(t.text3, 0.14));
                c.round(ir.x + ir.w - 7.0, top, 4.0, size, 2.0, alpha(t.text3, 0.7));
            }
            c.unclip();
        }
        self.draw_status(c, w, bar);
        self.draw_timeline(c, Rect { x: 0.0, y: h - foot - time_h, w, h: time_h });
        self.draw_footer(c, Rect { x: 0.0, y: h - foot, w, h: foot });
    }

    fn draw_status(&self, c: &mut Canvas, w: f32, bar: f32) {
        let t = c.t;
        let s = &self.s;
        let world = &s.run.world;
        c.rect(0.0, 0.0, w, bar, t.surface);
        c.rect(0.0, bar - 1.0, w, 1.0, t.border);
        let y = (bar - c.ch) * 0.5;
        // The verdict on what is being shown, as a badge on the right.
        let (text, col) = match s.check() {
            Check::Verified => ("Replay verified".to_string(), t.success),
            Check::Diverged(at) => (format!("Diverged at tick {at}"), t.danger),
            Check::Branch(at) if s.is_relived() => (format!("Relived, branch from tick {at}"), t.mark),
            Check::Branch(at) => (format!("Branch from tick {at}"), t.mark),
            Check::Relived(how) => {
                let (said, col) = match how {
                    Against::Same => ("matches the log", t.success),
                    Against::Differs => ("differs from the log", t.danger),
                    Against::NotLogged => ("not in the log", t.text2),
                    Against::NoLog => ("the log cannot be read", t.warning),
                    Against::OtherBackend => ("not checked", t.warning),
                    Against::NotYet => ("not checked yet", t.text2),
                };
                (format!("Relived, {said}"), col)
            }
            Check::None => ("Live".to_string(), t.accent),
        };
        let text = text.to_uppercase();
        let bw = c.measure(&text, Font::MonoSmall) + 26.0;
        let bx = w - 14.0 - bw;
        c.disc(bx + 8.0, y + c.ch * 0.5, 3.0, col);
        c.label(bx + 17.0, y + (c.ch - c.line_h(Font::MonoSmall)) * 0.5, &text, Font::MonoSmall, col);

        let mut x = c.label(16.0, y, &s.run.cfg.name, Font::UiBold, t.text) + 18.0;
        let limit = bx - 12.0;
        let mut field = |c: &mut Canvas, label: &str, value: &str, col: Color| {
            let need = c.measure(label, Font::UiSmall) + 6.0 + c.measure(value, Font::Mono);
            if x + need > limit {
                x = f32::MAX;
                return;
            }
            x = c.label(x, y, label, Font::UiSmall, t.text3) + 6.0;
            x = c.text(x, y, value, col) + 18.0;
        };
        field(c, "brain", s.run.brain.layout().name, t.text);
        field(c, "seed", &s.run.seed.to_string(), t.text);
        field(c, if s.run.eco.is_some() { "epoch" } else { "gen" }, &s.run.gen.to_string(), t.text);
        field(c, "tick", &format!("{:>5}/{}", s.tick(), s.lifetime()), t.mark);
        field(c, "alive", &format!("{:>4}/{}", world.live.len(), world.n), t.text);
        if let Some(eco) = &s.run.eco {
            // No generations here: creatures are born and die as time runs.
            field(c, "born", &eco.births.to_string(), t.success);
            field(c, "died", &eco.deaths.to_string(), t.text2);
        }
        if !world.pred.is_empty() {
            field(c, "caught", &world.caught.to_string(), t.text);
        }
        if world.pred_living {
            field(c, "predators", &world.pred_alive_count().to_string(), t.text);
        }
        field(c, if self.playing { "playing" } else { "paused" }, &format!("{}/s", SPEEDS[self.speed]), if self.playing { t.success } else { t.text2 });
        // Last, because it is the first that can go when there is no room.
        field(c, "config", &s.run.hash.short(), t.text2);
        if world.has_diet() && !world.diet_in_world() {
            // With a diet the world has no good cue. Each creature has its own.
            if x + 190.0 < limit {
                c.label(x, y, "each creature pays by its own diet", Font::UiSmall, t.text3);
            }
        } else if world.regions > 1 {
            // The cue that pays in each region, in the order they lie.
            if x + 190.0 < limit {
                x = c.label(x, y, "good cue by region", Font::UiSmall, t.text3) + 8.0;
                for reg in 0..world.regions {
                    c.disc(x + 4.0, y + c.ch * 0.5, 4.0, t.cue[world.good_in(world.good_now(), reg) as usize % 4]);
                    x += 13.0;
                }
            }
        } else if x + 190.0 < limit {
            x = c.label(x, y, "good cue", Font::UiSmall, t.text3) + 8.0;
            for (label, cue) in [("early", world.good_early), ("late", world.good_late)] {
                c.disc(x + 4.0, y + c.ch * 0.5, 4.0, t.cue[cue as usize % 4]);
                let now = (label == "early") == (world.tick < world.early_ticks);
                x = c.label(x + 13.0, y, label, Font::UiSmall, if now { t.text } else { t.text3 }) + 10.0;
            }
        }
    }

    /// How creature `i` looks right now, at `size` pixels, heading `dir` on
    /// screen. Everything in it comes from the simulation.
    fn look(&self, t: &Theme, i: usize, size: f32, dir: (f32, f32)) -> Look {
        let world = &self.s.run.world;
        let b = &world.body;
        let obs = &world.obs[i * b.layout.len..(i + 1) * b.layout.len];
        let act = &world.act[i * ACT..(i + 1) * ACT];
        // What it is looking at: a predator if one is in view, otherwise
        // the nearest food.
        let rays = b.rays;
        let hunters = b.layout.predators.map(|o| &obs[o..o + rays]);
        let fear = hunters.map_or(0.0, |h| h.iter().fold(0.0f32, |m, &v| m.max(v)));
        let mut seen: Option<(f32, usize)> = None;
        for ray in 0..rays {
            let v = match hunters {
                Some(h) if fear > 0.0 => h[ray],
                _ => (0..b.types).map(|k| obs[ray * b.types + k]).fold(0.0, f32::max),
            };
            if v > 0.0 && seen.map_or(true, |s| v > s.0) {
                seen = Some((v, ray));
            }
        }
        let gaze = seen.map_or((0.0, 0.0), |(_, ray)| {
            // The ray's direction in the creature's own frame, then on screen.
            let (gc, gs) = (b.ray_c[ray], b.ray_s[ray]);
            (dir.0 * gc + dir.1 * gs, dir.1 * gc - dir.0 * gs)
        });
        let fx = self.fx.get(i).copied().unwrap_or([0.0; 2]);
        let start = (self.s.run.cfg.energy.start * MICRO) as f32;
        let thrust = act[1].clamp(0.0, 1.0);
        let beat = world.tick as f32 + if self.playing { self.acc } else { 0.0 };
        let e_ref = 2.0 * start;
        Look {
            species: Species::of(self.s.run.brain.layout().name),
            col: if self.by_lineage { t.lineage(self.s.run.roots[i]) } else { mix(t.neg, t.pos, world.energy[i] as f32 / e_ref) },
            size,
            dir,
            gaze,
            thrust,
            turn: act[0].clamp(-1.0, 1.0),
            energy: (world.energy[i] as f32 / start).clamp(0.0, 1.0),
            joy: fx[0].max(world.taste[i]).clamp(0.0, 1.0),
            pain: fx[1].max(world.damage[i]).clamp(0.0, 1.0),
            fear: (fear * 1.6).clamp(0.0, 1.0),
            phase: beat * (0.5 + 0.7 * thrust) + i as f32 * 1.7,
            time: self.time,
            seed: i as u32,
            back: t.well,
            shadow: t.shadow,
            good: t.success,
            bad: t.danger,
        }
    }

    fn draw_world(&mut self, c: &mut Canvas) {
        if self.tilted() {
            return self.draw_diorama(c);
        }
        let t = c.t;
        let r = self.world_rect;
        let world = &self.s.run.world;
        let b = &world.body;
        let k = self.world_scale();
        let up = self.cam.3;
        let seen = |p: (f32, f32), m: f32| p.0 > r.x - m && p.0 < r.x + r.w + m && p.1 > r.y - m && p.1 < r.y + r.h + m;
        // Screen direction of a world direction.
        let turn = |dx: f32, dy: f32| (dx * up.1 - dy * up.0, -(dx * up.0 + dy * up.1));
        c.rect(r.x, r.y, r.w, r.h, t.well);
        // Food regions: each strip of the ground takes the colour of the
        // cue that is good food there, with a line where two strips meet.
        if world.regions > 1 {
            let good = world.good_now();
            let strip = b.w / world.regions as f32;
            for reg in 0..world.regions {
                let (x0, x1) = (reg as f32 * strip, (reg + 1) as f32 * strip);
                let (a, bb, cc, d) = (self.to_screen(x0, 0.0), self.to_screen(x1, 0.0), self.to_screen(x1, b.h), self.to_screen(x0, b.h));
                let tint = alpha(t.cue[world.good_in(good, reg) as usize % 4], 0.10);
                c.tri(a, bb, cc, tint);
                c.tri(a, cc, d, tint);
                c.line(a, d, 1.0, alpha(t.text3, 0.45));
            }
        }
        // The ground: a few soft pools and a scatter of specks, fixed in the
        // world, so there is a sense of place and of moving through it.
        let zoom = self.cam.2.sqrt();
        for n in 0..7u32 {
            let p = self.to_screen(critter::hash(n * 3 + 901) * b.w, critter::hash(n * 3 + 902) * b.h);
            let rad = (2.5 + 4.0 * critter::hash(n * 3 + 903)) * k;
            if seen(p, rad * 1.6) {
                c.shadow(p.0 - rad, p.1 - rad * 0.7, rad * 2.0, rad * 1.4, rad * 0.7, rad * 0.6, alpha(t.text3, 0.025));
            }
        }
        for n in 0..120u32 {
            let p = self.to_screen(critter::hash(n * 2 + 11) * b.w, critter::hash(n * 2 + 12) * b.h);
            if seen(p, 0.0) {
                let size = (0.6 + 1.1 * critter::hash(n + 500)) * zoom;
                c.disc(p.0, p.1, size, alpha(t.text3, 0.10 + 0.14 * critter::hash(n + 700)));
            }
        }
        // A dot every 8 world units, for scale. Dots survive a turning camera.
        let mut gy = 0.0;
        while gy < b.h {
            let mut gx = 0.0;
            while gx < b.w {
                let p = self.to_screen(gx, gy);
                if seen(p, 0.0) {
                    c.ring(p.0, p.1, 2.2, 1.0, alpha(t.text3, 0.4));
                }
                gx += 8.0;
            }
            gy += 8.0;
        }
        let frac = if self.playing { self.acc } else { 0.0 };
        let bites = self.s.run.cfg.world.food_bites.max(1);
        for j in 0..world.fx.len() {
            if world.famount[j] == 0 {
                continue;
            }
            let p = self.to_screen(world.fx[j], world.fy[j]);
            let size = (b.food_r * k).max(1.6);
            if !seen(p, size * 2.5) {
                continue;
            }
            let grow = grown(world.famount[j] == bites, world.fregrow[j], world.tick, frac);
            // In a world with regions, food that pays where it lies has a
            // ring. Its cue then matches the colour of the ground under it.
            if world.regions > 1 && world.ftype[j] == world.good_in(world.good_now(), world.region_of(world.fx[j])) {
                c.ring(p.0, p.1, size * 1.9 * grow, (size * 0.22).max(1.0), alpha(t.cue[world.ftype[j] as usize % 4], 0.55));
            }
            critter::food(c, p, size, world.ftype[j] as usize, world.famount[j], bites, grow, t.cue[world.ftype[j] as usize % 4]);
        }
        let size = (0.95 * k).clamp(5.5, 96.0);
        let beat = world.tick as f32 + frac;
        let sel = self.s.watch;
        for i in (0..world.n).filter(|&i| Some(i) != sel).chain(sel) {
            let (x, y, hx, hy) = self.pose(i);
            let p = self.to_screen(x, y);
            if !seen(p, size * 2.0) {
                continue;
            }
            if !world.alive(i) {
                // For a moment after a death, an outline rises and fades.
                let since = world.tick.saturating_sub(world.death_tick[i]) as f32 + frac;
                if since < 24.0 && world.death_tick[i] > 0 {
                    critter::ghost(c, p, size, since / 24.0, t.text2);
                } else {
                    c.disc(p.0, p.1, 1.0, alpha(t.text3, 0.5));
                }
                continue;
            }
            let s = if Some(i) == sel { size * 1.2 } else { size };
            let look = self.look(&t, i, s, turn(hx, hy));
            critter::creature(c, p, &look);
        }
        // Predators.
        for (n, pr) in world.pred.iter().enumerate() {
            let p = self.to_screen(pr[0], pr[1]);
            // An empty slot of predators that live in the world is not drawn.
            if world.pred_alive[n] && seen(p, size * 3.0) {
                if self.hunter == Some(n) {
                    c.ring(p.0, p.1, size * 2.6, 2.0, t.mark);
                }
                critter::predator(c, p, turn(pr[2], pr[3]), size * 1.7, world.pred_rest[n] > 0, beat * 0.9 + n as f32, self.time + n as f32, t.text, t.shadow);
            }
        }
        if let Some(i) = sel {
            let (x, y, hx, hy) = self.pose(i);
            let p = self.to_screen(x, y);
            if self.trail {
                let tr = &self.s.trace;
                for j in 1..tr.len() {
                    let (a, bb) = (tr.row(j - 1), tr.row(j));
                    let (pa, pb) = (self.to_screen(a[1], a[2]), self.to_screen(bb[1], bb[2]));
                    if (pa.0 - pb.0).abs() + (pa.1 - pb.1).abs() < k * 3.0 && (seen(pa, 0.0) || seen(pb, 0.0)) {
                        c.line(pa, pb, 1.2, alpha(t.mark, 0.12 + 0.55 * j as f32 / tr.len() as f32));
                    }
                }
            }
            if self.rays && world.alive(i) {
                let obs = &world.obs[i * b.layout.len..(i + 1) * b.layout.len];
                for ray in 0..b.rays {
                    let (rc, rs) = (b.ray_c[ray], b.ray_s[ray]);
                    let d = turn(hx * rc - hy * rs, hx * rs + hy * rc);
                    let hit = (0..b.types).find(|&kind| obs[ray * b.types + kind] > 0.0);
                    let len = hit.map_or(b.range, |kind| (1.0 - obs[ray * b.types + kind]) * b.range) * k;
                    let col = hit.map_or(alpha(t.text, 0.13), |kind| alpha(t.cue[kind % 4], 0.9));
                    let from = (p.0 + d.0 * size * 0.6, p.1 + d.1 * size * 0.6);
                    c.line(from, (p.0 + d.0 * len.max(size * 0.6), p.1 + d.1 * len.max(size * 0.6)), if hit.is_some() { 1.6 } else { 1.0 }, col);
                }
            }
            c.ring(p.0, p.1, size * 1.2 * 0.95 + 4.0, 1.6, alpha(t.mark, 0.9));
        }
        self.view_badge(c);
    }

    /// Which view this is, and the switch between flat and three-quarter.
    fn view_badge(&mut self, c: &mut Canvas) {
        let t = c.t;
        let r = self.world_rect;
        let sel = self.s.watch;
        let what = match (self.view, sel) {
            (0, _) => VIEWS[0].to_string(),
            (v, Some(i)) => format!("{} {}", VIEWS[v], critter::name(self.identity(i))),
            (v, None) => format!("{} (select a creature)", VIEWS[v]),
        };
        let label = if self.cam.2 > 1.05 { format!("{what}  ·  {:.1}×", self.cam.2) } else { what };
        let lw = c.measure(&label, Font::UiSmall) + 20.0;
        c.round(r.x + 10.0, r.y + 10.0, lw, 24.0, 2.0, alpha(t.surface, 0.9));
        c.outline(r.x + 10.0, r.y + 10.0, lw, 24.0, 2.0, 1.0, t.border);
        c.label(r.x + 20.0, r.y + 10.0 + (24.0 - c.line_h(Font::UiSmall)) * 0.5, &label, Font::UiSmall, t.text2);
        // 2D | 3D, a two-way switch. Key 3.
        let (sw, sx) = (64.0, r.x + 18.0 + lw);
        self.toggle_rect = Rect { x: sx, y: r.y + 10.0, w: sw, h: 24.0 };
        let over = self.toggle_rect.has(self.mouse.0, self.mouse.1);
        c.round(sx, r.y + 10.0, sw, 24.0, 2.0, alpha(t.surface, 0.9));
        c.outline(sx, r.y + 10.0, sw, 24.0, 2.0, 1.0, if over { t.border_strong } else { t.border });
        let k = c.anim(crate::draw::id("view3d", 0), if self.three_d { 1.0 } else { 0.0 });
        c.round(sx + 2.0 + k * (sw * 0.5 - 2.0), r.y + 12.0, sw * 0.5, 20.0, 1.0, t.accent);
        let ty = r.y + 10.0 + (24.0 - c.line_h(Font::UiSmall)) * 0.5;
        c.label_mid(sx + sw * 0.25 + 1.0, ty, "2D", Font::UiSmall, if self.three_d { t.text2 } else { t.on_accent });
        c.label_mid(sx + sw * 0.75 - 1.0, ty, "3D", Font::UiSmall, if self.three_d { t.on_accent } else { t.text2 });
        if self.three_d && self.view == 0 {
            c.label(sx + sw + 10.0, ty, "drag to turn  ·  wheel to zoom", Font::UiSmall, alpha(t.text2, 0.8));
        }
        c.rect(r.x + r.w, r.y, 1.0, r.h, t.border);
        c.rect(r.x, r.y + r.h, r.w + 1.0, 1.0, t.border);
    }

    /// The world as a diorama: a tilted camera with perspective, the ground
    /// receding to a horizon, and everyone standing on it, far ones first.
    fn draw_diorama(&mut self, c: &mut Canvas) {
        use crate::figure::{self, Stand};
        let t = c.t;
        let r = self.world_rect;
        let world = &self.s.run.world;
        let b = &world.body;
        let elev = self.elev;
        let (_, cy, l) = self.lens();
        let slab = self.view == 0;
        c.clip(r.x, r.y, r.w, r.h);
        // Sky, then ground up to the horizon.
        let horizon = (cy - self.focal() * elev.tan()).clamp(r.y - 2000.0, r.y + r.h);
        let sky_top = mix(t.well, t.text3, 0.06);
        let haze = mix(t.well, t.text3, 0.14);
        let earth = mix(t.well, t.surface, 0.55);
        if slab || horizon <= r.y {
            c.grad(r.x, r.y, r.w, r.h, 0.0, sky_top, haze);
        } else {
            c.grad(r.x, r.y, r.w, horizon - r.y, 0.0, sky_top, haze);
        }
        let pt = |x: f32, y: f32, z: f32| self.project(self.ground(x, y), z);
        if slab {
            // The world is an island: four sides, then its top.
            let cn = [(0.0, 0.0), (b.w, 0.0), (b.w, b.h), (0.0, b.h)];
            let side = mix(earth, t.shadow, 0.45);
            for k in 0..4 {
                let (p, q) = (cn[k], cn[(k + 1) % 4]);
                if let (Some(a), Some(bb), Some(cc), Some(d)) = (pt(p.0, p.1, 0.0), pt(q.0, q.1, 0.0), pt(q.0, q.1, -b.w * 0.05), pt(p.0, p.1, -b.w * 0.05)) {
                    c.tri(a.0, bb.0, cc.0, side);
                    c.tri(a.0, cc.0, d.0, side);
                }
            }
            if let (Some(a), Some(bb), Some(cc), Some(d)) = (pt(0.0, 0.0, 0.0), pt(b.w, 0.0, 0.0), pt(b.w, b.h, 0.0), pt(0.0, b.h, 0.0)) {
                c.tri(a.0, bb.0, cc.0, earth);
                c.tri(a.0, cc.0, d.0, earth);
                for (p, q) in [(a, bb), (bb, cc), (cc, d), (d, a)] {
                    c.line(p.0, q.0, 1.2, alpha(t.border_strong, 0.9));
                }
            }
        }
        // Food regions on the ground, as in the flat view.
        if slab && world.regions > 1 {
            let good = world.good_now();
            let strip = b.w / world.regions as f32;
            for reg in 0..world.regions {
                let (x0, x1) = (reg as f32 * strip, (reg + 1) as f32 * strip);
                if let (Some(a), Some(bb), Some(cc), Some(d)) = (pt(x0, 0.0, 0.0), pt(x1, 0.0, 0.0), pt(x1, b.h, 0.0), pt(x0, b.h, 0.0)) {
                    let tint = alpha(t.cue[world.good_in(good, reg) as usize % 4], 0.12);
                    c.tri(a.0, bb.0, cc.0, tint);
                    c.tri(a.0, cc.0, d.0, tint);
                    c.line(a.0, d.0, 1.0, alpha(t.text3, 0.5));
                }
            }
        }
        if slab {
        } else if horizon < r.y + r.h {
            // The ground comes out of the haze at the horizon.
            let top = horizon.max(r.y);
            let band = ((r.y + r.h - top) * 0.45).max(1.0);
            c.grad(r.x, top, r.w, band, 0.0, haze, earth);
            c.rect(r.x, top + band, r.w, (r.y + r.h - top - band).max(0.0), earth);
        }
        // The same in the views with a horizon, over the ground just drawn.
        if !slab && world.regions > 1 {
            let good = world.good_now();
            let strip = b.w / world.regions as f32;
            for reg in 0..world.regions {
                let (x0, x1) = (reg as f32 * strip, (reg + 1) as f32 * strip);
                if let (Some(a), Some(bb), Some(cc), Some(d)) = (pt(x0, 0.0, 0.0), pt(x1, 0.0, 0.0), pt(x1, b.h, 0.0), pt(x0, b.h, 0.0)) {
                    let tint = alpha(t.cue[world.good_in(good, reg) as usize % 4], 0.12);
                    c.tri(a.0, bb.0, cc.0, tint);
                    c.tri(a.0, cc.0, d.0, tint);
                }
            }
        }
        // How faint something is with distance, in the views with a horizon.
        let far = l * 3.2;
        let fog = |depth: f32| if slab { 1.0 } else { (1.0 - (depth - l * 1.6) / (far - l * 1.6)).clamp(0.0, 1.0) };
        let flat = elev.sin();
        // Ground marks: a small cross every 8 units for scale, lying on the
        // ground so it shows the slope, and scattered specks.
        let mut gy = 0.0;
        while gy < b.h {
            let mut gx = 0.0;
            while gx < b.w {
                if let (Some((_, _, d)), Some(a), Some(bb), Some(cc), Some(dd)) = (pt(gx, gy, 0.0), pt(gx - 0.45, gy, 0.0), pt(gx + 0.45, gy, 0.0), pt(gx, gy - 0.45, 0.0), pt(gx, gy + 0.45, 0.0)) {
                    let col = alpha(t.text3, 0.4 * fog(d));
                    c.line(a.0, bb.0, 1.0, col);
                    c.line(cc.0, dd.0, 1.0, col);
                }
                gx += 8.0;
            }
            gy += 8.0;
        }
        for n in 0..120u32 {
            if let Some((p, s, d)) = pt(critter::hash(n * 2 + 11) * b.w, critter::hash(n * 2 + 12) * b.h, 0.0) {
                let w = (0.05 + 0.08 * critter::hash(n + 500)) * s;
                c.round(p.0 - w, p.1 - w * flat, 2.0 * w, (2.0 * w * flat).max(1.0), w * flat, alpha(t.text3, (0.12 + 0.16 * critter::hash(n + 700)) * fog(d)));
            }
        }
        // Everyone and everything, sorted far to near.
        enum What {
            Food(usize),
            Creature(usize),
            Ghost(f32),
            Hunter(usize),
        }
        let frac = if self.playing { self.acc } else { 0.0 };
        let beat = world.tick as f32 + frac;
        let bites = self.s.run.cfg.world.food_bites.max(1);
        let sel = self.s.watch;
        let mut all: Vec<(f32, (f32, f32), f32, What)> = Vec::with_capacity(world.n + world.fx.len() + 8);
        let inside = |p: (f32, f32), m: f32| p.0 > r.x - m && p.0 < r.x + r.w + m && p.1 > r.y - m && p.1 < r.y + r.h + m;
        for j in 0..world.fx.len() {
            if world.famount[j] > 0 {
                if let Some((p, s, d)) = pt(world.fx[j], world.fy[j], 0.0) {
                    if d < far && inside(p, s * 2.0) {
                        all.push((d, p, s, What::Food(j)));
                    }
                }
            }
        }
        for i in 0..world.n {
            let (x, y, _, _) = self.pose(i);
            let Some((p, s, d)) = pt(x, y, 0.0) else { continue };
            if d >= far || !inside(p, s * 2.5) {
                continue;
            }
            if world.alive(i) {
                all.push((d, p, s, What::Creature(i)));
            } else {
                let since = world.tick.saturating_sub(world.death_tick[i]) as f32 + frac;
                if since < 24.0 && world.death_tick[i] > 0 {
                    all.push((d, p, s, What::Ghost(since / 24.0)));
                }
            }
        }
        for (n, pr) in world.pred.iter().enumerate() {
            if let Some((p, s, d)) = pt(pr[0], pr[1], 0.0) {
                if world.pred_alive[n] && d < far && inside(p, s * 4.0) {
                    all.push((d, p, s, What::Hunter(n)));
                }
            }
        }
        all.sort_by(|a, bb| bb.0.total_cmp(&a.0));
        let up = self.cam.3;
        // A world direction as the camera sees it: to the right, away.
        let seen_as = |hx: f32, hy: f32| (hx * up.1 - hy * up.0, hx * up.0 + hy * up.1);
        // A selected predator has its ring on the ground too, a little
        // wider than a creature's, as in the flat view.
        if let Some(pr) = self.hunter.filter(|&n| n < world.pred.len() && world.pred_alive[n]).map(|n| world.pred[n]) {
            let mut last: Option<(f32, f32)> = None;
            for n in 0..=28 {
                let a = n as f32 / 28.0 * std::f32::consts::TAU;
                let q = pt(pr[0] + a.cos() * 1.3, pr[1] + a.sin() * 1.3, 0.02).map(|q| q.0);
                if let (Some(p0), Some(p1)) = (last, q) {
                    c.line(p0, p1, 1.8, alpha(t.mark, 0.95));
                }
                last = q;
            }
        }
        // The trail and the selection ring lie on the ground, under everyone.
        if let Some(i) = sel {
            if self.trail {
                let tr = &self.s.trace;
                for j in 1..tr.len() {
                    let (a, bb) = (tr.row(j - 1), tr.row(j));
                    if let (Some(pa), Some(pb)) = (pt(a[1], a[2], 0.02), pt(bb[1], bb[2], 0.02)) {
                        if (pa.0 .0 - pb.0 .0).abs() + (pa.0 .1 - pb.0 .1).abs() < pa.1 * 3.0 {
                            c.line(pa.0, pb.0, 1.4, alpha(t.mark, (0.12 + 0.55 * j as f32 / tr.len() as f32) * fog(pa.2)));
                        }
                    }
                }
            }
            let (x, y, hx, hy) = self.pose(i);
            let mut last: Option<(f32, f32)> = None;
            for n in 0..=28 {
                let a = n as f32 / 28.0 * std::f32::consts::TAU;
                let q = pt(x + a.cos() * 0.9, y + a.sin() * 0.9, 0.02).map(|q| q.0);
                if let (Some(p0), Some(p1)) = (last, q) {
                    c.line(p0, p1, 1.8, alpha(t.mark, 0.95));
                }
                last = q;
            }
            if self.rays && world.alive(i) {
                let obs = &world.obs[i * b.layout.len..(i + 1) * b.layout.len];
                for ray in 0..b.rays {
                    let (rc, rs) = (b.ray_c[ray], b.ray_s[ray]);
                    let (dx, dy) = (hx * rc - hy * rs, hx * rs + hy * rc);
                    let hit = (0..b.types).find(|&kind| obs[ray * b.types + kind] > 0.0);
                    let len = hit.map_or(b.range, |kind| (1.0 - obs[ray * b.types + kind]) * b.range);
                    let col = hit.map_or(alpha(t.text, 0.16), |kind| alpha(t.cue[kind % 4], 0.95));
                    if let (Some(p0), Some(p1)) = (pt(x + dx * 0.5, y + dy * 0.5, 0.25), pt(x + dx * len.max(0.5), y + dy * len.max(0.5), 0.25)) {
                        c.line(p0.0, p1.0, if hit.is_some() { 2.0 } else { 1.0 }, col);
                    }
                }
            }
        }
        for (d, p, s, what) in all {
            c.opacity = fog(d).max(0.05);
            match what {
                What::Food(j) => {
                    let grow = grown(world.famount[j] == bites, world.fregrow[j], world.tick, frac);
                    let st = Stand { at: p, s: (b.food_r * s).max(1.6), head: (1.0, 0.0), elev };
                    figure::morsel(c, &st, world.ftype[j] as usize, world.famount[j], bites, grow, t.cue[world.ftype[j] as usize % 4], t.shadow);
                }
                What::Creature(i) => {
                    let (_, _, hx, hy) = self.pose(i);
                    let head = seen_as(hx, hy);
                    let size = (0.95 * s).clamp(4.0, 150.0) * if Some(i) == sel { 1.15 } else { 1.0 };
                    // On screen "away" points up and is squashed by the tilt.
                    let dir = (head.0, -head.1 * flat);
                    let n = (dir.0 * dir.0 + dir.1 * dir.1).sqrt().max(1e-4);
                    let look = self.look(&t, i, size, (dir.0 / n, dir.1 / n));
                    figure::creature(c, &Stand { at: p, s: size, head, elev }, &look);
                }
                What::Ghost(age) => figure::spirit(c, &Stand { at: p, s: (0.95 * s).max(4.0), head: (1.0, 0.0), elev }, age, t.text2),
                What::Hunter(n) => {
                    let pr = world.pred[n];
                    let st = Stand { at: p, s: (1.6 * s).max(6.0), head: seen_as(pr[2], pr[3]), elev };
                    figure::hunter(c, &st, world.pred_rest[n] > 0, beat * 0.9 + n as f32, t.text, t.well, t.shadow);
                }
            }
        }
        c.opacity = 1.0;
        c.unclip();
        self.view_badge(c);
    }

    /// The identity of the creature in a slot: a counter in ecological
    /// mode, generation and slot otherwise.
    fn identity(&self, i: usize) -> i64 {
        let run = &self.s.run;
        match &run.eco {
            Some(eco) => eco.ids[i],
            None => run.id(run.gen, i),
        }
    }

    fn section(&self, c: &mut Canvas, r: Rect, y: f32, title: &str, note: &str) -> f32 {
        let t = c.t;
        let mut x = c.label(r.x + 14.0, y, title, Font::UiBold, t.text) + 10.0;
        if !note.is_empty() {
            let room = r.x + r.w - 14.0 - x;
            x = c.label(x, y, &c.fit(note, Font::UiSmall, room.max(20.0)), Font::UiSmall, t.text3) + 10.0;
        }
        c.rect(x, y + c.ch * 0.5, (r.x + r.w - 14.0 - x).max(0.0), 1.0, t.border);
        y + c.ch + 8.0
    }

    /// A row of activity cells for one group of units. Returns the next y.
    #[allow(clippy::too_many_arguments)]
    fn cells(&mut self, c: &mut Canvas, r: Rect, y: f32, label: &str, group: Option<usize>, base: usize, values: &[f32], gains: Option<&[f32]>) -> f32 {
        let t = c.t;
        let x0 = r.x + 14.0 + 66.0;
        let avail = r.x + r.w - 14.0 - x0;
        let per_row = values.len().clamp(1, 64);
        let size = (avail / per_row as f32).clamp(4.0, 18.0).floor();
        c.label(r.x + 14.0, y + (size - c.ch).max(0.0) * 0.5, label, Font::UiSmall, t.text2);
        for (i, &v) in values.iter().enumerate() {
            let (x, yy) = (x0 + (i % per_row) as f32 * size, y + (i / per_row) as f32 * size);
            c.round(x, yy, size - 1.0, size - 1.0, (size * 0.18).min(3.0), t.heat(v));
            if gains.is_some_and(|g| g[i] == 0.0) {
                c.line((x + 1.0, yy + 1.0), (x + size - 2.0, yy + size - 2.0), 1.2, t.danger);
                c.line((x + size - 2.0, yy + 1.0), (x + 1.0, yy + size - 2.0), 1.2, t.danger);
            }
            if let Some(g) = group {
                if self.unit == Some((g, base + i)) {
                    c.outline(x - 2.0, yy - 2.0, size + 3.0, size + 3.0, (size * 0.18).min(3.0) + 2.0, 1.5, t.mark);
                }
                self.unit_hits.push((Rect { x, y: yy, w: size, h: size }, g, base + i));
            }
        }
        y + values.len().div_ceil(per_row) as f32 * size + 5.0
    }

    fn draw_inspector(&mut self, c: &mut Canvas, r: Rect) {
        let t = c.t;
        c.rect(r.x, r.y, r.w, r.h, t.bg);
        if let Some(p) = self.hunter {
            return self.draw_hunter(c, r, p);
        }
        let Some(i) = self.s.watch else {
            self.draw_overview(c, r);
            return;
        };
        let run = &self.s.run;
        let (world, l) = (&run.world, run.brain.layout().clone());
        let n = run.n as i64;
        let row = c.ch + 4.0;
        let mut y = r.y + 14.0;
        let x = r.x + 14.0;
        let pw = r.w - 28.0;

        // A portrait: the creature itself, large and alive, with its name
        // and how it is doing in a few words.
        {
            let alive = world.alive(i);
            let diet = world.diet.get(i).copied();
            let ph = if diet.is_some() { 116.0 } else { 92.0 };
            c.rect(x, y, pw, 1.0, t.text);
            c.rect(x + 8.0, y + 8.0, 104.0, ph - 16.0, t.well);
            let at = (x + 60.0, y + ph * 0.5 + 2.0);
            let look = self.look(&t, i, 46.0, (0.94, -0.342));
            if alive {
                critter::creature(c, at, &look);
            } else {
                critter::ghost(c, at, 46.0, 0.25, t.text2);
            }
            let tx = x + 126.0;
            let name = critter::name(self.identity(i));
            let e = c.label(tx, y + 10.0, &name, Font::Title, t.text) + 10.0;
            c.label(e, y + 18.0, &c.fit(&format!("a {} · {} brain", look.species.name(), l.name), Font::UiSmall, x + pw - e), Font::UiSmall, t.text3);
            // How it is, in words, from the same numbers the face shows.
            let mood = if !alive {
                "gone".to_string()
            } else {
                let mut words: Vec<&str> = Vec::new();
                if look.fear > 0.2 {
                    words.push("frightened");
                }
                if look.pain > 0.2 {
                    words.push("that hurt");
                } else if look.joy > 0.2 {
                    words.push("just ate");
                }
                if look.energy < 0.35 {
                    words.push("starving");
                } else if look.energy < 0.7 {
                    words.push("hungry");
                } else if words.is_empty() {
                    words.push("content");
                }
                words.push(if look.thrust > 0.6 { "swimming hard" } else if look.thrust > 0.1 { "drifting" } else { "still" });
                words.join(" · ")
            };
            c.label(tx, y + 40.0, &mood, Font::Ui, if alive { t.text2 } else { t.danger });
            // Energy against what it was born with.
            let (bw, by) = ((pw - 126.0 - 50.0).clamp(40.0, 260.0), y + 66.0);
            c.rect(tx, by + 2.0, bw, 1.0, t.border_strong);
            let fill = if look.energy < 0.35 { t.danger } else if look.energy < 0.7 { t.warning } else { t.success };
            c.rect(tx, by + 1.0, (bw * look.energy).max(2.0), 3.0, fill);
            c.label(tx + bw + 10.0, by - 5.0, &format!("{:.1}", world.energy[i] as f64 / MICRO), Font::MonoSmall, t.text3);
            // Its diet: how much of each food type it can digest, as one
            // bar split between the cue colours.
            if diet.is_some() && !world.diet_shares.is_empty() {
                let dy = y + 90.0;
                let e = c.label(tx, dy - 5.0, "diet", Font::UiSmall, t.text3) + 8.0;
                let dw = (tx + bw - e).max(40.0);
                let types = world.body.types.min(t.cue.len());
                let shares: Vec<f32> = (0..types).map(|k| world.diet_share(i, k)).collect();
                // The bar is drawn from the last type back, each piece from
                // the left edge to where its type ends, so the ends stay round.
                c.round(e, dy, dw, 6.0, 3.0, t.well);
                for k in (0..types).rev() {
                    let to = (dw * shares[..=k].iter().sum::<f32>()).round().min(dw);
                    if shares[k] > 0.0 && to >= 1.0 {
                        c.round(e, dy, to.max(6.0), 6.0, 3.0, t.cue[k]);
                    }
                }
                c.label(e + dw + 10.0, dy - 5.0, &shares.iter().map(|s| format!("{:.0}", 100.0 * s)).collect::<Vec<_>>().join(" / "), Font::MonoSmall, t.text3);
            } else if let Some(share) = diet {
                let dy = y + 90.0;
                let e = c.label(tx, dy - 5.0, "diet", Font::UiSmall, t.text3) + 8.0;
                let dw = (tx + bw - e).max(40.0);
                let first = (dw * share).round();
                c.round(e, dy, dw, 6.0, 3.0, t.cue[1]);
                if first >= 1.0 {
                    c.round(e, dy, first.max(6.0).min(dw), 6.0, 3.0, t.cue[0]);
                }
                c.label(e + dw + 10.0, dy - 5.0, &format!("{:.0}% / {:.0}%", 100.0 * share, 100.0 * (1.0 - share)), Font::MonoSmall, t.text3);
            }
            y += ph + 12.0;
        }

        // Identity and lineage.
        y = self.section(c, r, y, "Creature", "");
        let run = &self.s.run;
        let id = self.identity(i);
        let alive = world.alive(i);
        let state = if alive { "alive".to_string() } else { format!("died at tick {}", world.death_tick[i]) };
        let rank = world.energy.iter().filter(|&&e| e > world.energy[i]).count() + 1;
        y = facts(c, x, y, pw, &[
            fact("id", id.to_string(), t.text),
            fact("slot", i.to_string(), t.text),
            fact(&state, "", if alive { t.success } else { t.danger }),
            fact("energy", format!("{:.2}", world.energy[i] as f64 / MICRO), t.text),
            fact("rank", format!("{rank}/{n}"), t.text),
            fact("bites", format!("{} good  {} bad", world.good_bites[i], world.bad_bites[i]), t.text),
        ]);
        // The parent by identity, and the creatures to compare with: a whole
        // generation, or those alive now in an ecological world.
        let parent_of = |k: usize| match &run.eco {
            Some(eco) => eco.parent_ids[k],
            None if run.parents[k] < 0 => -1,
            None => run.id(run.gen - 1, run.parents[k] as usize),
        };
        let peers = || (0..run.n).filter(|&k| run.eco.is_none() || world.alive(k));
        let parent = parent_of(i);
        let siblings = if parent < 0 { 0 } else { peers().filter(|&k| k != i && parent_of(k) == parent).count() };
        let (clan, n) = (peers().filter(|&k| run.roots[k] == run.roots[i]).count(), peers().count());
        let chain = if parent < 0 { format!("founder {id}") } else { format!("founder {} ← … ← parent {parent} ← {id}", run.roots[i]) };
        y = facts(c, x, y, pw, &[
            Fact { dot: Some(t.lineage(run.roots[i])), ..fact("lineage", chain, t.text) },
            fact("siblings", siblings.to_string(), t.text2),
            fact("same founder", format!("{clan}/{n}"), t.text2),
        ]) + 8.0;

        // The world as this creature sees it: one column per vision ray,
        // left to right. A taller, brighter column is a nearer food.
        y = self.section(c, r, y, "Through its eyes", if self.s.run.world.body.layout.others.is_some() { "one column per vision ray. Taller is nearer. Rings are other creatures, wedges are predators" } else { "one column per vision ray. Taller is nearer" });
        {
            let b = &self.s.run.world.body;
            let obs = &self.s.run.world.obs[i * b.layout.len..(i + 1) * b.layout.len];
            let (ex, ew, eh) = (r.x + 14.0, r.w - 28.0, 52.0);
            c.rect(ex, y, ew, eh, t.well);
            c.rect(ex, y + eh * 0.5, ew, 1.0, t.border);
            let col_w = ew / b.rays as f32;
            for (slot, ray) in (0..b.rays).rev().enumerate() {
                let hit = (0..b.types).map(|kind| (obs[ray * b.types + kind], kind)).filter(|v| v.0 > 0.0).max_by(|a, bb| a.0.total_cmp(&bb.0));
                let cx = ex + (slot as f32 + 0.5) * col_w;
                match hit {
                    Some((v, kind)) => {
                        let (bw, bh) = (col_w * (0.25 + 0.6 * v), eh * (0.18 + 0.78 * v));
                        let col = t.cue[kind % 4];
                        c.rect(cx - bw * 0.5, y + (eh - bh) * 0.5, bw, bh, col);
                    }
                    None => c.disc(cx, y + eh * 0.5, 1.2, alpha(t.text3, 0.6)),
                }
                // With social vision: another creature as a pale ring above,
                // a predator as a red wedge below.
                if let (Some(o), Some(p)) = (b.layout.others, b.layout.predators) {
                    let (other, hunter) = (obs[o + ray], obs[p + ray]);
                    if other > 0.0 {
                        c.ring(cx, y + eh * 0.2, 2.5 + 4.5 * other, 1.6, alpha(t.text, 0.35 + 0.6 * other));
                    }
                    if hunter > 0.0 {
                        let s = 4.0 + 7.0 * hunter;
                        let hy = y + eh * 0.82;
                        c.tri((cx - s, hy + s * 0.6), (cx + s, hy + s * 0.6), (cx, hy - s * 0.8), alpha(t.text, 0.5 + 0.5 * hunter));
                    }
                }
            }
            c.outline(ex, y, ew, eh, 0.0, 1.0, t.border);
            y += eh + 12.0;
        }

        // Energy over the last ticks.
        let tr = &self.s.trace;
        let note = format!("ticks {} to {}", tr.first_tick, tr.first_tick as usize + tr.len());
        y = self.section(c, r, y, "Energy", &note);
        let tr = &self.s.trace;
        let ph = 56.0;
        c.round(x, y, pw, ph, 2.0, t.well);
        c.outline(x, y, pw, ph, 2.0, 1.0, t.border);
        if tr.len() > 1 {
            let top = (0..tr.len()).map(|j| tr.row(j)[0]).fold(1.0f32, f32::max);
            let pt = |j: usize| (x + 4.0 + (pw - 8.0) * j as f32 / (em_engine::session::TRACE_TICKS - 1) as f32, y + ph - 5.0 - (ph - 12.0) * tr.row(j)[0] / top);
            for j in 1..tr.len() {
                c.line(pt(j - 1), pt(j), 1.4, t.text);
            }
            c.label(x + 8.0, y + ph - c.ch - 3.0, &format!("max {top:.1}"), Font::MonoSmall, t.text3);
        }
        y += ph + 12.0;

        // Brain: every group of units, live.
        let s_len = l.state_len;
        let state: Vec<f32> = self.s.run.states[i * s_len..(i + 1) * s_len].to_vec();
        let obs: Vec<f32> = world.obs[i * l.obs..(i + 1) * l.obs].to_vec();
        let act: Vec<f32> = world.act[i * ACT..(i + 1) * ACT].to_vec();
        let ol = world.body.layout.clone();
        let st = self.s.run.brain.structure(&state);
        y = self.section(c, r, y, "Brain", &format!("{}   neurons {}/{}   synapses {}/{}   genome {}", l.name, st.neurons_used, st.neurons_total, st.synapses_used, st.synapses_total, l.genome_len));
        y = self.cells(c, r, y, "vision", Some(0), 0, &obs[..ol.smell], None);
        y = self.cells(c, r, y, "smell", Some(0), ol.smell, &obs[ol.smell..ol.inside], None);
        y = self.cells(c, r, y, "inside", Some(0), ol.inside, &obs[ol.inside..ol.inside + INSIDE], None);
        // With social vision: what each ray sees of other creatures and of
        // predators.
        if let (Some(o), Some(p)) = (ol.others, ol.predators) {
            y = self.cells(c, r, y, "others", Some(0), o, &obs[o..o + ol.rays], None);
            y = self.cells(c, r, y, "hunters", Some(0), p, &obs[p..p + ol.rays], None);
        }
        for g in 1..l.groups.len() - 1 {
            let grp = &l.groups[g];
            let vals: Vec<f32> = grp.act.map_or(vec![0.0; grp.len], |o| state[o..o + grp.len].to_vec());
            let gains: Option<Vec<f32>> = grp.gain.map(|o| state[o..o + grp.len].to_vec());
            y = self.cells(c, r, y, grp.name, Some(g), 0, &vals, gains.as_deref());
        }
        y = self.cells(c, r, y, "action", None, 0, &act, None);
        c.label(x + 66.0 + 3.0 * 18.0 + 12.0, y - 5.0 - 18.0 + (18.0 - c.ch) * 0.5, &format!("turn {:+.2}   thrust {:.2}   eat {}", act[0].clamp(-1.0, 1.0), act[1].clamp(0.0, 1.0), if act[2] > 0.0 { "yes" } else { "no" }), Font::MonoSmall, t.text2);

        // Activity of the units inside the brain over time.
        let hidden = l.hidden_units();
        let tr = &self.s.trace;
        if hidden > 0 && tr.len() > 0 {
            y = self.section(c, r, y + 4.0, "Activity", "units inside the brain (rows) over the last ticks (columns)");
            let tr = &self.s.trace;
            let rh = (190.0 / hidden as f32).clamp(1.0, 7.0).floor();
            let cwid = pw / em_engine::session::TRACE_TICKS as f32;
            c.rect(x, y, pw, rh * hidden as f32, t.well);
            let base = TRACE_HEAD + l.obs;
            for j in 0..tr.len() {
                let rowv = tr.row(j);
                for u in 0..hidden {
                    let v = rowv[base + u];
                    if v.abs() > 0.04 {
                        c.rect(x + j as f32 * cwid, y + u as f32 * rh, cwid + 0.5, rh, t.heat(v));
                    }
                }
            }
            c.outline(x - 1.0, y - 1.0, pw + 2.0, rh * hidden as f32 + 2.0, 3.0, 1.0, t.border);
            y += rh * hidden as f32 + 12.0;
        }

        // The chosen unit and what drives it.
        if let Some((g, u)) = self.unit {
            let label = self.unit_label(g, u);
            y = self.section(c, r, y, "Unit", &label);
            let now = if g == 0 { obs[u] } else { l.groups[g].act.map_or(0.0, |o| state[o + u]) };
            let silenced = l.groups[g].gain.is_some_and(|o| state[o + u] == 0.0);
            let e = c.label(x, y, "now", Font::UiSmall, t.text3) + 6.0;
            let mut xx = c.text(e, y, &format!("{now:+.3}"), t.text) + 16.0;
            if silenced {
                let bw = c.measure("knocked out", Font::UiSmall) + 16.0;
                c.round(xx, y - 2.0, bw, c.ch + 4.0, 2.0, mix(t.bg, t.danger, 0.12));
                c.label(xx + 8.0, y, "knocked out", Font::UiSmall, t.danger);
                xx += bw + 14.0;
            }
            let drivers = l.incoming(&state, g, u);
            if g == 0 {
                c.label(xx, y, "a sense, driven by the world", Font::UiSmall, t.text2);
            } else if drivers.is_empty() {
                c.label(xx, y, "no incoming weights", Font::UiSmall, t.text2);
            } else {
                c.label(xx, y, &format!("{} incoming weights, strongest first", drivers.len()), Font::UiSmall, t.text2);
                y += row;
                let col_w = c.cw * 24.0;
                let cols = (pw / col_w).floor().max(1.0) as usize;
                for (k, &(sg, su, wgt)) in drivers.iter().take(cols * 3).enumerate() {
                    let (cx, cy) = (x + (k % cols) as f32 * col_w, y + (k / cols) as f32 * row);
                    c.round(cx, cy + 2.0, 4.0, c.ch - 4.0, 2.0, t.heat(wgt));
                    let e = c.text(cx + 9.0, cy, &format!("{:<13}", self.unit_label(sg, su)), t.text);
                    c.text(e, cy, &format!("{wgt:+.3}"), if wgt >= 0.0 { t.pos } else { t.neg });
                }
                y += row * (drivers.len().min(cols * 3).div_ceil(cols) as f32 - 1.0);
            }
            y += row + 8.0;
        }

        // Genome.
        let g_len = l.genome_len;
        let genome = &self.s.run.genomes[i * g_len..(i + 1) * g_len];
        let space = r.y + r.h - y - c.ch - 14.0;
        if space > 12.0 {
            let hash = em_engine::key::hash_f32(genome);
            y = self.section(c, r, y, "Genome", &format!("{g_len} genes   hash {hash:016x}"));
            // Every gene is shown. The panel scrolls if that is too tall.
            let (ch, cwid) = (4.0, 3.0);
            let per_row = ((pw / cwid).floor() as usize).max(1);
            for (k, &v) in genome.iter().enumerate() {
                c.rect(x + (k % per_row) as f32 * cwid, y + (k / per_row) as f32 * ch, cwid, ch - 1.0, t.heat(v * 0.7));
            }
            y += g_len.div_ceil(per_row) as f32 * ch;
        }
        self.insp_height = y - r.y + 16.0;
    }

    /// Shown when no creature is selected: the real parameters of the run
    /// and what has been done to it.
    /// The inspector for a predator: who it is, how it is doing, what it
    /// sees and, where it has a brain, what that brain is doing.
    fn draw_hunter(&mut self, c: &mut Canvas, r: Rect, p: usize) {
        let t = c.t;
        let run = &self.s.run;
        let world = &run.world;
        let row = c.ch + 4.0;
        let (x, pw) = (r.x + 14.0, r.w - 28.0);
        let mut y = r.y + 14.0;
        let alive = world.pred_alive[p];
        let resting = world.pred_rest[p] > 0;
        let brained = !run.pred_genomes.is_empty();
        let living = world.pred_living;
        let l = run.pred_layout().clone();
        let kind = if living { "lives in the world" } else if brained { "bred between generations" } else { "scripted" };

        // A portrait, as for a creature.
        {
            let ph = 92.0;
            c.rect(x, y, pw, 1.0, t.text);
            c.rect(x + 8.0, y + 8.0, 104.0, ph - 16.0, t.well);
            let at = (x + 60.0, y + ph * 0.5 + 2.0);
            if alive {
                critter::predator(c, at, (0.94, -0.342), 30.0, resting, world.tick as f32 * 0.9, self.time, t.text, t.shadow);
            } else {
                critter::ghost(c, at, 40.0, 0.25, t.text2);
            }
            let tx = x + 126.0;
            let e = c.label(tx, y + 10.0, &format!("Predator {p}"), Font::Title, t.text) + 10.0;
            c.label(e, y + 18.0, &if brained { format!("{kind} · {} brain", l.name) } else { kind.to_string() }, Font::UiSmall, t.text3);
            let mood = if !alive { "gone".to_string() } else if resting { format!("resting · {} ticks left", world.pred_rest[p]) } else { "hunting".to_string() };
            c.label(tx, y + 40.0, &mood, Font::Ui, if alive { t.text2 } else { t.danger });
            if living {
                // Energy against what a predator has when it can have a child.
                let full = self.s.run.cfg.predators.living.as_ref().map_or(60.0, |v| v.reproduce_at).max(1.0);
                let energy = world.pred_energy[p] as f64 / MICRO;
                let frac = (energy / full).clamp(0.0, 1.0) as f32;
                let (bw, by) = ((pw - 126.0 - 50.0).clamp(40.0, 260.0), y + 66.0);
                c.rect(tx, by + 2.0, bw, 1.0, t.border_strong);
                c.rect(tx, by + 1.0, (bw * frac).max(2.0), 3.0, if frac < 0.25 { t.danger } else if frac < 0.6 { t.warning } else { t.success });
                c.label(tx + bw + 10.0, by - 5.0, &format!("{energy:.1}"), Font::MonoSmall, t.text3);
            }
            y += ph + 12.0;
        }

        y = self.section(c, r, y, "Predator", "");
        let run = &self.s.run;
        let mut said = vec![fact("slot", p.to_string(), t.text)];
        if let Some(pe) = &run.pred {
            said.push(fact("id", pe.ids[p].to_string(), t.text));
        }
        said.push(fact(if alive { "alive" } else { "empty slot" }, "", if alive { t.success } else { t.danger }));
        said.push(fact("caught", world.pred_caught[p].to_string(), t.text));
        said.push(fact("of", format!("{} by all", world.caught), t.text2));
        y = facts(c, x, y, pw, &said);
        if let Some(pe) = &run.pred {
            let life = run.cfg.lifetime_ticks as i64;
            let now = run.gen as i64 * life + world.tick as i64;
            y = facts(c, x, y, pw, &[
                fact("age", format!("{} ticks", (now - pe.born[p]).max(0)), t.text),
                fact("parent", if pe.parent_ids[p] < 0 { "none, a founder or a newcomer".to_string() } else { pe.parent_ids[p].to_string() }, t.text),
                fact("alive now", format!("{} of {} slots", world.pred_alive_count(), world.pred.len()), t.text2),
            ]);
        }
        y += 8.0;

        if !brained {
            c.label(x, y, &c.fit("A scripted predator has no brain. It chases the nearest creature it can see and strikes when close.", Font::UiSmall, pw), Font::UiSmall, t.text2);
            self.insp_height = y + row - r.y + 16.0;
            return;
        }

        // What it sees: prey as rings, other predators as wedges, one
        // column for each vision ray.
        let b = &world.body;
        let ol = b.layout.clone();
        let obs: Vec<f32> = run.pred_obs[p * ol.len..(p + 1) * ol.len].to_vec();
        y = self.section(c, r, y, "Through its eyes", "one column per vision ray. Rings are prey, wedges are other predators. A predator does not see food");
        if let (Some(o), Some(h)) = (ol.others, ol.predators) {
            let (ex, ew, eh) = (r.x + 14.0, r.w - 28.0, 52.0);
            c.rect(ex, y, ew, eh, t.well);
            c.rect(ex, y + eh * 0.5, ew, 1.0, t.border);
            let col_w = ew / ol.rays as f32;
            for (slot, ray) in (0..ol.rays).rev().enumerate() {
                let cx = ex + (slot as f32 + 0.5) * col_w;
                let (prey, other) = (obs[o + ray], obs[h + ray]);
                if prey > 0.0 {
                    c.ring(cx, y + eh * 0.4, 3.0 + 7.0 * prey, 2.0, alpha(t.text, 0.35 + 0.6 * prey));
                } else {
                    c.disc(cx, y + eh * 0.4, 1.2, alpha(t.text3, 0.6));
                }
                if other > 0.0 {
                    let s = 4.0 + 7.0 * other;
                    let hy = y + eh * 0.82;
                    c.tri((cx - s, hy + s * 0.6), (cx + s, hy + s * 0.6), (cx, hy - s * 0.8), alpha(t.text, 0.5 + 0.5 * other));
                }
            }
            c.outline(ex, y, ew, eh, 0.0, 1.0, t.border);
            y += eh + 12.0;
        }

        // Its brain, live. Units are shown and cannot be knocked out.
        let state: Vec<f32> = self.s.run.pred_states[p * l.state_len..(p + 1) * l.state_len].to_vec();
        let act: Vec<f32> = self.s.run.pred_out[p * ACT..(p + 1) * ACT].to_vec();
        let pred_brain: &dyn em_engine::brain::Brain = match &self.s.run.pred_brain {
            Some(pb) => pb.as_ref(),
            None => self.s.run.brain.as_ref(),
        };
        let st = pred_brain.structure(&state);
        y = self.section(c, r, y, "Brain", &format!("{}   neurons {}/{}   synapses {}/{}   genome {}", l.name, st.neurons_used, st.neurons_total, st.synapses_used, st.synapses_total, l.genome_len));
        y = self.cells(c, r, y, "inside", None, 0, &obs[ol.inside..ol.inside + INSIDE], None);
        if let (Some(o), Some(h)) = (ol.others, ol.predators) {
            y = self.cells(c, r, y, "prey", None, 0, &obs[o..o + ol.rays], None);
            y = self.cells(c, r, y, "hunters", None, 0, &obs[h..h + ol.rays], None);
        }
        for g in 1..l.groups.len() - 1 {
            let grp = &l.groups[g];
            let vals: Vec<f32> = grp.act.map_or(vec![0.0; grp.len], |o| state[o..o + grp.len].to_vec());
            y = self.cells(c, r, y, grp.name, None, 0, &vals, None);
        }
        y = self.cells(c, r, y, "action", None, 0, &act[..2], None);
        c.label(x + 66.0 + 2.0 * 18.0 + 12.0, y - 5.0 - 18.0 + (18.0 - c.ch) * 0.5, &format!("turn {:+.2}   thrust {:.2}", act[0].clamp(-1.0, 1.0), act[1].clamp(0.0, 1.0)), Font::MonoSmall, t.text2);
        y += 6.0;

        // Its genome.
        let g_len = l.genome_len;
        let genome = &self.s.run.pred_genomes[p * g_len..(p + 1) * g_len];
        y = self.section(c, r, y, "Genome", &format!("{g_len} genes   hash {:016x}", em_engine::key::hash_f32(genome)));
        let (ch, cwid) = (4.0, 3.0);
        let per_row = ((pw / cwid).floor() as usize).max(1);
        for (k, &v) in genome.iter().enumerate() {
            c.rect(x + (k % per_row) as f32 * cwid, y + (k / per_row) as f32 * ch, cwid, ch - 1.0, t.heat(v * 0.7));
        }
        y += g_len.div_ceil(per_row) as f32 * ch;
        self.insp_height = y - r.y + 16.0;
    }

    fn draw_overview(&self, c: &mut Canvas, r: Rect) {
        let t = c.t;
        let run = &self.s.run;
        let cfg = &run.cfg;
        let row = c.ch + 3.0;
        let x = r.x + 14.0;
        // Nobody is selected: say how to meet someone.
        let ph = 76.0;
        c.rect(x, r.y + 14.0, r.w - 28.0, 1.0, t.text);
        critter::mascot(c, (x + 50.0, r.y + 14.0 + ph * 0.5 + 2.0), 38.0, Species::of(run.brain.layout().name), t.lineage(run.roots.first().copied().unwrap_or(0)), self.time);
        c.label(x + 100.0, r.y + 28.0, "Nobody selected", Font::UiBold, t.text);
        for (k, line) in crate::shell::wrap(c, "Click a creature or a predator in the world, or press B for the creature with most energy. V follows it.", Font::UiSmall, r.w - 28.0 - 116.0).iter().take(3).enumerate() {
            c.label(x + 100.0, r.y + 48.0 + k as f32 * 16.0, line, Font::UiSmall, t.text2);
        }
        let mut y = self.section(c, r, r.y + 14.0 + ph + 14.0, "Config", &format!("frozen   sha256 {}", run.hash.hex()));
        let yaml = cfg.to_yaml();
        let col_w = (r.w - 28.0) / 2.0;
        let per_col = yaml.lines().count().div_ceil(2);
        for (k, line) in yaml.lines().enumerate() {
            let (cx, cy) = (x + (k / per_col) as f32 * col_w, y + (k % per_col) as f32 * row);
            if cy + row > r.y + r.h - 9.0 * row {
                continue;
            }
            match line.split_once(':') {
                Some((key, value)) => {
                    let e = c.text(cx, cy, &format!("{key}:"), t.text2);
                    // A long value is cut to its column, never drawn over the next.
                    let value = c.fit(value, Font::Mono, (cx + col_w - e - 10.0).max(10.0));
                    c.text(e, cy, &value, t.text);
                }
                None => {
                    c.text(cx, cy, line, t.text);
                }
            }
        }
        y = (y + per_col as f32 * row + 10.0).min(r.y + r.h - 8.0 * row);
        y = self.section(c, r, y, "Interventions", &format!("{} on this timeline, each one logged", self.s.interventions.len()));
        if self.s.interventions.is_empty() {
            for line in crate::shell::wrap(c, "None yet. Select a creature (click, Tab or B), choose a unit, press K. Press F to drop food.", Font::UiSmall, r.w - 28.0) {
                c.label(x, y, &line, Font::UiSmall, t.text2);
                y += row;
            }
        }
        for iv in self.s.interventions.iter().rev().take(6) {
            let text = serde_json::to_string(&iv.action).unwrap_or_default();
            let e = c.text(x, y, &format!("tick {:>5}", iv.tick), t.mark);
            c.text(e + c.cw, y, &text, t.text);
            y += row;
        }
    }

    fn draw_timeline(&mut self, c: &mut Canvas, r: Rect) {
        let t = c.t;
        let s = &self.s;
        let life = s.lifetime().max(1) as f32;
        c.rect(r.x, r.y, r.w, r.h, t.surface);
        c.rect(r.x, r.y, r.w, 1.0, t.border);
        let label_w = 144.0;
        let plot = Rect { x: r.x + label_w, y: r.y + 8.0, w: r.w - label_w - 16.0, h: r.h - 14.0 };
        self.time_rect = plot;
        let tx = |tick: f32| plot.x + plot.w * tick / life;
        // Two lanes of what there is and one of how well it is chosen, which
        // is as tall as both.
        let short = r.h < 120.0;
        let choice = 50.0;
        let lane = (plot.h - c.ch - 6.0 - choice) / if short { 1.0 } else { 2.0 };
        // Early and late phase, marked with the cue that is good in each.
        let world = &s.run.world;
        let split = tx(world.early_ticks as f32);
        c.rect(plot.x, plot.y - 4.0, split - plot.x, 2.0, t.cue[world.good_early as usize % 4]);
        c.rect(split, plot.y - 4.0, plot.x + plot.w - split, 2.0, t.cue[world.good_late as usize % 4]);
        let series: [(&str, Vec<f32>, Color); 2] = [("alive", s.alive_hist.iter().map(|&v| v as f32).collect(), t.text), ("mean energy", s.energy_hist.clone(), t.text3)];
        let now = s.tick() as usize;
        for (k, (name, v, col)) in series.iter().enumerate().take(if short { 1 } else { 2 }) {
            let y0 = plot.y + k as f32 * lane;
            c.rect(plot.x, y0, plot.w, lane - 4.0, t.well);
            let top = v.iter().copied().fold(1e-6f32, f32::max);
            c.label(r.x + 16.0, y0, name, Font::UiSmall, t.text2);
            if let Some(&cur) = v.get(now) {
                c.text_right(plot.x - 8.0, y0, &if k == 0 { format!("{cur:.0}") } else { format!("{cur:.2}") }, *col);
            }
            let step = (v.len() as f32 / plot.w).ceil().max(1.0) as usize;
            let pt = |j: usize| (tx(j as f32), y0 + lane - 7.0 - (lane - 12.0) * v[j] / top);
            let mut j = step;
            while j < v.len() {
                c.line(pt(j - step), pt(j), 1.2, *col);
                j += step;
            }
        }
        self.draw_choice(c, Rect { y: plot.y + plot.h - c.ch - 6.0 - choice, h: choice - 4.0, ..plot }, r.x + 16.0);
        let s = &self.s;
        // Tick axis.
        let ay = plot.y + plot.h - c.ch;
        let every = [50.0, 100.0, 250.0, 500.0, 1000.0, 5000.0].into_iter().find(|e| life / e <= 12.0).unwrap_or(10000.0);
        let mut tick = 0.0;
        while tick <= life {
            c.rect(tx(tick), ay - 2.0, 1.0, 4.0, t.border_strong);
            // The number of the last tick stands before it, inside the window.
            let (said, x) = (format!("{tick:.0}"), tx(tick));
            let wide = c.measure(&said, Font::MonoSmall);
            c.label(if x + 4.0 + wide > r.x + r.w - 2.0 { x - 4.0 - wide } else { x + 4.0 }, ay, &said, Font::MonoSmall, t.text3);
            tick += every;
        }
        for &m in &self.marks {
            let x = tx(m as f32);
            c.tri((x - 4.0, plot.y - 2.0), (x + 4.0, plot.y - 2.0), (x, plot.y + 6.0), t.mark);
        }
        for iv in &s.interventions {
            c.rect(tx(iv.tick as f32) - 1.0, plot.y, 2.0, plot.h - c.ch - 4.0, alpha(t.danger, 0.85));
        }
        if let Check::Diverged(at) = s.check() {
            c.rect(tx(at as f32), plot.y, plot.x + plot.w - tx(at as f32), 2.0, t.danger);
        }
        let x = tx(s.tick() as f32);
        c.rect(x, plot.y - 4.0, 1.0, plot.h + 2.0, t.mark);
        c.disc(x + 0.5, plot.y - 4.0, 3.5, t.mark);
        let tag = format!("{}", s.tick());
        let tw = c.measure(&tag, Font::MonoSmall) + 10.0;
        let tagx = (x + 6.0).min(plot.x + plot.w - tw);
        c.rect(tagx, ay - 1.0, tw, c.ch, t.mark);
        c.label(tagx + 5.0, ay - 1.0, &tag, Font::MonoSmall, t.well);
    }

    /// Choice within a life: the share of good ones among the bites of
    /// everyone, from none to all. It rises with learning, and also when bad
    /// choosers die. Beside it is the share of the food there that is
    /// good. Someone who takes whatever comes stays on that thin line.
    /// Each bite of the chosen creature is a dot, at the top if it was good
    /// and at the foot if it was bad.
    fn draw_choice(&self, c: &mut Canvas, r: Rect, x: f32) {
        let t = c.t;
        let s = &self.s;
        let (life, now) = (s.lifetime(), s.tick());
        c.rect(r.x, r.y, r.w, r.h, t.well);
        let tx = |tick: f32| r.x + r.w * tick / life.max(1) as f32;
        let (top, foot) = (r.y + 6.0, r.y + r.h - 6.0);
        let py = |share: f32| foot - (foot - top) * share;
        for share in [0.0, 1.0] {
            c.rect(r.x, py(share), r.w, 1.0, alpha(t.border, 0.8));
        }
        let changes = s.changes();
        for &at in &changes {
            // The good food is another one from here on.
            c.rect(tx(at as f32), r.y, 1.0, r.h, t.border_strong);
        }
        let window = bite_window(life);
        let step = (life as f32 / r.w).ceil().max(1.0) as usize;
        let line = |c: &mut Canvas, of: &dyn Fn(u32) -> Option<f32>, width: f32, col: Color| {
            let mut last: Option<(f32, f32)> = None;
            for tick in (0..s.bites_hist.len() as u32).step_by(step) {
                let p = of(tick).map(|v| (tx(tick as f32), py(v)));
                if let Some((a, b)) = last.zip(p) {
                    c.line(a, b, width, col);
                }
                last = p;
            }
        };
        line(c, &|tick| s.food_hist[tick as usize], 1.0, alpha(t.text3, 0.75));
        line(c, &|tick| s.good_share(tick, window, &changes), 1.5, t.text);
        let pct = |v: Option<f32>| v.map_or("–".to_string(), |v| format!("{:.0}%", 100.0 * v));
        // What the lines are, with their values at this tick.
        let (y0, row) = (r.y - 1.0, c.ch - 1.0);
        let right = r.x - 8.0;
        c.label(x, y0, "good bites", Font::UiSmall, t.text2);
        c.text_right(right, y0, &pct(s.good_share(now, window, &changes)), t.text);
        c.label(x, y0 + row, "good food", Font::UiSmall, t.text3);
        c.text_right(right, y0 + row, &pct(s.food_hist.get(now as usize).copied().flatten()), t.text3);
        if let Some(who) = s.watch.map(|slot| s.who(slot)) {
            let (mut good, mut all) = (0, 0);
            for b in s.bites.iter().filter(|b| b.who == who) {
                c.disc(tx(b.tick as f32), py(b.good as u8 as f32), 2.3, if b.tick <= now { t.mark } else { alpha(t.mark, 0.4) });
                if b.tick <= now {
                    good += b.good as u32;
                    all += 1;
                }
            }
            c.label(x, y0 + 2.0 * row, "chosen", Font::UiSmall, t.mark);
            c.text_right(right, y0 + 2.0 * row, &format!("{good} of {all}"), t.mark);
        }
    }

    fn draw_footer(&self, c: &mut Canvas, r: Rect) {
        let t = c.t;
        c.rect(r.x, r.y, r.w, r.h, t.surface);
        c.rect(r.x, r.y, r.w, 1.0, t.border);
        let y = r.y + (r.h - c.ch) * 0.5;
        match &self.palette {
            Some(text) => {
                // The command palette: a floating list above the prompt.
                let word = text.split_whitespace().next().unwrap_or("");
                let list: Vec<&(&str, &str)> = COMMANDS.iter().filter(|cmd| cmd.0.starts_with(word)).collect();
                let row = c.ch + 10.0;
                let (bw, bh) = (560.0f32.min(r.w - 24.0), list.len() as f32 * row + 12.0);
                let (bx, by) = (r.x + 12.0, r.y - bh - 8.0);
                c.round(bx, by, bw, bh, 2.0, t.surface);
                c.outline(bx, by, bw, bh, 2.0, 1.0, t.text);
                for (k, cmd) in list.iter().enumerate() {
                    let yy = by + 6.0 + k as f32 * row;
                    if k == 0 {
                        c.rect(bx + 6.0, yy, bw - 12.0, row, t.selected);
                    }
                    c.label(bx + 16.0, yy + 5.0, cmd.0, Font::UiBold, if k == 0 { t.text } else { t.text2 });
                    c.label(bx + 110.0, yy + 5.0, &c.fit(cmd.1, Font::UiSmall, bw - 126.0), Font::UiSmall, t.text3);
                }
                let e = c.text(16.0, y, ":", t.accent);
                let e = c.text(e + 2.0, y, text, t.text);
                c.rect(e + 1.0, y + 1.0, 2.0, c.ch - 3.0, t.accent);
            }
            None => {
                let bad = self.msg.starts_with('!');
                let shown = self.msg.trim_start_matches('!').trim();
                let end = c.label(16.0, y, shown, Font::Ui, if bad { t.danger } else { t.text });
                let room = r.w - end - 40.0;
                if room > 80.0 {
                    let keys = c.fit(KEYS, Font::UiSmall, room);
                    c.label_right(r.w - 16.0, y, &keys, Font::UiSmall, t.text3);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::grown;

    /// Food is there from the first tick of a life, and an item that was
    /// eaten grows back over eight ticks from when it returned.
    #[test]
    fn food_is_whole_at_birth_and_grows_after_it_returns() {
        assert!((0..9).all(|tick| grown(true, 0, tick, 0.0) == 1.0));
        assert_eq!((grown(true, 100, 100, 0.0), grown(true, 100, 104, 0.0), grown(true, 100, 120, 0.0)), (0.0, 0.5, 1.0));
        // One that was bitten since is drawn by its bites and not by its age.
        assert_eq!(grown(false, 100, 102, 0.0), 1.0);
        // Its next return is still to come, or never comes.
        assert_eq!(grown(true, u32::MAX, 5, 0.0), 1.0);
    }
}
