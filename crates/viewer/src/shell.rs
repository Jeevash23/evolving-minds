//! The app around the instrument: a sidebar and five screens.
//!
//!   Runs        every run on disk, with progress. Click one to open it.
//!   Run         curves across generations for every seed. Click a curve to
//!               open the nearest replay in the instrument.
//!   Instrument  one generation: world, creature, brain, interventions.
//!   Lineage     the family tree of a seed's last generation.
//!   New run     pick a config, start it, or watch it live.
//!
//! Configs stay files. The app shows them and starts runs from them. It
//! never edits or hides a parameter.
//!
//! Everything is drawn from the theme's tokens, and small state changes
//! (hover, selection, navigation, new values) ease instead of jumping.

use crate::app::{App, Key, Rect};
use crate::data::{self, ConfigInfo, FolderInfo, Label, RunData, RunInfo, Shared, SERIES};
use crate::draw::{alpha, id, mix, rgb, Canvas, Color, Font};
use crate::theme::{self, Theme, DARK, LIGHT};
use crate::tree::{Tree, TRUNK};
use em_engine::runner;
use em_engine::session::{Against, Check, Session};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[path = "grid.rs"]
mod grid;
#[path = "overview.rs"]
mod overview;

const PAD: f32 = 28.0;
const GAP: f32 = 14.0;
const RADIUS: f32 = 3.0;
const CONTROL: f32 = 32.0;
/// Where a screen's title sits. The serif needs a little more room above.
const TITLE_Y: f32 = 13.0;
const SIDE_OPEN: f32 = 220.0;
const SIDE_SHUT: f32 = 64.0;
/// Height of one config in the list of New run.
const CONFIG_ROW: f32 = 50.0;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Screen {
    Runs,
    Run,
    Instrument,
    Lineage,
    Launch,
    /// One sweep on a grid over its axes. Reached from the list of runs.
    Sweep,
}

const NAV: [(Screen, &str, &str); 5] = [(Screen::Runs, "Runs", "F1"), (Screen::Run, "Run", "F2"), (Screen::Instrument, "Instrument", "F3"), (Screen::Lineage, "Lineage", "F4"), (Screen::Launch, "New run", "F5")];

#[derive(Clone)]
enum Click {
    Nav(Screen),
    OpenRun(PathBuf),
    /// A run with one of its seeds chosen.
    OpenSeed(PathBuf, u32),
    Seed(Option<u32>),
    Config(usize),
    Seeds(i32),
    Threads(i32),
    Start,
    Live,
    Stop,
    Resume,
    Plot,
    /// Show one plot of the Overview large, or all of them again.
    Enlarge(Option<usize>),
    TreeAt,
    Theme(bool),
    Fold,
    Pin(PathBuf),
    Rename(PathBuf),
    Note(PathBuf),
    Trash(PathBuf),
    Undo,
    Restore(PathBuf),
    Forever(PathBuf),
    EmptyTrash,
    KeepTrash,
    ShowTrash(bool),
    Group(String),
    Sort(u8),
    Filter,
    /// List the runs of another folder.
    Folder(PathBuf),
    /// Type into the search field of the configs.
    FindConfig,
    AddSeeds(i32),
    AddGo,
    OpenSweep(String),
    Measure(u8),
    TrashSweep(String),
    /// Show the seeds of one cell by the brain parts they need, or the grid.
    Parts(Option<PathBuf>),
    /// Show the tiles of the sweep grid over the generations, or not.
    Curves,
    /// Start or stop comparing tiles of the sweep grid, and choose one.
    Compare,
    Pick(grid::Pick),
    /// Put text on the clipboard.
    Copy(String),
}

/// Parts of a screen that scroll on their own. The mouse wheel moves the
/// one under the mouse. Everything else scrolls with the screen.
#[derive(Clone, Copy, PartialEq)]
enum Pane {
    Seeds,
    Plots,
    Configs,
    File,
}

/// A scrollbar as drawn: where, how much is in view, how much there is,
/// and the pane it belongs to if it is not the whole screen's.
type Bar = (Rect, usize, usize, Option<Pane>);

/// What a text field is editing.
#[derive(Clone, PartialEq)]
enum Field {
    Name(PathBuf),
    Note(PathBuf),
    Filter,
    /// The search field of the configs on New run.
    Configs,
}

struct Edit {
    field: Field,
    text: String,
}

/// One row of the list of runs.
#[derive(Clone)]
enum Row {
    /// A sweep: its name, its cells, and whether it is unfolded.
    Group(String, Vec<Arc<RunInfo>>, bool),
    /// A run. True for a cell shown inside its sweep.
    Run(Arc<RunInfo>, bool),
    /// A folder of more runs, such as a study. It is read when it is opened.
    Folder(FolderInfo),
}

/// What the foraging of a run list is called. It is the one number of the
/// latest generation, and the grid of a sweep has the mean of the last five.
fn last_foraging(eco: bool) -> &'static str {
    if eco { "Foraging, last epoch" } else { "Foraging, last gen" }
}

/// Mean over the seeds of their foraging in the latest generation each has
/// lived, which is what the progress file of a seed holds.
fn foraging(info: &RunInfo) -> Option<f64> {
    let s = info.status.as_ref()?;
    let v: Vec<f64> = s.seeds.iter().map(|p| p.foraging).filter(|f| f.is_finite()).collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// Small action marks: 0 pin, 1 pencil, 2 note, 3 bin, 4 grid, 5 enlarge,
/// 6 put back, 7 folder.
fn glyph(c: &mut Canvas, kind: u8, cx: f32, cy: f32, col: Color) {
    match kind {
        0 => {
            c.disc(cx, cy - 3.0, 4.0, col);
            c.line((cx, cy), (cx, cy + 7.0), 1.6, col);
        }
        1 => {
            c.line((cx - 5.0, cy + 5.0), (cx + 3.0, cy - 3.0), 2.4, col);
            c.line((cx + 4.5, cy - 4.5), (cx + 5.5, cy - 5.5), 2.4, col);
        }
        2 => {
            for k in 0..3 {
                let y = cy - 4.0 + k as f32 * 4.0;
                c.line((cx - 5.0, y), (cx + if k == 2 { 1.0 } else { 5.0 }, y), 1.5, col);
            }
        }
        4 => {
            for (dx, dy) in [(-6.0, -6.0), (1.0, -6.0), (-6.0, 1.0), (1.0, 1.0)] {
                c.outline(cx + dx, cy + dy, 5.0, 5.0, 1.2, 1.4, col);
            }
        }
        7 => {
            c.outline(cx - 7.0, cy - 4.0, 14.0, 10.0, 1.5, 1.4, col);
            c.line((cx - 6.5, cy - 5.5), (cx - 1.0, cy - 5.5), 1.8, col);
        }
        5 | 6 => {
            // Two corners, pointing out or in.
            let k = if kind == 5 { 1.0 } else { -1.0 };
            let far = if kind == 5 { 5.0 } else { 1.5 };
            for s in [-1.0, 1.0] {
                let (x, y) = (cx + s * far, cy - s * far);
                c.line((x, y), (x - s * k * 4.5, y), 1.3, col);
                c.line((x, y), (x, y + s * k * 4.5), 1.3, col);
            }
        }
        _ => {
            c.line((cx - 6.0, cy - 4.5), (cx + 6.0, cy - 4.5), 1.5, col);
            c.line((cx - 2.0, cy - 6.5), (cx + 2.0, cy - 6.5), 1.5, col);
            c.outline(cx - 4.5, cy - 2.5, 9.0, 9.0, 2.0, 1.5, col);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Primary,
    Secondary,
    Danger,
}

pub struct Shell {
    pub root: PathBuf,
    pub shared: Arc<Mutex<Shared>>,
    pub screen: Screen,
    runs: Vec<Arc<RunInfo>>,
    /// Folders beside the listed runs, whether the list is of the folder
    /// asked for by now, and the open run wherever it is.
    folders: Vec<FolderInfo>,
    listed: bool,
    open_info: Option<Arc<RunInfo>>,
    /// Text typed into the search field of the configs.
    find_config: String,
    sweep_error: Option<(String, String)>,
    configs: Vec<Arc<ConfigInfo>>,
    run: Option<Arc<RunData>>,
    tree: Option<Arc<Tree>>,
    pub run_dir: Option<PathBuf>,
    pub seed: Option<u32>,
    pub app: Option<App>,
    /// What the instrument shows: the folder of its seed and the generation.
    /// None for a world watched live.
    place: Option<(PathBuf, u32)>,
    /// Write intervention logs and remember the theme. Off for screenshots.
    pub logging: bool,
    /// A screenshot was asked to rest the mouse somewhere (--hover).
    pub pointing: bool,
    /// Where interventions are logged, if the user chose a place (--log).
    pub log_to: Option<PathBuf>,
    pub dark: bool,
    /// The sidebar folded by hand (true), opened by hand (false), or left
    /// to fold itself when room is short (None).
    pub folded: Option<bool>,
    /// Runs the user just stopped, and when. Shown as stopped at once.
    stopped: Vec<(PathBuf, f32)>,
    /// Scrollbars drawn this frame.
    bars: Vec<Bar>,
    /// The scrollbar being dragged.
    drag: Option<Bar>,
    /// How far each pane is scrolled, and where the panes are this frame.
    pans: [f32; 4],
    panes: Vec<(Rect, Pane)>,
    /// The creature of the lineage tree under the mouse.
    tree_pick: Option<usize>,
    config: usize,
    seeds: u32,
    threads: usize,
    mouse: (f32, f32),
    held: bool,
    hits: Vec<(Rect, Click)>,
    nav_hits: Vec<(Rect, Click)>,
    side: f32,
    span: Rect,
    /// The curve areas of the Overview's plots, as drawn last frame.
    plots: Vec<Rect>,
    /// The one plot of the Overview that is shown large, if any.
    big: Option<usize>,
    scroll: f32,
    /// Text typed into the search field of the list of runs.
    filter: String,
    /// Order of the list: 0 most recent, 1 name, 2 state.
    sort: u8,
    /// Sweeps unfolded in the list.
    open: Vec<String>,
    /// The text field being typed into, and where it was drawn.
    edit: Option<Edit>,
    edit_rect: Rect,
    /// Labels just changed here, until the reader has seen them on disk.
    relabel: Vec<(PathBuf, Label)>,
    /// Runs just moved to the trash, until the reader has noticed.
    gone: Vec<PathBuf>,
    trash: Vec<(PathBuf, String, String)>,
    show_trash: bool,
    /// What was trashed last, one run or the cells of a sweep: where each
    /// went and where it was.
    undo: Vec<(PathBuf, PathBuf)>,
    /// The sweep on the grid screen, the measure its tiles show, and
    /// whether the open run was reached from that grid.
    sweep_name: Option<String>,
    sweep: Option<Arc<data::SweepData>>,
    measure: u8,
    /// Lead with the old verdict on choosing by cue on the sweep grid.
    pub old_verdict: bool,
    from_sweep: bool,
    /// The cell whose seeds are listed by the parts they need, if one is.
    parts: Option<PathBuf>,
    /// The tiles of the grid show curves over the generations.
    curves: bool,
    /// Comparing tiles of the grid, and the one or two chosen so far.
    compare: bool,
    picks: Vec<grid::Pick>,
    offer_undo: bool,
    can_undo: bool,
    /// "Empty trash" was pressed once, and when. It needs a second yes.
    armed: Option<f32>,
    /// The seed of the Overview the keyboard is on, counting "all" as 0,
    /// and the tile of the grid, as a place in `tiles`.
    seed_at: usize,
    tile_at: usize,
    /// Where the grid was scrolled to, and its tile, when a cell was opened.
    left_grid: (f32, usize),
    /// The tiles of the grid as last drawn, with the grid's top as 0.
    tiles: Vec<grid::Target>,
    /// Where the top of the grid is on screen, which moves as it scrolls.
    grid_top: f32,
    /// The row the keyboard is on, and whether the keyboard is in use.
    cursor: usize,
    keyed: bool,
    list: Vec<Row>,
    /// Top and height of each row of the list, and the height in view.
    spans: Vec<(f32, f32)>,
    view_h: f32,
    /// The band of the screen a scrolling list may answer the mouse in.
    view: (f32, f32),
    /// Seeds to add to the open run. 0 while the control is shut.
    add: u32,
    help: bool,
    /// A message and how long it has been showing.
    toast: Option<(String, f32)>,
    /// The tooltip wanted this frame, and how long the mouse has rested.
    tip: Option<(u64, String)>,
    tip_key: u64,
    tip_time: f32,
    entered: bool,
    time: f32,
    pub quit: bool,
}

fn ago(t: std::time::SystemTime) -> String {
    match t.elapsed().map(|d| d.as_secs()).unwrap_or(0) {
        s if s < 90 => format!("{s} s ago"),
        s if s < 5400 => format!("{} min ago", s / 60),
        s if s < 172_800 => format!("{} h ago", s / 3600),
        s => format!("{} d ago", s / 86400),
    }
}

fn num(v: f64, digits: usize) -> String {
    if v.is_nan() {
        "–".into()
    } else {
        format!("{v:.digits$}")
    }
}

/// Break text into lines no wider than `width`.
pub fn wrap(c: &Canvas, text: &str, font: Font, width: f32) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split(' ') {
        let trial = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
        if c.measure(&trial, font) > width && !line.is_empty() {
            lines.push(std::mem::take(&mut line));
            line = word.to_string();
        } else {
            line = trial;
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// Run folders are named "<config name>-<hash>". Split the two.
fn split_name(name: &str) -> (&str, &str) {
    match name.rsplit_once('-') {
        Some((a, b)) if b.len() == 12 && b.chars().all(|ch| ch.is_ascii_hexdigit()) => (a, b),
        _ => (name, ""),
    }
}

impl Shell {
    pub fn new(root: PathBuf, shared: Arc<Mutex<Shared>>) -> Shell {
        Shell {
            root,
            shared,
            screen: Screen::Runs,
            runs: Vec::new(),
            folders: Vec::new(),
            listed: false,
            open_info: None,
            find_config: String::new(),
            sweep_error: None,
            configs: Vec::new(),
            run: None,
            tree: None,
            run_dir: None,
            seed: None,
            app: None,
            place: None,
            logging: true,
            pointing: false,
            log_to: None,
            dark: true,
            folded: None,
            stopped: Vec::new(),
            bars: Vec::new(),
            drag: None,
            pans: [0.0; 4],
            panes: Vec::new(),
            tree_pick: None,
            config: 0,
            seeds: 0,
            threads: 0,
            mouse: (-1.0, -1.0),
            held: false,
            hits: Vec::new(),
            nav_hits: Vec::new(),
            side: SIDE_OPEN,
            span: Rect { x: 0.0, y: 0.0, w: 1.0, h: 1.0 },
            plots: Vec::new(),
            big: None,
            scroll: 0.0,
            filter: String::new(),
            sort: 0,
            open: Vec::new(),
            edit: None,
            edit_rect: Rect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 },
            relabel: Vec::new(),
            gone: Vec::new(),
            trash: Vec::new(),
            show_trash: false,
            undo: Vec::new(),
            sweep_name: None,
            sweep: None,
            measure: 0,
            old_verdict: false,
            from_sweep: false,
            curves: false,
            parts: None,
            compare: false,
            picks: Vec::new(),
            offer_undo: false,
            can_undo: false,
            armed: None,
            seed_at: 0,
            tile_at: 0,
            left_grid: (0.0, 0),
            tiles: Vec::new(),
            grid_top: 0.0,
            cursor: 0,
            keyed: false,
            list: Vec::new(),
            spans: Vec::new(),
            view_h: 0.0,
            view: (f32::MIN, f32::MAX),
            add: 0,
            help: false,
            toast: None,
            tip: None,
            tip_key: 0,
            tip_time: 0.0,
            entered: false,
            time: 0.0,
            quit: false,
        }
    }

    pub fn theme(&self) -> Theme {
        Theme::named(self.dark)
    }

    /// Take what the background reader found, and tell it what is wanted.
    pub fn sync(&mut self) {
        let mut s = self.shared.lock().unwrap();
        self.listed = s.listed.as_ref() == Some(&data::listed_dir(&self.root));
        // A list of the folder that was open before is not shown as this one's.
        self.runs = if self.listed { s.runs.clone() } else { Vec::new() };
        self.folders = if self.listed { s.folders.clone() } else { Vec::new() };
        self.configs = s.configs.clone();
        self.trash = if self.listed { s.trash.clone() } else { Vec::new() };
        self.open_info = s.info.clone();
        self.sweep_error = s.sweep_error.clone();
        let runs = &self.runs;
        let open = &self.open_info;
        self.relabel.retain(|(d, l)| runs.iter().chain(open).any(|r| r.dir == *d && r.label != *l));
        self.gone.retain(|d| runs.iter().any(|r| r.dir == *d));
        s.want_run = self.run_dir.clone();
        // The run comes first, because it says which seed the tree is of.
        self.run = s.run.clone().filter(|r| Some(&r.dir) == self.run_dir.as_ref());
        s.want_tree = (self.screen == Screen::Lineage).then(|| self.run_dir.clone().zip(self.tree_seed())).flatten();
        self.tree = s.tree.clone().filter(|t| Some(&t.dir) == self.run_dir.as_ref() && Some(t.seed) == self.tree_seed());
        s.want_sweep = self.sweep_name.clone().filter(|_| self.screen == Screen::Sweep);
        self.sweep = s.sweep.clone().filter(|w| Some(&w.name) == self.sweep_name.as_ref());
    }

    fn tree_seed(&self) -> Option<u32> {
        self.seed.or_else(|| self.run.as_ref().and_then(|r| r.seeds.first().map(|s| s.seed)))
    }

    /// A run by its folder: one of the list, or the open one.
    fn known(&self, dir: &Path) -> Option<Arc<RunInfo>> {
        self.runs.iter().chain(&self.open_info).find(|r| r.dir == dir).cloned()
    }

    fn info(&self) -> Option<Arc<RunInfo>> {
        self.known(self.run_dir.as_ref()?)
    }

    /// Whether the runs at hand are those of the folder asked for.
    pub fn listed(&self) -> bool {
        self.listed
    }

    /// List the runs of another folder. The open run stays open.
    fn list_folder(&mut self, dir: PathBuf) {
        let base = data::runs_dir(&self.root);
        data::list_folder((dir != base).then_some(dir));
        self.sync();
        self.filter.clear();
        self.cursor = 0;
        self.scroll = 0.0;
        self.sweep_name = None;
        self.show_trash = false;
        self.undo.clear();
        self.entered = true;
    }

    /// The folder above the listed one, if there is one to go back to.
    fn folder_above(&self) -> Option<PathBuf> {
        let here = data::listed_dir(&self.root);
        if here == data::runs_dir(&self.root) { None } else { here.parent().map(Path::to_path_buf) }
    }

    fn go(&mut self, screen: Screen) {
        if self.screen != screen {
            self.entered = true;
        }
        self.screen = screen;
        self.plots.clear();
        self.scroll = 0.0;
        self.pans = [0.0; 4];
    }

    /// Go to a screen from the sidebar or an F key. A screen that is about
    /// one run opens the most recent run if none is open, and the
    /// instrument opens the latest generation of that run if it has nothing
    /// to show, or shows another run.
    fn nav(&mut self, screen: Screen) -> Result<String, String> {
        let needs_run = !matches!(screen, Screen::Runs | Screen::Launch);
        let mut note = String::new();
        if needs_run && self.run_dir.is_none() && !(screen == Screen::Instrument && self.app.is_some()) {
            match self.runs.iter().find(|r| r.error.is_none()).map(|r| r.dir.clone()) {
                Some(dir) => {
                    note = format!("Opened the most recent run, {}", split_name(&dir.file_name().unwrap_or_default().to_string_lossy()).0);
                    self.open_run(dir);
                }
                None if !self.folders.is_empty() => return Err("No run is listed in this folder. Open one of its folders, or go back up, and choose a run".into()),
                None => {
                    self.go(Screen::Launch);
                    return Ok("There are no runs yet. Pick a config here and start one".into());
                }
            }
        }
        if screen == Screen::Instrument && (self.app.is_none() || self.shows_another_run()) {
            return self.open_latest();
        }
        self.go(screen);
        Ok(note)
    }

    /// Whether the instrument holds a run other than the open one.
    fn shows_another_run(&self) -> bool {
        let shown = self.place.as_ref().and_then(|p| p.0.parent()).filter(|d| d.join("manifest.json").is_file());
        shown.zip(self.run_dir.as_deref()).is_some_and(|(a, b)| a != b)
    }

    /// Open the latest generation the open run kept, which for a finished
    /// run is its final population: of the chosen seed if it has one, or
    /// else of the first seed that does.
    pub fn open_latest(&mut self) -> Result<String, String> {
        let dir = self.run_dir.clone().ok_or("no run open")?;
        let mut seeds: Vec<PathBuf> = std::fs::read_dir(&dir).map(|d| d.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("seed-"))).collect()).unwrap_or_default();
        seeds.sort();
        if let Some(sd) = self.seed {
            let want = runner::seed_dir(&dir, sd);
            seeds.sort_by_key(|p| *p != want);
        }
        for seed in seeds {
            let (replays, checkpoints) = data::kept(&seed);
            if let Some(&last) = data::moments(&replays, &checkpoints).last() {
                return self.open_moment(&seed, last);
            }
        }
        self.go(Screen::Run);
        Err("This run has kept no generation to look at yet. The first comes with its first checkpoint. Watch live on New run shows a world at once".into())
    }

    /// Open one generation of a seed, from its replay or its checkpoint, and
    /// say what it is.
    fn open_moment(&mut self, seed_dir: &Path, (gen, relived): (u32, bool)) -> Result<String, String> {
        let number = |s: &Session| format!("Seed {}, {} {}", s.run.seed, if s.run.eco.is_some() { "epoch" } else { "generation" }, s.run.gen);
        if !relived {
            self.open_replay(&em_engine::store::replay_path(seed_dir, gen))?;
            return Ok(format!("{}, from its replay", number(&self.app.as_ref().unwrap().s)));
        }
        let run = seed_dir.parent().ok_or("this seed is in no run folder")?;
        let seed = seed_dir.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("seed-")?.parse().ok()).ok_or("this is not the folder of a seed")?;
        self.open_checkpoint(run, seed, Some(gen))?;
        let s = &self.app.as_ref().unwrap().s;
        let how = match s.check() {
            Check::Relived(Against::Same) => "Its survivors, bites and foraging are those in the log of the run",
            Check::Relived(Against::Differs) => return Err(format!("{}, relived from its checkpoint, is not the life the run logged", number(s))),
            Check::Relived(Against::NotLogged) => "The log ends before it, so there is nothing to check it against",
            Check::Relived(Against::NoLog) => "The log of this seed cannot be read, so it is not checked",
            Check::Relived(Against::OtherBackend) => "The run was made on a graphics card, so it is not checked",
            _ => "It is not checked",
        };
        Ok(format!("{}, relived from its checkpoint. {how}", number(s)))
    }

    /// Open the population of a checkpoint and live that generation again.
    /// Without a generation it is the latest checkpoint of the seed.
    pub fn open_checkpoint(&mut self, run: &Path, seed: u32, gen: Option<u32>) -> Result<(), String> {
        let dir = runner::seed_dir(run, seed);
        let gen = gen.or_else(|| data::kept(&dir).1.last().copied()).ok_or(format!("seed {seed} has no checkpoint yet"))?;
        let path = em_engine::store::checkpoint_path(&dir, gen);
        let log = self.log_to.clone().or_else(|| self.logging.then(|| PathBuf::from(format!("{}.interventions.jsonl", path.display()))));
        let session = Session::from_checkpoint(run, seed, Some(gen), log)?;
        self.seed = Some(seed);
        self.run_dir = Some(run.to_path_buf());
        self.app = Some(self.furnish(App::new(session)));
        self.place = Some((dir, gen));
        self.go(Screen::Instrument);
        Ok(())
    }

    /// The label of a run as it stands now, counting a change made a
    /// moment ago that the reader has not seen yet.
    fn label(&self, info: &RunInfo) -> Label {
        self.relabel.iter().find(|(d, _)| *d == info.dir).map_or_else(|| info.label.clone(), |(_, l)| l.clone())
    }

    fn set_label(&mut self, dir: &Path, change: impl FnOnce(&mut Label)) -> Result<(), String> {
        let info = self.known(dir).ok_or("that run is no longer there")?;
        let mut label = self.label(&info);
        change(&mut label);
        data::write_label(dir, &label)?;
        self.relabel.retain(|(d, _)| d != dir);
        self.relabel.push((dir.to_path_buf(), label));
        Ok(())
    }

    /// Start typing a run's name or note.
    fn begin(&mut self, dir: PathBuf, name: bool) -> Result<String, String> {
        let info = self.known(&dir).ok_or("that run is no longer there")?;
        let label = self.label(&info);
        self.edit = Some(if name { Edit { text: data::title(&info.name, &label).to_string(), field: Field::Name(dir) } } else { Edit { text: label.note, field: Field::Note(dir) } });
        Ok(String::new())
    }

    /// Keep what was typed.
    fn commit(&mut self) {
        let Some(e) = self.edit.take() else { return };
        let text = e.text.trim().to_string();
        let done = match e.field {
            Field::Filter => {
                self.filter = text;
                return;
            }
            Field::Configs => {
                self.find_config = text;
                return;
            }
            Field::Name(dir) => {
                // The plain folder name is what an unnamed run shows anyway.
                let plain = dir.file_name().map(|n| split_name(&n.to_string_lossy()).0.to_string()).unwrap_or_default();
                let text = if text == plain { String::new() } else { text };
                self.set_label(&dir, |l| l.name = text).map(|_| "Renamed. The folder on disk keeps its name")
            }
            Field::Note(dir) => self.set_label(&dir, |l| l.note = text).map(|_| "Note saved"),
        };
        match done {
            Ok(m) => self.say(m),
            Err(e) => self.say(format!("! {e}")),
        }
    }

    fn reload_trash(&mut self) {
        self.trash = data::list_trash(&self.root);
        self.shared.lock().unwrap().trash = self.trash.clone();
    }

    fn to_trash(&mut self, dir: PathBuf) -> Result<String, String> {
        let info = self.known(&dir).ok_or("that run is no longer there")?;
        if info.active {
            return Err("This run is at work. Stop it first, then move it to the trash".into());
        }
        let name = data::title(&info.name, &self.label(&info)).to_string();
        let to = data::trash_run(&dir)?;
        self.gone.push(dir.clone());
        self.undo = vec![(to, dir.clone())];
        self.offer_undo = true;
        if self.run_dir.as_ref() == Some(&dir) {
            self.run_dir = None;
            self.go(Screen::Runs);
        }
        self.reload_trash();
        Ok(format!("Moved {name} to the trash"))
    }

    fn empty_trash(&mut self) -> Result<String, String> {
        if self.armed.take().is_none() {
            self.armed = Some(self.time);
            return Ok(String::new());
        }
        let all = self.trash.clone();
        for (path, ..) in &all {
            data::delete_for_good(path)?;
        }
        self.undo.clear();
        self.reload_trash();
        Ok(format!("Deleted {} for good", if all.len() == 1 { "1 run".to_string() } else { format!("{} runs", all.len()) }))
    }

    fn add_seeds(&mut self) -> Result<String, String> {
        let info = self.info().ok_or("no run open")?;
        let (first, n) = (info.last_seed + 1, self.add.max(1));
        let beside = info.dir.parent().map_or_else(|| self.runs_root(), Path::to_path_buf);
        let args = vec!["run".to_string(), info.dir.join("config.yaml").display().to_string(), "--seeds".into(), format!("{first}..{}", first + n), "--out".into(), beside.display().to_string(), "--quiet".into()];
        let how = data::start_job(&self.root, &info.unit, &args)?;
        self.add = 0;
        Ok(format!("Adding {} in the background, from seed {first}{how}", if n == 1 { "1 seed".to_string() } else { format!("{n} seeds") }))
    }

    /// The list of runs as rows: pinned first, sweeps gathered, filtered
    /// and in the chosen order.
    fn rows(&self) -> Vec<Row> {
        let q = self.filter.trim().to_lowercase();
        let mut runs: Vec<(Arc<RunInfo>, Label)> = self.runs.iter().filter(|r| !self.gone.contains(&r.dir)).map(|r| (r.clone(), self.label(r))).collect();
        if !q.is_empty() {
            runs.retain(|(r, l)| format!("{} {} {} {} {}", r.name, l.name, l.note, r.arch, r.sweep.as_ref().map_or("", |s| s.1.as_str())).to_lowercase().contains(&q));
        }
        let rank = |r: &RunInfo| if r.error.is_some() { 3 } else if r.complete() { 2 } else if r.active { 0 } else { 1 };
        let sort = self.sort;
        runs.sort_by(|(a, la), (b, lb)| {
            lb.pinned.cmp(&la.pinned).then_with(|| match sort {
                1 => data::title(&a.name, la).to_lowercase().cmp(&data::title(&b.name, lb).to_lowercase()),
                2 => rank(a).cmp(&rank(b)).then(b.modified.cmp(&a.modified)),
                _ => b.modified.cmp(&a.modified),
            })
        });
        let mut out = Vec::new();
        let mut seen: Vec<&str> = Vec::new();
        for (r, l) in &runs {
            match &r.sweep {
                // A pinned cell stands by itself at the top.
                Some((name, _)) if !l.pinned => {
                    if seen.contains(&name.as_str()) {
                        continue;
                    }
                    seen.push(name);
                    let mut cells: Vec<Arc<RunInfo>> = runs.iter().filter(|(x, xl)| !xl.pinned && x.sweep.as_ref().is_some_and(|s| s.0 == *name)).map(|(x, _)| x.clone()).collect();
                    // In the order the sweep goes through them, as its strip
                    // of squares has them, unless they are asked for by state.
                    if sort != 2 {
                        cells.sort_by_key(|x| x.sweep_at);
                    }
                    let open = !q.is_empty() || self.open.contains(name);
                    out.push(Row::Group(name.clone(), cells.clone(), open));
                    if open {
                        out.extend(cells.into_iter().map(|x| Row::Run(x, true)));
                    }
                }
                _ => out.push(Row::Run(r.clone(), false)),
            }
        }
        // Folders of more runs, set among them by date or name. One that
        // was found to hold no run is left out, and links that lead nowhere
        // come last.
        let (there, gone): (Vec<&FolderInfo>, Vec<&FolderInfo>) = self.folders.iter().filter(|f| f.runs != Some(0) && (q.is_empty() || f.name.to_lowercase().contains(&q))).partition(|f| f.gone.is_none());
        for f in there {
            let at = |row: &Row| -> std::cmp::Ordering {
                let (name, when, pinned) = match row {
                    Row::Group(name, cells, _) => (name.clone(), cells.iter().map(|x| x.modified).max(), false),
                    Row::Run(_, true) => return std::cmp::Ordering::Less,
                    Row::Run(r, _) => {
                        let l = self.label(r);
                        (data::title(&r.name, &l).to_string(), Some(r.modified), l.pinned)
                    }
                    Row::Folder(g) => (g.name.clone(), Some(g.modified), false),
                };
                if pinned {
                    return std::cmp::Ordering::Less;
                }
                match sort {
                    1 => name.to_lowercase().cmp(&f.name.to_lowercase()),
                    2 => std::cmp::Ordering::Less,
                    _ => Some(f.modified).cmp(&when),
                }
            };
            let place = out.iter().position(|row| at(row) == std::cmp::Ordering::Greater).unwrap_or(out.len());
            out.insert(place, Row::Folder(f.clone()));
        }
        out.extend(gone.into_iter().cloned().map(Row::Folder));
        out
    }

    /// Press keys from a script, for screenshots: names such as enter, esc,
    /// up, down, left, right, pgup, pgdn, space and delete, or text to type (an underscore is a space).
    pub fn script(&mut self, keys: &str) {
        for word in keys.split_whitespace() {
            match word {
                "enter" => self.key(Key::Enter, false, false),
                "esc" => self.key(Key::Esc, false, false),
                "up" => self.key(Key::Up, false, false),
                "down" => self.key(Key::Down, false, false),
                "left" => self.key(Key::Left, false, false),
                "right" => self.key(Key::Right, false, false),
                "space" => self.key(Key::Char(' '), false, false),
                "delete" => self.key(Key::Delete, false, false),
                "pgup" => self.key(Key::PageUp, false, false),
                "pgdn" => self.key(Key::PageDown, false, false),
                "backspace" => self.key(Key::Backspace, false, false),
                _ => word.chars().for_each(|ch| self.key(Key::Char(if ch == '_' { ' ' } else { ch }), false, false)),
            }
        }
    }

    pub fn say(&mut self, msg: impl Into<String>) {
        let msg = msg.into();
        self.can_undo = false;
        if !msg.is_empty() {
            self.toast = Some((msg, 0.0));
        }
    }

    /// Give a freshly opened instrument the choices kept between sessions.
    fn furnish(&self, mut app: App) -> App {
        if self.logging {
            app.persist = true;
            app.three_d = theme::load_flag("view3d");
        }
        app
    }

    pub fn open_run(&mut self, dir: PathBuf) {
        if self.run_dir.as_ref() != Some(&dir) {
            self.seed = None;
            self.big = None;
        }
        self.run_dir = Some(dir);
        self.go(Screen::Run);
    }

    pub fn open_replay(&mut self, path: &Path) -> Result<(), String> {
        let log = self.log_to.clone().or_else(|| self.logging.then(|| PathBuf::from(format!("{}.interventions.jsonl", path.display()))));
        let session = Session::from_replay(path, log)?;
        self.seed = Some(session.run.seed);
        self.run_dir = path.ancestors().nth(3).filter(|d| d.join("manifest.json").is_file()).map(Path::to_path_buf).or(self.run_dir.take());
        self.app = Some(self.furnish(App::new(session)));
        let gen = self.app.as_ref().unwrap().s.run.gen;
        self.place = path.ancestors().nth(2).map(|d| (d.to_path_buf(), gen));
        self.go(Screen::Instrument);
        Ok(())
    }

    pub fn open_live(&mut self, cfg: em_engine::Config, seed: u32) -> Result<(), String> {
        let log = self.log_to.clone().or_else(|| self.logging.then(|| self.root.join("live-interventions.jsonl")));
        self.app = Some(self.furnish(App::new(Session::live(cfg, seed, log)?)));
        self.place = None;
        self.go(Screen::Instrument);
        Ok(())
    }

    /// Move to the generation before or after this one that the seed kept, in
    /// a replay or a checkpoint.
    fn step_moment(&mut self, step: i32) {
        let Some((dir, gen)) = self.place.clone() else { return };
        let (replays, checkpoints) = data::kept(&dir);
        let all = data::moments(&replays, &checkpoints);
        let to = if step < 0 { all.iter().rev().find(|m| m.0 < gen) } else { all.iter().find(|m| m.0 > gen) };
        let said = match to {
            Some(&m) => self.open_moment(&dir, m),
            None => Ok("This seed kept no more generations that way".to_string()),
        };
        self.say(said.unwrap_or_else(|e| format!("! {e}")));
    }

    /// Fold the sidebar to icons, or open it again.
    pub fn fold(&mut self) {
        let now = self.side < (SIDE_OPEN + SIDE_SHUT) * 0.5;
        self.folded = Some(!now);
        if self.logging {
            theme::save_sidebar(!now);
        }
    }

    /// State of a run for display. A run the user just stopped is shown as
    /// stopped straight away, although its files changed seconds ago.
    fn state(&self, t: &Theme, info: &RunInfo) -> (&'static str, Color) {
        if !info.complete() && self.stopped.iter().any(|(d, at)| *d == info.dir && self.time - at < 15.0) {
            return ("Stopped", t.warning);
        }
        Self::state_of(t, info)
    }

    pub fn set_theme(&mut self, dark: bool) {
        if self.dark != dark {
            self.dark = dark;
            if self.logging {
                theme::save_choice(dark);
            }
        }
    }

    fn act(&mut self, click: Click) {
        let result: Result<String, String> = match click {
            Click::Nav(s) => {
                if s == Screen::Runs {
                    self.show_trash = false;
                }
                self.nav(s)
            }
            Click::Pin(dir) => {
                let mut now = false;
                self.set_label(&dir, |l| {
                    l.pinned = !l.pinned;
                    now = l.pinned;
                })
                .map(|_| if now { "Pinned to the top of the list" } else { "Unpinned" }.to_string())
            }
            Click::Rename(dir) => self.begin(dir, true),
            Click::Note(dir) => self.begin(dir, false),
            Click::Trash(dir) => self.to_trash(dir),
            Click::Undo => {
                let all = std::mem::take(&mut self.undo);
                let mut done = if all.is_empty() { Err("nothing to undo".to_string()) } else { Ok("Put back".to_string()) };
                for (trashed, dir) in all {
                    match data::restore_run(&trashed) {
                        Ok(_) => self.gone.retain(|d| *d != dir),
                        Err(e) => done = Err(e),
                    }
                }
                self.reload_trash();
                done
            }
            Click::OpenSweep(name) => {
                self.open_sweep(name);
                Ok(String::new())
            }
            Click::Measure(k) => {
                if self.measure != k {
                    self.picks.clear();
                }
                self.measure = k;
                self.parts = None;
                Ok(String::new())
            }
            Click::TrashSweep(name) => self.sweep_to_trash(name),
            Click::Parts(dir) => {
                (self.parts, self.compare) = (dir, false);
                self.picks.clear();
                // Going back lands on the cell that was opened.
                let grid = std::mem::take(&mut self.left_grid);
                if self.parts.is_some() {
                    self.left_grid = (self.scroll, self.tile_at);
                    (self.scroll, self.tile_at) = (0.0, 0);
                } else {
                    (self.scroll, self.tile_at) = grid;
                }
                self.entered = true;
                Ok(String::new())
            }
            Click::Curves => {
                self.curves = !self.curves;
                self.scroll = 0.0;
                Ok(String::new())
            }
            Click::Compare => {
                self.compare = !self.compare;
                self.picks.clear();
                Ok(String::new())
            }
            Click::Pick(pick) => {
                // A second click on a chosen tile lets it go. A third tile
                // takes the place of the first.
                match self.picks.iter().position(|p| *p == pick) {
                    Some(i) => drop(self.picks.remove(i)),
                    None => {
                        if self.picks.len() == 2 {
                            self.picks.remove(0);
                        }
                        self.picks.push(pick);
                    }
                }
                Ok(String::new())
            }
            Click::Restore(path) => data::restore_run(&path).map(|_| {
                self.reload_trash();
                "Restored. It is back among the runs".to_string()
            }),
            Click::Forever(path) => data::delete_for_good(&path).map(|_| {
                self.reload_trash();
                "Deleted for good".to_string()
            }),
            Click::EmptyTrash => self.empty_trash(),
            Click::KeepTrash => {
                self.armed = None;
                Ok(String::new())
            }
            Click::ShowTrash(on) => {
                self.show_trash = on;
                self.armed = None;
                self.scroll = 0.0;
                self.entered = true;
                self.reload_trash();
                Ok(String::new())
            }
            Click::Group(name) => {
                match self.open.iter().position(|n| *n == name) {
                    Some(i) => drop(self.open.remove(i)),
                    None => self.open.push(name),
                }
                Ok(String::new())
            }
            Click::Sort(k) => {
                self.sort = k;
                Ok(String::new())
            }
            Click::Filter => {
                self.edit = Some(Edit { field: Field::Filter, text: self.filter.clone() });
                Ok(String::new())
            }
            Click::Folder(dir) => {
                self.list_folder(dir);
                Ok(String::new())
            }
            Click::FindConfig => {
                self.edit = Some(Edit { field: Field::Configs, text: self.find_config.clone() });
                Ok(String::new())
            }
            Click::AddSeeds(d) => {
                self.add = if self.add == 0 { 2 } else { (self.add as i32 + d).clamp(1, 99) as u32 };
                Ok(String::new())
            }
            Click::AddGo => self.add_seeds(),
            Click::OpenRun(dir) => {
                self.from_sweep = self.screen == Screen::Sweep;
                self.open_run(dir);
                Ok(String::new())
            }
            Click::OpenSeed(dir, seed) => {
                self.from_sweep = self.screen == Screen::Sweep;
                self.open_run(dir);
                self.seed = Some(seed);
                // Its row is brought into view. The pane stops at its end.
                self.pans[Pane::Seeds as usize] = ((seed as f32 - 6.0) * overview::SEED_ROW).max(0.0);
                Ok(String::new())
            }
            Click::Seed(s) => {
                self.seed = s;
                Ok(String::new())
            }
            Click::Config(i) => {
                self.config = i;
                self.seeds = 0;
                self.pans[Pane::File as usize] = 0.0;
                Ok(String::new())
            }
            Click::Seeds(d) => {
                let base = self.launch_seeds() as i32;
                self.seeds = (base + d).clamp(1, 999) as u32;
                Ok(String::new())
            }
            Click::Threads(d) => {
                let max = std::thread::available_parallelism().map_or(1, |n| n.get()) as i32;
                self.threads = (self.threads as i32 + d).clamp(0, max) as usize;
                Ok(String::new())
            }
            Click::Start => self.start(),
            Click::Live => match self.configs.get(self.config).map(|c| c.parsed.clone()) {
                Some(Ok(cfg)) => self.open_live(cfg, 0).map(|_| String::new()),
                Some(Err(e)) => Err(e),
                None => Err("no config chosen".into()),
            },
            Click::Stop => match self.info() {
                Some(i) => {
                    self.stopped.push((i.dir.clone(), self.time));
                    // A run inside a sweep has no job of its own. Stop the sweep.
                    match data::sweep_unit(&self.root, &i.dir) {
                        Some(unit) => data::stop_job(&unit).map(|_| "Stopped the whole sweep this run belongs to. Start the sweep again to carry on".to_string()),
                        None => data::stop_job(&i.unit).map(|_| "Stopped. It can be resumed from its last checkpoint".to_string()),
                    }
                }
                None => Err("no run open".into()),
            },
            Click::Fold => {
                self.fold();
                Ok(String::new())
            }
            Click::Resume => match self.info() {
                // Said here, because a job that is refused later says it to nobody.
                Some(i) => runner::resumable(&i.dir).and_then(|_| data::start_job(&self.root, &i.unit, &["resume".into(), i.dir.display().to_string(), "--quiet".into()])).map(|how| format!("Resumed in the background{how}")),
                None => Err("no run open".into()),
            },
            Click::Plot | Click::TreeAt => self.open_nearest(),
            Click::Copy(text) => {
                // A screenshot has no window, and so no clipboard.
                if self.logging && !data::copy_wayland(&text) {
                    miniquad::window::clipboard_set(&text);
                }
                Ok("Copied. Paste it into a terminal".into())
            }
            Click::Enlarge(k) => {
                self.big = k;
                self.pans[Pane::Plots as usize] = 0.0;
                Ok(String::new())
            }
            Click::Theme(dark) => {
                self.set_theme(dark);
                Ok(String::new())
            }
        };
        match result {
            Ok(m) => {
                self.say(m);
                self.can_undo = std::mem::take(&mut self.offer_undo);
            }
            Err(e) => self.say(format!("! {e}")),
        }
    }

    /// Where runs live, with links resolved.
    fn runs_root(&self) -> PathBuf {
        let p = data::runs_dir(&self.root);
        p.canonicalize().unwrap_or(p)
    }

    /// A path as a person would write it, with the home folder as ~.
    fn tidy(p: &Path) -> String {
        let s = p.display().to_string();
        match std::env::var("HOME") {
            Ok(home) if !home.is_empty() && s.starts_with(&home) => format!("~{}", &s[home.len()..]),
            _ => s,
        }
    }

    fn launch_seeds(&self) -> u32 {
        if self.seeds > 0 {
            return self.seeds;
        }
        let Some(info) = self.configs.get(self.config) else { return 1 };
        match &info.sweep {
            Some(Ok(sw)) => sw.seeds,
            _ => info.parsed.as_ref().map_or(1, |c| c.seeds),
        }
    }

    fn start(&mut self) -> Result<String, String> {
        let info = self.configs.get(self.config).ok_or("no config chosen")?.clone();
        if let Some(sweep) = &info.sweep {
            let sweep = sweep.clone()?;
            let mut args = vec!["sweep".to_string(), info.path.display().to_string(), "--out".into(), self.runs_root().display().to_string(), "--seeds".into(), self.launch_seeds().to_string(), "--quiet".into()];
            if self.threads > 0 {
                args.extend(["--threads".to_string(), self.threads.to_string()]);
            }
            let how = data::start_job(&self.root, &runner::job_name("sweep", &em_engine::sweep::manifest_path(&self.runs_root(), &sweep.name)), &args)?;
            self.list_folder(data::runs_dir(&self.root));
            self.screen = Screen::Runs;
            return Ok(format!("Sweep started in the background: {} runs. Each cell appears here as its own run{how}", sweep.cells.len() * self.launch_seeds() as usize));
        }
        let cfg = info.parsed.clone()?;
        let dir = runner::run_dir(&self.runs_root(), &cfg);
        let mut args = vec!["run".to_string(), info.path.display().to_string(), "--out".into(), self.runs_root().display().to_string(), "--seeds".into(), self.launch_seeds().to_string(), "--quiet".into()];
        if self.threads > 0 {
            args.extend(["--threads".to_string(), self.threads.to_string()]);
        }
        let how = data::start_job(&self.root, &runner::job_name("", &dir), &args)?;
        self.list_folder(data::runs_dir(&self.root));
        self.open_run(dir);
        Ok(format!("Started in the background. It keeps going if this window is closed{how}"))
    }

    /// Generation under the mouse on the Overview. Every plot has its own
    /// generation axis.
    fn hover_gen(&self, generations: usize) -> Option<usize> {
        let (mx, my) = (self.mouse.0 - self.side, self.mouse.1);
        let span = *self.plots.iter().find(|p| p.has(mx, my))?;
        Some((((mx - span.x) / span.w) * (generations.max(2) - 1) as f32).round() as usize)
    }

    /// Generation or epoch under the mouse on the lineage screen.
    fn hover_step(&self, tree: &Tree) -> Option<usize> {
        let (mx, my) = (self.mouse.0 - self.side, self.mouse.1);
        if !self.span.has(mx, my) {
            return None;
        }
        let (first, last) = Self::tree_span(tree);
        let at = first + (mx - self.span.x) / self.span.w * (last - first);
        // An epoch is a stretch of the axis, a generation a point on it.
        let step = if tree.eco { at.floor() } else { at.round() };
        Some((step.max(0.0) as usize).min(tree.generations.saturating_sub(1)))
    }

    /// The part of the axis the lineage screen shows. It starts a little
    /// before the common ancestor, because everything earlier is a single
    /// line. Without one it starts before the oldest founder, which in an
    /// ecological run may be a newcomer born late.
    fn tree_span(tree: &Tree) -> (f32, f32) {
        let first = {
            let from = tree.common_ancestor.map_or_else(|| tree.nodes.iter().filter(|n| n.parent < 0).map(|n| n.from).fold(f32::MAX, f32::min), |a| a.at);
            (from.floor() - ((tree.end() - from) / 6.0).floor().max(2.0)).max(0.0)
        };
        (first, tree.end().max(first + 1.0))
    }

    fn open_nearest(&mut self) -> Result<String, String> {
        let run = self.run.clone().ok_or("the run is still loading")?;
        let tree = if self.screen == Screen::Lineage { self.tree.clone() } else { None };
        let g = match &tree {
            Some(t) => self.hover_step(t),
            None => self.hover_gen(run.generations),
        }
        .ok_or("point at a generation")? as i64;
        // The tree ends with the last generation lived, and one checkpoint
        // holds the generation after it.
        let ends = tree.as_ref().map_or(u32::MAX, |t| t.generations as u32);
        let moments = |d: &data::SeedData| data::moments(&d.replays, &d.checkpoints).into_iter().filter(|m| m.0 < ends).collect::<Vec<_>>();
        let kept = |d: &data::SeedData| !moments(d).is_empty();
        let seed = self.tree_seed().and_then(|s| run.seeds.iter().find(|d| d.seed == s && kept(d))).or_else(|| run.seeds.iter().find(|d| kept(d))).ok_or("this run has no replay and no checkpoint yet")?;
        let moments = moments(seed);
        let seed_dir = runner::seed_dir(&run.dir, seed.seed);
        let step = if self.info().is_some_and(|i| i.eco) { "epoch" } else { "generation" };
        // A creature picked in the lineage tree: open the nearest generation
        // and select the member of its line that lived in that generation.
        if let Some((tree, pick)) = tree.as_ref().zip(self.tree_pick) {
            let node = &tree.nodes[pick];
            // How far a moment lies from the part of its life picked here.
            let gap = |at: f32| (node.from - at).max(at - node.at).max(0.0);
            let moment = *moments.iter().min_by(|&&(a, _), &&(b, _)| gap(a as f32).total_cmp(&gap(b as f32)).then((a as i64 - g).abs().cmp(&(b as i64 - g).abs()))).unwrap();
            let near = moment.0;
            let at = near as f32;
            let lived = |n: &crate::tree::TreeNode| if tree.eco { n.from <= at && at < n.at } else { n.at == at };
            // Its ancestor in that generation, or else one of its descendants.
            let up = |mut k: usize, stop: &dyn Fn(usize) -> bool| loop {
                if stop(k) {
                    return Some(k);
                }
                if tree.nodes[k].parent < 0 {
                    return None;
                }
                k = tree.nodes[k].parent as usize;
            };
            let member = up(pick, &|k| lived(&tree.nodes[k])).or_else(|| (0..tree.nodes.len()).filter(|&i| lived(&tree.nodes[i])).find(|&i| up(i, &|k| k == pick).is_some()));
            let (from, id) = (node.from, node.id);
            self.open_moment(&seed_dir, moment)?;
            // A replay is one of the run, and a checkpoint is lived again.
            let how = if moment.1 { format!("{} {near}, relived from its checkpoint", if tree.eco { "Epoch" } else { "Generation" }) } else { format!("The replay of {step} {near}") };
            let app = self.app.as_mut().unwrap();
            let slot = member.and_then(|m| match &app.s.run.eco {
                // Slots are filled again in an ecological run, so look the creature up.
                Some(eco) => eco.ids.iter().position(|&i| i == tree.nodes[m].id),
                None => Some(tree.nodes[m].slot as usize),
            });
            let Some((slot, m)) = slot.zip(member) else { return Ok(format!("{how}, the nearest one kept. This line has no member there")) };
            let _ = app.command(&format!("select {slot}"));
            let _ = app.command("view follow");
            let who = if tree.nodes[m].id == id { "the creature you picked" } else if at < from { "the ancestor of the creature you picked, in the nearest generation kept" } else { "a descendant of the creature you picked, in the nearest generation kept" };
            return Ok(format!("{how}, slot {slot}: {who}"));
        }
        let nearest = *moments.iter().min_by_key(|m| ((m.0 as i64 - g).abs(), m.1)).unwrap();
        self.open_moment(&seed_dir, nearest)
    }

    // ---- input ----

    pub fn update(&mut self, dt: f32) {
        self.time += dt;
        if let Some(t) = &mut self.toast {
            t.1 += dt;
            if t.1 > if self.can_undo { 9.0 } else { 4.2 } {
                self.toast = None;
                self.can_undo = false;
            }
        }
        if let Some(app) = &mut self.app {
            if self.screen == Screen::Instrument {
                app.update(dt);
            } else {
                app.playing = false;
            }
            if app.quit {
                self.quit = true;
            }
        }
    }

    /// Keys of the list of runs and of the trash. True if the key was used.
    fn runs_key(&mut self, key: Key) -> bool {
        if self.show_trash {
            match key {
                Key::Esc | Key::Backspace | Key::Char('t') => self.act(Click::ShowTrash(false)),
                Key::Delete if self.armed.is_none() && !self.trash.is_empty() => self.act(Click::EmptyTrash),
                Key::Char('y') if self.armed.is_some() => self.act(Click::EmptyTrash),
                Key::Char('n') if self.armed.is_some() => self.armed = None,
                Key::Up => self.scroll = (self.scroll - 68.0).max(0.0),
                Key::Down => self.scroll += 68.0,
                _ => return false,
            }
            return true;
        }
        // The rows as they stand now, not as last drawn.
        self.list = self.rows();
        let row = self.list.get(self.cursor).cloned().filter(|_| self.keyed);
        let dir = match &row {
            Some(Row::Run(info, _)) => Some(info.dir.clone()),
            _ => None,
        };
        match key {
            Key::Up | Key::Down => {
                if self.keyed {
                    self.cursor = if matches!(key, Key::Up) { self.cursor.saturating_sub(1) } else { (self.cursor + 1).min(self.list.len().saturating_sub(1)) };
                }
                self.keyed = true;
                // Keep the row in view.
                if let Some(&(y, hh)) = self.spans.get(self.cursor) {
                    if y < self.scroll {
                        self.scroll = y;
                    } else if y + hh > self.scroll + self.view_h {
                        self.scroll = y + hh - self.view_h;
                    }
                }
            }
            Key::Enter => match row {
                Some(Row::Group(name, ..)) => self.act(Click::Group(name)),
                Some(Row::Run(info, _)) if info.error.is_none() => self.act(Click::OpenRun(info.dir.clone())),
                Some(Row::Folder(f)) if f.gone.is_none() => self.act(Click::Folder(f.dir)),
                _ => return false,
            },
            Key::Char('/') => self.act(Click::Filter),
            Key::Char('s') => self.act(Click::Sort((self.sort + 1) % 3)),
            Key::Char('t') => self.act(Click::ShowTrash(true)),
            Key::Char('u') => self.act(Click::Undo),
            Key::Esc if !self.filter.is_empty() => self.filter.clear(),
            Key::Esc | Key::Backspace => match self.folder_above() {
                Some(up) => self.act(Click::Folder(up)),
                None => return false,
            },
            Key::Char('r') | Key::Char('n') | Key::Char('p') | Key::Delete => match dir {
                Some(dir) => self.act(match key {
                    Key::Char('r') => Click::Rename(dir),
                    Key::Char('n') => Click::Note(dir),
                    Key::Char('p') => Click::Pin(dir),
                    _ => Click::Trash(dir),
                }),
                None => match (&row, key) {
                    (Some(Row::Group(name, ..)), Key::Delete) => self.act(Click::TrashSweep(name.clone())),
                    (Some(Row::Folder(_)), _) => self.say("That is a folder of runs. Open it with Enter and choose one of them"),
                    (Some(Row::Group(..)), _) => self.say("That is a whole sweep. Unfold it with Enter and choose one of its cells, or press g for its grid"),
                    _ => self.say("Choose a run with the up and down keys first"),
                },
            },
            Key::Char('g') => match row {
                Some(Row::Group(name, ..)) => self.act(Click::OpenSweep(name)),
                Some(Row::Run(info, _)) if info.sweep.is_some() => self.act(Click::OpenSweep(info.sweep.as_ref().unwrap().0.clone())),
                _ => self.say("Choose a sweep with the up and down keys first. Its grid shows every cell over the sweep's axes"),
            },
            _ => return false,
        }
        true
    }

    pub fn key(&mut self, key: Key, shift: bool, ctrl: bool) {
        if std::mem::take(&mut self.help) {
            return;
        }
        // A text field takes every key while it is open.
        if self.edit.is_some() {
            match key {
                Key::Enter => self.commit(),
                Key::Esc => {
                    match self.edit.take().map(|e| e.field) {
                        Some(Field::Filter) => self.filter.clear(),
                        Some(Field::Configs) => {
                            self.find_config.clear();
                            self.reveal(Pane::Configs, self.config as f32 * CONFIG_ROW, CONFIG_ROW);
                        }
                        _ => {}
                    }
                }
                Key::Char(ch) if !ctrl => {
                    let e = self.edit.as_mut().unwrap();
                    if e.text.chars().count() < 120 {
                        e.text.push(ch);
                    }
                }
                Key::Backspace => drop(self.edit.as_mut().unwrap().text.pop()),
                _ => {}
            }
            if let Some(e) = self.edit.as_ref().filter(|e| e.field == Field::Filter) {
                self.filter = e.text.clone();
                self.scroll = 0.0;
                self.cursor = 0;
            }
            if let Some(e) = self.edit.as_ref().filter(|e| e.field == Field::Configs) {
                self.find_config = e.text.clone();
                self.pans[Pane::Configs as usize] = 0.0;
                // The first that matches is chosen, so Enter and w act on what is seen.
                let shown = self.found_configs();
                if !shown.contains(&self.config) {
                    if let Some(&first) = shown.first() {
                        self.act(Click::Config(first));
                    }
                }
            }
            return;
        }
        match key {
            Key::F(n @ 1..=5) => {
                let (screen, ..) = NAV[n as usize - 1];
                return self.act(Click::Nav(screen));
            }
            Key::F(6) => return self.set_theme(!self.dark),
            Key::F(7) => return self.fold(),
            Key::PageUp if self.screen == Screen::Instrument => return self.step_moment(-1),
            Key::PageDown if self.screen == Screen::Instrument => return self.step_moment(1),
            _ => {}
        }
        let typing = self.screen == Screen::Instrument && self.app.as_ref().is_some_and(App::typing);
        if matches!(key, Key::Char('?')) && !typing {
            self.help = true;
            return;
        }
        if self.screen == Screen::Instrument {
            if let Some(app) = &mut self.app {
                return app.key(key, shift, ctrl);
            }
        }
        if (self.screen == Screen::Runs && self.runs_key(key)) || (self.screen == Screen::Run && self.run_key(key)) || (self.screen == Screen::Sweep && self.sweep_key(key)) || (self.screen == Screen::Launch && self.launch_key(key)) {
            return;
        }
        match key {
            Key::Char('q') => self.quit = true,
            Key::Esc | Key::Backspace => {
                if self.screen != Screen::Runs {
                    // A run opened from a sweep's grid goes back to the grid.
                    let back = match self.screen {
                        Screen::Lineage => Screen::Run,
                        Screen::Run if self.from_sweep && self.sweep_name.is_some() => Screen::Sweep,
                        _ => Screen::Runs,
                    };
                    self.go(back);
                }
            }
            Key::Up => self.scroll = (self.scroll - 1.0).max(0.0),
            Key::Down => self.scroll += 1.0,
            _ => {}
        }
    }

    pub fn wheel(&mut self, dy: f32) {
        if self.screen == Screen::Instrument {
            if let Some(app) = &mut self.app {
                return app.wheel(dy);
            }
        }
        let (mx, my) = (self.mouse.0 - self.side, self.mouse.1);
        let at = match self.panes.iter().find(|p| p.0.has(mx, my)) {
            Some(&(_, pane)) => &mut self.pans[pane as usize],
            None => &mut self.scroll,
        };
        *at = (*at - dy.signum() * 84.0).max(0.0);
    }

    /// Put the middle of a scrollbar's thumb under the mouse.
    fn drag_to(&mut self, bar: Bar, y: f32) {
        let (r, visible, total, pane) = bar;
        let f = ((y - r.y) / r.h).clamp(0.0, 1.0);
        let to = (f * total as f32 - visible as f32 * 0.5).round().clamp(0.0, (total - visible) as f32);
        match pane {
            Some(p) => self.pans[p as usize] = to,
            None => self.scroll = to,
        }
    }

    pub fn mouse_move(&mut self, x: f32, y: f32) {
        self.mouse = (x, y);
        self.keyed = false;
        if let Some(bar) = self.drag {
            return self.drag_to(bar, y);
        }
        if self.screen == Screen::Instrument {
            if let Some(app) = &mut self.app {
                app.mouse_move(x - self.side, y);
            }
        }
    }

    pub fn mouse_up(&mut self) {
        self.held = false;
        self.drag = None;
        if let Some(app) = &mut self.app {
            app.mouse_up();
        }
    }

    pub fn mouse_down(&mut self, x: f32, y: f32) {
        self.mouse = (x, y);
        self.held = true;
        if std::mem::take(&mut self.help) {
            return;
        }
        // A click outside an open text field keeps what was typed.
        if self.edit.is_some() {
            if self.edit_rect.has(x - self.side, y) {
                return;
            }
            self.commit();
        }
        if let Some(c) = self.nav_hits.iter().find(|h| h.0.has(x, y)).map(|h| h.1.clone()) {
            return self.act(c);
        }
        if x < self.side {
            return;
        }
        if let Some(bar) = self.bars.iter().find(|b| b.0.has(x - self.side, y)).copied() {
            self.drag = Some(bar);
            return self.drag_to(bar, y);
        }
        if let Some(c) = self.hits.iter().rev().find(|h| h.0.has(x - self.side, y)).map(|h| h.1.clone()) {
            return self.act(c);
        }
        if self.screen == Screen::Instrument {
            if let Some(app) = &mut self.app {
                app.mouse_down(x - self.side, y);
            }
        }
    }

    // ---- widgets ----

    /// Is the mouse over this rectangle of the current screen?
    fn hot(&self, r: Rect) -> bool {
        self.mouse.0 >= self.side && r.has(self.mouse.0 - self.side, self.mouse.1) && self.mouse.1 >= self.view.0 && self.mouse.1 <= self.view.1
    }

    /// Ask for a tooltip while the mouse rests here.
    fn hint(&mut self, key: u64, text: &str) {
        self.tip = Some((key, text.to_string()));
    }

    #[allow(clippy::too_many_arguments)]
    fn button(&mut self, c: &mut Canvas, x: f32, y: f32, width: Option<f32>, label: &str, click: Click, kind: Kind, enabled: bool) -> f32 {
        let t = c.t;
        let w = width.unwrap_or_else(|| c.measure(label, Font::UiBold) + 30.0);
        let r = Rect { x, y, w, h: CONTROL };
        let hot = enabled && self.hot(r);
        let key = id(label, ((x as u64) << 20) ^ ((y as u64) << 4) ^ self.screen as u64);
        let k = c.anim(key, if hot { 1.0 } else { 0.0 });
        let p = c.ease(key ^ 0x51, if hot && self.held { 1.0 } else { 0.0 }, 0.07);
        let (fill, line, ink) = if !enabled {
            (t.surface, Some(t.border), t.text3)
        } else {
            match kind {
                Kind::Primary => (mix(t.accent, t.text2, 0.35 * k + 0.2 * p), None, t.on_accent),
                Kind::Secondary => (mix(t.surface, t.hover, k), Some(mix(t.border_strong, t.text3, 0.4 * k)), t.text),
                Kind::Danger => (mix(t.surface, t.danger, 0.09 + 0.10 * k + 0.08 * p), Some(mix(t.border, t.danger, 0.55)), t.danger),
            }
        };
        // A pressed button sinks a little.
        c.round(x + p, y + p, w - 2.0 * p, CONTROL - 2.0 * p, RADIUS, fill);
        if let Some(line) = line {
            c.outline(x + p, y + p, w - 2.0 * p, CONTROL - 2.0 * p, RADIUS, 1.0, line);
        }
        c.label_mid(x + w * 0.5, y + (CONTROL - c.ch) * 0.5, label, Font::UiBold, ink);
        if enabled {
            self.hits.push((r, click));
        }
        x + w
    }

    /// A small square button with a mark on it, and a tooltip.
    #[allow(clippy::too_many_arguments)]
    fn tool(&mut self, c: &mut Canvas, x: f32, y: f32, kind: u8, click: Click, tip: &str, on: bool, salt: u64) {
        let t = c.t;
        let r = Rect { x, y, w: 28.0, h: 28.0 };
        let hot = self.hot(r);
        let key = id(tip, salt);
        let k = c.anim(key, if hot { 1.0 } else { 0.0 });
        c.round(x, y, 28.0, 28.0, RADIUS, alpha(t.text3, 0.18 * k));
        let col = if kind == 3 { mix(t.text3, t.danger, k) } else if on { t.accent } else { mix(t.text3, t.text, k) };
        glyph(c, kind, x + 14.0, y + 14.0, col);
        if hot {
            self.hint(key, tip);
        }
        self.hits.push((r, click));
    }

    /// The four things to do with a run, as a row of small buttons that
    /// ends at `right`. Returns where the row starts.
    fn tools(&mut self, c: &mut Canvas, right: f32, y: f32, info: &RunInfo, label: &Label, salt: u64) -> f32 {
        let dir = &info.dir;
        let x = right - 4.0 * 30.0;
        self.tool(c, x, y, 0, Click::Pin(dir.clone()), if label.pinned { "Unpin  (p)" } else { "Pin to the top  (p)" }, label.pinned, salt);
        self.tool(c, x + 30.0, y, 1, Click::Rename(dir.clone()), "Rename  (r)", false, salt);
        self.tool(c, x + 60.0, y, 2, Click::Note(dir.clone()), if label.note.is_empty() { "Add a note  (n)" } else { "Edit the note  (n)" }, !label.note.is_empty(), salt);
        self.tool(c, x + 90.0, y, 3, Click::Trash(dir.clone()), "Move to the trash  (Delete)", false, salt);
        x
    }

    /// A one-line text field. While active it shows a caret and takes
    /// the keyboard.
    fn field(&mut self, c: &mut Canvas, r: Rect, text: &str, ghost: &str, active: bool) {
        let t = c.t;
        c.round(r.x, r.y, r.w, r.h, RADIUS, if active { t.bg } else { t.surface });
        c.outline(r.x, r.y, r.w, r.h, RADIUS, if active { 1.5 } else { 1.0 }, if active { t.accent } else { t.border_strong });
        // A text too long for the field shows its end.
        let mut shown = text;
        while !shown.is_empty() && c.measure(shown, Font::Ui) > r.w - 26.0 {
            shown = &shown[shown.chars().next().map_or(1, |ch| ch.len_utf8())..];
        }
        let ty = r.y + (r.h - c.ch) * 0.5;
        if text.is_empty() {
            c.label(r.x + 12.0, ty, &c.fit(ghost, Font::Ui, r.w - 24.0), Font::Ui, t.text3);
        }
        c.label(r.x + 12.0, ty, shown, Font::Ui, t.text);
        if active {
            let end = r.x + 12.0 + c.measure(shown, Font::Ui);
            if c.dt <= 0.0 || (self.time * 1.5).fract() < 0.6 {
                c.rect(end + 1.0, r.y + 7.0, 1.5, r.h - 14.0, t.accent);
            }
            c.moving = true;
            self.edit_rect = r;
        }
    }

    /// Clicks added since `from` answer only inside a band of the screen:
    /// the part of a scrolling list that is in view.
    fn clamp_hits(&mut self, from: usize, y0: f32, y1: f32) {
        for (r, click) in self.hits.split_off(from) {
            let (a, b) = (r.y.max(y0), (r.y + r.h).min(y1));
            if b > a {
                self.hits.push((Rect { y: a, h: b - a, ..r }, click));
            }
        }
    }

    /// A thin scrollbar beside a list, shown only when the list is longer
    /// than its space. The thumb glides as the list moves.
    #[allow(clippy::too_many_arguments)]
    fn scrollbar(&mut self, c: &mut Canvas, x: f32, y: f32, h: f32, first: usize, visible: usize, total: usize) {
        self.pane_bar(c, x, y, h, first, visible, total, None);
    }

    /// Open a pane: a part of the screen, `content` tall inside, that
    /// scrolls on its own. Draws its scrollbar at `bar` and clips to it.
    /// Returns where the content starts and the hits there were before it.
    /// Close it with `end_pane`.
    fn begin_pane(&mut self, c: &mut Canvas, pane: Pane, r: Rect, content: f32, bar: f32) -> (f32, usize) {
        let most = (content - r.h).max(0.0);
        let at = self.pans[pane as usize].clamp(0.0, most);
        self.pans[pane as usize] = at;
        let at = c.ease(id("pane", pane as u64), at, 0.14).round();
        self.pane_bar(c, bar, r.y, r.h, at.min(most) as usize, r.h as usize, content.ceil() as usize, Some(pane));
        self.panes.push((r, pane));
        c.clip(r.x, r.y, r.w, r.h);
        self.view = (r.y, r.y + r.h);
        (r.y - at, self.hits.len())
    }

    fn end_pane(&mut self, c: &mut Canvas, r: Rect, from: usize) {
        self.clamp_hits(from, r.y, r.y + r.h);
        self.view = (f32::MIN, f32::MAX);
        c.unclip();
    }

    /// Scroll a pane so that a row of it is in view.
    fn reveal(&mut self, pane: Pane, y: f32, h: f32) {
        let view = self.panes.iter().find(|p| p.1 == pane).map_or(0.0, |p| p.0.h);
        let at = &mut self.pans[pane as usize];
        *at = at.min(y).max(y + h - view).max(0.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn pane_bar(&mut self, c: &mut Canvas, x: f32, y: f32, h: f32, first: usize, visible: usize, total: usize, pane: Option<Pane>) {
        if total <= visible || h < 40.0 {
            return;
        }
        let t = c.t;
        let size = (h * visible as f32 / total as f32).max(28.0);
        let at = c.anim(id("scroll", (x as u64) << 8 | self.screen as u64), (h - size) * first as f32 / (total - visible) as f32);
        // Easy to grab: the bar answers to a wider strip than it shows, and
        // thickens under the mouse or while dragged.
        let grab = Rect { x: x - 6.0, y, w: 16.0, h };
        let live = self.hot(grab) || self.drag.is_some_and(|d| d.0.x == grab.x);
        let k = c.anim(id("scrollhot", (x as u64) << 8 | self.screen as u64), if live { 1.0 } else { 0.0 });
        let wide = 2.0 + 3.0 * k;
        c.rect(x - (wide - 2.0) * 0.5, y, wide, h, alpha(t.text3, 0.12 + 0.08 * k));
        c.rect(x - (wide - 2.0) * 0.5, y + at, wide, size, alpha(t.text, 0.45 + 0.3 * k));
        self.bars.push((grab, visible, total, pane));
    }

    /// A small state mark: a dot and the state in capitals. Returns the x
    /// after it.
    fn pill(&self, c: &mut Canvas, x: f32, y: f32, text: &str, col: Color) -> f32 {
        let h = 22.0;
        let word = text.to_uppercase();
        let w = c.measure(&word, Font::MonoSmall) + 22.0;
        c.disc(x + 4.0, y + h * 0.5, 3.0, col);
        c.label(x + 13.0, y + (h - c.line_h(Font::MonoSmall)) * 0.5, &word, Font::MonoSmall, col);
        x + w
    }

    /// A progress bar that eases to its value.
    #[allow(clippy::too_many_arguments)]
    fn progress(&self, c: &mut Canvas, key: u64, x: f32, y: f32, w: f32, frac: f32, col: Color) {
        let t = c.t;
        let f = c.ease(key, frac.clamp(0.0, 1.0), 0.35);
        c.rect(x, y + 2.0, w, 1.0, t.border_strong);
        if f > 0.0 {
            c.rect(x, y + 1.0, (w * f).max(2.0), 3.0, col);
        }
    }

    /// The title block at the top of a screen. Returns where content starts.
    fn header(&self, c: &mut Canvas, title: &str, sub: &str, room: f32) -> f32 {
        let t = c.t;
        c.label(PAD, TITLE_Y, &c.fit(title, Font::Title, room), Font::Title, t.text);
        c.label(PAD, 54.0, &c.fit(sub, Font::Ui, room), Font::Ui, t.text2);
        88.0
    }

    /// An intentional empty or loading state in the middle of an area.
    fn blank(&self, c: &mut Canvas, r: Rect, title: &str, text: &str) {
        let t = c.t;
        let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.42);
        // Company on an empty screen.
        crate::critter::mascot(c, (cx, cy - 44.0), 40.0, crate::critter::Species::Loop, t.lineage(5), self.time);
        c.moving = true;
        c.label_mid(cx, cy, title, Font::UiBold, t.text);
        for (i, line) in wrap(c, text, Font::Ui, (r.w - 80.0).min(520.0)).iter().enumerate() {
            c.label_mid(cx, cy + 24.0 + i as f32 * 20.0, line, Font::Ui, t.text2);
        }
    }

    /// Navigation icons, drawn on a 16 by 16 grid with one stroke weight.
    fn icon(&self, c: &mut Canvas, screen: Screen, x: f32, y: f32, col: Color) {
        let w = 1.5;
        let soft = alpha(col, 0.45);
        match screen {
            // A stack of run cards. A sweep's grid sits under the runs.
            Screen::Runs | Screen::Sweep => {
                c.outline(x + 3.0, y + 0.5, 10.0, 4.0, 1.5, w, soft);
                c.outline(x + 1.5, y + 4.0, 13.0, 5.0, 2.0, w, alpha(col, 0.7));
                c.outline(x, y + 8.5, 16.0, 7.0, 2.5, w, col);
                c.disc(x + 4.0, y + 12.0, 1.3, col);
            }
            // A curve over axes, ending on a point.
            Screen::Run => {
                c.line((x + 1.0, y + 1.0), (x + 1.0, y + 15.0), w, soft);
                c.line((x + 1.0, y + 15.0), (x + 15.5, y + 15.0), w, soft);
                let p = [(3.5, 11.5), (6.5, 7.5), (9.5, 9.5), (13.5, 3.5)];
                for k in 1..p.len() {
                    c.line((x + p[k - 1].0, y + p[k - 1].1), (x + p[k].0, y + p[k].1), w + 0.2, col);
                }
                c.disc(x + 13.5, y + 3.5, 2.0, col);
            }
            // A creature seen through a lens: eye, pupil and cross-hairs.
            Screen::Instrument => {
                c.ring(x + 8.0, y + 8.0, 6.0, w, col);
                c.disc(x + 8.0, y + 8.0, 2.1, col);
                for (dx, dy) in [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)] {
                    c.line((x + 8.0 + dx * 6.0, y + 8.0 + dy * 6.0), (x + 8.0 + dx * 8.2, y + 8.0 + dy * 8.2), w, soft);
                }
            }
            // A family tree: one ancestor, three descendants.
            Screen::Lineage => {
                c.line((x + 3.0, y + 8.0), (x + 7.5, y + 8.0), w, soft);
                for ty in [2.5, 8.0, 13.5] {
                    c.line((x + 7.5, y + 8.0), (x + 12.5, y + ty), w, soft);
                    c.disc(x + 13.0, y + ty, 2.0, col);
                }
                c.disc(x + 3.0, y + 8.0, 2.6, col);
            }
            // Start something new.
            Screen::Launch => {
                c.ring(x + 8.0, y + 8.0, 7.2, w, col);
                c.round(x + 7.2, y + 4.2, 1.6, 7.6, 0.8, col);
                c.round(x + 4.2, y + 7.2, 7.6, 1.6, 0.8, col);
            }
        }
    }

    fn sun(&self, c: &mut Canvas, x: f32, y: f32, col: Color) {
        c.disc(x + 8.0, y + 8.0, 3.2, col);
        for k in 0..8 {
            let (s, co) = (k as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
            c.line((x + 8.0 + co * 5.2, y + 8.0 + s * 5.2), (x + 8.0 + co * 7.2, y + 8.0 + s * 7.2), 1.4, col);
        }
    }

    fn moon(&self, c: &mut Canvas, x: f32, y: f32, col: Color, back: Color) {
        c.disc(x + 8.0, y + 8.0, 5.6, col);
        c.disc(x + 10.8, y + 5.8, 4.6, back);
    }

    // ---- drawing ----

    pub fn draw(&mut self, c: &mut Canvas, w: f32, h: f32) {
        c.prims.clear();
        c.moving = false;
        c.opacity = 1.0;
        c.ox = 0.0;
        c.oy = 0.0;
        let k = c.ease(id("theme", 0), if self.dark { 0.0 } else { 1.0 }, 0.22);
        c.t = Theme::blend(&DARK, &LIGHT, k);
        self.sync();
        let inst = self.screen == Screen::Instrument && self.app.is_some();
        self.help |= self.app.as_mut().is_some_and(|a| std::mem::take(&mut a.want_help));
        // The sidebar keeps its shape on every screen. It folds only by hand
        // (the chevron, or Ctrl+B) or when the window is narrow.
        let shut = w < 900.0 || self.folded.unwrap_or(w < 1100.0);
        self.side = c.ease(id("side", 0), if shut { SIDE_SHUT } else { SIDE_OPEN }, 0.2).round();
        let cw = (w - self.side).max(320.0);
        self.hits.clear();
        self.bars.clear();
        self.panes.clear();
        self.tip = None;
        if std::mem::take(&mut self.entered) {
            c.set(id("enter", 0), 0.0);
        }
        let enter = c.ease(id("enter", 0), 1.0, 0.2);
        c.ox = self.side;
        c.opacity = enter;
        if inst {
            self.app.as_mut().unwrap().draw(c, cw, h);
        } else {
            c.oy = (1.0 - enter) * 10.0;
            match self.screen {
                Screen::Runs => self.draw_runs(c, cw, h),
                Screen::Run => self.draw_run(c, cw, h),
                Screen::Lineage => self.draw_lineage(c, cw, h),
                Screen::Launch => self.draw_launch(c, cw, h),
                Screen::Sweep => self.draw_sweep(c, cw, h),
                Screen::Instrument => {
                    self.header(c, "Instrument", "One generation: world, creature, brain, interventions", cw - 2.0 * PAD);
                    self.blank(c, Rect { x: 0.0, y: 88.0, w: cw, h: h - 88.0 }, "Nothing open yet", "The instrument shows one generation of one seed. Open the final population of a run, or pick a generation by clicking a curve in Overview.");
                    let bw = 230.0;
                    self.button(c, cw * 0.5 - bw * 0.5, 88.0 + (h - 88.0) * 0.42 + 78.0, Some(bw), "Open the latest generation", Click::Nav(Screen::Instrument), Kind::Primary, true);
                }
            }
            c.oy = 0.0;
        }
        c.opacity = 1.0;
        c.ox = 0.0;
        self.draw_sidebar(c, h);
        self.draw_toast(c, w, h);
        self.draw_tip(c, w, h);
        if self.help {
            self.draw_help(c, w, h);
        }
    }

    fn draw_sidebar(&mut self, c: &mut Canvas, h: f32) {
        let t = c.t;
        self.nav_hits.clear();
        let sw = self.side;
        // How open the sidebar is: 0 icons only, 1 full.
        let open = ((sw - SIDE_SHUT) / (SIDE_OPEN - SIDE_SHUT)).clamp(0.0, 1.0);
        c.rect(0.0, 0.0, sw, h, t.chrome);
        c.rect(sw - 1.0, 0.0, 1.0, h, t.border);

        // The mark, shown when the sidebar is folded: a cell seen from above,
        // an ink ring with the one red point inside it.
        c.opacity = 1.0 - open;
        c.ring(32.0, 32.0, 10.0, 1.6, t.text);
        c.disc(35.5, 29.0, 3.2, t.mark);
        // The name, set in the serif, when it is open.
        c.opacity = open;
        c.label(22.0, 14.0, "Evolving Minds", Font::Brand, t.text);
        c.label(23.0, 42.0, "ARTIFICIAL LIFE ENGINE", Font::MonoSmall, t.text3);
        c.opacity = 1.0;
        // Fold and unfold: a chevron when open, the mark itself when folded.
        let fold = if open > 0.5 { Rect { x: sw - 36.0, y: 20.0, w: 24.0, h: 24.0 } } else { Rect { x: 14.0, y: 14.0, w: 36.0, h: 36.0 } };
        let over = fold.has(self.mouse.0, self.mouse.1);
        if open > 0.5 {
            let k = c.anim(id("fold", 0), if over { 1.0 } else { 0.0 });
            c.round(fold.x, fold.y, fold.w, fold.h, RADIUS, alpha(t.hover, k));
            let (mx, my) = (fold.x + 12.0, fold.y + 12.0);
            let ink = mix(t.text3, t.text, k);
            c.line((mx + 2.5, my - 4.5), (mx - 2.0, my), 1.6, ink);
            c.line((mx - 2.0, my), (mx + 2.5, my + 4.5), 1.6, ink);
        }
        if over {
            self.hint(id("fold", 1), if open > 0.5 { "Fold the sidebar  (Ctrl+B)" } else { "Open the sidebar  (Ctrl+B)" });
        }
        self.nav_hits.push((fold, Click::Fold));

        // Two groups. The first is about all runs. The second is about the
        // run that is open, and carries its name. Nothing is ever greyed
        // out: an item that needs a run opens the most recent one.
        let row = 38.0;
        let step = row + 4.0;
        let group = 78.0 + 2.0 * step + 12.0;
        let items: [(Screen, &str, &str, f32); 5] = [
            (Screen::Runs, "All runs", "F1", 78.0),
            (Screen::Launch, "New run", "F5", 78.0 + step),
            (Screen::Run, "Overview", "F2", group + 34.0),
            (Screen::Lineage, "Lineage", "F4", group + 34.0 + step),
            (Screen::Instrument, "Instrument", "F3", group + 34.0 + 2.0 * step),
        ];
        let run_name = self.run_dir.as_ref().and_then(|d| d.file_name()).map(|n| split_name(&n.to_string_lossy()).0.to_string());
        c.rect(18.0, group, sw - 36.0, 1.0, t.border);
        c.opacity = open;
        match &run_name {
            Some(name) => {
                c.label(22.0, group + 11.0, &c.fit(&name.to_uppercase(), Font::MonoSmall, sw - 44.0), Font::MonoSmall, t.text2);
            }
            None => {
                c.label(22.0, group + 11.0, "MOST RECENT RUN", Font::MonoSmall, t.text3);
            }
        }
        c.opacity = 1.0;
        let at = items.iter().position(|n| n.0 == self.screen).unwrap_or(0);
        let hy = c.anim(id("nav", 0), items[at].3);
        c.round(10.0, hy, sw - 20.0, row, RADIUS, t.selected);
        c.rect(10.0, hy + 9.0, 2.0, row - 18.0, t.accent);
        for (i, (screen, label, key, y)) in items.into_iter().enumerate() {
            let r = Rect { x: 10.0, y, w: sw - 20.0, h: row };
            let here = self.screen == screen;
            let over = r.has(self.mouse.0, self.mouse.1);
            let k = c.anim(id("navh", i as u64), if over && !here { 1.0 } else { 0.0 });
            if k > 0.01 {
                c.round(r.x, r.y, r.w, r.h, RADIUS, alpha(t.hover, k));
            }
            let ink = if here { t.text } else { mix(t.text2, t.text, k) };
            self.icon(c, screen, 24.0, y + 11.0, if here { t.accent } else { ink });
            c.opacity = open;
            c.label(52.0, y + (row - c.ch) * 0.5, label, if here { Font::UiBold } else { Font::Ui }, ink);
            c.label_right(sw - 22.0, y + (row - c.ch) * 0.5, key, Font::MonoSmall, t.text3);
            c.opacity = 1.0;
            if over {
                // Say what a click will do when it is not obvious.
                let needs_run = !matches!(screen, Screen::Runs | Screen::Launch);
                let what = if needs_run && self.run_dir.is_none() {
                    format!("{label} of the most recent run  ({key})")
                } else if screen == Screen::Instrument && (self.app.is_none() || self.shows_another_run()) {
                    format!("Open the latest generation this run kept  ({key})")
                } else if open < 0.5 {
                    format!("{label}  ({key})")
                } else {
                    String::new()
                };
                if !what.is_empty() {
                    self.hint(id("navtip", i as u64), &what);
                }
            }
            self.nav_hits.push((r, Click::Nav(screen)));
        }
        // What the instrument is showing, under its item.
        if let (Some(app), true) = (&self.app, open > 0.6) {
            c.opacity = (open - 0.6) / 0.4;
            let what = format!("seed {} · {} {}", app.s.run.seed, if app.s.run.eco.is_some() { "epoch" } else { "generation" }, app.s.run.gen);
            c.label(52.0, items[4].3 + row + 2.0, &c.fit(&what, Font::UiSmall, sw - 70.0), Font::UiSmall, t.text3);
            c.opacity = 1.0;
        }

        // Background jobs.
        let running = self.runs.iter().filter(|r| r.active).count();
        let jy = h - 96.0;
        if running > 0 {
            let pulse = 0.5 + 0.5 * (self.time * 3.2).sin();
            c.disc(32.0, jy + 8.0, 4.0 + 4.0 * pulse, alpha(t.success, 0.28 * (1.0 - pulse)));
            c.disc(32.0, jy + 8.0, 4.0, t.success);
            c.moving = true;
        } else {
            c.ring(32.0, jy + 8.0, 4.0, 1.4, t.text3);
        }
        c.opacity = open;
        let text = if running > 0 { format!("{running} running") } else { "No runs active".to_string() };
        c.label(52.0, jy, &text, Font::Ui, if running > 0 { t.text } else { t.text2 });
        c.label(52.0, jy + 18.0, &format!("{} listed", self.runs.len()), Font::UiSmall, t.text3);
        c.opacity = 1.0;
        if (Rect { x: 10.0, y: jy - 6.0, w: sw - 20.0, h: 44.0 }).has(self.mouse.0, self.mouse.1) && open < 0.5 {
            self.hint(id("jobs", 0), &format!("{text}, {} listed", self.runs.len()));
        }

        // Theme switch: a sliding thumb between sun and moon.
        let ty = h - 46.0;
        let thumb = c.anim(id("thumb", 0), if self.dark { 1.0 } else { 0.0 });
        if open > 0.5 {
            let (tx, tw) = (18.0, 76.0);
            c.outline(tx, ty, tw, 30.0, RADIUS, 1.0, t.border_strong);
            c.round(tx + 3.0 + thumb * 38.0, ty + 3.0, 32.0, 24.0, 2.0, t.selected);
            self.sun(c, tx + 11.0, ty + 7.0, if self.dark { t.text3 } else { t.text });
            self.moon(c, tx + 49.0, ty + 7.0, if self.dark { t.text } else { t.text3 }, if self.dark { t.selected } else { t.chrome });
            for (k, dark) in [false, true].into_iter().enumerate() {
                self.nav_hits.push((Rect { x: tx + k as f32 * 38.0, y: ty, w: 38.0, h: 30.0 }, Click::Theme(dark)));
            }
            c.opacity = open;
            c.label(tx + tw + 12.0, ty + (30.0 - c.ch) * 0.5, if self.dark { "Dark" } else { "Light" }, Font::UiSmall, t.text3);
            c.opacity = 1.0;
            if (Rect { x: tx, y: ty, w: tw, h: 30.0 }).has(self.mouse.0, self.mouse.1) {
                self.hint(id("theme", 1), "Light or dark  (F6)");
            }
        } else {
            let r = Rect { x: 16.0, y: ty, w: 32.0, h: 30.0 };
            let over = r.has(self.mouse.0, self.mouse.1);
            let k = c.anim(id("themeh", 0), if over { 1.0 } else { 0.0 });
            c.round(r.x, r.y, r.w, r.h, RADIUS, alpha(t.hover, k));
            if self.dark {
                self.moon(c, 24.0, ty + 7.0, t.text2, mix(t.chrome, t.hover, k));
            } else {
                self.sun(c, 24.0, ty + 7.0, t.text2);
            }
            self.nav_hits.push((r, Click::Theme(!self.dark)));
            if over {
                self.hint(id("theme", 1), "Switch theme  (F6)");
            }
        }
    }

    fn draw_toast(&mut self, c: &mut Canvas, w: f32, h: f32) {
        let Some((msg, age)) = self.toast.clone() else { return };
        let t = c.t;
        let bad = msg.starts_with('!');
        let text = msg.trim_start_matches('!').trim();
        let life = if self.can_undo { 9.0 } else { 4.2 };
        // In quickly, out gently. A screenshot shows it fully.
        let k = if c.dt <= 0.0 { 1.0 } else { (age / 0.16).min(1.0) * ((life - age) / 0.35).clamp(0.0, 1.0) };
        let k = k * k * (3.0 - 2.0 * k);
        let room = w - self.side - 2.0 * PAD;
        let undo = if self.can_undo { c.measure("Undo", Font::UiBold) + 34.0 } else { 0.0 };
        let shown = c.fit(text, Font::Ui, room - 60.0 - undo);
        let bw = c.measure(&shown, Font::Ui) + 52.0 + undo;
        let (bx, by) = (self.side + (w - self.side - bw) * 0.5, h - 64.0 + (1.0 - k) * 12.0);
        c.opacity = k;
        c.round(bx, by, bw, 40.0, RADIUS, t.surface);
        c.outline(bx, by, bw, 40.0, RADIUS, 1.0, if bad { t.danger } else { t.text });
        c.disc(bx + 20.0, by + 20.0, 4.0, if bad { t.danger } else { t.success });
        c.label(bx + 34.0, by + (40.0 - c.ch) * 0.5, &shown, Font::Ui, t.text);
        if self.can_undo {
            // The way back from the trash, while the message shows.
            let r = Rect { x: bx + bw - undo - 4.0, y: by + 5.0, w: undo, h: 30.0 };
            let hot = r.has(self.mouse.0, self.mouse.1);
            let u = c.anim(id("undo", 0), if hot { 1.0 } else { 0.0 });
            c.round(r.x, r.y, r.w, r.h, RADIUS, alpha(t.accent, 0.06 + 0.10 * u));
            c.label_mid(r.x + r.w * 0.5, by + (40.0 - c.ch) * 0.5, "Undo", Font::UiBold, t.accent);
            self.nav_hits.push((r, Click::Undo));
        }
        c.opacity = 1.0;
        c.moving = true;
    }

    /// Every key of the screen, on a card over it. Any key or click
    /// puts it away.
    fn draw_help(&mut self, c: &mut Canvas, w: f32, h: f32) {
        let t = c.t;
        let app: (&str, &[(&str, &str)]) = ("The app", &[("F1 to F5", "runs, run, instrument, lineage, new run"), ("F6", "light or dark"), ("Ctrl+B, F7", "fold the sidebar"), ("Esc", "back"), ("q", "quit")]);
        let mut groups: Vec<(&str, &[(&str, &str)])> = match self.screen {
            Screen::Runs => vec![("The list", &[("Up, Down", "move through it"), ("Enter", "open a run or a folder, or unfold a sweep"), ("g", "a sweep on a grid over its axes"), ("/", "search"), ("s", "change the order"), ("Esc", "up to the folder above")]), ("The run under the bar", &[("r", "rename it"), ("n", "write a note on it"), ("p", "pin it to the top, or unpin"), ("Delete", "move it to the trash, a whole sweep too"), ("u", "undo the last move to the trash"), ("t", "open the trash")])],
            Screen::Run => vec![("The run", &[("Up, Down", "move through the seeds"), ("Enter", "choose that seed, or all of them"), ("click a curve", "open the nearest generation kept"), ("click a title", "show that plot large, and back"), ("r, n, p", "rename, note, pin this run"), ("Delete", "move this run to the trash"), ("a", "add seeds, then + and - and Enter")])],
            Screen::Sweep => vec![("The grid", &[("arrows", "move over the tiles"), ("Enter", "open the run of that tile"), ("Space", "choose it for comparing"), ("click a dot", "open the run at that seed"), ("t", "the measure over the generations"), ("c", "compare two tiles, by a Fisher exact test"), ("m, 1 to 7", "what the tiles show"), ("Enter on parts", "the seeds of a cell and the parts each needs"), ("v", "which verdict on choosing leads"), ("PgUp, PgDn", "scroll"), ("Delete", "move the whole sweep to the trash")])],
            Screen::Launch => vec![("Configs", &[("Up, Down", "choose a config"), ("/", "search"), ("Enter", "start it in the background"), ("w", "watch it live, saving nothing"), ("PgUp, PgDn", "scroll the file")])],
            Screen::Lineage => vec![("The tree", &[("point at it", "light up a line back to its founder"), ("click", "open that creature in the nearest generation kept")])],
            Screen::Instrument => crate::app::HELP.to_vec(),
        };
        groups.push(app);
        // One column of groups, or two when they would be too tall.
        let row = 24.0;
        let tall = |g: &[(&str, &[(&str, &str)])]| g.iter().map(|g| 38.0 + g.1.len() as f32 * row).sum::<f32>();
        let all = tall(&groups);
        let mut split = groups.len();
        if all > 420.0 {
            // Where the two columns come out most alike.
            split = (1..groups.len()).min_by(|&a, &b| (tall(&groups[..a]) - all * 0.5).abs().total_cmp(&(tall(&groups[..b]) - all * 0.5).abs())).unwrap_or(split);
        }
        let columns = if split < groups.len() { vec![&groups[..split], &groups[split..]] } else { vec![&groups[..]] };
        let cw = 410.0_f32.min((w - 40.0) / columns.len() as f32);
        let bw = cw * columns.len() as f32;
        let bh = columns.iter().map(|g| tall(g)).fold(0.0, f32::max) + 28.0;
        let (bx, by) = (((w - bw) * 0.5).round(), ((h - bh) * 0.5).max(8.0).round());
        c.rect(0.0, 0.0, w, h, alpha(rgb(0x000000), 0.38));
        c.round(bx, by, bw, bh, RADIUS, t.surface);
        c.outline(bx, by, bw, bh, RADIUS, 1.0, t.text);
        for (k, column) in columns.iter().enumerate() {
            let x = bx + 24.0 + k as f32 * cw;
            let mut y = by + 20.0;
            for (name, keys) in column.iter() {
                c.label(x, y, name, Font::UiBold, t.text);
                y += row + 2.0;
                for (key, what) in keys.iter() {
                    c.label(x, y, key, Font::Mono, t.text);
                    c.label(x + 112.0, y, &c.fit(what, Font::Ui, cw - 136.0), Font::Ui, t.text2);
                    y += row;
                }
                y += 12.0;
            }
        }
    }

    fn draw_tip(&mut self, c: &mut Canvas, w: f32, h: f32) {
        let Some((key, text)) = self.tip.take() else {
            self.tip_key = 0;
            return;
        };
        if key != self.tip_key {
            self.tip_key = key;
            self.tip_time = 0.0;
        }
        self.tip_time += c.dt;
        // It appears after the mouse has rested a moment. A screenshot shows
        // it at once, if it was asked to point at something.
        let k = if c.dt <= 0.0 { self.pointing as u8 as f32 } else { ((self.tip_time - 0.45) / 0.12).clamp(0.0, 1.0) };
        if k <= 0.0 {
            c.moving = true;
            return;
        }
        let t = c.t;
        // Long ones go on several lines, and all of it stays in the window.
        let lines = wrap(c, &text, Font::UiSmall, 420.0f32.min(w - 36.0));
        let bw = lines.iter().map(|l| c.measure(l, Font::UiSmall)).fold(0.0, f32::max) + 20.0;
        let bh = lines.len() as f32 * 17.0 + 9.0;
        let bx = (self.mouse.0 + 14.0).min(w - bw - 8.0).max(8.0);
        // Under the mouse, or above it where there is no room under it.
        let by = if self.mouse.1 + 20.0 + bh > h - 8.0 { (self.mouse.1 - bh - 10.0).max(8.0) } else { self.mouse.1 + 20.0 };
        c.opacity = k;
        c.round(bx, by, bw, bh, 2.0, t.text);
        for (i, line) in lines.iter().enumerate() {
            c.label(bx + 10.0, by + 5.0 + i as f32 * 17.0, line, Font::UiSmall, t.bg);
        }
        c.opacity = 1.0;
    }

    fn state_of(t: &Theme, info: &RunInfo) -> (&'static str, Color) {
        if info.error.is_some() {
            ("Unreadable", t.danger)
        } else if info.complete() {
            ("Complete", t.text2)
        } else if info.active {
            ("Running", t.success)
        } else {
            ("Stopped", t.warning)
        }
    }

    fn draw_runs(&mut self, c: &mut Canvas, w: f32, h: f32) {
        if self.show_trash {
            return self.draw_trash(c, w, h);
        }
        let t = c.t;
        let total = self.runs.iter().filter(|r| !self.gone.contains(&r.dir)).count();
        let bw = c.measure("New run", Font::UiBold) + 30.0;
        let top = self.header(c, "Runs", "", w - 2.0 * PAD - bw - 20.0);
        self.trail(c, 54.0, w - 2.0 * PAD - bw - 20.0, total);
        self.button(c, w - PAD - bw, 26.0, Some(bw), "New run", Click::Nav(Screen::Launch), Kind::Primary, true);
        let full = w - 2.0 * PAD;
        let bin = if self.trash.is_empty() { "Trash".to_string() } else { format!("Trash  {}", self.trash.len()) };
        let tw = c.measure(&bin, Font::UiBold) + 30.0;
        if !self.listed {
            self.list.clear();
            self.blank(c, Rect { x: 0.0, y: top, w, h: h - top }, "Reading the runs", "The first look at a large folder takes a moment.");
            return;
        }
        if total == 0 && self.folders.is_empty() {
            self.list.clear();
            if !self.trash.is_empty() {
                self.button(c, w - PAD - tw, top, Some(tw), &bin, Click::ShowTrash(true), Kind::Secondary, true);
            }
            self.blank(c, Rect { x: 0.0, y: top, w, h: h - top }, "No runs yet", "Press New run, pick a config and start it. Or in a terminal: em run configs/forage-small.yaml");
            return;
        }

        // Search, order, trash.
        let editing = self.edit.as_ref().filter(|e| e.field == Field::Filter).map(|e| e.text.clone());
        let fw = (full * 0.34).clamp(150.0, 320.0);
        let fr = Rect { x: PAD, y: top, w: fw, h: CONTROL };
        self.field(c, fr, editing.as_deref().unwrap_or(&self.filter.clone()), "Search runs  ( / )", editing.is_some());
        if editing.is_none() {
            self.hits.push((fr, Click::Filter));
        }
        if full > 560.0 {
            let mut x = PAD + fw + 14.0;
            let names = ["Recent", "Name", "State"];
            let widths: Vec<f32> = names.iter().map(|n| c.measure(n, Font::UiSmall) + 24.0).collect();
            x += 3.0;
            for (k, name) in names.iter().enumerate() {
                let r = Rect { x, y: top + 3.0, w: widths[k], h: CONTROL - 6.0 };
                let on = c.anim(id("sort", k as u64), if self.sort as usize == k { 1.0 } else { 0.0 });
                let hot = c.anim(id("sorthot", k as u64), if self.hot(r) { 1.0 } else { 0.0 });
                if on > 0.02 {
                    c.rect(r.x + 8.0, r.y + r.h - 2.0, (r.w - 16.0) * on, 2.0, t.text);
                }
                c.label_mid(r.x + r.w * 0.5, r.y + (r.h - c.ch) * 0.5, name, Font::UiSmall, mix(t.text3, t.text, on.max(hot)));
                self.hits.push((r, Click::Sort(k as u8)));
                if self.hot(r) {
                    self.hint(id("sorttip", k as u64), "Order of the list  (s)");
                }
                x += widths[k];
            }
        }
        self.button(c, w - PAD - tw, top, Some(tw), &bin, Click::ShowTrash(true), Kind::Secondary, true);

        let rows = self.rows();
        let (lt, lb) = (top + CONTROL + 14.0, h - 12.0);
        if rows.is_empty() {
            self.list.clear();
            self.blank(c, Rect { x: 0.0, y: lt, w, h: lb - lt }, "Nothing matches", "No run or folder here has that text in its name, and no run in its note, brain or sweep settings. Esc clears the search.");
            return;
        }
        // Where each row sits in the list. Cells sit close under their sweep.
        let mut spans = Vec::with_capacity(rows.len());
        let mut y = 0.0;
        for row in rows.iter() {
            let hh = match row {
                Row::Group(..) => 56.0,
                Row::Run(_, true) | Row::Folder(_) => 42.0,
                Row::Run(_, false) => 72.0,
            };
            spans.push((y, hh));
            y += hh;
        }
        let bare = self.folders.iter().filter(|f| f.runs == Some(0)).count();
        let rest = (bare > 0 && self.filter.is_empty()).then(|| format!("{} here {} no runs and {} not listed.", if bare == 1 { "1 folder".to_string() } else { format!("{bare} folders") }, if bare == 1 { "holds" } else { "hold" }, if bare == 1 { "is" } else { "are" }));
        let all = y + 1.0 + if rest.is_some() { 34.0 } else { 0.0 };
        let view = (lb - lt).max(40.0);
        self.scroll = self.scroll.clamp(0.0, (all - view).max(0.0));
        self.cursor = self.cursor.min(rows.len() - 1);
        self.view_h = view;
        let at = c.ease(id("runscroll", 0), self.scroll, 0.14).round();
        self.scrollbar(c, w - 12.0, lt, view, self.scroll as usize, view as usize, all as usize);
        c.clip(0.0, lt, w, view);
        self.view = (lt, lb);
        let from = self.hits.len();
        for (i, row) in rows.iter().enumerate() {
            let (ry, hh) = (lt + spans[i].0 - at, spans[i].1);
            if ry + hh < lt || ry > lb {
                continue;
            }
            let cur = self.keyed && self.cursor == i;
            match row {
                Row::Group(name, cells, open) => self.row_group(c, Rect { x: PAD, y: ry, w: full, h: hh }, name, cells, *open, cur),
                Row::Run(info, true) => self.row_cell(c, Rect { x: PAD + 26.0, y: ry, w: full - 26.0, h: hh }, info, cur),
                Row::Run(info, false) => self.row_run(c, Rect { x: PAD, y: ry, w: full, h: hh }, info, cur),
                Row::Folder(f) => self.row_folder(c, Rect { x: PAD, y: ry, w: full, h: hh }, f, cur),
            }
        }
        // The rule that closes the list, and what is not in it.
        let end = lt + y - at;
        if end < lb {
            c.rect(PAD, end, full, 1.0, t.border);
        }
        if let Some(text) = &rest {
            c.label(PAD + 20.0, end + 12.0, &c.fit(text, Font::UiSmall, full - 40.0), Font::UiSmall, t.text3);
        }
        self.clamp_hits(from, lt, lb);
        self.view = (f32::MIN, f32::MAX);
        c.unclip();
        self.list = rows;
        self.spans = spans;
    }

    /// The ground of one row of the list: a rule above it, a wash under
    /// the mouse or the keyboard, and a red bar when it is the run that is
    /// open.
    fn row_ground(c: &mut Canvas, r: Rect, k: f32, cur: bool, open: bool) {
        let t = c.t;
        let wash = if cur { 1.0 } else { k };
        if wash > 0.01 {
            c.rect(r.x, r.y, r.w, r.h, alpha(t.hover, wash));
        }
        c.rect(r.x, r.y, r.w, 1.0, t.border);
        if cur {
            c.rect(r.x, r.y + 1.0, 2.0, r.h - 1.0, t.text);
        }
        if open {
            c.rect(r.x, r.y + 12.0, 3.0, r.h - 24.0, t.mark);
        }
    }

    /// Which folder is listed, as a trail whose steps can be clicked, how
    /// much is in it, and how to list another.
    fn trail(&mut self, c: &mut Canvas, y: f32, room: f32, runs: usize) {
        let t = c.t;
        let (base, here) = (data::runs_dir(&self.root), data::listed_dir(&self.root));
        let mut steps = vec![(Self::tidy(&base.canonicalize().unwrap_or(base.clone())), base.clone())];
        for part in here.strip_prefix(&base).into_iter().flat_map(|p| p.components()) {
            let dir = steps.last().map(|s| s.1.join(part)).unwrap_or_default();
            steps.push((part.as_os_str().to_string_lossy().to_string(), dir));
        }
        let mut what = if !self.listed { String::new() } else if runs == 1 { "1 run".to_string() } else { format!("{runs} runs") };
        let gone = self.folders.iter().filter(|f| f.gone.is_some()).count();
        let folders = self.folders.iter().filter(|f| f.runs != Some(0)).count() - gone;
        if folders > 0 {
            what += &format!(", {}", if folders == 1 { "1 folder".to_string() } else { format!("{folders} folders") });
        }
        if gone > 0 {
            what += &if gone == 1 { ", 1 link that leads nowhere now".to_string() } else { format!(", {gone} links that lead nowhere now") };
        }
        // The counts always show. A long path loses its beginning.
        let gap = c.measure("  /  ", Font::Ui);
        let need = |c: &Canvas, s: &[(String, PathBuf)]| s.iter().map(|x| c.measure(&x.0, Font::Ui) + gap).sum::<f32>();
        let space = room - c.measure(&what, Font::Ui) - 20.0;
        while need(c, &steps) > space {
            let first = steps[0].0.trim_start_matches("…/").to_string();
            match first.split_once('/').filter(|p| !p.1.is_empty()) {
                Some((_, rest)) => steps[0].0 = format!("…/{}", rest.trim_start_matches('/')),
                None if steps.len() > 2 => drop(steps.remove(1)),
                None => break,
            }
        }
        let mut x = PAD;
        for (i, (name, dir)) in steps.iter().enumerate() {
            let last = i + 1 == steps.len();
            let r = Rect { x, y: y - 3.0, w: c.measure(name, Font::Ui), h: 22.0 };
            let hot = !last && self.hot(r);
            x = c.label(x, y, name, Font::Ui, if last || hot { t.text } else { t.text2 });
            if !last {
                c.rect(r.x, y + 17.0, r.w, 1.0, if hot { t.text } else { t.border_strong });
                self.hits.push((r, Click::Folder(dir.clone())));
                x = c.label(x, y, "  /  ", Font::Ui, t.text3);
            } else {
                x += 16.0;
            }
        }
        x = c.label(x, y, &what, Font::Ui, t.text3) + 16.0;
        let how = "To list another folder, start em-view --runs FOLDER";
        if self.listed && x + c.measure(how, Font::UiSmall) < PAD + room {
            c.label(x, y, how, Font::UiSmall, t.text3);
        }
    }

    /// A folder of more runs, closed. Its runs are counted in the
    /// background and read only when it is opened.
    fn row_folder(&mut self, c: &mut Canvas, r: Rect, f: &FolderInfo, cur: bool) {
        let t = c.t;
        let there = f.gone.is_none();
        let hot = there && self.hot(r);
        let k = c.anim(id(&f.name, 8), if hot { 1.0 } else { 0.0 });
        Self::row_ground(c, r, k, cur, false);
        let ink = if there { t.text2 } else { t.text3 };
        glyph(c, 7, r.x + 24.0, r.y + r.h * 0.5, ink);
        let mid = r.y + (r.h - c.ch) * 0.5;
        let name_w = if r.w > 900.0 { r.w * 0.30 } else { r.w * 0.42 };
        c.label(r.x + 42.0, mid, &c.fit(&f.name, Font::UiBold, name_w - 50.0), Font::UiBold, if there { t.text } else { t.text3 });
        let what = match (&f.gone, f.runs) {
            (Some(to), _) => format!("Not there now. A link to {}", Self::tidy(to)),
            (None, None) => "Folder, not counted yet".to_string(),
            (None, Some(1)) => "Folder with 1 run".to_string(),
            (None, Some(n)) => format!("Folder with {n} runs"),
        };
        c.label(r.x + name_w, mid, &c.fit(&what, Font::UiSmall, r.w - name_w - 110.0), Font::UiSmall, t.text3);
        c.label_right(r.x + r.w - 20.0, mid, &ago(f.modified), Font::UiSmall, t.text3);
        if there {
            self.hits.push((r, Click::Folder(f.dir.clone())));
        } else if let (Some(to), true) = (&f.gone, self.hot(r)) {
            self.hint(id(&f.name, 16), &format!("This is a link to {}, and that folder is not there now", Self::tidy(to)));
        }
    }

    /// One sweep as a row: its name, how far its cells are, and a strip of
    /// squares, one for each cell, stronger where foraging is better.
    #[allow(clippy::too_many_arguments)]
    fn row_group(&mut self, c: &mut Canvas, r: Rect, name: &str, cells: &[Arc<RunInfo>], open: bool, cur: bool) {
        let t = c.t;
        let hot = self.hot(r);
        let k = c.anim(id(name, 9), if hot { 1.0 } else { 0.0 });
        Self::row_ground(c, r, k, cur, false);
        // The chevron turns down when the sweep is unfolded.
        let a = c.ease(id(name, 10), if open { 1.0 } else { 0.0 }, 0.16) * std::f32::consts::FRAC_PI_2;
        let (mx, my) = (r.x + 22.0, r.y + r.h * 0.5);
        let turn = |x: f32, y: f32| (mx + x * a.cos() - y * a.sin(), my + x * a.sin() + y * a.cos());
        c.line(turn(-2.5, -5.0), turn(3.0, 0.0), 1.8, t.text2);
        c.line(turn(3.0, 0.0), turn(-2.5, 5.0), 1.8, t.text2);
        let wide = r.w > 900.0;
        let name_w = if wide { r.w * 0.30 } else { r.w * 0.42 };
        c.label(r.x + 42.0, r.y + 10.0, &c.fit(name, Font::UiBold, name_w - 50.0), Font::UiBold, t.text);
        let done = cells.iter().filter(|x| x.complete()).count();
        let busy = cells.iter().filter(|x| x.active && !x.complete()).count();
        let mut what = format!("Sweep · {} cells · {done} complete", cells.len());
        if busy > 0 {
            what += &format!(" · {busy} at work");
        }
        c.label(r.x + 42.0, r.y + 31.0, &c.fit(&what, Font::UiSmall, name_w - 50.0), Font::UiSmall, t.text3);
        // One square for each cell, in the order the sweep goes through
        // them. Its strength runs from zero to the best cell, so cells that
        // are alike look alike. A cell at or below zero is hollow.
        let mut order: Vec<&Arc<RunInfo>> = cells.iter().collect();
        order.sort_by_key(|x| x.sweep_at);
        let vals: Vec<Option<f64>> = order.iter().map(|x| foraging(x)).collect();
        let known = || vals.iter().flatten().copied();
        let (lo, hi) = (known().fold(f64::INFINITY, f64::min), known().fold(f64::NEG_INFINITY, f64::max));
        let room = if wide { r.w * 0.30 } else { r.w - name_w - 110.0 };
        let sq = ((room / cells.len().max(1) as f32) - 3.0).clamp(3.0, 16.0);
        let sx = r.x + name_w;
        let mx = self.mouse.0 - self.side;
        for (j, v) in vals.iter().enumerate() {
            let (qx, qy) = (sx + j as f32 * (sq + 3.0), r.y + (r.h - sq) * 0.5);
            match v {
                Some(v) if *v > 0.0 => c.rect(qx, qy, sq, sq, mix(mix(t.surface, t.text3, 0.10), t.text, (v / hi) as f32)),
                Some(_) => c.outline(qx, qy, sq, sq, 0.0, 1.0, t.text3),
                None => c.rect(qx, qy, sq, sq, mix(t.surface, t.text3, 0.12)),
            }
            if hot && mx >= qx && mx < qx + sq + 3.0 {
                let what = order[j].sweep.as_ref().map_or("", |s| s.1.as_str());
                let value = v.map_or("nothing logged yet".to_string(), |v| format!("foraging {} in the last {}", num(v, 2), if order[j].eco { "epoch" } else { "generation" }));
                self.hint(id(name, 1000 + j as u64), &format!("{what}  ·  {value}. One square for each cell, from pale at zero to dark at the best. Hollow is zero or less"));
            }
        }
        if wide && hi.is_finite() {
            let bx = sx + room + 36.0;
            c.label(bx, r.y + 10.0, last_foraging(cells.iter().any(|x| x.eco)), Font::UiSmall, t.text3);
            c.text(bx, r.y + 30.0, &if hi > lo { format!("{} to {}", num(lo, 2), num(hi, 2)) } else { num(hi, 2) }, t.text);
        }
        self.hits.push((r, Click::Group(name.to_string())));
        if hot || cur {
            // The grid of the whole sweep, and the whole sweep to the trash.
            let (tx, ty) = (r.x + r.w - 12.0 - 60.0, r.y + (r.h - 28.0) * 0.5);
            self.tool(c, tx, ty, 4, Click::OpenSweep(name.to_string()), "Every cell on a grid over the sweep's axes  (g)", false, id(name, 14));
            self.tool(c, tx + 30.0, ty, 3, Click::TrashSweep(name.to_string()), "Move the whole sweep to the trash  (Delete)", false, id(name, 15));
        } else if let Some(newest) = cells.iter().map(|x| x.modified).max() {
            c.label_right(r.x + r.w - 20.0, r.y + (r.h - c.ch) * 0.5, &ago(newest), Font::UiSmall, t.text3);
        }
    }

    /// One cell of an unfolded sweep, as a compact row that shows the
    /// settings that set it apart.
    fn row_cell(&mut self, c: &mut Canvas, r: Rect, info: &Arc<RunInfo>, cur: bool) {
        let t = c.t;
        let label = self.label(info);
        let hot = self.hot(r);
        let k = c.anim(id(&info.name, 7), if hot { 1.0 } else { 0.0 });
        Self::row_ground(c, r, k, cur, self.run_dir.as_ref() == Some(&info.dir));
        let wide = r.w > 880.0;
        let name_w = if wide { r.w * 0.34 } else { r.w * 0.44 };
        let mid = r.y + (r.h - c.ch) * 0.5;
        let settings = info.sweep.as_ref().map_or("", |s| s.1.as_str());
        let typing = self.edit.as_ref().filter(|e| e.field == Field::Name(info.dir.clone()) || e.field == Field::Note(info.dir.clone())).map(|e| (e.text.clone(), matches!(e.field, Field::Name(_))));
        match typing {
            Some((text, name)) => self.field(c, Rect { x: r.x + 8.0, y: r.y + 6.0, w: name_w - 20.0, h: r.h - 12.0 }, &text, if name { "A name for this run" } else { "A note about this run" }, true),
            None => {
                let shown = if label.name.is_empty() { settings.to_string() } else { format!("{}  ·  {settings}", label.name) };
                let shown = c.fit(&shown, Font::Ui, name_w - 34.0 - if label.note.is_empty() { 0.0 } else { 20.0 });
                let e = c.label(r.x + 16.0, mid, &shown, Font::Ui, t.text);
                if !label.note.is_empty() {
                    glyph(c, 2, e + 14.0, r.y + r.h * 0.5, t.text3);
                }
            }
        }
        let (state, col) = self.state(&t, info);
        let px = r.x + name_w;
        self.pill(c, px, r.y + (r.h - 22.0) * 0.5, state, col);
        if info.status.is_some() {
            let (done, want) = info.progress();
            let bx = px + 124.0;
            let bw = if wide { r.w * 0.16 } else { r.w - name_w - 124.0 - 150.0 }.max(50.0);
            let e = c.text(bx, mid, &format!("{}%", done * 100 / want.max(1)), t.text);
            self.progress(c, id(&info.name, 1), bx.max(e) + 14.0, r.y + r.h * 0.5 - 3.0, bw - 40.0, done as f32 / want.max(1) as f32, if info.complete() { t.text3 } else { col });
            if wide {
                let sx = bx + bw + 36.0;
                let e = c.label(sx, mid, last_foraging(info.eco), Font::UiSmall, t.text3);
                c.text(e + 12.0, mid, &foraging(info).map_or("--".to_string(), |v| num(v, 2)), t.text);
            }
        }
        if info.error.is_none() {
            self.hits.push((r, Click::OpenRun(info.dir.clone())));
        }
        if hot && !label.note.is_empty() {
            self.hint(id(&info.name, 12), &label.note);
        }
        if hot || cur {
            self.tools(c, r.x + r.w - 12.0, r.y + (r.h - 28.0) * 0.5, info, &label, id(&info.name, 13));
        } else {
            c.label_right(r.x + r.w - 20.0, mid, split_name(&info.name).1, Font::UiSmall, t.text3);
        }
    }

    /// One run as a card.
    fn row_run(&mut self, c: &mut Canvas, r: Rect, info: &Arc<RunInfo>, cur: bool) {
        let t = c.t;
        let (y, full, card) = (r.y, r.w, r.h);
        let label = self.label(info);
        let usable = info.error.is_none();
        let hot = self.hot(r);
        let k = c.anim(id(&info.name, 7), if hot { 1.0 } else { 0.0 });
        Self::row_ground(c, r, k, cur, self.run_dir.as_ref() == Some(&info.dir));
        let wide = full > 940.0;
        let (state, col) = self.state(&t, info);
        let hash = split_name(&info.name).1;
        let name_w = if wide { full * 0.30 } else { full * 0.42 };
        let (ly, vy) = (y + 16.0, y + 38.0);
        let typing = self.edit.as_ref().filter(|e| e.field == Field::Name(info.dir.clone()) || e.field == Field::Note(info.dir.clone())).map(|e| (e.text.clone(), matches!(e.field, Field::Name(_))));
        // The name, with a pin before it and a mark after it for a note.
        if let Some((text, true)) = &typing {
            self.field(c, Rect { x: r.x + 9.0, y: y + 6.0, w: name_w - 22.0, h: 30.0 }, text, "A name for this run", true);
        } else {
            let mut nx = r.x + 20.0;
            if label.pinned {
                glyph(c, 0, nx + 5.0, y + 23.0, t.accent);
                nx += 18.0;
            }
            let shown = c.fit(data::title(&info.name, &label), Font::UiBold, name_w - 30.0 - (nx - r.x - 20.0) - if label.note.is_empty() { 0.0 } else { 20.0 });
            let e = c.label(nx, ly, &shown, Font::UiBold, t.text);
            if !label.note.is_empty() {
                glyph(c, 2, e + 14.0, y + 24.0, t.text3);
            }
        }
        // Under it: the real folder name if the run was renamed, and what
        // kind of run it is.
        if let Some((text, false)) = &typing {
            self.field(c, Rect { x: r.x + 9.0, y: y + 35.0, w: name_w - 22.0, h: 30.0 }, text, "A note about this run", true);
        } else {
            let what = match &info.status {
                Some(s) => {
                    let kind = format!("{} brain · {}", info.arch, if s.seeds_total == 1 { "1 seed".to_string() } else { format!("{} seeds", s.seeds_total) });
                    let kind = match &info.sweep {
                        Some((sweep, _)) => format!("{kind} · sweep {sweep}"),
                        None => kind,
                    };
                    if label.name.is_empty() { format!("{kind} · {hash}") } else { format!("{} · {kind}", info.name) }
                }
                None => info.error.clone().unwrap_or_default(),
            };
            c.label(r.x + 20.0, vy, &c.fit(&what, Font::UiSmall, if usable { name_w - 30.0 } else { full - 320.0 }), Font::UiSmall, t.text3);
        }
        match &info.status {
            Some(s) => {
                let px = r.x + name_w;
                self.pill(c, px, y + (card - 22.0) * 0.5, state, col);
                let (done, want) = info.progress();
                let bx = px + 124.0;
                let bw = if wide { full * 0.24 } else { full - name_w - 124.0 - 150.0 }.max(80.0);
                let frac = done as f32 / want.max(1) as f32;
                let e = c.text(bx, ly, &format!("{}%", done * 100 / want.max(1)), t.text);
                c.label(e + 8.0, ly, &c.fit(&format!("{done} of {want} {}", if info.eco { "epochs" } else { "generations" }), Font::UiSmall, bw - (e - bx) - 8.0), Font::UiSmall, t.text3);
                self.progress(c, id(&info.name, 1), bx, vy + 5.0, bw, frac, if info.complete() { t.text3 } else { col });
                if wide {
                    let mean = |v: Vec<f64>| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
                    let stats = [(last_foraging(info.eco), num(mean(s.seeds.iter().map(|p| p.foraging).collect()), 2)), ("Learning index", num(mean(s.seeds.iter().filter_map(|p| p.learning_index_mean).collect()), 3))];
                    let mut sx = bx + bw + 36.0;
                    for (label, value) in stats {
                        c.label(sx, ly, label, Font::UiSmall, t.text3);
                        c.text(sx, vy, &value, t.text);
                        sx += c.measure(last_foraging(true), Font::UiSmall) + 24.0;
                    }
                }
            }
            None => {
                self.pill(c, r.x + full - 280.0, y + (card - 22.0) * 0.5, state, col);
            }
        }
        if usable {
            self.hits.push((r, Click::OpenRun(info.dir.clone())));
        }
        if hot && !label.note.is_empty() {
            self.hint(id(&info.name, 12), &label.note);
        }
        // The things to do with it appear under the mouse or the keyboard.
        if hot || cur {
            self.tools(c, r.x + full - 14.0, y + (card - 28.0) * 0.5, info, &label, id(&info.name, 13));
        } else if usable {
            c.label_right(r.x + full - 20.0, y + (card - c.ch) * 0.5, &ago(info.modified), Font::UiSmall, t.text3);
        }
    }

    /// The trash: runs moved out of the list. They are still whole on
    /// disk, in runs/.trash, until they are deleted for good here.
    fn draw_trash(&mut self, c: &mut Canvas, w: f32, h: f32) {
        let t = c.t;
        let trash = self.trash.clone();
        let n = trash.len();
        if self.armed.is_some_and(|at| self.time - at > 8.0) {
            self.armed = None;
        }
        let count = if n == 1 { "1 run".to_string() } else { format!("{n} runs") };
        let sub = if n == 0 { "Runs moved out of the list wait here".to_string() } else { format!("{count} in {}/.trash, still whole on disk until deleted here", Self::tidy(&data::listed_dir(&self.root))) };
        let mut bx = w - PAD;
        let back = c.measure("Back to runs", Font::UiBold) + 30.0;
        bx -= back;
        self.button(c, bx, 26.0, Some(back), "Back to runs", Click::ShowTrash(false), Kind::Secondary, true);
        if n > 0 {
            if self.armed.is_some() {
                // The one step here that cannot be undone asks twice.
                let keep = c.measure("Keep them", Font::UiBold) + 30.0;
                bx -= keep + 10.0;
                self.button(c, bx, 26.0, Some(keep), "Keep them", Click::KeepTrash, Kind::Secondary, true);
                let yes = format!("Yes, delete {count} for good");
                let yw = c.measure(&yes, Font::UiBold) + 30.0;
                bx -= yw + 10.0;
                self.button(c, bx, 26.0, Some(yw), &yes, Click::EmptyTrash, Kind::Danger, true);
                c.moving = true;
            } else {
                let ew = c.measure("Empty trash", Font::UiBold) + 30.0;
                bx -= ew + 10.0;
                self.button(c, bx, 26.0, Some(ew), "Empty trash", Click::EmptyTrash, Kind::Danger, true);
            }
        }
        let top = self.header(c, "Trash", &sub, bx - PAD - 20.0);
        if n == 0 {
            self.blank(c, Rect { x: 0.0, y: top, w, h: h - top }, "The trash is empty", "A run moved to the trash from the list of runs comes here, and can be put back.");
            return;
        }
        if self.armed.is_some() {
            c.label(PAD, top - 14.0, "This cannot be undone. The runs, their replays and their logs are removed from disk.", Font::UiSmall, t.danger);
        }
        let full = w - 2.0 * PAD;
        let (lt, lb) = (top + 12.0, h - 12.0);
        let (card, gap) = (60.0, 8.0);
        let all = n as f32 * (card + gap) - gap;
        let view = (lb - lt).max(40.0);
        self.scroll = self.scroll.clamp(0.0, (all - view).max(0.0));
        let at = c.ease(id("trashscroll", 0), self.scroll, 0.14).round();
        self.scrollbar(c, w - 12.0, lt, view, self.scroll as usize, view as usize, all as usize);
        c.clip(0.0, lt, w, view);
        self.view = (lt, lb);
        let from = self.hits.len();
        let (rw, dw) = (c.measure("Put back", Font::UiBold) + 30.0, c.measure("Delete for good", Font::UiBold) + 30.0);
        for (i, (path, folder, name)) in trash.iter().enumerate() {
            let y = lt + i as f32 * (card + gap) - at;
            if y + card < lt || y > lb {
                continue;
            }
            c.round(PAD, y, full, card, RADIUS, t.surface);
            c.outline(PAD, y, full, card, RADIUS, 1.0, t.border);
            let room = full - rw - dw - 70.0;
            let (base, hash) = split_name(folder);
            c.label(PAD + 20.0, y + 11.0, &c.fit(if name.is_empty() { base } else { name }, Font::UiBold, room), Font::UiBold, t.text);
            c.label(PAD + 20.0, y + 33.0, &c.fit(&if name.is_empty() { format!("config {hash}") } else { folder.clone() }, Font::UiSmall, room), Font::UiSmall, t.text3);
            let by = y + (card - CONTROL) * 0.5;
            self.button(c, PAD + full - 14.0 - dw, by, Some(dw), "Delete for good", Click::Forever(path.clone()), Kind::Danger, true);
            self.button(c, PAD + full - 24.0 - dw - rw, by, Some(rw), "Put back", Click::Restore(path.clone()), Kind::Secondary, true);
        }
        self.clamp_hits(from, lt, lb);
        self.view = (f32::MIN, f32::MAX);
        c.unclip();
    }

    fn draw_lineage(&mut self, c: &mut Canvas, w: f32, h: f32) {
        let t = c.t;
        let name = self.run_dir.as_ref().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let seed = self.tree_seed();
        let bw = c.measure("Back to run", Font::UiBold) + 30.0;
        let sub = format!("{} · seed {}", split_name(&name).0, seed.map_or("–".into(), |s| s.to_string()));
        let top = self.header(c, "Lineage", &sub, w - 2.0 * PAD - bw - 20.0);
        self.button(c, w - PAD - bw, 26.0, Some(bw), "Back to run", Click::Nav(Screen::Run), Kind::Secondary, self.run_dir.is_some());
        let area = Rect { x: 0.0, y: top, w, h: h - top };
        let Some(tree) = self.tree.clone() else {
            let (title, text) = if self.run_dir.is_some() { ("Reading lineage", "The family tree is being built from lineage.parquet.") } else { ("No run open", "Pick one from Runs.") };
            self.blank(c, area, title, text);
            return;
        };
        if let Some(e) = &tree.error {
            self.blank(c, area, "No lineage to show", e);
            return;
        }
        let last = tree.generations.saturating_sub(1);
        let (first, end) = Self::tree_span(&tree);
        let step = if tree.eco { "epoch" } else { "generation" };
        let who = if tree.eco { format!("The {} creatures alive at the end of epoch {last}", tree.population) } else { format!("The {} creatures of generation {last}", tree.population) };
        let line = match tree.common_ancestor {
            Some(a) if tree.eco => format!("{who} all descend from creature {}, born at tick {} in epoch {}.", a.id, a.tick, a.at.floor()),
            Some(a) => format!("{who} all descend from one creature of generation {}.", a.at),
            None => format!("{who} descend from {} separate founders. There is no common ancestor yet.", tree.founders),
        };
        let mut note = if tree.eco { "A line is a creature from its birth on. It forks where the line of a child parts from it. Only lines that reach the end are drawn.".to_string() } else { "Each line joins a parent to a child. Only creatures with descendants in the last generation are drawn.".to_string() };
        if first > 0.0 {
            note += &if tree.common_ancestor.is_some() { format!(" Before {step} {first} there is a single line.") } else { format!(" None of these lines goes back to {step} {first}.") };
        }
        match tree.branches {
            Some((n, by)) => note += &format!(" Colours tell apart the {n} lines there were by {step} {}.", by.ceil()),
            None if tree.common_ancestor.is_none() => note += " Colour marks the founder.",
            None => {}
        }
        let full = w - 2.0 * PAD;
        let (said, more) = (wrap(c, &line, Font::Ui, full), wrap(c, &note, Font::UiSmall, full));
        let mut y = top;
        for l in &said {
            c.label(PAD, y, l, Font::Ui, t.text);
            y += 20.0;
        }
        for l in &more {
            c.label(PAD, y, l, Font::UiSmall, t.text3);
            y += 17.0;
        }

        let lane = 96.0;
        let ty = y + 10.0;
        let th = (h - ty - lane - GAP - 20.0).max(80.0);
        c.card(PAD, ty, full, th, RADIUS);
        let r = Rect { x: PAD + 16.0, y: ty + 14.0, w: full - 32.0, h: th - 28.0 };
        let ly = ty + th + GAP;
        c.card(PAD, ly, full, lane, RADIUS);
        self.span = Rect { x: r.x, y: ty, w: r.w, h: th + GAP + lane };
        let gx = |g: f32| r.x + r.w * ((g - first) / (end - first)).max(0.0);
        let gy = |y: f32| r.y + r.h * y / tree.population as f32;
        // The strokes that make up one node: from its parent to it.
        let strokes = |i: usize| -> [((f32, f32), (f32, f32)); 2] {
            let n = &tree.nodes[i];
            let p = (n.parent >= 0).then(|| &tree.nodes[n.parent as usize]);
            let here = (gx(n.at), gy(n.y));
            if tree.eco {
                let fork = (gx(n.from), gy(n.y));
                [((fork.0, gy(p.map_or(n.y, |p| p.y))), fork), (fork, here)]
            } else {
                let from = p.map_or(here, |p| (gx(p.at), gy(p.y)));
                [(from, here), (here, here)]
            }
        };
        // Thin the drawing when there are far more branches than pixels.
        let dense = tree.nodes.len() > 60_000;
        for (i, n) in tree.nodes.iter().enumerate() {
            if n.at <= first {
                continue;
            }
            if dense && !tree.eco && n.parent >= 0 && (n.y - tree.nodes[n.parent as usize].y).abs() < 0.01 && n.at as u32 % 2 == 1 {
                continue;
            }
            let col = if n.clan == TRUNK { t.text2 } else { alpha(t.lineage(n.clan), 0.85) };
            for (a, b) in strokes(i) {
                c.line(a, b, 1.0, col);
            }
        }
        // How many ancestors of the last generation lived in each generation.
        let e = c.label(PAD + 16.0, ly + 10.0, "Ancestors", Font::UiBold, t.text) + 10.0;
        let about = if tree.eco { "of the last population, alive at the end of each epoch" } else { "of the last generation, alive in each generation" };
        c.label(e, ly + 10.0, &c.fit(about, Font::UiSmall, PAD + full - 210.0 - e), Font::UiSmall, t.text3);
        let (cy0, ch0) = (ly + 34.0, lane - 62.0);
        let pt = |g: usize| (gx(tree.count_at(g)), cy0 + ch0 - ch0 * tree.count[g] as f32 / tree.population as f32);
        c.rect(r.x, cy0 + ch0, r.w, 1.0, t.border);
        let skip = ((tree.count.len() as f32 / (r.w / 2.0)).ceil() as usize).max(1);
        let shown: Vec<usize> = (0..tree.count.len()).filter(|&g| tree.count_at(g) >= first && (g % skip == 0 || g == last)).collect();
        for pair in shown.windows(2) {
            c.line(pt(pair[0]), pt(pair[1]), 1.6, t.text);
        }
        if let Some(a) = tree.common_ancestor {
            c.rect(gx(a.at), r.y, 1.0, r.h, t.text);
            // On the side where there is room for the words.
            let (x, words) = (gx(a.at), "COMMON ANCESTOR");
            let wide = c.measure(words, Font::MonoSmall);
            let x = if x + 16.0 + wide > r.x + r.w { x - 8.0 - wide } else { x + 8.0 };
            // On a ground of their own, because a branch may pass behind them.
            c.rect(x - 3.0, r.y + 4.0, wide + 6.0, c.line_h(Font::MonoSmall) + 3.0, t.surface);
            c.label(x, r.y + 6.0, words, Font::MonoSmall, t.text);
        }
        let ay = cy0 + ch0 + 2.0;
        let every = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 250.0, 500.0].into_iter().find(|e| (end - first) / e <= (r.w / 70.0).clamp(4.0, 14.0)).unwrap_or(1000.0);
        let mut g = (first / every).ceil() * every;
        while g <= end {
            c.rect(gx(g), ay, 1.0, 4.0, t.border_strong);
            c.label_mid(gx(g), ay + 6.0, &format!("{g:.0}"), Font::MonoSmall, t.text3);
            g += every;
        }
        // The creature under the mouse: its line back to the founder lights
        // up, and a click opens it in the instrument.
        let (mx, my) = (self.mouse.0 - self.side, self.mouse.1 - c.oy);
        self.tree_pick = None;
        if r.has(mx, my) {
            // Nearest by its point, or in an ecological run by its stretch of life.
            let away = |n: &crate::tree::TreeNode| (gx(n.from) - mx).max(mx - gx(n.at)).max(0.0).powi(2) + (gy(n.y) - my).powi(2);
            let near = tree.nodes.iter().enumerate().filter(|(_, n)| n.at >= first).map(|(i, n)| (away(n), i)).min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, i)) = near.filter(|n| n.0 < 14.0 * 14.0) {
                self.tree_pick = Some(i);
                let mut at = i;
                loop {
                    for (a, b) in strokes(at) {
                        c.line(a, b, 2.2, t.mark);
                    }
                    if tree.nodes[at].parent < 0 || tree.nodes[at].from <= first {
                        break;
                    }
                    at = tree.nodes[at].parent as usize;
                }
                let n = &tree.nodes[i];
                c.disc(gx(n.at), gy(n.y), 4.5, t.mark);
                c.ring(gx(n.at), gy(n.y), 7.5, 1.4, alpha(t.mark, 0.5));
                let who = if tree.eco { format!("Creature {}", n.id) } else { format!("Generation {}, slot {}", n.at, n.slot) };
                self.hint(id("tree", i as u64 + 1), &format!("{who}. Click to open this lineage in the instrument"));
            }
        }
        if let Some(g) = self.hover_step(&tree) {
            let x = c.ease(id("cross", 1), if tree.eco { mx } else { gx(g as f32) }, 0.07);
            c.rect(x, r.y, 1.0, r.h, alpha(t.mark, 0.8));
            c.rect(x, cy0, 1.0, ch0, alpha(t.mark, 0.8));
            c.text_right(PAD + full - 16.0, ly + 10.0, &format!("{step} {g}   {} {}", tree.count[g], if tree.count[g] == 1 { "ancestor" } else { "ancestors" }), t.mark);
            if self.tree_pick.is_none() {
                self.hint(id("tree", 0), "Click to open the nearest replay");
            }
        } else {
            c.label_right(PAD + full - 16.0, ly + 10.0, &format!("{} at the end, axis in {step}s", tree.population), Font::UiSmall, t.text3);
        }
        self.hits.push((self.span, Click::TreeAt));
    }

    /// The configs that match the search, as places in `configs`: by name,
    /// brain, or the setting a sweep goes through.
    fn found_configs(&self) -> Vec<usize> {
        let q = self.find_config.trim().to_lowercase();
        let about = |i: &ConfigInfo| match (&i.sweep, &i.parsed) {
            (Some(Ok(sw)), _) => format!("sweep {}", sw.cells.first().map(|c| c.settings.keys().cloned().collect::<Vec<_>>().join(" ")).unwrap_or_default()),
            (_, Ok(cfg)) => cfg.brain.architecture.clone(),
            _ => String::new(),
        };
        (0..self.configs.len()).filter(|&i| q.is_empty() || format!("{} {}", self.configs[i].name, about(&self.configs[i])).to_lowercase().contains(&q)).collect()
    }

    /// Keys of New run. True if the key was used.
    fn launch_key(&mut self, key: Key) -> bool {
        let shown = self.found_configs();
        match key {
            Key::Up | Key::Down => {
                let at = shown.iter().position(|&i| i == self.config);
                let to = match (at, key) {
                    (Some(k), Key::Up) => k.saturating_sub(1),
                    (Some(k), _) => (k + 1).min(shown.len().saturating_sub(1)),
                    (None, _) => 0,
                };
                if let Some(&i) = shown.get(to) {
                    self.act(Click::Config(i));
                    self.reveal(Pane::Configs, to as f32 * CONFIG_ROW, CONFIG_ROW);
                }
            }
            Key::PageUp => self.pans[Pane::File as usize] = (self.pans[Pane::File as usize] - 300.0).max(0.0),
            Key::PageDown => self.pans[Pane::File as usize] += 300.0,
            Key::Char('/') => self.act(Click::FindConfig),
            Key::Esc if !self.find_config.is_empty() => {
                self.find_config.clear();
                self.reveal(Pane::Configs, self.config as f32 * CONFIG_ROW, CONFIG_ROW);
            }
            Key::Char('w') if self.configs.get(self.config).is_some_and(|c| c.sweep.is_none()) => self.act(Click::Live),
            Key::Enter if self.can_start() => self.act(Click::Start),
            _ => return false,
        }
        true
    }

    /// Whether the chosen config can be started: it can be run, and is not
    /// at work already.
    fn can_start(&self) -> bool {
        self.configs.get(self.config).is_some_and(|i| match (&i.sweep, &i.parsed) {
            (Some(sweep), _) => sweep.is_ok(),
            (None, Ok(cfg)) => !self.known(&runner::run_dir(&self.runs_root(), cfg)).is_some_and(|r| r.active),
            _ => false,
        })
    }

    /// Name a button's key inside it, at its right edge.
    fn key_mark(&self, c: &mut Canvas, x: f32, y: f32, w: f32, key: &str, kind: Kind) {
        let col = if kind == Kind::Primary { alpha(c.t.on_accent, 0.7) } else { c.t.text3 };
        c.label_right(x + w - 12.0, y + (CONTROL - c.line_h(Font::MonoSmall)) * 0.5, key, Font::MonoSmall, col);
    }

    fn draw_launch(&mut self, c: &mut Canvas, w: f32, h: f32) {
        let t = c.t;
        let top = self.header(c, "New run", &format!("Configs are files in {}. The app shows them and never edits them.", Self::tidy(&self.root.join("configs"))), w - 2.0 * PAD);
        let configs = self.configs.clone();
        let body = h - top - 20.0;
        if configs.is_empty() {
            self.blank(c, Rect { x: 0.0, y: top, w, h: body }, "No config files found", "Put one YAML file per experiment in the configs folder.");
            return;
        }
        self.config = self.config.min(configs.len() - 1);

        // Configs, in a card on the left, with a search over them.
        let lw = 250.0;
        let shown = self.found_configs();
        c.card(PAD, top, lw, body, RADIUS);
        c.label(PAD + 16.0, top + 14.0, "Configs", Font::UiBold, t.text);
        let count = if shown.len() == configs.len() { configs.len().to_string() } else { format!("{} of {}", shown.len(), configs.len()) };
        c.label_right(PAD + lw - 16.0, top + 14.0, &count, Font::MonoSmall, t.text3);
        let editing = self.edit.as_ref().filter(|e| e.field == Field::Configs).map(|e| e.text.clone());
        let fr = Rect { x: PAD + 10.0, y: top + 40.0, w: lw - 20.0, h: CONTROL };
        self.field(c, fr, editing.as_deref().unwrap_or(&self.find_config.clone()), "Search configs  ( / )", editing.is_some());
        if editing.is_none() {
            self.hits.push((fr, Click::FindConfig));
        }
        let row = CONFIG_ROW;
        let list = Rect { x: PAD + 1.0, y: top + 82.0, w: lw - 2.0, h: body - 88.0 };
        let (y0, from) = self.begin_pane(c, Pane::Configs, list, shown.len() as f32 * row, PAD + lw - 8.0);
        if let Some(at) = shown.iter().position(|&i| i == self.config) {
            let hy = y0 + c.anim(id("cfgsel", 0), at as f32 * row);
            c.round(PAD + 6.0, hy, lw - 12.0, row - 4.0, RADIUS, t.selected);
            c.rect(PAD + 6.0, hy + 10.0, 2.0, row - 24.0, t.accent);
        }
        if shown.is_empty() {
            c.label(PAD + 20.0, y0 + 8.0, "No config matches", Font::UiSmall, t.text3);
        }
        for (k, &i) in shown.iter().enumerate() {
            let info = &configs[i];
            let y = y0 + k as f32 * row;
            if y + row < list.y || y > list.y + list.h {
                continue;
            }
            let r = Rect { x: PAD + 6.0, y, w: lw - 12.0, h: row - 4.0 };
            let chosen = i == self.config;
            let over = c.anim(id("cfgrow", i as u64), if self.hot(r) && !chosen { 1.0 } else { 0.0 });
            if over > 0.01 {
                c.round(r.x, r.y, r.w, r.h, RADIUS, alpha(t.hover, over));
            }
            c.label(PAD + 20.0, y + 7.0, &c.fit(&info.name, Font::UiBold, lw - 40.0), if chosen { Font::UiBold } else { Font::Ui }, if chosen { t.text } else { t.text2 });
            let (sub, col) = match (&info.sweep, &info.parsed) {
                (Some(Ok(sw)), _) => (format!("sweep · {} cells", sw.cells.len()), t.text3),
                (Some(Err(_)), _) => ("sweep with an error".to_string(), t.danger),
                (None, Ok(cfg)) => (format!("{} · {} × {} × {}", cfg.brain.architecture, cfg.population, cfg.lifetime_ticks, cfg.generations), t.text3),
                (None, Err(_)) => ("cannot be run".to_string(), t.danger),
            };
            c.label(PAD + 20.0, y + 25.0, &c.fit(&sub, Font::UiSmall, lw - 40.0), Font::UiSmall, col);
            if self.hot(r) && info.sweep.is_none() && info.parsed.is_ok() {
                self.hint(id("cfgtip", i as u64), "The brain, then creatures × ticks in a life × generations");
            }
            self.hits.push((r, Click::Config(i)));
        }
        self.end_pane(c, list, from);
        let info = configs[self.config].clone();

        // The file itself, as written. In a narrow window the summary takes
        // its place.
        let fx = PAD + lw + GAP;
        let rw = 330.0f32.min(w * 0.34);
        let fw = w - fx - PAD - rw - GAP;
        let rw = if fw > 160.0 { rw } else { w - fx - PAD };
        if fw > 160.0 {
            c.card(fx, top, fw, body, RADIUS);
            let file = info.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            let e = c.label(fx + 16.0, top + 14.0, &c.fit(&file, Font::UiBold, fw - 32.0), Font::UiBold, t.text);
            if e + 70.0 < fx + fw {
                c.label(e + 8.0, top + 14.0, "read only", Font::UiSmall, t.text3);
            }
            c.rect(fx + 1.0, top + 40.0, fw - 2.0, 1.0, t.border);
            let lines: Vec<&str> = info.text.lines().collect();
            let step = c.ch + 3.0;
            let page = Rect { x: fx + 1.0, y: top + 41.0, w: fw - 2.0, h: body - 48.0 };
            let (y0, from) = self.begin_pane(c, Pane::File, page, lines.len() as f32 * step + 18.0, fx + fw - 8.0);
            for (n, line) in lines.iter().enumerate() {
                let y = y0 + 9.0 + n as f32 * step;
                if y + step < page.y || y > page.y + page.h {
                    continue;
                }
                c.label_right(fx + 40.0, y, &(n + 1).to_string(), Font::MonoSmall, t.text3);
                let x = fx + 54.0;
                let room = fx + fw - 18.0 - x;
                let (code, comment) = line.split_once('#').map_or((*line, ""), |(a, _)| (a, &line[a.len()..]));
                let mut e = x;
                match code.split_once(':') {
                    Some((k, v)) => {
                        e = c.text(e, y, &c.fit(&format!("{k}:"), Font::Mono, room), t.text2);
                        e = c.text(e, y, &c.fit(v, Font::Mono, (room - (e - x)).max(0.0)), t.text);
                    }
                    None => e = c.text(e, y, &c.fit(code, Font::Mono, room), t.text),
                }
                if room - (e - x) > 20.0 {
                    c.text(e, y, &c.fit(comment, Font::Mono, room - (e - x)), t.text3);
                }
            }
            self.end_pane(c, page, from);
        }

        // What starting it means, and the controls.
        let x = w - PAD - rw;
        c.card(x, top, rw, body, RADIUS);
        let ix = x + 18.0;
        let iw = rw - 36.0;
        let mut y = top + 14.0;
        if let Some(Ok(sw)) = &info.sweep {
            // A sweep: a grid of configs that runs as many ordinary runs.
            let seeds = self.launch_seeds();
            let steps: f64 = sw.cells.iter().filter_map(|c| c.config.as_ref()).map(|c| c.population as f64 * c.lifetime_ticks as f64 * c.generations as f64).sum::<f64>() * seeds as f64;
            c.label(ix, y, "Sweep", Font::UiBold, t.text);
            y += 30.0;
            let mut rows = vec![("Name".to_string(), sw.name.clone()), ("Cells".to_string(), sw.cells.len().to_string()), ("Runs".to_string(), (sw.cells.len() * seeds as usize).to_string()), ("Creature-steps".to_string(), format!("{steps:.2e}"))];
            if let Some(first) = sw.cells.first() {
                for key in first.settings.keys() {
                    let mut values: Vec<&String> = sw.cells.iter().filter_map(|c| c.settings.get(key)).collect();
                    values.dedup();
                    values.sort();
                    values.dedup();
                    rows.push((key.rsplit('.').next().unwrap_or(key).to_string(), values.iter().map(|v| v.as_str()).collect::<Vec<_>>().join("  ")));
                }
            }
            for (k, v) in rows {
                c.label(ix, y, &k, Font::UiSmall, t.text2);
                c.text_right(ix + iw, y, &c.fit(&v, Font::Mono, iw - 120.0), t.text);
                y += 22.0;
            }
            y += 6.0;
            c.rect(ix, y, iw, 1.0, t.border);
            y += 14.0;
            for (label, value, minus, plus) in [("Seeds per cell", seeds.to_string(), Click::Seeds(-1), Click::Seeds(1)), ("Threads", if self.threads == 0 { "all".into() } else { self.threads.to_string() }, Click::Threads(-1), Click::Threads(1))] {
                c.label(ix, y + (CONTROL - c.ch) * 0.5, label, Font::Ui, t.text);
                let bx = ix + iw - 124.0;
                self.button(c, bx, y, Some(CONTROL), "–", minus, Kind::Secondary, true);
                c.label_mid(bx + 62.0, y + (CONTROL - c.ch) * 0.5, &value, Font::Mono, t.text);
                self.button(c, bx + 92.0, y, Some(CONTROL), "+", plus, Kind::Secondary, true);
                y += CONTROL + 10.0;
            }
            y += 10.0;
            self.button(c, ix, y, Some(iw), "Start sweep", Click::Start, Kind::Primary, true);
            self.key_mark(c, ix, y, iw, "Enter", Kind::Primary);
            y += CONTROL + 18.0;
            for para in ["Every combination of the settings above is one cell, and each cell is an ordinary run with its own frozen config. They appear under Runs.", "Starting again skips finished seeds and resumes the rest. Compare cells afterwards with: em report runs/NAME.sweep.json"] {
                for line in wrap(c, para, Font::UiSmall, iw) {
                    c.label(ix, y, &line, Font::UiSmall, t.text2);
                    y += 18.0;
                }
                y += 6.0;
            }
            return;
        }
        let problem = match &info.sweep {
            Some(Err(e)) => Some(e.clone()),
            _ => info.parsed.as_ref().err().cloned(),
        };
        let cfg = match (&info.parsed, problem) {
            (Ok(cfg), None) => cfg.clone(),
            (_, e) => {
                let e = &e.unwrap_or_default();
                c.label(ix, y, "This file cannot be run", Font::UiBold, t.danger);
                for (i, line) in wrap(c, e, Font::UiSmall, iw).iter().enumerate().take(12) {
                    c.label(ix, y + 28.0 + i as f32 * 18.0, line, Font::UiSmall, t.text2);
                }
                return;
            }
        };
        c.label(ix, y, "Summary", Font::UiBold, t.text);
        y += 30.0;
        let seeds = self.launch_seeds();
        let steps = cfg.population as f64 * cfg.lifetime_ticks as f64 * cfg.generations as f64 * seeds as f64;
        let dir = runner::run_dir(&self.runs_root(), &cfg);
        let exists = self.known(&dir);
        // It may be there and not in the list, while a study is open.
        let there = exists.is_some() || dir.join("manifest.json").is_file();
        let rows = [
            ("Name", cfg.name.clone()),
            ("Config hash", cfg.hash().short()),
            ("Brain", format!("{}, {} hidden", cfg.brain.architecture, cfg.brain.max_hidden)),
            ("Population", cfg.population.to_string()),
            ("Lifetime", format!("{} ticks", cfg.lifetime_ticks)),
            ("Generations", cfg.generations.to_string()),
            ("Fixity", cfg.world.fixity.to_string()),
            ("Reliability", cfg.world.reliability.to_string()),
            ("Probes", if cfg.probes.is_empty() { "none".into() } else { cfg.probes.join(", ") }),
            ("Creature-steps", format!("{steps:.2e}")),
        ];
        for (k, v) in rows {
            c.label(ix, y, k, Font::UiSmall, t.text2);
            c.text_right(ix + iw, y, &c.fit(&v, Font::Mono, iw - 110.0), t.text);
            y += 22.0;
        }
        y += 6.0;
        c.rect(ix, y, iw, 1.0, t.border);
        y += 14.0;
        let stepper = |s: &mut Shell, c: &mut Canvas, y: f32, label: &str, about: &str, value: String, minus: Click, plus: Click| {
            c.label(ix, y + (CONTROL - c.ch) * 0.5, label, Font::Ui, t.text);
            let e = ix + c.measure(label, Font::Ui) + 8.0;
            c.label(e, y + (CONTROL - c.ch) * 0.5, about, Font::UiSmall, t.text3);
            let bx = ix + iw - 124.0;
            s.button(c, bx, y, Some(CONTROL), "–", minus, Kind::Secondary, true);
            c.label_mid(bx + 62.0, y + (CONTROL - c.ch) * 0.5, &value, Font::Mono, t.text);
            s.button(c, bx + 92.0, y, Some(CONTROL), "+", plus, Kind::Secondary, true);
        };
        stepper(self, c, y, "Seeds", "", seeds.to_string(), Click::Seeds(-1), Click::Seeds(1));
        y += CONTROL + 10.0;
        stepper(self, c, y, "Threads", "", if self.threads == 0 { "all".into() } else { self.threads.to_string() }, Click::Threads(-1), Click::Threads(1));
        y += CONTROL + 20.0;
        let running = exists.as_ref().is_some_and(|r| r.active);
        let label = if there { "Continue run" } else { "Start run" };
        self.button(c, ix, y, Some(iw), label, Click::Start, Kind::Primary, !running);
        if !running {
            self.key_mark(c, ix, y, iw, "Enter", Kind::Primary);
        }
        y += CONTROL + 10.0;
        self.button(c, ix, y, Some(iw), "Watch live", Click::Live, Kind::Secondary, true);
        self.key_mark(c, ix, y, iw, "w", Kind::Secondary);
        y += CONTROL + 18.0;
        let note = match &exists {
            Some(r) if r.active => "This config is running now. Open it from Runs.".to_string(),
            Some(r) if r.complete() => "A finished run of this exact config exists. Continue adds any seeds it does not have yet.".to_string(),
            None if there => "A run of this exact config exists. Continue picks it up where it is.".to_string(),
            Some(_) => "A stopped run of this exact config exists. Continue picks up from its last checkpoint.".to_string(),
            None => format!("Writes to runs/{}", dir.file_name().unwrap().to_string_lossy()),
        };
        for para in [note.as_str(), "A run started here works in the background and keeps going if this window is closed.", "Watch live opens one world of this config in the instrument without saving a run."] {
            for line in wrap(c, para, Font::UiSmall, iw) {
                if y + 18.0 > top + body - 8.0 {
                    return;
                }
                c.label(ix, y, &line, Font::UiSmall, t.text2);
                y += 18.0;
            }
            y += 6.0;
        }
    }
}
