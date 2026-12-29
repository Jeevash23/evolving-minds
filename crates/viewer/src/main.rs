//! `em-view`: the Evolving Minds app.

mod app;
mod critter;
mod data;
mod draw;
mod figure;
mod gpu;
mod shell;
mod theme;
mod tree;

use em_engine::Config;
use shell::{Screen, Shell};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const HELP: &str = "\
em-view: the Evolving Minds app

  em-view                                   open the app on the list of runs
  em-view <replay.emr>                      open a replay in the instrument
  em-view --live <config.yaml> [--seed K]   run a world live from generation 0
  em-view --run <run-dir> [--seed K]        open a run's curves across generations
  em-view --run <run-dir> --checkpoint GEN [--seed K]
                                            live the generation of a checkpoint again in the instrument.
                                            GEN is a generation, or last for the final population

Options
  --screen NAME          start on runs, run, instrument, lineage or launch
  --sweep NAME           open a sweep on its grid, e.g. --sweep demo
  --runs DIR             look for runs in DIR instead of runs/ in the project, e.g. a sweep written to /tmp
  --converge FILE        read how alike the seeds of each cell ended from this em converge reply, instead
                         of NAME.converge.json beside the sweep. Keys 5, 6 and 7 on the grid show it
  --verdict old          lead with the old verdict on choosing by cue (a share above 0.5) on the grid's
                         Alike measures. The stricter verdict (above 0.6) leads otherwise. v switches
  --interventions FILE   re-apply the interventions of a saved log (instrument)
  --log FILE             where interventions are logged (default: next to the replay)
  --do \"CMD; CMD\"        run instrument commands first, e.g. \"goto 150; select best; unit 1 3; knockout\"
  --screenshot FILE.png  draw one frame to a PNG without opening a window, then exit
  --keys \"down r\"        with --screenshot: press these keys first (enter esc up down left right space
                         delete pgup pgdn, or text)
  --click \"X,Y X,Y\"      with --screenshot: click these points first, after any --keys
  --size WxH             window or screenshot size in pixels (default 1600x900)
  --theme light|dark     colours to use (default: the theme chosen last time)

Screens
  F1 runs   F2 run   F3 instrument   F4 lineage   F5 new run   Esc back
  F6 or ctrl+t   switch between light and dark

Runs
  up/down move   enter open   / search   s order   r rename   n note   p pin
  delete move to the trash   u undo   t the trash   esc the folder above   ? all keys

Run            up/down move over the seeds   enter choose one   click a title to enlarge a plot
Sweep grid     arrows move over the tiles   enter open   space choose for comparing
New run        up/down choose a config   / search   enter start   w watch live

Instrument keys
  space play/pause   left/right step (shift 10, ctrl 100)   home/end   [ ] speed
  click or tab or b  select a creature     click or up/down  choose a unit of its brain
  k knock out or restore the unit   f drop food at the mouse   1-4 food cue
  m bookmark   , . previous/next bookmark   n next generation   c clear interventions
  pgup/pgdn previous/next generation kept    : or / or ctrl+p   command palette
  r rays   t trail   l lineage/energy colour   ? all keys   q quit
";

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}

/// The project folder: where this program was built, or else here.
fn project_root() -> PathBuf {
    let here = std::env::current_dir().unwrap_or_default();
    if here.join("configs").is_dir() {
        return here;
    }
    let exe = std::env::current_exe().ok().and_then(|e| e.canonicalize().ok());
    exe.as_deref().and_then(|e| e.ancestors().nth(3)).filter(|r| r.join("configs").is_dir()).map(Path::to_path_buf).unwrap_or(here)
}

/// The way from the project's runs to a folder in them, which is empty for
/// the runs themselves. None for a folder elsewhere, and in a project that
/// has no runs yet. `dir` has its links resolved.
fn inside(runs: &Path, dir: &Path) -> Option<PathBuf> {
    dir.strip_prefix(runs.canonicalize().ok()?).ok().map(Path::to_path_buf)
}

/// Every option the app takes. Each is followed by a value.
const OPTIONS: [&str; 20] = [
    "--live", "--run", "--seed", "--checkpoint", "--screen", "--sweep", "--runs", "--converge", "--verdict", "--interventions", "--log", "--do", "--screenshot", "--keys", "--click", "--hover", "--size", "--theme", "--sidebar",
    "--icon",
];

/// What is wrong with the arguments, if anything. A mistyped option must
/// be said and must not open a window, so everything is checked before
/// anything is drawn: an option the app does not have, an option with no
/// value, and a word that is neither an option nor a replay file.
fn mistake(args: &[String]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if OPTIONS.contains(&a) {
            if i + 1 >= args.len() {
                return Some(format!("{a} wants a value. See em-view --help"));
            }
            i += 2;
        } else if a.starts_with('-') {
            return Some(format!("unknown option '{a}'. See em-view --help"));
        } else if !a.ends_with(".emr") {
            return Some(format!("'{a}' is not an option or a replay file (.emr). A run folder is opened with --run. See em-view --help"));
        } else {
            i += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{inside, mistake};
    use std::path::{Path, PathBuf};

    /// A run opened with --run is listed with the runs beside it. In a
    /// project with no runs folder that is never a folder of the project.
    #[test]
    fn a_run_elsewhere_is_not_taken_for_one_of_the_project() {
        let at = std::env::temp_dir().join(format!("em-view-inside-{}", std::process::id()));
        std::fs::create_dir_all(at.join("elsewhere")).unwrap();
        let at = at.canonicalize().unwrap();
        let runs = at.join("runs");
        assert_eq!(inside(&runs, &at.join("elsewhere")), None);
        std::fs::create_dir_all(runs.join("study")).unwrap();
        assert_eq!(inside(&runs, &at.join("elsewhere")), None);
        assert_eq!((inside(&runs, &runs), inside(&runs, &runs.join("study"))), (Some(PathBuf::new()), Some(Path::new("study").to_path_buf())));
        let _ = std::fs::remove_dir_all(at);
    }

    #[test]
    fn a_mistyped_option_is_said_and_opens_nothing() {
        let args = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        for ok in ["", "runs/x/seed-000/replays/gen-000020.emr", "--live configs/a.yaml --seed 3", "--sweep demo --converge f.json --keys 5 --screenshot out.png", "--run runs/x --screen lineage --theme light --size 1200x800", "--do --strange-but-a-value"] {
            assert_eq!(mistake(&args(ok)), None, "{ok}");
        }
        for (wrong, says) in [("--replay-help", "unknown option"), ("--sweep demo --verdct old", "unknown option"), ("-x", "unknown option"), ("--sweep", "wants a value"), ("runs/x", "not an option or a replay file"), ("--live a.yaml extra", "not an option or a replay file")] {
            let said = mistake(&args(wrong)).unwrap_or_else(|| panic!("'{wrong}' was accepted"));
            assert!(said.contains(says), "{wrong}: {said}");
        }
    }
}

fn main() {
    em_engine::store::stop_on_panic();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return;
    }
    if let Some(what) = mistake(&args) {
        fail(what);
    }
    let size = opt("--size")
        .map(|s| {
            let (w, h) = s.split_once('x').unwrap_or_else(|| fail("--size wants WxH"));
            (w.parse::<u32>().unwrap_or_else(|_| fail("--size wants WxH")), h.parse::<u32>().unwrap_or_else(|_| fail("--size wants WxH")))
        })
        .unwrap_or((1600, 900));
    if let Some(path) = opt("--icon") {
        // The app's own icon, drawn by the same code that draws the app.
        let n = 256usize;
        let mut c = draw::Canvas::new(2.0, theme::DARK);
        let t = c.t;
        // The mark of the sidebar on a square of paper: an ink ring with
        // one red point inside it.
        let (paper, ink, red) = (theme::LIGHT.bg, theme::LIGHT.text, theme::LIGHT.mark);
        let _ = t;
        c.round(16.0, 16.0, 224.0, 224.0, 40.0, paper);
        c.ring(128.0, 128.0, 70.0, 11.0, ink);
        c.disc(152.0, 104.0, 22.0, red);
        let big = c.rasterise(n * 2, n * 2, [0, 0, 0, 0]);
        // Keep the corners clear: alpha comes from the rounded tile itself.
        let mut px = draw::halve(&big, n * 2, n * 2);
        for y in 0..n {
            for x in 0..n {
                let a = draw::round_cover((x as f32 + 0.5 - 128.0).abs(), (y as f32 + 0.5 - 128.0).abs(), 112.0, 112.0, 40.0, 0.0);
                px[(y * n + x) * 4 + 3] = (a * 255.0) as u8;
            }
        }
        draw::write_png(Path::new(&path), &px, n, n).unwrap_or_else(|e| fail(e));
        println!("{path}");
        return;
    }
    let shot = opt("--screenshot").map(PathBuf::from);
    let root = project_root();
    let absolute = |p: &str| std::fs::canonicalize(p).unwrap_or_else(|e| fail(format!("{p}: {e}")));

    if let Some(dir) = opt("--runs") {
        data::set_runs_dir(absolute(&dir));
    } else if let Some(dir) = opt("--run") {
        // A run that is not in the project's runs/ folder, such as a cell
        // of a sweep written to a folder of its own. The app lists the
        // folder the run is in, or the run would never appear.
        let run = absolute(&dir);
        if !run.join("manifest.json").is_file() {
            fail(format!("{dir} is not a run folder. It has no manifest.json"));
        }
        if let Some(parent) = run.parent() {
            // Inside the project's runs it is one of the folders the list
            // can step through. Anywhere else it is the only one.
            let runs = root.join("runs");
            match inside(&runs, parent) {
                Some(part) => data::list_folder((!part.as_os_str().is_empty()).then(|| runs.join(part))),
                None => data::set_runs_dir(parent.to_path_buf()),
            }
        }
    }
    if let Some(file) = opt("--converge") {
        data::set_converge_file(absolute(&file));
    }
    let old_verdict = match opt("--verdict").as_deref() {
        None | Some("strict") => false,
        Some("old") => true,
        Some(other) => fail(format!("--verdict wants strict or old, not '{other}'")),
    };
    let mut shell = Shell::new(root, Arc::new(Mutex::new(data::Shared::default())));
    shell.logging = shot.is_none();
    shell.old_verdict = old_verdict;
    shell.log_to = opt("--log").map(PathBuf::from);
    shell.dark = match opt("--theme").as_deref() {
        Some("light") => false,
        Some("dark") => true,
        Some(other) => fail(format!("--theme wants light or dark, not '{other}'")),
        None => theme::load_choice(),
    };
    if shot.is_none() {
        shell.folded = theme::load_sidebar();
    }
    if opt("--sidebar").as_deref() == Some("folded") {
        shell.folded = Some(true);
    }
    let seed = opt("--seed").map(|s| s.parse::<u32>().unwrap_or_else(|_| fail("--seed wants a number")));
    if let Some(cfg) = opt("--live") {
        let cfg = Config::load_new(Path::new(&cfg)).unwrap_or_else(|e| fail(e));
        shell.open_live(cfg, seed.unwrap_or(0)).unwrap_or_else(|e| fail(e));
    } else if let Some(path) = args.iter().find(|a| a.ends_with(".emr")) {
        shell.open_replay(&absolute(path)).unwrap_or_else(|e| fail(e));
    }
    if let Some(dir) = opt("--run") {
        let dir = absolute(&dir);
        shell.open_run(dir.clone());
        shell.seed = seed;
        if let Some(at) = opt("--checkpoint") {
            let gen = if at == "last" { None } else { Some(at.parse::<u32>().unwrap_or_else(|_| fail(format!("--checkpoint wants a generation or last, not '{at}'")))) };
            let seed = seed.or_else(|| em_engine::runner::load_run(&dir).ok().and_then(|r| r.1.seeds.first().copied())).unwrap_or(0);
            shell.open_checkpoint(&dir, seed, gen).unwrap_or_else(|e| fail(e));
        }
    } else if opt("--checkpoint").is_some() {
        fail("--checkpoint wants the run it is of, with --run");
    }
    if let Some(name) = opt("--sweep") {
        if !data::sweep_file(&shell.root, &name).is_file() {
            fail(data::no_sweep(&shell.root, &name));
        }
        shell.open_sweep(name);
    }
    if let Some(name) = opt("--screen") {
        shell.screen = match name.as_str() {
            "runs" => Screen::Runs,
            "run" => Screen::Run,
            "instrument" => Screen::Instrument,
            "lineage" => Screen::Lineage,
            "launch" => Screen::Launch,
            "sweep" => Screen::Sweep,
            other => fail(format!("no screen '{other}'")),
        };
        // The instrument of a run shows the latest generation it kept.
        if shell.screen == Screen::Instrument && shell.app.is_none() && shell.run_dir.is_some() {
            match shell.open_latest() {
                Ok(m) => shell.say(m),
                Err(e) => fail(e),
            }
        }
    }
    if let Some(app) = &mut shell.app {
        if let Some(file) = opt("--interventions") {
            let n = app.s.load_interventions(Path::new(&file)).unwrap_or_else(|e| fail(e));
            eprintln!("re-applied {n} interventions from {file}");
        }
        if let Some(script) = opt("--do") {
            for cmd in script.split(';') {
                match app.command(cmd.trim()) {
                    Ok(m) if !m.is_empty() => eprintln!("{}: {m}", cmd.trim()),
                    Ok(_) => {}
                    Err(e) => fail(format!("--do \"{}\": {e}", cmd.trim())),
                }
            }
        }
    }
    match shot {
        Some(path) => {
            // No reader thread here: read what the screen needs, twice,
            // because the first pass only learns what is wanted.
            let (w, h) = (size.0 as usize, size.1 as usize);
            // Counting the runs of the folders beside them has a time limit.
            let read = |shell: &mut Shell| {
                shell.sync();
                data::refresh(&shell.root, &shell.shared);
                if shell.screen == Screen::Runs && data::count_folders(&shell.root, std::time::Duration::from_secs(5), false) {
                    data::refresh(&shell.root, &shell.shared);
                }
            };
            for _ in 0..2 {
                read(&mut shell);
            }
            if let Some(at) = opt("--hover") {
                let (x, y) = at.split_once(',').unwrap_or_else(|| fail("--hover wants X,Y"));
                shell.pointing = true;
                shell.mouse_move(x.parse().unwrap_or(0.0), y.parse().unwrap_or(0.0));
            }
            // Drawn at twice the size and averaged down, for smooth edges.
            let mut canvas = draw::Canvas::new(2.0, shell.theme());
            if let Some(keys) = opt("--keys") {
                // Keys act on what is on screen, so draw it once first.
                shell.draw(&mut canvas, w as f32, h as f32);
                for key in keys.split_whitespace() {
                    shell.script(key);
                    // A key that opened a folder needs its list before the next.
                    if !shell.listed() {
                        read(&mut shell);
                    }
                    shell.draw(&mut canvas, w as f32, h as f32);
                }
                for _ in 0..2 {
                    read(&mut shell);
                }
            }
            if let Some(clicks) = opt("--click") {
                // Clicks land on what is on screen, one after the other.
                for at in clicks.split_whitespace() {
                    let (x, y) = at.split_once(',').unwrap_or_else(|| fail("--click wants X,Y"));
                    let (x, y) = (x.parse().unwrap_or_else(|_| fail("--click wants X,Y")), y.parse().unwrap_or_else(|_| fail("--click wants X,Y")));
                    // The mouse arrives before it presses, as a hand's does.
                    shell.mouse_move(x, y);
                    shell.draw(&mut canvas, w as f32, h as f32);
                    shell.mouse_down(x, y);
                    shell.mouse_up();
                    for _ in 0..2 {
                        read(&mut shell);
                    }
                }
            }
            shell.draw(&mut canvas, w as f32, h as f32);
            shell.draw(&mut canvas, w as f32, h as f32);
            let big = canvas.rasterise(w * 2, h * 2, canvas.t.bg);
            draw::write_png(&path, &draw::halve(&big, w * 2, h * 2), w, h).unwrap_or_else(|e| fail(e));
            println!("{}", path.display());
        }
        None => gpu::run(shell, "Evolving Minds".into(), size),
    }
}
