//! Design tokens. Every colour on screen comes from the current `Theme`,
//! so light and dark are two tables and nothing else.

use crate::draw::{mix, rgb, Color};

#[derive(Clone, Copy, PartialEq)]
pub struct Theme {
    /// Window background.
    pub bg: Color,
    /// The sidebar, one step back from the window.
    pub chrome: Color,
    /// Cards and panels.
    pub surface: Color,
    /// A hovered row or control.
    pub hover: Color,
    /// A selected row or control.
    pub selected: Color,
    /// Wells that hold data: the world, plots, traces.
    pub well: Color,
    pub border: Color,
    pub border_strong: Color,
    pub text: Color,
    pub text2: Color,
    pub text3: Color,
    /// Interface accent: navigation, primary buttons, focus. Ink, not a hue.
    pub accent: Color,
    pub on_accent: Color,
    /// The thing under study: selected creature, time cursor, chosen seed.
    pub mark: Color,
    pub success: Color,
    pub warning: Color,
    pub danger: Color,
    /// Food cues. The same colour marks a cue everywhere.
    pub cue: [Color; 4],
    /// Positive and negative activity, and the cell at zero.
    pub pos: Color,
    pub neg: Color,
    pub cell: Color,
    pub shadow: Color,
    /// Chroma and base lightness of lineage tints.
    pub tint: (f32, f32),
}

// Paper and ink. Everything is grey except the data, and one red marks
// the thing under study: the chosen creature, the time cursor, the open
// run. Cobalt and ochre are the two food cues, so a cue never reads as
// the mark.

pub const DARK: Theme = Theme {
    bg: rgb(0x0a0b0e),
    chrome: rgb(0x0f1013),
    surface: rgb(0x0a0b0e),
    hover: rgb(0x16171c),
    selected: rgb(0x1d1f25),
    well: rgb(0x0e0f12),
    border: rgb(0x23252c),
    border_strong: rgb(0x3a3d46),
    text: rgb(0xf2f1ec),
    text2: rgb(0xbdbdb7),
    text3: rgb(0x85878e),
    accent: rgb(0xf2f1ec),
    on_accent: rgb(0x0a0b0e),
    mark: rgb(0xff5b3d),
    success: rgb(0x5fd08e),
    warning: rgb(0xe0a63a),
    danger: rgb(0xff6a4f),
    cue: [rgb(0x8aa0ff), rgb(0xe5b04a), rgb(0x8fc06a), rgb(0xc98ad0)],
    pos: rgb(0xe5a33a),
    neg: rgb(0x7391ff),
    cell: rgb(0x16171c),
    shadow: [0, 0, 0, 110],
    tint: (0.26, 0.58),
};

pub const LIGHT: Theme = Theme {
    bg: rgb(0xffffff),
    chrome: rgb(0xf6f6f3),
    surface: rgb(0xffffff),
    hover: rgb(0xf3f3ef),
    selected: rgb(0xebebe5),
    well: rgb(0xf9f9f6),
    border: rgb(0xe6e6e1),
    border_strong: rgb(0xcdcdc7),
    text: rgb(0x0b0c0f),
    text2: rgb(0x46484e),
    text3: rgb(0x787b82),
    accent: rgb(0x0b0c0f),
    on_accent: rgb(0xffffff),
    mark: rgb(0xe0321c),
    success: rgb(0x1d7a46),
    warning: rgb(0xa86a00),
    danger: rgb(0xc42a17),
    cue: [rgb(0x2347d6), rgb(0xc98a12), rgb(0x4f7d33), rgb(0x8c3d8f)],
    pos: rgb(0xc98a12),
    neg: rgb(0x2347d6),
    cell: rgb(0xefefea),
    shadow: [11, 12, 15, 30],
    tint: (0.34, 0.34),
};

impl Theme {
    pub fn named(dark: bool) -> Theme {
        if dark {
            DARK
        } else {
            LIGHT
        }
    }

    /// A blend of two themes, for the fade when the theme is switched.
    pub fn blend(a: &Theme, b: &Theme, k: f32) -> Theme {
        if k <= 0.0 {
            return *a;
        }
        if k >= 1.0 {
            return *b;
        }
        let m = |x: Color, y: Color| mix(x, y, k);
        let f = |x: f32, y: f32| x + (y - x) * k;
        Theme {
            bg: m(a.bg, b.bg),
            chrome: m(a.chrome, b.chrome),
            surface: m(a.surface, b.surface),
            hover: m(a.hover, b.hover),
            selected: m(a.selected, b.selected),
            well: m(a.well, b.well),
            border: m(a.border, b.border),
            border_strong: m(a.border_strong, b.border_strong),
            text: m(a.text, b.text),
            text2: m(a.text2, b.text2),
            text3: m(a.text3, b.text3),
            accent: m(a.accent, b.accent),
            on_accent: m(a.on_accent, b.on_accent),
            mark: m(a.mark, b.mark),
            success: m(a.success, b.success),
            warning: m(a.warning, b.warning),
            danger: m(a.danger, b.danger),
            cue: [m(a.cue[0], b.cue[0]), m(a.cue[1], b.cue[1]), m(a.cue[2], b.cue[2]), m(a.cue[3], b.cue[3])],
            pos: m(a.pos, b.pos),
            neg: m(a.neg, b.neg),
            cell: m(a.cell, b.cell),
            shadow: m(a.shadow, b.shadow),
            tint: (f(a.tint.0, b.tint.0), f(a.tint.1, b.tint.1)),
        }
    }

    /// Colour of a value in [-1, 1]: warm for positive, cool for negative.
    pub fn heat(&self, v: f32) -> Color {
        mix(self.cell, if v >= 0.0 { self.pos } else { self.neg }, v.abs().min(1.0).sqrt())
    }

    /// A tint for a lineage. Soft, so it is never mistaken for a food cue.
    pub fn lineage(&self, root: u32) -> Color {
        let h = (root as f32 * 0.618_034).fract() * 6.0;
        let (c, m) = self.tint;
        let x = c * (1.0 - (h % 2.0 - 1.0).abs());
        let (r, g, b) = match h as u32 {
            0 => (c, x, 0.0),
            1 => (x, c, 0.0),
            2 => (0.0, c, x),
            3 => (0.0, x, c),
            4 => (x, 0.0, c),
            _ => (c, 0.0, x),
        };
        [((r + m) * 255.0) as u8, ((g + m) * 255.0) as u8, ((b + m) * 255.0) as u8, 255]
    }
}

fn settings_file() -> Option<std::path::PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME").map(std::path::PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".config")))?;
    Some(base.join("evolving-minds").join("theme"))
}

/// The theme chosen last time, dark if none.
pub fn load_choice() -> bool {
    settings_file().and_then(|p| std::fs::read_to_string(p).ok()).map_or(true, |s| s.trim() != "light")
}

pub fn save_choice(dark: bool) {
    if let Some(p) = settings_file() {
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(p, if dark { "dark\n" } else { "light\n" });
    }
}

/// A yes/no setting kept between sessions, by name.
pub fn load_flag(name: &str) -> bool {
    settings_file().map(|p| p.with_file_name(name)).and_then(|p| std::fs::read_to_string(p).ok()).is_some_and(|s| s.trim() == "on")
}

pub fn save_flag(name: &str, on: bool) {
    if let Some(p) = settings_file().map(|p| p.with_file_name(name)) {
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(p, if on { "on\n" } else { "off\n" });
    }
}

fn sidebar_file() -> Option<std::path::PathBuf> {
    settings_file().map(|p| p.with_file_name("sidebar"))
}

/// Whether the user folded or opened the sidebar by hand last time.
pub fn load_sidebar() -> Option<bool> {
    let s = std::fs::read_to_string(sidebar_file()?).ok()?;
    match s.trim() {
        "folded" => Some(true),
        "open" => Some(false),
        _ => None,
    }
}

pub fn save_sidebar(folded: bool) {
    if let Some(p) = sidebar_file() {
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(p, if folded { "folded\n" } else { "open\n" });
    }
}
