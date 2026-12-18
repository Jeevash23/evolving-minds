//! A small immediate-mode draw list: rectangles, rounded rectangles,
//! triangles and text in several fonts. The window draws it on the GPU.
//! The --screenshot path rasterises the very same list on the CPU, so a
//! screenshot shows what the window shows.
//!
//! The canvas also carries the theme and a tiny animation store, because
//! every widget needs both while it draws.

use crate::theme::Theme;
use font8x8::UnicodeFonts;
use std::collections::HashMap;

pub type Color = [u8; 4];

pub const fn rgb(hex: u32) -> Color {
    [(hex >> 16) as u8, (hex >> 8) as u8, hex as u8, 255]
}
pub fn alpha(c: Color, a: f32) -> Color {
    [c[0], c[1], c[2], (c[3] as f32 * a.clamp(0.0, 1.0)) as u8]
}
pub fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

/// A stable id for an animated value.
pub fn id(name: &str, n: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for b in name.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// The type styles of the app. A serif for titles, sans for words, mono
/// for numbers, labels and code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Font {
    Mono,
    MonoSmall,
    Ui,
    UiSmall,
    UiBold,
    Title,
    /// The name of the app in the sidebar.
    Brand,
    /// A large number that is the point of a tile.
    Figure,
}

const FONTS: [(Font, usize, f32); 8] = [(Font::Mono, 0, 12.0), (Font::MonoSmall, 0, 10.5), (Font::Ui, 1, 13.0), (Font::UiSmall, 1, 11.5), (Font::UiBold, 2, 13.0), (Font::Title, 3, 27.0), (Font::Brand, 3, 21.0), (Font::Figure, 2, 21.0)];

pub enum Prim {
    /// Axis-aligned, in device pixels. `u0 < 0` is a plain fill, otherwise
    /// (u0, v0) is the top-left texel of a glyph of the same size.
    Rect { x0: f32, y0: f32, x1: f32, y1: f32, u0: f32, v0: f32, c: Color },
    Tri { p: [(f32, f32); 3], c: Color },
    /// A rounded rectangle with smooth edges. `stroke` 0 fills it, a
    /// positive value draws an outline that wide, a negative value draws a
    /// soft shadow blurred by that much.
    /// `c` is the colour at the top edge and `c2` at the bottom.
    Round { x0: f32, y0: f32, x1: f32, y1: f32, r: f32, stroke: f32, c: Color, c2: Color },
    /// From here on, draw only inside this rectangle (device pixels).
    /// A huge rectangle means no clipping.
    Clip { x0: f32, y0: f32, x1: f32, y1: f32 },
}

#[derive(Clone, Copy, Default)]
struct Glyph {
    u: f32,
    v: f32,
    w: f32,
    h: f32,
    dx: f32,
    dy: f32,
    advance: f32,
}

struct Face {
    glyphs: Vec<Glyph>,
    ascent: f32,
    height: f32,
}

/// Every glyph of every font, packed in rows. The first texels are solid.
pub struct Atlas {
    pub w: usize,
    pub h: usize,
    pub alpha: Vec<u8>,
    faces: Vec<Face>,
    chars: Vec<char>,
}

const EXTRA: &str = "·←→↑↓×±…▾–";

/// The fonts built into the app, so it looks the same on every machine.
/// Each is under the SIL Open Font License, in `crates/viewer/fonts/`.
const BUILT_IN: [&[u8]; 4] = [
    include_bytes!("../fonts/IBMPlexMono-Regular.ttf"),
    include_bytes!("../fonts/InstrumentSans-Regular.ttf"),
    include_bytes!("../fonts/InstrumentSans-Medium.ttf"),
    include_bytes!("../fonts/InstrumentSerif-Regular.ttf"),
];

/// Mono, sans, strong sans and serif. A font file named in the matching
/// environment variable takes the place of the built-in one.
fn find_fonts() -> [Option<fontdue::Font>; 4] {
    let settings = fontdue::FontSettings::default;
    let chosen = |var: &str, k: usize| {
        std::env::var(var)
            .ok()
            .filter(|p| p.ends_with(".ttf") || p.ends_with(".otf"))
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|bytes| fontdue::Font::from_bytes(bytes, settings()).ok())
            .or_else(|| fontdue::Font::from_bytes(BUILT_IN[k], settings()).ok())
    };
    [chosen("EM_VIEW_FONT", 0), chosen("EM_VIEW_UI_FONT", 1), chosen("EM_VIEW_UI_FONT_BOLD", 2), chosen("EM_VIEW_TITLE_FONT", 3)]
}

impl Atlas {
    pub fn new(scale: f32) -> Atlas {
        let chars: Vec<char> = (32u8..127).map(|b| b as char).chain(EXTRA.chars()).collect();
        let fonts = find_fonts();
        let w = 1024usize;
        // A solid block for plain fills.
        let mut alpha = vec![0u8; w * 8];
        for y in 0..8 {
            alpha[y * w..y * w + 8].fill(255);
        }
        let (mut pen_x, mut pen_y, mut row_h) = (10usize, 0usize, 8usize);
        let mut faces = Vec::new();
        for (_, which, size) in FONTS {
            let px = size * scale;
            // Fall back along sans, mono, then the 8x8 bitmap font.
            let font = [which, 1, 0].iter().find_map(|&k| fonts[k].as_ref());
            let (ascent, height) = match font {
                Some(f) => {
                    let lm = f.horizontal_line_metrics(px).unwrap();
                    (lm.ascent.round(), (lm.ascent - lm.descent).ceil() + 1.0)
                }
                None => {
                    let k = (px / 10.0).round().max(1.0);
                    (8.0 * k, 10.0 * k)
                }
            };
            let mut glyphs = Vec::with_capacity(chars.len());
            for &ch in &chars {
                // A glyph the font lacks (arrows, in most sans fonts) is
                // borrowed from the monospace font, on the same baseline.
                let has = |f: &&fontdue::Font| ch == ' ' || f.lookup_glyph_index(ch) != 0;
                let mut source = font.filter(has).or(fonts[0].as_ref().filter(has)).or(font);
                // The serif's figures are old style, and its 1 reads as an l,
                // so "h1" looks like "hl". Serif text takes its figures from
                // the sans, a little smaller, on the same baseline.
                let mut size = px;
                if which == 3 && ch.is_ascii_digit() && fonts[3].is_some() {
                    if let Some(sans) = fonts[1].as_ref() {
                        source = Some(sans);
                        size = px * 0.86;
                    }
                }
                let (gw, gh, dx, dy, advance, bitmap) = match source {
                    Some(f) => {
                        let (m, bitmap) = f.rasterize(ch, size);
                        (m.width, m.height, m.xmin as f32, ascent - (m.ymin + m.height as i32) as f32, m.advance_width, bitmap)
                    }
                    None => {
                        let k = (px / 10.0).round().max(1.0) as usize;
                        let fallback = match ch {
                            '·' | '…' => '.',
                            '←' => '<',
                            '→' => '>',
                            '↑' => '^',
                            '↓' | '▾' => 'v',
                            '×' => 'x',
                            '±' => '+',
                            '–' => '-',
                            c => c,
                        };
                        let g = font8x8::BASIC_FONTS.get(fallback).unwrap_or([0; 8]);
                        let mut bm = vec![0u8; 64 * k * k];
                        for y in 0..8 * k {
                            for x in 0..8 * k {
                                if g[y / k] >> (x / k) & 1 == 1 {
                                    bm[y * 8 * k + x] = 255;
                                }
                            }
                        }
                        (8 * k, 8 * k, 0.0, k as f32, (8 * k) as f32, bm)
                    }
                };
                if pen_x + gw + 1 > w {
                    pen_x = 0;
                    pen_y += row_h + 1;
                    row_h = 0;
                }
                row_h = row_h.max(gh);
                let need = (pen_y + gh + 1) * w;
                if alpha.len() < need {
                    alpha.resize(need, 0);
                }
                for y in 0..gh {
                    alpha[(pen_y + y) * w + pen_x..(pen_y + y) * w + pen_x + gw].copy_from_slice(&bitmap[y * gw..(y + 1) * gw]);
                }
                glyphs.push(Glyph { u: pen_x as f32, v: pen_y as f32, w: gw as f32, h: gh as f32, dx, dy, advance });
                pen_x += gw + 1;
            }
            faces.push(Face { glyphs, ascent, height });
        }
        let h = (alpha.len() / w + 1).next_power_of_two();
        alpha.resize(w * h, 0);
        Atlas { w, h, alpha, faces, chars }
    }

    fn index(&self, ch: char) -> usize {
        match ch {
            ' '..='~' => ch as usize - 32,
            _ => self.chars.iter().position(|&c| c == ch).unwrap_or('?' as usize - 32),
        }
    }
}

fn face(font: Font) -> usize {
    FONTS.iter().position(|f| f.0 == font).unwrap()
}

/// Coordinates given to a canvas are logical pixels. `scale` turns them
/// into device pixels.
pub struct Canvas {
    pub prims: Vec<Prim>,
    pub atlas: Atlas,
    pub scale: f32,
    /// Size of one monospace character cell, in logical pixels.
    pub cw: f32,
    pub ch: f32,
    /// Added to every coordinate, so a screen can draw as if it began at (0, 0).
    pub ox: f32,
    pub oy: f32,
    /// Multiplies the alpha of everything drawn. Used for fades.
    pub opacity: f32,
    /// The colours in use right now.
    pub t: Theme,
    /// Seconds since the last frame. Zero makes every animation jump to
    /// its end, which is what a screenshot wants.
    pub dt: f32,
    anims: HashMap<u64, f32>,
    /// True while some animation has not yet settled.
    pub moving: bool,
}

impl Canvas {
    pub fn new(scale: f32, theme: Theme) -> Canvas {
        let atlas = Atlas::new(scale);
        let mono = &atlas.faces[0];
        let (cw, ch) = (mono.glyphs[('0' as usize) - 32].advance.round() / scale, mono.height / scale);
        Canvas { prims: Vec::new(), atlas, scale, cw, ch, ox: 0.0, oy: 0.0, opacity: 1.0, t: theme, dt: 0.0, anims: HashMap::new(), moving: false }
    }

    // ---- animation ----

    /// Ease the value stored under `key` towards `target` and return it.
    /// `time` is roughly how long it takes to settle, in seconds.
    pub fn ease(&mut self, key: u64, target: f32, time: f32) -> f32 {
        let dt = self.dt;
        let v = self.anims.entry(key).or_insert(target);
        if dt <= 0.0 || (*v - target).abs() < 0.002 * target.abs().max(1.0) {
            *v = target;
        } else {
            // Exponential approach: about 95% of the way after `time`.
            *v += (target - *v) * (1.0 - (-3.0 * dt / time.max(0.001)).exp());
            self.moving = true;
        }
        *v
    }

    /// Ease with the standard quick timing of the app (about 160 ms).
    pub fn anim(&mut self, key: u64, target: f32) -> f32 {
        self.ease(key, target, 0.16)
    }

    /// Start an animated value from `value` on the next `ease`.
    pub fn set(&mut self, key: u64, value: f32) {
        self.anims.insert(key, value);
    }

    // ---- shapes ----

    fn tone(&self, c: Color) -> Color {
        if self.opacity >= 1.0 {
            c
        } else {
            alpha(c, self.opacity)
        }
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, c: Color) {
        let s = self.scale;
        let (x, y) = (x + self.ox, y + self.oy);
        let (x0, y0) = ((x * s).round(), (y * s).round());
        let (x1, y1) = (((x + w) * s).round().max(x0 + 1.0), ((y + h) * s).round().max(y0 + 1.0));
        let c = self.tone(c);
        self.prims.push(Prim::Rect { x0, y0, x1, y1, u0: -1.0, v0: 0.0, c });
    }

    #[allow(clippy::too_many_arguments)]
    fn round_prim(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, stroke: f32, c: Color) {
        let s = self.scale;
        let (x, y) = (x + self.ox, y + self.oy);
        let (x0, y0) = ((x * s).round(), (y * s).round());
        let (x1, y1) = (((x + w) * s).round(), ((y + h) * s).round());
        let r = (r * s).min((x1 - x0) * 0.5).min((y1 - y0) * 0.5).max(0.0);
        let c = self.tone(c);
        self.prims.push(Prim::Round { x0, y0, x1, y1, r, stroke: stroke * s, c, c2: c });
    }

    /// A rounded rectangle filled with a vertical gradient.
    #[allow(clippy::too_many_arguments)]
    pub fn grad(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, top: Color, bottom: Color) {
        self.round_prim(x, y, w, h, r, 0.0, top);
        let bottom = self.tone(bottom);
        if let Some(Prim::Round { c2, .. }) = self.prims.last_mut() {
            *c2 = bottom;
        }
    }

    /// A filled rounded rectangle.
    pub fn round(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, c: Color) {
        self.round_prim(x, y, w, h, r, 0.0, c);
    }

    /// The outline of a rounded rectangle, drawn inside its bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn outline(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, width: f32, c: Color) {
        self.round_prim(x, y, w, h, r, width.max(1.0 / self.scale), c);
    }

    /// A soft shadow under a rounded rectangle.
    #[allow(clippy::too_many_arguments)]
    pub fn shadow(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, blur: f32, c: Color) {
        self.round_prim(x, y, w, h, r, -blur.max(0.5), c);
    }

    /// A surface with a hairline border: the basic panel of the app.
    pub fn card(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32) {
        let t = self.t;
        self.round(x, y, w, h, r, t.surface);
        self.outline(x, y, w, h, r, 1.0, t.border);
    }

    pub fn tri(&mut self, a: (f32, f32), b: (f32, f32), c: (f32, f32), col: Color) {
        let s = self.scale;
        let f = |p: (f32, f32)| ((p.0 + self.ox) * s, (p.1 + self.oy) * s);
        let col = self.tone(col);
        self.prims.push(Prim::Tri { p: [f(a), f(b), f(c)], c: col });
    }

    pub fn line(&mut self, a: (f32, f32), b: (f32, f32), width: f32, c: Color) {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            return;
        }
        let (nx, ny) = (-dy / len * width * 0.5, dx / len * width * 0.5);
        let (p0, p1, p2, p3) = ((a.0 + nx, a.1 + ny), (b.0 + nx, b.1 + ny), (b.0 - nx, b.1 - ny), (a.0 - nx, a.1 - ny));
        self.tri(p0, p1, p2, c);
        self.tri(p0, p2, p3, c);
    }

    /// A filled ellipse with its long axis along `dir` (a unit vector):
    /// `rx` along it, `ry` across. Built from triangles, so both back ends
    /// draw it the same way. More sides when it is bigger.
    pub fn ellipse(&mut self, x: f32, y: f32, rx: f32, ry: f32, dir: (f32, f32), c: Color) {
        let n = ((rx.max(ry) * self.scale).sqrt() * 3.2).clamp(8.0, 28.0) as usize;
        let at = |k: usize| {
            let (s, co) = (k as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
            (x + dir.0 * co * rx - dir.1 * s * ry, y + dir.1 * co * rx + dir.0 * s * ry)
        };
        let mut last = at(0);
        for k in 1..=n {
            let next = at(k);
            self.tri((x, y), last, next, c);
            last = next;
        }
    }

    /// A thick line with round ends.
    pub fn capsule(&mut self, a: (f32, f32), b: (f32, f32), width: f32, c: Color) {
        self.line(a, b, width, c);
        if width * self.scale >= 2.5 {
            self.disc(a.0, a.1, width * 0.5, c);
            self.disc(b.0, b.1, width * 0.5, c);
        }
    }

    pub fn disc(&mut self, x: f32, y: f32, r: f32, c: Color) {
        self.round(x - r, y - r, 2.0 * r, 2.0 * r, r, c);
    }

    pub fn ring(&mut self, x: f32, y: f32, r: f32, width: f32, c: Color) {
        self.outline(x - r, y - r, 2.0 * r, 2.0 * r, r, width, c);
    }

    // ---- text ----

    /// Height of a line of this font, in logical pixels.
    pub fn line_h(&self, font: Font) -> f32 {
        self.atlas.faces[face(font)].height / self.scale
    }

    /// Width of a string in this font, in logical pixels.
    pub fn measure(&self, text: &str, font: Font) -> f32 {
        let f = &self.atlas.faces[face(font)];
        text.chars().map(|ch| f.glyphs[self.atlas.index(ch)].advance).sum::<f32>() / self.scale
    }

    /// The longest prefix of `text` that fits in `width`, with an ellipsis
    /// if it had to be cut.
    pub fn fit(&self, text: &str, font: Font, width: f32) -> String {
        if self.measure(text, font) <= width {
            return text.to_string();
        }
        let mut out = String::new();
        let room = width - self.measure("…", font);
        let mut used = 0.0;
        let f = &self.atlas.faces[face(font)];
        for ch in text.chars() {
            used += f.glyphs[self.atlas.index(ch)].advance / self.scale;
            if used > room {
                break;
            }
            out.push(ch);
        }
        out.push('…');
        out
    }

    /// Draw text with the top of its line at `y`. Fonts smaller than the
    /// monospace font are moved down so their baseline matches a monospace
    /// line that starts at the same `y`. Returns the x after the text.
    pub fn label(&mut self, x: f32, y: f32, text: &str, font: Font, c: Color) -> f32 {
        let s = self.scale;
        let k = face(font);
        let drop = (self.atlas.faces[0].ascent - self.atlas.faces[k].ascent).max(0.0);
        let (mut px, py) = ((x + self.ox) * s, ((y + self.oy) * s).round() + drop);
        let c = self.tone(c);
        for ch in text.chars() {
            let g = self.atlas.faces[k].glyphs[self.atlas.index(ch)];
            if g.w > 0.0 {
                let (gx, gy) = ((px + g.dx).round(), py + g.dy);
                self.prims.push(Prim::Rect { x0: gx, y0: gy, x1: gx + g.w, y1: gy + g.h, u0: g.u, v0: g.v, c });
            }
            px += g.advance;
        }
        px / s - self.ox
    }

    pub fn label_right(&mut self, x: f32, y: f32, text: &str, font: Font, c: Color) {
        let w = self.measure(text, font);
        self.label(x - w, y, text, font, c);
    }

    pub fn label_mid(&mut self, x: f32, y: f32, text: &str, font: Font, c: Color) {
        let w = self.measure(text, font);
        self.label(x - w * 0.5, y, text, font, c);
    }

    /// Monospace text. Returns the x after it.
    pub fn text(&mut self, x: f32, y: f32, text: &str, c: Color) -> f32 {
        self.label(x, y, text, Font::Mono, c)
    }

    pub fn text_right(&mut self, x: f32, y: f32, text: &str, c: Color) {
        self.label_right(x, y, text, Font::Mono, c);
    }

    // ---- software rendering ----

    /// Returns RGBA, `w` x `h` device pixels.
    /// Draw only inside this rectangle until `unclip`.
    pub fn clip(&mut self, x: f32, y: f32, w: f32, h: f32) {
        let s = self.scale;
        let (x, y) = (x + self.ox, y + self.oy);
        self.prims.push(Prim::Clip { x0: (x * s).round(), y0: (y * s).round(), x1: ((x + w) * s).round(), y1: ((y + h) * s).round() });
    }

    pub fn unclip(&mut self) {
        self.prims.push(Prim::Clip { x0: -1e9, y0: -1e9, x1: 1e9, y1: 1e9 });
    }

    pub fn rasterise(&self, w: usize, h: usize, background: Color) -> Vec<u8> {
        let mut px = vec![0u8; w * h * 4];
        for p in px.chunks_exact_mut(4) {
            p.copy_from_slice(&[background[0], background[1], background[2], 255]);
        }
        let blend = |px: &mut [u8], i: usize, c: Color, a: u32| {
            let a = a * c[3] as u32 / 255;
            for k in 0..3 {
                px[i + k] = ((c[k] as u32 * a + px[i + k] as u32 * (255 - a)) / 255) as u8;
            }
        };
        // The clip rectangle in force, as pixel bounds.
        let (mut kx0, mut ky0, mut kx1, mut ky1) = (0usize, 0usize, w, h);
        for prim in &self.prims {
            match *prim {
                Prim::Clip { x0, y0, x1, y1 } => {
                    kx0 = x0.clamp(0.0, w as f32) as usize;
                    ky0 = y0.clamp(0.0, h as f32) as usize;
                    kx1 = x1.clamp(0.0, w as f32) as usize;
                    ky1 = y1.clamp(0.0, h as f32) as usize;
                }
                Prim::Rect { x0, y0, x1, y1, u0, v0, c } => {
                    let (cx0, cy0) = ((x0.max(0.0) as usize).max(kx0), (y0.max(0.0) as usize).max(ky0));
                    let (cx1, cy1) = ((x1.max(0.0) as usize).min(kx1), (y1.max(0.0) as usize).min(ky1));
                    for y in cy0..cy1 {
                        for x in cx0..cx1 {
                            let a = if u0 < 0.0 {
                                255
                            } else {
                                let (u, v) = ((u0 + x as f32 - x0) as usize, (v0 + y as f32 - y0) as usize);
                                self.atlas.alpha[(v.min(self.atlas.h - 1)) * self.atlas.w + u.min(self.atlas.w - 1)] as u32
                            };
                            if a > 0 {
                                blend(&mut px, (y * w + x) * 4, c, a);
                            }
                        }
                    }
                }
                Prim::Round { x0, y0, x1, y1, r, stroke, c, c2 } => {
                    let grow = if stroke < 0.0 { -stroke * 1.5 } else { 1.0 };
                    let (cx0, cy0) = (((x0 - grow).floor().max(0.0) as usize).max(kx0), ((y0 - grow).floor().max(0.0) as usize).max(ky0));
                    let (cx1, cy1) = (((x1 + grow).ceil().max(0.0) as usize).min(kx1), ((y1 + grow).ceil().max(0.0) as usize).min(ky1));
                    let (mx, my, hx, hy) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (x1 - x0) * 0.5, (y1 - y0) * 0.5);
                    for y in cy0..cy1 {
                        for x in cx0..cx1 {
                            let a = round_cover((x as f32 + 0.5 - mx).abs(), (y as f32 + 0.5 - my).abs(), hx, hy, r, stroke);
                            if a > 0.003 {
                                let col = if c == c2 { c } else { mix(c, c2, (y as f32 + 0.5 - y0) / (y1 - y0).max(1.0)) };
                                blend(&mut px, (y * w + x) * 4, col, (a * 255.0) as u32);
                            }
                        }
                    }
                }
                Prim::Tri { p, c } => {
                    let edge = |a: (f32, f32), b: (f32, f32), x: f32, y: f32| (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0);
                    let area = edge(p[0], p[1], p[2].0, p[2].1);
                    if area == 0.0 {
                        continue;
                    }
                    let sign = area.signum();
                    let minx = (p.iter().fold(f32::MAX, |m, q| m.min(q.0)).floor().max(0.0) as usize).max(kx0);
                    let maxx = (p.iter().fold(f32::MIN, |m, q| m.max(q.0)).ceil().max(0.0) as usize).min(kx1);
                    let miny = (p.iter().fold(f32::MAX, |m, q| m.min(q.1)).floor().max(0.0) as usize).max(ky0);
                    let maxy = (p.iter().fold(f32::MIN, |m, q| m.max(q.1)).ceil().max(0.0) as usize).min(ky1);
                    for y in miny..maxy {
                        for x in minx..maxx {
                            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                            // Top-left rule, so shared edges are drawn once.
                            let inside = (0..3).all(|k| {
                                let (a, b) = (p[k], p[(k + 1) % 3]);
                                let e = edge(a, b, fx, fy) * sign;
                                let (ex, ey) = ((b.0 - a.0) * sign, (b.1 - a.1) * sign);
                                e > 0.0 || (e == 0.0 && (ey < 0.0 || (ey == 0.0 && ex > 0.0)))
                            });
                            if inside {
                                blend(&mut px, (y * w + x) * 4, c, 255);
                            }
                        }
                    }
                }
            }
        }
        px
    }
}

/// How much of a pixel a rounded rectangle covers. (px, py) is the pixel
/// centre relative to the rectangle's centre, already made positive. The
/// fragment shader in gpu.rs computes exactly the same thing.
pub fn round_cover(px: f32, py: f32, hx: f32, hy: f32, r: f32, stroke: f32) -> f32 {
    let (qx, qy) = (px - hx + r, py - hy + r);
    let d = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - r;
    if stroke < 0.0 {
        let t = ((d - stroke) / (-2.0 * stroke)).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    } else {
        let a = (0.5 - d).clamp(0.0, 1.0);
        if stroke > 0.0 {
            a * (0.5 + d + stroke).clamp(0.0, 1.0)
        } else {
            a
        }
    }
}

/// Halve an RGBA image by averaging 2x2 blocks (the anti-aliasing step of
/// a screenshot drawn at twice the size).
pub fn halve(px: &[u8], w: usize, h: usize) -> Vec<u8> {
    let (ow, oh) = (w / 2, h / 2);
    let mut out = vec![0u8; ow * oh * 4];
    for y in 0..oh {
        for x in 0..ow {
            for k in 0..4 {
                let at = |dx: usize, dy: usize| px[((2 * y + dy) * w + 2 * x + dx) * 4 + k] as u32;
                out[(y * ow + x) * 4 + k] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8;
            }
        }
    }
    out
}

pub fn write_png(path: &std::path::Path, px: &[u8], w: usize, h: usize) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(px).map_err(|e| e.to_string())
}
