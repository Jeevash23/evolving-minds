//! The window: draws the app's draw list on the GPU and passes input on.

use crate::app::Key;
use crate::draw::{Canvas, Prim};
use crate::shell::Shell;
use miniquad::*;

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [f32; 4],
    /// For rounded shapes: position relative to the centre, and half size.
    shape: [f32; 4],
    /// Corner radius, and stroke (0 fill, >0 outline, <0 soft shadow).
    round: [f32; 2],
}

const MAX_QUADS: usize = 16_000;

const VERTEX: &str = "#version 100
attribute vec2 in_pos;
attribute vec2 in_uv;
attribute vec4 in_color;
attribute vec4 in_shape;
attribute vec2 in_round;
uniform vec2 screen;
uniform vec2 atlas;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec4 shape;
varying highp vec2 rnd;
void main() {
    gl_Position = vec4(in_pos.x / screen.x * 2.0 - 1.0, 1.0 - in_pos.y / screen.y * 2.0, 0.0, 1.0);
    uv = in_uv / atlas;
    color = in_color;
    shape = in_shape;
    rnd = in_round;
}";

// The rounded-rectangle coverage here is the same formula as
// `draw::round_cover`, which the screenshot path uses.
const FRAGMENT: &str = "#version 100
precision highp float;
varying highp vec2 uv;
varying lowp vec4 color;
varying highp vec4 shape;
varying highp vec2 rnd;
uniform sampler2D tex;
void main() {
    float a = color.a * texture2D(tex, uv).a;
    if (shape.z > 0.0) {
        vec2 q = abs(shape.xy) - shape.zw + rnd.x;
        float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - rnd.x;
        float cover;
        if (rnd.y < 0.0) {
            float t = clamp((d - rnd.y) / (-2.0 * rnd.y), 0.0, 1.0);
            cover = 1.0 - t * t * (3.0 - 2.0 * t);
        } else {
            cover = clamp(0.5 - d, 0.0, 1.0);
            if (rnd.y > 0.0) {
                cover *= clamp(0.5 + d + rnd.y, 0.0, 1.0);
            }
        }
        a *= cover;
    }
    gl_FragColor = vec4(color.rgb, a);
}";

#[repr(C)]
struct Uniforms {
    screen: (f32, f32),
    atlas: (f32, f32),
}

struct Stage {
    ctx: Box<dyn RenderingBackend>,
    pipeline: Pipeline,
    bindings: Bindings,
    app: Shell,
    canvas: Canvas,
    verts: Vec<Vertex>,
    last: f64,
}

impl Stage {
    fn new(app: Shell) -> Stage {
        let mut ctx = window::new_rendering_backend();
        let canvas = Canvas::new(window::dpi_scale(), app.theme());
        let a = &canvas.atlas;
        let rgba: Vec<u8> = a.alpha.iter().flat_map(|&v| [255, 255, 255, v]).collect();
        let tex = ctx.new_texture_from_rgba8(a.w as u16, a.h as u16, &rgba);
        ctx.texture_set_filter(tex, FilterMode::Nearest, MipmapFilterMode::None);
        let vb = ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<Vertex>(MAX_QUADS * 4));
        // Every primitive is a quad (a triangle repeats its last corner).
        let idx: Vec<u16> = (0..MAX_QUADS as u16).flat_map(|q| [0, 1, 2, 0, 2, 3].map(|k| q * 4 + k)).collect();
        let ib = ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable, BufferSource::slice(&idx));
        let shader = ctx
            .new_shader(
                ShaderSource::Glsl { vertex: VERTEX, fragment: FRAGMENT },
                ShaderMeta { images: vec!["tex".to_string()], uniforms: UniformBlockLayout { uniforms: vec![UniformDesc::new("screen", UniformType::Float2), UniformDesc::new("atlas", UniformType::Float2)] } },
            )
            .expect("shader compiles");
        let pipeline = ctx.new_pipeline(
            &[BufferLayout::default()],
            &[
                VertexAttribute::new("in_pos", VertexFormat::Float2),
                VertexAttribute::new("in_uv", VertexFormat::Float2),
                VertexAttribute::new("in_color", VertexFormat::Float4),
                VertexAttribute::new("in_shape", VertexFormat::Float4),
                VertexAttribute::new("in_round", VertexFormat::Float2),
            ],
            shader,
            PipelineParams { color_blend: Some(BlendState::new(Equation::Add, BlendFactor::Value(BlendValue::SourceAlpha), BlendFactor::OneMinusValue(BlendValue::SourceAlpha))), ..Default::default() },
        );
        let bindings = Bindings { vertex_buffers: vec![vb], index_buffer: ib, images: vec![tex] };
        Stage { ctx, pipeline, bindings, app, canvas, verts: Vec::with_capacity(MAX_QUADS * 4), last: date::now() }
    }

    fn flush(&mut self) {
        if self.verts.is_empty() {
            return;
        }
        self.ctx.buffer_update(self.bindings.vertex_buffers[0], BufferSource::slice(&self.verts));
        self.ctx.apply_bindings(&self.bindings);
        self.ctx.draw(0, (self.verts.len() / 4 * 6) as i32, 1);
        self.verts.clear();
    }
}

impl EventHandler for Stage {
    fn update(&mut self) {
        let now = date::now();
        let dt = ((now - self.last) as f32).clamp(0.0, 0.1);
        self.last = now;
        self.canvas.dt = dt.max(1e-4);
        self.app.update(dt);
        if self.app.quit {
            window::order_quit();
        }
    }

    fn draw(&mut self) {
        let (w, h) = window::screen_size();
        let scale = self.canvas.scale;
        self.app.draw(&mut self.canvas, w / scale, h / scale);
        let bg = self.canvas.t.bg.map(|v| v as f32 / 255.0);
        self.ctx.begin_default_pass(PassAction::clear_color(bg[0], bg[1], bg[2], 1.0));
        self.ctx.apply_pipeline(&self.pipeline);
        let a = &self.canvas.atlas;
        self.ctx.apply_uniforms(UniformsSource::table(&Uniforms { screen: (w, h), atlas: (a.w as f32, a.h as f32) }));
        // Plain fills sample the middle of the atlas's solid block.
        let solid = [4.0, 4.0];
        let none = ([0.0; 4], [0.0; 2]);
        let prims = std::mem::take(&mut self.canvas.prims);
        for p in &prims {
            let f = |c: [u8; 4]| c.map(|v| v as f32 / 255.0);
            match *p {
                Prim::Clip { x0, y0, x1, y1 } => {
                    // What is batched so far was drawn under the old clip.
                    self.flush();
                    let (cx0, cy0) = (x0.clamp(0.0, w), y0.clamp(0.0, h));
                    let (cx1, cy1) = (x1.clamp(0.0, w), y1.clamp(0.0, h));
                    // The scissor rectangle is measured from the bottom left.
                    self.ctx.apply_scissor_rect(cx0 as i32, (h - cy1) as i32, (cx1 - cx0).max(0.0) as i32, (cy1 - cy0).max(0.0) as i32);
                }
                Prim::Rect { x0, y0, x1, y1, u0, v0, c } => {
                    let (ua, va, ub, vb) = if u0 < 0.0 { (solid[0], solid[1], solid[0], solid[1]) } else { (u0, v0, u0 + (x1 - x0), v0 + (y1 - y0)) };
                    let color = f(c);
                    for (pos, uv) in [([x0, y0], [ua, va]), ([x1, y0], [ub, va]), ([x1, y1], [ub, vb]), ([x0, y1], [ua, vb])] {
                        self.verts.push(Vertex { pos, uv, color, shape: none.0, round: none.1 });
                    }
                }
                Prim::Round { x0, y0, x1, y1, r, stroke, c, c2 } => {
                    let grow = if stroke < 0.0 { -stroke * 1.5 } else { 1.0 };
                    let (mx, my, hx, hy) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, ((x1 - x0) * 0.5).max(0.01), ((y1 - y0) * 0.5).max(0.01));
                    let (top, bottom) = (f(c), f(c2));
                    for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                        let (lx, ly) = (sx * (hx + grow), sy * (hy + grow));
                        let color = if sy < 0.0 { top } else { bottom };
                        self.verts.push(Vertex { pos: [mx + lx, my + ly], uv: solid, color, shape: [lx, ly, hx, hy], round: [r, stroke] });
                    }
                }
                Prim::Tri { p, c } => {
                    let color = f(c);
                    for k in [0, 1, 2, 2] {
                        self.verts.push(Vertex { pos: [p[k].0, p[k].1], uv: solid, color, shape: none.0, round: none.1 });
                    }
                }
            }
            if self.verts.len() >= MAX_QUADS * 4 {
                self.flush();
            }
        }
        self.flush();
        self.ctx.apply_scissor_rect(0, 0, w as i32, h as i32);
        self.canvas.prims = prims;
        self.ctx.end_render_pass();
        self.ctx.commit_frame();
    }

    fn mouse_motion_event(&mut self, x: f32, y: f32) {
        self.app.mouse_move(x / self.canvas.scale, y / self.canvas.scale);
    }
    fn mouse_button_down_event(&mut self, button: MouseButton, x: f32, y: f32) {
        if button == MouseButton::Left {
            self.app.mouse_down(x / self.canvas.scale, y / self.canvas.scale);
        }
    }
    fn mouse_wheel_event(&mut self, _x: f32, y: f32) {
        self.app.wheel(y);
    }
    fn mouse_button_up_event(&mut self, _button: MouseButton, _x: f32, _y: f32) {
        self.app.mouse_up();
    }
    fn char_event(&mut self, ch: char, mods: KeyMods, _repeat: bool) {
        if !ch.is_control() && !mods.ctrl {
            self.app.key(Key::Char(ch), mods.shift, mods.ctrl);
        }
    }
    fn key_down_event(&mut self, code: KeyCode, mods: KeyMods, _repeat: bool) {
        let key = match code {
            KeyCode::Left => Key::Left,
            KeyCode::Right => Key::Right,
            KeyCode::Up => Key::Up,
            KeyCode::Down => Key::Down,
            KeyCode::Home => Key::Home,
            KeyCode::End => Key::End,
            KeyCode::Tab => Key::Tab,
            KeyCode::Enter | KeyCode::KpEnter => Key::Enter,
            KeyCode::Escape => Key::Esc,
            KeyCode::Backspace => Key::Backspace,
            KeyCode::Delete => Key::Delete,
            KeyCode::PageUp => Key::PageUp,
            KeyCode::PageDown => Key::PageDown,
            KeyCode::F1 => Key::F(1),
            KeyCode::F2 => Key::F(2),
            KeyCode::F3 => Key::F(3),
            KeyCode::F4 => Key::F(4),
            KeyCode::F5 => Key::F(5),
            KeyCode::F6 => Key::F(6),
            KeyCode::T if mods.ctrl => Key::F(6),
            KeyCode::P if mods.ctrl => Key::Char(':'),
            KeyCode::B if mods.ctrl => Key::F(7),
            KeyCode::F7 => Key::F(7),
            _ => return,
        };
        self.app.key(key, mods.shift, mods.ctrl);
    }
}

pub fn run(app: Shell, title: String, size: (u32, u32)) {
    // Files are read on a second thread, so the window never waits for one.
    let (root, shared) = (app.root.clone(), app.shared.clone());
    std::thread::spawn(move || loop {
        crate::data::refresh(&root, &shared);
        std::thread::sleep(std::time::Duration::from_millis(700));
    });
    // The runs in each folder are counted on a third, because a big folder
    // or one on a slow drive takes a while.
    let root = app.root.clone();
    std::thread::spawn(move || loop {
        crate::data::count_folders(&root, std::time::Duration::MAX, true);
        std::thread::sleep(std::time::Duration::from_millis(500));
    });
    let wayland = std::env::var("EM_VIEW_BACKEND").is_ok_and(|v| v == "wayland");
    let conf = conf::Conf {
        window_title: title,
        window_width: size.0 as i32,
        window_height: size.1 as i32,
        high_dpi: true,
        sample_count: 4,
        platform: conf::Platform {
            linux_backend: if wayland { conf::LinuxBackend::WaylandWithX11Fallback } else { conf::LinuxBackend::X11WithWaylandFallback },
            ..Default::default()
        },
        ..Default::default()
    };
    miniquad::start(conf, move || Box::new(Stage::new(app)));
}
