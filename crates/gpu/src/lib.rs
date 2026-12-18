//! GPU brain backend. It implements the engine's `FleetBrain`: every brain
//! of every world in a fleet is stepped by one compute shader dispatch.
//!
//! Each architecture has a shader that mirrors its CPU `step` operation for
//! operation. `develop` stays on the CPU and the developed rows are uploaded
//! once per generation.
//!
//! On the card the state is stored by columns: value k of every creature
//! sits together. Neighbouring shader threads then read neighbouring
//! memory, which is what a graphics card is fast at. Stored by rows, as on
//! the CPU, the same shaders ran two to three times slower. Rows are turned
//! into columns on the card as they are loaded, and back when read.
//!
//! The CPU brains are the bit-exact reference. A GPU driver is free to fuse
//! or reorder float operations, so GPU results are close to the CPU's but
//! are not promised to be bit-identical, and can differ between GPUs.

use em_engine::body::{Body, ACT};
use em_engine::brain::{self, Layout};
use em_engine::fleet::{FleetBrain, FleetFactory};
use em_engine::store::Res;
use em_engine::Config;
use std::sync::Arc;

const SQUASH: &str = "
fn squash(v: f32) -> f32 {
    let x = clamp(v, -3.0, 3.0);
    let x2 = x * x;
    return x * (27.0 + x2) / (27.0 + 9.0 * x2);
}
";

const HEAD: &str = "
// base: number of the chunk's first creature in the fleet. off, n: the
// creatures of this chunk to step. stride: creatures the chunk holds.
struct Dims { base: u32, off: u32, n: u32, stride: u32 }
@group(0) @binding(0) var<uniform> d: Dims;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read> obs: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;
// Value k of creature c. The state is stored by columns.
fn ix(c: u32, k: u32) -> u32 { return k * d.stride + c; }
";

/// Turns rows into columns as states are loaded, and back to be read.
fn mover_shader(s: usize) -> String {
    format!(
        "const S: u32 = {s}u;
struct Move {{ first: u32, rows: u32, stride: u32, back: u32 }}
@group(0) @binding(0) var<uniform> m: Move;
@group(0) @binding(1) var<storage, read_write> st: array<f32>;
@group(0) @binding(2) var<storage, read_write> rows: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= m.rows) {{ return; }}
    let a = id.y * m.stride + m.first + id.x;
    let b = id.x * S + id.y;
    if (m.back == 0u) {{ st[a] = rows[b]; }} else {{ rows[b] = st[a]; }}
}}
"
    )
}

fn consts(pairs: &[(&str, usize)]) -> String {
    pairs.iter().map(|(k, v)| format!("const {k}: u32 = {v}u;\n")).collect()
}

/// Recurrent: the same sums, in the same order, as `brain/recurrent.rs`.
fn recurrent_shader(l: &Layout) -> String {
    let h = l.groups[1].len;
    let (o_hh, o_ho) = (l.matrices[1].offset, l.matrices[2].offset);
    let c = consts(&[("O", l.obs), ("H", h), ("A", ACT), ("S", l.state_len), ("O_HH", o_hh), ("O_BH", o_hh + h * h), ("O_HO", o_ho), ("O_BO", o_ho + h * ACT), ("O_GAIN", l.groups[1].gain.unwrap()), ("O_H", l.groups[1].act.unwrap())]);
    format!(
        "{c}{HEAD}{SQUASH}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= d.n) {{ return; }}
    let c = d.off + id.x;
    let ob = (d.base + c) * O;
    var acc: array<f32, H>;
    for (var i = 0u; i < H; i++) {{ acc[i] = st[ix(c, O_BH + i)]; }}
    for (var j = 0u; j < O; j++) {{
        let x = obs[ob + j];
        if (x != 0.0) {{
            for (var i = 0u; i < H; i++) {{ acc[i] += x * st[ix(c, j * H + i)]; }}
        }}
    }}
    for (var j = 0u; j < H; j++) {{
        let x = st[ix(c, O_H + j)];
        if (x != 0.0) {{
            for (var i = 0u; i < H; i++) {{ acc[i] += x * st[ix(c, O_HH + j * H + i)]; }}
        }}
    }}
    var out: array<f32, A>;
    for (var k = 0u; k < A; k++) {{ out[k] = st[ix(c, O_BO + k)]; }}
    for (var j = 0u; j < H; j++) {{
        let x = squash(acc[j]) * st[ix(c, O_GAIN + j)];
        st[ix(c, O_H + j)] = x;
        for (var k = 0u; k < A; k++) {{ out[k] += x * st[ix(c, O_HO + j * A + k)]; }}
    }}
    let ab = (d.base + c) * A;
    for (var k = 0u; k < A; k++) {{ act[ab + k] = squash(out[k]); }}
}}
"
    )
}

/// Plastic: forward pass, then the Hebbian rule on every synapse, as in
/// `brain/plastic.rs`.
fn plastic_shader(l: &Layout) -> String {
    let h = l.groups[1].len;
    let (n1, n2) = (l.obs * h, h * ACT);
    let o_w2 = l.matrices[1].offset;
    let o_bh = o_w2 + n2;
    let o_c1 = o_bh + h + ACT;
    let c = consts(&[("O", l.obs), ("H", h), ("A", ACT), ("S", l.state_len), ("N1", n1), ("N2", n2), ("O_W2", o_w2), ("O_BH", o_bh), ("O_BO", o_bh + h), ("O_C1", o_c1), ("O_C2", o_c1 + 5 * n1), ("O_GAIN", l.groups[1].gain.unwrap()), ("O_H", l.groups[1].act.unwrap())]);
    format!(
        "{c}{HEAD}{SQUASH}
fn hebb(c: u32, w: u32, coef: u32, n: u32, pre: f32, post: f32) {{
    let dw = st[ix(c, coef + 4u * n)] * (st[ix(c, coef)] * pre * post + st[ix(c, coef + n)] * pre + st[ix(c, coef + 2u * n)] * post + st[ix(c, coef + 3u * n)]);
    st[ix(c, w)] = clamp(st[ix(c, w)] + dw, -4.0, 4.0);
}}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= d.n) {{ return; }}
    let c = d.off + id.x;
    let ob = (d.base + c) * O;
    var hid: array<f32, H>;
    for (var i = 0u; i < H; i++) {{ hid[i] = st[ix(c, O_BH + i)]; }}
    for (var j = 0u; j < O; j++) {{
        let x = obs[ob + j];
        if (x != 0.0) {{
            for (var i = 0u; i < H; i++) {{ hid[i] += x * st[ix(c, j * H + i)]; }}
        }}
    }}
    var out: array<f32, A>;
    for (var k = 0u; k < A; k++) {{ out[k] = st[ix(c, O_BO + k)]; }}
    for (var j = 0u; j < H; j++) {{
        let x = squash(hid[j]) * st[ix(c, O_GAIN + j)];
        hid[j] = x;
        for (var k = 0u; k < A; k++) {{ out[k] += x * st[ix(c, O_W2 + j * A + k)]; }}
    }}
    for (var k = 0u; k < A; k++) {{ out[k] = squash(out[k]); }}
    for (var j = 0u; j < O; j++) {{
        let pre = obs[ob + j];
        for (var i = 0u; i < H; i++) {{ hebb(c, j * H + i, O_C1 + j * H + i, N1, pre, hid[i]); }}
    }}
    for (var j = 0u; j < H; j++) {{
        for (var k = 0u; k < A; k++) {{ hebb(c, O_W2 + j * A + k, O_C2 + j * A + k, N2, hid[j], out[k]); }}
    }}
    let ab = (d.base + c) * A;
    for (var j = 0u; j < H; j++) {{ st[ix(c, O_H + j)] = hid[j]; }}
    for (var k = 0u; k < A; k++) {{ act[ab + k] = out[k]; }}
}}
"
    )
}

/// Insect-style: state module, association layer, the gated update of the
/// output weights and the reflex path, as in `brain/insect.rs`. Offsets are
/// read from the layout: each bias follows its matrix in a state row.
fn insect_shader(l: &Layout) -> String {
    let (sn, m, b) = (l.groups[1].len, l.groups[2].len, l.groups[3].len);
    let at = |i: usize| l.matrices[i].offset;
    let (ins, ins_at) = (l.matrices[4].cols, l.matrices[4].src_start);
    let act_of = |g: usize| l.groups[g].act.unwrap();
    let gain_of = |g: usize| l.groups[g].gain.unwrap();
    let c = consts(&[
        ("O", l.obs),
        ("SN", sn),
        ("M", m),
        ("B", b),
        ("A", ACT),
        ("S", l.state_len),
        ("INS", ins),
        ("INS_AT", ins_at),
        ("O_SREC", at(1)),
        ("O_BS", at(1) + sn * sn),
        ("O_P", at(2)),
        ("O_THETA", at(2) + l.obs * m),
        ("O_WM", at(3)),
        ("O_BM", at(3) + m * b),
        ("O_WREW", at(4)),
        ("O_BREW", at(4) + ins * b),
        ("O_RULE", l.rates[0].0),
        ("O_OUT_OBS", at(5)),
        ("O_OUT_S", at(6)),
        ("O_OUT_M", at(7)),
        ("O_BO", at(7) + b * ACT),
        ("O_GAIN_S", gain_of(1)),
        ("O_GAIN_KC", gain_of(2)),
        ("O_GAIN_M", gain_of(3)),
        ("O_S", act_of(1)),
        ("O_KC", act_of(2)),
        ("O_TR", act_of(2) + m),
        ("O_MB", act_of(3)),
        ("O_REW", act_of(4)),
    ]);
    format!(
        "{c}{HEAD}{SQUASH}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= d.n) {{ return; }}
    let c = d.off + id.x;
    let ob = (d.base + c) * O;
    var s: array<f32, SN>;
    for (var i = 0u; i < SN; i++) {{ s[i] = st[ix(c, O_BS + i)]; }}
    var kc: array<f32, M>;
    let theta = st[ix(c, O_THETA)];
    for (var k = 0u; k < M; k++) {{ kc[k] = -theta; }}
    var out: array<f32, A>;
    for (var k = 0u; k < A; k++) {{ out[k] = st[ix(c, O_BO + k)]; }}
    // One pass over the senses feeds the state module, the association
    // layer and the reflex path. Each sum keeps the CPU's order.
    for (var j = 0u; j < O; j++) {{
        let x = obs[ob + j];
        if (x != 0.0) {{
            for (var i = 0u; i < SN; i++) {{ s[i] += x * st[ix(c, j * SN + i)]; }}
            for (var k = 0u; k < M; k++) {{ kc[k] += x * st[ix(c, O_P + j * M + k)]; }}
            for (var k = 0u; k < A; k++) {{ out[k] += x * st[ix(c, O_OUT_OBS + j * A + k)]; }}
        }}
    }}
    for (var j = 0u; j < SN; j++) {{
        let x = st[ix(c, O_S + j)];
        if (x != 0.0) {{
            for (var i = 0u; i < SN; i++) {{ s[i] += x * st[ix(c, O_SREC + j * SN + i)]; }}
        }}
    }}
    // Reward circuit: inside senses only.
    var rew: array<f32, B>;
    for (var q = 0u; q < B; q++) {{ rew[q] = st[ix(c, O_BREW + q)]; }}
    for (var j = 0u; j < INS; j++) {{
        let x = obs[ob + INS_AT + j];
        for (var q = 0u; q < B; q++) {{ rew[q] += x * st[ix(c, O_WREW + j * B + q)]; }}
    }}
    let eta = st[ix(c, O_RULE)];
    let lambda = st[ix(c, O_RULE + 1u)];
    for (var q = 0u; q < B; q++) {{ rew[q] = squash(rew[q]); }}
    // Valence units read the sparse code, then the gated update.
    var mb: array<f32, B>;
    for (var q = 0u; q < B; q++) {{ mb[q] = st[ix(c, O_BM + q)]; }}
    for (var k = 0u; k < M; k++) {{
        let x = clamp(kc[k], 0.0, 1.0) * st[ix(c, O_GAIN_KC + k)];
        st[ix(c, O_KC + k)] = x;
        let tr = lambda * st[ix(c, O_TR + k)] + (1.0 - lambda) * x;
        st[ix(c, O_TR + k)] = tr;
        if (x != 0.0 || tr > 0.0001) {{
            for (var q = 0u; q < B; q++) {{
                let wi = ix(c, O_WM + k * B + q);
                let w = st[wi];
                if (x != 0.0) {{ mb[q] += x * w; }}
                if (tr > 0.0001) {{ st[wi] = clamp(w + eta * rew[q] * tr, -4.0, 4.0); }}
            }}
        }}
    }}
    for (var j = 0u; j < SN; j++) {{
        let x = squash(s[j]) * st[ix(c, O_GAIN_S + j)];
        st[ix(c, O_S + j)] = x;
        for (var k = 0u; k < A; k++) {{ out[k] += x * st[ix(c, O_OUT_S + j * A + k)]; }}
    }}
    for (var q = 0u; q < B; q++) {{
        let x = squash(mb[q]) * st[ix(c, O_GAIN_M + q)];
        st[ix(c, O_MB + q)] = x;
        st[ix(c, O_REW + q)] = rew[q];
        for (var k = 0u; k < A; k++) {{ out[k] += x * st[ix(c, O_OUT_M + q * A + k)]; }}
    }}
    let ab = (d.base + c) * A;
    for (var k = 0u; k < A; k++) {{ act[ab + k] = squash(out[k]); }}
}}
"
    )
}

struct Chunk {
    /// Held so the buffer lives as long as the bind groups that use it.
    #[allow(dead_code)]
    states: wgpu::Buffer,
    dims: wgpu::Buffer,
    bind: wgpu::BindGroup,
    mover: wgpu::BindGroup,
    first: usize,
    n: usize,
}

/// A step handed to the card whose actions have not been collected yet.
struct Pending {
    first: usize,
    n: usize,
    staging: wgpu::Buffer,
}

pub struct GpuFleet {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    mover: wgpu::ComputePipeline,
    chunks: Vec<Chunk>,
    obs: wgpu::Buffer,
    act: wgpu::Buffer,
    /// Rows on their way into or out of the column store, and how many fit.
    rows: wgpu::Buffer,
    rows_read: wgpu::Buffer,
    move_dims: wgpu::Buffer,
    scratch_rows: usize,
    pending: Vec<Pending>,
    /// Read-back buffers not in use.
    free: Vec<wgpu::Buffer>,
    act_cpu: Vec<f32>,
    s: usize,
    o: usize,
    capacity: usize,
    spin: bool,
    pub adapter: String,
}

fn bytes(v: &[f32]) -> &[u8] {
    bytemuck::cast_slice(v)
}

impl GpuFleet {
    /// Set up for up to `wanted` creatures of the config's brain. Fewer are
    /// promised (see `capacity`) if they would not fit in graphics memory.
    pub fn new(cfg: &Config, wanted: usize) -> Res<GpuFleet> {
        GpuFleet::with_limits(cfg, wanted, usize::MAX, usize::MAX)
    }

    /// As `new`, with a cap on the creatures in one state buffer and on the
    /// rows loaded at a time. Tests use small caps to cover the seams.
    pub fn with_limits(cfg: &Config, wanted: usize, chunk_rows: usize, load_rows: usize) -> Res<GpuFleet> {
        let body = Body::new(cfg);
        let cpu = brain::build(cfg, &body.layout);
        let l = cpu.layout();
        let source = match cfg.brain.architecture.as_str() {
            "recurrent" => recurrent_shader(l),
            "plastic" => plastic_shader(l),
            "insect" => insect_shader(l),
            other => return Err(format!("no GPU shader for the {other} brain yet")),
        };
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).ok_or("no GPU found (a Vulkan-capable graphics card and driver are needed)")?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("em-gpu"), required_features: wgpu::Features::empty(), required_limits: limits.clone(), memory_hints: wgpu::MemoryHints::Performance }, None)).map_err(|e| format!("GPU device: {e}"))?;

        let (s, o) = (l.state_len, l.obs);
        if s > limits.max_compute_workgroups_per_dimension as usize {
            return Err(format!("a brain state of {s} values is too long for this graphics card to load"));
        }
        // Graphics memory for brain states: what EM_GPU_BYTES says, or else
        // 70% of what is free right now (other programs may be using the
        // card), and never more than 3.5 GB.
        let free = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"]).output().ok().and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next().and_then(|l| l.trim().parse::<u64>().ok()));
        let auto = free.map_or(3_500_000_000, |mib| (mib * 1_048_576 * 7 / 10).min(3_500_000_000));
        let budget: u64 = std::env::var("EM_GPU_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(auto);
        let row = (s * 4) as u64;
        let capacity = wanted.min((budget / row) as usize).max(1);
        let chunk_bytes = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size).min(1 << 30);
        let per_chunk = ((chunk_bytes / row) as usize).min(chunk_rows).max(1);
        // Rows are loaded through a scratch buffer of at most 64 MB.
        let scratch_rows = (((64u64 << 20) / row) as usize).min(load_rows).clamp(1, capacity.min(per_chunk));

        // The shaders are written here, from the layout. Every index in
        // them stays inside its buffer and every loop has a fixed length,
        // so the checks wgpu would add to each array access and each loop
        // are left out. EM_GPU_CHECKS=1 puts them back.
        let checked = std::env::var_os("EM_GPU_CHECKS").is_some();
        let module = |label: &str, source: String| {
            let desc = wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) };
            if checked {
                device.create_shader_module(desc)
            } else {
                // SAFETY: indexes are built from constants and creature
                // numbers that are tested against the count in the uniform.
                unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
            }
        };
        let pipeline_of = |label: &str, module: &wgpu::ShaderModule| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: None, module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let pipeline = pipeline_of("brain step", &module("brain", source));
        let mover = pipeline_of("rows and columns", &module("mover", mover_shader(s)));
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let buffer = |label: &str, size: u64, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage, mapped_at_creation: false });
        let obs = buffer("obs", (capacity * o * 4) as u64, storage);
        let act = buffer("act", (capacity * ACT * 4) as u64, storage);
        let rows = buffer("rows", scratch_rows as u64 * row, storage);
        let rows_read = buffer("rows read", scratch_rows as u64 * row, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let move_dims = buffer("move", 16, uniform);
        let (layout, move_layout) = (pipeline.get_bind_group_layout(0), mover.get_bind_group_layout(0));
        fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let mut chunks = Vec::new();
        let mut first = 0;
        while first < capacity {
            let n = per_chunk.min(capacity - first);
            let states = buffer("states", n as u64 * row, storage);
            let dims = buffer("dims", 16, uniform);
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &[entry(0, &dims), entry(1, &states), entry(2, &obs), entry(3, &act)] });
            let mover = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &move_layout, entries: &[entry(0, &move_dims), entry(1, &states), entry(2, &rows)] });
            chunks.push(Chunk { states, dims, bind, mover, first, n });
            first += n;
        }
        Ok(GpuFleet {
            device,
            queue,
            pipeline,
            mover,
            chunks,
            obs,
            act,
            rows,
            rows_read,
            move_dims,
            scratch_rows,
            pending: Vec::new(),
            free: Vec::new(),
            act_cpu: vec![0.0; capacity * ACT],
            s,
            o,
            capacity,
            spin: std::env::var("EM_GPU_WAIT").map_or(true, |v| v != "sleep"),
            adapter: format!("{} ({:?})", info.name, info.backend),
        })
    }

    /// The parts of [first, first + rows) that fall in each chunk:
    /// (chunk, row offset inside the chunk, offset into the caller's rows, rows).
    fn spans(&self, first: usize, rows: usize) -> Vec<(usize, usize, usize, usize)> {
        let mut v = Vec::new();
        for (k, c) in self.chunks.iter().enumerate() {
            let (lo, hi) = (first.max(c.first), (first + rows).min(c.first + c.n));
            if lo < hi {
                v.push((k, lo - c.first, lo - first, hi - lo));
            }
        }
        v
    }

    /// Wait for the first `out.len()` values of a read-back buffer.
    fn read(&self, buffer: &wgpu::Buffer, out: &mut [f32]) {
        let slice = buffer.slice(..(out.len() * 4) as u64);
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = ready.clone();
        slice.map_async(wgpu::MapMode::Read, move |_| flag.store(true, std::sync::atomic::Ordering::Release));
        if self.spin {
            // Ask again and again instead of sleeping until told. A sleeping
            // wait costs milliseconds per tick on some drivers.
            while !ready.load(std::sync::atomic::Ordering::Acquire) {
                self.device.poll(wgpu::Maintain::Poll);
                std::hint::spin_loop();
            }
        } else {
            self.device.poll(wgpu::Maintain::Wait);
        }
        out.copy_from_slice(bytemuck::cast_slice(&slice.get_mapped_range()));
        buffer.unmap();
    }

    /// Move `n` rows between the scratch buffer and the columns of chunk
    /// `k`, starting at row `at` of the chunk. `back` reads them out.
    fn move_rows(&self, k: usize, at: usize, n: usize, back: bool) {
        let c = &self.chunks[k];
        self.queue.write_buffer(&self.move_dims, 0, bytemuck::cast_slice(&[at as u32, n as u32, c.n as u32, back as u32]));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.mover);
            pass.set_bind_group(0, &c.mover, &[]);
            pass.dispatch_workgroups(n.div_ceil(64) as u32, self.s as u32, 1);
        }
        if back {
            enc.copy_buffer_to_buffer(&self.rows, 0, &self.rows_read, 0, (n * self.s * 4) as u64);
        }
        self.queue.submit([enc.finish()]);
    }
}

impl FleetBrain for GpuFleet {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn load(&mut self, first: usize, states: &[f32]) -> Res<()> {
        let rows = states.len() / self.s;
        if first + rows > self.capacity {
            return Err("more creatures than the GPU fleet holds".into());
        }
        for (k, at, from, n) in self.spans(first, rows) {
            let mut done = 0;
            while done < n {
                let b = self.scratch_rows.min(n - done);
                self.queue.write_buffer(&self.rows, 0, bytes(&states[(from + done) * self.s..(from + done + b) * self.s]));
                self.move_rows(k, at + done, b, false);
                done += b;
            }
        }
        Ok(())
    }

    fn write_obs(&mut self, first: usize, obs: &[f32]) {
        self.queue.write_buffer(&self.obs, (first * self.o * 4) as u64, bytes(obs));
    }

    fn submit(&mut self, first: usize, n: usize) -> Res<()> {
        if first + n > self.capacity {
            return Err("more creatures than the GPU fleet holds".into());
        }
        let size = (n * ACT * 4) as u64;
        let staging = self.free.pop().unwrap_or_else(|| self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("act read"), size: ((self.capacity * ACT * 4) as u64).max(16), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            for c in &self.chunks {
                let (lo, hi) = (first.max(c.first), (first + n).min(c.first + c.n));
                if lo < hi {
                    self.queue.write_buffer(&c.dims, 0, bytemuck::cast_slice(&[c.first as u32, (lo - c.first) as u32, (hi - lo) as u32, c.n as u32]));
                    pass.set_bind_group(0, &c.bind, &[]);
                    pass.dispatch_workgroups((hi - lo).div_ceil(64) as u32, 1, 1);
                }
            }
        }
        enc.copy_buffer_to_buffer(&self.act, (first * ACT * 4) as u64, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        self.pending.push(Pending { first, n, staging });
        Ok(())
    }

    fn collect(&mut self, first: usize, n: usize) -> Res<()> {
        let at = self.pending.iter().position(|p| p.first == first && p.n == n).ok_or("collect: no step was submitted for these creatures")?;
        let p = self.pending.remove(at);
        let mut act = std::mem::take(&mut self.act_cpu);
        self.read(&p.staging, &mut act[first * ACT..(first + n) * ACT]);
        self.act_cpu = act;
        self.free.push(p.staging);
        Ok(())
    }

    fn read_act(&self, first: usize, act: &mut [f32]) {
        act.copy_from_slice(&self.act_cpu[first * ACT..first * ACT + act.len()]);
    }

    fn read_states(&mut self, first: usize, states: &mut [f32]) -> Res<()> {
        let rows = states.len() / self.s;
        for (k, at, from, n) in self.spans(first, rows) {
            let mut done = 0;
            while done < n {
                let b = self.scratch_rows.min(n - done);
                self.move_rows(k, at + done, b, true);
                self.read(&self.rows_read, &mut states[(from + done) * self.s..(from + done + b) * self.s]);
                done += b;
            }
        }
        Ok(())
    }
}

/// Time of the brain step alone, with no worlds: `creatures` brains stepped
/// `steps` times on real observations.
#[derive(Clone, Debug)]
pub struct StepBench {
    pub adapter: String,
    pub architecture: String,
    pub creatures: usize,
    pub steps: u32,
    /// Bytes of brain state per creature.
    pub state_bytes: usize,
    pub upload_ms_per_step: f64,
    pub step_ms: f64,
    pub creature_steps_per_s: f64,
}

pub fn step_bench(cfg: &Config, creatures: usize, steps: u32) -> Res<StepBench> {
    let mut c = cfg.clone();
    c.probes.clear();
    c.brain.backend = "cpu".into();
    let mut run = em_engine::Run::new(Arc::new(c), 0);
    run.begin_generation();
    run.world.sense();
    let (n, s, o) = (run.n, run.state_len(), run.world.body.layout.len);
    let mut gpu = GpuFleet::new(cfg, creatures)?;
    let creatures = creatures.min(gpu.capacity());
    // Every creature gets the state and the view of one from a real world.
    let mut first = 0;
    while first < creatures {
        let k = n.min(creatures - first);
        gpu.load(first, &run.states[..k * s])?;
        first += k;
    }
    let obs: Vec<f32> = (0..creatures).flat_map(|i| run.world.obs[(i % n) * o..(i % n + 1) * o].iter().copied()).collect();
    // A few steps first, so one-off costs are not counted.
    for _ in 0..3 {
        gpu.write_obs(0, &obs);
        gpu.run(creatures)?;
    }
    let (mut up, mut st) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
    for _ in 0..steps {
        let a = std::time::Instant::now();
        gpu.write_obs(0, &obs);
        let b = std::time::Instant::now();
        gpu.run(creatures)?;
        up += b - a;
        st += b.elapsed();
    }
    let per = (up + st).as_secs_f64() / steps as f64;
    Ok(StepBench { adapter: gpu.adapter.clone(), architecture: cfg.brain.architecture.clone(), creatures, steps, state_bytes: s * 4, upload_ms_per_step: 1e3 * up.as_secs_f64() / steps as f64, step_ms: 1e3 * st.as_secs_f64() / steps as f64, creature_steps_per_s: creatures as f64 / per })
}

/// What the runner needs to make GPU fleets.
pub fn factory() -> FleetFactory {
    Arc::new(|cfg: &Config, wanted: usize| GpuFleet::new(cfg, wanted).map(|g| Box::new(g) as Box<dyn FleetBrain>))
}

/// Name of the graphics card that would be used, if there is one.
pub fn adapter_name() -> Option<String> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }))?;
    let i = adapter.get_info();
    Some(format!("{} ({:?})", i.name, i.backend))
}
