//! The Google TPU backend: every `h3_core::Backend` op is lowered to a small
//! StableHLO program, compiled once per shape by the device's PJRT plugin
//! (`libtpu.so`) and executed on device buffers. See `docs/tpu.md`.
//!
//! TPUs have no kernel-level programming model: XLA is the only way in, and
//! PJRT's C API is XLA's stable front door. So where the CUDA / WebGPU /
//! Metal backends ship kernels, this one ships a StableHLO emitter
//! ([`hlo`]) and a PJRT client ([`pjrt`]).
//!
//! Buffers are flat device tensors. PJRT buffers are immutable, so an op that
//! writes "in place" runs a program that takes the old buffer and returns the
//! new one; the handle inside [`TpuBuf`] is swapped, and the old storage is
//! donated to the program when nothing else holds it (XLA then updates in
//! place). Offsets are runtime scalars, so one program serves every row
//! offset of a shape.
//!
//! Selection: `H3_TPU_PLUGIN` (or `TPU_LIBRARY_PATH`) names the plugin;
//! `H3_TPU_BRIDGE` runs the same programs on jaxlib's XLA CPU client instead
//! (`scripts/tpu/xla_bridge.py`), which is how the conformance suite runs
//! where there is no plugin.

mod bridge;
pub mod hlo;
pub mod pjrt;
mod runtime;

use h3_core::backend::{
    Act, Backend, BoxRows, Conv1dShape, Conv3dShape, ConvEpilogue, ConvShape, ConvT1dShape,
    FlowStep, Gate, HeadNorm, ModTable, Modulation, Pad, Rope, Snake,
};
use h3_core::quant::{Mxfp8, Nvfp4, Q4, Q8};
use h3_core::vsa::VsaSpec;
use h3_cpu::Cpu;
use hlo::{El, F, V};
use runtime::{Dev, Exe, Runtime};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Scalar-argument tensors kept on the device before the cache is cleared.
const SCALAR_CACHE: usize = 4096;
/// Index tables of [`Backend::box_rows`] kept on the device.
const BOX_CACHE: usize = 512;

struct BufInner {
    dev: RefCell<Rc<Dev>>,
    /// Elements the caller asked for.
    len: usize,
    /// Elements on the device (`len`, or 1 for an empty buffer).
    cap: usize,
    el: El,
}

/// A flat device buffer. Cloning shares it.
#[derive(Clone)]
pub struct TpuBuf(Rc<BufInner>);

/// How [`Backend::linear`] rounds its activations for a weight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Round {
    None,
    /// MXFP8 W8A8 (`Mxfp8::round_rows`).
    Mx,
    /// NVFP4 W4A4 (`Nvfp4::round_rows_with`), the fixed activation scale's
    /// bits if the weight carries one (`Nvfp4::act_scale`).
    A4(Option<u32>),
}

pub struct TpuWeight {
    dev: Rc<Dev>,
    rows: usize,
    cols: usize,
    el: El,
    round: Round,
}

/// Device state of [`Backend::vsa_attention`] for one layout.
pub struct TpuVsa {
    spec: VsaSpec,
    /// `[tiles, seq]`: `1 / size(tile)` where the token is in the tile, so a
    /// tile mean is one matrix product.
    assign: TpuBuf,
    /// Tile of each token.
    tile_of: TpuBuf,
    /// Scratch of the coarse stage: `keep [heads, tiles, tiles]` (0 / 1) and
    /// `pooled [heads, tiles, d]`.
    scratch: (TpuBuf, TpuBuf),
    /// Whether the layout is lowered (the 8-bit recipes are not).
    native: bool,
}

struct Program {
    exe: Exe,
    donor: Vec<bool>,
    outputs: usize,
}

pub struct Tpu {
    rt: Runtime,
    /// Element type of activations and weights.
    act: El,
    programs: RefCell<HashMap<String, Rc<Program>>>,
    ints: RefCell<HashMap<Vec<i32>, Rc<Dev>>>,
    floats: RefCell<HashMap<Vec<u32>, Rc<Dev>>>,
    boxes: RefCell<HashMap<String, (TpuBuf, usize)>>,
    cpu: Cpu,
    last: RefCell<Option<std::rc::Weak<Dev>>>,
    host_ops: RefCell<HashSet<&'static str>>,
    compiles: Cell<usize>,
    compile_secs: Cell<f64>,
    /// Bytes of attention logits one program may hold.
    attn_bytes: usize,
    /// Query rows per attention program, when forced (`H3_TPU_ATTN_ROWS`).
    attn_rows: Option<usize>,
    donate: bool,
    wait: bool,
    trace: bool,
}

/// An argument of a program.
#[derive(Clone, Copy)]
enum In<'a> {
    B(&'a TpuBuf),
    W(&'a TpuWeight),
}

/// Where a program reads or writes inside a flat buffer.
#[derive(Clone, Copy)]
enum Off {
    /// Element 0.
    Zero,
    /// The runtime integer with this index.
    Int(usize),
}

/// A program under construction: the function, its buffer arguments and the
/// runtime scalar vectors.
struct Ctx {
    f: F,
    a: Vec<V>,
    ints: Option<V>,
    floats: Option<V>,
}

impl Ctx {
    /// Runtime integer `i` as a scalar.
    fn int(&mut self, i: usize) -> V {
        let v = self.ints.clone().expect("program declared no integers");
        let s = self.f.slice(&v, &[i], &[i + 1]);
        self.f.reshape(&s, &[])
    }
    /// Runtime float `i` as a scalar.
    fn flt(&mut self, i: usize) -> V {
        let v = self.floats.clone().expect("program declared no floats");
        let s = self.f.slice(&v, &[i], &[i + 1]);
        self.f.reshape(&s, &[])
    }
    /// `n` elements of argument `arg` from `off`, in the buffer's own type.
    fn raw(&mut self, arg: usize, off: Off, n: usize, dims: &[usize]) -> V {
        let a = self.a[arg].clone();
        assert!(
            n <= a.len(),
            "reading {n} elements of a {}-element buffer",
            a.len()
        );
        let s = match off {
            Off::Zero => self.f.slice(&a, &[0], &[n]),
            Off::Int(i) => {
                let o = self.int(i);
                self.f.dyn_slice(&a, &[&o], &[n])
            }
        };
        self.f.reshape(&s, dims)
    }
    /// [`Ctx::raw`] converted to f32, the type every op computes in.
    fn read(&mut self, arg: usize, off: Off, n: usize, dims: &[usize]) -> V {
        let r = self.raw(arg, off, n, dims);
        self.f.convert(&r, El::F32)
    }
    /// A weight argument, reshaped.
    fn weight(&mut self, arg: usize, dims: &[usize]) -> V {
        let a = self.a[arg].clone();
        self.f.reshape(&a, dims)
    }
    /// Argument `arg` with `v` written at `off`: the program's result for it.
    fn write(&mut self, arg: usize, off: Off, v: &V) -> V {
        let a = self.a[arg].clone();
        let flat = self.f.reshape(v, &[v.len()]);
        let flat = self.f.convert(&flat, a.el);
        assert!(
            flat.len() <= a.len(),
            "writing {} elements into a {}-element buffer",
            flat.len(),
            a.len()
        );
        match off {
            Off::Zero if flat.len() == a.len() => flat,
            Off::Zero => {
                let z = self.f.ci(0, &[]);
                self.f.dyn_update(&a, &flat, &[&z])
            }
            Off::Int(i) => {
                let o = self.int(i);
                self.f.dyn_update(&a, &flat, &[&o])
            }
        }
    }
    fn act(&mut self, v: &V, act: Act) -> V {
        let f = &mut self.f;
        match act {
            Act::None => v.clone(),
            Act::Silu => {
                let s = f.un("logistic", v);
                f.mul(v, &s)
            }
            Act::GeluTanh => {
                // 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))
                let x2 = f.mul(v, v);
                let x3 = f.mul(&x2, v);
                let c = f.mulf(&x3, 0.044715);
                let s = f.add(v, &c);
                let s = f.mulf(&s, 0.797_884_6);
                let t = f.un("tanh", &s);
                let t = f.addf(&t, 1.0);
                let h = f.mulf(v, 0.5);
                f.mul(&h, &t)
            }
            Act::GeluErf => {
                let s = f.mulf(v, std::f32::consts::FRAC_1_SQRT_2);
                let e = f.erf(&s);
                let e = f.addf(&e, 1.0);
                let h = f.mulf(v, 0.5);
                f.mul(&h, &e)
            }
        }
    }
    /// Rows `[rows, slots, dim]` of a modulation table (`table` is
    /// `[entries, slots, dim]`, `idx` one entry per row).
    fn mod_rows(&mut self, table: usize, idx: usize, rows: usize, dim: usize, slots: usize) -> V {
        let n = self.a[table].len();
        let entries = n / (slots * dim);
        let t = self.read(
            table,
            Off::Zero,
            entries * slots * dim,
            &[entries, slots * dim],
        );
        let i = self.raw(idx, Off::Zero, rows, &[rows]);
        assert_eq!(i.el, El::I32, "modulation indices are a u32 table");
        let g = self.f.take(&t, 0, &i);
        self.f.reshape(&g, &[rows, slots, dim])
    }
    fn slot(&mut self, rows_tab: &V, slot: usize) -> V {
        let (rows, dim) = (rows_tab.dims[0], rows_tab.dims[2]);
        let s = self.f.slice_axis(rows_tab, 1, slot, slot + 1);
        self.f.reshape(&s, &[rows, dim])
    }
}

/// The arguments of one call, collected while the op decides what it needs.
#[derive(Default)]
struct Args<'a> {
    ins: Vec<In<'a>>,
}

impl<'a> Args<'a> {
    fn b(&mut self, b: &'a TpuBuf) -> usize {
        self.ins.push(In::B(b));
        self.ins.len() - 1
    }
    fn w(&mut self, w: &'a TpuWeight) -> usize {
        self.ins.push(In::W(w));
        self.ins.len() - 1
    }
    fn opt(&mut self, b: Option<&'a TpuBuf>) -> Option<usize> {
        b.map(|b| self.b(b))
    }
}

/// A modulation table's argument indices.
#[derive(Clone, Copy)]
struct TabArgs {
    table: usize,
    idx: usize,
    slots: usize,
}

impl<'a> Args<'a> {
    fn tab(&mut self, m: &ModTable<'a, TpuBuf>) -> TabArgs {
        TabArgs {
            table: self.b(m.table),
            idx: self.b(m.idx),
            slots: m.slots,
        }
    }
}

/// A gate's arguments and the string that distinguishes its program.
enum GateArgs {
    None,
    Vector(usize),
    Table(TabArgs, usize),
}

impl GateArgs {
    fn of<'a>(args: &mut Args<'a>, g: &Gate<'a, TpuBuf>) -> Self {
        match g {
            Gate::None => GateArgs::None,
            Gate::Vector(v) => GateArgs::Vector(args.b(v)),
            Gate::Table(m) => GateArgs::Table(args.tab(&m.table), m.slot),
        }
    }
    fn key(&self) -> String {
        match self {
            GateArgs::None => "g-".into(),
            GateArgs::Vector(_) => "gv".into(),
            GateArgs::Table(t, slot) => format!("gt{}.{slot}", t.slots),
        }
    }
    /// `h + gate(a)` over `[rows, dim]`.
    fn apply(&self, c: &mut Ctx, h: &V, a: &V) -> V {
        let (rows, dim) = (h.dims[0], h.dims[1]);
        let a = match self {
            GateArgs::None => a.clone(),
            GateArgs::Vector(g) => {
                let g = c.read(*g, Off::Zero, dim, &[dim]);
                c.f.mul(a, &g)
            }
            GateArgs::Table(t, slot) => {
                let tab = c.mod_rows(t.table, t.idx, rows, dim, t.slots);
                let g = c.slot(&tab, *slot);
                c.f.mul(a, &g)
            }
        };
        c.f.add(h, &a)
    }
}

enum ModArgs {
    None,
    Table(TabArgs, usize, usize),
}

impl ModArgs {
    fn of<'a>(args: &mut Args<'a>, m: &Modulation<'a, TpuBuf>) -> Self {
        match m {
            Modulation::None => ModArgs::None,
            Modulation::Table { m, scale, shift } => ModArgs::Table(args.tab(m), *scale, *shift),
        }
    }
    fn key(&self) -> String {
        match self {
            ModArgs::None => "m-".into(),
            ModArgs::Table(t, scale, shift) => format!("m{}.{scale}.{shift}", t.slots),
        }
    }
}

/// `rms(x) · w`, then the modulation; `x` is `[rows, dim]`, `eps` a scalar.
fn rms(c: &mut Ctx, x: &V, w: Option<usize>, m: &ModArgs, eps: &V) -> V {
    let (rows, dim) = (x.dims[0], x.dims[1]);
    let sq = c.f.mul(x, x);
    let ms = c.f.sum(&sq, &[1]);
    let ms = c.f.mulf(&ms, 1.0 / dim as f32);
    let ms = c.f.add(&ms, eps);
    let inv = c.f.un("rsqrt", &ms);
    let inv = c.f.reshape(&inv, &[rows, 1]);
    let mut y = c.f.mul(x, &inv);
    if let Some(w) = w {
        let w = c.read(w, Off::Zero, dim, &[dim]);
        y = c.f.mul(&y, &w);
    }
    if let ModArgs::Table(t, scale, shift) = m {
        let tab = c.mod_rows(t.table, t.idx, rows, dim, t.slots);
        let sc = c.slot(&tab, *scale);
        let sh = c.slot(&tab, *shift);
        let sc = c.f.addf(&sc, 1.0);
        y = c.f.mul(&y, &sc);
        y = c.f.add(&y, &sh);
    }
    y
}

/// The epilogue of a convolution: `y` is `[1 | frames, cout, spatial…]`.
enum EpArgs {
    None,
    Relu,
    AddRelu(usize),
    Add(usize),
    Prelu(usize),
}

impl EpArgs {
    fn of<'a>(args: &mut Args<'a>, e: &ConvEpilogue<'a, TpuBuf>) -> Self {
        match e {
            ConvEpilogue::None => EpArgs::None,
            ConvEpilogue::Relu => EpArgs::Relu,
            ConvEpilogue::AddRelu(r) => EpArgs::AddRelu(args.b(r)),
            ConvEpilogue::Add(r) => EpArgs::Add(args.b(r)),
            ConvEpilogue::Prelu(r) => EpArgs::Prelu(args.b(r)),
        }
    }
    fn key(&self) -> &'static str {
        match self {
            EpArgs::None => "e-",
            EpArgs::Relu => "er",
            EpArgs::AddRelu(_) => "ear",
            EpArgs::Add(_) => "ea",
            EpArgs::Prelu(_) => "ep",
        }
    }
    fn apply(&self, c: &mut Ctx, y: &V) -> V {
        let zero = c.f.cf(0.0, &[]);
        match self {
            EpArgs::None => y.clone(),
            EpArgs::Relu => c.f.max(y, &zero),
            EpArgs::AddRelu(r) => {
                let r = c.read(*r, Off::Zero, y.len(), &y.dims);
                let s = c.f.add(y, &r);
                c.f.max(&s, &zero)
            }
            EpArgs::Add(r) => {
                let r = c.read(*r, Off::Zero, y.len(), &y.dims);
                c.f.add(y, &r)
            }
            EpArgs::Prelu(s) => {
                let cout = y.dims[1];
                let mut shape = vec![1; y.rank()];
                shape[1] = cout;
                let s = c.read(*s, Off::Zero, cout, &shape);
                let s =
                    c.f.broadcast(&s, &y.dims, &(0..y.rank()).collect::<Vec<_>>());
                let neg = c.f.mul(y, &s);
                let ge = c.f.cmp(y, &zero, "GE");
                c.f.select(&ge, y, &neg)
            }
        }
    }
}

/// `y + bias[c]` over `[b, c, spatial…]`.
fn add_bias(c: &mut Ctx, y: &V, bias: Option<usize>) -> V {
    let Some(b) = bias else { return y.clone() };
    let cout = y.dims[1];
    let mut shape = vec![1; y.rank()];
    shape[1] = cout;
    let b = c.read(b, Off::Zero, cout, &shape);
    let b =
        c.f.broadcast(&b, &y.dims, &(0..y.rank()).collect::<Vec<_>>());
    c.f.add(y, &b)
}

fn bf16_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &x in data {
        out.extend(half::bf16::from_f32(x).to_bits().to_le_bytes());
    }
    out
}

impl Tpu {
    /// Open the device named by the environment: `H3_TPU_BRIDGE` (the jaxlib
    /// stand-in), else the PJRT plugin at `H3_TPU_PLUGIN` / `TPU_LIBRARY_PATH`,
    /// else `libtpu.so` on the loader path or in `/lib`.
    pub fn new() -> Result<Self, String> {
        let rt = if let Ok(cmd) = std::env::var("H3_TPU_BRIDGE") {
            Runtime::Bridge(Rc::new(bridge::Bridge::spawn(&cmd)?))
        } else {
            let named = std::env::var("H3_TPU_PLUGIN")
                .or_else(|_| std::env::var("TPU_LIBRARY_PATH"))
                .ok();
            let candidates: Vec<String> = match named {
                Some(p) => vec![p],
                None => ["libtpu.so", "/lib/libtpu.so", "/usr/lib/libtpu.so"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            };
            let mut err = String::new();
            let mut api = None;
            for p in &candidates {
                match pjrt::Api::load(p) {
                    Ok(a) => {
                        api = Some(a);
                        break;
                    }
                    Err(e) => err = e,
                }
            }
            let api = api.ok_or(format!(
                "no PJRT plugin: {err} (set H3_TPU_PLUGIN to libtpu.so, or H3_TPU_BRIDGE to run on jaxlib)"
            ))?;
            let device = match std::env::var("H3_TPU_DEVICE") {
                Ok(v) => v
                    .parse::<usize>()
                    .map_err(|_| format!("H3_TPU_DEVICE={v}: an addressable device index"))?,
                Err(_) => 0,
            };
            Runtime::Pjrt(pjrt::Client::new(api, device)?)
        };
        let act = match std::env::var("H3_TPU_PRECISION").as_deref() {
            Ok("f32") => El::F32,
            Ok("bf16") => El::Bf16,
            Ok(other) => return Err(format!("H3_TPU_PRECISION={other}: f32 or bf16")),
            Err(_) if rt.is_tpu() => El::Bf16,
            Err(_) => El::F32,
        };
        let flag = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        let attn_mb = std::env::var("H3_TPU_ATTN_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4096);
        Ok(Tpu {
            rt,
            act,
            programs: RefCell::default(),
            ints: RefCell::default(),
            floats: RefCell::default(),
            boxes: RefCell::default(),
            cpu: Cpu,
            last: RefCell::new(None),
            host_ops: RefCell::default(),
            compiles: Cell::new(0),
            compile_secs: Cell::new(0.0),
            attn_bytes: attn_mb.max(1) << 20,
            attn_rows: std::env::var("H3_TPU_ATTN_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0),
            donate: !flag("H3_TPU_NO_DONATE"),
            wait: flag("H3_TPU_SYNC"),
            trace: flag("H3_TPU_TRACE"),
        })
    }

    /// Programs compiled so far and the seconds spent compiling them.
    pub fn compile_stats(&self) -> (usize, f64) {
        (self.compiles.get(), self.compile_secs.get())
    }

    /// Ops that ran on the host reference so far (not lowered yet).
    pub fn host_ops(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = self.host_ops.borrow().iter().copied().collect();
        v.sort_unstable();
        v
    }

    fn host_op(&self, name: &'static str) {
        if self.host_ops.borrow_mut().insert(name) {
            eprintln!(
                "h3-tpu: `{name}` is not lowered to StableHLO yet and runs on the host reference \
                 (correct, slow; see docs/tpu.md)"
            );
        }
    }

    fn put(&self, el: El, dims: &[usize], bytes: &[u8]) -> Rc<Dev> {
        Rc::new(
            self.rt
                .put(el, dims, bytes)
                .unwrap_or_else(|e| panic!("TPU upload of {dims:?} {}: {e}", el.name())),
        )
    }

    fn buf(&self, dev: Rc<Dev>, len: usize, el: El) -> TpuBuf {
        TpuBuf(Rc::new(BufInner {
            dev: RefCell::new(dev),
            len,
            cap: len.max(1),
            el,
        }))
    }

    fn upload_as(&self, data: &[f32], el: El) -> TpuBuf {
        let pad = [0f32];
        let d = if data.is_empty() { &pad[..] } else { data };
        let dev = match el {
            El::F32 => self.put(El::F32, &[d.len()], bytemuck::cast_slice(d)),
            El::Bf16 => self.put(El::Bf16, &[d.len()], &bf16_bytes(d)),
            _ => unreachable!(),
        };
        self.buf(dev, data.len(), el)
    }

    fn download_u32(&self, buf: &TpuBuf) -> Vec<u32> {
        assert_eq!(buf.0.el, El::I32);
        let mut out = vec![0u32; buf.0.cap];
        self.rt
            .get(&buf.0.dev.borrow(), bytemuck::cast_slice_mut(&mut out))
            .unwrap_or_else(|e| panic!("TPU download: {e}"));
        out.truncate(buf.0.len);
        out
    }

    /// A copy of `buf` on the CPU reference backend.
    fn to_cpu(&self, buf: &TpuBuf) -> h3_cpu::CpuBuf {
        if buf.0.el == El::I32 {
            self.cpu.upload_u32(&self.download_u32(buf))
        } else {
            self.cpu.upload(&self.download(buf))
        }
    }

    /// Replace the whole content of an activation / table buffer.
    fn store(&self, buf: &TpuBuf, data: &[f32]) {
        assert_eq!(data.len(), buf.0.len);
        let new = self.upload_as(data, buf.0.el);
        let dev = new.0.dev.borrow().clone();
        *buf.0.dev.borrow_mut() = dev;
    }

    fn scalar_ints(&self, v: &[i32]) -> Rc<Dev> {
        let mut cache = self.ints.borrow_mut();
        if cache.len() > SCALAR_CACHE {
            cache.clear();
        }
        cache
            .entry(v.to_vec())
            .or_insert_with(|| self.put(El::I32, &[v.len()], bytemuck::cast_slice(v)))
            .clone()
    }

    fn scalar_floats(&self, v: &[f32]) -> Rc<Dev> {
        let mut cache = self.floats.borrow_mut();
        if cache.len() > SCALAR_CACHE {
            cache.clear();
        }
        cache
            .entry(v.iter().map(|x| x.to_bits()).collect())
            .or_insert_with(|| self.put(El::F32, &[v.len()], bytemuck::cast_slice(v)))
            .clone()
    }

    /// The compiled program for `key`, built on first use.
    fn program(&self, key: &str, make: impl FnOnce() -> (String, Vec<bool>, usize)) -> Rc<Program> {
        if let Some(p) = self.programs.borrow().get(key) {
            return p.clone();
        }
        let (text, donor, outputs) = make();
        if self.trace {
            eprintln!("h3-tpu: compiling {key}\n{text}");
        }
        if let Ok(dir) = std::env::var("H3_TPU_DUMP") {
            // Every program as a portable StableHLO artifact, named by its key.
            let name: String = key
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c
                    } else {
                        '-'
                    }
                })
                .take(120)
                .collect();
            let file =
                std::path::Path::new(&dir).join(format!("{:04}-{name}.mlir", self.compiles.get()));
            if let Err(e) = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&file, &text))
            {
                eprintln!("h3-tpu: H3_TPU_DUMP: {}: {e}", file.display());
            }
        }
        let t0 = std::time::Instant::now();
        let exe = self
            .rt
            .compile(&text)
            .unwrap_or_else(|e| panic!("TPU compile of `{key}` failed: {e}\n{text}"));
        self.compiles.set(self.compiles.get() + 1);
        self.compile_secs
            .set(self.compile_secs.get() + t0.elapsed().as_secs_f64());
        let p = Rc::new(Program {
            exe,
            donor,
            outputs,
        });
        self.programs
            .borrow_mut()
            .insert(key.to_string(), p.clone());
        p
    }

    /// Run the program `key` (built on first use) over `ins`, the runtime
    /// `ints` / `floats`, and swap the buffers named by `outs` (indices into
    /// `ins`) for the program's results, in order.
    fn run(
        &self,
        key: &str,
        ins: &[In<'_>],
        ints: &[i32],
        floats: &[f32],
        outs: &[usize],
        build: impl FnOnce(&mut Ctx) -> Vec<V>,
    ) {
        let mut full = String::from(key);
        for a in ins {
            use std::fmt::Write;
            match a {
                In::B(b) => write!(full, "|{}{}", b.0.cap, b.0.el.name()).unwrap(),
                In::W(w) => write!(full, "|{}x{}{}", w.rows, w.cols, w.el.name()).unwrap(),
            }
        }
        let program = self.program(&full, || {
            let mut f = F::new();
            let mut donor = Vec::new();
            let a: Vec<V> = ins
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let d = self.donate && outs.contains(&i);
                    donor.push(d);
                    match a {
                        In::B(b) => f.arg(&[b.0.cap], b.0.el, d),
                        In::W(w) => f.arg(&[w.rows, w.cols], w.el, false),
                    }
                })
                .collect();
            let iv = (!ints.is_empty()).then(|| f.arg(&[ints.len()], El::I32, false));
            let fv = (!floats.is_empty()).then(|| f.arg(&[floats.len()], El::F32, false));
            donor.resize(
                donor.len() + iv.is_some() as usize + fv.is_some() as usize,
                false,
            );
            let mut c = Ctx {
                f,
                a,
                ints: iv,
                floats: fv,
            };
            let res = build(&mut c);
            assert_eq!(res.len(), outs.len(), "{key}: one result per output");
            for (r, &o) in res.iter().zip(outs) {
                let In::B(b) = ins[o] else {
                    panic!("{key}: a weight is not an output")
                };
                assert_eq!(
                    (r.dims.as_slice(), r.el),
                    (&[b.0.cap][..], b.0.el),
                    "{key}: result type"
                );
            }
            (c.f.finish(&res), donor, outs.len())
        });
        // A buffer is donated when this call holds its only handle and it is
        // bound to exactly one argument.
        let mut donate = vec![false; program.donor.len()];
        for &o in outs {
            let In::B(b) = ins[o] else { unreachable!() };
            let shared = ins.iter().enumerate().any(|(i, a)| match a {
                In::B(x) => i != o && Rc::ptr_eq(&x.0.dev.borrow(), &b.0.dev.borrow()),
                In::W(_) => false,
            });
            donate[o] = !shared && Rc::strong_count(&b.0.dev.borrow()) == 1;
        }
        let mut devs: Vec<Rc<Dev>> = ins
            .iter()
            .map(|a| match a {
                In::B(b) => b.0.dev.borrow().clone(),
                In::W(w) => w.dev.clone(),
            })
            .collect();
        if !ints.is_empty() {
            devs.push(self.scalar_ints(ints));
        }
        if !floats.is_empty() {
            devs.push(self.scalar_floats(floats));
        }
        let refs: Vec<&Dev> = devs.iter().map(|d| &**d).collect();
        let res = self
            .rt
            .execute(
                &program.exe,
                &refs,
                &program.donor,
                &donate,
                program.outputs,
                self.wait,
            )
            .unwrap_or_else(|e| panic!("TPU execution of `{full}` failed: {e}"));
        for (dev, &o) in res.into_iter().zip(outs) {
            let In::B(b) = ins[o] else { unreachable!() };
            let dev = Rc::new(dev);
            *self.last.borrow_mut() = Some(Rc::downgrade(&dev));
            *b.0.dev.borrow_mut() = dev;
        }
    }

    fn weight_as(&self, data: &[f32], rows: usize, cols: usize, round: Round) -> TpuWeight {
        assert_eq!(data.len(), rows * cols);
        let dev = match self.act {
            El::F32 => self.put(El::F32, &[rows, cols], bytemuck::cast_slice(data)),
            _ => self.put(El::Bf16, &[rows, cols], &bf16_bytes(data)),
        };
        TpuWeight {
            dev,
            rows,
            cols,
            el: self.act,
            round,
        }
    }

    /// One query chunk of [`Backend::attention`].
    #[allow(clippy::too_many_arguments)]
    fn attention_chunk(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        heads: usize,
        kv_heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
        r0: usize,
        chunk: usize,
        out: &TpuBuf,
    ) {
        let group = heads / kv_heads;
        self.run(
            &format!("attention|{heads}|{kv_heads}|{sq}|{sk}|{d}|{causal}|{chunk}"),
            &[In::B(q), In::B(k), In::B(v), In::B(out)],
            &[r0 as i32, (r0 * heads * d) as i32],
            &[],
            &[3],
            |c| {
                let q3 = c.raw(0, Off::Zero, heads * sq * d, &[heads, sq, d]);
                let zero = c.f.ci(0, &[]);
                let r = c.int(0);
                let qc = c.f.dyn_slice(&q3, &[&zero, &r, &zero], &[heads, chunk, d]);
                let qc = c.f.convert(&qc, El::F32);
                let qc = c.f.reshape(&qc, &[kv_heads, group * chunk, d]);
                let k3 = c.read(1, Off::Zero, kv_heads * sk * d, &[kv_heads, sk, d]);
                let v3 = c.read(2, Off::Zero, kv_heads * sk * d, &[kv_heads, sk, d]);
                let s = c.f.dot(&qc, &k3, &[(0, 0)], &[(2, 2)]);
                let s = c.f.mulf(&s, 1.0 / (d as f32).sqrt());
                let mut s = c.f.reshape(&s, &[kv_heads, group, chunk, sk]);
                if causal {
                    // Key j is visible to query row i when j ≤ i + (sk − sq).
                    let j = c.f.iota(&[chunk, sk], 1);
                    let i = c.f.iota(&[chunk, sk], 0);
                    let shift = c.f.ci(sk as i32 - sq as i32, &[]);
                    let i = c.f.add(&i, &r);
                    let i = c.f.add(&i, &shift);
                    let vis = c.f.cmp(&j, &i, "LE");
                    let vis = c.f.broadcast(&vis, &[kv_heads, group, chunk, sk], &[2, 3]);
                    let ninf = c.f.cf(f32::NEG_INFINITY, &[]);
                    s = c.f.select(&vis, &s, &ninf);
                }
                let m = c.f.reduce_max(&s, &[3]);
                let m = c.f.keep(&m, &s, &[3]);
                let e = c.f.sub(&s, &m);
                let e = c.f.un("exponential", &e);
                let z = c.f.sum(&e, &[3]);
                let z = c.f.keep(&z, &e, &[3]);
                let p = c.f.div(&e, &z);
                let p = c.f.reshape(&p, &[kv_heads, group * chunk, sk]);
                let o = c.f.dot(&p, &v3, &[(0, 0)], &[(2, 1)]);
                let o = c.f.reshape(&o, &[heads, chunk, d]);
                let o = c.f.transpose(&o, &[1, 0, 2]);
                vec![c.write(3, Off::Int(1), &o)]
            },
        );
    }

    /// The device index table of a [`BoxRows`] move: for every element of the
    /// destination range, the source element or −1.
    fn box_table(&self, b: &BoxRows, scatter: bool) -> (TpuBuf, usize) {
        let key = format!("{b:?}|{scatter}");
        if let Some(t) = self.boxes.borrow().get(&key) {
            return t.clone();
        }
        let n = b.len();
        let pairs: Vec<(usize, usize)> = (0..n)
            .map(|i| {
                let (g, p) = b.index(i);
                if scatter { (g, p) } else { (p, g) }
            })
            .collect();
        let lo = pairs.iter().map(|x| x.0).min().unwrap_or(0);
        let hi = pairs.iter().map(|x| x.0 + 1).max().unwrap_or(1);
        let mut map = vec![-1i32; hi - lo];
        for (dst, src) in pairs {
            map[dst - lo] = i32::try_from(src).expect("box_rows source index over i32");
        }
        let dev = self.put(El::I32, &[map.len()], bytemuck::cast_slice(&map));
        let t = (self.buf(dev, map.len(), El::I32), lo);
        let mut cache = self.boxes.borrow_mut();
        if cache.len() > BOX_CACHE {
            cache.clear();
        }
        cache.insert(key, t.clone());
        t
    }
}

impl Backend for Tpu {
    type Buf = TpuBuf;
    type Vsa = TpuVsa;
    type Weight = TpuWeight;

    fn name(&self) -> String {
        format!(
            "tpu: {}, {} activations",
            self.rt.platform(),
            self.act.name()
        )
    }

    /// Offsets are 32-bit scalars inside the programs.
    fn max_buffer_elems(&self) -> usize {
        i32::MAX as usize
    }

    // ---- memory ------------------------------------------------------------
    fn alloc(&self, len: usize) -> TpuBuf {
        // Zeros are made on the device: no host transfer.
        let (cap, el) = (len.max(1), self.act);
        let key = format!("zeros|{cap}|{}", el.name());
        let program = self.program(&key, || {
            let mut f = F::new();
            let z = f.cf(0.0, &[]);
            let z = f.bc(&z, &[cap]);
            let z = f.convert(&z, el);
            (f.finish(&[z]), Vec::new(), 1)
        });
        let dev = self
            .rt
            .execute(&program.exe, &[], &[], &[], 1, self.wait)
            .unwrap_or_else(|e| panic!("TPU execution of `{key}` failed: {e}"))
            .pop()
            .expect("one result");
        self.buf(Rc::new(dev), len, el)
    }
    fn upload(&self, data: &[f32]) -> TpuBuf {
        self.upload_as(data, self.act)
    }
    fn upload_table(&self, data: &[f32]) -> TpuBuf {
        self.upload_as(data, El::F32)
    }
    fn upload_u32(&self, data: &[u32]) -> TpuBuf {
        let pad = [0u32];
        let d = if data.is_empty() { &pad[..] } else { data };
        assert!(
            d.iter().all(|&x| x <= i32::MAX as u32),
            "u32 table entry over i32"
        );
        let dev = self.put(El::I32, &[d.len()], bytemuck::cast_slice(d));
        self.buf(dev, data.len(), El::I32)
    }
    fn write(&self, buf: &TpuBuf, data: &[f32]) {
        if data.len() == buf.0.len {
            self.store(buf, data);
        } else {
            let tmp = self.upload_as(data, buf.0.el);
            self.copy(&tmp, 0, buf, 0, data.len());
        }
    }
    fn download(&self, buf: &TpuBuf) -> Vec<f32> {
        let dev = buf.0.dev.borrow().clone();
        let mut out = match buf.0.el {
            El::F32 => {
                let mut o = vec![0f32; buf.0.cap];
                self.rt
                    .get(&dev, bytemuck::cast_slice_mut(&mut o))
                    .unwrap_or_else(|e| panic!("TPU download: {e}"));
                o
            }
            El::Bf16 => {
                let mut raw = vec![0u16; buf.0.cap];
                self.rt
                    .get(&dev, bytemuck::cast_slice_mut(&mut raw))
                    .unwrap_or_else(|e| panic!("TPU download: {e}"));
                raw.iter()
                    .map(|&b| half::bf16::from_bits(b).to_f32())
                    .collect()
            }
            _ => self
                .download_u32(buf)
                .into_iter()
                .map(f32::from_bits)
                .collect(),
        };
        out.truncate(buf.0.len);
        out
    }
    fn buf_len(&self, buf: &TpuBuf) -> usize {
        buf.0.len
    }
    fn copy(&self, src: &TpuBuf, so: usize, dst: &TpuBuf, d: usize, len: usize) {
        if len == 0 {
            return;
        }
        assert_eq!(
            src.0.el == El::I32,
            dst.0.el == El::I32,
            "copy between an index table and activations"
        );
        self.run(
            &format!("copy|{len}"),
            &[In::B(src), In::B(dst)],
            &[so as i32, d as i32],
            &[],
            &[1],
            |c| {
                let s = c.raw(0, Off::Int(0), len, &[len]);
                vec![c.write(1, Off::Int(1), &s)]
            },
        );
    }
    fn fill(&self, buf: &TpuBuf, off: usize, len: usize, value: f32) {
        if len == 0 {
            return;
        }
        self.run(
            &format!("fill|{len}"),
            &[In::B(buf)],
            &[off as i32],
            &[value],
            &[0],
            |c| {
                let v = c.flt(0);
                let v = c.f.bc(&v, &[len]);
                vec![c.write(0, Off::Int(0), &v)]
            },
        );
    }
    fn box_rows(&self, grid: &TpuBuf, packed: &TpuBuf, b: &BoxRows, scatter: bool) {
        if b.is_empty() {
            return;
        }
        let (table, lo) = self.box_table(b, scatter);
        let range = table.0.len;
        let (src, dst) = if scatter {
            (packed, grid)
        } else {
            (grid, packed)
        };
        self.run(
            &format!("box_rows|{range}"),
            &[In::B(src), In::B(dst), In::B(&table)],
            &[lo as i32],
            &[],
            &[1],
            |c| {
                let idx = c.raw(2, Off::Zero, range, &[range]);
                let zero = c.f.ci(0, &[]);
                let valid = c.f.cmp(&idx, &zero, "GE");
                let safe = c.f.max(&idx, &zero);
                let s = c.a[0].clone();
                let g = c.f.take(&s, 0, &safe);
                let g = c.f.convert(&g, c.a[1].el);
                let old = c.raw(1, Off::Int(0), range, &[range]);
                let new = c.f.select(&valid, &g, &old);
                vec![c.write(1, Off::Int(0), &new)]
            },
        );
    }
    fn weight(&self, data: &[f32], rows: usize, cols: usize) -> TpuWeight {
        self.weight_as(data, rows, cols, Round::None)
    }
    fn weight_bf16(&self, data: &[u16], rows: usize, cols: usize) -> TpuWeight {
        assert_eq!(data.len(), rows * cols);
        if self.act == El::Bf16 {
            return TpuWeight {
                dev: self.put(El::Bf16, &[rows, cols], bytemuck::cast_slice(data)),
                rows,
                cols,
                el: El::Bf16,
                round: Round::None,
            };
        }
        let f: Vec<f32> = data
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();
        self.weight(&f, rows, cols)
    }
    fn bf16_weights(&self) -> bool {
        self.act == El::Bf16
    }
    // The integer and block-scaled formats have no TPU matrix-unit form: they
    // are dequantized at load into the activation type.
    fn weight_q8(&self, q: &Q8) -> TpuWeight {
        self.weight(&q.dequantize(), q.rows, q.cols)
    }
    fn weight_q4(&self, q: &Q4) -> TpuWeight {
        self.weight(&q.dequantize(), q.rows, q.cols)
    }
    fn weight_nvfp4(&self, q: &Nvfp4) -> TpuWeight {
        let round = if q.act4 {
            Round::A4(q.act_scale.map(f32::to_bits))
        } else {
            Round::None
        };
        self.weight_as(&q.dequantize(), q.rows, q.cols, round)
    }
    fn weight_mxfp8(&self, q: &Mxfp8) -> TpuWeight {
        self.weight_as(&q.dequantize(), q.rows, q.cols, Round::Mx)
    }
    fn weight_bytes(&self, w: &TpuWeight) -> usize {
        w.rows * w.cols * w.el.bytes()
    }
    fn memory_free(&self) -> Option<usize> {
        self.rt.memory_free()
    }
    fn sync(&self) {
        let last = self.last.borrow().as_ref().and_then(|w| w.upgrade());
        if let Some(dev) = last {
            self.rt
                .ready(&dev)
                .unwrap_or_else(|e| panic!("TPU execution failed: {e}"));
        }
    }
    fn profile_report(&self) -> Option<String> {
        let (n, s) = self.compile_stats();
        let host = self.host_ops();
        Some(format!(
            "tpu: {n} programs compiled in {s:.1} s{}",
            if host.is_empty() {
                String::new()
            } else {
                format!("; host reference ops: {}", host.join(", "))
            }
        ))
    }

    // ---- transformer -------------------------------------------------------
    fn linear(
        &self,
        x: &TpuBuf,
        x_row: usize,
        rows: usize,
        w: &TpuWeight,
        bias: Option<&TpuBuf>,
        act: Act,
        y: &TpuBuf,
        y_row: usize,
    ) {
        if rows == 0 {
            return;
        }
        let (k, n) = (w.cols, w.rows);
        if w.round != Round::None {
            // W8A8 / W4A4 activation rounding has no matrix-unit form here; the
            // rows are rounded on the host exactly as the CPU reference does.
            self.host_op(if w.round == Round::Mx {
                "linear (MXFP8 activation rounding)"
            } else {
                "linear (NVFP4 W4A4 activation rounding)"
            });
            let xs = self.download(x);
            let xs = &xs[x_row * k..(x_row + rows) * k];
            let r = match w.round {
                Round::A4(s) => Nvfp4::round_rows_with(xs, k, s.map(f32::from_bits)),
                _ => Mxfp8::round_rows(xs, k),
            };
            let tmp = self.upload(&r);
            let plain = TpuWeight {
                dev: w.dev.clone(),
                rows: w.rows,
                cols: w.cols,
                el: w.el,
                round: Round::None,
            };
            return self.linear(&tmp, 0, rows, &plain, bias, act, y, y_row);
        }
        let mut a = Args::default();
        let (xi, wi) = (a.b(x), a.w(w));
        let bi = a.opt(bias);
        let yi = a.b(y);
        self.run(
            &format!("linear|{rows}|{}|{act:?}", bi.is_some()),
            &a.ins,
            &[(x_row * k) as i32, (y_row * n) as i32],
            &[],
            &[yi],
            |c| {
                let xr = c.raw(xi, Off::Int(0), rows * k, &[rows, k]);
                let wv = c.weight(wi, &[n, k]);
                let xr = c.f.convert(&xr, wv.el);
                let yv = c.f.dot(&xr, &wv, &[], &[(1, 1)]);
                let mut yv = c.f.convert(&yv, El::F32);
                if let Some(b) = bi {
                    let b = c.read(b, Off::Zero, n, &[n]);
                    yv = c.f.add(&yv, &b);
                }
                let yv = c.act(&yv, act);
                vec![c.write(yi, Off::Int(1), &yv)]
            },
        );
    }

    fn swiglu(&self, x: &TpuBuf, rows: usize, dim: usize, out: &TpuBuf) {
        self.run(
            &format!("swiglu|{rows}|{dim}"),
            &[In::B(x), In::B(out)],
            &[],
            &[],
            &[1],
            |c| {
                let x = c.read(0, Off::Zero, rows * 2 * dim, &[rows, 2 * dim]);
                let v = c.f.slice_axis(&x, 1, 0, dim);
                let g = c.f.slice_axis(&x, 1, dim, 2 * dim);
                let g = c.act(&g, Act::Silu);
                let o = c.f.mul(&v, &g);
                vec![c.write(1, Off::Zero, &o)]
            },
        );
    }

    fn rms_norm(
        &self,
        x: &TpuBuf,
        rows: usize,
        dim: usize,
        w: Option<&TpuBuf>,
        modulation: Modulation<'_, TpuBuf>,
        eps: f32,
        out: &TpuBuf,
    ) {
        let mut a = Args::default();
        let xi = a.b(x);
        let wi = a.opt(w);
        let m = ModArgs::of(&mut a, &modulation);
        let oi = a.b(out);
        self.run(
            &format!("rms_norm|{rows}|{dim}|{}|{}", wi.is_some(), m.key()),
            &a.ins,
            &[],
            &[eps],
            &[oi],
            |c| {
                let x = c.read(xi, Off::Zero, rows * dim, &[rows, dim]);
                let eps = c.flt(0);
                let y = rms(c, &x, wi, &m, &eps);
                vec![c.write(oi, Off::Zero, &y)]
            },
        );
    }

    fn residual_rms_norm(
        &self,
        h: &TpuBuf,
        a: &TpuBuf,
        rows: usize,
        dim: usize,
        gate: Gate<'_, TpuBuf>,
        w: Option<&TpuBuf>,
        modulation: Modulation<'_, TpuBuf>,
        eps: f32,
        normed: &TpuBuf,
    ) {
        let mut args = Args::default();
        let (hi, ai) = (args.b(h), args.b(a));
        let g = GateArgs::of(&mut args, &gate);
        let wi = args.opt(w);
        let m = ModArgs::of(&mut args, &modulation);
        let ni = args.b(normed);
        self.run(
            &format!(
                "residual_rms_norm|{rows}|{dim}|{}|{}|{}",
                g.key(),
                wi.is_some(),
                m.key()
            ),
            &args.ins,
            &[],
            &[eps],
            &[hi, ni],
            |c| {
                let hv = c.read(hi, Off::Zero, rows * dim, &[rows, dim]);
                let av = c.read(ai, Off::Zero, rows * dim, &[rows, dim]);
                // The norm reads the unrounded sum.
                let sum = g.apply(c, &hv, &av);
                let eps = c.flt(0);
                let y = rms(c, &sum, wi, &m, &eps);
                vec![c.write(hi, Off::Zero, &sum), c.write(ni, Off::Zero, &y)]
            },
        );
    }

    fn gate_residual(
        &self,
        h: &TpuBuf,
        a: &TpuBuf,
        rows: usize,
        dim: usize,
        gate: Gate<'_, TpuBuf>,
    ) {
        let mut args = Args::default();
        let (hi, ai) = (args.b(h), args.b(a));
        let g = GateArgs::of(&mut args, &gate);
        self.run(
            &format!("gate_residual|{rows}|{dim}|{}", g.key()),
            &args.ins,
            &[],
            &[],
            &[hi],
            |c| {
                let hv = c.read(hi, Off::Zero, rows * dim, &[rows, dim]);
                let av = c.read(ai, Off::Zero, rows * dim, &[rows, dim]);
                let sum = g.apply(c, &hv, &av);
                vec![c.write(hi, Off::Zero, &sum)]
            },
        );
    }

    fn layer_norm(
        &self,
        x: &TpuBuf,
        rows: usize,
        dim: usize,
        w: Option<&TpuBuf>,
        b: Option<&TpuBuf>,
        eps: f32,
        out: &TpuBuf,
    ) {
        let mut a = Args::default();
        let xi = a.b(x);
        let (wi, bi) = (a.opt(w), a.opt(b));
        let oi = a.b(out);
        self.run(
            &format!("layer_norm|{rows}|{dim}|{}|{}", wi.is_some(), bi.is_some()),
            &a.ins,
            &[],
            &[eps],
            &[oi],
            |c| {
                let x = c.read(xi, Off::Zero, rows * dim, &[rows, dim]);
                let mean = c.f.sum(&x, &[1]);
                let mean = c.f.mulf(&mean, 1.0 / dim as f32);
                let mean = c.f.reshape(&mean, &[rows, 1]);
                let d = c.f.sub(&x, &mean);
                let var = c.f.mul(&d, &d);
                let var = c.f.sum(&var, &[1]);
                let var = c.f.mulf(&var, 1.0 / dim as f32);
                let eps = c.flt(0);
                let var = c.f.add(&var, &eps);
                let inv = c.f.un("rsqrt", &var);
                let inv = c.f.reshape(&inv, &[rows, 1]);
                let mut y = c.f.mul(&d, &inv);
                if let Some(w) = wi {
                    let w = c.read(w, Off::Zero, dim, &[dim]);
                    y = c.f.mul(&y, &w);
                }
                if let Some(b) = bi {
                    let b = c.read(b, Off::Zero, dim, &[dim]);
                    y = c.f.add(&y, &b);
                }
                vec![c.write(oi, Off::Zero, &y)]
            },
        );
    }

    fn head_split(
        &self,
        src: &TpuBuf,
        rows: usize,
        stride: usize,
        col_off: usize,
        heads: usize,
        hd: usize,
        norm: Option<HeadNorm<'_, TpuBuf>>,
        rope: Option<Rope<'_, TpuBuf>>,
        out: &TpuBuf,
    ) {
        let mut a = Args::default();
        let si = a.b(src);
        let nw = norm.and_then(|n| a.opt(n.w));
        let rp = rope.map(|r| (a.b(r.cos), a.b(r.sin), r.rot));
        let oi = a.b(out);
        let eps = norm.map_or(0.0, |n| n.eps);
        self.run(
            &format!(
                "head_split|{rows}|{stride}|{col_off}|{heads}|{hd}|{}|{}|{:?}",
                norm.is_some(),
                nw.is_some(),
                rp.map(|r| r.2)
            ),
            &a.ins,
            &[],
            &[eps],
            &[oi],
            |c| {
                let x = c.raw(si, Off::Zero, rows * stride, &[rows, stride]);
                let x = c.f.slice_axis(&x, 1, col_off, col_off + heads * hd);
                let x = c.f.convert(&x, El::F32);
                let mut v = c.f.reshape(&x, &[rows, heads, hd]);
                if norm.is_some() {
                    let sq = c.f.mul(&v, &v);
                    let ms = c.f.sum(&sq, &[2]);
                    let ms = c.f.mulf(&ms, 1.0 / hd as f32);
                    let eps = c.flt(0);
                    let ms = c.f.add(&ms, &eps);
                    let inv = c.f.un("rsqrt", &ms);
                    let inv = c.f.reshape(&inv, &[rows, heads, 1]);
                    v = c.f.mul(&v, &inv);
                    if let Some(w) = nw {
                        let w = c.read(w, Off::Zero, hd, &[hd]);
                        v = c.f.mul(&v, &w);
                    }
                }
                if let Some((cos, sin, rot)) = rp {
                    let half = rot / 2;
                    let cs = c.read(cos, Off::Zero, rows * half, &[rows, 1, half]);
                    let sn = c.read(sin, Off::Zero, rows * half, &[rows, 1, half]);
                    let cs = c.f.broadcast(&cs, &[rows, heads, half], &[0, 1, 2]);
                    let sn = c.f.broadcast(&sn, &[rows, heads, half], &[0, 1, 2]);
                    let x1 = c.f.slice_axis(&v, 2, 0, half);
                    let x2 = c.f.slice_axis(&v, 2, half, rot);
                    let a1 = c.f.mul(&x1, &cs);
                    let a2 = c.f.mul(&x2, &sn);
                    let y1 = c.f.sub(&a1, &a2);
                    let b1 = c.f.mul(&x2, &cs);
                    let b2 = c.f.mul(&x1, &sn);
                    let y2 = c.f.add(&b1, &b2);
                    v = if rot < hd {
                        let rest = c.f.slice_axis(&v, 2, rot, hd);
                        c.f.concat(&[&y1, &y2, &rest], 2)
                    } else {
                        c.f.concat(&[&y1, &y2], 2)
                    };
                }
                let o = c.f.transpose(&v, &[1, 0, 2]);
                vec![c.write(oi, Off::Zero, &o)]
            },
        );
    }

    fn attention(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        heads: usize,
        kv_heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
        out: &TpuBuf,
    ) {
        // The logits of one program are [heads, chunk, sk] f32 (and their
        // exponentials): bound them, a 38k-token clip does not fit whole.
        let per_row = heads * sk * 4 * 2;
        let chunk = self
            .attn_rows
            .unwrap_or(self.attn_bytes / per_row.max(1))
            .clamp(1, sq.max(1));
        let mut r0 = 0;
        while r0 < sq {
            let n = chunk.min(sq - r0);
            self.attention_chunk(q, k, v, heads, kv_heads, sq, sk, d, causal, r0, n, out);
            r0 += n;
        }
    }

    fn attention_qk8(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        heads: usize,
        kv_heads: usize,
        sq: usize,
        sk: usize,
        d: usize,
        causal: bool,
        pv8: bool,
        out: &TpuBuf,
    ) {
        // The 8-bit recipes exist for tensor cores; a TPU gains nothing from
        // them, so they are emulated for compatibility: the INT8 rounding of
        // Q and K on the host and the exact attention on the device, FP8 P·V
        // entirely on the host reference.
        let (qh, kh) = (self.download(q), self.download(k));
        if pv8 {
            self.host_op("attention_qk8 (FP8 P·V)");
            let vh = self.download(v);
            let o = h3_core::vsa::attention_pv8_reference(
                &qh[..heads * sq * d],
                &kh[..kv_heads * sk * d],
                &vh[..kv_heads * sk * d],
                heads,
                kv_heads,
                sq,
                sk,
                d,
                causal,
            );
            let tmp = self.upload(&o);
            return self.copy(&tmp, 0, out, 0, o.len());
        }
        self.host_op("attention_qk8 (INT8 Q·Kᵀ rounding)");
        let (q8, k8) = h3_core::vsa::attn_qk8_round(
            &qh[..heads * sq * d],
            &kh[..kv_heads * sk * d],
            heads,
            kv_heads,
            sq,
            sk,
            d,
        );
        // The rounded values are not bf16-representable in general; keep them
        // in f32 tables so the device sees the oracle's inputs.
        let (q8, k8) = (self.upload_table(&q8), self.upload_table(&k8));
        self.attention(&q8, &k8, v, heads, kv_heads, sq, sk, d, causal, out);
    }

    fn vsa_prepare(&self, spec: &VsaSpec) -> TpuVsa {
        let plan = &spec.plan;
        let (seq, nb, te) = (plan.seq, plan.num_tiles(), plan.tile_elems);
        let mut assign = vec![0f32; nb * seq];
        let mut tile_of = vec![u32::MAX; seq];
        for t in 0..nb {
            let w = 1.0 / plan.block_sizes[t] as f32;
            for s in 0..plan.block_sizes[t] as usize {
                let tok = plan.slot_src[t * te + s] as usize;
                assign[t * seq + tok] = w;
                tile_of[tok] = t as u32;
            }
        }
        // The lowering walks the key tiles as prefix, then the regions in
        // order; every token must sit in exactly one tile.
        let mut at = plan.num_prefix_tiles;
        let contiguous = plan.regions.iter().all(|r| {
            let ok = r.start == at && r.topk > 0;
            at = r.end;
            ok
        }) && at == nb;
        let covered = tile_of.iter().all(|&t| t != u32::MAX);
        let native = !spec.qk8 && !spec.pv8 && contiguous && covered;
        if !covered {
            tile_of
                .iter_mut()
                .for_each(|t| *t = (*t).min(nb as u32 - 1));
        }
        TpuVsa {
            spec: spec.clone(),
            assign: self.upload_table(&assign),
            tile_of: self.upload_u32(&tile_of),
            scratch: (
                self.upload_table(&vec![0.0; spec.heads * nb * nb]),
                self.upload_table(&vec![0.0; spec.heads * nb * spec.head_dim]),
            ),
            native,
        }
    }

    /// Video sparse attention as **masked dense attention**: the coarse stage
    /// (tile means, scores, per-region top-k with ties to the lower tile, the
    /// pooled branch) decides which key tiles each query tile reads, and the
    /// fine stage is dense attention with every other key masked out. A TPU
    /// has no gather-driven kernel to win with, so this costs what dense
    /// attention costs and gives the sparse model's own result.
    fn vsa_attention(
        &self,
        q: &TpuBuf,
        k: &TpuBuf,
        v: &TpuBuf,
        gate: Option<&TpuBuf>,
        vsa: &TpuVsa,
        out: &TpuBuf,
    ) {
        let spec = &vsa.spec;
        if !vsa.native {
            self.host_op("vsa_attention (8-bit recipes)");
            let (cq, ck, cv) = (self.to_cpu(q), self.to_cpu(k), self.to_cpu(v));
            let cg = gate.map(|g| self.to_cpu(g));
            let co = self.to_cpu(out);
            self.cpu
                .vsa_attention(&cq, &ck, &cv, cg.as_ref(), spec, &co);
            return self.store(out, &self.cpu.download(&co));
        }
        let plan = &spec.plan;
        let (heads, d, seq, nb) = (spec.heads, spec.head_dim, plan.seq, plan.num_tiles());
        let prefix = plan.num_prefix_tiles;
        let (keep, pooled) = (&vsa.scratch.0, &vsa.scratch.1);
        let scale = spec.scale;
        // ---- coarse stage --------------------------------------------------
        let regions = plan.regions.clone();
        self.run(
            &format!(
                "vsa_coarse|{heads}|{d}|{seq}|{nb}|{prefix}|{regions:?}|{}",
                gate.is_some()
            ),
            &[
                In::B(q),
                In::B(k),
                In::B(v),
                In::B(&vsa.assign),
                In::B(keep),
                In::B(pooled),
            ],
            &[],
            &[scale],
            &[4, 5],
            |c| {
                let a = c.read(3, Off::Zero, nb * seq, &[nb, seq]);
                let mean = |c: &mut Ctx, arg: usize| {
                    let x = c.read(arg, Off::Zero, heads * seq * d, &[heads, seq, d]);
                    let m = c.f.dot(&x, &a, &[], &[(1, 1)]);
                    c.f.transpose(&m, &[0, 2, 1])
                };
                let (qc, kc, vc) = (mean(c, 0), mean(c, 1), mean(c, 2));
                let s = c.f.dot(&qc, &kc, &[(0, 0)], &[(2, 2)]);
                let sc = c.flt(0);
                let s = c.f.mul(&s, &sc);
                // The pooled branch reads every tile.
                let m = c.f.reduce_max(&s, &[2]);
                let m = c.f.keep(&m, &s, &[2]);
                let e = c.f.sub(&s, &m);
                let e = c.f.un("exponential", &e);
                let z = c.f.sum(&e, &[2]);
                let z = c.f.keep(&z, &e, &[2]);
                let p = c.f.div(&e, &z);
                let pv = c.f.dot(&p, &vc, &[(0, 0)], &[(2, 1)]);
                // Which key tiles each query tile keeps, as 0 / 1.
                let one = c.f.cf(1.0, &[]);
                let zero = c.f.cf(0.0, &[]);
                let mut parts = Vec::new();
                if prefix > 0 {
                    parts.push(c.f.bc(&one, &[heads, nb, prefix]));
                }
                for r in &regions {
                    let len = r.num_tiles();
                    if r.is_dense() {
                        parts.push(c.f.bc(&one, &[heads, nb, len]));
                        continue;
                    }
                    // Top-k with ties to the lower tile: everything above the
                    // k-th score, then the first of its equals to fill k.
                    let sr = c.f.slice_axis(&s, 2, r.start, r.end);
                    let top = c.f.top_k_values(&sr, r.topk);
                    let thr = c.f.slice_axis(&top, 2, r.topk - 1, r.topk);
                    let thr = c.f.broadcast(&thr, &[heads, nb, len], &[0, 1, 2]);
                    let gt = c.f.cmp(&sr, &thr, "GT");
                    let eq = c.f.cmp(&sr, &thr, "EQ");
                    let ones = c.f.bc(&one, &[heads, nb, len]);
                    let gtf = c.f.select(&gt, &ones, &zero);
                    let eqf = c.f.select(&eq, &ones, &zero);
                    let above = c.f.sum(&gtf, &[2]);
                    let above = c.f.reshape(&above, &[heads, nb, 1]);
                    let kf = c.f.cf(r.topk as f32, &[]);
                    let need = c.f.sub(&kf, &above);
                    let need = c.f.broadcast(&need, &[heads, nb, len], &[0, 1, 2]);
                    let (row, col) = (c.f.iota(&[len, len], 0), c.f.iota(&[len, len], 1));
                    let tri = c.f.cmp(&row, &col, "LE");
                    let tri_one = c.f.bc(&one, &[len, len]);
                    let tri = c.f.select(&tri, &tri_one, &zero);
                    let cum = c.f.dot(&eqf, &tri, &[], &[(2, 0)]);
                    let fits = c.f.cmp(&cum, &need, "LE");
                    let tie = c.f.bin("and", &eq, &fits);
                    let kept = c.f.bin("or", &gt, &tie);
                    parts.push(c.f.select(&kept, &ones, &zero));
                }
                let refs: Vec<&V> = parts.iter().collect();
                let mut keepv = c.f.concat(&refs, 2);
                if prefix > 0 {
                    // Prefix query tiles read everything.
                    let qt = c.f.iota(&[heads, nb, nb], 1);
                    let p = c.f.ci(prefix as i32, &[]);
                    let dense = c.f.cmp(&qt, &p, "LT");
                    let ones = c.f.bc(&one, &[heads, nb, nb]);
                    keepv = c.f.select(&dense, &ones, &keepv);
                }
                vec![c.write(4, Off::Zero, &keepv), c.write(5, Off::Zero, &pv)]
            },
        );
        // ---- fine stage: masked dense attention over query chunks ------------
        let per_row = heads * seq * 4 * 3;
        let chunk = self
            .attn_rows
            .unwrap_or(self.attn_bytes / per_row.max(1))
            .clamp(1, seq.max(1));
        let mut r0 = 0;
        while r0 < seq {
            let n = chunk.min(seq - r0);
            let mut a = Args::default();
            let (qi, ki, vi) = (a.b(q), a.b(k), a.b(v));
            let (keepi, ti, pi) = (a.b(keep), a.b(&vsa.tile_of), a.b(pooled));
            let gi = a.opt(gate);
            let oi = a.b(out);
            self.run(
                &format!("vsa_fine|{heads}|{d}|{seq}|{nb}|{n}|{}", gi.is_some()),
                &a.ins,
                &[r0 as i32, (r0 * heads * d) as i32],
                &[scale],
                &[oi],
                |c| {
                    let zero = c.f.ci(0, &[]);
                    let r = c.int(0);
                    let q3 = c.raw(qi, Off::Zero, heads * seq * d, &[heads, seq, d]);
                    let qc = c.f.dyn_slice(&q3, &[&zero, &r, &zero], &[heads, n, d]);
                    let qc = c.f.convert(&qc, El::F32);
                    let k3 = c.read(ki, Off::Zero, heads * seq * d, &[heads, seq, d]);
                    let v3 = c.read(vi, Off::Zero, heads * seq * d, &[heads, seq, d]);
                    let s = c.f.dot(&qc, &k3, &[(0, 0)], &[(2, 2)]);
                    let sc = c.flt(0);
                    let s = c.f.mul(&s, &sc);
                    let keep3 = c.read(keepi, Off::Zero, heads * nb * nb, &[heads, nb, nb]);
                    let tq = c.raw(ti, Off::Int(0), n, &[n]);
                    let tk = c.raw(ti, Off::Zero, seq, &[seq]);
                    let rows = c.f.take(&keep3, 1, &tq);
                    let vis = c.f.take(&rows, 2, &tk);
                    let half = c.f.cf(0.5, &[]);
                    let vis = c.f.cmp(&vis, &half, "GT");
                    let ninf = c.f.cf(f32::NEG_INFINITY, &[]);
                    let s = c.f.select(&vis, &s, &ninf);
                    let m = c.f.reduce_max(&s, &[2]);
                    let m = c.f.keep(&m, &s, &[2]);
                    let e = c.f.sub(&s, &m);
                    let e = c.f.un("exponential", &e);
                    let z = c.f.sum(&e, &[2]);
                    let z = c.f.keep(&z, &e, &[2]);
                    let p = c.f.div(&e, &z);
                    let mut o = c.f.dot(&p, &v3, &[(0, 0)], &[(2, 1)]);
                    if let Some(g) = gi {
                        let pooled3 = c.read(pi, Off::Zero, heads * nb * d, &[heads, nb, d]);
                        let pr = c.f.take(&pooled3, 1, &tq);
                        let g3 = c.raw(g, Off::Zero, heads * seq * d, &[heads, seq, d]);
                        let g3 = c.f.dyn_slice(&g3, &[&zero, &r, &zero], &[heads, n, d]);
                        let g3 = c.f.convert(&g3, El::F32);
                        let add = c.f.mul(&pr, &g3);
                        o = c.f.add(&o, &add);
                    }
                    let o = c.f.transpose(&o, &[1, 0, 2]);
                    vec![c.write(oi, Off::Int(1), &o)]
                },
            );
            r0 += n;
        }
    }

    fn patchify(
        &self,
        latent: &TpuBuf,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        (pt, ph, pw): (usize, usize, usize),
        out: &TpuBuf,
        out_row: usize,
    ) {
        let (tt, hh, ww) = (t / pt, h / ph, w / pw);
        let f = c * pt * ph * pw;
        self.run(
            &format!("patchify|{c}|{t}|{h}|{w}|{pt}|{ph}|{pw}"),
            &[In::B(latent), In::B(out)],
            &[(out_row * f) as i32],
            &[],
            &[1],
            |cx| {
                let l = cx.raw(0, Off::Zero, c * t * h * w, &[c, tt, pt, hh, ph, ww, pw]);
                let l = cx.f.transpose(&l, &[1, 3, 5, 0, 2, 4, 6]);
                let l = cx.f.reshape(&l, &[tt * hh * ww * f]);
                vec![cx.write(1, Off::Int(0), &l)]
            },
        );
    }

    fn unpatchify(
        &self,
        x: &TpuBuf,
        x_row: usize,
        x_stride: usize,
        col: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        (pt, ph, pw): (usize, usize, usize),
        out: &TpuBuf,
    ) {
        let (tt, hh, ww) = (t / pt, h / ph, w / pw);
        let f = c * pt * ph * pw;
        let rows = tt * hh * ww;
        self.run(
            &format!("unpatchify|{x_stride}|{col}|{c}|{t}|{h}|{w}|{pt}|{ph}|{pw}"),
            &[In::B(x), In::B(out)],
            &[(x_row * x_stride) as i32],
            &[],
            &[1],
            |cx| {
                let r = cx.raw(0, Off::Int(0), rows * x_stride, &[rows, x_stride]);
                let r = cx.f.slice_axis(&r, 1, col, col + f);
                let r = cx.f.reshape(&r, &[tt, hh, ww, c, pt, ph, pw]);
                let r = cx.f.transpose(&r, &[3, 0, 4, 1, 5, 2, 6]);
                let r = cx.f.reshape(&r, &[c * t * h * w]);
                vec![cx.write(1, Off::Zero, &r)]
            },
        );
    }

    fn flow_step(
        &self,
        x: &TpuBuf,
        off: usize,
        v: &TpuBuf,
        v_off: usize,
        noise: Option<&TpuBuf>,
        n: usize,
        step: FlowStep,
    ) {
        if n == 0 {
            return;
        }
        let mut a = Args::default();
        let (xi, vi) = (a.b(x), a.b(v));
        let (kind, floats, zi) = match step {
            FlowStep::Euler { sigma, next } => ("euler", vec![sigma - next], None),
            FlowStep::Terminal { sigma } => ("euler", vec![sigma], None),
            FlowStep::Renoise { sigma, next } => (
                "renoise",
                vec![sigma, next],
                Some(a.b(noise.expect("renoise needs noise"))),
            ),
        };
        self.run(
            &format!("flow_step|{kind}|{n}"),
            &a.ins,
            &[off as i32, v_off as i32],
            &floats,
            &[xi],
            |c| {
                let xv = c.read(xi, Off::Int(0), n, &[n]);
                let vv = c.read(vi, Off::Int(1), n, &[n]);
                let s = c.flt(0);
                let sv = c.f.mul(&vv, &s);
                let x0 = c.f.add(&xv, &sv);
                let y = match zi {
                    None => x0,
                    Some(z) => {
                        let z = c.read(z, Off::Int(0), n, &[n]);
                        let next = c.flt(1);
                        let one = c.f.cf(1.0, &[]);
                        let keep = c.f.sub(&one, &next);
                        let a = c.f.mul(&x0, &keep);
                        let b = c.f.mul(&z, &next);
                        c.f.add(&a, &b)
                    }
                };
                vec![c.write(xi, Off::Int(0), &y)]
            },
        );
    }

    fn axpby(&self, y: &TpuBuf, off: usize, a: f32, x: &TpuBuf, x_off: usize, b: f32, n: usize) {
        if n == 0 {
            return;
        }
        self.run(
            &format!("axpby|{n}"),
            &[In::B(y), In::B(x)],
            &[off as i32, x_off as i32],
            &[a, b],
            &[0],
            |c| {
                let yv = c.read(0, Off::Int(0), n, &[n]);
                let xv = c.read(1, Off::Int(1), n, &[n]);
                let (a, b) = (c.flt(0), c.flt(1));
                let ya = c.f.mul(&yv, &a);
                let xb = c.f.mul(&xv, &b);
                let s = c.f.add(&ya, &xb);
                vec![c.write(0, Off::Int(0), &s)]
            },
        );
    }

    fn channel_affine(
        &self,
        x: &TpuBuf,
        ch: usize,
        inner: usize,
        scale: &TpuBuf,
        shift: Option<&TpuBuf>,
        out: &TpuBuf,
    ) {
        let mut a = Args::default();
        let (xi, si) = (a.b(x), a.b(scale));
        let hi = a.opt(shift);
        let oi = a.b(out);
        self.run(
            &format!("channel_affine|{ch}|{inner}|{}", hi.is_some()),
            &a.ins,
            &[],
            &[],
            &[oi],
            |c| {
                let x = c.read(xi, Off::Zero, ch * inner, &[ch, inner]);
                let s = c.read(si, Off::Zero, ch, &[ch, 1]);
                let mut y = c.f.mul(&x, &s);
                if let Some(h) = hi {
                    let h = c.read(h, Off::Zero, ch, &[ch, 1]);
                    y = c.f.add(&y, &h);
                }
                vec![c.write(oi, Off::Zero, &y)]
            },
        );
    }

    // ---- convolutions --------------------------------------------------------
    fn conv2d(
        &self,
        a: &TpuBuf,
        b: Option<&TpuBuf>,
        s: &ConvShape,
        w: &TpuWeight,
        bias: Option<&TpuBuf>,
        ep: ConvEpilogue<'_, TpuBuf>,
        out: &TpuBuf,
    ) {
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()), "conv2d weight shape");
        let mut args = Args::default();
        let ai = args.b(a);
        let bi = args.opt(b);
        let wi = args.w(w);
        let biasi = args.opt(bias);
        let e = EpArgs::of(&mut args, &ep);
        let oi = args.b(out);
        let s = *s;
        self.run(
            &format!("conv2d|{s:?}|{}|{}", biasi.is_some(), e.key()),
            &args.ins,
            &[],
            &[],
            &[oi],
            |c| {
                let mut x = c.raw(
                    ai,
                    Off::Zero,
                    s.frames * s.cin_a * s.h * s.w,
                    &[s.frames, s.cin_a, s.h, s.w],
                );
                if let Some(b) = bi {
                    let xb = c.raw(
                        b,
                        Off::Zero,
                        s.frames * s.cin_b * s.h * s.w,
                        &[s.frames, s.cin_b, s.h, s.w],
                    );
                    x = c.f.concat(&[&x, &xb], 1);
                }
                if s.upsample {
                    // Nearest ×2: every pixel repeated along both axes.
                    let (f, ch) = (s.frames, s.cin());
                    let x6 = c.f.reshape(&x, &[f, ch, s.h, 1, s.w, 1]);
                    let x6 =
                        c.f.broadcast(&x6, &[f, ch, s.h, 2, s.w, 2], &[0, 1, 2, 3, 4, 5]);
                    x = c.f.reshape(&x6, &[f, ch, s.h * 2, s.w * 2]);
                }
                let wv = c.weight(wi, &[s.cout, s.cin(), s.k, s.k]);
                let x = c.f.convert(&x, wv.el);
                let p = (s.k / 2) as i64;
                let y =
                    c.f.conv(&x, &wv, &[1, 1], &[(p, p), (p, p)], &[1, 1], &[1, 1], 1);
                let y = c.f.convert(&y, El::F32);
                let y = add_bias(c, &y, biasi);
                let y = e.apply(c, &y);
                vec![c.write(oi, Off::Zero, &y)]
            },
        );
    }

    fn conv3d(
        &self,
        x: &TpuBuf,
        s: &Conv3dShape,
        w: &TpuWeight,
        bias: Option<&TpuBuf>,
        ep: ConvEpilogue<'_, TpuBuf>,
        out: &TpuBuf,
    ) {
        assert!(
            !matches!(ep, ConvEpilogue::Prelu(_)),
            "PReLU is a conv2d epilogue"
        );
        assert_eq!((w.rows, w.cols), (s.cout, s.k_len()), "conv3d weight shape");
        let mut args = Args::default();
        let xi = args.b(x);
        let wi = args.w(w);
        let biasi = args.opt(bias);
        let e = EpArgs::of(&mut args, &ep);
        let oi = args.b(out);
        let s = *s;
        self.run(
            &format!("conv3d|{s:?}|{}|{}", biasi.is_some(), e.key()),
            &args.ins,
            &[],
            &[],
            &[oi],
            |c| {
                let mut xv = c.raw(xi, Off::Zero, s.in_len(), &[1, s.cin, s.t, s.h, s.w]);
                // Temporal padding is always zero; spatial padding reflects or is zero.
                let (ph, pw) = match s.spatial_pad {
                    Pad::Reflect => {
                        xv = c.f.reflect_pad(&xv, 3, s.pad_h.0, s.pad_h.1);
                        xv = c.f.reflect_pad(&xv, 4, s.pad_w.0, s.pad_w.1);
                        ((0, 0), (0, 0))
                    }
                    Pad::Zero => (
                        (s.pad_h.0 as i64, s.pad_h.1 as i64),
                        (s.pad_w.0 as i64, s.pad_w.1 as i64),
                    ),
                };
                let wv = c.weight(wi, &[s.cout, s.cin / s.groups, s.k.0, s.k.1, s.k.2]);
                let xv = c.f.convert(&xv, wv.el);
                let y = c.f.conv(
                    &xv,
                    &wv,
                    &[s.stride.0, s.stride.1, s.stride.2],
                    &[(s.pad_t.0 as i64, s.pad_t.1 as i64), ph, pw],
                    &[1, 1, 1],
                    &[1, 1, 1],
                    s.groups,
                );
                let y = c.f.convert(&y, El::F32);
                let y = add_bias(c, &y, biasi);
                let y = e.apply(c, &y);
                vec![c.write(oi, Off::Zero, &y)]
            },
        );
    }

    fn conv1d(
        &self,
        x: &TpuBuf,
        s: &Conv1dShape,
        w: &TpuWeight,
        bias: Option<&TpuBuf>,
        ep: ConvEpilogue<'_, TpuBuf>,
        out: &TpuBuf,
    ) {
        assert!(
            !matches!(ep, ConvEpilogue::Prelu(_)),
            "PReLU is a conv2d epilogue"
        );
        assert_eq!(
            (w.rows, w.cols),
            (s.cout, (s.cin / s.groups) * s.k),
            "conv1d weight shape"
        );
        let mut args = Args::default();
        let xi = args.b(x);
        let wi = args.w(w);
        let biasi = args.opt(bias);
        let e = EpArgs::of(&mut args, &ep);
        let oi = args.b(out);
        let s = *s;
        self.run(
            &format!("conv1d|{s:?}|{}|{}", biasi.is_some(), e.key()),
            &args.ins,
            &[],
            &[],
            &[oi],
            |c| {
                let xv = c.raw(xi, Off::Zero, s.cin * s.len, &[1, s.cin, s.len]);
                let wv = c.weight(wi, &[s.cout, s.cin / s.groups, s.k]);
                let xv = c.f.convert(&xv, wv.el);
                let y = c.f.conv(
                    &xv,
                    &wv,
                    &[s.stride],
                    &[(s.pad.0 as i64, s.pad.1 as i64)],
                    &[1],
                    &[s.dilation],
                    s.groups,
                );
                let y = c.f.convert(&y, El::F32);
                let y = add_bias(c, &y, biasi);
                let y = e.apply(c, &y);
                vec![c.write(oi, Off::Zero, &y)]
            },
        );
    }

    fn replicate_pad1d(
        &self,
        x: &TpuBuf,
        ch: usize,
        len: usize,
        left: usize,
        right: usize,
        out: &TpuBuf,
    ) {
        self.run(
            &format!("replicate_pad1d|{ch}|{len}|{left}|{right}"),
            &[In::B(x), In::B(out)],
            &[],
            &[],
            &[1],
            |c| {
                let x = c.raw(0, Off::Zero, ch * len, &[ch, len]);
                let mut parts = Vec::new();
                if left > 0 {
                    let e = c.f.slice_axis(&x, 1, 0, 1);
                    parts.push(c.f.broadcast(&e, &[ch, left], &[0, 1]));
                }
                parts.push(x.clone());
                if right > 0 {
                    let e = c.f.slice_axis(&x, 1, len - 1, len);
                    parts.push(c.f.broadcast(&e, &[ch, right], &[0, 1]));
                }
                let refs: Vec<&V> = parts.iter().collect();
                let y = c.f.concat(&refs, 1);
                vec![c.write(1, Off::Zero, &y)]
            },
        );
    }

    fn conv_transpose1d(
        &self,
        x: &TpuBuf,
        s: &ConvT1dShape,
        w: &TpuWeight,
        bias: Option<&TpuBuf>,
        out: &TpuBuf,
    ) {
        assert_eq!(
            (w.rows, w.cols),
            (s.cin, (s.cout / s.groups) * s.k),
            "conv_transpose1d weight shape"
        );
        let mut args = Args::default();
        let xi = args.b(x);
        let wi = args.w(w);
        let biasi = args.opt(bias);
        let oi = args.b(out);
        let s = *s;
        self.run(
            &format!("conv_transpose1d|{s:?}|{}", biasi.is_some()),
            &args.ins,
            &[],
            &[],
            &[oi],
            |c| {
                let (g, cg, og) = (s.groups, s.cin / s.groups, s.cout / s.groups);
                let xv = c.raw(xi, Off::Zero, s.cin * s.len, &[1, s.cin, s.len]);
                // A transposed convolution is a convolution of the input
                // dilated by the stride with the kernel flipped and its
                // channel roles swapped inside each group.
                let wv = c.weight(wi, &[g, cg, og, s.k]);
                let wv = c.f.transpose(&wv, &[0, 2, 1, 3]);
                let wv = c.f.reshape(&wv, &[s.cout, cg, s.k]);
                let wv = c.f.reverse(&wv, 2);
                let xv = c.f.convert(&xv, wv.el);
                let p = s.k as i64 - 1 - s.pad as i64;
                let y = c.f.conv(&xv, &wv, &[1], &[(p, p)], &[s.stride], &[1], g);
                let y = c.f.convert(&y, El::F32);
                let y = add_bias(c, &y, biasi);
                vec![c.write(oi, Off::Zero, &y)]
            },
        );
    }

    fn group_norm(
        &self,
        x: &TpuBuf,
        ch: usize,
        t: usize,
        hw: usize,
        groups: usize,
        per_frame: bool,
        w: &TpuBuf,
        b: &TpuBuf,
        eps: f32,
        act: Act,
        out: &TpuBuf,
    ) {
        let cg = ch / groups;
        self.run(
            &format!("group_norm|{ch}|{t}|{hw}|{groups}|{per_frame}|{act:?}"),
            &[In::B(x), In::B(w), In::B(b), In::B(out)],
            &[],
            &[eps],
            &[3],
            |c| {
                let x = c.read(0, Off::Zero, ch * t * hw, &[groups, cg, t, hw]);
                let axes: &[usize] = if per_frame { &[1, 3] } else { &[1, 2, 3] };
                let n = if per_frame { cg * hw } else { cg * t * hw };
                let mean = c.f.sum(&x, axes);
                let mean = c.f.mulf(&mean, 1.0 / n as f32);
                let mean = c.f.keep(&mean, &x, axes);
                let mean = c.f.broadcast(&mean, &x.dims, &[0, 1, 2, 3]);
                let d = c.f.sub(&x, &mean);
                let var = c.f.mul(&d, &d);
                let var = c.f.sum(&var, axes);
                let var = c.f.mulf(&var, 1.0 / n as f32);
                let eps = c.flt(0);
                let var = c.f.add(&var, &eps);
                let inv = c.f.un("rsqrt", &var);
                let inv = c.f.keep(&inv, &x, axes);
                let inv = c.f.broadcast(&inv, &x.dims, &[0, 1, 2, 3]);
                let y = c.f.mul(&d, &inv);
                let y = c.f.reshape(&y, &[ch, t * hw]);
                let w = c.read(1, Off::Zero, ch, &[ch, 1]);
                let b = c.read(2, Off::Zero, ch, &[ch, 1]);
                let y = c.f.mul(&y, &w);
                let y = c.f.add(&y, &b);
                let y = c.act(&y, act);
                vec![c.write(3, Off::Zero, &y)]
            },
        );
    }

    fn snake(&self, x: &TpuBuf, ch: usize, len: usize, snake: Snake<'_, TpuBuf>) {
        let mut a = Args::default();
        let xi = a.b(x);
        let (kind, ai, bi) = match snake {
            Snake::Alpha(al) => ("alpha", a.b(al), None),
            Snake::AlphaBeta { alpha, beta } => ("alphabeta", a.b(alpha), Some(a.b(beta))),
        };
        self.run(
            &format!("snake|{kind}|{ch}|{len}"),
            &a.ins,
            &[],
            &[],
            &[xi],
            |c| {
                let x = c.read(xi, Off::Zero, ch * len, &[ch, len]);
                let al = c.read(ai, Off::Zero, ch, &[ch, 1]);
                let (al, den) = match bi {
                    None => (al.clone(), al),
                    Some(b) => {
                        let b = c.read(b, Off::Zero, ch, &[ch, 1]);
                        (c.f.un("exponential", &al), c.f.un("exponential", &b))
                    }
                };
                let den = c.f.addf(&den, 1e-9);
                let one = c.f.cf(1.0, &[]);
                let inv = c.f.div(&one, &den);
                let ax = c.f.mul(&x, &al);
                let s = c.f.un("sine", &ax);
                let s2 = c.f.mul(&s, &s);
                let add = c.f.mul(&s2, &inv);
                let y = c.f.add(&x, &add);
                vec![c.write(xi, Off::Zero, &y)]
            },
        );
    }

    fn trilinear_resize(
        &self,
        x: &TpuBuf,
        ch: usize,
        t: usize,
        h: usize,
        w: usize,
        t2: usize,
        h2: usize,
        w2: usize,
        out: &TpuBuf,
    ) {
        // The source taps and weights of one axis (`align_corners=False`).
        let taps = |n_in: usize, n_out: usize| -> (Vec<i32>, Vec<i32>, Vec<f32>) {
            let mut r = (Vec::new(), Vec::new(), Vec::new());
            for o in 0..n_out {
                let scale = n_in as f32 / n_out as f32;
                let src = (scale * (o as f32 + 0.5) - 0.5).max(0.0);
                let i0 = (src.floor() as usize).min(n_in - 1);
                let i1 = (i0 + 1).min(n_in - 1);
                r.0.push(i0 as i32);
                r.1.push(i1 as i32);
                r.2.push(src - i0 as f32);
            }
            r
        };
        self.run(
            &format!("trilinear|{ch}|{t}|{h}|{w}|{t2}|{h2}|{w2}"),
            &[In::B(x), In::B(out)],
            &[],
            &[],
            &[1],
            |c| {
                let mut v = c.read(0, Off::Zero, ch * t * h * w, &[ch, t, h, w]);
                // x, then y, then t: the order of the reference's lerps.
                for (axis, n_in, n_out) in [(3, w, w2), (2, h, h2), (1, t, t2)] {
                    if n_in == n_out {
                        continue;
                    }
                    let (i0, i1, l) = taps(n_in, n_out);
                    let (i0, i1, l) = (c.f.ci_vec(&i0), c.f.ci_vec(&i1), c.f.cf_vec(&l));
                    let a = c.f.take(&v, axis, &i0);
                    let b = c.f.take(&v, axis, &i1);
                    let mut shape = vec![1; 4];
                    shape[axis] = n_out;
                    let l = c.f.reshape(&l, &shape);
                    let l = c.f.broadcast(&l, &a.dims, &[0, 1, 2, 3]);
                    let d = c.f.sub(&b, &a);
                    let d = c.f.mul(&d, &l);
                    v = c.f.add(&a, &d);
                }
                vec![c.write(1, Off::Zero, &v)]
            },
        );
    }

    fn pixel_shuffle(
        &self,
        x: &TpuBuf,
        frames: usize,
        ch: usize,
        h: usize,
        w: usize,
        r: usize,
        out: &TpuBuf,
    ) {
        self.run(
            &format!("pixel_shuffle|{frames}|{ch}|{h}|{w}|{r}"),
            &[In::B(x), In::B(out)],
            &[],
            &[],
            &[1],
            |c| {
                let x = c.raw(
                    0,
                    Off::Zero,
                    frames * ch * r * r * h * w,
                    &[frames, ch, r, r, h, w],
                );
                let x = c.f.transpose(&x, &[0, 1, 4, 2, 5, 3]);
                let x = c.f.reshape(&x, &[frames * ch * h * r * w * r]);
                vec![c.write(1, Off::Zero, &x)]
            },
        );
    }

    fn tanh_clamp(&self, x: &TpuBuf, n: usize, s: f32) {
        if n == 0 {
            return;
        }
        self.run(
            &format!("tanh_clamp|{n}"),
            &[In::B(x)],
            &[],
            &[s],
            &[0],
            |c| {
                let x = c.read(0, Off::Zero, n, &[n]);
                let s = c.flt(0);
                let y = c.f.div(&x, &s);
                let y = c.f.un("tanh", &y);
                let y = c.f.mul(&y, &s);
                vec![c.write(0, Off::Zero, &y)]
            },
        );
    }

    fn clamp(&self, x: &TpuBuf, n: usize, lo: f32, hi: f32) {
        if n == 0 {
            return;
        }
        self.run(
            &format!("clamp|{n}"),
            &[In::B(x)],
            &[],
            &[lo, hi],
            &[0],
            |c| {
                let x = c.read(0, Off::Zero, n, &[n]);
                let (lo, hi) = (c.flt(0), c.flt(1));
                let y = c.f.max(&x, &lo);
                let y = c.f.min(&y, &hi);
                vec![c.write(0, Off::Zero, &y)]
            },
        );
    }
}
