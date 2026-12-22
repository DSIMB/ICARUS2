//! Parts of the pairwise alignment on NVIDIA GPUs (feature `gpu`, used when `ICARUS_GPU` is
//! set). The kernels are in `crates/gpu_refine` (`cuda-oxide`); they perform the CPU's
//! operations in the CPU's order, every float operation with an explicit rounding mode, so they
//! produce bit-identical results to the CPU on every supported GPU.
//!
//! - candidate refinement (`align::refine_from`): one warp per candidate;
//! - grid scoring of the seed transforms (`align_in_frame`, step 2): one thread per transform;
//! - (research, `ICARUS_GPU_PARTS`) the chimera's gap-free DPs: one warp per DP.
//!
//! Every visible GPU is used (`CUDA_VISIBLE_DEVICES` chooses them): one whose kernels cannot be
//! loaded is left out, and with none the search runs on the CPU, after a warning. Each GPU has
//! several feeder threads (`ICARUS_GPU_FEEDERS`, by default from the GPU's size,
//! `feeders_wanted`), each with two streams: while one
//! launch runs, the requests that came meanwhile are packed and launched on the other stream. The
//! alignment tasks (`tasks.rs`) of all CPU threads send their requests to the GPU of their target
//! (targets are spread over the GPUs). A launch takes at most the scratch memory one feeder may
//! use (a share of the memory free at the start), so that small GPUs do not run out of memory.
//! `ICARUS_GPU=check`: the CPU answers are kept and compared with the GPU's (counts on stderr).
//!
//! Targets (coordinates f64, the same as f32 x, y, z, the grid's distances) are uploaded once per
//! GPU, in the driver's stream-ordered memory pool (no blocking allocation, and no freeing that
//! waits for the whole GPU), and stay until their `align::Target` is dropped (`release`).
//!
//! Refinement buffers, little-endian, 8-byte aligned sections: candidates (24 u64 each: job, s, e,
//! fit, address of q[s], tr0 r row by row then t as f64 bits, first window kind 0/1/2, lo, hi, offset
//! of its band centres in the i32 section, scratch byte offset, 2 unused), jobs (8 u64: address of
//! the target's f64 coordinates, of its f32 x (then y, then z), n, inv_d02 bits, inv_d02s bits, rounds of
//! the refinement, 2 unused), f64 query segments, i32 centres; answers (16 u64: some, tr r and t bits, raw bits, ta, tb).

use crate::align::FirstWindow;
use crate::dp::SoA;
use crate::geom::{Transform, V3};
use crate::grid::DistGrid;
use cuda_core::simt::memory::{free_async, malloc_async, memcpy_dtoh_async, memcpy_htod_async};
use cuda_core::{
    CudaContext, CudaFunction, CudaStream, DeviceBuffer, DeviceCopy, IntoResult, PinnedHostBuffer,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Precompiled GPU kernels (`gpu_refine.ptx`, built from `crates/gpu_refine` via `scripts/build_kernels.sh`)
/// in a multi-architecture fatbin (sm_75 to sm_120) plus PTX fallback for newer architectures:
/// the driver loads native SASS directly and compiles PTX only on future GPUs. All floating-point
/// instructions carry an explicit IEEE-754 rounding mode without FMA contraction, preserving exact CPU bits.
const FATBIN: &[u8] = include_bytes!("gpu_refine.fatbin");

/// The kernels' module of one GPU, or why it cannot be loaded (no code for this GPU, driver too
/// old for the code). `ICARUS_GPU_PTX`: another build of the kernels (research: profiling,
/// register caps), compiled by the driver.
fn load_module(ctx: &Arc<CudaContext>) -> Result<Arc<cuda_core::CudaModule>, String> {
    match std::env::var("ICARUS_GPU_PTX") {
        Ok(p) => {
            let src =
                std::fs::read_to_string(&p).map_err(|e| format!("ICARUS_GPU_PTX {p}: {e}"))?;
            ctx.load_module_from_ptx_src(&src)
                .map_err(|e| format!("ICARUS_GPU_PTX {p}: {e:?}"))
        }
        Err(_) => ctx
            .load_module_from_image(FATBIN)
            .map_err(|e| format!("the kernels do not load ({e:?})")),
    }
}
const CAND: usize = 24;
const JOB: usize = 8;
const OUT: usize = 16;
const SJOB: usize = 16;
const STR: usize = 4;
const FJOB: usize = 8;

/// Bytes of scratch of a gap-free DP (the kernel's `free_scratch_bytes`): two rows and the moves.
const fn free_scratch_bytes(m: usize, n: usize) -> usize {
    (8 * (n + 1) + (m + 1) * (n + 1) + 7) & !7
}

/// Bytes of the DP moves: the full window ((len + 1) (n + 1)) or the band (len rows of at most
/// max(n, 2 x 20 + 1) columns: the band can be wider than a short target).
const fn trace_bytes(len: usize, n: usize) -> usize {
    let full = (len + 1) * (n + 1);
    // max(n, 41), in a const fn
    let band = len * (41 + n.saturating_sub(41));
    if full > band {
        full
    } else {
        band
    }
}

/// Bytes of scratch of a candidate (the kernel's `scratch_bytes`).
const fn scratch_bytes(len: usize, n: usize) -> usize {
    let b = 384
        + 64 * len
        + 12 * len
        + 4 * len
        + 8 * len
        + 8 * len
        + 8 * len
        + 8 * (n + 1)
        + trace_bytes(len, n);
    (b + 7) & !7
}

/// The bytes of a slice of plain numbers.
fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // (f64, f32, u64, u32, i32 and arrays of them: no padding, any bytes are valid u8)
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

#[inline]
fn align8_usize(n: usize) -> usize {
    (n + 7) & !7
}

#[inline]
fn copy_bytes(dst: &mut [u8], pos: &mut usize, src: &[u8]) {
    dst[*pos..*pos + src.len()].copy_from_slice(src);
    *pos += src.len();
}

#[inline]
fn align8_pos(dst: &mut [u8], pos: &mut usize) {
    while !(*pos).is_multiple_of(8) {
        dst[*pos] = 0;
        *pos += 1;
    }
}

/// Grow a page-locked host staging buffer only when needed (caller ensures no DMA is in flight on it).
fn ensure_pinned<'a, T: DeviceCopy>(
    buf: &'a mut Option<PinnedHostBuffer<T>>,
    ctx: &Arc<CudaContext>,
    need: usize,
) -> &'a mut [T] {
    let want = need.max(1);
    if buf.as_ref().is_none_or(|b| b.len() < want) {
        let cap = want + want / 4;
        *buf = Some(PinnedHostBuffer::<T>::zeroed(ctx, cap).expect("pinned host buffer"));
    }
    buf.as_mut().unwrap().as_mut_slice()
}

/// Layout `(t_at, f_at, g_at, size)` of a target's device buffer.
fn target_layout(td: &TargetData) -> (usize, usize, usize, usize) {
    let t_bytes = std::mem::size_of_val(td.t.as_slice());
    let f_bytes = std::mem::size_of_val(td.x.as_slice())
        + std::mem::size_of_val(td.y.as_slice())
        + std::mem::size_of_val(td.z.as_slice());
    let t_at = 0usize;
    let f_at = align8_usize(t_bytes);
    let g_at = align8_usize(f_at + f_bytes);
    let size = align8_usize(g_at + td.dist.len());
    (t_at, f_at, g_at, size)
}

/// Pack a target's coordinates and distance grid into `dst[..size]`.
fn pack_target(dst: &mut [u8], td: &TargetData) -> (usize, usize, usize, usize) {
    let (t_at, f_at, g_at, size) = target_layout(td);
    let tb = bytes(&td.t);
    dst[t_at..t_at + tb.len()].copy_from_slice(tb);
    let xb = bytes(&td.x);
    let yb = bytes(&td.y);
    let zb = bytes(&td.z);
    let mut p = f_at;
    dst[p..p + xb.len()].copy_from_slice(xb);
    p += xb.len();
    dst[p..p + yb.len()].copy_from_slice(yb);
    p += yb.len();
    dst[p..p + zb.len()].copy_from_slice(zb);
    dst[g_at..g_at + td.dist.len()].copy_from_slice(&td.dist);
    (t_at, f_at, g_at, size)
}

fn tr_words(tr: &Transform) -> [u64; 12] {
    let mut w = [0u64; 12];
    for a in 0..3 {
        for b in 0..3 {
            w[3 * a + b] = tr.r[a][b].to_bits();
        }
        w[9 + a] = tr.t[a].to_bits();
    }
    w
}

/// What the GPU needs of a target, uploaded once (`key`).
pub struct TargetData {
    key: u64,
    t: Vec<V3>,
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    origin: V3,
    inv_h: f64,
    dims: [usize; 3],
    dist: Arc<Vec<u8>>,
}

impl TargetData {
    pub fn new(t: &[V3], soa: &SoA, grid: &DistGrid) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let (origin, inv_h, nx, ny, nz, dist) = grid.raw();
        Self {
            key: NEXT.fetch_add(1, Ordering::Relaxed),
            t: t.to_vec(),
            x: soa.x.clone(),
            y: soa.y.clone(),
            z: soa.z.clone(),
            origin,
            inv_h,
            dims: [nx, ny, nz],
            dist,
        }
    }

    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    pub fn key(&self) -> u64 {
        self.key
    }
}

/// The device copy of a target: its allocation (stream-ordered pool) and the addresses of its parts.
struct Resident {
    ptr: u64,
    size: usize,
    t: u64,
    f: u64,
    grid: u64,
}

/// The targets on one GPU, by key.
#[derive(Default)]
struct Residents {
    map: HashMap<u64, Resident>,
    bytes: usize,
    max_bytes: usize,
}

/// Dedicated upload stream + reusable page-locked staging buffer for batched target pre-uploads.
struct Uploader {
    stream: Arc<CudaStream>,
    host: Option<PinnedHostBuffer<u8>>,
}

/// The addresses (f64 coordinates, f32 x, grid) of the copy of `td` on `dev`, uploaded on
/// `stream` at the first request. The upload runs outside the lock (feeders upload at once); a
/// copy that another feeder made meanwhile wins and this one is freed.
fn resident(dev: &Device, stream: &Arc<CudaStream>, td: &TargetData) -> (u64, u64, u64) {
    if let Some(r) = dev.res.lock().unwrap().map.get(&td.key) {
        return (r.t, r.f, r.grid);
    }
    let (_, _, _, size) = target_layout(td);
    let mut h = vec![0u8; size.max(8)];
    let (t_at, f_at, g_at, size) = pack_target(&mut h, td);
    let cs = stream.cu_stream();
    let ptr = unsafe { malloc_async(cs, size.max(8)) }
        .unwrap_or_else(|e| fatal(dev, &format!("target memory: {e:?}")));
    unsafe { memcpy_htod_async(ptr, h.as_ptr(), size, cs) }
        .unwrap_or_else(|e| fatal(dev, &format!("target upload: {e:?}")));
    // the copy done (`h` is freed here) and visible to the other streams
    stream
        .synchronize()
        .unwrap_or_else(|e| fatal(dev, &format!("target upload: {e:?}")));
    let r = Resident {
        ptr,
        size,
        t: ptr + t_at as u64,
        f: ptr + f_at as u64,
        grid: ptr + g_at as u64,
    };
    let mut res = dev.res.lock().unwrap();
    if let Some(o) = res.map.get(&td.key) {
        let _ = unsafe { free_async(ptr, cs) };
        return (o.t, o.f, o.grid);
    }
    let a = (r.t, r.f, r.grid);
    res.bytes += r.size;
    res.max_bytes = res.max_bytes.max(res.bytes);
    res.map.insert(td.key, r);
    a
}

/// Pre-upload a batch of targets (e.g. all targets of a tile or the block's queries) using a
/// page-locked staging buffer and a single `stream.synchronize()` per 64 MB chunk per GPU, so the
/// feeder threads see 100 % resident cache hits with zero per-target sync stalls.
pub fn preload_targets(targets: impl IntoIterator<Item = Arc<TargetData>>) {
    let devs = devices();
    if devs.is_empty() {
        return;
    }
    let mut by_dev: Vec<Vec<Arc<TargetData>>> = vec![Vec::new(); devs.len()];
    let mut seen = std::collections::HashSet::new();
    for td in targets {
        if seen.insert(td.key) {
            let idx = (td.key % devs.len() as u64) as usize;
            by_dev[idx].push(td);
        }
    }
    const CHUNK_CAP: usize = 64 << 20;
    for (idx, list) in by_dev.into_iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let dev = devs[idx];
        let _ = dev.ctx.bind_to_thread();
        let mut up = dev.upload.lock().unwrap();
        let release = std::mem::take(&mut dev.q.lock().unwrap().release);
        free_released(dev, &up.stream, &release);
        let missing: Vec<Arc<TargetData>> = {
            let res = dev.res.lock().unwrap();
            list.into_iter()
                .filter(|td| !res.map.contains_key(&td.key))
                .collect()
        };
        if missing.is_empty() {
            continue;
        }
        let cs = up.stream.cu_stream();
        let mut pos = 0usize;
        while pos < missing.len() {
            let mut end = pos;
            let mut chunk_bytes = 0usize;
            while end < missing.len() {
                let sz = target_layout(&missing[end]).3.max(8);
                if end > pos && chunk_bytes + sz > CHUNK_CAP {
                    break;
                }
                chunk_bytes += sz;
                end += 1;
            }
            let dst = ensure_pinned(&mut up.host, &dev.ctx, chunk_bytes);
            let mut staged: Vec<(u64, Resident)> = Vec::with_capacity(end - pos);
            let mut off = 0usize;
            for td in &missing[pos..end] {
                let (t_at, f_at, g_at, size) = pack_target(&mut dst[off..], td);
                let alloc = size.max(8);
                let ptr = unsafe { malloc_async(cs, alloc) }
                    .unwrap_or_else(|e| fatal(dev, &format!("target memory: {e:?}")));
                unsafe { memcpy_htod_async(ptr, dst.as_ptr().add(off), size, cs) }
                    .unwrap_or_else(|e| fatal(dev, &format!("target upload: {e:?}")));
                staged.push((
                    td.key,
                    Resident {
                        ptr,
                        size,
                        t: ptr + t_at as u64,
                        f: ptr + f_at as u64,
                        grid: ptr + g_at as u64,
                    },
                ));
                off += alloc;
            }
            up.stream
                .synchronize()
                .unwrap_or_else(|e| fatal(dev, &format!("target preload: {e:?}")));
            let mut res = dev.res.lock().unwrap();
            for (key, r) in staged {
                if res.map.contains_key(&key) {
                    let _ = unsafe { free_async(r.ptr, cs) };
                } else {
                    res.bytes += r.size;
                    res.max_bytes = res.max_bytes.max(res.bytes);
                    res.map.insert(key, r);
                }
            }
            pos = end;
        }
    }
}

/// Free the copies of released targets (no request uses them any more: their pairs have their
/// answers), in the stream order of `stream`.
fn free_released(dev: &Device, stream: &Arc<CudaStream>, keys: &[u64]) {
    if keys.is_empty() {
        return;
    }
    let mut res = dev.res.lock().unwrap();
    for k in keys {
        if let Some(r) = res.map.remove(k) {
            res.bytes -= r.size;
            let _ = unsafe { free_async(r.ptr, stream.cu_stream()) };
        }
    }
}

pub struct CandIn {
    pub s: usize,
    pub e: usize,
    pub tr0: Transform,
    pub fit: bool,
    pub first: FirstWindow,
}

pub type CandOut = Option<(Transform, f64, u32, u32)>;

/// One call of `refine_candidates` (or one unit of a tree level): the query residues s0..=e0 of the
/// candidates, the target, and the candidates.
pub struct Request {
    pub s0: usize,
    pub q: Vec<V3>,
    pub target: Arc<TargetData>,
    pub inv_d02: f64,
    pub inv_d02s: f64,
    /// Rounds of the refinement (`AlignParams::refine_iters`).
    pub iters: usize,
    pub cands: Vec<CandIn>,
}

/// A grid scoring (`align_in_frame`, step 2): the peeled query, the target (its grid), the kernel
/// table, the units (start, end) and the transforms.
pub struct ScoreReq {
    pub q: Vec<V3>,
    pub stride: usize,
    pub target: Arc<TargetData>,
    pub lut: [f32; 256],
    pub units: Vec<(u32, u32)>,
    pub trs: Vec<Transform>,
}

/// A gap-free DP of `chimera_align` (`DpWork::align_free_f`): the chimera's coordinates in f32 (as
/// the CPU converts them), the target, its kernel scale.
pub struct FreeReq {
    pub x: Vec<[f32; 3]>,
    pub target: Arc<TargetData>,
    pub inv: f32,
}

/// What the GPU thread owns per stream: function handles, reusable scratch and pinned DMA buffers.
pub struct Gpu {
    stream: Arc<CudaStream>,
    /// Dedicated stream for `score_grid` so grid scoring runs concurrently with `refine_warp`.
    sstream: Arc<CudaStream>,
    func: CudaFunction,
    sfunc: CudaFunction,
    arena: Option<DeviceBuffer<u8>>,
    scratch: Option<DeviceBuffer<u8>>,
    sarena: Option<DeviceBuffer<u8>>,
    sprefix: Option<DeviceBuffer<u8>>,
    host: Option<PinnedHostBuffer<u8>>,
    out: Option<PinnedHostBuffer<u64>>,
    shost: Option<PinnedHostBuffer<u8>>,
    sout: Option<PinnedHostBuffer<f32>>,
    /// Reusable packing buffers for `launch`/`finish` (zero per-launch heap allocations).
    addr: Vec<(u64, u64)>,
    cw: Vec<u64>,
    cw_sorted: Vec<u64>,
    jw: Vec<u64>,
    d64: Vec<f64>,
    di: Vec<i32>,
    cost: Vec<u64>,
    at: Vec<usize>,
    /// Reusable packing buffers for `launch_score`.
    sgrids: Vec<u64>,
    stw: Vec<u64>,
    sjw: Vec<u64>,
    sd64: Vec<f64>,
    slut: Vec<f32>,
    sunits: Vec<u32>,
    sev: Vec<[u32; 3]>,
    /// The refinement launch in flight: candidates, start time.
    pending: Option<(usize, std::time::Instant)>,
    /// The score launch in flight: transforms, start time.
    score_pending: Option<(usize, std::time::Instant)>,
    /// Its candidates in launch order (index in request order of each warp's candidate).
    order: Vec<u32>,
    pub kernel_s: f64,
    pub copy_s: f64,
    pub pack_s: f64,
    pub launches: u64,
    pub cands: u64,
    pub scored: u64,
    pub score_s: f64,
    /// Profiling (`ICARUS_GPU_PROF`, with a kernel built with the feature `prof`): the counters of
    /// the launch in flight, the phase sums, the candidates' total cycles (log2 buckets), and per
    /// launch the slowest candidate and the sum of all.
    prof_buf: Option<DeviceBuffer<u64>>,
    pub prof: [u64; NPH],
    pub prof_hist: [u64; 64],
    pub prof_max_sum: u64,
    pub prof_launch_cycles: u64,
}

/// Counters per candidate of the profiling build of the kernel: 14 phases, total, rounds, then 8
/// event counts (superpositions, Jacobi fallbacks, Newton steps, pairs superposed, scores, pairs
/// scored, candidate length, target length).
const NPH: usize = 24;
const PHASES: [&str; 14] = [
    "apply (move the segment)",
    "gap-open DP sweep",
    "gap-open DP traceback",
    "band DP bounds (lane 0)",
    "band DP sweep",
    "band DP traceback",
    "band centres (lane 0)",
    "gather the pairs",
    "score sums",
    "IRLS weights",
    "superposition sums A",
    "superposition sums B",
    "Horn eigenvector",
    "decisions, copies, core span",
];

/// `ICARUS_GPU_PROF` is set (the kernel must be a `prof` build, through `ICARUS_GPU_PTX`).
fn prof_on() -> bool {
    static P: OnceLock<bool> = OnceLock::new();
    *P.get_or_init(|| std::env::var_os("ICARUS_GPU_PROF").is_some())
}

/// Order candidates costliest-first within each launch (`ICARUS_GPU_ORDER=0` disables), cached once.
fn order_by_cost() -> bool {
    static O: OnceLock<bool> = OnceLock::new();
    *O.get_or_init(|| std::env::var("ICARUS_GPU_ORDER").as_deref() != Ok("0"))
}

impl Gpu {
    fn new(dev: &Device) -> Self {
        let stream = dev.ctx.new_stream().expect("stream");
        let sstream = dev.ctx.new_stream().expect("score stream");
        Self {
            stream,
            sstream,
            func: dev
                .module
                .load_function("refine_warp")
                .expect("refine_warp"),
            sfunc: dev.module.load_function("score_grid").expect("score_grid"),
            arena: None,
            scratch: None,
            sarena: None,
            sprefix: None,
            host: None,
            out: None,
            shost: None,
            sout: None,
            addr: Vec::new(),
            cw: Vec::new(),
            cw_sorted: Vec::new(),
            jw: Vec::new(),
            d64: Vec::new(),
            di: Vec::new(),
            cost: Vec::new(),
            at: Vec::new(),
            sgrids: Vec::new(),
            stw: Vec::new(),
            sjw: Vec::new(),
            sd64: Vec::new(),
            slut: Vec::new(),
            sunits: Vec::new(),
            sev: Vec::new(),
            pending: None,
            score_pending: None,
            order: Vec::new(),
            kernel_s: 0.0,
            copy_s: 0.0,
            pack_s: 0.0,
            launches: 0,
            cands: 0,
            scored: 0,
            score_s: 0.0,
            prof_buf: None,
            prof: [0; NPH],
            prof_hist: [0; 64],
            prof_max_sum: 0,
            prof_launch_cycles: 0,
        }
    }

    /// Upload, launch a refinement, and enqueue its async D2H copy into pinned host memory
    /// (returns while the GPU runs); `finish` awaits a single stream sync and reads the answers.
    fn launch(&mut self, dev: &Device, reqs: &[&Request]) {
        let nc: usize = reqs.iter().map(|r| r.cands.len()).sum();
        self.pending = None;
        if nc == 0 {
            return;
        }
        let tc = std::time::Instant::now();
        // Fast path: resolve all resident targets under one lock acquisition; upload misses outside.
        self.addr.clear();
        let mut misses = false;
        {
            let res = dev.res.lock().unwrap();
            for r in reqs {
                if let Some(e) = res.map.get(&r.target.key) {
                    self.addr.push((e.t, e.f));
                } else {
                    self.addr.push((0, 0));
                    misses = true;
                }
            }
        }
        if misses {
            for (k, r) in reqs.iter().enumerate() {
                if self.addr[k].0 == 0 {
                    let (t, f, _) = resident(dev, &self.stream, &r.target);
                    self.addr[k] = (t, f);
                }
            }
        }
        let ni: usize = reqs
            .iter()
            .flat_map(|r| &r.cands)
            .map(|c| {
                if let FirstWindow::Band(cs) = &c.first {
                    cs.len()
                } else {
                    0
                }
            })
            .sum();
        let nq: usize = reqs.iter().map(|r| 3 * r.q.len()).sum();
        let off_c = 0usize;
        let off_j = off_c + 8 * CAND * nc;
        let off_64 = off_j + 8 * JOB * reqs.len();
        let off_i = off_64 + 8 * nq;
        let off_o = (off_i + 4 * ni.max(1) + 7) & !7;
        let total = off_o + 8 * OUT * nc;
        if self.arena.as_ref().is_none_or(|b| b.len() < total) {
            self.arena =
                Some(DeviceBuffer::<u8>::zeroed(&self.stream, total + total / 4).expect("arena"));
        }
        let base = self.arena.as_ref().unwrap().cu_deviceptr();
        // candidates, jobs, query segments, centres
        self.cw.clear();
        self.jw.clear();
        self.d64.clear();
        self.di.clear();
        self.cost.clear();
        let mut ps = 0usize;
        for (k, r) in reqs.iter().enumerate() {
            let q_at = base + (off_64 + 8 * self.d64.len()) as u64;
            for v in &r.q {
                self.d64.extend_from_slice(v);
            }
            let n = r.target.len();
            self.jw.extend_from_slice(&[
                self.addr[k].0,
                self.addr[k].1,
                n as u64,
                r.inv_d02.to_bits(),
                r.inv_d02s.to_bits(),
                r.iters as u64,
                0,
                0,
            ]);
            for c in &r.cands {
                let (kind, lo, hi, ci) = match &c.first {
                    FirstWindow::None => (0u64, 0u64, 0u64, 0u64),
                    FirstWindow::Full(lo, hi) => (1, *lo as u64, *hi as u64, 0),
                    FirstWindow::Band(cs) => {
                        let at = self.di.len();
                        self.di.extend_from_slice(cs);
                        (2, 0, 0, at as u64)
                    }
                };
                self.cw.extend_from_slice(&[
                    k as u64,
                    c.s as u64,
                    c.e as u64,
                    c.fit as u64,
                    q_at + 24 * (c.s - r.s0) as u64,
                ]);
                self.cw.extend_from_slice(&tr_words(&c.tr0));
                self.cw
                    .extend_from_slice(&[kind, lo, hi, ci, ps as u64, 0, 0]);
                ps += scratch_bytes(c.e - c.s + 1, n);
                let width = if let FirstWindow::Full(lo, hi) = &c.first {
                    hi - lo
                } else {
                    0
                };
                self.cost
                    .push(((c.e - c.s + 1) * (width.max(41) + 100)) as u64);
            }
        }
        // the costliest candidates first, so that the launch does not wait for one started last
        // (ICARUS_GPU_ORDER=0: request order); each answer goes back to its candidate in finish
        self.order.clear();
        self.order.extend(0..nc as u32);
        let cw_slice: &[u64] = if order_by_cost() {
            let cost = &self.cost;
            self.order
                .sort_by_key(|&k| std::cmp::Reverse(cost[k as usize]));
            self.cw_sorted.clear();
            for &k in &self.order {
                let idx = k as usize;
                self.cw_sorted
                    .extend_from_slice(&self.cw[CAND * idx..CAND * (idx + 1)]);
            }
            &self.cw_sorted
        } else {
            &self.cw
        };
        if self.di.is_empty() {
            self.di.push(0);
        }
        let h = ensure_pinned(&mut self.host, &dev.ctx, off_o);
        let mut hpos = 0usize;
        copy_bytes(h, &mut hpos, bytes(cw_slice));
        copy_bytes(h, &mut hpos, bytes(&self.jw));
        copy_bytes(h, &mut hpos, bytes(&self.d64));
        copy_bytes(h, &mut hpos, bytes(&self.di));
        align8_pos(h, &mut hpos);
        debug_assert_eq!(hpos, off_o);
        let h_ptr = h.as_ptr();
        if self.scratch.as_ref().is_none_or(|b| b.len() < ps) {
            self.scratch =
                Some(DeviceBuffer::<u8>::zeroed(&self.stream, ps + ps / 4).expect("scratch"));
        }
        let scr = self.scratch.as_ref().unwrap().cu_deviceptr();
        let out_ptr = ensure_pinned(&mut self.out, &dev.ctx, OUT * nc).as_mut_ptr();
        self.pack_s += tc.elapsed().as_secs_f64();
        let cs = self.stream.cu_stream();
        unsafe { memcpy_htod_async(base, h_ptr, off_o, cs) }.expect("upload");
        let prof = if prof_on() {
            let need = NPH * nc;
            if self.prof_buf.as_ref().is_none_or(|b| b.len() < need) {
                self.prof_buf = Some(
                    DeviceBuffer::<u64>::zeroed(&self.stream, need).expect("profile counters"),
                );
            } else {
                let ptr = self.prof_buf.as_ref().unwrap().cu_deviceptr();
                unsafe { cuda_core::sys::cuMemsetD8Async(ptr, 0, 8 * need, cs) }
                    .result()
                    .expect("zero profile counters");
            }
            self.prof_buf.as_ref().unwrap().cu_deviceptr()
        } else {
            0
        };
        let tk = std::time::Instant::now();
        // (the f64 and f32 sections of the kernel's arguments are no longer used: addresses)
        let mut args: [u64; 8] = [
            base + off_c as u64,
            base + off_j as u64,
            base,
            base,
            base + off_i as u64,
            base + off_o as u64,
            scr,
            prof,
        ];
        let mut ncand = nc as u32;
        let mut params: [*mut c_void; 9] = [
            &mut args[0] as *mut u64 as *mut c_void,
            &mut args[1] as *mut u64 as *mut c_void,
            &mut args[2] as *mut u64 as *mut c_void,
            &mut args[3] as *mut u64 as *mut c_void,
            &mut args[4] as *mut u64 as *mut c_void,
            &mut args[5] as *mut u64 as *mut c_void,
            &mut args[6] as *mut u64 as *mut c_void,
            &mut args[7] as *mut u64 as *mut c_void,
            &mut ncand as *mut u32 as *mut c_void,
        ];
        let block = 128u32;
        let threads = 32 * nc as u32;
        unsafe {
            cuda_core::launch_kernel(
                self.func.cu_function(),
                (threads.div_ceil(block), 1, 1),
                (block, 1, 1),
                0,
                cs,
                &mut params,
            )
        }
        .expect("launch refine_warp");
        // Enqueue the D2H transfer into pinned host memory right behind the kernel so `finish`
        // performs a single stream synchronisation and overlaps DMA with the other stream.
        unsafe { memcpy_dtoh_async(out_ptr, base + off_o as u64, 8 * OUT * nc, cs) }
            .expect("download");
        self.pending = Some((nc, tk));
        self.copy_s += tc.elapsed().as_secs_f64();
    }

    /// Wait for the launch of `reqs` (kernel + pinned D2H) and read its answers.
    fn finish(&mut self, reqs: &[&Request]) -> Vec<Vec<CandOut>> {
        let Some((nc, tk)) = self.pending.take() else {
            return reqs.iter().map(|_| Vec::new()).collect();
        };
        let tw = std::time::Instant::now();
        self.stream.synchronize().expect("kernel+download");
        self.kernel_s += tk.elapsed().as_secs_f64();
        self.copy_s += tw.elapsed().as_secs_f64();
        self.launches += 1;
        self.cands += nc as u64;
        if prof_on() {
            let mut pc = vec![0u64; NPH * nc];
            unsafe {
                memcpy_dtoh_async(
                    pc.as_mut_ptr(),
                    self.prof_buf.as_ref().unwrap().cu_deviceptr(),
                    8 * NPH * nc,
                    self.stream.cu_stream(),
                )
            }
            .expect("profile download");
            self.stream.synchronize().expect("profile download");
            let mut mx = 0u64;
            for c in pc.chunks(NPH) {
                for (a, &b) in self.prof.iter_mut().zip(c) {
                    *a += b;
                }
                let tot = c[14];
                mx = mx.max(tot);
                self.prof_hist[(64 - tot.leading_zeros()) as usize % 64] += 1;
            }
            self.prof_max_sum += mx;
            self.prof_launch_cycles += pc.chunks(NPH).map(|c| c[14]).sum::<u64>();
        }
        // where each candidate's answer is (it ran at position pos of the launch)
        self.at.resize(nc, 0);
        for (pos, &k) in self.order.iter().enumerate() {
            self.at[k as usize] = pos;
        }
        let out_slice = self.out.as_ref().unwrap().as_slice();
        let mut res = Vec::with_capacity(reqs.len());
        let mut k = 0;
        for r in reqs {
            let mut v = Vec::with_capacity(r.cands.len());
            for _ in &r.cands {
                let pos = self.at[k];
                let o = &out_slice[pos * OUT..(pos + 1) * OUT];
                v.push((o[0] != 0).then(|| {
                    let f = |i: usize| f64::from_bits(o[i]);
                    (
                        Transform {
                            r: [[f(1), f(2), f(3)], [f(4), f(5), f(6)], [f(7), f(8), f(9)]],
                            t: [f(10), f(11), f(12)],
                        },
                        f(13),
                        o[14] as u32,
                        o[15] as u32,
                    )
                }));
                k += 1;
            }
            res.push(v);
        }
        res
    }

    /// Upload and launch grid scorings asynchronously on `self.sstream` (one thread per transform)
    /// and enqueue pinned D2H; call `finish_score` after launching refinement / finishing the other
    /// stream so `score_grid` overlaps concurrently with `refine_warp`.
    fn launch_score(&mut self, dev: &Device, reqs: &[&ScoreReq]) {
        self.score_pending = None;
        let ntr: usize = reqs.iter().map(|r| r.trs.len()).sum();
        if ntr == 0 {
            return;
        }
        let tc = std::time::Instant::now();
        self.sgrids.clear();
        let mut misses = false;
        {
            let res = dev.res.lock().unwrap();
            for r in reqs {
                if let Some(e) = res.map.get(&r.target.key) {
                    self.sgrids.push(e.grid);
                } else {
                    self.sgrids.push(0);
                    misses = true;
                }
            }
        }
        if misses {
            for (k, r) in reqs.iter().enumerate() {
                if self.sgrids[k] == 0 {
                    self.sgrids[k] = resident(dev, &self.sstream, &r.target).2;
                }
            }
        }
        // sections: transforms, jobs, f64 (queries then transforms), luts, units; then the answers
        // and, apart, the prefix sums
        let nd: usize = reqs.iter().map(|r| 3 * r.q.len() + 12 * r.trs.len()).sum();
        let nl = 256 * reqs.len();
        let nu: usize = reqs.iter().map(|r| 6 * r.units.len()).sum::<usize>().max(1);
        let off_t = 0usize;
        let off_j = off_t + 8 * STR * ntr;
        let off_64 = off_j + 8 * SJOB * reqs.len();
        let off_l = off_64 + 8 * nd;
        let off_u = off_l + 4 * nl;
        let off_o = (off_u + 4 * nu + 7) & !7;
        let nout: usize = reqs.iter().map(|r| r.trs.len() * r.units.len()).sum();
        let total = off_o + 4 * nout;
        if self.sarena.as_ref().is_none_or(|b| b.len() < total) {
            self.sarena = Some(
                DeviceBuffer::<u8>::zeroed(&self.sstream, total + total / 4).expect("score arena"),
            );
        }
        let base = self.sarena.as_ref().unwrap().cu_deviceptr();
        self.stw.clear();
        self.sjw.clear();
        self.sd64.clear();
        self.slut.clear();
        self.sunits.clear();
        let (mut at_out, mut at_pre) = (0usize, 0usize);
        for (k, r) in reqs.iter().enumerate() {
            let q_addr = base + (off_64 + 8 * self.sd64.len()) as u64;
            for v in &r.q {
                self.sd64.extend_from_slice(v);
            }
            let l_at = self.slut.len();
            self.slut.extend_from_slice(&r.lut);
            // the units' boundaries as events, by position (start: the sum before `start`; end:
            // the sum before `end + 1`)
            let u_at = self.sunits.len();
            self.sev.clear();
            for (u, &(a, b)) in r.units.iter().enumerate() {
                self.sev.push([a, u as u32, 0]);
                self.sev.push([b + 1, u as u32, 1]);
            }
            self.sev.sort_by_key(|e| e[0]);
            for e in &self.sev {
                self.sunits.extend_from_slice(e);
            }
            let td = &r.target;
            self.sjw.extend_from_slice(&[
                q_addr,
                r.q.len() as u64,
                r.stride as u64,
                self.sgrids[k],
                td.dims[0] as u64,
                td.dims[1] as u64,
                td.dims[2] as u64,
                td.origin[0].to_bits(),
                td.origin[1].to_bits(),
                td.origin[2].to_bits(),
                td.inv_h.to_bits(),
                l_at as u64,
                u_at as u64,
                (2 * r.units.len()) as u64,
                r.units.len() as u64,
                0,
            ]);
            for tr in &r.trs {
                let t_at = self.sd64.len();
                self.sd64.extend_from_slice(&tr.r[0]);
                self.sd64.extend_from_slice(&tr.r[1]);
                self.sd64.extend_from_slice(&tr.r[2]);
                self.sd64.extend_from_slice(&tr.t);
                self.stw
                    .extend_from_slice(&[k as u64, t_at as u64, at_out as u64, at_pre as u64]);
                at_out += r.units.len();
                at_pre += r.q.len() + 1;
            }
        }
        if self.sunits.is_empty() {
            self.sunits.push(0);
        }
        let h = ensure_pinned(&mut self.shost, &dev.ctx, off_o);
        let mut hpos = 0usize;
        copy_bytes(h, &mut hpos, bytes(&self.stw));
        copy_bytes(h, &mut hpos, bytes(&self.sjw));
        copy_bytes(h, &mut hpos, bytes(&self.sd64));
        copy_bytes(h, &mut hpos, bytes(&self.slut));
        copy_bytes(h, &mut hpos, bytes(&self.sunits));
        align8_pos(h, &mut hpos);
        debug_assert_eq!(hpos, off_o);
        let h_ptr = h.as_ptr();
        let _ = at_pre;
        if self.sprefix.is_none() {
            self.sprefix =
                Some(DeviceBuffer::<u8>::zeroed(&self.sstream, 8).expect("score prefix"));
        }
        let pre = self.sprefix.as_ref().unwrap().cu_deviceptr();
        let out_ptr = ensure_pinned(&mut self.sout, &dev.ctx, nout).as_mut_ptr();
        self.pack_s += tc.elapsed().as_secs_f64();
        let cs = self.sstream.cu_stream();
        unsafe { memcpy_htod_async(base, h_ptr, off_o, cs) }.expect("score upload");
        // (the grid argument is no longer used: each job holds its grid's address)
        let mut args: [u64; 8] = [
            base + off_t as u64,
            base + off_j as u64,
            base + off_64 as u64,
            base,
            base + off_l as u64,
            base + off_u as u64,
            pre,
            base + off_o as u64,
        ];
        let mut n = ntr as u32;
        let mut params: [*mut c_void; 9] = [
            &mut args[0] as *mut u64 as *mut c_void,
            &mut args[1] as *mut u64 as *mut c_void,
            &mut args[2] as *mut u64 as *mut c_void,
            &mut args[3] as *mut u64 as *mut c_void,
            &mut args[4] as *mut u64 as *mut c_void,
            &mut args[5] as *mut u64 as *mut c_void,
            &mut args[6] as *mut u64 as *mut c_void,
            &mut args[7] as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        let block = 128u32;
        unsafe {
            cuda_core::launch_kernel(
                self.sfunc.cu_function(),
                (n.div_ceil(block), 1, 1),
                (block, 1, 1),
                0,
                cs,
                &mut params,
            )
        }
        .expect("launch score_grid");
        unsafe { memcpy_dtoh_async(out_ptr, base + off_o as u64, 4 * nout, cs) }
            .expect("score download");
        self.score_pending = Some((ntr, tc));
    }

    /// Wait for the score launch on `self.sstream` and unpack its answers.
    fn finish_score(&mut self, reqs: &[&ScoreReq]) -> Vec<Vec<f32>> {
        let Some((ntr, tc)) = self.score_pending.take() else {
            return reqs.iter().map(|_| Vec::new()).collect();
        };
        self.sstream.synchronize().expect("score");
        self.scored += ntr as u64;
        self.score_s += tc.elapsed().as_secs_f64();
        let out = self.sout.as_ref().unwrap().as_slice();
        let mut res = Vec::with_capacity(reqs.len());
        let mut at = 0;
        for r in reqs {
            let k = r.trs.len() * r.units.len();
            res.push(out[at..at + k].to_vec());
            at += k;
        }
        res
    }
}

/// The gap-free DPs' own stream and buffers (`free_thread`): a launch in flight per stream.
struct FreeGpu {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    arena: Option<DeviceBuffer<u8>>,
    scratch: Option<DeviceBuffer<u8>>,
    host: Option<PinnedHostBuffer<u8>>,
    out: Option<PinnedHostBuffer<u32>>,
    addr: Vec<u64>,
    jw: Vec<u64>,
    xs: Vec<f32>,
    outs: Vec<usize>,
    /// The launch in flight: start time.
    pending: Option<std::time::Instant>,
    frees: u64,
    launches: u64,
    busy_s: f64,
}

impl FreeGpu {
    fn new(dev: &Device) -> Self {
        Self {
            stream: dev.ctx.new_stream().expect("stream"),
            func: dev.module.load_function("free_dp").expect("free_dp"),
            arena: None,
            scratch: None,
            host: None,
            out: None,
            addr: Vec::new(),
            jw: Vec::new(),
            xs: Vec::new(),
            outs: Vec::new(),
            pending: None,
            frees: 0,
            launches: 0,
            busy_s: 0.0,
        }
    }

    /// Upload and launch gap-free DPs, one warp each, and enqueue pinned D2H (returns while they run).
    fn launch(&mut self, dev: &Device, reqs: &[&FreeReq]) {
        let tc = std::time::Instant::now();
        let np = reqs.len();
        // sections: jobs, the chimeras' f32 coordinates; then the answers (count, then pairs)
        let nx: usize = reqs.iter().map(|r| 3 * r.x.len()).sum();
        let off_j = 0usize;
        let off_x = off_j + 8 * FJOB * np;
        let off_o = (off_x + 4 * nx.max(1) + 7) & !7;
        let nout: usize = reqs
            .iter()
            .map(|r| 1 + 2 * r.x.len().min(r.target.len()))
            .sum();
        let total = off_o + 4 * nout;
        if self.arena.as_ref().is_none_or(|b| b.len() < total) {
            self.arena = Some(
                DeviceBuffer::<u8>::zeroed(&self.stream, total + total / 4).expect("free arena"),
            );
        }
        let base = self.arena.as_ref().unwrap().cu_deviceptr();
        self.addr.clear();
        let mut misses = false;
        {
            let res = dev.res.lock().unwrap();
            for q in reqs {
                if let Some(e) = res.map.get(&q.target.key) {
                    self.addr.push(e.f);
                } else {
                    self.addr.push(0);
                    misses = true;
                }
            }
        }
        if misses {
            for (k, q) in reqs.iter().enumerate() {
                if self.addr[k] == 0 {
                    self.addr[k] = resident(dev, &self.stream, &q.target).1;
                }
            }
        }
        self.jw.clear();
        self.xs.clear();
        self.outs.clear();
        let (mut ps, mut at_out) = (0usize, 0usize);
        for (k, r) in reqs.iter().enumerate() {
            let (m, n) = (r.x.len(), r.target.len());
            self.jw.extend_from_slice(&[
                self.xs.len() as u64,
                m as u64,
                self.addr[k],
                n as u64,
                r.inv.to_bits() as u64,
                ps as u64,
                at_out as u64,
                0,
            ]);
            for v in &r.x {
                self.xs.extend_from_slice(v);
            }
            self.outs.push(at_out);
            ps += free_scratch_bytes(m, n);
            at_out += 1 + 2 * m.min(n);
        }
        if self.xs.is_empty() {
            self.xs.push(0.0);
        }
        let h = ensure_pinned(&mut self.host, &dev.ctx, off_o);
        let mut hpos = 0usize;
        copy_bytes(h, &mut hpos, bytes(&self.jw));
        copy_bytes(h, &mut hpos, bytes(&self.xs));
        align8_pos(h, &mut hpos);
        debug_assert_eq!(hpos, off_o);
        let h_ptr = h.as_ptr();
        if self.scratch.as_ref().is_none_or(|b| b.len() < ps.max(8)) {
            self.scratch = Some(
                DeviceBuffer::<u8>::zeroed(&self.stream, ps.max(8) + ps / 4).expect("free scratch"),
            );
        }
        let scr = self.scratch.as_ref().unwrap().cu_deviceptr();
        let out_ptr = ensure_pinned(&mut self.out, &dev.ctx, nout).as_mut_ptr();
        let cs = self.stream.cu_stream();
        unsafe { memcpy_htod_async(base, h_ptr, off_o, cs) }.expect("free upload");
        let mut args: [u64; 4] = [
            base + off_j as u64,
            base + off_x as u64,
            scr,
            base + off_o as u64,
        ];
        let mut n = np as u32;
        let mut params: [*mut c_void; 5] = [
            &mut args[0] as *mut u64 as *mut c_void,
            &mut args[1] as *mut u64 as *mut c_void,
            &mut args[2] as *mut u64 as *mut c_void,
            &mut args[3] as *mut u64 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        let block = 128u32;
        let threads = 32 * n;
        unsafe {
            cuda_core::launch_kernel(
                self.func.cu_function(),
                (threads.div_ceil(block), 1, 1),
                (block, 1, 1),
                0,
                cs,
                &mut params,
            )
        }
        .expect("launch free_dp");
        unsafe { memcpy_dtoh_async(out_ptr, base + off_o as u64, 4 * nout, cs) }
            .expect("free download");
        self.pending = Some(tc);
    }

    /// Wait for the launch in flight (kernel + pinned D2H) and read its pairs.
    fn finish(&mut self) -> Vec<Vec<(u32, u32)>> {
        let Some(tc) = self.pending.take() else {
            return Vec::new();
        };
        self.stream.synchronize().expect("free_dp");
        self.frees += self.outs.len() as u64;
        self.launches += 1;
        self.busy_s += tc.elapsed().as_secs_f64();
        let out = self.out.as_ref().unwrap().as_slice();
        self.outs
            .iter()
            .map(|&at| {
                let c = out[at] as usize;
                (0..c)
                    .map(|k| (out[at + 1 + 2 * k], out[at + 2 + 2 * k]))
                    .collect()
            })
            .collect()
    }
}

/// The value of `ICARUS_GPU` (0 off, 1 on, 2 check), 0 when no GPU can be used.
pub fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| {
        let r = requested();
        if r != 0 && devices().is_empty() {
            0
        } else {
            r
        }
    })
}

/// The GPU is used by `icarus search` only: its pairs run as tasks (`tasks.rs`), so that the
/// requests of thousands of pairs share each launch. The other commands align through the
/// synchronous wrappers, one request at a time per thread, which made `icarus msa` 17 % slower on
/// an A5000 (100 structures, 40 threads; same files): they stay on the CPU.
static ALLOWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Called by `icarus search` before anything else: `ICARUS_GPU` applies to it.
pub fn allow() {
    ALLOWED.store(true, Ordering::SeqCst);
}

/// The value of `ICARUS_GPU` asked for: 0 off, 1 on, 2 check (0 outside `icarus search`).
fn requested() -> u8 {
    if !ALLOWED.load(Ordering::SeqCst) {
        return 0;
    }
    match std::env::var("ICARUS_GPU").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    }
}

/// Where a request's answer goes; the task waiting for it is woken through its waker.
struct Slot<T> {
    m: Mutex<(Option<T>, Option<std::task::Waker>)>,
}

impl<T> Slot<T> {
    fn new() -> Arc<Self> {
        Arc::new(Slot {
            m: Mutex::new((None, None)),
        })
    }

    /// The answer, given by a feeder thread: wakes the waiting task.
    fn give(&self, r: T) {
        let w = {
            let mut g = self.m.lock().unwrap();
            g.0 = Some(r);
            g.1.take()
        };
        if let Some(w) = w {
            w.wake();
        }
    }
}

type Pending<R, T> = Vec<(R, Arc<Slot<T>>)>;

struct Queues {
    refine: Pending<Request, Vec<CandOut>>,
    /// Candidates in `refine`.
    cands: usize,
    score: Pending<ScoreReq, Vec<f32>>,
    release: Vec<u64>,
    /// Feeder threads waiting for work (they are woken only then: a wake is a system call).
    idle: usize,
}

#[derive(Clone, Copy)]
struct Stats {
    launches: u64,
    cands: u64,
    kernel_s: f64,
    copy_s: f64,
    pack_s: f64,
    scored: u64,
    score_s: f64,
    frees: u64,
    free_launches: u64,
    free_s: f64,
    prof: [u64; NPH],
    prof_hist: [u64; 64],
    prof_max_sum: u64,
}

impl Default for Stats {
    fn default() -> Self {
        Stats {
            launches: 0,
            cands: 0,
            kernel_s: 0.0,
            copy_s: 0.0,
            pack_s: 0.0,
            scored: 0,
            score_s: 0.0,
            frees: 0,
            free_launches: 0,
            free_s: 0.0,
            prof: [0; NPH],
            prof_hist: [0; 64],
            prof_max_sum: 0,
        }
    }
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.launches += o.launches;
        self.cands += o.cands;
        self.kernel_s += o.kernel_s;
        self.copy_s += o.copy_s;
        self.pack_s += o.pack_s;
        self.scored += o.scored;
        self.score_s += o.score_s;
        self.frees += o.frees;
        self.free_launches += o.free_launches;
        self.free_s += o.free_s;
        for (x, y) in self.prof.iter_mut().zip(o.prof) {
            *x += y;
        }
        for (x, y) in self.prof_hist.iter_mut().zip(o.prof_hist) {
            *x += y;
        }
        self.prof_max_sum += o.prof_max_sum;
    }

    /// The counters of the two streams of a feeder.
    fn of(g: &[Gpu; 2]) -> Stats {
        let mut s = Stats::default();
        for x in g {
            s.add(&Stats {
                launches: x.launches,
                cands: x.cands,
                kernel_s: x.kernel_s,
                copy_s: x.copy_s,
                pack_s: x.pack_s,
                scored: x.scored,
                score_s: x.score_s,
                prof: x.prof,
                prof_hist: x.prof_hist,
                prof_max_sum: x.prof_max_sum,
                ..Stats::default()
            });
        }
        s
    }
}

/// One GPU: its context and kernels, the requests waiting for it, the targets on it, its counters.
struct Device {
    ordinal: usize,
    name: String,
    cc: (i32, i32),
    ctx: Arc<CudaContext>,
    module: Arc<cuda_core::CudaModule>,
    q: Mutex<Queues>,
    cv: Condvar,
    /// The gap-free DPs' queue and thread (`free_thread`), apart from the refinements'.
    fq: Mutex<Pending<FreeReq, Vec<(u32, u32)>>>,
    fcv: Condvar,
    res: Mutex<Residents>,
    /// Dedicated upload stream and pinned staging buffer for batched target pre-uploads.
    upload: Mutex<Uploader>,
    /// The counters of each feeder thread, then of the gap-free DPs' thread.
    stats: Mutex<Vec<Stats>>,
    /// Scratch bytes one refinement launch may use.
    scratch_cap: usize,
    feeders: usize,
    /// Feeder threads waiting with no launch in flight: the GPU has room (`dp_room`).
    idle_feeders: std::sync::atomic::AtomicUsize,
    /// Refinement launches in flight on this GPU (all feeders).
    launches: std::sync::atomic::AtomicUsize,
    /// Candidates a launch should hold when other launches still run.
    min_batch: usize,
    /// The gap-free DPs' thread waits for work.
    free_idle: std::sync::atomic::AtomicBool,
}

/// How a feeder waits for its launch (`ICARUS_GPU_SYNC`): `block` (the default, also for any other
/// value or none: it sleeps until the GPU is done), `spin` (a waiting thread keeps its core) or
/// `yield` (it spins but gives the core away to any thread ready to run).
fn sync_flag() -> std::ffi::c_uint {
    use cuda_core::sys::*;
    (match std::env::var("ICARUS_GPU_SYNC").as_deref() {
        Ok("spin") => CUctx_flags_enum_CU_CTX_SCHED_SPIN,
        Ok("block") => CUctx_flags_enum_CU_CTX_SCHED_BLOCKING_SYNC,
        Ok("yield") => CUctx_flags_enum_CU_CTX_SCHED_YIELD,
        _ => CUctx_flags_enum_CU_CTX_SCHED_BLOCKING_SYNC,
    }) as std::ffi::c_uint
}

/// A GPU failed during the search (memory, driver): the process stops rather than leave the
/// pairs waiting for answers; the same command resumes from the last checkpoint.
fn fatal(dev: &Device, what: &str) -> ! {
    eprintln!(
        "icarus: GPU {} ({}) failed: {what}; stopping (run the same command again to resume, without ICARUS_GPU to stay on the CPU)",
        dev.ordinal, dev.name
    );
    std::process::exit(70)
}

/// How long a feeder waits for a launch's worth of requests while other launches run.
const LINGER: std::time::Duration = std::time::Duration::from_micros(300);

/// Feeder threads of a GPU of `sms` multiprocessors: `ICARUS_GPU_FEEDERS`, else one per 10
/// multiprocessors, 4 to 8 (A5000 64: 6, A6000 84: 8, A100 108: 8, H100 132: 8, RTX 5090 170: 8).
/// With pinned DMA, batched target pre-uploads and asynchronous `score_grid` overlap, additional
/// concurrent streams keep the SMs busy across long-tail refinement warps.
fn feeders_wanted(sms: usize) -> usize {
    std::env::var("ICARUS_GPU_FEEDERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n >= 1)
        .unwrap_or((sms / 10).clamp(4, 8))
}

/// The GPUs in use (see the module's header), opened at the first call; empty when `ICARUS_GPU`
/// is not set or none can be used.
fn devices() -> &'static [&'static Device] {
    static D: OnceLock<Vec<&'static Device>> = OnceLock::new();
    D.get_or_init(|| {
        if requested() == 0 {
            return Vec::new();
        }
        match open_devices() {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => {
                eprintln!("icarus: ICARUS_GPU is set, but no GPU here can run the kernels: the search runs on the CPU");
                Vec::new()
            }
            Err(e) => {
                eprintln!("icarus: ICARUS_GPU is set, but {e}: the search runs on the CPU");
                Vec::new()
            }
        }
    })
}

fn open_devices() -> Result<Vec<&'static Device>, String> {
    let n = cuda_core::Device::device_count()
        .map_err(|e| format!("no CUDA driver or GPU was found ({e:?})"))?;
    let mut out: Vec<&'static Device> = Vec::new();
    for i in 0..n.max(0) as usize {
        // how a thread waits for the GPU (`sync_flag`), set before the primary context is created
        if let Ok(dev) = cuda_core::Device::raw_device(i) {
            let _ =
                unsafe { cuda_core::sys::cuDevicePrimaryCtxSetFlags_v2(dev, sync_flag()) }.result();
        }
        let ctx = match CudaContext::new(i) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("icarus: GPU {i} cannot be opened ({e:?}); not used");
                continue;
            }
        };
        let name = ctx.device_name().unwrap_or_else(|_| "?".into());
        let cc = ctx.compute_capability().unwrap_or((0, 0));
        let module = match load_module(&ctx) {
            Ok(m) => m,
            Err(e) => {
                eprintln!(
                    "icarus: GPU {i} ({name}, compute capability {}.{}): {e}; not used",
                    cc.0, cc.1
                );
                continue;
            }
        };
        // freed target memory stays in the pool (by default the driver gives it back at every
        // synchronisation)
        unsafe {
            let mut pool = std::mem::MaybeUninit::uninit();
            if cuda_core::sys::cuDeviceGetDefaultMemPool(pool.as_mut_ptr(), ctx.cu_device())
                .result()
                .is_ok()
            {
                let threshold: u64 = u64::MAX;
                let _ = cuda_core::sys::cuMemPoolSetAttribute(
                    pool.assume_init(),
                    cuda_core::sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                    &threshold as *const u64 as *mut c_void,
                )
                .result();
            }
        }
        let (free, total) = {
            let _ = ctx.bind_to_thread();
            let (mut f, mut t) = (0usize, 0usize);
            let _ = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut f, &mut t) }.result();
            (f, t)
        };
        // a launch fills the GPU when it holds about 8 warps (candidates) per multiprocessor
        let sms = {
            let mut v: std::ffi::c_int = 0;
            let _ = unsafe {
                cuda_core::sys::cuDeviceGetAttribute(
                    &mut v,
                    cuda_core::sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    ctx.cu_device(),
                )
            }
            .result();
            v.max(1) as usize
        };
        let feeders = feeders_wanted(sms);
        // half of the free memory for the launches' scratch, the rest for targets and arenas
        let scratch_cap = (free / 2 / (2 * feeders)).max(64 << 20);
        let min_batch = std::env::var("ICARUS_GPU_MIN_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8 * sms);
        let upload_stream = ctx.new_stream().expect("upload stream");
        let dev: &'static Device = Box::leak(Box::new(Device {
            ordinal: i,
            name: name.clone(),
            cc,
            ctx,
            module,
            q: Mutex::new(Queues {
                refine: Vec::new(),
                cands: 0,
                score: Vec::new(),
                release: Vec::new(),
                idle: 0,
            }),
            cv: Condvar::new(),
            fq: Mutex::new(Vec::new()),
            fcv: Condvar::new(),
            res: Mutex::new(Residents::default()),
            upload: Mutex::new(Uploader {
                stream: upload_stream,
                host: None,
            }),
            stats: Mutex::new(vec![Stats::default(); feeders + 1]),
            scratch_cap,
            feeders,
            idle_feeders: std::sync::atomic::AtomicUsize::new(0),
            launches: std::sync::atomic::AtomicUsize::new(0),
            min_batch,
            free_idle: std::sync::atomic::AtomicBool::new(false),
        }));
        for f in 0..feeders {
            std::thread::Builder::new()
                .name(format!("icarus-gpu{i}-{f}"))
                .spawn(move || guarded(dev, || feeder(dev, f)))
                .map_err(|e| format!("cannot start a GPU thread ({e})"))?;
        }
        std::thread::Builder::new()
            .name(format!("icarus-gpu{i}-dp"))
            .spawn(move || guarded(dev, || free_thread(dev)))
            .map_err(|e| format!("cannot start a GPU thread ({e})"))?;
        eprintln!(
            "icarus: GPU {i}: {name}, compute capability {}.{}, {sms} multiprocessors, {:.0} GB ({:.0} GB free), {feeders} feeder threads",
            cc.0,
            cc.1,
            total as f64 / 1e9,
            free as f64 / 1e9
        );
        out.push(dev);
    }
    Ok(out)
}

/// A feeder thread's work; a panic (a CUDA call that failed) stops the process (`fatal`).
fn guarded(dev: &'static Device, f: impl FnOnce()) {
    if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        let what = e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "a GPU thread stopped".into());
        fatal(dev, &what);
    }
}

/// The GPU of a target (targets are spread over the GPUs; a pair's requests all go to the GPU
/// of its target).
fn device_of(key: u64) -> &'static Device {
    let d = devices();
    d[(key % d.len() as u64) as usize]
}

/// The gap-free DPs (`chimera_align`) of one GPU: two launches in flight on two streams of their
/// own, so that neither waits for the other.
fn free_thread(dev: &'static Device) {
    let _ = dev.ctx.bind_to_thread();
    let mut fg = [FreeGpu::new(dev), FreeGpu::new(dev)];
    let mut inflight: [Pending<FreeReq, Vec<(u32, u32)>>; 2] = [Vec::new(), Vec::new()];
    let mut cur = 0usize;
    loop {
        let batch = {
            let mut q = dev.fq.lock().unwrap();
            while q.is_empty() && inflight[1 - cur].is_empty() {
                dev.free_idle.store(true, Ordering::SeqCst);
                q = dev.fcv.wait(q).unwrap();
            }
            dev.free_idle.store(false, Ordering::SeqCst);
            std::mem::take(&mut *q)
        };
        if !batch.is_empty() {
            let reqs: Vec<&FreeReq> = batch.iter().map(|b| &b.0).collect();
            fg[cur].launch(dev, &reqs);
            drop(reqs);
            inflight[cur] = batch;
        }
        let other = 1 - cur;
        if !inflight[other].is_empty() {
            let done = std::mem::take(&mut inflight[other]);
            let out = fg[other].finish();
            for ((_, slot), r) in done.iter().zip(out) {
                slot.give(r);
            }
        }
        // When refinement feeders are idle (e.g. `ICARUS_GPU_PARTS=dp`), drain released targets here so VRAM does not leak.
        if !refine_on() {
            let release = std::mem::take(&mut dev.q.lock().unwrap().release);
            free_released(dev, &fg[cur].stream, &release);
        }
        cur = other;
        let mut st = dev.stats.lock().unwrap();
        st[dev.feeders] = Stats {
            frees: fg[0].frees + fg[1].frees,
            free_launches: fg[0].launches + fg[1].launches,
            free_s: fg[0].busy_s + fg[1].busy_s,
            ..Stats::default()
        };
    }
}

/// A feeder thread of one GPU, with two streams: while one launch runs, the requests that came
/// meanwhile (those that fit in its scratch memory) are packed and launched on the other stream,
/// then the first one's answers are given out. The grid scorings that came meanwhile run first,
/// in one launch; released targets are freed.
fn feeder(dev: &'static Device, f: usize) {
    let _ = dev.ctx.bind_to_thread();
    let mut gpus = [Gpu::new(dev), Gpu::new(dev)];
    let mut inflight: [Pending<Request, Vec<CandOut>>; 2] = [Vec::new(), Vec::new()];
    let mut cur = 0usize;
    loop {
        let (batch, scores, release) = {
            let mut q = dev.q.lock().unwrap();
            let idle = q.refine.is_empty()
                && q.score.is_empty()
                && q.release.is_empty()
                && inflight[1 - cur].is_empty();
            if idle {
                dev.idle_feeders.fetch_add(1, Ordering::Relaxed);
                q.idle += 1;
                while q.refine.is_empty()
                    && q.score.is_empty()
                    && q.release.is_empty()
                    && inflight[1 - cur].is_empty()
                {
                    q = dev.cv.wait(q).unwrap();
                }
                q.idle -= 1;
                dev.idle_feeders.fetch_sub(1, Ordering::Relaxed);
            }
            // a launch too small to fill the GPU waits for more requests while other launches
            // run (a feeder with its own launch in flight first gives out that one's answers)
            if q.cands < dev.min_batch
                && q.score.is_empty()
                && inflight[1 - cur].is_empty()
                && dev.launches.load(Ordering::Relaxed) > 0
            {
                let until = std::time::Instant::now() + LINGER;
                while q.cands < dev.min_batch && q.score.is_empty() {
                    let now = std::time::Instant::now();
                    if now >= until || dev.launches.load(Ordering::Relaxed) == 0 {
                        break;
                    }
                    q = dev.cv.wait_timeout(q, until - now).unwrap().0;
                }
            }
            let small = q.cands < dev.min_batch && !inflight[1 - cur].is_empty();
            // the refinements whose scratch fits in one launch (at least one request), none
            // while this feeder's other launch runs and the batch is small
            let (mut take, mut need) = (0usize, 0usize);
            for (r, _) in q.refine.iter().take(if small { 0 } else { usize::MAX }) {
                let b: usize = r
                    .cands
                    .iter()
                    .map(|c| scratch_bytes(c.e - c.s + 1, r.target.len()))
                    .sum();
                if take > 0 && need + b > dev.scratch_cap {
                    break;
                }
                need += b;
                take += 1;
            }
            let batch: Pending<Request, Vec<CandOut>> = q.refine.drain(..take).collect();
            q.cands -= batch.iter().map(|(r, _)| r.cands.len()).sum::<usize>();
            if q.cands >= dev.min_batch && q.idle > 0 {
                // more than one launch holds: an idle feeder takes the rest
                dev.cv.notify_one();
            }
            (
                batch,
                std::mem::take(&mut q.score),
                std::mem::take(&mut q.release),
            )
        };
        let has_scores = !scores.is_empty();
        let score_reqs: Vec<&ScoreReq> = scores.iter().map(|b| &b.0).collect();
        if has_scores {
            gpus[cur].launch_score(dev, &score_reqs);
        }
        if !batch.is_empty() {
            let reqs: Vec<&Request> = batch.iter().map(|b| &b.0).collect();
            dev.launches.fetch_add(1, Ordering::Relaxed);
            gpus[cur].launch(dev, &reqs);
            drop(reqs);
            inflight[cur] = batch;
        }
        // the other launch: wait, give out (overlaps with both `score_grid` and `refine_warp` above)
        let other = 1 - cur;
        if !inflight[other].is_empty() {
            let done = std::mem::take(&mut inflight[other]);
            let reqs: Vec<&Request> = done.iter().map(|b| &b.0).collect();
            let out = gpus[other].finish(&reqs);
            dev.launches.fetch_sub(1, Ordering::Relaxed);
            let n: usize = reqs.iter().map(|r| r.cands.len()).sum();
            BACKLOG.fetch_sub(n as u64, Ordering::Relaxed);
            drop(reqs);
            for ((_, slot), r) in done.iter().zip(out) {
                slot.give(r);
            }
        }
        if has_scores {
            let out = gpus[cur].finish_score(&score_reqs);
            drop(score_reqs);
            for ((_, slot), r) in scores.iter().zip(out) {
                slot.give(r);
            }
        }
        // released targets: no request uses them (their pairs have their answers)
        free_released(dev, &gpus[cur].stream, &release);
        cur = other;
        dev.stats.lock().unwrap()[f] = Stats::of(&gpus);
    }
}

/// The target `key` is no longer used: its GPU copy is freed (no wake: done at the next round).
pub fn release(key: u64) {
    if !devices().is_empty() {
        device_of(key).q.lock().unwrap().release.push(key);
    }
}

/// The candidates of several requests refined on the GPU (sent together, so mostly in one launch);
/// a future: the task waits without holding its thread, which runs other pairs meanwhile.
pub fn refine_many(reqs: Vec<Request>) -> GpuWait<Vec<CandOut>> {
    let n: usize = reqs.iter().map(|r| r.cands.len()).sum();
    BACKLOG.fetch_add(n as u64, Ordering::Relaxed);
    let slots: Vec<Arc<Slot<Vec<CandOut>>>> = reqs.iter().map(|_| Slot::new()).collect();
    let mut woken: Vec<&'static Device> = Vec::new();
    for (r, sl) in reqs.into_iter().zip(&slots) {
        let dev = device_of(r.target.key);
        let mut q = dev.q.lock().unwrap();
        q.cands += r.cands.len();
        q.refine.push((r, sl.clone()));
        // a feeder is woken only when one waits for work, or a launch's worth is waiting
        if (q.idle > 0 || q.cands >= dev.min_batch) && !woken.iter().any(|d| std::ptr::eq(*d, dev))
        {
            woken.push(dev);
        }
    }
    for d in woken {
        d.cv.notify_one();
    }
    GpuWait { slots }
}

/// The pairs of gap-free DPs (`chimera_align`) on the GPU, all in the same launch when they come
/// together.
pub fn free_dp(reqs: Vec<FreeReq>) -> GpuWait<Vec<(u32, u32)>> {
    let slots: Vec<Arc<Slot<Vec<(u32, u32)>>>> = reqs.iter().map(|_| Slot::new()).collect();
    let mut woken: Vec<&'static Device> = Vec::new();
    for (r, sl) in reqs.into_iter().zip(&slots) {
        let dev = device_of(r.target.key);
        dev.fq.lock().unwrap().push((r, sl.clone()));
        if dev.free_idle.load(Ordering::SeqCst) && !woken.iter().any(|d| std::ptr::eq(*d, dev)) {
            woken.push(dev);
        }
    }
    for d in woken {
        d.fcv.notify_one();
    }
    GpuWait { slots }
}

/// The unit scores of every transform of `req` (transform by transform, `units` each), on the GPU.
pub fn score(req: ScoreReq) -> GpuWait<Vec<f32>> {
    let dev = device_of(req.target.key);
    let slot = Slot::new();
    let wake = {
        let mut q = dev.q.lock().unwrap();
        q.score.push((req, slot.clone()));
        q.idle > 0
    };
    if wake {
        dev.cv.notify_one();
    }
    GpuWait { slots: vec![slot] }
}

pub struct GpuWait<T> {
    slots: Vec<Arc<Slot<T>>>,
}

impl<T> std::future::Future for GpuWait<T> {
    type Output = Vec<T>;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        // the waker goes with the check, under the slot's lock: no answer is missed
        for sl in &self.slots {
            let mut g = sl.m.lock().unwrap();
            if g.0.is_none() {
                g.1 = Some(cx.waker().clone());
                return std::task::Poll::Pending;
            }
        }
        std::task::Poll::Ready(
            self.slots
                .iter()
                .map(|sl| sl.m.lock().unwrap().0.take().unwrap())
                .collect(),
        )
    }
}

pub static CHECKED: AtomicU64 = AtomicU64::new(0);
/// Candidates sent to the GPU and not answered yet.
pub static BACKLOG: AtomicU64 = AtomicU64::new(0);
/// Candidates refined on the CPU because the GPU had enough waiting (`busy`).
pub static ON_CPU: AtomicU64 = AtomicU64::new(0);

/// Which parts go to the GPU (`ICARUS_GPU_PARTS`): `refine` (default: candidate refinement and
/// grid scoring; the chimera DPs on the CPU); `all` (also every chimera DP, stage C: exact, but the
/// GPU saturates on one A5000 beside 40 CPU threads); `auto` (also the chimera DPs
/// of a pair whose GPU has room at that moment: an idle feeder thread, `dp_room`); `dp` (research:
/// the chimera DPs only).
fn parts() -> u8 {
    static P: OnceLock<u8> = OnceLock::new();
    *P.get_or_init(|| match std::env::var("ICARUS_GPU_PARTS").as_deref() {
        Ok("all") => 0,
        Ok("dp") => 2,
        Ok("auto") => 3,
        _ => 1,
    })
}

/// The chimera DPs of a pair whose target is `key` go to its GPU: always with `all` and `dp`; with
/// `auto` when that GPU has a feeder thread with nothing to do (its refinements leave room).
pub fn dp_room(key: u64) -> bool {
    match parts() {
        0 | 2 => true,
        3 => device_of(key).idle_feeders.load(Ordering::Relaxed) > 0,
        _ => false,
    }
}

/// Candidate refinement and grid scoring on the GPU.
pub fn refine_on() -> bool {
    mode() != 0 && parts() != 2
}

/// The chimera DPs may go to the GPU (`dp_room` decides pair by pair).
pub fn dp_on() -> bool {
    mode() != 0 && parts() != 1
}

/// Research: the largest chimera DP (rows x columns) sent to the GPU (`ICARUS_GPU_DP_MAX`, default
/// all); larger ones stay on the CPU, done while the GPU does the others.
pub fn dp_max_cells() -> usize {
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("ICARUS_GPU_DP_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX)
    })
}

/// Chimera DPs done on the CPU because of their size (`dp_max_cells`).
pub static DP_ON_CPU: AtomicU64 = AtomicU64::new(0);

/// The GPU has more candidates waiting than `ICARUS_GPU_BACKLOG` (default: no limit): a pair then
/// refines its own on the CPU (the same bits), so that CPU and GPU finish together.
pub fn busy() -> bool {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    let lim = *LIMIT.get_or_init(|| {
        std::env::var("ICARUS_GPU_BACKLOG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(u64::MAX)
    });
    BACKLOG.load(Ordering::Relaxed) > lim
}
pub static DIFFER: AtomicU64 = AtomicU64::new(0);
pub static SCORES_CHECKED: AtomicU64 = AtomicU64::new(0);
pub static SCORES_DIFFER: AtomicU64 = AtomicU64::new(0);
pub static FREE_CHECKED: AtomicU64 = AtomicU64::new(0);
pub static FREE_DIFFER: AtomicU64 = AtomicU64::new(0);

/// Same bits (transform, score, span) or both none.
pub fn same(a: &CandOut, b: &CandOut) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            tr_words(&x.0) == tr_words(&y.0)
                && x.1.to_bits() == y.1.to_bits()
                && x.2 == y.2
                && x.3 == y.3
        }
        _ => false,
    }
}

/// Counts on stderr (end of a search).
pub fn report() {
    if mode() == 0 {
        return;
    }
    let mut s = Stats::default();
    let mut resident_max = 0usize;
    for d in devices() {
        let mut ds = Stats::default();
        for x in d.stats.lock().unwrap().iter() {
            ds.add(x);
        }
        let rm = d.res.lock().unwrap().max_bytes;
        resident_max = resident_max.max(rm);
        if devices().len() > 1 {
            eprintln!(
                "gpu {} ({}, {}.{}): {} candidates in {} launches, {} transforms scored, {} DPs without gap cost",
                d.ordinal, d.name, d.cc.0, d.cc.1, ds.cands, ds.launches, ds.scored, ds.frees
            );
        }
        s.add(&ds);
    }
    eprintln!(
        "gpu: {} candidates in {} launches ({:.0} per launch); kernel {:.2} s, with transfers {:.2} s; {} transforms scored in {:.2} s; packing {:.2} s (summed over {} feeder threads); targets on a GPU at most {:.0} MB",
        s.cands,
        s.launches,
        s.cands as f64 / s.launches.max(1) as f64,
        s.kernel_s,
        s.copy_s,
        s.scored,
        s.score_s,
        s.pack_s,
        devices().iter().map(|d| d.feeders).sum::<usize>(),
        resident_max as f64 / 1e6
    );
    if prof_on() && s.cands > 0 {
        let tot = s.prof[14].max(1) as f64;
        let nc = s.cands as f64;
        eprintln!(
            "gpu profile: {:.0} cycles per candidate (lane 0's clock), {:.2} rounds per candidate; the slowest candidate of each launch: {:.0} cycles on average",
            tot / nc,
            s.prof[15] as f64 / nc,
            s.prof_max_sum as f64 / s.launches.max(1) as f64
        );
        for (k, name) in PHASES.iter().enumerate() {
            eprintln!(
                "gpu profile:   {:>5.1}%  {:>9.0} cycles/candidate  {name}",
                100.0 * s.prof[k] as f64 / tot,
                s.prof[k] as f64 / nc
            );
        }
        let mut acc = 0u64;
        let mut qs = Vec::new();
        for (b, &c) in s.prof_hist.iter().enumerate() {
            acc += c;
            for (q, name) in [(0.5, "p50"), (0.9, "p90"), (0.99, "p99"), (1.0, "max")] {
                if (acc as f64) >= q * nc && !qs.iter().any(|(n, _): &(&str, u64)| *n == name) {
                    qs.push((name, 1u64 << b));
                }
            }
        }
        eprintln!("gpu profile: total cycles per candidate below (log2 buckets): {qs:?}");
        let p = |k: usize| s.prof[k] as f64;
        eprintln!(
            "gpu profile: per candidate {:.2} superpositions ({:.1} pairs each), {:.2} scores ({:.1} pairs each); per Horn {:.2} Newton steps, Jacobi fallback {:.4}; mean length {:.1}, target {:.1}",
            p(16) / nc,
            p(19) / p(16).max(1.0),
            p(20) / nc,
            p(21) / p(20).max(1.0),
            p(18) / p(16).max(1.0),
            p(17) / p(16).max(1.0),
            p(22) / nc,
            p(23) / nc
        );
    }
    eprintln!(
        "gpu: {} DPs without gap cost (chimera) in {} launches, launch to answer {:.2} s (two streams)",
        s.frees, s.free_launches, s.free_s
    );
    eprintln!(
        "gpu: candidates refined on the CPU while the GPU was busy {}; chimera DPs on the CPU by size {}",
        ON_CPU.load(Ordering::Relaxed),
        DP_ON_CPU.load(Ordering::Relaxed)
    );
    eprintln!(
        "gpu: candidates checked {}, differing {}; unit scores checked {}, differing {}; DPs without gap cost checked {}, differing {}",
        CHECKED.load(Ordering::Relaxed),
        DIFFER.load(Ordering::Relaxed),
        SCORES_CHECKED.load(Ordering::Relaxed),
        SCORES_DIFFER.load(Ordering::Relaxed),
        FREE_CHECKED.load(Ordering::Relaxed),
        FREE_DIFFER.load(Ordering::Relaxed)
    );
}
