// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Apple Silicon Metal backend of the timing task (feature `metal`):
//! - [`Precision::F32`]: native single-precision MSL kernels matching the `CD-5` accuracy envelope;
//! - [`Precision::F64`]: error-free double-float (`Df64`, ~48-bit mantissa) MSL kernels compiled
//!   with `fastMathEnabled = NO` so Knuth `TwoSum`/`TwoProd` arithmetic is preserved verbatim.
//!
//! All levels of a propagation pass are encoded into a single `MTLCommandBuffer` with buffer
//! barriers over zero-copy `MTLResourceStorageModeShared` UMA buffers.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use rusteda_core::job::Ctx;

use super::abi::{InArc, NONE, StartRows, TagMapRec, TimingProblem};
use super::cpu::diff_starts;
use super::state::{NO_PRED, TimingValues, canon};
use super::validate::{check_load, validate_starts};
use super::{PropagationStats, Readback, Request, Scope, TimingPropagationBackend, TimingSession};
use crate::metal::{MetalBuffer, MetalDevice, MetalPipeline, device};
use crate::{BackendKind, ComputeError, Precision};

const SRC_F32: &str = include_str!("kernels/timing.metal");
const SRC_DF64: &str = concat!(
    "#define REAL_DF64 1\n",
    include_str!("kernels/timing.metal")
);
const BLOCK: usize = 128;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct Df64 {
    hi: f32,
    lo: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LevelParams {
    has_wires: u32,
    has_arc_values: u32,
    base: u32,
    count: u32,
    ntags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

trait Real: Pod + Zeroable + Copy + Send + Sync + Default + 'static {
    const SRC: &'static str;
    const FAST_MATH: bool;
    const PREC: Precision;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Real for f32 {
    const SRC: &'static str = SRC_F32;
    const FAST_MATH: bool = true;
    const PREC: Precision = Precision::F32;
    #[inline]
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Real for Df64 {
    const SRC: &'static str = SRC_DF64;
    const FAST_MATH: bool = false;
    const PREC: Precision = Precision::F64;
    #[inline]
    fn from_f64(x: f64) -> Self {
        let hi = x as f32;
        let lo = if x.is_finite() {
            (x - f64::from(hi)) as f32
        } else {
            0.0
        };
        Df64 { hi, lo }
    }
    #[inline]
    fn to_f64(self) -> f64 {
        if self.hi.is_finite() {
            f64::from(self.hi) + f64::from(self.lo)
        } else {
            f64::from(self.hi)
        }
    }
}

/// The Apple Silicon Metal timing backend for one precision.
#[derive(Debug)]
pub struct MetalBackend {
    precision: Precision,
}

pub(super) static METAL_F64: MetalBackend = MetalBackend {
    precision: Precision::F64,
};
pub(super) static METAL_F32: MetalBackend = MetalBackend {
    precision: Precision::F32,
};

pub(super) fn backend(precision: Precision) -> &'static dyn TimingPropagationBackend {
    match precision {
        Precision::F64 => &METAL_F64,
        Precision::F32 => &METAL_F32,
    }
}

/// Compiles the Metal timing pipelines for `precision` on the default device.
pub(super) fn compile(precision: Precision) -> Result<(), ComputeError> {
    let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
    let (src, fast_math) = match precision {
        Precision::F64 => (Df64::SRC, Df64::FAST_MATH),
        Precision::F32 => (f32::SRC, f32::FAST_MATH),
    };
    for name in ["propagate_level", "propagate_cone"] {
        let res = if fast_math {
            dev.pipeline(src, name)
        } else {
            dev.pipeline_precise(src, name)
        };
        res.map_err(|e| ComputeError::Compile(e.0))?;
    }
    Ok(())
}

impl TimingPropagationBackend for MetalBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn precision(&self) -> Precision {
        self.precision
    }

    fn open<'p>(
        &self,
        problem: &TimingProblem<'p>,
    ) -> Result<Box<dyn TimingSession + 'p>, ComputeError> {
        problem.validate()?;
        let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
        match self.precision {
            Precision::F64 => Ok(Box::new(MetalSession::<Df64>::open(problem, dev)?)),
            Precision::F32 => Ok(Box::new(MetalSession::<f32>::open(problem, dev)?)),
        }
    }
}

fn conv<R: Real>(x: &[f64]) -> Vec<R> {
    if x.len() >= 4096 {
        x.par_iter().map(|&v| R::from_f64(v)).collect()
    } else {
        x.iter().map(|&v| R::from_f64(v)).collect()
    }
}

fn start_index(n: usize, starts: &StartRows) -> Vec<u32> {
    let mut out = vec![NONE; n];
    for (k, &v) in starts.node.iter().enumerate() {
        out[v as usize] = k as u32;
    }
    out
}

fn pack_maps<R: Real>(maps: &[TagMapRec]) -> (Vec<u32>, Vec<R>) {
    let mut tags = Vec::with_capacity(maps.len() * 2);
    let mut vals = Vec::with_capacity(maps.len() * 9);
    for r in maps {
        tags.push(r.src_tag);
        tags.push(r.dst_tag);
        vals.push(R::from_f64(r.shift));
        vals.push(R::from_f64(r.open[0]));
        vals.push(R::from_f64(r.open[1]));
        vals.push(R::from_f64(r.close[0]));
        vals.push(R::from_f64(r.close[1]));
        vals.push(R::from_f64(r.close_slew[0]));
        vals.push(R::from_f64(r.close_slew[1]));
        vals.push(R::from_f64(r.limit[0]));
        vals.push(R::from_f64(r.limit[1]));
    }
    (tags, vals)
}

fn upload<T: Pod + Zeroable>(
    dev: &MetalDevice,
    data: &[T],
) -> Result<MetalBuffer<T>, ComputeError> {
    if data.is_empty() {
        dev.alloc_zeros::<T>(1).map_err(ComputeError::from)
    } else {
        dev.from_slice(data).map_err(ComputeError::from)
    }
}

enum Replaced {
    All,
    FromNode(usize),
    Cone,
}

struct ConeBuffers<R: Real> {
    out_ptr: MetalBuffer<u32>,
    out_dst: MetalBuffer<u32>,
    dirty: MetalBuffer<u8>,
    changed_flags: MetalBuffer<u8>,
    stats: MetalBuffer<u32>,
    scratch_arr: MetalBuffer<R>,
    scratch_pred: MetalBuffer<u32>,
    level_of: Vec<u32>,
}

struct MetalSession<'p, R: Real> {
    problem: TimingProblem<'p>,
    dev: &'static MetalDevice,
    fn_level: MetalPipeline,
    fn_cone: MetalPipeline,
    in_arcs_h: Vec<InArc>,
    load_h: Vec<[f64; 4]>,
    starts_h: StartRows,
    start_row_h: Vec<u32>,
    d_in_ptr: MetalBuffer<u32>,
    d_in_arcs: MetalBuffer<u32>,
    d_map_ptr: MetalBuffer<u32>,
    d_map_tags: MetalBuffer<u32>,
    d_map_vals: MetalBuffer<R>,
    d_classes: MetalBuffer<u32>,
    d_luts: MetalBuffer<u32>,
    d_data: MetalBuffer<R>,
    d_load: MetalBuffer<R>,
    d_wires: MetalBuffer<R>,
    has_wires: u32,
    d_arc_values: MetalBuffer<R>,
    has_arc_values: u32,
    d_start_row: MetalBuffer<u32>,
    d_start_arr: MetalBuffer<R>,
    d_start_slew: MetalBuffer<R>,
    d_arr: MetalBuffer<R>,
    d_slew: MetalBuffer<R>,
    d_pred: MetalBuffer<u32>,
    d_max_bits: MetalBuffer<u32>,
    cone_bufs: Option<ConeBuffers<R>>,
    values: TimingValues,
    resident: bool,
    patched: Vec<u32>,
    changed: Option<Vec<u32>>,
    last_replaced: Replaced,
    pending_upload_s: f64,
}

fn session_bytes<R: Real>(p: &TimingProblem<'_>) -> u64 {
    let r = size_of::<R>() as u64;
    let n = p.nodes() as u64;
    let w = p.row_width() as u64;
    let g = p.graph;
    let max_lvl = g
        .level_ptr
        .windows(2)
        .map(|pair| u64::from(pair[1] - pair[0]))
        .max()
        .unwrap_or(0);
    let fixed = (g.in_ptr.len() + g.map_ptr.len() + g.out_ptr.len() + g.out_dst.len()) as u64 * 4
        + g.in_arcs.len() as u64 * 12
        + g.maps.len() as u64 * (8 + 9 * r)
        + p.luts.classes.len() as u64 * 28
        + p.luts.luts.len() as u64 * 40
        + p.luts.data.len() as u64 * r
        + p.wires.len() as u64 * 8 * r
        + p.arc_values.len() as u64 * 16 * r
        + p.starts.arr.len() as u64 * r
        + p.starts.slew.len() as u64 * r;
    let per_node = n * (4 + 4 * r + w * r + 4 * r + w * 4 + 2);
    let cone_scratch = max_lvl * w * (r + 4);
    fixed + per_node + cone_scratch + 4096
}

impl<'p, R: Real> MetalSession<'p, R> {
    fn open(p: &TimingProblem<'p>, dev: &'static MetalDevice) -> Result<Self, ComputeError> {
        let compile_fn = |name: &'static str| -> Result<MetalPipeline, ComputeError> {
            let res = if R::FAST_MATH {
                dev.pipeline(R::SRC, name)
            } else {
                dev.pipeline_precise(R::SRC, name)
            };
            res.map_err(|e| ComputeError::Compile(e.0))
        };
        let fn_level = compile_fn("propagate_level")?;
        let fn_cone = compile_fn("propagate_cone")?;

        let needed = session_bytes::<R>(p);
        let budget = dev.info().recommended_max_working_set_bytes;
        if budget > 0 && needed > budget {
            return Err(ComputeError::TooLarge(format!(
                "session needs {needed} bytes, Metal budget is {budget} bytes"
            )));
        }

        let t0 = Instant::now();
        let g = p.graph;
        let n = p.nodes();
        let w = p.row_width();
        let in_arcs_h = g.in_arcs.to_vec();
        let load_h = p.load.to_vec();
        let starts_h = p.starts.clone();
        let start_row_h = start_index(n, &starts_h);
        let (map_tags, map_vals) = pack_maps::<R>(&g.maps);
        let load_flat: &[f64] = bytemuck::cast_slice(&load_h);
        let wires_flat: &[f64] = bytemuck::cast_slice(p.wires);
        let arc_values_flat: &[f64] = bytemuck::cast_slice(p.arc_values);

        let d_in_ptr = upload(dev, &g.in_ptr)?;
        let d_in_arcs = upload(dev, bytemuck::cast_slice(&in_arcs_h))?;
        let d_map_ptr = upload(dev, &g.map_ptr)?;
        let d_map_tags = upload(dev, &map_tags)?;
        let d_map_vals = upload(dev, &map_vals)?;
        let d_classes = upload(dev, bytemuck::cast_slice(&p.luts.classes))?;
        let d_luts = upload(dev, bytemuck::cast_slice(&p.luts.luts))?;
        let d_data = upload(dev, &conv::<R>(&p.luts.data))?;
        let d_load = upload(dev, &conv::<R>(load_flat))?;
        let d_wires = upload(dev, &conv::<R>(wires_flat))?;
        let has_wires = u32::from(!p.wires.is_empty());
        let d_arc_values = upload(dev, &conv::<R>(arc_values_flat))?;
        let has_arc_values = u32::from(!p.arc_values.is_empty());
        let d_start_row = upload(dev, &start_row_h)?;
        let d_start_arr = upload(dev, &conv::<R>(&starts_h.arr))?;
        let d_start_slew = upload(dev, &conv::<R>(&starts_h.slew))?;
        let d_arr = dev.alloc_zeros::<R>(n * w)?;
        let d_slew = dev.alloc_zeros::<R>(n * 4)?;
        let d_pred = dev.alloc_zeros::<u32>(n * w)?;
        let d_max_bits = dev.alloc_zeros::<u32>(1)?;
        let pending_upload_s = t0.elapsed().as_secs_f64();

        Ok(Self {
            problem: *p,
            dev,
            fn_level,
            fn_cone,
            in_arcs_h,
            load_h,
            starts_h,
            start_row_h,
            d_in_ptr,
            d_in_arcs,
            d_map_ptr,
            d_map_tags,
            d_map_vals,
            d_classes,
            d_luts,
            d_data,
            d_load,
            d_wires,
            has_wires,
            d_arc_values,
            has_arc_values,
            d_start_row,
            d_start_arr,
            d_start_slew,
            d_arr,
            d_slew,
            d_pred,
            d_max_bits,
            cone_bufs: None,
            values: TimingValues {
                ntags: p.ntags,
                ..TimingValues::default()
            },
            resident: false,
            patched: Vec::new(),
            changed: None,
            last_replaced: Replaced::All,
            pending_upload_s,
        })
    }

    fn nodes(&self) -> usize {
        self.problem.nodes()
    }

    fn ntags(&self) -> u32 {
        self.problem.ntags
    }

    fn row_width(&self) -> usize {
        self.problem.row_width()
    }

    fn ensure_host_values(&mut self) {
        let (n, nt, w) = (self.nodes(), self.ntags(), self.row_width());
        if !self.values.fits(n, nt) {
            self.values = TimingValues {
                ntags: nt,
                arr: vec![0.0; n * w],
                slew: vec![0.0; n * 4],
                pred: vec![NO_PRED; n * w],
            };
        }
    }

    fn check_rows(&self, rb: Readback<'_>) -> Result<(), ComputeError> {
        if let Readback::Rows(rows) = rb {
            let n = self.nodes();
            if let Some(&r) = rows.iter().find(|&&r| r as usize >= n) {
                return Err(ComputeError::Invalid(format!("readback row {r} of {n}")));
            }
        }
        Ok(())
    }

    fn ensure_cone_buffers(&mut self) -> Result<(), ComputeError> {
        if self.cone_bufs.is_none() {
            let g = self.problem.graph;
            let n = self.nodes();
            let w = self.row_width();
            let max_lvl = g
                .level_ptr
                .windows(2)
                .map(|pair| (pair[1] - pair[0]) as usize)
                .max()
                .unwrap_or(0);
            self.cone_bufs = Some(ConeBuffers {
                out_ptr: upload(self.dev, &g.out_ptr)?,
                out_dst: upload(self.dev, &g.out_dst)?,
                dirty: self.dev.alloc_zeros::<u8>(n)?,
                changed_flags: self.dev.alloc_zeros::<u8>(n)?,
                stats: self.dev.alloc_zeros::<u32>(3)?,
                scratch_arr: self.dev.alloc_zeros::<R>(max_lvl * w)?,
                scratch_pred: self.dev.alloc_zeros::<u32>(max_lvl * w)?,
                level_of: g.level_of(),
            });
        }
        Ok(())
    }

    fn lowest_patched_level(&mut self) -> Result<Option<usize>, ComputeError> {
        if self.patched.is_empty() {
            return Ok(None);
        }
        self.ensure_cone_buffers()?;
        let level_of = &self.cone_bufs.as_ref().expect("just built").level_of;
        Ok(self
            .patched
            .iter()
            .map(|&v| level_of[v as usize] as usize)
            .min())
    }

    fn run_levels(
        &mut self,
        first: usize,
        ctx: Ctx<'_>,
        st: &mut PropagationStats,
    ) -> Result<(), ComputeError> {
        let lp = &self.problem.graph.level_ptr;
        let nlev = self.problem.graph.levels();
        let nt = self.ntags();
        self.d_max_bits.as_mut_slice()[0] = 0;

        let bufs = [
            self.d_arr.as_raw(),
            self.d_slew.as_raw(),
            self.d_pred.as_raw(),
            self.d_in_ptr.as_raw(),
            self.d_in_arcs.as_raw(),
            self.d_map_ptr.as_raw(),
            self.d_map_tags.as_raw(),
            self.d_map_vals.as_raw(),
            self.d_classes.as_raw(),
            self.d_luts.as_raw(),
            self.d_data.as_raw(),
            self.d_load.as_raw(),
            self.d_wires.as_raw(),
            self.d_arc_values.as_raw(),
            self.d_start_row.as_raw(),
            self.d_start_arr.as_raw(),
            self.d_start_slew.as_raw(),
            self.d_max_bits.as_raw(),
        ];

        // Encode ALL levels into ONE MTLCommandBuffer with buffer barriers!
        let mut batch = self.dev.begin_batch()?;
        for l in first..nlev {
            ctx.checkpoint()?;
            let (base, end) = (lp[l], lp[l + 1]);
            let count = end - base;
            st.levels += 1;
            if count > 0 {
                let prm = LevelParams {
                    has_wires: self.has_wires,
                    has_arc_values: self.has_arc_values,
                    base,
                    count,
                    ntags: nt,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                batch.dispatch_1d(
                    self.fn_level,
                    &bufs,
                    &[bytemuck::bytes_of(&prm)],
                    count as usize,
                    BLOCK,
                );
                batch.memory_barrier_buffers();
                st.launches += 1;
                st.nodes_evaluated += u64::from(count);
            }
            ctx.progress("propagate", (l + 1 - first) as u64, (nlev - first) as u64);
        }
        batch.commit_and_wait()?;
        st.nodes_changed = st.nodes_evaluated;
        st.max_abs_ns = f64::from(f32::from_bits(self.d_max_bits.as_slice()[0]));
        Ok(())
    }

    fn run_cone(
        &mut self,
        seeds: &[u32],
        ctx: Ctx<'_>,
        st: &mut PropagationStats,
    ) -> Result<Vec<u32>, ComputeError> {
        let n = self.nodes();
        if n == 0 || (seeds.is_empty() && self.patched.is_empty()) {
            return Ok(Vec::new());
        }
        self.ensure_cone_buffers()?;
        let nlev = self.problem.graph.levels();
        let nt = self.ntags();
        let mut first = nlev;
        {
            let cb = self.cone_bufs.as_mut().expect("just built");
            cb.dirty.as_mut_slice().fill(0);
            cb.changed_flags.as_mut_slice().fill(0);
            cb.stats.as_mut_slice().fill(0);
            let dirty = cb.dirty.as_mut_slice();
            for &v in seeds.iter().chain(&self.patched) {
                dirty[v as usize] = 1;
                let l = cb.level_of[v as usize] as usize;
                if l < first {
                    first = l;
                }
            }
        }
        if first >= nlev {
            return Ok(Vec::new());
        }

        let lp = &self.problem.graph.level_ptr;
        let cb = self.cone_bufs.as_ref().expect("just built");
        let bufs = [
            self.d_arr.as_raw(),
            self.d_slew.as_raw(),
            self.d_pred.as_raw(),
            self.d_in_ptr.as_raw(),
            self.d_in_arcs.as_raw(),
            self.d_map_ptr.as_raw(),
            self.d_map_tags.as_raw(),
            self.d_map_vals.as_raw(),
            self.d_classes.as_raw(),
            self.d_luts.as_raw(),
            self.d_data.as_raw(),
            self.d_load.as_raw(),
            self.d_wires.as_raw(),
            self.d_arc_values.as_raw(),
            self.d_start_row.as_raw(),
            self.d_start_arr.as_raw(),
            self.d_start_slew.as_raw(),
            cb.scratch_arr.as_raw(),
            cb.scratch_pred.as_raw(),
            cb.out_ptr.as_raw(),
            cb.out_dst.as_raw(),
            cb.dirty.as_raw(),
            cb.changed_flags.as_raw(),
            cb.stats.as_raw(),
        ];

        let mut batch = self.dev.begin_batch()?;
        for l in first..nlev {
            ctx.checkpoint()?;
            let (base, end) = (lp[l], lp[l + 1]);
            let count = end - base;
            st.levels += 1;
            if count > 0 {
                let prm = LevelParams {
                    has_wires: self.has_wires,
                    has_arc_values: self.has_arc_values,
                    base,
                    count,
                    ntags: nt,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                batch.dispatch_1d(
                    self.fn_cone,
                    &bufs,
                    &[bytemuck::bytes_of(&prm)],
                    count as usize,
                    BLOCK,
                );
                batch.memory_barrier_buffers();
                st.launches += 1;
            }
            ctx.progress("propagate", (l + 1 - first) as u64, (nlev - first) as u64);
        }
        batch.commit_and_wait()?;

        let cb = self.cone_bufs.as_ref().expect("just built");
        let stats_slice = cb.stats.as_slice();
        st.nodes_evaluated = u64::from(stats_slice[0]);
        st.nodes_changed = u64::from(stats_slice[1]);
        st.max_abs_ns = f64::from(f32::from_bits(stats_slice[2]));
        let flags = cb.changed_flags.as_slice();
        let changed: Vec<u32> = flags
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f != 0).then_some(i as u32))
            .collect();
        Ok(changed)
    }

    fn read_all(&mut self) {
        self.ensure_host_values();
        let n = self.nodes();
        if n == 0 {
            return;
        }
        let arr_src = self.d_arr.as_slice();
        let slew_src = self.d_slew.as_slice();
        let pred_src = self.d_pred.as_slice();
        if arr_src.len() >= 16_384 {
            self.values
                .arr
                .par_iter_mut()
                .zip(arr_src.par_iter())
                .for_each(|(dst, &src)| *dst = src.to_f64());
            self.values
                .slew
                .par_iter_mut()
                .zip(slew_src.par_iter())
                .for_each(|(dst, &src)| *dst = src.to_f64());
        } else {
            for (dst, &src) in self.values.arr.iter_mut().zip(arr_src) {
                *dst = src.to_f64();
            }
            for (dst, &src) in self.values.slew.iter_mut().zip(slew_src) {
                *dst = src.to_f64();
            }
        }
        self.values.pred.copy_from_slice(pred_src);
    }

    fn read_rows(&mut self, rows: &[u32]) {
        if rows.is_empty() {
            return;
        }
        self.ensure_host_values();
        let w = self.row_width();
        let arr_src = self.d_arr.as_slice();
        let slew_src = self.d_slew.as_slice();
        let pred_src = self.d_pred.as_slice();
        for &v in rows {
            let v = v as usize;
            let a_off = v * w;
            let s_off = v * 4;
            for j in 0..w {
                self.values.arr[a_off + j] = arr_src[a_off + j].to_f64();
                self.values.pred[a_off + j] = pred_src[a_off + j];
            }
            for j in 0..4 {
                self.values.slew[s_off + j] = slew_src[s_off + j].to_f64();
            }
        }
    }

    fn read_from_node(&mut self, first_node: usize) {
        let n = self.nodes();
        if first_node >= n {
            return;
        }
        self.ensure_host_values();
        let w = self.row_width();
        let arr_src = self.d_arr.as_slice();
        let slew_src = self.d_slew.as_slice();
        let pred_src = self.d_pred.as_slice();
        for j in (first_node * w)..(n * w) {
            self.values.arr[j] = arr_src[j].to_f64();
            self.values.pred[j] = pred_src[j];
        }
        for j in (first_node * 4)..(n * 4) {
            self.values.slew[j] = slew_src[j].to_f64();
        }
    }

    fn do_read(&mut self, rb: Readback<'_>) -> Result<(), ComputeError> {
        if !self.resident {
            return Err(ComputeError::Invalid(
                "cannot read before a complete propagation".into(),
            ));
        }
        self.check_rows(rb)?;
        match rb {
            Readback::All => self.read_all(),
            Readback::None => {}
            Readback::Rows(rows) => self.read_rows(rows),
            Readback::Changed => match self.last_replaced {
                Replaced::All => self.read_all(),
                Replaced::FromNode(first) => self.read_from_node(first),
                Replaced::Cone => {
                    let rows = self.changed.clone().unwrap_or_default();
                    self.read_rows(&rows);
                }
            },
        }
        Ok(())
    }
}

impl<R: Real> TimingSession for MetalSession<'_, R> {
    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn precision(&self) -> Precision {
        R::PREC
    }

    fn propagate(&mut self, req: &Request<'_>) -> Result<PropagationStats, ComputeError> {
        let t_total = Instant::now();
        self.check_rows(req.readback)?;
        let n = self.nodes();
        let nlev = self.problem.graph.levels();
        let mut st = PropagationStats::new(BackendKind::Metal, self.dev.describe(), R::PREC);
        st.deterministic = req.deterministic;
        st.upload_s = std::mem::take(&mut self.pending_upload_s);

        match req.scope {
            Scope::All => {
                self.resident = false;
                let t_k = Instant::now();
                self.run_levels(0, req.ctx, &mut st)?;
                st.kernel_s = t_k.elapsed().as_secs_f64();
                self.resident = true;
                self.patched.clear();
                self.changed = None;
                self.last_replaced = Replaced::All;
            }
            Scope::FromLevel(l) => {
                let l = l as usize;
                if l > nlev {
                    return Err(ComputeError::Invalid(format!(
                        "FromLevel({l}) exceeds {nlev} levels"
                    )));
                }
                if !self.resident && l > 0 {
                    return Err(ComputeError::Invalid(
                        "FromLevel requires prior resident values".into(),
                    ));
                }
                let first = match self.lowest_patched_level()? {
                    Some(p) => l.min(p),
                    None => l,
                };
                self.resident = false;
                let t_k = Instant::now();
                self.run_levels(first, req.ctx, &mut st)?;
                st.kernel_s = t_k.elapsed().as_secs_f64();
                self.resident = true;
                self.patched.clear();
                self.changed = None;
                let first_node = if first < nlev {
                    self.problem.graph.level_ptr[first] as usize
                } else {
                    n
                };
                self.last_replaced = Replaced::FromNode(first_node);
            }
            Scope::Cone(seeds) => {
                if !self.resident {
                    return Err(ComputeError::Invalid(
                        "Cone propagation requires prior resident values".into(),
                    ));
                }
                if let Some(&v) = seeds.iter().find(|&&v| v as usize >= n) {
                    return Err(ComputeError::Invalid(format!("cone seed {v} of {n}")));
                }
                let t_k = Instant::now();
                let changed = self.run_cone(seeds, req.ctx, &mut st)?;
                st.kernel_s = t_k.elapsed().as_secs_f64();
                self.patched.clear();
                self.changed = Some(changed);
                self.last_replaced = Replaced::Cone;
            }
        }

        let t_rb = Instant::now();
        self.do_read(req.readback)?;
        st.readback_s = t_rb.elapsed().as_secs_f64();
        st.total_s = t_total.elapsed().as_secs_f64();
        Ok(st)
    }

    fn read(&mut self, readback: Readback<'_>) -> Result<(), ComputeError> {
        self.do_read(readback)
    }

    fn values(&self) -> &TimingValues {
        &self.values
    }

    fn changed(&self) -> Option<&[u32]> {
        self.changed.as_deref()
    }

    fn set_loads(&mut self, edits: &[(u32, [f64; 4])]) -> Result<(), ComputeError> {
        let n = self.nodes();
        for &(v, load) in edits {
            if v as usize >= n {
                return Err(ComputeError::Invalid(format!("load node {v} of {n}")));
            }
            check_load(v as usize, &load)?;
        }
        let t0 = Instant::now();
        let d_load = self.d_load.as_mut_slice();
        for &(v, load) in edits {
            let vi = v as usize;
            self.load_h[vi] = load;
            for j in 0..4 {
                d_load[vi * 4 + j] = R::from_f64(load[j]);
            }
            self.patched.push(v);
        }
        self.pending_upload_s += t0.elapsed().as_secs_f64();
        Ok(())
    }

    fn set_arc_classes(&mut self, edits: &[(u32, u32)]) -> Result<(), ComputeError> {
        let n_arcs = self.in_arcs_h.len();
        let n_classes = self.problem.luts.classes.len();
        for &(k, cls) in edits {
            if k as usize >= n_arcs {
                return Err(ComputeError::Invalid(format!("arc {k} of {n_arcs}")));
            }
            if cls as usize >= n_classes {
                return Err(ComputeError::Invalid(format!(
                    "arc class {cls} of {n_classes}"
                )));
            }
        }
        let t0 = Instant::now();
        let d_arcs = self.d_in_arcs.as_mut_slice();
        for &(k, cls) in edits {
            let ki = k as usize;
            self.in_arcs_h[ki].class = cls;
            d_arcs[ki * 3 + 1] = cls;
            // Find destination node of arc `k` via binary search on `in_ptr`.
            let dst = self
                .problem
                .graph
                .in_ptr
                .partition_point(|&p| p <= k)
                .saturating_sub(1);
            self.patched.push(dst as u32);
        }
        self.pending_upload_s += t0.elapsed().as_secs_f64();
        Ok(())
    }

    fn set_starts(&mut self, starts: &StartRows) -> Result<(), ComputeError> {
        validate_starts(starts, self.nodes(), self.ntags())?;
        let t0 = Instant::now();
        diff_starts(&self.starts_h, starts, self.ntags(), &mut self.patched);
        self.starts_h = starts.clone();
        self.start_row_h = start_index(self.nodes(), &self.starts_h);
        self.d_start_row = upload(self.dev, &self.start_row_h)?;
        self.d_start_arr = upload(self.dev, &conv::<R>(&self.starts_h.arr))?;
        self.d_start_slew = upload(self.dev, &conv::<R>(&self.starts_h.slew))?;
        self.pending_upload_s += t0.elapsed().as_secs_f64();
        Ok(())
    }

    fn write_values(&mut self, values: &TimingValues) -> Result<(), ComputeError> {
        let (n, nt) = (self.nodes(), self.ntags());
        if !values.fits(n, nt) {
            return Err(ComputeError::Invalid(format!(
                "write_values shape mismatch (expected {n} nodes, {nt} tags)"
            )));
        }
        let t0 = Instant::now();
        let arr_c: Vec<R> = values.arr.iter().map(|&v| R::from_f64(canon(v))).collect();
        let slew_c: Vec<R> = values.slew.iter().map(|&v| R::from_f64(canon(v))).collect();
        if !arr_c.is_empty() {
            self.d_arr.as_mut_slice().copy_from_slice(&arr_c);
        }
        if !slew_c.is_empty() {
            self.d_slew.as_mut_slice().copy_from_slice(&slew_c);
        }
        if !values.pred.is_empty() {
            self.d_pred.as_mut_slice().copy_from_slice(&values.pred);
        }
        self.values = values.clone();
        self.resident = true;
        self.patched.clear();
        self.changed = None;
        self.last_replaced = Replaced::All;
        self.pending_upload_s += t0.elapsed().as_secs_f64();
        Ok(())
    }

    fn into_values(self: Box<Self>) -> TimingValues {
        self.values
    }
}
