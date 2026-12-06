// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Task- and hardware-aware accelerator selection (`--device auto|cpu|gpu|metal|cuda`).
//!
//! Every RustEDA CLI defaults to `auto`, using [`select_device`] to combine a cached one-time
//! [`HardwareProfile`] (CPU core/SIMD throughput, GPU architecture, UMA vs discrete PCIe cost,
//! native FP64 support, memory budget, warm/cold startup state) with a per-task
//! [`WorkloadProfile`] (parallelism per synchronization barrier, arithmetic/memory intensity,
//! precision class, iteration count) using a roofline + occupancy + hysteresis cost model.
//! When neither Apple Metal nor NVIDIA CUDA is available (missing hardware, driver, NVRTC, or
//! compile-time feature), `auto` always falls back cleanly to pure-Rust CPU execution.

use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use crate::{BackendKind, ComputeError, GpuRuntime};

/// Environment variable consulted when `--device` is not explicitly specified on the CLI.
pub const DEVICE_ENV_VAR: &str = "RUSTEDA_DEVICE";

/// User-facing `--device` accelerator selection shared across every RustEDA CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DeviceChoice {
    /// Intelligently choose CPU or GPU based on task workload profile and host hardware
    /// (default across the entire RustEDA suite; always falls back to CPU if no GPU is usable).
    #[default]
    Auto,
    /// Pure-Rust CPU execution.
    Cpu,
    /// Require GPU acceleration (first compiled and healthy GPU runtime: Metal or CUDA).
    Gpu,
    /// Require Apple Silicon Metal GPU execution.
    Metal,
    /// Require NVIDIA CUDA GPU execution.
    Cuda,
}

impl DeviceChoice {
    /// Every accepted `--device` value in canonical display order.
    pub const ALL: [DeviceChoice; 5] = [
        DeviceChoice::Auto,
        DeviceChoice::Cpu,
        DeviceChoice::Gpu,
        DeviceChoice::Metal,
        DeviceChoice::Cuda,
    ];

    /// True when the caller allows automatic fallback to CPU if GPU init/execution fails.
    pub const fn allows_cpu_fallback(self) -> bool {
        matches!(self, DeviceChoice::Auto)
    }

    /// Canonical lowercase name.
    pub const fn name(self) -> &'static str {
        match self {
            DeviceChoice::Cpu => "cpu",
            DeviceChoice::Gpu => "gpu",
            DeviceChoice::Auto => "auto",
            DeviceChoice::Metal => "metal",
            DeviceChoice::Cuda => "cuda",
        }
    }

    /// Case-insensitive parser.
    pub fn parse(text: &str) -> Option<DeviceChoice> {
        match text.trim().to_ascii_lowercase().as_str() {
            "cpu" => Some(DeviceChoice::Cpu),
            "gpu" => Some(DeviceChoice::Gpu),
            "auto" => Some(DeviceChoice::Auto),
            "metal" | "mps" => Some(DeviceChoice::Metal),
            "cuda" | "cuda-native" => Some(DeviceChoice::Cuda),
            _ => None,
        }
    }

    /// Reads [`DEVICE_ENV_VAR`] if set and valid, otherwise returns [`DeviceChoice::Auto`].
    pub fn from_env_or_default() -> DeviceChoice {
        std::env::var(DEVICE_ENV_VAR)
            .ok()
            .and_then(|v| DeviceChoice::parse(&v))
            .unwrap_or(DeviceChoice::Auto)
    }

    /// Resolves an optional explicit CLI flag against [`DEVICE_ENV_VAR`] and the `auto` default.
    pub fn resolve_cli(explicit: Option<DeviceChoice>) -> DeviceChoice {
        explicit.unwrap_or_else(DeviceChoice::from_env_or_default)
    }
}

impl fmt::Display for DeviceChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for DeviceChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        DeviceChoice::parse(s).ok_or_else(|| {
            format!("invalid device '{s}': expected one of cpu, gpu, auto, metal, cuda")
        })
    }
}

/// EDA compute kernel family used to tune launch, memory, and occupancy models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskKind {
    /// Priority-cut enumeration & standard-cell mapping (`RustSys`).
    CutMapping,
    /// Levelized static timing propagation (`RustSTA`).
    TimingPropagation,
    /// Batched multi-corner / Monte Carlo DC operating-point Newton solver (`RustSpice`).
    SpiceBatchDc,
    /// Nonlinear semiconductor device evaluation (`RustSpice`).
    SpiceDeviceEval,
    /// Dense FP64 matrix multiplication via Ozaki-II (`RustSpice`).
    SpiceDenseGemm,
    /// 3D finite-volume Laplace multi-RHS PCG (`RustRCX`).
    RcxFd3d,
    /// 3D boundary-element dense panel assembly & GMRES (`RustRCX`).
    RcxBem3d,
    /// Power-grid IR-drop sparse Laplacian PCG (`RustROAD`).
    RoadIrDropPcg,
    /// Electrostatic global placement WA wirelength / density / DCT (`RustROAD`).
    RoadElectrostaticPlace,
    /// Headless or interactive GDSII/OASIS GPU rasterization (`RustLayout`).
    LayoutRender,
    /// Visual or tile-based layout XOR diff (`RustLayout`).
    LayoutXorDiff,
    /// Manhattan sliding-window metal density evaluation (`RustDRC`).
    DrcDensity,
    /// 1-WL bipartite graph color refinement (`RustLVS`).
    LvsWl1,
    /// Level-synchronous gate-level vector simulation (`RustSim`).
    SimLevelEval,
    /// Metadata, parsing, workspace I/O, or inherently sequential command.
    SerialOrIo,
}

impl TaskKind {
    pub const fn name(self) -> &'static str {
        match self {
            TaskKind::CutMapping => "cut_mapping",
            TaskKind::TimingPropagation => "timing_propagation",
            TaskKind::SpiceBatchDc => "spice_batch_dc",
            TaskKind::SpiceDeviceEval => "spice_device_eval",
            TaskKind::SpiceDenseGemm => "spice_dense_gemm",
            TaskKind::RcxFd3d => "rcx_fd3d",
            TaskKind::RcxBem3d => "rcx_bem3d",
            TaskKind::RoadIrDropPcg => "road_ir_drop_pcg",
            TaskKind::RoadElectrostaticPlace => "road_electrostatic_place",
            TaskKind::LayoutRender => "layout_render",
            TaskKind::LayoutXorDiff => "layout_xor_diff",
            TaskKind::DrcDensity => "drc_density",
            TaskKind::LvsWl1 => "lvs_wl1",
            TaskKind::SimLevelEval => "sim_level_eval",
            TaskKind::SerialOrIo => "serial_or_io",
        }
    }
}

/// Arithmetic precision requirement of a compute task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrecisionClass {
    /// Exact 32-bit integer arithmetic (full speed and bit-identical across CPU, Metal, CUDA).
    Int32,
    /// Native IEEE-754 single precision.
    F32,
    /// Strict native IEEE-754 double precision (requires hardware FP64 for GPU execution).
    F64Strict,
    /// Emulated double-float (DF64, ~48-bit mantissa) when native FP64 is unavailable.
    F64DoubleFloat,
    /// Mixed-precision iterative refinement: FP32 GPU inner iterations + FP64 defect correction.
    F64MixedRefinement,
    /// Dense FP64 matrix emulation via Ozaki-II FP16/INT8 tensor units + CRT.
    F64DenseOzaki,
}

/// CPU architecture class for roofline throughput estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuArch {
    AppleSilicon,
    X86Avx512,
    X86Avx2,
    Arm64,
    Generic,
}

impl CpuArch {
    pub fn detect() -> Self {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            CpuArch::AppleSilicon
        }
        #[cfg(all(
            not(all(target_os = "macos", target_arch = "aarch64")),
            target_arch = "x86_64"
        ))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                CpuArch::X86Avx512
            } else if std::arch::is_x86_feature_detected!("avx2") {
                CpuArch::X86Avx2
            } else {
                CpuArch::Generic
            }
        }
        #[cfg(all(
            not(all(target_os = "macos", target_arch = "aarch64")),
            not(target_arch = "x86_64"),
            target_arch = "aarch64"
        ))]
        {
            CpuArch::Arm64
        }
        #[cfg(all(
            not(all(target_os = "macos", target_arch = "aarch64")),
            not(target_arch = "x86_64"),
            not(target_arch = "aarch64")
        ))]
        {
            CpuArch::Generic
        }
    }
}

/// Detected GPU hardware profile.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuHardware {
    pub runtime: GpuRuntime,
    pub name: String,
    pub unified_memory: bool,
    pub software_rasterizer: bool,
    pub has_native_fp64: bool,
    pub recommended_working_set_bytes: u64,
    pub fp32_gflops: f64,
    pub fp64_gflops: f64,
    pub df64_gflops: f64,
    pub ozaki_fp64_gflops: f64,
    pub int32_gops: f64,
    pub mem_bw_gbps: f64,
    pub xfer_bw_gbps: f64,
    pub cold_init_ms: f64,
    pub barrier_overhead_us: f64,
    pub saturation_width: f64,
}

/// Detected host CPU and GPU hardware capabilities, cached once per process.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareProfile {
    pub cpu_arch: CpuArch,
    pub logical_cores: usize,
    pub cpu_1t_fp32_gflops: f64,
    pub cpu_1t_fp64_gflops: f64,
    pub cpu_1t_int32_gops: f64,
    pub cpu_mem_bw_gbps: f64,
    pub gpu: Option<GpuHardware>,
}

impl HardwareProfile {
    /// Probes and caches host CPU and GPU capabilities once per process.
    pub fn detect() -> &'static HardwareProfile {
        static PROFILE: OnceLock<HardwareProfile> = OnceLock::new();
        PROFILE.get_or_init(HardwareProfile::probe_uncached)
    }

    /// Human-readable one-line hardware summary.
    pub fn summary(&self) -> String {
        match &self.gpu {
            Some(g) => format!(
                "{}C CPU + {} ({}, {})",
                self.logical_cores,
                g.name,
                g.runtime.name(),
                if g.unified_memory { "UMA" } else { "discrete" }
            ),
            None => format!("{}C CPU (no GPU runtime)", self.logical_cores),
        }
    }

    fn probe_uncached() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let cpu_arch = CpuArch::detect();
        // Per-core empirical baselines calibrated on Apple M-series and x86_64 servers.
        let (cpu_1t_fp32_gflops, cpu_1t_fp64_gflops, cpu_1t_int32_gops, cpu_mem_bw_gbps) =
            match cpu_arch {
                CpuArch::AppleSilicon => (120.0, 62.0, 95.0, 150.0),
                CpuArch::X86Avx512 => (140.0, 70.0, 110.0, 100.0),
                CpuArch::X86Avx2 => (75.0, 38.0, 65.0, 65.0),
                CpuArch::Arm64 => (50.0, 25.0, 50.0, 60.0),
                CpuArch::Generic => (24.0, 12.0, 24.0, 35.0),
            };
        let gpu = probe_gpu();
        Self {
            cpu_arch,
            logical_cores,
            cpu_1t_fp32_gflops,
            cpu_1t_fp64_gflops,
            cpu_1t_int32_gops,
            cpu_mem_bw_gbps,
            gpu,
        }
    }

    fn effective_cpu_scale(&self, requested_threads: usize) -> f64 {
        let t = if requested_threads == 0 {
            self.logical_cores
        } else {
            requested_threads.min(self.logical_cores).max(1)
        };
        if t <= 1 {
            1.0
        } else {
            // Sublinear scaling models heterogeneous P+E cores and memory contention.
            (t as f64).powf(0.76)
        }
    }
}

fn probe_gpu() -> Option<GpuHardware> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Ok(Some(info)) = std::panic::catch_unwind(crate::metal::probe_info) {
        let name_lower = info.name.to_ascii_lowercase();
        let software_rasterizer =
            name_lower.contains("software") || name_lower.contains("llvmpipe");
        // Estimate Apple Silicon GPU compute tier from device name (Pro/Max/Ultra scale cores).
        let tier = if name_lower.contains("ultra") {
            4.0
        } else if name_lower.contains("max") {
            2.5
        } else if name_lower.contains("pro") {
            1.5
        } else {
            1.0
        };
        return Some(GpuHardware {
            runtime: GpuRuntime::Metal,
            name: info.name,
            unified_memory: info.unified_memory,
            software_rasterizer,
            has_native_fp64: false,
            recommended_working_set_bytes: info.recommended_max_working_set_bytes,
            fp32_gflops: 4_200.0 * tier,
            fp64_gflops: 0.0,
            df64_gflops: 420.0 * tier,
            ozaki_fp64_gflops: 300.0 * tier,
            int32_gops: 3_600.0 * tier,
            mem_bw_gbps: 180.0 * tier.sqrt(),
            xfer_bw_gbps: if info.unified_memory { 1_000.0 } else { 24.0 },
            cold_init_ms: 8.0,
            barrier_overhead_us: 6.0,
            saturation_width: 2_048.0 * tier,
        });
    }

    #[cfg(feature = "cuda")]
    if let Ok(Ok(dev)) = std::panic::catch_unwind(crate::cuda::device) {
        let name = dev.describe();
        let (_, total_mem) = dev.mem_info().unwrap_or((0, 8usize << 30));
        let lower = name.to_ascii_lowercase();
        let datacenter = lower.contains("a100")
            || lower.contains("h100")
            || lower.contains("h200")
            || lower.contains("b200")
            || lower.contains("v100")
            || lower.contains("gb200");
        let fp32 = if datacenter { 60_000.0 } else { 25_000.0 };
        let fp64 = if datacenter { fp32 * 0.5 } else { fp32 / 64.0 };
        return Some(GpuHardware {
            runtime: GpuRuntime::Cuda,
            name,
            unified_memory: false,
            software_rasterizer: false,
            has_native_fp64: true,
            recommended_working_set_bytes: total_mem as u64,
            fp32_gflops: fp32,
            fp64_gflops: fp64,
            df64_gflops: fp32 * 0.12,
            ozaki_fp64_gflops: fp32 * 0.35,
            int32_gops: fp32 * 0.5,
            mem_bw_gbps: if datacenter { 2_000.0 } else { 600.0 },
            xfer_bw_gbps: 24.0,
            cold_init_ms: 140.0,
            barrier_overhead_us: 12.0,
            saturation_width: 8_192.0,
        });
    }

    None
}

/// Quantitative description of a compute workload for `--device auto` scheduling.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkloadProfile {
    pub task: TaskKind,
    /// Total active work items processed per synchronization barrier (or overall for 1 barrier).
    pub elements: u64,
    /// Effective concurrency available inside one synchronization barrier (e.g. mean DAG level width).
    pub parallel_width: u64,
    /// Number of sequential barriers / iterations / DAG levels.
    pub sync_barriers: u64,
    /// Floating-point or integer operations per element per barrier.
    pub ops_per_elem_barrier: f64,
    /// Memory traffic (bytes read + written) per element per barrier.
    pub bytes_per_elem_barrier: f64,
    /// One-time host-to-device + device-to-host transfer bytes (near-zero cost on UMA).
    pub transfer_bytes: u64,
    /// Peak GPU buffer memory footprint required for the task.
    pub working_set_bytes: u64,
    /// Required numerical precision class.
    pub precision: PrecisionClass,
    /// True when the calling engine has a compiled GPU implementation for this task.
    pub gpu_kernel_available: bool,
    /// Effective CPU thread budget (`0` = all logical cores).
    pub cpu_threads: usize,
    /// True when the GPU pipeline is already warm in this process (amortizes cold compile/context).
    pub gpu_warm: bool,
}

impl WorkloadProfile {
    /// Workload descriptor for metadata / I/O / serial commands that have no GPU kernel.
    pub fn serial_or_io(cpu_threads: usize) -> Self {
        Self {
            task: TaskKind::SerialOrIo,
            elements: 1,
            parallel_width: 1,
            sync_barriers: 1,
            ops_per_elem_barrier: 1.0,
            bytes_per_elem_barrier: 64.0,
            transfer_bytes: 0,
            working_set_bytes: 0,
            precision: PrecisionClass::Int32,
            gpu_kernel_available: false,
            cpu_threads,
            gpu_warm: false,
        }
    }

    /// Workload descriptor for `RustSys` priority-cut mapping (`u32` integer kernels).
    pub fn cut_mapping(
        and_nodes: usize,
        levels: usize,
        max_cuts: u32,
        passes: usize,
        working_set_bytes: u64,
        cpu_threads: usize,
        gpu_kernel_available: bool,
    ) -> Self {
        let levels = levels.max(1) as u64;
        let passes = passes.max(1) as u64;
        let width = (and_nodes as u64).div_ceil(levels).max(1);
        let pair_work = (max_cuts as f64 + 1.0).powi(2);
        Self {
            task: TaskKind::CutMapping,
            elements: width,
            parallel_width: width,
            sync_barriers: levels * passes,
            // Priority-cut merge + dedup + O(V^2) ranking + library binary search is
            // integer-compute-heavy inside L1/threadgroup registers.
            ops_per_elem_barrier: pair_work * 180.0,
            bytes_per_elem_barrier: pair_work * 12.0,
            transfer_bytes: working_set_bytes / 2,
            working_set_bytes,
            precision: PrecisionClass::Int32,
            gpu_kernel_available,
            cpu_threads,
            gpu_warm: is_any_gpu_warm(),
        }
    }

    /// Workload descriptor for `RustSTA` levelized timing propagation.
    pub fn timing_propagation(
        nodes: usize,
        levels: usize,
        ntags: usize,
        propagations: usize,
        precision: PrecisionClass,
        working_set_bytes: u64,
        cpu_threads: usize,
        gpu_kernel_available: bool,
    ) -> Self {
        let levels = levels.max(1) as u64;
        let props = propagations.max(1) as u64;
        let width = (nodes as u64).div_ceil(levels).max(1);
        let tag_factor = ntags.max(1) as f64;
        Self {
            task: TaskKind::TimingPropagation,
            elements: width,
            parallel_width: width,
            sync_barriers: levels * props,
            ops_per_elem_barrier: 80.0 * tag_factor,
            bytes_per_elem_barrier: 160.0 * tag_factor,
            transfer_bytes: working_set_bytes / 2,
            working_set_bytes,
            precision,
            gpu_kernel_available,
            cpu_threads,
            gpu_warm: is_any_gpu_warm(),
        }
    }

    /// Workload descriptor for `RustRCX` 3D finite-volume multi-RHS Laplace PCG.
    pub fn fd3d_solve(
        grid_nodes: usize,
        net_count: usize,
        est_iters: usize,
        cpu_threads: usize,
        gpu_kernel_available: bool,
    ) -> Self {
        let elems = (grid_nodes as u64).saturating_mul(net_count.max(1) as u64);
        let ws = elems.saturating_mul(32) + (grid_nodes as u64).saturating_mul(36);
        Self {
            task: TaskKind::RcxFd3d,
            elements: elems,
            parallel_width: elems,
            sync_barriers: est_iters.max(1) as u64,
            ops_per_elem_barrier: 28.0,
            bytes_per_elem_barrier: 64.0,
            transfer_bytes: (grid_nodes as u64).saturating_mul(40),
            working_set_bytes: ws,
            precision: PrecisionClass::F64MixedRefinement,
            gpu_kernel_available,
            cpu_threads,
            gpu_warm: is_any_gpu_warm(),
        }
    }

    /// Workload descriptor for `RustRCX` 3D BEM dense panel assembly + multi-RHS GMRES.
    pub fn bem3d_solve(
        panels: usize,
        net_count: usize,
        est_iters: usize,
        cpu_threads: usize,
        gpu_kernel_available: bool,
    ) -> Self {
        let n2 = (panels as u64).saturating_mul(panels as u64);
        let ws = n2.saturating_mul(8) + (panels as u64).saturating_mul(256);
        Self {
            task: TaskKind::RcxBem3d,
            elements: n2.max(1),
            parallel_width: n2.max(1),
            sync_barriers: (est_iters.max(1) as u64)
                .saturating_mul(net_count.max(1) as u64)
                .min(200),
            ops_per_elem_barrier: 12.0,
            bytes_per_elem_barrier: 8.0,
            transfer_bytes: ws,
            working_set_bytes: ws,
            precision: PrecisionClass::F64MixedRefinement,
            gpu_kernel_available,
            cpu_threads,
            gpu_warm: is_any_gpu_warm(),
        }
    }

    /// Workload descriptor for `RustROAD` IR-drop sparse Laplacian PCG.
    pub fn ir_drop_pcg(
        nodes: usize,
        nnz: usize,
        est_iters: usize,
        cpu_threads: usize,
        gpu_kernel_available: bool,
    ) -> Self {
        let deg = (nnz.max(nodes) as f64) / (nodes.max(1) as f64);
        let ws = (nodes as u64).saturating_mul(48) + (nnz as u64).saturating_mul(16);
        Self {
            task: TaskKind::RoadIrDropPcg,
            elements: nodes.max(1) as u64,
            parallel_width: nodes.max(1) as u64,
            sync_barriers: est_iters.max(1) as u64,
            ops_per_elem_barrier: 2.0 * deg + 12.0,
            bytes_per_elem_barrier: 12.0 * deg + 40.0,
            transfer_bytes: ws,
            working_set_bytes: ws,
            precision: PrecisionClass::F64MixedRefinement,
            gpu_kernel_available,
            cpu_threads,
            gpu_warm: is_any_gpu_warm(),
        }
    }

    /// Workload descriptor for `RustROAD` electrostatic global placement.
    pub fn electrostatic_place(
        cells: usize,
        pins: usize,
        evals: usize,
        cpu_threads: usize,
        gpu_kernel_available: bool,
    ) -> Self {
        let ws = (cells as u64).saturating_mul(64) + (pins as u64).saturating_mul(32);
        Self {
            task: TaskKind::RoadElectrostaticPlace,
            elements: pins.max(cells).max(1) as u64,
            parallel_width: pins.max(cells).max(1) as u64,
            sync_barriers: evals.max(1) as u64,
            ops_per_elem_barrier: 48.0,
            bytes_per_elem_barrier: 48.0,
            transfer_bytes: ws,
            working_set_bytes: ws,
            precision: PrecisionClass::F64DoubleFloat,
            gpu_kernel_available,
            cpu_threads,
            gpu_warm: is_any_gpu_warm(),
        }
    }

    /// Workload descriptor for `RustSpice` batched multi-corner DC Newton solves.
    pub fn spice_batch_dc(
        corners: usize,
        nodes_per_circuit: usize,
        devices_per_circuit: usize,
        cpu_threads: usize,
        gpu_kernel_available: bool,
    ) -> Self {
        let c = corners.max(1) as u64;
        let ops_per_corner = (devices_per_circuit.max(1) as f64 * 120.0
            + nodes_per_circuit.max(1) as f64 * 40.0)
            * 12.0;
        let ws = c.saturating_mul((nodes_per_circuit.max(1) * 16 + 128) as u64);
        Self {
            task: TaskKind::SpiceBatchDc,
            elements: c,
            parallel_width: c,
            sync_barriers: 1,
            ops_per_elem_barrier: ops_per_corner,
            bytes_per_elem_barrier: (nodes_per_circuit.max(1) * 64) as f64,
            transfer_bytes: ws / 2,
            working_set_bytes: ws,
            precision: PrecisionClass::F64DoubleFloat,
            gpu_kernel_available,
            cpu_threads,
            gpu_warm: is_any_gpu_warm(),
        }
    }

    /// Workload descriptor for `RustSpice` dense FP64 GEMM via Ozaki-II.
    pub fn spice_dense_gemm(
        m: usize,
        n: usize,
        k: usize,
        cpu_threads: usize,
        gpu_kernel_available: bool,
    ) -> Self {
        let mn = (m as u64).saturating_mul(n as u64).max(1);
        let ws = ((m * k + k * n + m * n) as u64).saturating_mul(8);
        Self {
            task: TaskKind::SpiceDenseGemm,
            elements: mn,
            parallel_width: mn,
            sync_barriers: 1,
            ops_per_elem_barrier: 2.0 * k.max(1) as f64,
            bytes_per_elem_barrier: 24.0,
            transfer_bytes: ws,
            working_set_bytes: ws * 3,
            precision: PrecisionClass::F64DenseOzaki,
            gpu_kernel_available,
            cpu_threads,
            gpu_warm: is_any_gpu_warm(),
        }
    }
}

fn is_any_gpu_warm() -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        crate::metal::is_warm()
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        false
    }
}

/// Resolved scheduling decision produced by [`select_device`], ready for structured telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceDecision {
    pub requested: DeviceChoice,
    pub selected: BackendKind,
    pub task: TaskKind,
    pub hardware: String,
    pub predicted_cpu_ms: f64,
    pub predicted_gpu_ms: Option<f64>,
    pub reason: String,
}

impl DeviceDecision {
    /// True if the scheduler chose any GPU backend (`Metal`, `Cuda`, or `Gpu`).
    pub const fn uses_gpu(&self) -> bool {
        !matches!(self.selected, BackendKind::Cpu)
    }

    /// Compact human-readable diagnostic note.
    pub fn summary_line(&self) -> String {
        match self.predicted_gpu_ms {
            Some(gpu_ms) => format!(
                "device={} (requested={}, task={}, cpu_est={:.2}ms, gpu_est={:.2}ms, reason={}, hw={})",
                self.selected.name(),
                self.requested.name(),
                self.task.name(),
                self.predicted_cpu_ms,
                gpu_ms,
                self.reason,
                self.hardware
            ),
            None => format!(
                "device={} (requested={}, task={}, reason={}, hw={})",
                self.selected.name(),
                self.requested.name(),
                self.task.name(),
                self.reason,
                self.hardware
            ),
        }
    }
}

/// Minimum predicted GPU speedup over CPU required before `--device auto` leaves CPU.
const AUTO_HYSTERESIS_RATIO: f64 = 1.15;

/// Resolves `--device` (`cpu`, `gpu`, `auto`, `metal`, `cuda`) for `workload` on the host
/// [`HardwareProfile`].
pub fn select_device(
    requested: DeviceChoice,
    workload: &WorkloadProfile,
) -> Result<DeviceDecision, ComputeError> {
    select_device_with_profile(requested, workload, HardwareProfile::detect())
}

/// Pure, testable core of [`select_device`] taking an explicit [`HardwareProfile`].
pub fn select_device_with_profile(
    requested: DeviceChoice,
    workload: &WorkloadProfile,
    hw: &HardwareProfile,
) -> Result<DeviceDecision, ComputeError> {
    let cpu_ms = estimate_cpu_ms(workload, hw);
    let hw_summary = hw.summary();

    match requested {
        DeviceChoice::Cpu => Ok(DeviceDecision {
            requested,
            selected: BackendKind::Cpu,
            task: workload.task,
            hardware: hw_summary,
            predicted_cpu_ms: cpu_ms,
            predicted_gpu_ms: None,
            reason: "explicit_cpu".into(),
        }),

        DeviceChoice::Gpu | DeviceChoice::Metal | DeviceChoice::Cuda => {
            if !workload.gpu_kernel_available {
                if workload.task == TaskKind::SerialOrIo {
                    return Ok(DeviceDecision {
                        requested,
                        selected: BackendKind::Cpu,
                        task: workload.task,
                        hardware: hw_summary,
                        predicted_cpu_ms: cpu_ms,
                        predicted_gpu_ms: None,
                        reason: "command_has_no_gpu_kernel".into(),
                    });
                }
                return Err(ComputeError::NotCompiled(requested.name()));
            }
            let target = match requested {
                DeviceChoice::Metal => {
                    if !GpuRuntime::Metal.compiled() {
                        return Err(ComputeError::NotCompiled("metal"));
                    }
                    BackendKind::Metal
                }
                DeviceChoice::Cuda => {
                    if !GpuRuntime::Cuda.compiled() {
                        return Err(ComputeError::NotCompiled("cuda"));
                    }
                    BackendKind::Cuda
                }
                DeviceChoice::Gpu => match &hw.gpu {
                    Some(g) if !g.software_rasterizer => g.runtime.as_backend_kind(),
                    _ if GpuRuntime::ALL.iter().any(|r| r.compiled()) => BackendKind::Gpu,
                    _ => return Err(ComputeError::NotCompiled("gpu")),
                },
                DeviceChoice::Cpu | DeviceChoice::Auto => unreachable!(),
            };
            let gpu_ms = hw.gpu.as_ref().and_then(|g| estimate_gpu_ms(workload, g));
            Ok(DeviceDecision {
                requested,
                selected: target,
                task: workload.task,
                hardware: hw_summary,
                predicted_cpu_ms: cpu_ms,
                predicted_gpu_ms: gpu_ms,
                reason: format!("explicit_{}", requested.name()),
            })
        }

        DeviceChoice::Auto => {
            if !workload.gpu_kernel_available {
                return Ok(DeviceDecision {
                    requested,
                    selected: BackendKind::Cpu,
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: None,
                    reason: "command_has_no_gpu_kernel".into(),
                });
            }
            let Some(gpu) = &hw.gpu else {
                return Ok(DeviceDecision {
                    requested,
                    selected: BackendKind::Cpu,
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: None,
                    reason: "no_hardware_gpu".into(),
                });
            };
            if gpu.software_rasterizer {
                return Ok(DeviceDecision {
                    requested,
                    selected: BackendKind::Cpu,
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: None,
                    reason: "software_gpu_disqualified".into(),
                });
            }
            if workload.precision == PrecisionClass::F64Strict && !gpu.has_native_fp64 {
                return Ok(DeviceDecision {
                    requested,
                    selected: BackendKind::Cpu,
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: None,
                    reason: "requires_native_fp64".into(),
                });
            }
            let mem_cap = gpu.recommended_working_set_bytes.saturating_mul(3) / 4;
            if mem_cap > 0 && workload.working_set_bytes > mem_cap {
                return Ok(DeviceDecision {
                    requested,
                    selected: BackendKind::Cpu,
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: None,
                    reason: "exceeds_gpu_memory_budget".into(),
                });
            }
            if workload.parallel_width < 64 && workload.task != TaskKind::LayoutRender {
                return Ok(DeviceDecision {
                    requested,
                    selected: BackendKind::Cpu,
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: None,
                    reason: "narrow_parallel_width".into(),
                });
            }
            let Some(gpu_ms) = estimate_gpu_ms(workload, gpu) else {
                return Ok(DeviceDecision {
                    requested,
                    selected: BackendKind::Cpu,
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: None,
                    reason: "precision_unsupported_on_gpu".into(),
                });
            };
            if gpu_ms * AUTO_HYSTERESIS_RATIO < cpu_ms {
                let speedup = cpu_ms / gpu_ms.max(1e-6);
                Ok(DeviceDecision {
                    requested,
                    selected: gpu.runtime.as_backend_kind(),
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: Some(gpu_ms),
                    reason: format!("predicted_gpu_speedup_{speedup:.2}x"),
                })
            } else {
                Ok(DeviceDecision {
                    requested,
                    selected: BackendKind::Cpu,
                    task: workload.task,
                    hardware: hw_summary,
                    predicted_cpu_ms: cpu_ms,
                    predicted_gpu_ms: Some(gpu_ms),
                    reason: "cpu_faster_for_workload".into(),
                })
            }
        }
    }
}

fn estimate_cpu_ms(w: &WorkloadProfile, hw: &HardwareProfile) -> f64 {
    let scale = hw.effective_cpu_scale(w.cpu_threads);
    let rate_gops = match w.precision {
        PrecisionClass::Int32 => hw.cpu_1t_int32_gops * scale,
        PrecisionClass::F32 => hw.cpu_1t_fp32_gflops * scale,
        PrecisionClass::F64Strict
        | PrecisionClass::F64DoubleFloat
        | PrecisionClass::F64MixedRefinement
        | PrecisionClass::F64DenseOzaki => hw.cpu_1t_fp64_gflops * scale,
    };
    let elems = w.elements.max(1) as f64;
    let barriers = w.sync_barriers.max(1) as f64;
    // Narrow widths cannot exploit all CPU threads either.
    let eff_compute = rate_gops * (elems / (elems + scale * 8.0));
    let compute_ms = (elems * w.ops_per_elem_barrier) / (eff_compute.max(1.0) * 1e6);
    let mem_ms = (elems * w.bytes_per_elem_barrier) / (hw.cpu_mem_bw_gbps.max(1.0) * 1e6);
    let rayon_barrier_ms = if scale > 1.0 && elems >= 32.0 {
        0.004
    } else {
        0.0
    };
    barriers * (compute_ms.max(mem_ms) + rayon_barrier_ms)
}

fn estimate_gpu_ms(w: &WorkloadProfile, gpu: &GpuHardware) -> Option<f64> {
    let peak_gops = match w.precision {
        PrecisionClass::Int32 => gpu.int32_gops,
        PrecisionClass::F32 => gpu.fp32_gflops,
        PrecisionClass::F64Strict => {
            if !gpu.has_native_fp64 || gpu.fp64_gflops <= 0.0 {
                return None;
            }
            gpu.fp64_gflops
        }
        PrecisionClass::F64DoubleFloat => {
            if gpu.has_native_fp64 && gpu.fp64_gflops > gpu.df64_gflops {
                gpu.fp64_gflops
            } else {
                gpu.df64_gflops
            }
        }
        PrecisionClass::F64MixedRefinement => gpu.fp32_gflops * 0.72,
        PrecisionClass::F64DenseOzaki => {
            if gpu.has_native_fp64 && gpu.fp64_gflops > gpu.ozaki_fp64_gflops {
                gpu.fp64_gflops
            } else {
                gpu.ozaki_fp64_gflops
            }
        }
    };
    if peak_gops <= 0.0 {
        return None;
    }
    let width = w.parallel_width.max(1) as f64;
    let elems = w.elements.max(1) as f64;
    let barriers = w.sync_barriers.max(1) as f64;
    let occupancy = width / (width + gpu.saturation_width);
    let eff_gops = (peak_gops * occupancy).max(1.0);
    let eff_bw = (gpu.mem_bw_gbps * occupancy.sqrt()).max(1.0);
    let compute_ms = (elems * w.ops_per_elem_barrier) / (eff_gops * 1e6);
    let mem_ms = (elems * w.bytes_per_elem_barrier) / (eff_bw * 1e6);
    let barrier_ms = gpu.barrier_overhead_us * 1e-3;
    let init_ms = if w.gpu_warm { 0.15 } else { gpu.cold_init_ms };
    let xfer_ms = (w.transfer_bytes as f64) / (gpu.xfer_bw_gbps.max(1.0) * 1e6);
    Some(init_ms + xfer_ms + barriers * (compute_ms.max(mem_ms) + barrier_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_apple_m6() -> HardwareProfile {
        HardwareProfile {
            cpu_arch: CpuArch::AppleSilicon,
            logical_cores: 12,
            cpu_1t_fp32_gflops: 120.0,
            cpu_1t_fp64_gflops: 62.0,
            cpu_1t_int32_gops: 95.0,
            cpu_mem_bw_gbps: 150.0,
            gpu: Some(GpuHardware {
                runtime: GpuRuntime::Metal,
                name: "Apple M6".into(),
                unified_memory: true,
                software_rasterizer: false,
                has_native_fp64: false,
                recommended_working_set_bytes: 21u64 << 30,
                fp32_gflops: 4_200.0,
                fp64_gflops: 0.0,
                df64_gflops: 420.0,
                ozaki_fp64_gflops: 300.0,
                int32_gops: 3_600.0,
                mem_bw_gbps: 180.0,
                xfer_bw_gbps: 1_000.0,
                cold_init_ms: 8.0,
                barrier_overhead_us: 6.0,
                saturation_width: 2_048.0,
            }),
        }
    }

    #[test]
    fn device_choice_round_trips() {
        for choice in DeviceChoice::ALL {
            assert_eq!(DeviceChoice::parse(choice.name()), Some(choice));
            assert_eq!(choice.to_string(), choice.name());
        }
        assert_eq!(DeviceChoice::default(), DeviceChoice::Auto);
        assert!(DeviceChoice::Auto.allows_cpu_fallback());
        assert!(!DeviceChoice::Gpu.allows_cpu_fallback());
        assert_eq!(DeviceChoice::parse("AUTO"), Some(DeviceChoice::Auto));
        assert_eq!(DeviceChoice::parse("bogus"), None);
    }

    #[test]
    fn auto_always_falls_back_to_cpu_when_neither_metal_nor_cuda_available() {
        let cpu_only = HardwareProfile {
            cpu_arch: CpuArch::X86Avx2,
            logical_cores: 8,
            cpu_1t_fp32_gflops: 75.0,
            cpu_1t_fp64_gflops: 38.0,
            cpu_1t_int32_gops: 65.0,
            cpu_mem_bw_gbps: 65.0,
            gpu: None,
        };
        let workloads = [
            WorkloadProfile::serial_or_io(0),
            WorkloadProfile::cut_mapping(200_000, 12, 16, 6, 128 << 20, 0, true),
            WorkloadProfile::timing_propagation(
                500_000,
                16,
                4,
                8,
                PrecisionClass::F64DoubleFloat,
                64 << 20,
                0,
                true,
            ),
            WorkloadProfile::fd3d_solve(262_144, 16, 400, 0, true),
            WorkloadProfile::bem3d_solve(2_048, 16, 40, 0, true),
            WorkloadProfile::ir_drop_pcg(250_000, 1_000_000, 500, 0, true),
            WorkloadProfile::electrostatic_place(100_000, 400_000, 300, 0, true),
            WorkloadProfile::spice_batch_dc(131_072, 34, 32, 0, true),
            WorkloadProfile::spice_dense_gemm(4096, 4096, 4096, 0, true),
            WorkloadProfile {
                task: TaskKind::DrcDensity,
                elements: 200_000,
                parallel_width: 200_000,
                sync_barriers: 1,
                ops_per_elem_barrier: 64.0,
                bytes_per_elem_barrier: 64.0,
                transfer_bytes: 16 << 20,
                working_set_bytes: 32 << 20,
                precision: PrecisionClass::Int32,
                gpu_kernel_available: true,
                cpu_threads: 0,
                gpu_warm: false,
            },
            WorkloadProfile {
                task: TaskKind::LvsWl1,
                elements: 100_000,
                parallel_width: 100_000,
                sync_barriers: 12,
                ops_per_elem_barrier: 32.0,
                bytes_per_elem_barrier: 64.0,
                transfer_bytes: 16 << 20,
                working_set_bytes: 32 << 20,
                precision: PrecisionClass::Int32,
                gpu_kernel_available: true,
                cpu_threads: 0,
                gpu_warm: false,
            },
            WorkloadProfile {
                task: TaskKind::LayoutRender,
                elements: 1920 * 1080,
                parallel_width: 1920 * 1080,
                sync_barriers: 30,
                ops_per_elem_barrier: 16.0,
                bytes_per_elem_barrier: 16.0,
                transfer_bytes: 8 << 20,
                working_set_bytes: 64 << 20,
                precision: PrecisionClass::F32,
                gpu_kernel_available: true,
                cpu_threads: 0,
                gpu_warm: false,
            },
            WorkloadProfile {
                task: TaskKind::SimLevelEval,
                elements: 100_000,
                parallel_width: 100_000,
                sync_barriers: 100,
                ops_per_elem_barrier: 8.0,
                bytes_per_elem_barrier: 16.0,
                transfer_bytes: 4 << 20,
                working_set_bytes: 16 << 20,
                precision: PrecisionClass::Int32,
                gpu_kernel_available: true,
                cpu_threads: 0,
                gpu_warm: false,
            },
        ];
        for wl in &workloads {
            let d = select_device_with_profile(DeviceChoice::Auto, wl, &cpu_only)
                .expect("auto must never error when no GPU is available");
            assert_eq!(d.selected, BackendKind::Cpu, "task={:?}", wl.task);
            assert!(
                d.reason == "no_hardware_gpu" || d.reason == "command_has_no_gpu_kernel",
                "unexpected reason {} for {:?}",
                d.reason,
                wl.task
            );
            // Live host probe must also never error under DeviceChoice::Auto regardless of
            // whether Metal/CUDA features or drivers are present.
            let live = select_device(DeviceChoice::Auto, wl)
                .expect("live select_device(Auto) must never fail");
            if HardwareProfile::detect().gpu.is_none() {
                assert_eq!(live.selected, BackendKind::Cpu);
            }
        }

        // Software rasterizer GPU is also disqualified cleanly under auto.
        let mut sw_hw = mock_apple_m6();
        sw_hw.gpu.as_mut().unwrap().software_rasterizer = true;
        let d_sw = select_device_with_profile(
            DeviceChoice::Auto,
            &WorkloadProfile::fd3d_solve(262_144, 16, 400, 0, true),
            &sw_hw,
        )
        .unwrap();
        assert_eq!(d_sw.selected, BackendKind::Cpu);
        assert_eq!(d_sw.reason, "software_gpu_disqualified");
    }

    #[test]
    fn auto_picks_cpu_for_small_and_gpu_for_large_cut_mapping() {
        let hw = mock_apple_m6();
        let small = WorkloadProfile::cut_mapping(500, 20, 8, 4, 1 << 20, 0, true);
        let d_small = select_device_with_profile(DeviceChoice::Auto, &small, &hw).unwrap();
        assert_eq!(d_small.selected, BackendKind::Cpu);

        let large = WorkloadProfile::cut_mapping(120_000, 15, 16, 6, 128 << 20, 0, true);
        let d_large = select_device_with_profile(DeviceChoice::Auto, &large, &hw).unwrap();
        assert_eq!(d_large.selected, BackendKind::Metal);
        assert!(d_large.reason.starts_with("predicted_gpu_speedup_"));
    }

    #[test]
    fn auto_respects_f64_strict_on_metal_and_allows_mixed_refinement() {
        let hw = mock_apple_m6();
        let strict = WorkloadProfile::timing_propagation(
            200_000,
            20,
            4,
            10,
            PrecisionClass::F64Strict,
            64 << 20,
            0,
            true,
        );
        let d_strict = select_device_with_profile(DeviceChoice::Auto, &strict, &hw).unwrap();
        assert_eq!(d_strict.selected, BackendKind::Cpu);
        assert_eq!(d_strict.reason, "requires_native_fp64");

        let fd3d = WorkloadProfile::fd3d_solve(262_144, 16, 400, 0, true);
        let d_fd = select_device_with_profile(DeviceChoice::Auto, &fd3d, &hw).unwrap();
        assert_eq!(d_fd.selected, BackendKind::Metal);
    }

    #[test]
    fn auto_adapts_ozaki_gemm_to_thread_budget() {
        let hw = mock_apple_m6();
        // On Apple M6, 12T native FP64 CPU (~390 GFLOP/s) beats Ozaki-II (~300 GFLOP/s),
        // whereas 1T CPU (~62 GFLOP/s) loses decisively to Ozaki-II Metal GPU!
        let gemm_12t = WorkloadProfile::spice_dense_gemm(2048, 2048, 2048, 12, true);
        let d_12t = select_device_with_profile(DeviceChoice::Auto, &gemm_12t, &hw).unwrap();
        assert_eq!(d_12t.selected, BackendKind::Cpu);

        let gemm_1t = WorkloadProfile::spice_dense_gemm(2048, 2048, 2048, 1, true);
        let d_1t = select_device_with_profile(DeviceChoice::Auto, &gemm_1t, &hw).unwrap();
        assert_eq!(d_1t.selected, BackendKind::Metal);
    }

    #[test]
    fn auto_guards_memory_budget_and_serial_commands() {
        let hw = mock_apple_m6();
        let mut huge = WorkloadProfile::fd3d_solve(262_144, 16, 400, 0, true);
        huge.working_set_bytes = 20u64 << 30;
        let d_huge = select_device_with_profile(DeviceChoice::Auto, &huge, &hw).unwrap();
        assert_eq!(d_huge.selected, BackendKind::Cpu);
        assert_eq!(d_huge.reason, "exceeds_gpu_memory_budget");

        let serial = WorkloadProfile::serial_or_io(0);
        let d_serial = select_device_with_profile(DeviceChoice::Gpu, &serial, &hw).unwrap();
        assert_eq!(d_serial.selected, BackendKind::Cpu);
        assert_eq!(d_serial.reason, "command_has_no_gpu_kernel");
    }
}
