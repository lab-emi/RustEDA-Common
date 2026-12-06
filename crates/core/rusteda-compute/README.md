# rusteda-compute

Compute tasks, GPU runtimes, and workload-aware device scheduling of the RustEDA tools
(`docs/specs/compute/`, COMPUTE-REQ-0001 to COMPUTE-REQ-0029 and COMPUTE-REQ-0101 to
COMPUTE-REQ-0106). Every task sits behind a coarse-grained trait with a pure Rust CPU backend
(always compiled and authoritative) and native GPU backends (`metal` on Apple Silicon macOS,
`cuda` on NVIDIA GPUs) checked for consistency with CPU. All `unsafe` code in this crate is
confined to the GPU glue modules (`cuda`, `metal`, `timing::cuda`, `timing::metal`, `cut::cuda`,
`cut::metal`, `linalg::metal`), each block with its `// SAFETY:` justification.

- `device`: unified `DeviceChoice` (`auto` default, `cpu`, `gpu`, `metal`, `cuda`, honoring
  `$RUSTEDA_DEVICE`), cached `HardwareProfile` probing (with `catch_unwind` guards for missing
  Metal queues or `libcuda`/`libnvrtc`), `WorkloadProfile` across 12+ EDA `TaskKind`s, and the
  6-dimensional roofline/occupancy/VRAM/cold-start/hysteresis (`1.15×`) cost model. Under `auto`,
  unavailable or uncompiled GPU backends always fall back cleanly to CPU.
- `cut` (`docs/specs/compute/README.md`, COMPUTE-REQ-0101 to COMPUTE-REQ-0106): priority-cut
  enumeration and selection (`cut::Session`, `CutPassProblem`) on the `cpu`, `metal`, and `cuda`
  backends with bit-exact 32-bit integer arithmetic across backends.
- `timing` (`docs/specs/compute/timing.md`, COMPUTE-REQ-0010 to COMPUTE-REQ-0029): levelized
  arrival, transition and predecessor propagation (`TimingPropagationBackend`, `TimingSession`,
  `timing_backend`, `prewarm`) on the `cpu` (`f64`), `metal` (DF64 & `f32`), and `cuda` (`f64`
  bit-identical to `cpu`, and opt-in `f32`) backends.
- `linalg` (feature `metal`): shared Apple Silicon Metal kernels (`linalg.metal`,
  `eda_kernels.metal`) powering CSR-PCG SpMV/axpby/dot, batched 3D-FD/3D-BEM matvec, WA placement
  wirelength, exact `u64` sliding-window DRC density, and 1-WL LVS color refinement.
- `BackendKind` (`cpu`, `cuda`, `metal`, `gpu`), `Precision` (`f64`, `f32`), `DeviceDecision`, and
  `ComputeError` (mapped to `rusteda.v1` envelope codes and diagnostics `A0501` to `A0506`;
  COMPUTE-REQ-0005, COMPUTE-REQ-0025).
- `GpuRuntime`, `GpuTask`, `dispatch` and `prepare`: GPU runtime selection and per-process device
  self-test for engine kernels (COMPUTE-REQ-0001, COMPUTE-REQ-0003).
- `metal` (feature `metal`): zero-dependency macOS Objective-C FFI Metal device layer opening the
  default UMA device once per process, compiling embedded MSL kernels once per process, and using
  zero-copy `MTLResourceStorageModeShared` buffers.
- `cuda` (feature `cuda`): CUDA device layer opening the default device once per process, compiling
  CUDA C kernels with NVRTC (cached per source and option list), allocating device and page-locked
  host buffers, and launching kernels through the CUDA driver API (COMPUTE-REQ-0002,
  COMPUTE-REQ-0004). The CUDA driver and NVRTC libraries are loaded at run time; builds need no
  CUDA toolkit.
