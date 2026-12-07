<p align="center">
  <img src="docs/assets/rusteda-common-wordmark.svg" alt="RustEDA Common — Typed arenas, formats &amp; compute" width="360">
</p>

<p align="center">
  <strong>The shared pure-Rust foundation powering the RustEDA RTL-to-GDS ecosystem: generational arena IRs, strict tri-PDK EDA format parsers, daemonless mmap workspaces, and CPU/Metal/CUDA compute kernels with task- and hardware-aware <code>--device auto</code> scheduling.</strong><br>
  <a href="https://lab-emi.github.io/RustEDA/modules/rusteda-common/">Documentation</a> ·
  <a href="https://github.com/lab-emi/RustEDA">RustEDA Suite</a> ·
  <a href="https://lab-emi.github.io/RustEDA/shared-foundation/">Shared Workflow</a> ·
  <a href="https://lab-emi.github.io/RustEDA/benchmarks/">Benchmarks</a> ·
  <a href="docs/development-status.md">Development Status</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/rusteda-common-banner.svg">
  <img src="docs/assets/rusteda-common-banner.gif" alt="RustEDA Common architecture: standard EDA formats parsed into generational arenas, mmap workspace revisions, and contiguous SoA/CSR compute views" width="1200">
</picture>

## What Is RustEDA Common?

**RustEDA Common** is the single pinned foundation crate suite shared across the **RustEDA** open-source chip-design ecosystem — directly consumed by **all 10 engine submodules** (**[RustSys](https://github.com/lab-emi/RustSys)**, **[RustSTA](https://github.com/lab-emi/RustSTA)**, **[RustROAD](https://github.com/lab-emi/RustROAD)**, **[RustRCX](https://github.com/lab-emi/RustRCX)**, **[RustDRC](https://github.com/lab-emi/RustDRC)**, **[RustLVS](https://github.com/lab-emi/RustLVS)**, **[RustLayout](https://github.com/lab-emi/RustLayout)**, **[RustSpice](https://github.com/lab-emi/RustSpice)**, **[RustSim](https://github.com/lab-emi/RustSim)**, **[RustSRAM](https://github.com/lab-emi/RustSRAM)**) and the unified **`RustEDA` CLI, zero-Python flow executor, and Studio workbench**.

Instead of duplicating brittle text parsers or coupling tools via ad-hoc Tcl/Python glue, `RustEDA-Common` enforces the suite's clean-room architecture at the crate boundary: **zero `Rc<RefCell<T>>` graphs**, per-database string interning, **zero background daemons**, unified `--device <auto|cpu|gpu|metal|cuda>` scheduling (defaulting to `auto` with guaranteed CPU fallback when neither Metal nor CUDA is available), deterministic `f64` compute primitives, and explicit resource limits.

| Crate | Responsibility | Key Contracts & Supported Formats |
| --- | --- | --- |
| **`rusteda-core`** | Generational arena IRs (`InstId`, `NetId`, `PinId`, `CellId`) & per-DB `SymbolInterner` | Zero global mutable state; strict separation of mutable IR from read-only compute views |
| **`rusteda-formats`** | Strict EDA parsers with zero silent ignores | Verilog, SystemVerilog, Liberty (`.lib` NLDM 1D–3D), SDC, SPEF (`.spef.gz`), BLIF, AIGER across `SKY130A`, `IHP SG13G2`, and `GF180MCU D` |
| **`rusteda-workspace`** | Daemonless revisioned disk workspaces (`workspace.lock`, `memmap2` `.rbin` side-tables) | `--base-rev` optimistic concurrency (`REVISION_CONFLICT`); shared zero-copy concurrent reads for CLI, agents & Studio |
| **`rusteda-compute`** | Contiguous SoA/CSR compute kernels (`cpu` Rayon baseline, zero-dependency Apple Metal FFI & native CUDA), shared sparse/EDA kernels & 6D `--device auto` scheduler | `DeviceChoice` (`auto` default, `$RUSTEDA_DEVICE`), `HardwareProfile` × `WorkloadProfile` roofline/occupancy/VRAM/cold-start model, guaranteed CPU fallback under `auto` |
| **`rusteda-cli-common`** | Unified `rusteda.v1` JSON envelope, `--device`/`--threads`/`--format`/`--progress` CLI contract, shell-safe handles (`rev1`, `path1`, `sel1`) & coded errors | Structured machine-readable CLI contracts with explicit scope & device-selection telemetry across all 11 binaries |

## Smart `--device auto` Scheduling & Guaranteed CPU Fallback

Every RustEDA binary exposes the unified `--device <auto|cpu|gpu|metal|cuda>` flag (default: `auto`, honoring `$RUSTEDA_DEVICE`) backed by `rusteda_compute::device`:

- **Hardware × Workload Roofline Model**: `select_device_with_profile` combines cached host telemetry (`HardwareProfile`: CPU architecture & effective thread scaling, Metal/CUDA availability, UMA zero-copy vs discrete PCIe, native FP64 / DF64 / Ozaki-II throughput, cold-start & barrier latency) with EDA task descriptors (`WorkloadProfile` covering 12+ `TaskKind`s: cut mapping, timing propagation, 3D-FD/3D-BEM RCX, IR-drop PCG, WA placement, batched SPICE DC, Ozaki-II dense GEMM, DRC density, LVS 1-WL, layout rasterization, level-parallel simulation).
- **Guardrails & Hysteresis**: Enforces a 75% recommended GPU working-set cap, rejects software rasterizers, accounts for cold initialization vs warm contexts, and applies a `1.15×` hysteresis threshold so small/latency-bound jobs stay on CPU while large parallel workloads automatically engage Metal or CUDA.
- **Triple-Layer Safe Fallback**: Under `--device auto`, missing GPU build features (`--no-default-features`), missing hardware/drivers (`libcuda`/`libnvrtc` or Metal queue probes wrapped in `catch_unwind`), or runtime GPU errors transparently fall back to deterministic pure-Rust CPU execution. Explicit `--device gpu|metal|cuda` fails fast with structured `ComputeError` / `BACKEND_UNAVAILABLE` (`A0501`).

## Role in the 11-Module RustEDA Ecosystem

`RustEDA-Common` compiles directly into every RustEDA engine and the CLI/flow runner, providing shared SPEF deduplication, compact generational arenas, zero-copy `.rbin` mmap side-tables, zero-dependency Metal/CUDA kernels, and the unified CLI contract that power (all measured same-host on **Apple M6**, 12 cores, 32 GiB UMA):

- **21.8×–29.1×** same-host end-to-end RTL-to-GDS + signoff speedups (`8.83–19.72 s` vs `238.5–521.7 s` native arm64 OpenROAD 26Q4 + Yosys + OpenSTA + KLayout deep + Magic + Netgen, **`0% GPU / 100% CPU`** verified byte-identical between `--device auto` and `--device cpu`, `1.14×–1.56×` less peak RAM, zero Python)
- **1.03×–4.00×** multi-design RTL synthesis speedup (`RustSys` vs native `Yosys 0.71 + ABC`, `0% GPU` in-flow; up to **`13.9×–17.3×`** on standalone `abc` tech-map kernels) + native SV-2017, `lint`, and SAT/IC3 `lec`
- **1.70×–2.30×** multi-corner static timing speedup (`RustSTA` vs native `OpenSTA 3.2.0`, `0% GPU` in-flow, `≤ 0.27 ps` parity) + `3.04×–3.15×` incremental resizer loops (`Arc<TimingLib>`)
- **Explicit standalone / large-scale Apple M6 Metal GPU acceleration**: **672.0 GFLOP/s** Ozaki-II FP64 DGEMM (`1.81×` vs 12T) & **1.56M corners/s** DF64 batched DC (`2.64×` vs 12T) in `RustSpice`, **3.30×** vs 12T (**4.02×** vs 2T) Metal CSR-PCG IR-drop on 250k-node PDNs in `RustROAD`, **2.0×** 3D-FD & **1.42×** 3D-BEM in `RustRCX`, **120–400+ FPS** (`4.68×` vs 12T) rendering in `RustLayout`, `1.19×` 722k resident STA kernel in `RustSTA`, and `1.09×` 36k flat 1-WL in `RustLVS`

See the [RustEDA Ecosystem & Benchmarks](https://lab-emi.github.io/RustEDA/benchmarks/) for complete Apple M6 same-host receipts and GPU audit.

## Quick Start

```sh
# Test all five foundation crates (or via superproject: ./dev test RustEDA-Common)
cargo test --workspace

# Verify CPU-only, Metal, and CUDA feature matrices (including safe CPU fallback under auto)
cargo test -p rusteda-compute --no-default-features
cargo test -p rusteda-compute --features metal
cargo test -p rusteda-compute --features cuda

# Verify exact pin alignment across RustSys, RustSTA, and RustEDA apps
./dev shared
```

## Specifications & Contracts

- [Core Models & Netlist IR](docs/specs/core/README.md) · [Workspace & Binary Tables](docs/specs/workspace/README.md) · [Compute Kernels & Device Scheduler](docs/specs/compute/README.md)
- [Verilog](docs/specs/verilog/verilog.md) · [Liberty](docs/specs/liberty/liberty.md) · [SDC](docs/specs/sdc/sdc.md) · [SPEF & Connectivity CLI](docs/specs/rusteda-cli/README.md)

## Scope & Current Limits

- **Pin-exact consumption**: Downstream repositories pin one exact Git commit revision in `Cargo.toml` / `Cargo.lock` (verified by `./dev shared` and `verification/shared.sha256`) rather than floating branches.
- **CPU baseline & GPU acceleration**: Deterministic pure-Rust CPU execution remains the authoritative reference for every kernel. Metal kernels are verified live on Apple Silicon (`macOS arm64`); CUDA kernels compile and test fallback cleanly everywhere and require an NVIDIA GPU + driver/NVRTC at runtime.
- **Zero Python or GUI dependencies**: Foundation crates remain 100% pure Rust (Apple Metal binds directly via macOS Objective-C FFI with zero third-party Metal crates).

## License

Apache-2.0 — see [LICENSE](LICENSE).
