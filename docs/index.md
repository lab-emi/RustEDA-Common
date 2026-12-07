---
title: RustEDA Common — Shared Pure-Rust EDA Foundation
description: Generational arena netlist IRs, strict Verilog/Liberty/SDC/SPEF parsers, daemonless mmap .rbin workspaces, CPU/Metal/CUDA compute kernels, and unified --device auto scheduling powering the RustEDA ecosystem.
---

# RustEDA Common

Shared generational arena IRs, strict tri-PDK EDA format parsers, daemonless memory-mapped workspaces, CPU/Metal/CUDA SoA/CSR compute kernels, task- and hardware-aware `--device auto` scheduling, and unified `rusteda.v1` JSON CLI contracts powering the entire 11-module [RustEDA](https://lab-emi.github.io/RustEDA/) suite.

[All RustEDA modules](https://lab-emi.github.io/RustEDA/) · [Shared workflow](https://lab-emi.github.io/RustEDA/shared-foundation/) · [Development status](development-status.md)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/rusteda-common-banner.svg">
  <img src="assets/rusteda-common-banner.gif" alt="RustEDA Common architecture: standard EDA formats parsed into generational arenas, mmap workspace revisions, and contiguous SoA/CSR compute views" width="1200">
</picture>

## Crate Map

| Crate | Role | Specification |
| --- | --- | --- |
| `rusteda-core` | Generational arenas (`InstId`, `NetId`, `PinId`, `CellId`) & per-DB interning | [Core specs](specs/core/README.md) |
| `rusteda-formats` | Strict Verilog, Liberty (NLDM 1D–3D), SDC, SPEF, BLIF, AIGER parsers (`SKY130A`, `IHP SG13G2`, `GF180MCU D`) | [Verilog](specs/verilog/verilog.md) · [Liberty](specs/liberty/liberty.md) · [SDC](specs/sdc/sdc.md) |
| `rusteda-workspace` | Daemonless `workspace.lock`, `--base-rev` guard & `memmap2` `.rbin` tables | [Workspace specs](specs/workspace/README.md) |
| `rusteda-compute` | CPU/Metal/CUDA SoA/CSR compute kernels, shared EDA linear-algebra shaders & 6D `--device auto` scheduler | [Compute specs](specs/compute/README.md) |
| `rusteda-cli-common` | Unified `--device`/`--threads`/`--format`/`--progress` CLI options, `rusteda.v1` JSON envelope & coded diagnostics | [CLI specs](specs/rusteda-cli/README.md) |

## Architectural Guarantees

- **No `Rc<RefCell<T>>` graphs or global state**: Every netlist database owns its generational arena and string interner.
- **Zero-daemon concurrency**: Concurrent read-only queries (`RustEDA Studio`, AI agents, inspection CLIs) memory-map committed `.rbin` snapshots without blocking writers; every mutating command requires `--base-rev` and emits `REVISION_CONFLICT` on stale state.
- **Safe `--device auto` default & honest GPU dispatch**: Every RustEDA CLI defaults to `--device auto` (honoring `$RUSTEDA_DEVICE`) and transparently keeps small/medium latency-bound stages (such as all four full-chip E2E RTL-to-GDS flows on Apple M6: **0% GPU / 100% CPU**, byte-identical GDS/SPEF SHA-256) on deterministic multi-core CPU while automatically engaging Metal/CUDA on large parallel kernels (`RustSpice` Ozaki-II & DF64 batch DC, `RustROAD` ≥250k-node IR-drop, `RustRCX` 3D-FD/3D-BEM, `RustLayout` interactive `wgpu`, large flat `RustLVS`/resident `RustSTA`).
- **Pin-exact downstream convergence**: Enforced across all engine submodules and `apps/` via `./dev shared`.
