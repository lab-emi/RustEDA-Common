<p align="center">
  <img src="docs/assets/rusteda-common-wordmark.svg" alt="RustEDA Common — Typed arenas, formats &amp; compute" width="360">
</p>

<p align="center">
  <strong>The shared pure-Rust foundation powering the RustEDA RTL-to-GDS ecosystem: generational arena IRs, strict tri-PDK EDA format parsers, daemonless mmap workspaces, and deterministic SoA/CSR compute kernels.</strong><br>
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

**RustEDA Common** is the single pinned foundation crate suite shared across the **RustEDA** open-source chip-design ecosystem — directly consumed by **[RustSys](https://github.com/lab-emi/RustSys)** (synthesis/lint/LEC), **[RustSTA](https://github.com/lab-emi/RustSTA)** (static timing & power), **[RustROAD](https://github.com/lab-emi/RustROAD)** (in-memory physical resizer), **[RustSRAM](https://github.com/lab-emi/RustSRAM)** (3-PDK memory compiler), and the unified **`RustEDA` CLI, zero-Python flow executor, and Studio workbench**.

Instead of duplicating brittle text parsers or coupling tools via ad-hoc Tcl/Python glue, `RustEDA-Common` enforces the suite's clean-room architecture at the crate boundary: **zero `Rc<RefCell<T>>` graphs**, per-database string interning, **zero background daemons**, deterministic `f64` compute primitives, and explicit resource limits.

| Crate | Responsibility | Key Contracts & Supported Formats |
| --- | --- | --- |
| **`rusteda-core`** | Generational arena IRs (`InstId`, `NetId`, `PinId`, `CellId`) & per-DB `SymbolInterner` | Zero global mutable state; strict separation of mutable IR from read-only compute views |
| **`rusteda-formats`** | Strict EDA parsers with zero silent ignores | Verilog, SystemVerilog, Liberty (`.lib` NLDM 1D–3D), SDC, SPEF (`.spef.gz`), BLIF, AIGER across `SKY130A`, `IHP SG13G2`, and `GF180MCU D` |
| **`rusteda-workspace`** | Daemonless revisioned disk workspaces (`workspace.lock`, `memmap2` `.rbin` side-tables) | `--base-rev` optimistic concurrency (`REVISION_CONFLICT`); shared zero-copy concurrent reads for CLI, agents & Studio |
| **`rusteda-compute`** | Contiguous SoA/CSR batch compute buffers (`cpu_ref` Rayon first, optional native CUDA / Metal) | Deterministic `f64` RC charge fitting, Elmore/effective-capacitance kernels & level-parallel timing propagation |
| **`rusteda-cli-common`** | Unified `rusteda.v1` JSON envelope, shell-safe handles (`rev1`, `path1`, `sel1`), coded errors | Structured machine-readable CLI contracts with explicit scope telemetry (`corner`, `wire_model`, `unconstrained`) |

## Role in the 11-Module RustEDA Ecosystem

`RustEDA-Common` compiles directly into the RustEDA engines and CLI/flow runner, providing shared SPEF deduplication, compact generational arenas, and zero-copy `.rbin` mmap side-tables that help power:

- **33.8×–47.4×** RTL synthesis speedup (`RustSys` vs `Yosys + ABC`, `6.6×` less RAM) + native SV-2017, `lint`, and SAT/IC3 `lec`
- **2.0×** multi-corner static timing speedup (`RustSTA` vs `OpenSTA`, `12.6%–29.5%` less RAM, `≤ 0.27 ps` parity) + `3.04×–3.15×` incremental resizer loops (`Arc<TimingLib>`)
- **3.55×–8.39×** paired end-to-end RTL-to-GDS speedups over LibreLane 3.0.17 across `IHP SG13G2`, `SKY130A`, and `GF180MCU D`, plus zero-Python declarative flows (`rusteda.design.v1`) verified with `0` false negatives across 9 external referees

See the [RustEDA Ecosystem & Benchmarks](https://lab-emi.github.io/RustEDA/benchmarks/) for complete receipts and methodology.

## Quick Start

```sh
# Test all five foundation crates (or via superproject: ./dev test RustEDA-Common)
cargo test --workspace

# Verify exact pin alignment across RustSys, RustSTA, RustROAD, RustSRAM, and RustEDA apps
./dev shared
```

## Specifications & Contracts

- [Core Models & Netlist IR](docs/specs/core/README.md) · [Workspace & Binary Tables](docs/specs/workspace/README.md) · [Compute Kernels](docs/specs/compute/README.md)
- [Verilog](docs/specs/verilog/verilog.md) · [Liberty](docs/specs/liberty/liberty.md) · [SDC](docs/specs/sdc/sdc.md) · [SPEF & Connectivity CLI](docs/specs/rusteda-cli/README.md)

## Scope & Current Limits

- **Pin-exact consumption**: Downstream repositories pin one exact Git commit revision in `Cargo.toml` / `Cargo.lock` (verified by `./dev shared` and `verification/shared.sha256`) rather than floating branches.
- **CPU baseline vs GPU experiments**: Deterministic pure-Rust `cpu_ref` is the production baseline; experimental CUDA crossing-query prototypes live on separate branches and are not qualified for RTL-to-GDS signoff.
- **Zero Python or GUI dependencies**: Foundation crates remain 100% pure Rust.

## License

Apache-2.0 — see [LICENSE](LICENSE).
