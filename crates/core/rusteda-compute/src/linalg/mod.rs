// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! GPU-accelerated numerical linear-algebra and physics kernels shared across RustEDA engines:
//!
//! - [`fd3d_multi_rhs_pcg`]: 3D 7-point finite-volume Laplace multi-RHS Jacobi-PCG using
//!   mixed-precision iterative refinement (batched FP32 Metal GPU inner PCG with zero host sync
//!   between iterations + exact `f64` outer defect correction) for `RustRCX` `3d-fd`.
//! - [`csr_pcg_solve`]: General symmetric positive-definite CSR Jacobi-PCG with mixed-precision
//!   iterative refinement to `1e-12` `f64` accuracy for `RustROAD` IR-drop and quadratic placement.
//! - [`dense_matvec_batch`]: Tiled dense matrix-matrix/vector product `Y = A * X` for `RustRCX`
//!   `3d-bem` multi-RHS GMRES.
//! - [`dct2d_poisson_solve`]: Separable 2D DCT-II Poisson solver for `RustROAD` electrostatic
//!   global placement.
//!
//! Every routine also exposes an authoritative `f64` CPU reference implementation and is verified
//! against it in unit tests.

use rayon::prelude::*;

use crate::ComputeError;

pub mod eda_kernels;
pub use eda_kernels::{
    dct2d_poisson_cpu, dct2d_poisson_solve, density_windows_exact_u64,
    density_windows_exact_u64_cpu, wa_wirelength_cpu, wa_wirelength_eval, wl1_color_refinement,
    wl1_color_refinement_cpu,
};

/// Inputs describing a 3D graded-grid 7-point finite-volume Laplace operator `A`:
///
/// For every free grid node `(ix, iy, iz)` with linear index `id = iz * nx * ny + iy * nx + ix`:
/// `(A x)[id] = diag[id] * x[id] - wx[id] * x[id+1] - wx[id-1] * x[id-1]
///              - wy[id] * x[id+nx] - wy[id-nx] * x[id-nx]
///              - wz[id] * x[id+nxy] - wz[id-nxy] * x[id-nxy]`
/// where Dirichlet (fixed) nodes have `is_free[id] == 0` and `x[id] == 0`.
#[derive(Debug)]
pub struct Fd3dGrid<'a> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Face conductance between `ix` and `ix + 1` (length `nx * ny * nz`).
    pub wx: &'a [f64],
    /// Face conductance between `iy` and `iy + 1` (length `nx * ny * nz`).
    pub wy: &'a [f64],
    /// Face conductance between `iz` and `iz + 1` (length `nx * ny * nz`).
    pub wz: &'a [f64],
    /// Diagonal entry `diag[id]` for free nodes, `0.0` for Dirichlet/inactive nodes.
    pub diag: &'a [f64],
    /// `1` if grid node is free, `0` if Dirichlet/fixed.
    pub is_free: &'a [u8],
}

/// Output of [`fd3d_multi_rhs_pcg`].
#[derive(Debug, Clone)]
pub struct Fd3dMultiRhsResult {
    /// Flattened solutions `[rhs_idx * n_grid + id]`.
    pub solutions: Vec<f64>,
    /// Total inner PCG iterations across all outer refinement rounds.
    pub total_iters: usize,
    /// Worst relative residual `||b - A x||_2 / ||b||_2` across all RHS vectors.
    pub max_rel_residual: f64,
    /// True if every RHS converged within `tol`.
    pub converged: bool,
}

/// Output of [`csr_pcg_solve`].
#[derive(Debug, Clone)]
pub struct CsrPcgResult {
    pub x: Vec<f64>,
    pub iters: usize,
    pub rel_residual: f64,
    pub converged: bool,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn fd3d_spmv_cpu_into(grid: &Fd3dGrid<'_>, x: &[f64], out: &mut [f64]) {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let nxy = nx * ny;
    let wx = grid.wx;
    let wy = grid.wy;
    let wz = grid.wz;
    let diag = grid.diag;
    let is_free = grid.is_free;

    out.par_chunks_mut(nxy).enumerate().for_each(|(iz, slice)| {
        let z_off = iz * nxy;
        for iy in 0..ny {
            let y_off = z_off + iy * nx;
            for ix in 0..nx {
                let id = y_off + ix;
                if is_free[id] == 0 {
                    slice[iy * nx + ix] = 0.0;
                    continue;
                }
                let mut acc = diag[id] * x[id];
                if ix > 0 && is_free[id - 1] != 0 {
                    acc -= wx[id - 1] * x[id - 1];
                }
                if ix + 1 < nx && is_free[id + 1] != 0 {
                    acc -= wx[id] * x[id + 1];
                }
                if iy > 0 && is_free[id - nx] != 0 {
                    acc -= wy[id - nx] * x[id - nx];
                }
                if iy + 1 < ny && is_free[id + nx] != 0 {
                    acc -= wy[id] * x[id + nx];
                }
                if iz > 0 && is_free[id - nxy] != 0 {
                    acc -= wz[id - nxy] * x[id - nxy];
                }
                if iz + 1 < nz && is_free[id + nxy] != 0 {
                    acc -= wz[id] * x[id + nxy];
                }
                slice[iy * nx + ix] = acc;
            }
        }
    });
}

fn csr_spmv_cpu_into(row_ptr: &[u32], col_idx: &[u32], vals: &[f64], x: &[f64], out: &mut [f64]) {
    out.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let start = row_ptr[i] as usize;
        let end = row_ptr[i + 1] as usize;
        let mut acc = 0.0f64;
        for idx in start..end {
            acc += vals[idx] * x[col_idx[idx] as usize];
        }
        *dst = acc;
    });
}

/// CPU reference multi-RHS 3D finite-volume Jacobi-PCG solver (`f64`).
pub fn fd3d_multi_rhs_pcg_cpu(
    grid: &Fd3dGrid<'_>,
    rhs_list: &[Vec<f64>],
    tol: f64,
    max_iters: usize,
) -> Result<Fd3dMultiRhsResult, ComputeError> {
    let n = grid.nx * grid.ny * grid.nz;
    let n_rhs = rhs_list.len();
    if grid.wx.len() != n
        || grid.wy.len() != n
        || grid.wz.len() != n
        || grid.diag.len() != n
        || grid.is_free.len() != n
    {
        return Err(ComputeError::Invalid(
            "fd3d grid slice length mismatch".into(),
        ));
    }
    let inv_diag: Vec<f64> = (0..n)
        .map(|i| {
            if grid.is_free[i] != 0 && grid.diag[i] > 0.0 {
                1.0 / grid.diag[i]
            } else {
                0.0
            }
        })
        .collect();

    let per_rhs: Vec<(Vec<f64>, usize, f64, bool)> = rhs_list
        .par_iter()
        .map(|b| {
            let mut x = vec![0.0f64; n];
            let mut r = b.clone();
            let b_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            if b_norm <= 1e-30 {
                return (x, 0, 0.0, true);
            }
            let mut z = vec![0.0f64; n];
            let mut rz = 0.0f64;
            for i in 0..n {
                let zi = r[i] * inv_diag[i];
                z[i] = zi;
                rz += r[i] * zi;
            }
            let mut p = z.clone();
            let mut ap = vec![0.0f64; n];
            let mut iters = 0usize;
            let mut rel = 1.0f64;
            let nx = grid.nx;
            let ny = grid.ny;
            let nz = grid.nz;
            let nxy = nx * ny;
            for iter in 0..max_iters {
                iters = iter + 1;
                let mut pap = 0.0f64;
                for iz in 0..nz {
                    let z_off = iz * nxy;
                    for iy in 0..ny {
                        let y_off = z_off + iy * nx;
                        for ix in 0..nx {
                            let id = y_off + ix;
                            if grid.is_free[id] == 0 {
                                ap[id] = 0.0;
                                continue;
                            }
                            let mut acc = grid.diag[id] * p[id];
                            if ix > 0 && grid.is_free[id - 1] != 0 {
                                acc -= grid.wx[id - 1] * p[id - 1];
                            }
                            if ix + 1 < nx && grid.is_free[id + 1] != 0 {
                                acc -= grid.wx[id] * p[id + 1];
                            }
                            if iy > 0 && grid.is_free[id - nx] != 0 {
                                acc -= grid.wy[id - nx] * p[id - nx];
                            }
                            if iy + 1 < ny && grid.is_free[id + nx] != 0 {
                                acc -= grid.wy[id] * p[id + nx];
                            }
                            if iz > 0 && grid.is_free[id - nxy] != 0 {
                                acc -= grid.wz[id - nxy] * p[id - nxy];
                            }
                            if iz + 1 < nz && grid.is_free[id + nxy] != 0 {
                                acc -= grid.wz[id] * p[id + nxy];
                            }
                            ap[id] = acc;
                            pap += p[id] * acc;
                        }
                    }
                }
                if pap <= 1e-30 {
                    break;
                }
                let alpha = rz / pap;
                let mut r_sq = 0.0f64;
                let mut rz_new = 0.0f64;
                for i in 0..n {
                    x[i] += alpha * p[i];
                    let ri = r[i] - alpha * ap[i];
                    r[i] = ri;
                    r_sq += ri * ri;
                    let zi = ri * inv_diag[i];
                    z[i] = zi;
                    rz_new += ri * zi;
                }
                rel = r_sq.sqrt() / b_norm;
                if rel <= tol {
                    return (x, iters, rel, true);
                }
                if rz.abs() <= 1e-30 {
                    break;
                }
                let beta = rz_new / rz;
                for i in 0..n {
                    p[i] = z[i] + beta * p[i];
                }
                rz = rz_new;
            }
            (x, iters, rel, rel <= tol)
        })
        .collect();

    let mut solutions = Vec::with_capacity(n * n_rhs);
    let mut total_iters = 0usize;
    let mut max_rel = 0.0f64;
    let mut converged = true;
    for (sol, it, rel, ok) in per_rhs {
        solutions.extend_from_slice(&sol);
        total_iters = total_iters.max(it);
        max_rel = max_rel.max(rel);
        converged &= ok;
    }
    Ok(Fd3dMultiRhsResult {
        solutions,
        total_iters,
        max_rel_residual: max_rel,
        converged,
    })
}

/// CPU reference CSR Jacobi-PCG solver (`f64`).
pub fn csr_pcg_solve_cpu(
    row_ptr: &[u32],
    col_idx: &[u32],
    vals: &[f64],
    inv_diag: &[f64],
    rhs: &[f64],
    tol: f64,
    max_iters: usize,
) -> Result<CsrPcgResult, ComputeError> {
    let n = rhs.len();
    if row_ptr.len() != n + 1 || inv_diag.len() != n || col_idx.len() != vals.len() {
        return Err(ComputeError::Invalid("CSR dimensions mismatch".into()));
    }
    let mut x = vec![0.0f64; n];
    let mut r = rhs.to_vec();
    let b_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
    if b_norm <= 1e-30 {
        return Ok(CsrPcgResult {
            x,
            iters: 0,
            rel_residual: 0.0,
            converged: true,
        });
    }
    let mut z: Vec<f64> = (0..n).map(|i| r[i] * inv_diag[i]).collect();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let mut p = z.clone();
    let mut ap = vec![0.0f64; n];
    let mut rel = 1.0f64;
    let mut iters = 0usize;

    for iter in 0..max_iters {
        iters = iter + 1;
        csr_spmv_cpu_into(row_ptr, col_idx, vals, &p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap <= 1e-30 {
            break;
        }
        let alpha = rz / pap;
        let mut r_sq = 0.0f64;
        let mut rz_new = 0.0f64;
        for i in 0..n {
            x[i] += alpha * p[i];
            let ri = r[i] - alpha * ap[i];
            r[i] = ri;
            r_sq += ri * ri;
            let zi = ri * inv_diag[i];
            z[i] = zi;
            rz_new += ri * zi;
        }
        rel = r_sq.sqrt() / b_norm;
        if rel <= tol {
            return Ok(CsrPcgResult {
                x,
                iters,
                rel_residual: rel,
                converged: true,
            });
        }
        if rz.abs() <= 1e-30 {
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    Ok(CsrPcgResult {
        x,
        iters,
        rel_residual: rel,
        converged: rel <= tol,
    })
}

/// CPU reference batched dense matrix-matrix product `Y = A * X` where `A` is `m × k` row-major
/// and `X` is `k × n_cols` row-major, returning `m × n_cols` row-major.
pub fn dense_matvec_batch_cpu(
    a_row_major: &[f64],
    x_row_major: &[f64],
    m: usize,
    k: usize,
    n_cols: usize,
) -> Result<Vec<f64>, ComputeError> {
    if a_row_major.len() != m * k || x_row_major.len() != k * n_cols {
        return Err(ComputeError::Invalid(
            "dense_matvec_batch shape mismatch".into(),
        ));
    }
    let mut y = vec![0.0f64; m * n_cols];
    y.par_chunks_mut(n_cols).enumerate().for_each(|(i, y_row)| {
        let a_row = &a_row_major[i * k..(i + 1) * k];
        for (kk, &aik) in a_row.iter().enumerate() {
            let x_row = &x_row_major[kk * n_cols..(kk + 1) * n_cols];
            for j in 0..n_cols {
                y_row[j] += aik * x_row[j];
            }
        }
    });
    Ok(y)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;

/// Solves a 3D 7-point FVM Laplace multi-RHS problem on Metal GPU (when `use_gpu` and compiled
/// with `metal` on macOS) or CPU `f64` reference.
pub fn fd3d_multi_rhs_pcg(
    grid: &Fd3dGrid<'_>,
    rhs_list: &[Vec<f64>],
    tol: f64,
    max_iters: usize,
    use_gpu: bool,
) -> Result<Fd3dMultiRhsResult, ComputeError> {
    if use_gpu {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            return metal::fd3d_multi_rhs_pcg_metal(grid, rhs_list, tol, max_iters);
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            return Err(ComputeError::NotCompiled("metal"));
        }
    }
    fd3d_multi_rhs_pcg_cpu(grid, rhs_list, tol, max_iters)
}

/// Solves a symmetric positive-definite CSR linear system via Jacobi-PCG on Metal GPU (mixed
/// precision iterative refinement to `tol`) or CPU `f64` reference.
pub fn csr_pcg_solve(
    row_ptr: &[u32],
    col_idx: &[u32],
    vals: &[f64],
    inv_diag: &[f64],
    rhs: &[f64],
    tol: f64,
    max_iters: usize,
    use_gpu: bool,
) -> Result<CsrPcgResult, ComputeError> {
    if use_gpu {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            return metal::csr_pcg_solve_metal(
                row_ptr, col_idx, vals, inv_diag, rhs, tol, max_iters,
            );
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            return Err(ComputeError::NotCompiled("metal"));
        }
    }
    csr_pcg_solve_cpu(row_ptr, col_idx, vals, inv_diag, rhs, tol, max_iters)
}

/// Evaluates batched dense `Y = A * X` on Metal GPU or CPU `f64`.
pub fn dense_matvec_batch(
    a_row_major: &[f64],
    x_row_major: &[f64],
    m: usize,
    k: usize,
    n_cols: usize,
    use_gpu: bool,
) -> Result<Vec<f64>, ComputeError> {
    if use_gpu {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            return metal::dense_matvec_batch_metal(a_row_major, x_row_major, m, k, n_cols);
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            return Err(ComputeError::NotCompiled("metal"));
        }
    }
    dense_matvec_batch_cpu(a_row_major, x_row_major, m, k, n_cols)
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_3d_laplacian(
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<u8>) {
        let n = nx * ny * nz;
        let wx = vec![1.0f64; n];
        let wy = vec![1.2f64; n];
        let wz = vec![0.8f64; n];
        let mut is_free = vec![1u8; n];
        let mut diag = vec![0.0f64; n];
        let nxy = nx * ny;
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let id = iz * nxy + iy * nx + ix;
                    if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny || iz == 0 || iz + 1 == nz
                    {
                        is_free[id] = 0;
                    } else {
                        diag[id] =
                            wx[id - 1] + wx[id] + wy[id - nx] + wy[id] + wz[id - nxy] + wz[id];
                    }
                }
            }
        }
        (wx, wy, wz, diag, is_free)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_fd3d_mixed_refinement_matches_cpu_f64_to_1e_9() {
        let (nx, ny, nz) = (24, 24, 24);
        let n = nx * ny * nz;
        let (wx, wy, wz, diag, is_free) = make_3d_laplacian(nx, ny, nz);
        let grid = Fd3dGrid {
            nx,
            ny,
            nz,
            wx: &wx,
            wy: &wy,
            wz: &wz,
            diag: &diag,
            is_free: &is_free,
        };
        let rhs_list: Vec<Vec<f64>> = (0..6)
            .map(|s| {
                (0..n)
                    .map(|i| {
                        if is_free[i] != 0 {
                            ((i.wrapping_mul(31 + s * 7) % 100) as f64) * 1e-2
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let cpu = fd3d_multi_rhs_pcg(&grid, &rhs_list, 1e-9, 1000, false).unwrap();
        let gpu = fd3d_multi_rhs_pcg(&grid, &rhs_list, 1e-9, 1000, true).unwrap();
        assert!(cpu.converged && gpu.converged);
        assert!(
            gpu.max_rel_residual <= 1e-9,
            "gpu rel={}",
            gpu.max_rel_residual
        );
        let max_diff = cpu
            .solutions
            .iter()
            .zip(&gpu.solutions)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-7, "fd3d max_diff={max_diff}");
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_csr_pcg_matches_cpu_f64_to_1e_11() {
        // 2D 80x80 PDN resistive mesh (6,400 nodes) with VDD taps on perimeter.
        let side = 80usize;
        let n = side * side;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(n * 5);
        let mut vals = Vec::with_capacity(n * 5);
        let mut inv_diag = vec![0.0f64; n];
        let mut rhs = vec![0.0f64; n];
        row_ptr.push(0u32);
        for y in 0..side {
            for x in 0..side {
                let id = y * side + x;
                let tap = x == 0 || x + 1 == side || y == 0 || y + 1 == side;
                let mut d = if tap { 10.0 } else { 0.0 };
                let mut nbrs = Vec::new();
                if x > 0 {
                    nbrs.push((id - 1, -1.0));
                    d += 1.0;
                }
                if x + 1 < side {
                    nbrs.push((id + 1, -1.0));
                    d += 1.0;
                }
                if y > 0 {
                    nbrs.push((id - side, -1.2));
                    d += 1.2;
                }
                if y + 1 < side {
                    nbrs.push((id + side, -1.2));
                    d += 1.2;
                }
                nbrs.push((id, d));
                nbrs.sort_by_key(|&(c, _)| c);
                for (c, v) in nbrs {
                    col_idx.push(c as u32);
                    vals.push(v);
                }
                inv_diag[id] = 1.0 / d;
                rhs[id] = if tap {
                    0.0
                } else {
                    1e-3 * (1.0 + ((id % 17) as f64) * 0.05)
                };
                row_ptr.push(col_idx.len() as u32);
            }
        }
        let cpu = csr_pcg_solve(
            &row_ptr, &col_idx, &vals, &inv_diag, &rhs, 1e-11, 2000, false,
        )
        .unwrap();
        let gpu = csr_pcg_solve(
            &row_ptr, &col_idx, &vals, &inv_diag, &rhs, 1e-11, 2000, true,
        )
        .unwrap();
        assert!(
            cpu.converged && gpu.converged,
            "cpu={} gpu={}",
            cpu.rel_residual,
            gpu.rel_residual
        );
        assert!(gpu.rel_residual <= 1e-11, "gpu rel={}", gpu.rel_residual);
        let max_diff = cpu
            .x
            .iter()
            .zip(&gpu.x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-9, "csr max_diff={max_diff}");
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "benchmark"]
    fn bench_metal_vs_cpu_fd3d_and_csr() {
        let (nx, ny, nz) = (64, 64, 64);
        let n = nx * ny * nz;
        let (wx, wy, wz, diag, is_free) = make_3d_laplacian(nx, ny, nz);
        let grid = Fd3dGrid {
            nx,
            ny,
            nz,
            wx: &wx,
            wy: &wy,
            wz: &wz,
            diag: &diag,
            is_free: &is_free,
        };
        let rhs_list: Vec<Vec<f64>> = (0..12)
            .map(|s| {
                (0..n)
                    .map(|i| {
                        if is_free[i] != 0 {
                            ((i + s) % 97) as f64 * 1e-3
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        // Warm GPU
        let _ = fd3d_multi_rhs_pcg(&grid, &rhs_list[..1], 1e-7, 64, true).unwrap();
        let t_cpu = Instant::now();
        let r_cpu = fd3d_multi_rhs_pcg(&grid, &rhs_list, 1e-7, 400, false).unwrap();
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
        let t_gpu = Instant::now();
        let r_gpu = fd3d_multi_rhs_pcg(&grid, &rhs_list, 1e-7, 400, true).unwrap();
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "FD3D 64^3 x 12 RHS (tol=1e-7): CPU={cpu_ms:.1}ms ({} iters, rel={:.2e}) | Metal GPU={gpu_ms:.1}ms ({} iters, rel={:.2e}) | Speedup={:.2}x",
            r_cpu.total_iters,
            r_cpu.max_rel_residual,
            r_gpu.total_iters,
            r_gpu.max_rel_residual,
            cpu_ms / gpu_ms
        );

        // Large 500x500 PDN IR-drop mesh (250,000 nodes, ~1.25M NNZ), tol=1e-10
        let side = 500usize;
        let pn = side * side;
        let mut rp = Vec::with_capacity(pn + 1);
        let mut ci = Vec::with_capacity(pn * 5);
        let mut vals = Vec::with_capacity(pn * 5);
        let mut inv_d = vec![0.0f64; pn];
        let mut rhs = vec![0.0f64; pn];
        rp.push(0u32);
        for y in 0..side {
            for x in 0..side {
                let id = y * side + x;
                let tap = (x % 50 == 0 && y % 50 == 0) || x == 0 || y == 0;
                let mut d = if tap { 10.0 } else { 0.0 };
                let mut nbrs = Vec::with_capacity(5);
                if x > 0 {
                    nbrs.push((id - 1, -1.0));
                    d += 1.0;
                }
                if x + 1 < side {
                    nbrs.push((id + 1, -1.0));
                    d += 1.0;
                }
                if y > 0 {
                    nbrs.push((id - side, -1.2));
                    d += 1.2;
                }
                if y + 1 < side {
                    nbrs.push((id + side, -1.2));
                    d += 1.2;
                }
                nbrs.push((id, d));
                nbrs.sort_by_key(|&(c, _)| c);
                for (c, v) in nbrs {
                    ci.push(c as u32);
                    vals.push(v);
                }
                inv_d[id] = 1.0 / d;
                rhs[id] = if tap { 0.0 } else { 1e-3 };
                rp.push(ci.len() as u32);
            }
        }
        let _ = csr_pcg_solve(&rp, &ci, &vals, &inv_d, &rhs, 1e-6, 32, true).unwrap();
        let t_cpu2 = Instant::now();
        let c2 = csr_pcg_solve(&rp, &ci, &vals, &inv_d, &rhs, 1e-10, 1000, false).unwrap();
        let cpu2_ms = t_cpu2.elapsed().as_secs_f64() * 1e3;
        let t_gpu2 = Instant::now();
        let g2 = csr_pcg_solve(&rp, &ci, &vals, &inv_d, &rhs, 1e-10, 1000, true).unwrap();
        let gpu2_ms = t_gpu2.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "PDN CSR-PCG 250k nodes (tol=1e-10): CPU={cpu2_ms:.1}ms ({} iters, rel={:.2e}) | Metal GPU={gpu2_ms:.1}ms ({} iters, rel={:.2e}) | Speedup={:.2}x",
            c2.iters,
            c2.rel_residual,
            g2.iters,
            g2.rel_residual,
            cpu2_ms / gpu2_ms
        );
    }
}
