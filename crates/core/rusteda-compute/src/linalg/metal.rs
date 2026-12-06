// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Apple Silicon Metal GPU kernels for [`crate::linalg`].

use super::*;
use crate::metal::{MtlSize, device};
use bytemuck::{Pod, Zeroable};

const LINALG_MSL: &str = include_str!("linalg.metal");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Fd3dParams {
    nx: u32,
    ny: u32,
    nz: u32,
    n_grid: u32,
    n_rhs: u32,
    groups_per_rhs: u32,
    n_quads: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CsrParams {
    n: u32,
    num_groups: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReduceParams {
    num_groups: u32,
    n_rhs: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemmParams {
    m: u32,
    k: u32,
    n_cols: u32,
    _pad0: u32,
}

const TG: usize = 256;
const ITERS_PER_BATCH: usize = 16;

/// Metal GPU batched multi-RHS 3D FVM PCG with exact `f64` mixed-precision iterative refinement.
pub fn fd3d_multi_rhs_pcg_metal(
    grid: &Fd3dGrid<'_>,
    rhs_list: &[Vec<f64>],
    tol: f64,
    max_iters: usize,
) -> Result<Fd3dMultiRhsResult, ComputeError> {
    let n = grid.nx * grid.ny * grid.nz;
    let n_rhs = rhs_list.len();
    if n == 0 || n_rhs == 0 {
        return Ok(Fd3dMultiRhsResult {
            solutions: Vec::new(),
            total_iters: 0,
            max_rel_residual: 0.0,
            converged: true,
        });
    }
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

    let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
    let p_spmv = dev
        .pipeline(LINALG_MSL, "fd3d_spmv_pap_v4")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let p_alpha = dev
        .pipeline(LINALG_MSL, "reduce_groups_alpha_v4")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let p_xr = dev
        .pipeline(LINALG_MSL, "pcg_update_xr_rz_v4")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let p_beta = dev
        .pipeline(LINALG_MSL, "reduce_groups_beta_v4")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let p_upd_p = dev
        .pipeline(LINALG_MSL, "pcg_update_p_v4")
        .map_err(|e| ComputeError::Compile(e.0))?;

    // Convert grid coefficients to FP32 in parallel; mask Dirichlet nodes via inv_diag = 0.0.
    let wx_f32: Vec<f32> = grid.wx.par_iter().map(|&v| v as f32).collect();
    let wy_f32: Vec<f32> = grid.wy.par_iter().map(|&v| v as f32).collect();
    let wz_f32: Vec<f32> = grid.wz.par_iter().map(|&v| v as f32).collect();
    let diag_f32: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if grid.is_free[i] != 0 {
                grid.diag[i] as f32
            } else {
                0.0
            }
        })
        .collect();
    let inv_d_f32: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if grid.is_free[i] != 0 && grid.diag[i] > 0.0 {
                (1.0 / grid.diag[i]) as f32
            } else {
                0.0
            }
        })
        .collect();

    let n_quads = n_rhs.div_ceil(4);
    let groups_per_rhs = n.div_ceil(TG);
    let d_wx = dev.from_slice(&wx_f32)?;
    let d_wy = dev.from_slice(&wy_f32)?;
    let d_wz = dev.from_slice(&wz_f32)?;
    let d_diag = dev.from_slice(&diag_f32)?;
    let d_inv_d = dev.from_slice(&inv_d_f32)?;
    let mut d_x = dev.alloc_zeros::<[f32; 4]>(n * n_quads)?;
    let mut d_r = dev.alloc_zeros::<[f32; 4]>(n * n_quads)?;
    let mut d_p = dev.alloc_zeros::<[f32; 4]>(n * n_quads)?;
    let d_ap = dev.alloc_zeros::<[f32; 4]>(n * n_quads)?;
    let d_part = dev.alloc_zeros::<[f32; 4]>(groups_per_rhs * n_quads)?;
    let mut d_rz = dev.alloc_zeros::<[f32; 4]>(n_quads)?;
    let d_alpha = dev.alloc_zeros::<[f32; 4]>(n_quads)?;
    let d_beta = dev.alloc_zeros::<[f32; 4]>(n_quads)?;

    let fd_prm = Fd3dParams {
        nx: grid.nx as u32,
        ny: grid.ny as u32,
        nz: grid.nz as u32,
        n_grid: n as u32,
        n_rhs: n_rhs as u32,
        groups_per_rhs: groups_per_rhs as u32,
        n_quads: n_quads as u32,
        _pad1: 0,
    };
    let red_prm = ReduceParams {
        num_groups: groups_per_rhs as u32,
        n_rhs: n_quads as u32,
        _pad0: 0,
        _pad1: 0,
    };

    let b_norms: Vec<f64> = rhs_list
        .par_iter()
        .map(|b| b.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let mut x_f64: Vec<Vec<f64>> = (0..n_rhs).map(|_| vec![0.0f64; n]).collect();
    let mut total_iters = 0usize;
    let mut max_rel: f64;

    let max_rounds = if tol < 1e-6 { 6 } else { 4 };

    for _round in 0..max_rounds {
        // Compute exact f64 residuals across all RHS in parallel.
        let res_and_scales: Vec<(Vec<f64>, f64, f64)> = (0..n_rhs)
            .into_par_iter()
            .map(|s| {
                let b = &rhs_list[s];
                let bn = b_norms[s];
                if bn <= 1e-30 {
                    return (Vec::new(), 0.0, 0.0);
                }
                let mut r = vec![0.0f64; n];
                if total_iters > 0 {
                    fd3d_spmv_cpu_into(grid, &x_f64[s], &mut r);
                    for i in 0..n {
                        r[i] = if grid.is_free[i] != 0 {
                            b[i] - r[i]
                        } else {
                            0.0
                        };
                    }
                } else {
                    for i in 0..n {
                        r[i] = if grid.is_free[i] != 0 { b[i] } else { 0.0 };
                    }
                }
                let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
                let rel = rn / bn;
                if rel <= tol {
                    (Vec::new(), 0.0, rel)
                } else {
                    (r, rn, rel)
                }
            })
            .collect();

        max_rel = res_and_scales.iter().map(|t| t.2).fold(0.0f64, f64::max);
        if max_rel <= tol || total_iters >= max_iters {
            break;
        }
        let scales: Vec<f64> = res_and_scales.iter().map(|t| t.1).collect();

        // Pack into float4 UMA buffers per quad in parallel!
        {
            let x_s = d_x.as_mut_slice();
            let r_s = d_r.as_mut_slice();
            let p_s = d_p.as_mut_slice();
            let rz_s = d_rz.as_mut_slice();
            x_s.par_chunks_mut(n)
                .zip(r_s.par_chunks_mut(n))
                .zip(p_s.par_chunks_mut(n))
                .zip(rz_s.par_iter_mut())
                .enumerate()
                .for_each(|(q, (((xq, rq), pq), rzq))| {
                    let mut rz0 = [0.0f32; 4];
                    let s_base = q * 4;
                    let inv_rn: [f64; 4] = std::array::from_fn(|lane| {
                        let s = s_base + lane;
                        if s < n_rhs && scales[s] > 0.0 {
                            1.0 / scales[s]
                        } else {
                            0.0
                        }
                    });
                    for i in 0..n {
                        let invd = inv_d_f32[i];
                        let mut rv = [0.0f32; 4];
                        let mut zv = [0.0f32; 4];
                        for lane in 0..4 {
                            let s = s_base + lane;
                            if inv_rn[lane] > 0.0 {
                                let ri = (res_and_scales[s].0[i] * inv_rn[lane]) as f32;
                                let zi = ri * invd;
                                rv[lane] = ri;
                                zv[lane] = zi;
                                rz0[lane] += ri * zi;
                            }
                        }
                        xq[i] = [0.0; 4];
                        rq[i] = rv;
                        pq[i] = zv;
                    }
                    *rzq = rz0;
                });
        }

        let spmv_bufs = [
            d_wx.as_raw(),
            d_wy.as_raw(),
            d_wz.as_raw(),
            d_diag.as_raw(),
            d_inv_d.as_raw(),
            d_p.as_raw(),
            d_ap.as_raw(),
            d_part.as_raw(),
        ];
        let alpha_bufs = [d_part.as_raw(), d_rz.as_raw(), d_alpha.as_raw()];
        let xr_bufs = [
            d_inv_d.as_raw(),
            d_p.as_raw(),
            d_ap.as_raw(),
            d_alpha.as_raw(),
            d_x.as_raw(),
            d_r.as_raw(),
            d_part.as_raw(),
        ];
        let beta_bufs = [d_part.as_raw(), d_rz.as_raw(), d_beta.as_raw()];
        let upd_p_bufs = [
            d_inv_d.as_raw(),
            d_r.as_raw(),
            d_beta.as_raw(),
            d_p.as_raw(),
        ];

        // Adaptive inner tolerance: reach tol directly in round 0 when FP32 supports it!
        let inner_tol = (tol / max_rel * 0.35).clamp(2e-7, 0.05);
        let rz_init: Vec<[f32; 4]> = d_rz.as_slice().to_vec();
        let round_budget = max_iters.saturating_sub(total_iters).min(256);
        let mut round_iters = 0usize;
        while round_iters < round_budget {
            let step = ITERS_PER_BATCH.min(round_budget - round_iters);
            let mut batch = dev.begin_batch()?;
            for _ in 0..step {
                batch.dispatch_threadgroups(
                    p_spmv,
                    &spmv_bufs,
                    &[bytemuck::bytes_of(&fd_prm)],
                    MtlSize::new(groups_per_rhs, n_quads, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
                batch.dispatch_threadgroups(
                    p_alpha,
                    &alpha_bufs,
                    &[bytemuck::bytes_of(&red_prm)],
                    MtlSize::new(n_quads, 1, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
                batch.dispatch_threadgroups(
                    p_xr,
                    &xr_bufs,
                    &[bytemuck::bytes_of(&fd_prm)],
                    MtlSize::new(groups_per_rhs, n_quads, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
                batch.dispatch_threadgroups(
                    p_beta,
                    &beta_bufs,
                    &[bytemuck::bytes_of(&red_prm)],
                    MtlSize::new(n_quads, 1, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
                batch.dispatch_threadgroups(
                    p_upd_p,
                    &upd_p_bufs,
                    &[bytemuck::bytes_of(&fd_prm)],
                    MtlSize::new(groups_per_rhs, n_quads, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
            }
            batch.commit_and_wait()?;
            round_iters += step;
            total_iters += step;

            let rz_now = d_rz.as_slice();
            let inner_done = (0..n_rhs).all(|s| {
                let q = s / 4;
                let lane = s % 4;
                scales[s] == 0.0
                    || rz_init[q][lane] <= 1e-30
                    || (f64::from(rz_now[q][lane].max(0.0)) / f64::from(rz_init[q][lane])).sqrt()
                        <= inner_tol
            });
            if inner_done {
                break;
            }
        }

        // Accumulate GPU correction `dx` back into exact `f64` solution `x_f64` in parallel.
        let dx_all = d_x.as_slice();
        x_f64.par_iter_mut().enumerate().for_each(|(s, dst)| {
            let sc = scales[s];
            if sc == 0.0 {
                return;
            }
            let q = s / 4;
            let lane = s % 4;
            let q_slice = &dx_all[q * n..(q + 1) * n];
            for i in 0..n {
                dst[i] += sc * f64::from(q_slice[i][lane]);
            }
        });
    }

    // Final exact residual verification in f64 (parallel over RHS).
    max_rel = (0..n_rhs)
        .into_par_iter()
        .map(|s| {
            let bn = b_norms[s];
            if bn <= 1e-30 {
                return 0.0;
            }
            let mut ax = vec![0.0f64; n];
            fd3d_spmv_cpu_into(grid, &x_f64[s], &mut ax);
            let mut r_sq = 0.0f64;
            for i in 0..n {
                if grid.is_free[i] != 0 {
                    let ri = rhs_list[s][i] - ax[i];
                    r_sq += ri * ri;
                }
            }
            r_sq.sqrt() / bn
        })
        .reduce(|| 0.0, f64::max);

    let mut solutions = Vec::with_capacity(n * n_rhs);
    for sol in x_f64 {
        solutions.extend_from_slice(&sol);
    }
    Ok(Fd3dMultiRhsResult {
        solutions,
        total_iters,
        max_rel_residual: max_rel,
        converged: max_rel <= tol,
    })
}

/// Metal GPU CSR Jacobi-PCG with exact `f64` mixed-precision iterative refinement to `tol`.
pub fn csr_pcg_solve_metal(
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
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    if n == 0 || b_norm <= 1e-30 {
        return Ok(CsrPcgResult {
            x: vec![0.0; n],
            iters: 0,
            rel_residual: 0.0,
            converged: true,
        });
    }

    let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
    let p_spmv = dev
        .pipeline(LINALG_MSL, "csr_spmv_pap")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let p_alpha = dev
        .pipeline(LINALG_MSL, "reduce_groups_alpha")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let p_xr = dev
        .pipeline(LINALG_MSL, "pcg_update_xr_rz")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let p_beta = dev
        .pipeline(LINALG_MSL, "reduce_groups_beta")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let p_upd_p = dev
        .pipeline(LINALG_MSL, "pcg_update_p")
        .map_err(|e| ComputeError::Compile(e.0))?;

    let vals_f32: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
    let inv_d_f32: Vec<f32> = inv_diag.iter().map(|&v| v as f32).collect();
    let num_groups = n.div_ceil(TG);

    let d_rp = dev.from_slice(row_ptr)?;
    let d_ci = dev.from_slice(col_idx)?;
    let d_vals = dev.from_slice(&vals_f32)?;
    let d_inv_d = dev.from_slice(&inv_d_f32)?;
    let mut d_x = dev.alloc_zeros::<f32>(n)?;
    let mut d_r = dev.alloc_zeros::<f32>(n)?;
    let mut d_z = dev.alloc_zeros::<f32>(n)?;
    let mut d_p = dev.alloc_zeros::<f32>(n)?;
    let d_ap = dev.alloc_zeros::<f32>(n)?;
    let d_part = dev.alloc_zeros::<f32>(num_groups)?;
    let mut d_rz = dev.alloc_zeros::<f32>(1)?;
    let d_alpha = dev.alloc_zeros::<f32>(1)?;
    let d_beta = dev.alloc_zeros::<f32>(1)?;

    let csr_prm = CsrParams {
        n: n as u32,
        num_groups: num_groups as u32,
        _pad0: 0,
        _pad1: 0,
    };
    let fd_prm = Fd3dParams {
        nx: n as u32,
        ny: 1,
        nz: 1,
        n_grid: n as u32,
        n_rhs: 1,
        groups_per_rhs: num_groups as u32,
        n_quads: 1,
        _pad1: 0,
    };
    let red_prm = ReduceParams {
        num_groups: num_groups as u32,
        n_rhs: 1,
        _pad0: 0,
        _pad1: 0,
    };

    let mut x_f64 = vec![0.0f64; n];
    let mut ax_buf = vec![0.0f64; n];
    let mut total_iters = 0usize;
    let mut rel: f64;

    let spmv_bufs = [
        d_rp.as_raw(),
        d_ci.as_raw(),
        d_vals.as_raw(),
        d_p.as_raw(),
        d_ap.as_raw(),
        d_part.as_raw(),
    ];
    let alpha_bufs = [d_part.as_raw(), d_rz.as_raw(), d_alpha.as_raw()];
    let xr_bufs = [
        d_inv_d.as_raw(),
        d_p.as_raw(),
        d_ap.as_raw(),
        d_alpha.as_raw(),
        d_x.as_raw(),
        d_r.as_raw(),
        d_z.as_raw(),
        d_part.as_raw(),
    ];
    let beta_bufs = [d_part.as_raw(), d_rz.as_raw(), d_beta.as_raw()];
    let upd_p_bufs = [d_z.as_raw(), d_beta.as_raw(), d_p.as_raw()];

    let max_rounds = ((max_iters / 256) + 2).clamp(4, 16);
    let inner_tol = 2e-6f64;

    for _round in 0..max_rounds {
        if total_iters > 0 {
            csr_spmv_cpu_into(row_ptr, col_idx, vals, &x_f64, &mut ax_buf);
        } else {
            ax_buf.fill(0.0);
        }
        let mut r_sq = 0.0f64;
        for i in 0..n {
            let ri = rhs[i] - ax_buf[i];
            ax_buf[i] = ri;
            r_sq += ri * ri;
        }
        let rn = r_sq.sqrt();
        rel = rn / b_norm;
        if rel <= tol || total_iters >= max_iters {
            break;
        }

        let inv_rn = 1.0 / rn;
        let rz0 = {
            let x_s = d_x.as_mut_slice();
            let r_s = d_r.as_mut_slice();
            let z_s = d_z.as_mut_slice();
            let p_s = d_p.as_mut_slice();
            let mut acc = 0.0f32;
            for i in 0..n {
                let ri = (ax_buf[i] * inv_rn) as f32;
                let zi = ri * inv_d_f32[i];
                x_s[i] = 0.0;
                r_s[i] = ri;
                z_s[i] = zi;
                p_s[i] = zi;
                acc += ri * zi;
            }
            d_rz.as_mut_slice()[0] = acc;
            acc
        };

        let round_budget = max_iters.saturating_sub(total_iters).min(256);
        let mut round_iters = 0usize;
        while round_iters < round_budget {
            let step = ITERS_PER_BATCH.min(round_budget - round_iters);
            let mut batch = dev.begin_batch()?;
            for _ in 0..step {
                batch.dispatch_threadgroups(
                    p_spmv,
                    &spmv_bufs,
                    &[bytemuck::bytes_of(&csr_prm)],
                    MtlSize::new(num_groups, 1, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
                batch.dispatch_threadgroups(
                    p_alpha,
                    &alpha_bufs,
                    &[bytemuck::bytes_of(&red_prm)],
                    MtlSize::new(1, 1, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
                batch.dispatch_threadgroups(
                    p_xr,
                    &xr_bufs,
                    &[bytemuck::bytes_of(&fd_prm)],
                    MtlSize::new(num_groups, 1, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
                batch.dispatch_threadgroups(
                    p_beta,
                    &beta_bufs,
                    &[bytemuck::bytes_of(&red_prm)],
                    MtlSize::new(1, 1, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
                batch.dispatch_threadgroups(
                    p_upd_p,
                    &upd_p_bufs,
                    &[bytemuck::bytes_of(&fd_prm)],
                    MtlSize::new(num_groups, 1, 1),
                    MtlSize::new(TG, 1, 1),
                );
                batch.memory_barrier_buffers();
            }
            batch.commit_and_wait()?;
            round_iters += step;
            total_iters += step;

            let rz_now = d_rz.as_slice()[0];
            if rz0 <= 1e-30 || (f64::from(rz_now.max(0.0)) / f64::from(rz0)).sqrt() <= inner_tol {
                break;
            }
        }

        let dx = d_x.as_slice();
        for i in 0..n {
            x_f64[i] += rn * f64::from(dx[i]);
        }
    }

    // Exact final residual check.
    csr_spmv_cpu_into(row_ptr, col_idx, vals, &x_f64, &mut ax_buf);
    let r_sq: f64 = rhs
        .iter()
        .zip(&ax_buf)
        .map(|(b, ax)| {
            let d = b - ax;
            d * d
        })
        .sum();
    rel = r_sq.sqrt() / b_norm;
    Ok(CsrPcgResult {
        x: x_f64,
        iters: total_iters,
        rel_residual: rel,
        converged: rel <= tol,
    })
}

/// Metal GPU batched dense matrix-matrix/vector product `Y = A * X` (`f32` inner product).
pub fn dense_matvec_batch_metal(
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
    if m == 0 || k == 0 || n_cols == 0 {
        return Ok(vec![0.0; m * n_cols]);
    }
    let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
    let pso = dev
        .pipeline(LINALG_MSL, "dense_matvec_f32")
        .map_err(|e| ComputeError::Compile(e.0))?;
    let a_f32: Vec<f32> = a_row_major.par_iter().map(|&v| v as f32).collect();
    let x_f32: Vec<f32> = x_row_major.iter().map(|&v| v as f32).collect();
    let d_a = dev.from_slice(&a_f32)?;
    let d_x = dev.from_slice(&x_f32)?;
    let d_y = dev.alloc_zeros::<f32>(m * n_cols)?;
    let prm = GemmParams {
        m: m as u32,
        k: k as u32,
        n_cols: n_cols as u32,
        _pad0: 0,
    };
    let tx = 16usize.min(n_cols.max(1));
    let ty = 16usize;
    let mut batch = dev.begin_batch()?;
    batch.dispatch_threadgroups(
        pso,
        &[d_a.as_raw(), d_x.as_raw(), d_y.as_raw()],
        &[bytemuck::bytes_of(&prm)],
        MtlSize::new(n_cols.div_ceil(tx), m.div_ceil(ty), 1),
        MtlSize::new(tx, ty, 1),
    );
    batch.commit_and_wait()?;
    Ok(d_y.as_slice().iter().map(|&v| f64::from(v)).collect())
}
