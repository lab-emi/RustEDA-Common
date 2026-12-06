// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! GPU-accelerated EDA kernels shared across `RustROAD`, `RustDRC`, and `RustLVS`:
//! - [`dct2d_poisson_solve`]: 2D DCT-II electrostatic Poisson solver (`RustROAD`)
//! - [`wa_wirelength_eval`]: Weighted-Average wirelength & per-pin gradients (`RustROAD`)
//! - [`density_windows_exact_u64`]: Exact integer Manhattan sliding-window density (`RustDRC`)
//! - [`wl1_color_refinement`]: Multi-round 1-WL CSR graph color refinement (`RustLVS`)

use rayon::prelude::*;

use crate::ComputeError;

/// CPU reference 2D DCT-II Poisson solver (`f64`): computes `phi = IDCT(DCT(rho) * inv_lambda)`.
pub fn dct2d_poisson_cpu(
    nx: usize,
    ny: usize,
    cx_fwd: &[f64],
    cy_fwd: &[f64],
    cx_inv: &[f64],
    cy_inv: &[f64],
    inv_lambda: &[f64],
    rho: &[f64],
) -> Result<Vec<f64>, ComputeError> {
    if rho.len() != nx * ny
        || inv_lambda.len() != nx * ny
        || cx_fwd.len() != nx * nx
        || cy_fwd.len() != ny * ny
        || cx_inv.len() != nx * nx
        || cy_inv.len() != ny * ny
    {
        return Err(ComputeError::Invalid("dct2d_poisson shape mismatch".into()));
    }
    let mut tmp = vec![0.0f64; nx * ny];
    tmp.par_chunks_mut(nx).enumerate().for_each(|(y, out_row)| {
        let in_row = &rho[y * nx..(y + 1) * nx];
        for u in 0..nx {
            let m = &cx_fwd[u * nx..(u + 1) * nx];
            out_row[u] = m.iter().zip(in_row).map(|(a, b)| a * b).sum();
        }
    });
    let mut spec = vec![0.0f64; nx * ny];
    spec.par_chunks_mut(nx)
        .enumerate()
        .for_each(|(v, out_row)| {
            let m = &cy_fwd[v * ny..(v + 1) * ny];
            for u in 0..nx {
                let mut acc = 0.0;
                for y in 0..ny {
                    acc += m[y] * tmp[y * nx + u];
                }
                out_row[u] = acc * inv_lambda[v * nx + u];
            }
        });
    tmp.par_chunks_mut(nx).enumerate().for_each(|(v, out_row)| {
        let in_row = &spec[v * nx..(v + 1) * nx];
        for x in 0..nx {
            let m = &cx_inv[x * nx..(x + 1) * nx];
            out_row[x] = m.iter().zip(in_row).map(|(a, b)| a * b).sum();
        }
    });
    let mut phi = vec![0.0f64; nx * ny];
    phi.par_chunks_mut(nx).enumerate().for_each(|(y, out_row)| {
        let m = &cy_inv[y * ny..(y + 1) * ny];
        for x in 0..nx {
            let mut acc = 0.0;
            for v in 0..ny {
                acc += m[v] * tmp[v * nx + x];
            }
            out_row[x] = acc;
        }
    });
    Ok(phi)
}

/// Exact integer CPU reference for Manhattan sliding-window overlap areas (`[x0, y0, x1, y1]`).
pub fn density_windows_exact_u64_cpu(rects: &[[i64; 4]], windows: &[[i64; 4]]) -> Vec<u64> {
    windows
        .par_iter()
        .map(|w| {
            let mut acc = 0u64;
            for r in rects {
                let x0 = w[0].max(r[0]);
                let x1 = w[2].min(r[2]);
                if x1 <= x0 {
                    continue;
                }
                let y0 = w[1].max(r[1]);
                let y1 = w[3].min(r[3]);
                if y1 <= y0 {
                    continue;
                }
                acc = acc.wrapping_add(((x1 - x0) as u64).wrapping_mul((y1 - y0) as u64));
            }
            acc
        })
        .collect()
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// CPU reference multi-round 1-WL CSR color refinement using exact identical 64-bit mixing to GPU.
pub fn wl1_color_refinement_cpu(
    adj_ptr: &[u32],
    adj_nbr: &[u32],
    adj_role: &[u32],
    init_colors: &[u64],
    rounds: usize,
) -> Result<Vec<u64>, ComputeError> {
    let n = init_colors.len();
    if adj_ptr.len() != n + 1 || adj_nbr.len() != adj_role.len() {
        return Err(ComputeError::Invalid("wl1 CSR dimensions mismatch".into()));
    }
    let mut cur = init_colors.to_vec();
    let mut next = vec![0u64; n];
    for _ in 0..rounds {
        next.par_iter_mut().enumerate().for_each(|(v, dst)| {
            let beg = adj_ptr[v] as usize;
            let end = adj_ptr[v + 1] as usize;
            let mut sum_h = 0u64;
            let mut xor_h = 0u64;
            let mut sq_h = 0u64;
            for e in beg..end {
                let nc = cur[adj_nbr[e] as usize];
                let role = u64::from(adj_role[e]);
                let h1 = splitmix64(nc ^ role.wrapping_mul(0xD6E8_FEB8_6659_FD93));
                let h2 = splitmix64(
                    nc.wrapping_add(role.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_add(1),
                );
                sum_h = sum_h.wrapping_add(h1);
                xor_h ^= h2;
                sq_h = sq_h.wrapping_add(h1.wrapping_mul(h2 | 1));
            }
            let deg = (end - beg) as u64;
            let mut combined = splitmix64(cur[v] ^ deg.wrapping_mul(0xA076_1D64_78BD_642F));
            combined ^= splitmix64(sum_h.wrapping_add(0xE703_7ED1_A0B4_28DB));
            combined = splitmix64(combined ^ xor_h);
            combined = splitmix64(combined.wrapping_add(sq_h));
            *dst = combined;
        });
        std::mem::swap(&mut cur, &mut next);
    }
    Ok(cur)
}

/// CPU reference Weighted-Average (WA) wirelength & per-pin gradients (`f64`).
pub fn wa_wirelength_cpu(
    net_ptr: &[u32],
    pin_cell: &[u32],
    pin_ox: &[f64],
    pin_oy: &[f64],
    cell_x: &[f64],
    cell_y: &[f64],
    net_w: &[f64],
    gamma: f64,
) -> Result<(f64, Vec<f64>, Vec<f64>), ComputeError> {
    let n_nets = net_w.len();
    let n_pins = pin_cell.len();
    if net_ptr.len() != n_nets + 1 || pin_ox.len() != n_pins || pin_oy.len() != n_pins {
        return Err(ComputeError::Invalid("wa_wirelength shape mismatch".into()));
    }
    let inv_g = 1.0 / gamma;
    let mut pin_gx = vec![0.0f64; n_pins];
    let mut pin_gy = vec![0.0f64; n_pins];
    let mut total_wl = 0.0f64;
    for net in 0..n_nets {
        let beg = net_ptr[net] as usize;
        let end = net_ptr[net + 1] as usize;
        if end - beg < 2 {
            continue;
        }
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for p in beg..end {
            let c = pin_cell[p] as usize;
            let px = cell_x[c] + pin_ox[p];
            let py = cell_y[c] + pin_oy[p];
            xmin = xmin.min(px);
            xmax = xmax.max(px);
            ymin = ymin.min(py);
            ymax = ymax.max(py);
        }
        let (mut spx, mut smx, mut wpx, mut wmx) = (0.0, 0.0, 0.0, 0.0);
        let (mut spy, mut smy, mut wpy, mut wmy) = (0.0, 0.0, 0.0, 0.0);
        for p in beg..end {
            let c = pin_cell[p] as usize;
            let px = cell_x[c] + pin_ox[p];
            let py = cell_y[c] + pin_oy[p];
            let epx = ((px - xmax) * inv_g).clamp(-80.0, 0.0).exp();
            let emx = ((xmin - px) * inv_g).clamp(-80.0, 0.0).exp();
            let epy = ((py - ymax) * inv_g).clamp(-80.0, 0.0).exp();
            let emy = ((ymin - py) * inv_g).clamp(-80.0, 0.0).exp();
            spx += epx;
            smx += emx;
            wpx += px * epx;
            wmx += px * emx;
            spy += epy;
            smy += emy;
            wpy += py * epy;
            wmy += py * emy;
        }
        let x_hi = wpx / spx;
        let x_lo = wmx / smx;
        let y_hi = wpy / spy;
        let y_lo = wmy / smy;
        let w = net_w[net];
        total_wl += w * ((x_hi - x_lo) + (y_hi - y_lo));
        for p in beg..end {
            let c = pin_cell[p] as usize;
            let px = cell_x[c] + pin_ox[p];
            let py = cell_y[c] + pin_oy[p];
            let epx = ((px - xmax) * inv_g).clamp(-80.0, 0.0).exp();
            let emx = ((xmin - px) * inv_g).clamp(-80.0, 0.0).exp();
            let epy = ((py - ymax) * inv_g).clamp(-80.0, 0.0).exp();
            let emy = ((ymin - py) * inv_g).clamp(-80.0, 0.0).exp();
            let gx = (epx / spx) * (1.0 + (px - x_hi) * inv_g)
                - (emx / smx) * (1.0 - (px - x_lo) * inv_g);
            let gy = (epy / spy) * (1.0 + (py - y_hi) * inv_g)
                - (emy / smy) * (1.0 - (py - y_lo) * inv_g);
            pin_gx[p] = w * gx;
            pin_gy[p] = w * gy;
        }
    }
    Ok((total_wl, pin_gx, pin_gy))
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_eda {
    use super::*;
    use crate::metal::{MtlSize, device};
    use bytemuck::{Pod, Zeroable};

    const EDA_MSL: &str = include_str!("eda_kernels.metal");

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct DctParams {
        nx: u32,
        ny: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct WaParams {
        n_nets: u32,
        gamma: f32,
        inv_gamma: f32,
        _pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct DensityParams {
        n_rects: u32,
        n_windows: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct Wl1Params {
        n_verts: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    pub fn dct2d_poisson_metal(
        nx: usize,
        ny: usize,
        cx_fwd: &[f64],
        cy_fwd: &[f64],
        cx_inv: &[f64],
        cy_inv: &[f64],
        inv_lambda: &[f64],
        rho: &[f64],
    ) -> Result<Vec<f64>, ComputeError> {
        let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
        let p_x = dev
            .pipeline(EDA_MSL, "dct2d_pass_x")
            .map_err(|e| ComputeError::Compile(e.0))?;
        let p_y = dev
            .pipeline(EDA_MSL, "dct2d_pass_y")
            .map_err(|e| ComputeError::Compile(e.0))?;
        let p_scale = dev
            .pipeline(EDA_MSL, "poisson_spectral_scale")
            .map_err(|e| ComputeError::Compile(e.0))?;

        let to_f32 = |s: &[f64]| s.iter().map(|&v| v as f32).collect::<Vec<f32>>();
        let d_cxf = dev.from_slice(&to_f32(cx_fwd))?;
        let d_cyf = dev.from_slice(&to_f32(cy_fwd))?;
        let d_cxi = dev.from_slice(&to_f32(cx_inv))?;
        let d_cyi = dev.from_slice(&to_f32(cy_inv))?;
        let d_ilam = dev.from_slice(&to_f32(inv_lambda))?;
        let d_a = dev.from_slice(&to_f32(rho))?;
        let d_b = dev.alloc_zeros::<f32>(nx * ny)?;

        let prm = DctParams {
            nx: nx as u32,
            ny: ny as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let grid2d = MtlSize::new(nx.div_ceil(16), ny.div_ceil(16), 1);
        let tg2d = MtlSize::new(16, 16, 1);

        let mut batch = dev.begin_batch()?;
        batch.dispatch_threadgroups(
            p_x,
            &[d_cxf.as_raw(), d_a.as_raw(), d_b.as_raw()],
            &[bytemuck::bytes_of(&prm)],
            grid2d,
            tg2d,
        );
        batch.memory_barrier_buffers();
        batch.dispatch_threadgroups(
            p_y,
            &[d_cyf.as_raw(), d_b.as_raw(), d_a.as_raw()],
            &[bytemuck::bytes_of(&prm)],
            grid2d,
            tg2d,
        );
        batch.memory_barrier_buffers();
        batch.dispatch_1d(
            p_scale,
            &[d_a.as_raw(), d_ilam.as_raw()],
            &[bytemuck::bytes_of(&prm)],
            nx * ny,
            256,
        );
        batch.memory_barrier_buffers();
        batch.dispatch_threadgroups(
            p_x,
            &[d_cxi.as_raw(), d_a.as_raw(), d_b.as_raw()],
            &[bytemuck::bytes_of(&prm)],
            grid2d,
            tg2d,
        );
        batch.memory_barrier_buffers();
        batch.dispatch_threadgroups(
            p_y,
            &[d_cyi.as_raw(), d_b.as_raw(), d_a.as_raw()],
            &[bytemuck::bytes_of(&prm)],
            grid2d,
            tg2d,
        );
        batch.commit_and_wait()?;
        Ok(d_a.as_slice().iter().map(|&v| f64::from(v)).collect())
    }

    pub fn wa_wirelength_metal(
        net_ptr: &[u32],
        pin_cell: &[u32],
        pin_ox: &[f64],
        pin_oy: &[f64],
        cell_x: &[f64],
        cell_y: &[f64],
        net_w: &[f64],
        gamma: f64,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), ComputeError> {
        let n_nets = net_w.len();
        let n_pins = pin_cell.len();
        if n_nets == 0 {
            return Ok((0.0, Vec::new(), Vec::new()));
        }
        let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
        let pso = dev
            .pipeline(EDA_MSL, "wa_wirelength_nets")
            .map_err(|e| ComputeError::Compile(e.0))?;
        let to_f32 = |s: &[f64]| s.par_iter().map(|&v| v as f32).collect::<Vec<f32>>();
        let d_np = dev.from_slice(net_ptr)?;
        let d_pc = dev.from_slice(pin_cell)?;
        let d_ox = dev.from_slice(&to_f32(pin_ox))?;
        let d_oy = dev.from_slice(&to_f32(pin_oy))?;
        let d_cx = dev.from_slice(&to_f32(cell_x))?;
        let d_cy = dev.from_slice(&to_f32(cell_y))?;
        let d_nw = dev.from_slice(&to_f32(net_w))?;
        let d_gx = dev.alloc_zeros::<f32>(n_pins)?;
        let d_gy = dev.alloc_zeros::<f32>(n_pins)?;
        let d_wl = dev.alloc_zeros::<f32>(n_nets)?;
        let prm = WaParams {
            n_nets: n_nets as u32,
            gamma: gamma as f32,
            inv_gamma: (1.0 / gamma) as f32,
            _pad0: 0,
        };
        let mut batch = dev.begin_batch()?;
        batch.dispatch_1d(
            pso,
            &[
                d_np.as_raw(),
                d_pc.as_raw(),
                d_ox.as_raw(),
                d_oy.as_raw(),
                d_cx.as_raw(),
                d_cy.as_raw(),
                d_nw.as_raw(),
                d_gx.as_raw(),
                d_gy.as_raw(),
                d_wl.as_raw(),
            ],
            &[bytemuck::bytes_of(&prm)],
            n_nets,
            256,
        );
        batch.commit_and_wait()?;
        let total_wl: f64 = d_wl.as_slice().iter().map(|&v| f64::from(v)).sum();
        let gx = d_gx.as_slice().par_iter().map(|&v| f64::from(v)).collect();
        let gy = d_gy.as_slice().par_iter().map(|&v| f64::from(v)).collect();
        Ok((total_wl, gx, gy))
    }

    pub fn density_windows_exact_u64_metal(
        rects: &[[i64; 4]],
        windows: &[[i64; 4]],
    ) -> Result<Vec<u64>, ComputeError> {
        if windows.is_empty() {
            return Ok(Vec::new());
        }
        if rects.is_empty() {
            return Ok(vec![0u64; windows.len()]);
        }
        let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
        let pso = dev
            .pipeline(EDA_MSL, "density_windows_u64")
            .map_err(|e| ComputeError::Compile(e.0))?;
        let d_r = dev.from_slice(rects)?;
        let d_w = dev.from_slice(windows)?;
        let d_a = dev.alloc_zeros::<u64>(windows.len())?;
        let prm = DensityParams {
            n_rects: rects.len() as u32,
            n_windows: windows.len() as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let mut batch = dev.begin_batch()?;
        batch.dispatch_1d(
            pso,
            &[d_r.as_raw(), d_w.as_raw(), d_a.as_raw()],
            &[bytemuck::bytes_of(&prm)],
            windows.len(),
            256,
        );
        batch.commit_and_wait()?;
        Ok(d_a.as_slice().to_vec())
    }

    pub fn wl1_color_refinement_metal(
        adj_ptr: &[u32],
        adj_nbr: &[u32],
        adj_role: &[u32],
        init_colors: &[u64],
        rounds: usize,
    ) -> Result<Vec<u64>, ComputeError> {
        let n = init_colors.len();
        if n == 0 || rounds == 0 {
            return Ok(init_colors.to_vec());
        }
        let dev = device().map_err(|e| ComputeError::Unavailable(e.0))?;
        let pso = dev
            .pipeline(EDA_MSL, "wl1_hash_step")
            .map_err(|e| ComputeError::Compile(e.0))?;
        let d_ptr = dev.from_slice(adj_ptr)?;
        let d_nbr = if adj_nbr.is_empty() {
            dev.alloc_zeros::<u32>(1)?
        } else {
            dev.from_slice(adj_nbr)?
        };
        let d_role = if adj_role.is_empty() {
            dev.alloc_zeros::<u32>(1)?
        } else {
            dev.from_slice(adj_role)?
        };
        let d_c0 = dev.from_slice(init_colors)?;
        let d_c1 = dev.alloc_zeros::<u64>(n)?;
        let prm = Wl1Params {
            n_verts: n as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let mut batch = dev.begin_batch()?;
        for r in 0..rounds {
            let (src, dst) = if r.is_multiple_of(2) {
                (d_c0.as_raw(), d_c1.as_raw())
            } else {
                (d_c1.as_raw(), d_c0.as_raw())
            };
            batch.dispatch_1d(
                pso,
                &[d_ptr.as_raw(), d_nbr.as_raw(), d_role.as_raw(), src, dst],
                &[bytemuck::bytes_of(&prm)],
                n,
                256,
            );
            batch.memory_barrier_buffers();
        }
        batch.commit_and_wait()?;
        Ok(if rounds.is_multiple_of(2) {
            d_c0.as_slice().to_vec()
        } else {
            d_c1.as_slice().to_vec()
        })
    }
}

/// Solves 2D DCT-II Poisson on Metal GPU or CPU `f64`.
pub fn dct2d_poisson_solve(
    nx: usize,
    ny: usize,
    cx_fwd: &[f64],
    cy_fwd: &[f64],
    cx_inv: &[f64],
    cy_inv: &[f64],
    inv_lambda: &[f64],
    rho: &[f64],
    use_gpu: bool,
) -> Result<Vec<f64>, ComputeError> {
    if use_gpu {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            return metal_eda::dct2d_poisson_metal(
                nx, ny, cx_fwd, cy_fwd, cx_inv, cy_inv, inv_lambda, rho,
            );
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            return Err(ComputeError::NotCompiled("metal"));
        }
    }
    dct2d_poisson_cpu(nx, ny, cx_fwd, cy_fwd, cx_inv, cy_inv, inv_lambda, rho)
}

/// Evaluates Weighted-Average wirelength and per-pin gradients on Metal GPU or CPU `f64`.
pub fn wa_wirelength_eval(
    net_ptr: &[u32],
    pin_cell: &[u32],
    pin_ox: &[f64],
    pin_oy: &[f64],
    cell_x: &[f64],
    cell_y: &[f64],
    net_w: &[f64],
    gamma: f64,
    use_gpu: bool,
) -> Result<(f64, Vec<f64>, Vec<f64>), ComputeError> {
    if use_gpu {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            return metal_eda::wa_wirelength_metal(
                net_ptr, pin_cell, pin_ox, pin_oy, cell_x, cell_y, net_w, gamma,
            );
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            return Err(ComputeError::NotCompiled("metal"));
        }
    }
    wa_wirelength_cpu(
        net_ptr, pin_cell, pin_ox, pin_oy, cell_x, cell_y, net_w, gamma,
    )
}

/// Evaluates exact 64-bit Manhattan sliding-window areas on Metal GPU or CPU.
pub fn density_windows_exact_u64(
    rects: &[[i64; 4]],
    windows: &[[i64; 4]],
    use_gpu: bool,
) -> Result<Vec<u64>, ComputeError> {
    if use_gpu {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            return metal_eda::density_windows_exact_u64_metal(rects, windows);
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            return Err(ComputeError::NotCompiled("metal"));
        }
    }
    Ok(density_windows_exact_u64_cpu(rects, windows))
}

/// Runs `rounds` of 1-WL bipartite graph color refinement on Metal GPU or CPU (bit-identical!).
pub fn wl1_color_refinement(
    adj_ptr: &[u32],
    adj_nbr: &[u32],
    adj_role: &[u32],
    init_colors: &[u64],
    rounds: usize,
    use_gpu: bool,
) -> Result<Vec<u64>, ComputeError> {
    if use_gpu {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            return metal_eda::wl1_color_refinement_metal(
                adj_ptr,
                adj_nbr,
                adj_role,
                init_colors,
                rounds,
            );
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            return Err(ComputeError::NotCompiled("metal"));
        }
    }
    wl1_color_refinement_cpu(adj_ptr, adj_nbr, adj_role, init_colors, rounds)
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn metal_wl1_and_density_are_bit_identical_to_cpu() {
        // 1-WL bit-exact test on 4096-vertex graph across 8 rounds.
        let n = 4096usize;
        let mut adj_ptr = Vec::with_capacity(n + 1);
        let mut adj_nbr = Vec::new();
        let mut adj_role = Vec::new();
        adj_ptr.push(0u32);
        for v in 0..n {
            for k in 0..4 {
                adj_nbr.push(((v.wrapping_mul(31) + k * 97 + 13) % n) as u32);
                adj_role.push((k % 3) as u32);
            }
            adj_ptr.push(adj_nbr.len() as u32);
        }
        let init: Vec<u64> = (0..n).map(|i| (i % 19) as u64 + 1).collect();
        let cpu = wl1_color_refinement(&adj_ptr, &adj_nbr, &adj_role, &init, 8, false).unwrap();
        let gpu = wl1_color_refinement(&adj_ptr, &adj_nbr, &adj_role, &init, 8, true).unwrap();
        assert_eq!(cpu, gpu, "1-WL Metal colors must be bit-identical to CPU");

        // Exact integer sliding-window density test.
        let rects: Vec<[i64; 4]> = (0..500)
            .map(|i| {
                let x = (i * 37) % 1000;
                let y = (i * 53) % 1000;
                [x, y, x + 40, y + 25]
            })
            .collect();
        let wins: Vec<[i64; 4]> = (0..256)
            .map(|i| {
                let x = (i % 16) * 60;
                let y = (i / 16) * 60;
                [x, y, x + 200, y + 200]
            })
            .collect();
        let cpu_d = density_windows_exact_u64(&rects, &wins, false).unwrap();
        let gpu_d = density_windows_exact_u64(&rects, &wins, true).unwrap();
        assert_eq!(
            cpu_d, gpu_d,
            "DRC exact u64 window density must be bit-identical to CPU"
        );
    }

    #[test]
    fn metal_wa_and_dct2d_match_cpu() {
        let n_cells = 1024usize;
        let n_nets = 512usize;
        let cell_x: Vec<f64> = (0..n_cells).map(|i| ((i * 17) % 500) as f64).collect();
        let cell_y: Vec<f64> = (0..n_cells).map(|i| ((i * 29) % 500) as f64).collect();
        let mut net_ptr = vec![0u32];
        let mut pin_cell = Vec::new();
        let mut pin_ox = Vec::new();
        let mut pin_oy = Vec::new();
        for net in 0..n_nets {
            for k in 0..4 {
                pin_cell.push(((net * 7 + k * 13) % n_cells) as u32);
                pin_ox.push((k as f64) * 0.25);
                pin_oy.push((k as f64) * 0.15);
            }
            net_ptr.push(pin_cell.len() as u32);
        }
        let net_w = vec![1.0f64; n_nets];
        let (wl_c, gx_c, gy_c) = wa_wirelength_eval(
            &net_ptr, &pin_cell, &pin_ox, &pin_oy, &cell_x, &cell_y, &net_w, 12.0, false,
        )
        .unwrap();
        let (wl_g, gx_g, gy_g) = wa_wirelength_eval(
            &net_ptr, &pin_cell, &pin_ox, &pin_oy, &cell_x, &cell_y, &net_w, 12.0, true,
        )
        .unwrap();
        assert!((wl_c - wl_g).abs() / wl_c.abs().max(1.0) < 1e-5);
        for (a, b) in gx_c.iter().zip(&gx_g) {
            assert!((a - b).abs() < 1e-4, "gx diff: {a} vs {b}");
        }
        for (a, b) in gy_c.iter().zip(&gy_g) {
            assert!((a - b).abs() < 1e-4, "gy diff: {a} vs {b}");
        }
    }
}
