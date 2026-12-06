// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

// Additional EDA GPU compute kernels for `rusteda_compute::linalg`:
// 1. `dct2d_pass_x` / `dct2d_pass_y` / `poisson_spectral_scale`: 2D DCT-II electrostatic Poisson
//    solver for `RustROAD` global placement (supports arbitrary nx x ny grids, e.g. 64^2..512^2).
// 2. `wa_wirelength_nets`: Weighted-Average (WA) wirelength & analytic gradients per net for
//    `RustROAD` electrostatic placement.
// 3. `density_windows_u64`: Exact 64-bit integer Manhattan rectangle-to-window overlap area
//    accumulation for `RustDRC` sliding-window metal density.
// 4. `wl1_hash_step`: Permutation-invariant 64-bit CSR neighbor color refinement for `RustLVS`.

#include <metal_stdlib>
using namespace metal;

struct DctParams {
    uint nx;
    uint ny;
    uint _pad0;
    uint _pad1;
};

struct WaParams {
    uint n_nets;
    float gamma;
    float inv_gamma;
    uint _pad0;
};

struct DensityParams {
    uint n_rects;
    uint n_windows;
    uint _pad0;
    uint _pad1;
};

struct Wl1Params {
    uint n_verts;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Separable matrix-vector along X: out[y * nx + u] = sum_x mat_x[u * nx + x] * inp[y * nx + x]
kernel void dct2d_pass_x(
    device const float* mat_x [[buffer(0)]],
    device const float* inp   [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant DctParams& prm   [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]
) {
    uint u = gid.x;
    uint y = gid.y;
    if (u >= prm.nx || y >= prm.ny) return;
    device const float* mrow = mat_x + (ulong)u * prm.nx;
    device const float* irow = inp + (ulong)y * prm.nx;
    float acc = 0.0f;
    for (uint x = 0u; x < prm.nx; x++) {
        acc = fma(mrow[x], irow[x], acc);
    }
    out[(ulong)y * prm.nx + u] = acc;
}

// Separable matrix-vector along Y: out[v * nx + u] = sum_y mat_y[v * ny + y] * inp[y * nx + u]
kernel void dct2d_pass_y(
    device const float* mat_y [[buffer(0)]],
    device const float* inp   [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant DctParams& prm   [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]
) {
    uint u = gid.x;
    uint v = gid.y;
    if (u >= prm.nx || v >= prm.ny) return;
    device const float* mrow = mat_y + (ulong)v * prm.ny;
    float acc = 0.0f;
    for (uint y = 0u; y < prm.ny; y++) {
        acc = fma(mrow[y], inp[(ulong)y * prm.nx + u], acc);
    }
    out[(ulong)v * prm.nx + u] = acc;
}

// Elementwise spectral Poisson scaling: phi_hat[k] = rho_hat[k] * inv_lambda[k].
kernel void poisson_spectral_scale(
    device float* coeff             [[buffer(0)]],
    device const float* inv_lambda  [[buffer(1)]],
    constant DctParams& prm         [[buffer(2)]],
    uint gid                        [[thread_position_in_grid]]
) {
    uint n = prm.nx * prm.ny;
    if (gid < n) {
        coeff[gid] *= inv_lambda[gid];
    }
}

// Per-net Weighted-Average (WA) wirelength & per-pin analytic gradient (1 thread per net).
kernel void wa_wirelength_nets(
    device const uint* net_ptr  [[buffer(0)]],
    device const uint* pin_cell [[buffer(1)]],
    device const float* pin_ox  [[buffer(2)]],
    device const float* pin_oy  [[buffer(3)]],
    device const float* cell_x  [[buffer(4)]],
    device const float* cell_y  [[buffer(5)]],
    device const float* net_w   [[buffer(6)]],
    device float* pin_gx        [[buffer(7)]],
    device float* pin_gy        [[buffer(8)]],
    device float* net_wl        [[buffer(9)]],
    constant WaParams& prm      [[buffer(10)]],
    uint net                    [[thread_position_in_grid]]
) {
    if (net >= prm.n_nets) return;
    uint beg = net_ptr[net];
    uint end = net_ptr[net + 1u];
    uint deg = end - beg;
    if (deg < 2u) {
        net_wl[net] = 0.0f;
        for (uint p = beg; p < end; p++) {
            pin_gx[p] = 0.0f;
            pin_gy[p] = 0.0f;
        }
        return;
    }
    float xmin = 1e30f, xmax = -1e30f;
    float ymin = 1e30f, ymax = -1e30f;
    for (uint p = beg; p < end; p++) {
        uint c = pin_cell[p];
        float px = cell_x[c] + pin_ox[p];
        float py = cell_y[c] + pin_oy[p];
        xmin = min(xmin, px);
        xmax = max(xmax, px);
        ymin = min(ymin, py);
        ymax = max(ymax, py);
    }
    float inv_g = prm.inv_gamma;
    float spx = 0.0f, smx = 0.0f, wpx = 0.0f, wmx = 0.0f;
    float spy = 0.0f, smy = 0.0f, wpy = 0.0f, wmy = 0.0f;
    for (uint p = beg; p < end; p++) {
        uint c = pin_cell[p];
        float px = cell_x[c] + pin_ox[p];
        float py = cell_y[c] + pin_oy[p];
        float epx = exp(clamp((px - xmax) * inv_g, -80.0f, 0.0f));
        float emx = exp(clamp((xmin - px) * inv_g, -80.0f, 0.0f));
        float epy = exp(clamp((py - ymax) * inv_g, -80.0f, 0.0f));
        float emy = exp(clamp((ymin - py) * inv_g, -80.0f, 0.0f));
        spx += epx; smx += emx;
        wpx += px * epx; wmx += px * emx;
        spy += epy; smy += emy;
        wpy += py * epy; wmy += py * emy;
    }
    float x_hi = wpx / spx;
    float x_lo = wmx / smx;
    float y_hi = wpy / spy;
    float y_lo = wmy / smy;
    float w = net_w[net];
    net_wl[net] = w * ((x_hi - x_lo) + (y_hi - y_lo));
    for (uint p = beg; p < end; p++) {
        uint c = pin_cell[p];
        float px = cell_x[c] + pin_ox[p];
        float py = cell_y[c] + pin_oy[p];
        float epx = exp(clamp((px - xmax) * inv_g, -80.0f, 0.0f));
        float emx = exp(clamp((xmin - px) * inv_g, -80.0f, 0.0f));
        float epy = exp(clamp((py - ymax) * inv_g, -80.0f, 0.0f));
        float emy = exp(clamp((ymin - py) * inv_g, -80.0f, 0.0f));
        float gx = (epx / spx) * (1.0f + (px - x_hi) * inv_g)
                 - (emx / smx) * (1.0f - (px - x_lo) * inv_g);
        float gy = (epy / spy) * (1.0f + (py - y_hi) * inv_g)
                 - (emy / smy) * (1.0f - (py - y_lo) * inv_g);
        pin_gx[p] = w * gx;
        pin_gy[p] = w * gy;
    }
}

// Exact 64-bit integer Manhattan sliding-window overlap area accumulation (1 thread per window).
// `rects` and `windows` are `[x0, y0, x1, y1]` in shifted non-negative int64 coordinates.
// Assumes disjoint Manhattan rectangles (from DRC region decomposition).
kernel void density_windows_u64(
    device const long4* rects   [[buffer(0)]],
    device const long4* windows [[buffer(1)]],
    device ulong* areas         [[buffer(2)]],
    constant DensityParams& prm [[buffer(3)]],
    uint wid                    [[thread_position_in_grid]]
) {
    if (wid >= prm.n_windows) return;
    long4 win = windows[wid];
    ulong acc = 0UL;
    for (uint r = 0u; r < prm.n_rects; r++) {
        long4 bx = rects[r];
        long x0 = max(win.x, bx.x);
        long x1 = min(win.z, bx.z);
        if (x1 <= x0) continue;
        long y0 = max(win.y, bx.y);
        long y1 = min(win.w, bx.w);
        if (y1 <= y0) continue;
        acc += (ulong)(x1 - x0) * (ulong)(y1 - y0);
    }
    areas[wid] = acc;
}

inline ulong splitmix64(ulong x) {
    x += 0x9E3779B97F4A7C15UL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9UL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBUL;
    return x ^ (x >> 31u);
}

// 1-WL bipartite graph color refinement step (1 thread per vertex):
// Combines vertex's current color with a permutation-invariant multiset hash of `(role, nbr_color)`
// using 3 independent symmetric accumulators (sum, xor, product-mix) for collision-free 64-bit refinement.
kernel void wl1_hash_step(
    device const uint* adj_ptr   [[buffer(0)]],
    device const uint* adj_nbr   [[buffer(1)]],
    device const uint* adj_role  [[buffer(2)]],
    device const ulong* colors   [[buffer(3)]],
    device ulong* next_colors    [[buffer(4)]],
    constant Wl1Params& prm      [[buffer(5)]],
    uint v                       [[thread_position_in_grid]]
) {
    if (v >= prm.n_verts) return;
    uint beg = adj_ptr[v];
    uint end = adj_ptr[v + 1u];
    ulong sum_h = 0UL;
    ulong xor_h = 0UL;
    ulong sq_h  = 0UL;
    for (uint e = beg; e < end; e++) {
        ulong nc = colors[adj_nbr[e]];
        ulong role = (ulong)adj_role[e];
        ulong h1 = splitmix64(nc ^ (role * 0xD6E8FEB86659FD93UL));
        ulong h2 = splitmix64(nc + role * 0x9E3779B97F4A7C15UL + 1UL);
        sum_h += h1;
        xor_h ^= h2;
        sq_h  += h1 * (h2 | 1UL);
    }
    ulong deg = (ulong)(end - beg);
    ulong combined = splitmix64(colors[v] ^ (deg * 0xA0761D6478BD642FUL));
    combined ^= splitmix64(sum_h + 0xE7037ED1A0B428DBUL);
    combined = splitmix64(combined ^ xor_h);
    combined = splitmix64(combined + sq_h);
    next_colors[v] = combined;
}
