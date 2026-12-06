// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

#include <metal_stdlib>
using namespace metal;

#define TG 256u

struct Fd3dParams {
    uint nx;
    uint ny;
    uint nz;
    uint n_grid;
    uint n_rhs;
    uint groups_per_rhs;
    uint n_quads;
    uint _pad1;
};

struct CsrParams {
    uint n;
    uint num_groups;
    uint _pad0;
    uint _pad1;
};

struct ReduceParams {
    uint num_groups;
    uint n_rhs;
    uint _pad0;
    uint _pad1;
};

struct GemmParams {
    uint m;
    uint k;
    uint n_cols;
    uint _pad0;
};

// Fast SIMD-group + threadgroup reduction (2 barriers total instead of 8!).
inline float tg_sum(float val, uint tid, threadgroup float* sh) {
    float s = simd_sum(val);
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (tid < (TG >> 5u)) ? sh[tid] : 0.0f;
    total = simd_sum(total);
    return total;
}

inline float4 tg_sum4(float4 val, uint tid, threadgroup float4* sh) {
    float4 s = float4(simd_sum(val.x), simd_sum(val.y), simd_sum(val.z), simd_sum(val.w));
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = (tid < (TG >> 5u)) ? sh[tid] : float4(0.0f);
    total = float4(simd_sum(total.x), simd_sum(total.y), simd_sum(total.z), simd_sum(total.w));
    return total;
}

// 1. Vectorized 4-RHS-at-once 3D 7-point FVM stencil SpMV + partial dot(p, ap).
// Loads stencil coefficients (wx, wy, wz, diag) ONCE per 4 RHS vectors and uses native float4!
// Layout of p and ap: [quad * n_grid + id] as float4 (4 RHS interleaved per node).
kernel void fd3d_spmv_pap_v4(
    device const float* wx      [[buffer(0)]],
    device const float* wy      [[buffer(1)]],
    device const float* wz      [[buffer(2)]],
    device const float* diag    [[buffer(3)]],
    device const float* inv_d   [[buffer(4)]],
    device const float4* p      [[buffer(5)]],
    device float4* ap           [[buffer(6)]],
    device float4* partial_pap  [[buffer(7)]],
    constant Fd3dParams& prm    [[buffer(8)]],
    uint2 gid                   [[thread_position_in_grid]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    threadgroup float4 sh[8];
    uint id = gid.x;
    uint q = tgid.y;
    float4 prod = float4(0.0f);
    if (id < prm.n_grid) {
        ulong base = (ulong)q * (ulong)prm.n_grid;
        if (inv_d[id] == 0.0f) {
            ap[base + id] = float4(0.0f);
        } else {
            uint nxy = prm.nx * prm.ny;
            uint iz = id / nxy;
            uint rem = id - iz * nxy;
            uint iy = rem / prm.nx;
            uint ix = rem - iy * prm.nx;
            float4 pi = p[base + id];
            float4 acc = diag[id] * pi;
            if (ix > 0u)          acc -= wx[id - 1u]     * p[base + id - 1u];
            if (ix + 1u < prm.nx) acc -= wx[id]          * p[base + id + 1u];
            if (iy > 0u)          acc -= wy[id - prm.nx] * p[base + id - prm.nx];
            if (iy + 1u < prm.ny) acc -= wy[id]          * p[base + id + prm.nx];
            if (iz > 0u)          acc -= wz[id - nxy]    * p[base + id - nxy];
            if (iz + 1u < prm.nz) acc -= wz[id]          * p[base + id + nxy];
            ap[base + id] = acc;
            prod = pi * acc;
        }
    }
    float4 tot = tg_sum4(prod, tid, sh);
    if (tid == 0u) {
        partial_pap[q * prm.groups_per_rhs + tgid.x] = tot;
    }
}

// 2. Reduce per-group float4 partial sums into alpha[quad] (1 threadgroup per quad).
kernel void reduce_groups_alpha_v4(
    device const float4* partial_pap [[buffer(0)]],
    device const float4* rz          [[buffer(1)]],
    device float4* alpha             [[buffer(2)]],
    constant ReduceParams& prm       [[buffer(3)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]
) {
    threadgroup float4 sh[8];
    uint q = tgid;
    if (q >= prm.n_rhs) return;
    float4 acc = float4(0.0f);
    uint off = q * prm.num_groups;
    for (uint i = tid; i < prm.num_groups; i += TG) {
        acc += partial_pap[off + i];
    }
    float4 pap = tg_sum4(acc, tid, sh);
    if (tid == 0u) {
        float4 rzv = rz[q];
        float4 a;
        a.x = (pap.x > 1e-30f && isfinite(pap.x)) ? (rzv.x / pap.x) : 0.0f;
        a.y = (pap.y > 1e-30f && isfinite(pap.y)) ? (rzv.y / pap.y) : 0.0f;
        a.z = (pap.z > 1e-30f && isfinite(pap.z)) ? (rzv.z / pap.z) : 0.0f;
        a.w = (pap.w > 1e-30f && isfinite(pap.w)) ? (rzv.w / pap.w) : 0.0f;
        alpha[q] = a;
    }
}

// 3. Fused float4 x += alpha*p, r -= alpha*ap, partial dot(r, inv_d*r) (zero z buffer in DRAM!).
kernel void pcg_update_xr_rz_v4(
    device const float* inv_d   [[buffer(0)]],
    device const float4* p      [[buffer(1)]],
    device const float4* ap     [[buffer(2)]],
    device const float4* alpha  [[buffer(3)]],
    device float4* x            [[buffer(4)]],
    device float4* r            [[buffer(5)]],
    device float4* partial_rz   [[buffer(6)]],
    constant Fd3dParams& prm    [[buffer(7)]],
    uint2 gid                   [[thread_position_in_grid]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    threadgroup float4 sh[8];
    uint id = gid.x;
    uint q = tgid.y;
    float4 rz_loc = float4(0.0f);
    if (id < prm.n_grid) {
        ulong idx = (ulong)q * (ulong)prm.n_grid + (ulong)id;
        float invd = inv_d[id];
        if (invd != 0.0f) {
            float4 a = alpha[q];
            x[idx] += a * p[idx];
            float4 ri = r[idx] - a * ap[idx];
            r[idx] = ri;
            rz_loc = ri * (ri * invd);
        }
    }
    float4 tot = tg_sum4(rz_loc, tid, sh);
    if (tid == 0u) {
        partial_rz[q * prm.groups_per_rhs + tgid.x] = tot;
    }
}

// 4. Reduce float4 rz_new -> beta[quad].
kernel void reduce_groups_beta_v4(
    device const float4* partial_rz [[buffer(0)]],
    device float4* rz               [[buffer(1)]],
    device float4* beta             [[buffer(2)]],
    constant ReduceParams& prm      [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    threadgroup float4 sh[8];
    uint q = tgid;
    if (q >= prm.n_rhs) return;
    float4 acc = float4(0.0f);
    uint off = q * prm.num_groups;
    for (uint i = tid; i < prm.num_groups; i += TG) {
        acc += partial_rz[off + i];
    }
    float4 rz_new = tg_sum4(acc, tid, sh);
    if (tid == 0u) {
        float4 rz_old = rz[q];
        float4 b;
        b.x = (rz_old.x > 1e-30f && isfinite(rz_new.x)) ? (rz_new.x / rz_old.x) : 0.0f;
        b.y = (rz_old.y > 1e-30f && isfinite(rz_new.y)) ? (rz_new.y / rz_old.y) : 0.0f;
        b.z = (rz_old.z > 1e-30f && isfinite(rz_new.z)) ? (rz_new.z / rz_old.z) : 0.0f;
        b.w = (rz_old.w > 1e-30f && isfinite(rz_new.w)) ? (rz_new.w / rz_old.w) : 0.0f;
        beta[q] = b;
        rz[q] = rz_new;
    }
}

// 5. Update float4 search direction p = r * inv_d + beta * p (zero z buffer!).
kernel void pcg_update_p_v4(
    device const float* inv_d [[buffer(0)]],
    device const float4* r    [[buffer(1)]],
    device const float4* beta [[buffer(2)]],
    device float4* p          [[buffer(3)]],
    constant Fd3dParams& prm  [[buffer(4)]],
    uint2 gid                 [[thread_position_in_grid]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint id = gid.x;
    uint q = tgid.y;
    if (id < prm.n_grid) {
        ulong idx = (ulong)q * (ulong)prm.n_grid + (ulong)id;
        p[idx] = fma(beta[q], p[idx], r[idx] * inv_d[id]);
    }
}

// Scalar 1-RHS kernels for general CSR PCG (using fast simd_sum!).
kernel void reduce_groups_alpha(
    device const float* partial_pap [[buffer(0)]],
    device const float* rz          [[buffer(1)]],
    device float* alpha             [[buffer(2)]],
    constant ReduceParams& prm      [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]]
) {
    threadgroup float sh[8];
    uint rhs = tgid;
    if (rhs >= prm.n_rhs) return;
    float acc = 0.0f;
    uint off = rhs * prm.num_groups;
    for (uint i = tid; i < prm.num_groups; i += TG) {
        acc += partial_pap[off + i];
    }
    float pap = tg_sum(acc, tid, sh);
    if (tid == 0u) {
        float rzv = rz[rhs];
        alpha[rhs] = (pap > 1e-30f && isfinite(pap)) ? (rzv / pap) : 0.0f;
    }
}

kernel void pcg_update_xr_rz(
    device const float* inv_d   [[buffer(0)]],
    device const float* p       [[buffer(1)]],
    device const float* ap      [[buffer(2)]],
    device const float* alpha   [[buffer(3)]],
    device float* x             [[buffer(4)]],
    device float* r             [[buffer(5)]],
    device float* z             [[buffer(6)]],
    device float* partial_rz    [[buffer(7)]],
    constant Fd3dParams& prm    [[buffer(8)]],
    uint2 gid                   [[thread_position_in_grid]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint2 tid2                  [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    threadgroup float sh[8];
    uint id = gid.x;
    uint rhs = tgid.y;
    float rz_loc = 0.0f;
    if (id < prm.n_grid) {
        ulong idx = (ulong)rhs * (ulong)prm.n_grid + (ulong)id;
        float a = alpha[rhs];
        float invd = inv_d[id];
        if (invd != 0.0f) {
            x[idx] += a * p[idx];
            float ri = r[idx] - a * ap[idx];
            r[idx] = ri;
            float zi = ri * invd;
            z[idx] = zi;
            rz_loc = ri * zi;
        }
    }
    float tot = tg_sum(rz_loc, tid, sh);
    if (tid == 0u) {
        partial_rz[rhs * prm.groups_per_rhs + tgid.x] = tot;
    }
}

kernel void reduce_groups_beta(
    device const float* partial_rz [[buffer(0)]],
    device float* rz               [[buffer(1)]],
    device float* beta             [[buffer(2)]],
    constant ReduceParams& prm     [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    threadgroup float sh[8];
    uint rhs = tgid;
    if (rhs >= prm.n_rhs) return;
    float acc = 0.0f;
    uint off = rhs * prm.num_groups;
    for (uint i = tid; i < prm.num_groups; i += TG) {
        acc += partial_rz[off + i];
    }
    float rz_new = tg_sum(acc, tid, sh);
    if (tid == 0u) {
        float rz_old = rz[rhs];
        beta[rhs] = (rz_old > 1e-30f && isfinite(rz_new)) ? (rz_new / rz_old) : 0.0f;
        rz[rhs] = rz_new;
    }
}

kernel void pcg_update_p(
    device const float* z     [[buffer(0)]],
    device const float* beta  [[buffer(1)]],
    device float* p           [[buffer(2)]],
    constant Fd3dParams& prm  [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint id = gid.x;
    uint rhs = tgid.y;
    if (id < prm.n_grid) {
        ulong idx = (ulong)rhs * (ulong)prm.n_grid + (ulong)id;
        p[idx] = fma(beta[rhs], p[idx], z[idx]);
    }
}

// 6. General symmetric CSR SpMV + partial dot(p, ap) for single-RHS PCG (RustROAD IR-drop).
kernel void csr_spmv_pap(
    device const uint* row_ptr  [[buffer(0)]],
    device const uint* col_idx  [[buffer(1)]],
    device const float* vals    [[buffer(2)]],
    device const float* p       [[buffer(3)]],
    device float* ap            [[buffer(4)]],
    device float* partial_pap   [[buffer(5)]],
    constant CsrParams& prm     [[buffer(6)]],
    uint gid                    [[thread_position_in_grid]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]]
) {
    threadgroup float sh[8];
    float prod = 0.0f;
    if (gid < prm.n) {
        uint start = row_ptr[gid];
        uint end = row_ptr[gid + 1u];
        float acc = 0.0f;
        for (uint j = start; j < end; j++) {
            acc = fma(vals[j], p[col_idx[j]], acc);
        }
        ap[gid] = acc;
        prod = p[gid] * acc;
    }
    float tot = tg_sum(prod, tid, sh);
    if (tid == 0u) {
        partial_pap[tgid] = tot;
    }
}

// 7. Dense tiled MatMat/MatVec Y = A * X (m x k) * (k x n_cols) in FP32 with tiled K-loop.
kernel void dense_matvec_f32(
    device const float* a      [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant GemmParams& prm   [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= prm.m || col >= prm.n_cols) return;
    device const float* a_row = a + (ulong)row * (ulong)prm.k;
    float acc = 0.0f;
    for (uint kk = 0u; kk < prm.k; kk++) {
        acc = fma(a_row[kk], x[(ulong)kk * (ulong)prm.n_cols + col], acc);
    }
    y[(ulong)row * (ulong)prm.n_cols + col] = acc;
}
