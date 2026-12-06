// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Apple Silicon Metal backend of the cut-pass task (COMPUTE-REQ-0104): pure 32-bit integer MSL
//! kernels (`node_cuts` and `chosen_rows`), one threadgroup of 128 threads per node, encoding all
//! levels of a pass into a single `MTLCommandBuffer` over UMA shared buffers.
//!
//! Because every word in the cut-pass task is exact 32-bit integer arithmetic (`u32`), Metal
//! produces bit-for-bit identical cuts and choices to both the CPU and CUDA backends.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use super::pack::{self, BLOCK, CW, Packed};
use super::{
    CutPassBackend, CutPassProblem, CutPassSession, PassCosts, PassOutput, PassStats, Readback,
};
use crate::ComputeError;
use crate::metal::{MetalBuffer, MetalDevice, MetalPipeline, MtlSize};

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

#define INF_B 0xFFFFFFFFu
#define ZERO_B 0x80000000u
#define AF_MAX 1073741824u
#define NONE 0xFFFFFFFFu
#define CW 11u
#define SW 12u
#define U 128u

struct NodeCutsParams {
    uint ord_off;
    uint chunk_base;
    uint n_nodes;
    uint slots;
    uint max_cuts;
    uint kmax;
    uint mode;
    uint d_inv;
    uint a_inv;
    uint nkeys;
    uint moff;
    uint coff;
    uint scr_words;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ChosenRowsParams {
    uint n_nodes;
    uint slots;
};

inline void swap_adj(thread uint &lo, thread uint &hi, uint k) {
    if (k < 4u) {
        uint keep = k == 0u ? 0x99999999u : k == 1u ? 0xC3C3C3C3u : k == 2u ? 0xF00FF00Fu : 0xFF0000FFu;
        uint up   = k == 0u ? 0x22222222u : k == 1u ? 0x0C0C0C0Cu : k == 2u ? 0x00F000F0u : 0x0000FF00u;
        uint s = 1u << k;
        lo = (lo & keep) | ((lo & up) << s) | ((lo >> s) & up);
        hi = (hi & keep) | ((hi & up) << s) | ((hi >> s) & up);
    } else {
        uint nlo = (lo & 0x0000FFFFu) | (hi << 16u);
        uint nhi = (lo >> 16u) | (hi & 0xFFFF0000u);
        lo = nlo;
        hi = nhi;
    }
}

inline bool depends(uint lo, uint hi, uint i) {
    if (i == 5u) return lo != hi;
    uint vm = i == 0u ? 0xAAAAAAAAu : i == 1u ? 0xCCCCCCCCu : i == 2u ? 0xF0F0F0F0u : i == 3u ? 0xFF00FF00u : 0xFFFF0000u;
    uint s = 1u << i;
    return ((((lo >> s) ^ lo) & ~vm) | (((hi >> s) ^ hi) & ~vm)) != 0u;
}

inline uint add_arr(uint a, uint d) {
    if (a == INF_B) return INF_B;
    return a > INF_B - 1u - d ? INF_B - 1u : a + d;
}

inline uint af_add(uint a, uint b) {
    uint s = a + b;
    return s < AF_MAX ? s : AF_MAX;
}

inline uint af_share(uint af, uint fo2) {
    return (af * 2u) / (fo2 > 2u ? fo2 : 2u);
}

inline bool better(uint aarr, uint aaf, uint barr, uint baf, uint limit, bool area) {
    if (barr == INF_B) return aarr != INF_B;
    if (area) {
        bool fa = aarr <= limit, fb = barr <= limit;
        if (fa != fb) return fa;
        if (!fa) return aarr < barr;
        if (aaf != baf) return aaf < baf;
        return aarr < barr;
    }
    if (aarr != barr) return aarr < barr;
    return aaf < baf;
}

struct MergedCut {
    uint l[6];
    uint n;
    uint lo;
    uint hi;
    bool ok;
};

inline uint get_leaf(thread const uint (&u)[6], uint idx) {
    switch (idx) {
        case 0u: return u[0];
        case 1u: return u[1];
        case 2u: return u[2];
        case 3u: return u[3];
        case 4u: return u[4];
        default: return u[5];
    }
}

inline void set_leaf(thread uint (&u)[6], uint idx, uint val) {
    switch (idx) {
        case 0u: u[0] = val; break;
        case 1u: u[1] = val; break;
        case 2u: u[2] = val; break;
        case 3u: u[3] = val; break;
        case 4u: u[4] = val; break;
        default: u[5] = val; break;
    }
}

inline MergedCut merge_cuts(
    device const uint* a, bool ca,
    device const uint* b, bool cb,
    uint k
) {
    MergedCut res;
    res.ok = false;
    res.n = 0u;
    res.lo = 0u;
    res.hi = 0u;
    res.l[0] = 0u; res.l[1] = 0u; res.l[2] = 0u; res.l[3] = 0u; res.l[4] = 0u; res.l[5] = 0u;

    uint na = a[6], nb = b[6];
    if (popcount(a[9] | b[9]) + popcount(a[10] | b[10]) > k) return res;
    uint u[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    uint i = 0u, j = 0u, n = 0u;
    while (i < na || j < nb) {
        uint x;
        if (j >= nb || (i < na && a[i] < b[j])) { x = a[i]; i++; }
        else if (i >= na || b[j] < a[i]) { x = b[j]; j++; }
        else { x = a[i]; i++; j++; }
        if (n >= k) return res;
        set_leaf(u, n, x);
        n++;
    }
    uint alo = a[7], ahi = a[8], blo = b[7], bhi = b[8];
    for (int q = (int)na - 1; q >= 0; q--) {
        uint aq = a[q];
        uint to = 0u;
        while (to < n && get_leaf(u, to) != aq) to++;
        for (uint s = (uint)q; s < to; s++) swap_adj(alo, ahi, s);
    }
    for (int q = (int)nb - 1; q >= 0; q--) {
        uint bq = b[q];
        uint to = 0u;
        while (to < n && get_leaf(u, to) != bq) to++;
        for (uint s = (uint)q; s < to; s++) swap_adj(blo, bhi, s);
    }
    if (ca) { alo = ~alo; ahi = ~ahi; }
    if (cb) { blo = ~blo; bhi = ~bhi; }
    uint lo = alo & blo, hi = ahi & bhi;
    uint q = 0u;
    while (q < n) {
        if (depends(lo, hi, q)) { q++; continue; }
        for (uint s = q; s < 5u; s++) swap_adj(lo, hi, s);
        for (uint t = q; t + 1u < n; t++) set_leaf(u, t, get_leaf(u, t + 1u));
        n--;
    }
    res.l[0] = (0u < n) ? u[0] : 0u;
    res.l[1] = (1u < n) ? u[1] : 0u;
    res.l[2] = (2u < n) ? u[2] : 0u;
    res.l[3] = (3u < n) ? u[3] : 0u;
    res.l[4] = (4u < n) ? u[4] : 0u;
    res.l[5] = (5u < n) ? u[5] : 0u;
    res.n = n;
    res.lo = lo;
    res.hi = hi;
    res.ok = (n != 0u);
    return res;
}

inline bool cand_less(device const uint* x, device const uint* y, bool area) {
    uint xa = x[10], ya = y[10];
    uint xf = x[11], yf = y[11];
    if (area) {
        if (xf != yf) return xf < yf;
        if (x[1] != y[1]) return x[1] < y[1];
        if (xa != ya) return xa < ya;
    } else {
        if (xa != ya) return xa < ya;
        if (x[1] != y[1]) return x[1] < y[1];
        if (xf != yf) return xf < yf;
    }
    return x[0] < y[0];
}

kernel void node_cuts(
    device const uint* nodes  [[buffer(0)]],
    device uint* cuts         [[buffer(1)]],
    device uint* best         [[buffer(2)]],
    device const uint* lib    [[buffer(3)]],
    device const uint* costs  [[buffer(4)]],
    device uint* scratch      [[buffer(5)]],
    constant NodeCutsParams& prm [[buffer(6)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uint cnt[U];
    threadgroup uint off[U];
    threadgroup uint sv[8];
    threadgroup uint sarr[2];
    threadgroup uint saf[2];
    threadgroup uint simp[2];
    threadgroup uint sp[14];
    threadgroup uint sfr[3];

    const bool area = (prm.mode & 1u) != 0u;
    const bool has_req = (prm.mode & 2u) != 0u;
    const uint n_nodes = prm.n_nodes;
    const uint slots = prm.slots;
    const uint max_cuts = prm.max_cuts;
    const uint kmax = prm.kmax;
    const uint node = nodes[prm.ord_off + prm.chunk_base + bid];
    const uint l0 = nodes[2u * node], l1 = nodes[2u * node + 1u];
    const uint f0 = l0 >> 1u, f1 = l1 >> 1u;
    const uint na = cuts[f0], nb = cuts[f1];
    const uint P = na * nb;
    const uint pcap = slots * slots + 2u;

    device uint* scr = scratch + (ulong)bid * (ulong)prm.scr_words;
    device uint* cand = scr;
    device uint* idx = scr + pcap * SW;
    device uint* flag = idx + pcap;
    device uint* rank = flag + pcap;
    device uint* res = rank + pcap;
    device const uint* rows = cuts + n_nodes;
    device const uint* fo2 = costs;

    // Phase 1: merge pairs in contiguous range per thread.
    const uint R = (P + U - 1u) / U;
    const uint beg = tid * R;
    const uint end = min(P, beg + R);
    uint c = 0u;
    for (uint p = beg; p < end; p++) {
        uint ia = p / nb, ib = p % nb;
        device const uint* ra = rows + ((ulong)f0 * slots + ia) * CW;
        device const uint* rb = rows + ((ulong)f1 * slots + ib) * CW;
        MergedCut mc = merge_cuts(ra, (l0 & 1u) != 0u, rb, (l1 & 1u) != 0u, kmax);
        if (!mc.ok) continue;
        device uint* x = cand + (beg + c) * SW;
        x[0] = p;
        x[1] = mc.n;
        x[2] = mc.l[0];
        x[3] = mc.l[1];
        x[4] = mc.l[2];
        x[5] = mc.l[3];
        x[6] = mc.l[4];
        x[7] = mc.l[5];
        x[8] = mc.lo;
        x[9] = mc.hi;
        uint karr = ZERO_B;
        uint kaf = 0u;
        for (uint t = 0u; t < mc.n; t++) {
            uint l = x[2u + t];
            device const uint* bl = best + 6u * l;
            uint a0 = bl[1], a1 = bl[4];
            uint m = a0 < a1 ? a0 : a1;
            if (m > karr) karr = m;
            uint af0 = bl[2], af1 = bl[5];
            kaf = af_add(kaf, af_share(af0 < af1 ? af0 : af1, fo2[l]));
        }
        x[10] = karr;
        x[11] = kaf;
        c++;
    }
    cnt[tid] = c;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint s = 0u;
        for (uint u2 = 0u; u2 < U; u2++) { off[u2] = s; s += cnt[u2]; }
        for (uint j = 0u; j < 2u; j++) {
            sp[7u * j] = 0u;
            uint code = best[6u * node + 3u * j];
            if (has_req && costs[n_nodes + 2u * node + j] != INF_B && (code & 7u) == 4u) {
                device const uint* pr = rows + ((ulong)node * slots + ((code >> 3u) & 0x7Fu)) * CW;
                device uint* x = cand + (P + j) * SW;
                x[0] = P + j;
                x[1] = pr[6];
                for (uint t = 0u; t < 6u; t++) x[2u + t] = pr[t];
                x[8] = pr[7];
                x[9] = pr[8];
                uint karr = ZERO_B;
                uint kaf = 0u;
                for (uint t = 0u; t < pr[6]; t++) {
                    uint l = pr[t];
                    device const uint* bl = best + 6u * l;
                    uint a0 = bl[1], a1 = bl[4];
                    uint m = a0 < a1 ? a0 : a1;
                    if (m > karr) karr = m;
                    uint af0 = bl[2], af1 = bl[5];
                    kaf = af_add(kaf, af_share(af0 < af1 ? af0 : af1, fo2[l]));
                }
                x[10] = karr;
                x[11] = kaf;
                idx[s] = P + j;
                s++;
                sp[7u * j] = pr[6];
                for (uint t = 0u; t < 6u; t++) sp[7u * j + 1u + t] = pr[t];
            }
        }
        sv[0] = s;
        sv[2] = NONE;
        sv[3] = NONE;
        sv[4] = NONE;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint j = 0u; j < c; j++) idx[off[tid] + j] = beg + j;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint V = sv[0];
    // Phase 2: mark duplicates.
    for (uint i = tid; i < V; i += U) {
        device const uint* xi = cand + idx[i] * SW;
        uint dup = 0u;
        for (uint j = 0u; j < i && !dup; j++) {
            device const uint* xj = cand + idx[j] * SW;
            if (xj[1] != xi[1]) continue;
            bool same = true;
            for (uint t = 0u; t < xi[1]; t++) {
                if (xj[2u + t] != xi[2u + t]) { same = false; break; }
            }
            if (same) dup = 1u;
        }
        flag[i] = dup;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Phase 3: rank unique candidates.
    const uint two_lo = f0 < f1 ? f0 : f1;
    const uint two_hi = f0 < f1 ? f1 : f0;
    uint uniq = 0u;
    for (uint i = tid; i < V; i += U) {
        if (flag[i] != 0u) continue;
        uniq++;
        device const uint* xi = cand + idx[i] * SW;
        uint r = 0u;
        for (uint j = 0u; j < V; j++) {
            if (j == i || flag[j] != 0u) continue;
            if (cand_less(cand + idx[j] * SW, xi, area)) r++;
        }
        rank[i] = r;
        if (xi[1] == 2u && xi[2] == two_lo && xi[3] == two_hi) sv[2] = r;
        for (uint j = 0u; j < 2u; j++) {
            if (sp[7u * j] == 0u || sp[7u * j] != xi[1]) continue;
            bool same = true;
            for (uint t = 0u; t < xi[1]; t++) {
                if (sp[7u * j + 1u + t] != xi[2u + t]) same = false;
            }
            if (same) sv[3u + j] = r;
        }
    }
    cnt[tid] = uniq;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint k = 0u;
        for (uint u2 = 0u; u2 < U; u2++) k += cnt[u2];
        uint kept = k < max_cuts ? k : max_cuts;
        sv[1] = kept;
        uint nf = 0u;
        for (uint j = 0u; j < 3u; j++) {
            uint r = sv[2u + j];
            if (r == NONE || nf >= max_cuts) continue;
            bool dup = false;
            for (uint q = 0u; q < nf; q++) if (sfr[q] == r) dup = true;
            if (!dup) { sfr[nf] = r; nf++; }
        }
        sv[5] = nf;
        cuts[node] = kept + 1u;
        device uint* tr = cuts + n_nodes + ((ulong)node * slots + kept) * CW;
        tr[0] = node;
        for (uint t = 1u; t < 6u; t++) tr[t] = 0u;
        tr[6] = 1u;
        tr[7] = 0xAAAAAAAAu;
        tr[8] = 0xAAAAAAAAu;
        uint m = node % 64u;
        tr[9] = m < 32u ? (1u << m) : 0u;
        tr[10] = m < 32u ? 0u : (1u << (m - 32u));
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint kept = sv[1];
    const uint nf = sv[5];
    // Phase 4: write kept cuts in rank order.
    for (uint i = tid; i < V; i += U) {
        if (flag[i] != 0u) continue;
        uint r = rank[i];
        uint below = 0u;
        bool forced = false;
        for (uint q = 0u; q < nf; q++) {
            if (sfr[q] < r) below++;
            if (sfr[q] == r) forced = true;
        }
        uint slot = NONE;
        if (forced) {
            uint o = r - below;
            slot = below + (o < max_cuts - nf ? o : max_cuts - nf);
        } else if (r - below < max_cuts - nf) {
            slot = r;
        }
        if (slot == NONE) continue;
        device const uint* xi = cand + idx[i] * SW;
        device uint* row = cuts + n_nodes + ((ulong)node * slots + slot) * CW;
        uint n = xi[1];
        uint slo = 0u, shi = 0u;
        for (uint t = 0u; t < 6u; t++) row[t] = xi[2u + t];
        for (uint t = 0u; t < n; t++) {
            uint m = xi[2u + t] % 64u;
            if (m < 32u) slo |= 1u << m; else shi |= 1u << (m - 32u);
        }
        row[6] = n;
        row[7] = xi[8];
        row[8] = xi[9];
        row[9] = slo;
        row[10] = shi;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Phase 5: best library cell match per (kept cut, phase).
    for (uint q = tid; q < kept * 2u; q += U) {
        uint ci = q >> 1u, ph = q & 1u;
        device const uint* row = cuts + n_nodes + ((ulong)node * slots + ci) * CW;
        uint n = row[6];
        uint lo = row[7], hi = row[8];
        if (ph != 0u) { lo = ~lo; hi = ~hi; }
        if (n < 6u) { hi = 0u; if (n < 5u) lo &= (1u << (1u << n)) - 1u; }
        uint a = 0u, b = prm.nkeys;
        while (a < b) {
            uint mid = (a + b) >> 1u;
            device const uint* kk = lib + mid * 5u;
            bool lt = kk[0] < n || (kk[0] == n && (kk[1] < hi || (kk[1] == hi && kk[2] < lo)));
            if (lt) a = mid + 1u; else b = mid;
        }
        uint barr = INF_B;
        uint baf = AF_MAX, bm = NONE;
        uint limit = has_req ? costs[n_nodes + 2u * node + ph] : INF_B;
        if (a < prm.nkeys && lib[a * 5u] == n && lib[a * 5u + 1u] == hi && lib[a * 5u + 2u] == lo) {
            uint ms = lib[a * 5u + 3u], mc = lib[a * 5u + 4u];
            for (uint mi = ms; mi < ms + mc; mi++) {
                uint cell = lib[prm.moff + 2u * mi];
                uint pp = lib[prm.moff + 2u * mi + 1u];
                device const uint* ce = lib + prm.coff + 8u * cell;
                uint nin = ce[0];
                uint arr = ZERO_B;
                uint af = ce[1];
                bool ok = true;
                for (uint t = 0u; t < nin; t++) {
                    uint leaf = row[(pp >> (4u * t)) & 15u];
                    uint lph = (pp >> (24u + t)) & 1u;
                    uint la = best[6u * leaf + 3u * lph + 1u];
                    if (la == INF_B) { ok = false; break; }
                    uint v = add_arr(la, ce[2u + t]);
                    if (v > arr) arr = v;
                    af = af_add(af, af_share(best[6u * leaf + 3u * lph + 2u], fo2[leaf]));
                }
                if (!ok) continue;
                if (better(arr, af, barr, baf, limit, area)) { barr = arr; baf = af; bm = mi; }
            }
        }
        device uint* rr = res + q * 4u;
        rr[0] = bm;
        rr[1] = barr;
        rr[2] = baf;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Phase 6: best over cuts per phase, then inverter check.
    if (tid < 2u) {
        uint ph = tid;
        uint limit = has_req ? costs[n_nodes + 2u * node + ph] : INF_B;
        uint oarr = INF_B;
        uint oaf = AF_MAX, oimp = 0u;
        for (uint ci = 0u; ci < kept; ci++) {
            device const uint* rr = res + (ci * 2u + ph) * 4u;
            if (rr[0] == NONE) continue;
            if (better(rr[1], rr[2], oarr, oaf, limit, area)) {
                oarr = rr[1];
                oaf = rr[2];
                oimp = 4u | (ci << 3u) | (rr[0] << 10u);
            }
        }
        sarr[ph] = oarr;
        saf[ph] = oaf;
        simp[ph] = oimp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint p = 0u; p < 2u; p++) {
            uint limit = has_req ? costs[n_nodes + 2u * node + p] : INF_B;
            uint o = 1u - p;
            if (sarr[o] != INF_B && (simp[o] & 7u) != 3u) {
                uint carr = add_arr(sarr[o], prm.d_inv);
                uint caf = af_add(saf[o], prm.a_inv);
                if (better(carr, caf, sarr[p], saf[p], limit, area)) {
                    sarr[p] = carr;
                    saf[p] = caf;
                    simp[p] = 3u;
                }
            }
        }
        device uint* bn = best + 6u * node;
        for (uint p = 0u; p < 2u; p++) {
            bn[3u * p] = simp[p];
            bn[3u * p + 1u] = sarr[p];
            bn[3u * p + 2u] = saf[p];
        }
    }
}

kernel void chosen_rows(
    device const uint* cuts  [[buffer(0)]],
    device const uint* best  [[buffer(1)]],
    device uint* out         [[buffer(2)]],
    constant ChosenRowsParams& prm [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < 2u * prm.n_nodes) {
        const uint id = i >> 1u;
        const uint code = best[3u * i];
        const bool cell = (code & 7u) == 4u;
        const uint c = (code >> 3u) & 0x7Fu;
        for (uint w = 0u; w < CW; ++w) {
            out[i * CW + w] = cell ? cuts[prm.n_nodes + ((ulong)id * prm.slots + c) * CW + w] : 0u;
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NodeCutsParams {
    ord_off: u32,
    chunk_base: u32,
    n_nodes: u32,
    slots: u32,
    max_cuts: u32,
    kmax: u32,
    mode: u32,
    d_inv: u32,
    a_inv: u32,
    nkeys: u32,
    moff: u32,
    coff: u32,
    scr_words: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChosenRowsParams {
    n_nodes: u32,
    slots: u32,
}

const MAX_BYTES: u64 = 8 << 30;

/// The Apple Silicon Metal backend for cut-pass mapping.
#[derive(Debug)]
pub(super) struct MetalBackend;

pub(super) static METAL: MetalBackend = MetalBackend;

fn guarded<T>(f: impl FnOnce() -> Result<T, ComputeError>) -> Result<T, ComputeError> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| p.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic");
            Err(ComputeError::Device(format!(
                "metal runtime failed: {}",
                msg.trim()
            )))
        }
    }
}

impl CutPassBackend for MetalBackend {
    fn name(&self) -> &'static str {
        "metal"
    }

    fn open<'s>(
        &'s self,
        p: &CutPassProblem<'_>,
    ) -> Result<Box<dyn CutPassSession + 's>, ComputeError> {
        super::validate(p)?;
        let pk = pack::pack(p, MAX_BYTES)?;
        guarded(move || {
            let dev = crate::metal::device().map_err(|e| ComputeError::Unavailable(e.0))?;
            let node_cuts = dev
                .pipeline(SRC, "node_cuts")
                .map_err(|e| ComputeError::Compile(e.0))?;
            let chosen_rows = dev
                .pipeline(SRC, "chosen_rows")
                .map_err(|e| ComputeError::Compile(e.0))?;
            let nodes = dev.from_slice(&pk.nodes)?;
            let cuts = dev.from_slice(&pk.cuts)?;
            let best = dev.from_slice(&pk.best)?;
            let lib = dev.from_slice(&pk.lib)?;
            let costs = dev.alloc_zeros::<u32>(pk.n * 3)?;
            let scratch = dev.alloc_zeros::<u32>(pk.scr_words * pk.chunk)?;
            let chosen = dev.alloc_zeros::<u32>(2 * pk.n * CW)?;
            let mut pk = pk;
            pk.nodes = Vec::new();
            pk.cuts = Vec::new();
            pk.best = Vec::new();
            pk.lib = Vec::new();
            Ok(Box::new(MetalSession {
                dev,
                node_cuts,
                chosen_rows,
                nodes,
                cuts,
                best,
                lib,
                costs,
                scratch,
                chosen,
                pk,
            }) as Box<dyn CutPassSession + 's>)
        })
    }
}

struct MetalSession {
    dev: &'static MetalDevice,
    node_cuts: MetalPipeline,
    chosen_rows: MetalPipeline,
    nodes: MetalBuffer<u32>,
    cuts: MetalBuffer<u32>,
    best: MetalBuffer<u32>,
    lib: MetalBuffer<u32>,
    costs: MetalBuffer<u32>,
    scratch: MetalBuffer<u32>,
    chosen: MetalBuffer<u32>,
    pk: Packed,
}

impl CutPassSession for MetalSession {
    fn run(
        &mut self,
        c: &PassCosts<'_>,
        rb: Readback,
        out: &mut PassOutput,
    ) -> Result<PassStats, ComputeError> {
        super::check_costs(self.pk.n, c)?;
        guarded(|| {
            let t = Instant::now();
            let (costs, mode) = pack::costs(self.pk.n, c);
            self.costs.as_mut_slice().copy_from_slice(&costs);

            // Encode every level of the pass into ONE MTLCommandBuffer with buffer barriers!
            let mut batch = self.dev.begin_batch()?;
            let bufs = [
                self.nodes.as_raw(),
                self.cuts.as_raw(),
                self.best.as_raw(),
                self.lib.as_raw(),
                self.costs.as_raw(),
                self.scratch.as_raw(),
            ];
            let mut launches = 0u32;
            for &(start, count) in &self.pk.levels {
                let mut done = 0u32;
                while done < count {
                    let k = (count - done).min(self.pk.chunk as u32);
                    let prm = NodeCutsParams {
                        ord_off: self.pk.ord_off,
                        chunk_base: start + done,
                        n_nodes: self.pk.n32,
                        slots: self.pk.slots,
                        max_cuts: self.pk.max_cuts,
                        kmax: self.pk.kmax,
                        mode,
                        d_inv: self.pk.d_inv,
                        a_inv: self.pk.a_inv,
                        nkeys: self.pk.nkeys,
                        moff: self.pk.moff,
                        coff: self.pk.coff,
                        scr_words: self.pk.scr_words32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    batch.dispatch_threadgroups(
                        self.node_cuts,
                        &bufs,
                        &[bytemuck::bytes_of(&prm)],
                        MtlSize::new(k as usize, 1, 1),
                        MtlSize::new(BLOCK as usize, 1, 1),
                    );
                    batch.memory_barrier_buffers();
                    launches += 1;
                    done += k;
                }
            }
            if matches!(rb, Readback::Chosen) {
                let prm = ChosenRowsParams {
                    n_nodes: self.pk.n32,
                    slots: self.pk.slots,
                };
                batch.dispatch_1d(
                    self.chosen_rows,
                    &[self.cuts.as_raw(), self.best.as_raw(), self.chosen.as_raw()],
                    &[bytemuck::bytes_of(&prm)],
                    2 * self.pk.n,
                    BLOCK as usize,
                );
            }
            batch.commit_and_wait()?;
            let kernel_s = t.elapsed().as_secs_f64();

            let t_rb = Instant::now();
            let n = self.pk.n;
            // Zero-copy UMA readback directly from shared buffers!
            match rb {
                Readback::All => {
                    let cuts = self.cuts.as_slice();
                    let best = self.best.as_slice();
                    pack::read_into(n, self.pk.slots, best, &cuts[n..], Some(&cuts[..n]), out);
                }
                Readback::Chosen => {
                    let rows = self.chosen.as_slice();
                    let best = self.best.as_slice();
                    pack::read_into(n, self.pk.slots, best, rows, None, out);
                }
            }
            Ok(PassStats {
                launches,
                kernel_s,
                readback_s: t_rb.elapsed().as_secs_f64(),
            })
        })
    }
}
