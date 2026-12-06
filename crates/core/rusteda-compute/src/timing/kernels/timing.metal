// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

// Level-synchronous arrival, transition, and predecessor propagation kernels of
// `rusteda_compute::timing` in Apple Metal Shading Language (MSL).
// Compile without REAL_DF64 for native FP32; compile with `#define REAL_DF64 1` (and
// `fastMathEnabled = NO`) for error-free double-float (DF64, ~48-bit mantissa) emulation.

#include <metal_stdlib>
using namespace metal;

#define NONE 0xFFFFFFFFu
#define NO_PRED 0xFFFFFFFFu
#define WIRE 1u

struct LevelParams {
    uint has_wires;
    uint has_arc_values;
    uint base;
    uint count;
    uint ntags;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

#ifdef REAL_DF64

struct real {
    float hi;
    float lo;
};

inline real r_zero() { return real{0.0f, 0.0f}; }
inline real r_inf() { return real{as_type<float>(0x7f800000u), 0.0f}; }
inline real r_ninf() { return real{as_type<float>(0xff800000u), 0.0f}; }
inline real absent_val(uint an) { return an == 0u ? r_inf() : r_ninf(); }
inline bool r_is_absent(real x, uint an) {
    return x.hi == (an == 0u ? as_type<float>(0x7f800000u) : as_type<float>(0xff800000u));
}
inline bool r_lt_inf(real x) { return x.hi < as_type<float>(0x7f800000u); }
inline bool r_lt_zero(real x) { return x.hi < 0.0f || (x.hi == 0.0f && x.lo < 0.0f); }
inline bool r_is_zero(real x) { return x.hi == 0.0f && x.lo == 0.0f; }

inline bool r_lt(real a, real b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}
inline bool r_gt(real a, real b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}
inline bool better(uint an, real x, real y) {
    return an == 0u ? r_lt(x, y) : r_gt(x, y);
}
inline real canon(real x) {
    if (x.hi == 0.0f && x.lo == 0.0f) return r_zero();
    if (x.lo == 0.0f) return real{x.hi, 0.0f};
    return x;
}
inline bool r_bits_ne(real a, real b) {
    return (as_type<uint>(a.hi) != as_type<uint>(b.hi)) ||
           (as_type<uint>(a.lo) != as_type<uint>(b.lo));
}
inline float r_abs_f32(real x) {
    return fabs(x.hi);
}

inline real quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return real{s, e};
}

inline real two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return real{s, e};
}

inline real two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return real{p, e};
}

inline real r_add(real a, real b) {
    if (!isfinite(a.hi) || !isfinite(b.hi)) return real{a.hi + b.hi, 0.0f};
    real s = two_sum(a.hi, b.hi);
    float t = a.lo + b.lo;
    s = quick_two_sum(s.hi, s.lo + t);
    return s;
}

inline real r_sub(real a, real b) {
    return r_add(a, real{-b.hi, -b.lo});
}

inline real r_mul(real a, real b) {
    if (!isfinite(a.hi) || !isfinite(b.hi)) return real{a.hi * b.hi, 0.0f};
    real p = two_prod(a.hi, b.hi);
    float c = fma(a.hi, b.lo, a.lo * b.hi);
    return quick_two_sum(p.hi, p.lo + c);
}

inline real r_div(real a, real b) {
    if (!isfinite(a.hi) || !isfinite(b.hi) || b.hi == 0.0f) return real{a.hi / b.hi, 0.0f};
    float q1 = a.hi / b.hi;
    real r = r_sub(a, r_mul(real{q1, 0.0f}, b));
    float q2 = r.hi / b.hi;
    real r2 = r_sub(r, r_mul(real{q2, 0.0f}, b));
    float q3 = r2.hi / b.hi;
    real q = quick_two_sum(q1, q2);
    return r_add(q, real{q3, 0.0f});
}

inline real r_sqrt(real a) {
    if (a.hi <= 0.0f) return r_zero();
    if (!isfinite(a.hi)) return real{sqrt(a.hi), 0.0f};
    float x = sqrt(a.hi);
    real r = r_sub(a, two_prod(x, x));
    float dx = r.hi / (2.0f * x);
    return quick_two_sum(x, dx);
}

#else

typedef float real;

inline real r_zero() { return 0.0f; }
inline real r_inf() { return as_type<float>(0x7f800000u); }
inline real r_ninf() { return as_type<float>(0xff800000u); }
inline real absent_val(uint an) { return an == 0u ? r_inf() : r_ninf(); }
inline bool r_is_absent(real x, uint an) { return x == absent_val(an); }
inline bool r_lt_inf(real x) { return x < r_inf(); }
inline bool r_lt_zero(real x) { return x < 0.0f; }
inline bool r_is_zero(real x) { return x == 0.0f; }
inline bool r_lt(real a, real b) { return a < b; }
inline bool r_gt(real a, real b) { return a > b; }
inline bool better(uint an, real x, real y) { return an == 0u ? (x < y) : (x > y); }
inline real canon(real x) { return x == 0.0f ? 0.0f : x; }
inline bool r_bits_ne(real a, real b) { return as_type<uint>(a) != as_type<uint>(b); }
inline float r_abs_f32(real x) { return fabs(x); }
inline real r_add(real a, real b) { return a + b; }
inline real r_sub(real a, real b) { return a - b; }
inline real r_mul(real a, real b) { return a * b; }
inline real r_div(real a, real b) { return a / b; }
inline real r_sqrt(real a) { return sqrt(a); }

#endif

inline void interval(
    device const real* p, uint m, real x,
    thread uint& i0, thread uint& i1, thread real& w
) {
    if (m <= 1u) {
        i0 = 0u;
        i1 = 0u;
        w = r_zero();
        return;
    }
    uint k = 0u;
    while (k + 2u < m && r_gt(x, p[k + 1u])) {
        k += 1u;
    }
    i0 = k;
    i1 = k + 1u;
    w = r_div(r_sub(x, p[k]), r_sub(p[k + 1u], p[k]));
}

inline real lookup(
    device const uint* luts,
    device const real* data,
    uint t,
    real x0, real x1, real x2
) {
    if (t == NONE) {
        return r_zero();
    }
    device const uint* l = luts + t * 10u;
    uint n0 = l[0], n1 = l[1], n2 = l[2];
    uint off0 = l[3], off1 = l[4], off2 = l[5];
    uint arg0 = l[6], arg1 = l[7], arg2 = l[8];
    device const real* v = data + l[9];
    if (n0 == 0u) {
        return v[0];
    }
    real args[3] = { x0, x1, x2 };
    uint i0, i1;
    real w0;
    interval(data + off0, n0, args[arg0], i0, i1, w0);
    if (n1 == 0u) {
        return r_add(v[i0], r_mul(r_sub(v[i1], v[i0]), w0));
    }
    uint j0, j1;
    real w1;
    interval(data + off1, n1, args[arg1], j0, j1, w1);
    real c00, c01, c10, c11;
    if (n2 == 0u) {
        c00 = v[i0 * n1 + j0];
        c01 = v[i0 * n1 + j1];
        c10 = v[i1 * n1 + j0];
        c11 = v[i1 * n1 + j1];
    } else {
        uint k0, k1;
        real w2;
        interval(data + off2, n2, args[arg2], k0, k1, w2);
        uint b00 = (i0 * n1 + j0) * n2;
        uint b01 = (i0 * n1 + j1) * n2;
        uint b10 = (i1 * n1 + j0) * n2;
        uint b11 = (i1 * n1 + j1) * n2;
        c00 = r_add(v[b00 + k0], r_mul(r_sub(v[b00 + k1], v[b00 + k0]), w2));
        c01 = r_add(v[b01 + k0], r_mul(r_sub(v[b01 + k1], v[b01 + k0]), w2));
        c10 = r_add(v[b10 + k0], r_mul(r_sub(v[b10 + k1], v[b10 + k0]), w2));
        c11 = r_add(v[b11 + k0], r_mul(r_sub(v[b11 + k1], v[b11 + k0]), w2));
    }
    real lo = r_add(c00, r_mul(r_sub(c01, c00), w1));
    real hi = r_add(c10, r_mul(r_sub(c11, c10), w1));
    return r_add(lo, r_mul(r_sub(hi, lo), w0));
}

inline uint eval_node_device_slew(
    uint v,
    uint ntags,
    device const real* low_arr,
    device const real* low_slew,
    device const uint* in_ptr,
    device const uint* in_arcs,
    device const uint* map_ptr,
    device const uint* map_tags,
    device const real* map_vals,
    device const uint* classes,
    device const uint* luts,
    device const real* data,
    device const real* load,
    device const real* wires,
    uint has_wires,
    device const real* arc_values,
    uint has_arc_values,
    device const uint* start_row,
    device const real* start_arr,
    device const real* start_slew,
    device real* da,
    thread real* ds,
    device uint* dp
) {
    uint w = ntags * 4u;
    uint r = start_row[v];
    if (r == NONE) {
        for (uint i = 0u; i < w; i++) da[i] = absent_val(i & 1u);
        for (uint i = 0u; i < 4u; i++) ds[i] = absent_val(i & 1u);
    } else {
        device const real* sa = start_arr + (ulong)r * w;
        device const real* ss = start_slew + (ulong)r * 4u;
        for (uint i = 0u; i < w; i++) da[i] = sa[i];
        for (uint i = 0u; i < 4u; i++) ds[i] = ss[i];
    }
    for (uint i = 0u; i < w; i++) dp[i] = NO_PRED;

    for (uint k = in_ptr[v]; k < in_ptr[v + 1u]; k++) {
        uint u = in_arcs[k * 3u];
        uint cls_idx = in_arcs[k * 3u + 1u];
        uint map_idx = in_arcs[k * 3u + 2u];
        device const uint* c = classes + cls_idx * 7u;
        uint flags = c[0];
        uint m_begin = 0u, m_end = 0u;
        if (map_idx != NONE) {
            m_begin = map_ptr[map_idx];
            m_end = map_ptr[map_idx + 1u];
        }
        for (uint ti = 0u; ti < 2u; ti++) {
            for (uint to = 0u; to < 2u; to++) {
                if ((flags & (1u << (1u + 2u * ti + to))) == 0u) continue;
                for (uint an = 0u; an < 2u; an++) {
                    real s = low_slew[(u * 2u + ti) * 2u + an];
                    if (r_is_absent(s, an)) continue;
                    real l = load[v * 4u + to * 2u + an];
                    real d, q;
                    if (has_arc_values != 0u) {
                        device const real* av = arc_values + (ulong)k * 16UL;
                        uint j = (ti * 2u + to) * 2u + an;
                        d = av[j];
                        q = av[8u + j];
                    } else if ((flags & WIRE) != 0u) {
                        if (has_wires != 0u) {
                            device const real* wr = wires + (ulong)k * 8UL;
                            d = wr[to * 2u + an];
                            real wk = wr[4u + to * 2u + an];
                            q = r_is_zero(wk) ? s : r_sqrt(r_add(r_mul(s, s), r_mul(wk, wk)));
                        } else {
                            d = r_zero();
                            q = s;
                        }
                    } else {
                        d = lookup(luts, data, c[1u + to], s, l, l);
                        q = lookup(luts, data, c[3u + to], s, l, l);
                        if (r_lt_zero(q)) q = r_zero();
                    }
                    uint si = to * 2u + an;
                    if (better(an, q, ds[si])) ds[si] = q;
                    uint p = u | (ti << 31u);
                    if (map_idx == NONE) {
                        for (uint t = 0u; t < ntags; t++) {
                            ulong ui = ((ulong)(u * ntags + t) * 2UL + ti) * 2UL + an;
                            real x = low_arr[ui];
                            if (r_is_absent(x, an)) continue;
                            real cand = r_add(x, d);
                            uint i = (t * 2u + to) * 2u + an;
                            if (better(an, cand, da[i])) {
                                da[i] = cand;
                                dp[i] = p;
                            }
                        }
                        continue;
                    }
                    for (uint mr = m_begin; mr < m_end; mr++) {
                        uint src_tag = map_tags[mr * 2u];
                        uint dst_tag = map_tags[mr * 2u + 1u];
                        device const real* mv = map_vals + mr * 9u;
                        ulong ui = ((ulong)(u * ntags + src_tag) * 2UL + ti) * 2UL + an;
                        real x = low_arr[ui];
                        if (r_is_absent(x, an)) continue;
                        real m = r_add(x, mv[0]);
                        if (r_lt(m, mv[1u + an])) continue;
                        real h = mv[7u + an];
                        real close_an = mv[3u + an];
                        if (r_lt_inf(close_an)) {
                            real cs = mv[5u + an];
                            real e = r_sub(close_an, lookup(luts, data, c[5u + ti], cs, s, l));
                            if (r_lt(e, h)) h = e;
                        }
                        if (r_gt(m, h)) m = h;
                        real cand = r_add(m, d);
                        uint i = (dst_tag * 2u + to) * 2u + an;
                        if (better(an, cand, da[i])) {
                            da[i] = cand;
                            dp[i] = p;
                        }
                    }
                }
            }
        }
    }
    float mx = 0.0f;
    for (uint i = 0u; i < w; i++) {
        real a = canon(da[i]);
        da[i] = a;
        float ab = r_abs_f32(a);
        if (isfinite(ab) && ab > mx) mx = ab;
    }
    for (uint i = 0u; i < 4u; i++) {
        real s = canon(ds[i]);
        ds[i] = s;
        float ab = r_abs_f32(s);
        if (isfinite(ab) && ab > mx) mx = ab;
    }
    return as_type<uint>(mx);
}

kernel void propagate_level(
    device real* arr              [[buffer(0)]],
    device real* slew             [[buffer(1)]],
    device uint* pred             [[buffer(2)]],
    device const uint* in_ptr     [[buffer(3)]],
    device const uint* in_arcs    [[buffer(4)]],
    device const uint* map_ptr    [[buffer(5)]],
    device const uint* map_tags   [[buffer(6)]],
    device const real* map_vals   [[buffer(7)]],
    device const uint* classes    [[buffer(8)]],
    device const uint* luts       [[buffer(9)]],
    device const real* data       [[buffer(10)]],
    device const real* load       [[buffer(11)]],
    device const real* wires      [[buffer(12)]],
    device const real* arc_values [[buffer(13)]],
    device const uint* start_row  [[buffer(14)]],
    device const real* start_arr  [[buffer(15)]],
    device const real* start_slew [[buffer(16)]],
    device atomic_uint* max_bits  [[buffer(17)]],
    constant LevelParams& prm     [[buffer(18)]],
    uint pos                      [[thread_position_in_grid]]
) {
    if (pos >= prm.count) return;
    uint v = prm.base + pos;
    ulong w = (ulong)prm.ntags * 4UL;
    real ds[4];
    uint mx = eval_node_device_slew(
        v, prm.ntags, arr, slew, in_ptr, in_arcs, map_ptr, map_tags, map_vals,
        classes, luts, data, load, wires, prm.has_wires, arc_values, prm.has_arc_values,
        start_row, start_arr, start_slew,
        arr + (ulong)v * w,
        ds,
        pred + (ulong)v * w
    );
    device real* os = slew + (ulong)v * 4UL;
    for (uint i = 0u; i < 4u; i++) os[i] = ds[i];
    if (mx != 0u) {
        atomic_fetch_max_explicit(max_bits, mx, memory_order_relaxed);
    }
}

kernel void propagate_cone(
    device real* arr               [[buffer(0)]],
    device real* slew              [[buffer(1)]],
    device uint* pred              [[buffer(2)]],
    device const uint* in_ptr      [[buffer(3)]],
    device const uint* in_arcs     [[buffer(4)]],
    device const uint* map_ptr     [[buffer(5)]],
    device const uint* map_tags    [[buffer(6)]],
    device const real* map_vals    [[buffer(7)]],
    device const uint* classes     [[buffer(8)]],
    device const uint* luts        [[buffer(9)]],
    device const real* data        [[buffer(10)]],
    device const real* load        [[buffer(11)]],
    device const real* wires       [[buffer(12)]],
    device const real* arc_values  [[buffer(13)]],
    device const uint* start_row   [[buffer(14)]],
    device const real* start_arr   [[buffer(15)]],
    device const real* start_slew  [[buffer(16)]],
    device real* scratch_arr       [[buffer(17)]],
    device uint* scratch_pred      [[buffer(18)]],
    device const uint* out_ptr     [[buffer(19)]],
    device const uint* out_dst     [[buffer(20)]],
    device uchar* dirty            [[buffer(21)]],
    device uchar* changed_flags    [[buffer(22)]],
    device atomic_uint* stats      [[buffer(23)]],
    constant LevelParams& prm      [[buffer(24)]],
    uint pos                       [[thread_position_in_grid]]
) {
    if (pos >= prm.count) return;
    uint v = prm.base + pos;
    if (dirty[v] == 0u) return;
    dirty[v] = 0u;
    uint w = prm.ntags * 4u;
    device real* da = scratch_arr + (ulong)pos * w;
    device uint* dp = scratch_pred + (ulong)pos * w;
    real ds[4];
    uint mx = eval_node_device_slew(
        v, prm.ntags, arr, slew, in_ptr, in_arcs, map_ptr, map_tags, map_vals,
        classes, luts, data, load, wires, prm.has_wires, arc_values, prm.has_arc_values,
        start_row, start_arr, start_slew,
        da, ds, dp
    );
    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    if (mx != 0u) {
        atomic_fetch_max_explicit(&stats[2], mx, memory_order_relaxed);
    }
    device real* oa = arr + (ulong)v * w;
    device real* os = slew + (ulong)v * 4UL;
    device uint* op = pred + (ulong)v * w;
    bool diff = false;
    for (uint i = 0u; i < 4u; i++) {
        if (r_bits_ne(ds[i], os[i])) diff = true;
        os[i] = ds[i];
    }
    for (uint i = 0u; i < w; i++) {
        if (r_bits_ne(da[i], oa[i]) || dp[i] != op[i]) diff = true;
        oa[i] = da[i];
        op[i] = dp[i];
    }
    if (diff) {
        changed_flags[v] = 1u;
        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
        for (uint k = out_ptr[v]; k < out_ptr[v + 1u]; k++) {
            dirty[out_dst[k]] = 1u;
        }
    }
}
