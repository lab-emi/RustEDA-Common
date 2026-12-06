// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Tests of the Apple Silicon Metal timing backend (`--features metal`).

use super::cpu::patch;
use super::random::{self, Rng, Shape};
use super::{assert_same, cpu_values};
use crate::timing::metal::{METAL_F32, METAL_F64};
use crate::timing::{
    Readback, Request, Scope, TimingPropagationBackend, TimingValues, absent, prewarm,
    timing_backend,
};
use crate::{BackendKind, Precision};

fn assert_envelope(
    got: &TimingValues,
    want: &TimingValues,
    abs_tol: f64,
    rel_tol: f64,
    what: &str,
) {
    assert_eq!(got.nodes(), want.nodes(), "{what}: node count");
    assert_eq!(got.ntags, want.ntags, "{what}: tag count");
    for (k, (&g, &w)) in got.arr.iter().zip(&want.arr).enumerate() {
        let an = k % 2;
        if w == absent(an) || g == absent(an) {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{what}: arrival {k} absent mismatch ({g} vs {w})"
            );
            continue;
        }
        assert!(
            g.is_finite() && w.is_finite(),
            "{what}: non-finite arrival {k}"
        );
        if w.abs() <= 100.0 {
            let tol = abs_tol.max(rel_tol * w.abs());
            let diff = (g - w).abs();
            assert!(
                diff <= tol,
                "{what}: arrival {k}: got {g}, want {w}, diff {diff} > tol {tol}"
            );
        }
    }
    for (k, (&g, &w)) in got.slew.iter().zip(&want.slew).enumerate() {
        let an = k % 2;
        if w == absent(an) || g == absent(an) {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{what}: slew {k} absent mismatch ({g} vs {w})"
            );
            continue;
        }
        assert!(
            g.is_finite() && w.is_finite(),
            "{what}: non-finite slew {k}"
        );
        if w.abs() <= 100.0 {
            let tol = abs_tol.max(rel_tol * w.abs());
            let diff = (g - w).abs();
            assert!(
                diff <= tol,
                "{what}: slew {k}: got {g}, want {w}, diff {diff} > tol {tol}"
            );
        }
    }
}

#[test]
fn metal_df64_matches_cpu_tightly_on_random_problems() {
    prewarm(BackendKind::Metal, Precision::F64).expect("prewarm metal f64");
    let b = timing_backend(BackendKind::Gpu, Precision::F64).expect("gpu -> metal f64");
    assert_eq!(b.kind(), BackendKind::Metal);
    for seed in 0..40 {
        let mut shape = Shape::from_seed(seed);
        shape.maps = true;
        shape.axes3 = true;
        shape.continuous = true;
        let o = random::problem(seed, shape);
        let want = cpu_values(&o);
        let p = o.problem();
        let mut s = METAL_F64
            .open(&p)
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let st = s
            .propagate(&Request::all())
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_eq!(st.backend, BackendKind::Metal);
        assert_eq!(st.precision, Precision::F64);
        let first = s.values().clone();
        // DF64 (~48-bit mantissa) stays within 1e-10 ns (6 orders tighter than f32!).
        assert_envelope(&first, &want, 1e-10, 1e-10, &format!("df64 seed {seed}"));
        s.propagate(&Request::all()).expect("rerun");
        assert_same(
            s.values(),
            &first,
            &format!("df64 seed {seed} deterministic"),
        );
    }
}

#[test]
fn metal_f32_within_cd5_envelope_and_deterministic() {
    prewarm(BackendKind::Metal, Precision::F32).expect("prewarm metal f32");
    for seed in 0..40 {
        let mut shape = Shape::from_seed(seed);
        shape.continuous = true;
        let o = random::problem(seed, shape);
        let want = cpu_values(&o);
        let p = o.problem();
        let mut s = METAL_F32
            .open(&p)
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let st = s
            .propagate(&Request::all())
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_eq!(st.backend, BackendKind::Metal);
        assert_eq!(st.precision, Precision::F32);
        let first = s.values().clone();
        assert_envelope(&first, &want, 1e-4, 2e-5, &format!("f32 seed {seed}"));
        s.propagate(&Request::all()).expect("rerun");
        assert_same(
            s.values(),
            &first,
            &format!("f32 seed {seed} deterministic"),
        );
    }
}

#[test]
fn metal_cone_and_from_level_match_fresh_run() {
    for seed in 300..315 {
        let mut shape = Shape::from_seed(seed);
        shape.continuous = true;
        let base = random::problem(seed, shape);
        let mut cur = base.clone();
        let mut r = Rng::new(seed ^ 0xC0DE);
        let p = base.problem();
        let mut s = METAL_F64.open(&p).unwrap_or_else(|e| panic!("{e}"));
        s.propagate(&Request::all())
            .unwrap_or_else(|e| panic!("{e}"));
        for round in 0..4 {
            patch(&mut r, &mut cur, s.as_mut());
            let seeds: Vec<u32> = (0..r.below(3))
                .map(|_| r.below(cur.nodes()) as u32)
                .collect();
            let from_level = round % 3 == 2;
            let req = if from_level {
                let l = r.below(cur.graph.levels() + 1) as u32;
                Request::all().with_scope(Scope::FromLevel(l))
            } else {
                Request::all()
                    .with_scope(Scope::Cone(&seeds))
                    .with_readback(Readback::Changed)
            };
            s.propagate(&req)
                .unwrap_or_else(|e| panic!("seed {seed} round {round}: {e}"));
            let fresh = cpu_values(&cur);
            assert_envelope(
                s.values(),
                &fresh,
                1e-10,
                1e-10,
                &format!("cone seed {seed} round {round}"),
            );
        }
    }
}
