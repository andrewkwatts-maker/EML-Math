//! Tests for the EML-Math C ABI.
//!
//! The ABI has no error-code return: failure is a NaN result (or a zero for the
//! Schwarzschild symbols), and pointer arguments are caller-guaranteed non-null
//! (a null is undefined behaviour, so it is not driven here). These tests pin
//! the scalar domain guards, the batch/scalar agreement, the round trips and
//! the octonion algebra against closed forms.

use eml_math::*;
use std::os::raw::c_int;

const TOL: f64 = 1e-12;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOL * b.abs().max(1.0)
}

fn assert_close(a: f64, b: f64, what: &str) {
    assert!(close(a, b), "{what}: got {a}, expected {b}");
}

const SAMPLES: [f64; 8] = [-3.5, -1.0, -1e-3, 0.0, 1e-3, 0.5, 2.0, 10.0];

#[test]
fn tension_is_exp_minus_ln_with_the_frame_shift() {
    assert_close(eml_tension(0.0, 1.0), 1.0, "eml(0,1)");
    assert_close(
        eml_tension(1.0, std::f64::consts::E),
        std::f64::consts::E - 1.0,
        "eml(1,e)",
    );
    // y <= 0 is reflected, not rejected.
    assert_close(eml_tension(0.0, -2.0), 1.0 - 2.0f64.ln(), "negative y");
    assert!(eml_tension(0.0, 0.0).is_finite(), "zero y is floored");
}

#[test]
fn exp_ln_round_trip() {
    for &x in &[-5.0, -0.5, 0.0, 0.7, 3.0, 20.0] {
        assert_close(eml_ln(eml_exp(x)), x, "ln(exp(x))");
    }
    for &y in &[1e-6, 0.5, 1.0, 9.0, 1e6] {
        assert_close(eml_exp(eml_ln(y)), y, "exp(ln(y))");
    }
}

#[test]
fn exp_dampens_above_the_overflow_threshold() {
    assert!(eml_exp(1e6).is_finite(), "dampened, not infinite");
    assert!(eml_exp(710.0).is_finite());
}

#[test]
fn division_and_inverse_reject_a_vanishing_denominator() {
    assert!(eml_div(1.0, 0.0).is_nan());
    assert!(eml_div(1.0, 1e-301).is_nan());
    assert!(eml_inv(0.0).is_nan());
    assert_close(eml_div(6.0, 3.0), 2.0, "6/3");
    assert_close(eml_inv(4.0), 0.25, "1/4");
    assert_close(eml_inv(eml_inv(7.0)), 7.0, "inv round trip");
}

#[test]
fn arithmetic_operators_match_closed_forms() {
    assert_eq!(eml_add(1.5, 2.0), 3.5);
    assert_eq!(eml_sub(1.5, 2.0), -0.5);
    assert_eq!(eml_mul(1.5, 2.0), 3.0);
    assert_eq!(eml_neg(2.0), -2.0);
    assert_eq!(eml_half(5.0), 2.5);
    assert_eq!(eml_avg(1.0, 3.0), 2.0);
    assert_eq!(eml_sqr(-3.0), 9.0);
    assert_eq!(eml_hypot(3.0, 4.0), 5.0);
    assert_eq!(eml_sqrt(-9.0), 3.0, "sqrt takes the magnitude");
    assert_close(eml_pow(-2.0, 3.0), 8.0, "pow takes the base magnitude");
    assert_close(eml_logistic(0.0), 0.5, "logistic(0)");
}

#[test]
fn log_rejects_a_bad_base() {
    assert!(eml_log(0.0, 5.0).is_nan());
    assert!(eml_log(-2.0, 5.0).is_nan());
    assert!(eml_log(1.0, 5.0).is_nan());
    assert_close(eml_log(2.0, 8.0), 3.0, "log2(8)");
    assert_close(eml_log(10.0, 1000.0), 3.0, "log10(1000)");
}

#[test]
fn inverse_trig_and_hyperbolic_domains_are_nan_outside() {
    assert!(eml_arcsin(1.5).is_nan());
    assert!(eml_arcsin(-1.5).is_nan());
    assert!(eml_arccos(2.0).is_nan());
    assert!(eml_arcosh(0.5).is_nan());
    assert!(eml_artanh(1.0).is_nan());
    assert!(eml_artanh(-1.0).is_nan());
    assert!(
        eml_tan(std::f64::consts::FRAC_PI_2).is_nan(),
        "tan at the pole"
    );
}

#[test]
fn trig_and_hyperbolic_round_trips() {
    for &x in &[-0.9, -0.3, 0.0, 0.4, 0.95] {
        assert_close(eml_sin(eml_arcsin(x)), x, "sin(arcsin)");
        assert_close(eml_cos(eml_arccos(x)), x, "cos(arccos)");
        assert_close(eml_tanh(eml_artanh(x)), x, "tanh(artanh)");
        assert_close(eml_arctan(eml_tan(x)), x, "arctan(tan)");
    }
    for &x in &[-2.0, 0.0, 1.5] {
        assert_close(eml_sinh(eml_arsinh(x)), x, "sinh(arsinh)");
    }
    for &x in &[1.0, 2.0, 5.0] {
        assert_close(eml_cosh(eml_arcosh(x)), x, "cosh(arcosh)");
    }
    assert_close(eml_arctan2(1.0, 1.0), std::f64::consts::FRAC_PI_4, "atan2");
}

#[test]
fn mirror_pulse_matches_its_definition() {
    let (mut ox, mut oy) = (0.0f64, 0.0f64);
    // SAFETY: two distinct, valid single-double outputs.
    unsafe { eml_mirror_pulse(0.0, -4.0, &mut ox, &mut oy) };
    assert_close(ox, 4.0, "x' = |y|");
    assert_close(oy, 1.0 - 4.0f64.ln(), "y' = exp(x) - ln|y|");
}

#[test]
fn simulate_pulses_writes_the_start_and_n_more_states() {
    let n = 5usize;
    let mut xs = vec![f64::NAN; n + 1];
    let mut ys = vec![f64::NAN; n + 1];
    // SAFETY: both buffers hold n + 1 doubles and do not overlap.
    unsafe { eml_simulate_pulses(0.3, 1.2, n, xs.as_mut_ptr(), ys.as_mut_ptr()) };
    assert_eq!((xs[0], ys[0]), (0.3, 1.2), "state 0 is the start");
    for i in 0..n {
        let (mut ox, mut oy) = (0.0f64, 0.0f64);
        // SAFETY: two distinct, valid single-double outputs.
        unsafe { eml_mirror_pulse(xs[i], ys[i], &mut ox, &mut oy) };
        assert_close(xs[i + 1], ox, "pulse x");
        assert_close(ys[i + 1], oy, "pulse y");
    }
}

#[test]
fn simulate_pulses_with_zero_steps_writes_only_the_start() {
    let (mut xs, mut ys) = ([f64::NAN; 1], [f64::NAN; 1]);
    // SAFETY: one-double buffers, n_pulses = 0 touches index 0 only.
    unsafe { eml_simulate_pulses(2.0, 3.0, 0, xs.as_mut_ptr(), ys.as_mut_ptr()) };
    assert_eq!((xs[0], ys[0]), (2.0, 3.0));
}

#[test]
fn unary_batches_match_the_scalar_functions() {
    let n = SAMPLES.len();
    let mut out = vec![0.0f64; n];
    type Batch = unsafe extern "C" fn(usize, *const f64, *mut f64);
    let cases: [(Batch, extern "C" fn(f64) -> f64, &str); 5] = [
        (eml_exp_batch, eml_exp, "exp"),
        (eml_ln_batch, eml_ln, "ln"),
        (eml_sqrt_batch, eml_sqrt, "sqrt"),
        (eml_sin_batch, eml_sin, "sin"),
        (eml_cos_batch, eml_cos, "cos"),
    ];
    for (batch, scalar, name) in cases {
        // SAFETY: both buffers hold n doubles and do not overlap.
        unsafe { batch(n, SAMPLES.as_ptr(), out.as_mut_ptr()) };
        for (i, &x) in SAMPLES.iter().enumerate() {
            assert_close(out[i], scalar(x), name);
        }
    }
}

#[test]
fn binary_batches_match_the_scalar_functions() {
    let a = SAMPLES;
    let b = [2.0, 0.0, 4.0, 1e-301, -1.0, 3.0, 0.5, -7.0];
    let n = a.len();
    let mut out = vec![0.0f64; n];
    type Batch = unsafe extern "C" fn(usize, *const f64, *const f64, *mut f64);
    let cases: [(Batch, extern "C" fn(f64, f64) -> f64, &str); 5] = [
        (eml_add_batch, eml_add, "add"),
        (eml_sub_batch, eml_sub, "sub"),
        (eml_mul_batch, eml_mul, "mul"),
        (eml_div_batch, eml_div, "div"),
        (eml_tension_batch, eml_tension, "tension"),
    ];
    for (batch, scalar, name) in cases {
        // SAFETY: three distinct buffers of n doubles.
        unsafe { batch(n, a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };
        for i in 0..n {
            let want = scalar(a[i], b[i]);
            if want.is_nan() {
                assert!(out[i].is_nan(), "{name}[{i}] should be NaN");
            } else {
                assert_close(out[i], want, name);
            }
        }
    }
}

#[test]
fn an_empty_batch_leaves_the_output_untouched() {
    let input = [1.0f64];
    let mut out = [42.0f64];
    // SAFETY: valid one-double buffers; n = 0 reads and writes nothing.
    unsafe { eml_exp_batch(0, input.as_ptr(), out.as_mut_ptr()) };
    assert_eq!(out[0], 42.0);
    // SAFETY: as above.
    unsafe { eml_add_batch(0, input.as_ptr(), input.as_ptr(), out.as_mut_ptr()) };
    assert_eq!(out[0], 42.0);
}

#[test]
fn batch_limit_constant_is_the_documented_one() {
    assert_eq!(MAX_C_BATCH, 1_048_576);
}

#[test]
fn euclidean_delta_is_the_norm_of_exp_x_and_ln_y() {
    assert_close(eml_euclidean_delta(0.0, 1.0), 1.0, "(1, 0)");
    let (x, y) = (0.5f64, 3.0f64);
    assert_close(
        eml_euclidean_delta(x, y),
        x.exp().hypot(y.ln()),
        "closed form",
    );
}

#[test]
fn minkowski_delta_respects_the_signature_flag() {
    let (x, y, c) = (1.0f64, 2.0f64, 1.0f64);
    let (t, s) = (x.exp(), c * y.ln());
    assert_close(
        eml_minkowski_delta(x, y, 1, c),
        (t * t - s * s).abs().sqrt(),
        "+",
    );
    assert_close(
        eml_minkowski_delta(x, y, 0, c),
        (s * s - t * t).abs().sqrt(),
        "-",
    );
}

#[test]
fn rapidity_is_nan_when_spacelike_or_degenerate() {
    // ln(y) / exp(x) >= 1 is outside atanh's domain.
    assert!(eml_rapidity(0.0, std::f64::consts::E.powi(2)).is_nan());
    assert_close(eml_rapidity(0.0, 1.0), 0.0, "at rest");
    let (x, y) = (1.0f64, 2.0f64);
    assert_close(
        eml_rapidity(x, y),
        (y.ln() / x.exp()).atanh(),
        "closed form",
    );
}

#[test]
fn causal_type_classifies_time_space_and_light() {
    let tol = 1e-9;
    let timelike: c_int = eml_causal_type(2.0, 1.0, 1.0, tol);
    assert_eq!(timelike, 1, "exp(x) dominates");
    // ln(e^3) = 3 > exp(0) = 1: spacelike.
    assert_eq!(eml_causal_type(0.0, 3.0f64.exp(), 1.0, tol), -1);
    // exp(0) = 1 and c*ln(e) = 1: null.
    assert_eq!(eml_causal_type(0.0, std::f64::consts::E, 1.0, tol), 0);
}

#[test]
fn a_zero_boost_is_the_identity() {
    let (x, y) = (0.4f64, 2.5f64);
    let (mut ox, mut oy) = (0.0f64, 0.0f64);
    // SAFETY: two distinct, valid single-double outputs.
    unsafe { eml_boost(x, y, 0.0, 1.0, &mut ox, &mut oy) };
    assert_close(ox, x, "x");
    assert_close(oy, y, "y");
}

#[test]
fn a_boost_and_its_inverse_round_trip() {
    let (x, y, phi, c) = (0.2f64, 1.4f64, 0.3f64, 1.0f64);
    let (mut bx, mut by) = (0.0f64, 0.0f64);
    let (mut rx, mut ry) = (0.0f64, 0.0f64);
    // SAFETY: distinct, valid single-double outputs.
    unsafe {
        eml_boost(x, y, phi, c, &mut bx, &mut by);
        eml_boost(bx, by, -phi, c, &mut rx, &mut ry);
    }
    assert_close(rx, x, "x round trip");
    assert_close(ry, y, "y round trip");
}

#[test]
fn boost_batch_matches_the_scalar_boost() {
    let xs = [0.1, 0.5, 1.0];
    let ys = [1.1, 2.0, 3.0];
    let phis = [0.0, 0.2, -0.4];
    let c = 1.5;
    let mut oxs = [0.0f64; 3];
    let mut oys = [0.0f64; 3];
    // SAFETY: all five buffers hold 3 doubles; outputs are distinct.
    unsafe {
        eml_boost_batch(
            xs.as_ptr(),
            ys.as_ptr(),
            phis.as_ptr(),
            c,
            3,
            oxs.as_mut_ptr(),
            oys.as_mut_ptr(),
        );
    }
    for i in 0..3 {
        let (mut ox, mut oy) = (0.0f64, 0.0f64);
        // SAFETY: two distinct, valid single-double outputs.
        unsafe { eml_boost(xs[i], ys[i], phis[i], c, &mut ox, &mut oy) };
        assert_close(oxs[i], ox, "boost x");
        assert_close(oys[i], oy, "boost y");
    }
}

#[test]
fn schwarzschild_christoffel_symbols_and_guards() {
    let (r, rs) = (4.0f64, 1.0f64);
    assert_close(
        eml_schwarzschild_christoffel(0, 0, 1, r, rs),
        rs / (2.0 * r * (r - rs)),
        "Gamma^t_tr",
    );
    assert_eq!(
        eml_schwarzschild_christoffel(0, 0, 1, r, rs),
        eml_schwarzschild_christoffel(0, 1, 0, r, rs),
        "symmetric in the lower pair"
    );
    assert_close(
        eml_schwarzschild_christoffel(1, 0, 0, r, rs),
        rs * (1.0 - rs / r) / (2.0 * r * r),
        "Gamma^r_tt",
    );
    assert_close(
        eml_schwarzschild_christoffel(1, 1, 1, r, rs),
        -rs / (2.0 * r * (r - rs)),
        "Gamma^r_rr",
    );
    // Inside or on the horizon, and for an unlisted index triple: zero.
    assert_eq!(eml_schwarzschild_christoffel(0, 0, 1, rs, rs), 0.0);
    assert_eq!(eml_schwarzschild_christoffel(0, 0, 1, 0.5, rs), 0.0);
    assert_eq!(eml_schwarzschild_christoffel(0, 0, 1, -1.0, -2.0), 0.0);
    assert_eq!(eml_schwarzschild_christoffel(3, 3, 3, r, rs), 0.0);
    assert_eq!(eml_schwarzschild_christoffel(usize::MAX, 0, 0, r, rs), 0.0);
}

fn oct_mul(a: &[f64; 8], b: &[f64; 8]) -> [f64; 8] {
    let mut out = [f64::NAN; 8];
    // SAFETY: a and b are 8 doubles, out is a distinct 8-double buffer.
    unsafe { eml_octonion_mul(a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };
    out
}

fn basis(i: usize) -> [f64; 8] {
    let mut e = [0.0; 8];
    e[i] = 1.0;
    e
}

fn norm_sq(a: &[f64; 8]) -> f64 {
    a.iter().map(|v| v * v).sum()
}

#[test]
fn octonion_identity_and_imaginary_units_square_to_minus_one() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    assert_eq!(oct_mul(&basis(0), &a), a, "1 * a");
    assert_eq!(oct_mul(&a, &basis(0)), a, "a * 1");
    for i in 1..8 {
        let mut minus_one = [0.0; 8];
        minus_one[0] = -1.0;
        assert_eq!(oct_mul(&basis(i), &basis(i)), minus_one, "e{i}^2");
    }
}

#[test]
fn octonion_units_anticommute() {
    for i in 1..8 {
        for j in 1..8 {
            if i == j {
                continue;
            }
            let ij = oct_mul(&basis(i), &basis(j));
            let ji = oct_mul(&basis(j), &basis(i));
            for k in 0..8 {
                assert_eq!(ij[k], -ji[k], "e{i}e{j} vs e{j}e{i} at {k}");
            }
        }
    }
}

#[test]
fn octonion_product_is_normed() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let b = [8.0, -7.0, 6.0, -5.0, 4.0, -3.0, 2.0, -1.0];
    let p = oct_mul(&a, &b);
    assert_close(
        norm_sq(&p),
        norm_sq(&a) * norm_sq(&b),
        "|ab|^2 = |a|^2 |b|^2",
    );
}

#[test]
fn octonion_multiplication_is_not_associative() {
    let (e1, e2, e4) = (basis(1), basis(2), basis(3));
    let left = oct_mul(&oct_mul(&e1, &e2), &e4);
    let right = oct_mul(&e1, &oct_mul(&e2, &e4));
    assert_ne!(left, right, "(e1 e2) e3 != e1 (e2 e3)");
    assert_eq!(left.map(|v| -v), right, "they differ by sign");
}

#[test]
fn octonion_product_overwrites_stale_output() {
    let a = basis(1);
    let mut out = [99.0f64; 8];
    // SAFETY: a is 8 doubles, out is a distinct 8-double buffer; aliasing a with b is read-only.
    unsafe { eml_octonion_mul(a.as_ptr(), a.as_ptr(), out.as_mut_ptr()) };
    assert_eq!(out, [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}
