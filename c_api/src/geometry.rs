//! Geometric invariants, Lorentz boost and Schwarzschild Christoffel symbols.
use std::os::raw::{c_double, c_int};
use crate::*;

// ── Geometric invariants ──────────────────────────────────────────────────────

/// √(exp(2x) + (ln y)²) — Euclidean frame invariant.
#[no_mangle]
pub extern "C" fn eml_euclidean_delta(x: c_double, y: c_double) -> c_double {
    let xv = xv_safe(x);
    let ys = y_safe(y);
    let ex = xv.exp();
    let ly = ys.ln();
    (ex * ex + ly * ly).sqrt()
}

/// √|exp(2x) − (c·ln y)²| — Minkowski interval.
/// plus_signature=1 for (+−−−), 0 for (−+++) convention.
#[no_mangle]
pub extern "C" fn eml_minkowski_delta(
    x: c_double,
    y: c_double,
    plus_signature: c_int,
    c: c_double,
) -> c_double {
    let xv = xv_safe(x);
    let ys = y_safe(y);
    let t = xv.exp();
    let s = c * ys.ln();
    let ds2 = if plus_signature != 0 {
        t * t - s * s
    } else {
        s * s - t * t
    };
    ds2.abs().sqrt()
}

/// Rapidity φ = atanh(ln(y) / exp(x)).
/// Returns f64::NAN if the point is not timelike (|ln y| ≥ |exp x|).
#[no_mangle]
pub extern "C" fn eml_rapidity(x: c_double, y: c_double) -> c_double {
    let xv = xv_safe(x);
    let ys = y_safe(y);
    let t = xv.exp();
    let s = ys.ln();
    if t.abs() < 1e-300 {
        return f64::NAN;
    }
    let ratio = s / t;
    if ratio.abs() >= 1.0 {
        return f64::NAN;
    }
    ratio.atanh()
}

/// Causal classification: +1 = timelike, -1 = spacelike, 0 = lightlike.
/// tol is the tolerance for lightlike detection.
#[no_mangle]
pub extern "C" fn eml_causal_type(x: c_double, y: c_double, c: c_double, tol: c_double) -> c_int {
    let xv = xv_safe(x);
    let ys = y_safe(y);
    let t2 = {
        let t = xv.exp();
        t * t
    };
    let s2 = {
        let s = c * ys.ln();
        s * s
    };
    if (t2 - s2).abs() < tol {
        0
    } else if t2 > s2 {
        1
    } else {
        -1
    }
}

// ── Lorentz boost ─────────────────────────────────────────────────────────────

/// Apply a Lorentz boost by rapidity phi with speed of light c.
/// Writes the new EML coordinates into *out_x, *out_y.
/// # Safety
///
/// The caller guarantees that:
/// - `out_x` is non-null and correctly aligned for `c_double`.
/// - `out_y` is non-null and correctly aligned for `c_double`.
/// - the output pointers do not alias each other.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_boost(
    x: c_double,
    y: c_double,
    phi: c_double,
    c: c_double,
    out_x: *mut c_double,
    out_y: *mut c_double,
) {
    debug_assert!(!out_x.is_null(), "out_x must not be null");
    debug_assert!(!out_y.is_null(), "out_y must not be null");
    let xv = xv_safe(x);
    let ys = y_safe(y);
    let t = xv.exp();
    let s = ys.ln();
    let sh = phi.sinh();
    let ch = phi.cosh();
    let t_new = (t * ch - (s / c) * sh).max(1e-300);
    let s_new = (s * ch - t * c * sh).clamp(-709.0, 709.0);
    *out_x = t_new.ln();
    *out_y = s_new.exp();
}

/// Batch boost. All arrays must have exactly n elements.
/// Applies eml_boost(xs[i], ys[i], phis[i], c) for each i.
/// # Safety
///
/// The caller guarantees that:
/// - `xs` is non-null and correctly aligned for `c_double`.
/// - `ys` is non-null and correctly aligned for `c_double`.
/// - `phis` is non-null and correctly aligned for `c_double`.
/// - `out_xs` is non-null and correctly aligned for `c_double`.
/// - `out_ys` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_boost_batch(
    xs: *const c_double,
    ys: *const c_double,
    phis: *const c_double,
    c: c_double,
    n: usize,
    out_xs: *mut c_double,
    out_ys: *mut c_double,
) {
    debug_assert!(!xs.is_null(), "xs must not be null");
    debug_assert!(!ys.is_null(), "ys must not be null");
    debug_assert!(!phis.is_null(), "phis must not be null");
    debug_assert!(!out_xs.is_null(), "out_xs must not be null");
    debug_assert!(!out_ys.is_null(), "out_ys must not be null");
    for i in 0..n {
        eml_boost(
            *xs.add(i),
            *ys.add(i),
            *phis.add(i),
            c,
            out_xs.add(i),
            out_ys.add(i),
        );
    }
}

// ── Schwarzschild Christoffel symbols ────────────────────────────────────────

/// Analytic non-zero Γ^lam_{mu nu} for the Schwarzschild metric (2D slice).
/// Index convention: upper index lam (contravariant), lower indices mu, nu.
/// Metric signature: (-,+) — g_tt < 0, g_rr > 0.
/// r = radial coordinate, rs = Schwarzschild radius (r must be > rs).
#[no_mangle]
pub extern "C" fn eml_schwarzschild_christoffel(
    lam: usize,
    mu: usize,
    nu: usize,
    r: c_double,
    rs: c_double,
) -> c_double {
    if r <= rs || r <= 0.0 {
        return 0.0;
    }
    match (lam, mu, nu) {
        (0, 0, 1) | (0, 1, 0) => rs / (2.0 * r * (r - rs)),
        (1, 0, 0) => rs * (1.0 - rs / r) / (2.0 * r * r),
        (1, 1, 1) => -rs / (2.0 * r * (r - rs)),
        _ => 0.0,
    }
}

