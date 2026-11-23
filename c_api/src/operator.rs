//! Core EML operator and Mirror-Pulse iteration.
use std::os::raw::c_double;
use crate::*;

// ── core EML operator ─────────────────────────────────────────────────────────

/// eml(x, y) = exp(x) - ln(y). Applies frame-shift guard (|y| when y ≤ 0).
#[no_mangle]
pub extern "C" fn eml_tension(x: c_double, y: c_double) -> c_double {
    let xv = xv_safe(x);
    xv.exp() - y_safe(y).ln()
}

// ── Mirror-Pulse iteration ────────────────────────────────────────────────────

/// One Mirror-Pulse step: (x, y) → (|y|, exp(x) − ln(|y|)).
/// Writes the new x and y values into *out_x and *out_y.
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
pub unsafe extern "C" fn eml_mirror_pulse(
    x: c_double,
    y: c_double,
    out_x: *mut c_double,
    out_y: *mut c_double,
) {
    debug_assert!(!out_x.is_null(), "out_x must not be null");
    debug_assert!(!out_y.is_null(), "out_y must not be null");
    let xv = xv_safe(x);
    let ys = y_safe(y);
    let t = xv.exp() - ys.ln();
    *out_x = ys;
    *out_y = t;
}

/// Run n_pulses Mirror-Pulse steps from (x0, y0).
/// Caller must pre-allocate out_xs[n_pulses+1] and out_ys[n_pulses+1].
/// out_xs[0] = x0, out_ys[0] = y0; subsequent indices are the iterated states.
/// # Safety
///
/// The caller guarantees that:
/// - `out_xs` is non-null and correctly aligned for `c_double`.
/// - `out_ys` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_simulate_pulses(
    x0: c_double,
    y0: c_double,
    n_pulses: usize,
    out_xs: *mut c_double,
    out_ys: *mut c_double,
) {
    debug_assert!(!out_xs.is_null(), "out_xs must not be null");
    debug_assert!(!out_ys.is_null(), "out_ys must not be null");
    *out_xs.add(0) = x0;
    *out_ys.add(0) = y0;
    let mut x = x0;
    let mut y = y0;
    for i in 1..=n_pulses {
        let xv = xv_safe(x);
        let ys = y_safe(y);
        let t = xv.exp() - ys.ln();
        x = ys;
        y = t;
        *out_xs.add(i) = x;
        *out_ys.add(i) = y;
    }
}

