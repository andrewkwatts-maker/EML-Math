//! Batch arithmetic loops.
use std::os::raw::c_double;
use crate::*;

// ── Batch arithmetic (auto-vectorisable scalar loops) ─────────────────────────

/// Batch exp: out[i] = eml_exp(xs[i]) for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `xs` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_exp_batch(n: usize, xs: *const c_double, out: *mut c_double) {
    debug_assert!(!xs.is_null(), "xs must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = eml_exp(*xs.add(i));
    }
}

/// Batch ln: out[i] = eml_ln(ys[i]) for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `ys` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_ln_batch(n: usize, ys: *const c_double, out: *mut c_double) {
    debug_assert!(!ys.is_null(), "ys must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = eml_ln(*ys.add(i));
    }
}

/// Batch add: out[i] = as_[i] + bs[i] for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `as_` is non-null and correctly aligned for `c_double`.
/// - `bs` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_add_batch(
    n: usize,
    as_: *const c_double,
    bs: *const c_double,
    out: *mut c_double,
) {
    debug_assert!(!as_.is_null(), "as_ must not be null");
    debug_assert!(!bs.is_null(), "bs must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = *as_.add(i) + *bs.add(i);
    }
}

/// Batch sub: out[i] = as_[i] - bs[i] for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `as_` is non-null and correctly aligned for `c_double`.
/// - `bs` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_sub_batch(
    n: usize,
    as_: *const c_double,
    bs: *const c_double,
    out: *mut c_double,
) {
    debug_assert!(!as_.is_null(), "as_ must not be null");
    debug_assert!(!bs.is_null(), "bs must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = *as_.add(i) - *bs.add(i);
    }
}

/// Batch mul: out[i] = as_[i] * bs[i] for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `as_` is non-null and correctly aligned for `c_double`.
/// - `bs` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_mul_batch(
    n: usize,
    as_: *const c_double,
    bs: *const c_double,
    out: *mut c_double,
) {
    debug_assert!(!as_.is_null(), "as_ must not be null");
    debug_assert!(!bs.is_null(), "bs must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = *as_.add(i) * *bs.add(i);
    }
}

/// Batch div: out[i] = as_[i] / bs[i]. Writes NaN when |bs[i]| < 1e-300.
/// # Safety
///
/// The caller guarantees that:
/// - `as_` is non-null and correctly aligned for `c_double`.
/// - `bs` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_div_batch(
    n: usize,
    as_: *const c_double,
    bs: *const c_double,
    out: *mut c_double,
) {
    debug_assert!(!as_.is_null(), "as_ must not be null");
    debug_assert!(!bs.is_null(), "bs must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = eml_div(*as_.add(i), *bs.add(i));
    }
}

/// Batch sqrt: out[i] = eml_sqrt(xs[i]) for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `xs` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_sqrt_batch(n: usize, xs: *const c_double, out: *mut c_double) {
    debug_assert!(!xs.is_null(), "xs must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = eml_sqrt(*xs.add(i));
    }
}

/// Batch sin: out[i] = sin(xs[i]) for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `xs` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_sin_batch(n: usize, xs: *const c_double, out: *mut c_double) {
    debug_assert!(!xs.is_null(), "xs must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = (*xs.add(i)).sin();
    }
}

/// Batch cos: out[i] = cos(xs[i]) for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `xs` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_cos_batch(n: usize, xs: *const c_double, out: *mut c_double) {
    debug_assert!(!xs.is_null(), "xs must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = (*xs.add(i)).cos();
    }
}

/// Batch eml_tension: out[i] = eml(xs[i], ys[i]) for i in 0..n.
/// # Safety
///
/// The caller guarantees that:
/// - `xs` is non-null and correctly aligned for `c_double`.
/// - `ys` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - every array above is valid for the full element count requested,
///   and the output arrays do not alias the inputs.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_tension_batch(
    n: usize,
    xs: *const c_double,
    ys: *const c_double,
    out: *mut c_double,
) {
    debug_assert!(!xs.is_null(), "xs must not be null");
    debug_assert!(!ys.is_null(), "ys must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    for i in 0..n {
        *out.add(i) = eml_tension(*xs.add(i), *ys.add(i));
    }
}

