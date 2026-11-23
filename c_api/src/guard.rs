//! Input guards shared by the exported entry points.

pub const MAX_C_BATCH: usize = 1_048_576;

/// `f64::MAX.ln()`.
///
/// This file carried the rounded-down literal `709.78`, so for `x` in
/// `(709.78, 709.782712893384]` the C API dampened `x` to `ln(x)` where both
/// Python and `eml_core` did not -- a divergence of order 1e308. Keep equal to
/// `eml_core::guard::OVERFLOW_THRESHOLD` and to Python's
/// `eml_math.constants.OVERFLOW_THRESHOLD`.
pub(crate) const OVERFLOW_THRESHOLD: f64 = 709.782712893384;

// ── internal helpers ──────────────────────────────────────────────────────────

/// Frame-shift guard: map `y` into the domain of `ln`.
///
/// The floor applies only to zero. The previous `y.abs().max(1e-300)` also
/// crushed legitimate subnormals such as `y = -1e-320` up to `1e-300`, which
/// shifts `ln(y)` by a factor of 46.
#[inline]
pub(crate) fn y_safe(y: f64) -> f64 {
    debug_assert!(
        !y.is_nan(),
        "y_safe received NaN; the caller must screen it"
    );
    let a = if y <= 0.0 { y.abs() } else { y };
    debug_assert!(
        a >= 0.0,
        "the frame shift must produce a non-negative magnitude"
    );
    if a == 0.0 {
        1e-300
    } else {
        a
    }
}

/// Slipping-Wheel dampening, so `exp(x)` stays finite.
#[inline]
pub(crate) fn xv_safe(x: f64) -> f64 {
    debug_assert!(
        !x.is_nan(),
        "xv_safe received NaN; the caller must screen it"
    );
    debug_assert!(
        x.is_finite() || x.is_infinite(),
        "a non-NaN float is either finite or infinite; NaN was excluded above"
    );
    if x > OVERFLOW_THRESHOLD {
        x.ln()
    } else {
        x
    }
}
