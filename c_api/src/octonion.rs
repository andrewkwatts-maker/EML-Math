//! Octonion multiplication.
use std::os::raw::c_double;

// ── Octonion multiplication ───────────────────────────────────────────────────

const FANO_LINES: [(usize, usize, usize); 7] = [
    (1, 2, 4),
    (2, 3, 5),
    (3, 4, 6),
    (4, 5, 7),
    (1, 5, 6),
    (2, 6, 7),
    (1, 3, 7),
];

const fn build_oct_table() -> [[(i8, usize); 8]; 8] {
    let mut t = [[(0i8, 0usize); 8]; 8];
    let mut i = 0;
    while i < 8 {
        t[0][i] = (1, i);
        t[i][0] = (1, i);
        i += 1;
    }
    let mut i = 1;
    while i < 8 {
        t[i][i] = (-1, 0);
        i += 1;
    }
    let mut li = 0;
    while li < 7 {
        let (a, b, c) = FANO_LINES[li];
        t[a][b] = (1, c);
        t[b][a] = (-1, c);
        t[b][c] = (1, a);
        t[c][b] = (-1, a);
        t[c][a] = (1, b);
        t[a][c] = (-1, b);
        li += 1;
    }
    t
}

const OCT_TABLE: [[(i8, usize); 8]; 8] = build_oct_table();

/// Multiply two octonions. a and b point to 8-element f64 arrays.
/// Result is written to out (also 8 elements). Caller must allocate out.
/// # Safety
///
/// The caller guarantees that:
/// - `a` is non-null and correctly aligned for `c_double`.
/// - `b` is non-null and correctly aligned for `c_double`.
/// - `out` is non-null and correctly aligned for `c_double`.
/// - the output pointers do not alias each other.
///
/// Violating any of these is undefined behaviour; the debug assertions in the
/// body catch null pointers in a debug build only.
#[no_mangle]
pub unsafe extern "C" fn eml_octonion_mul(
    a: *const c_double,
    b: *const c_double,
    out: *mut c_double,
) {
    debug_assert!(!a.is_null(), "a must not be null");
    debug_assert!(!b.is_null(), "b must not be null");
    debug_assert!(!out.is_null(), "out must not be null");
    let a = std::slice::from_raw_parts(a, 8);
    let b = std::slice::from_raw_parts(b, 8);
    let out = std::slice::from_raw_parts_mut(out, 8);
    for v in out.iter_mut() {
        *v = 0.0;
    }
    // The index is the basis-element number, so it is read from `enumerate`.
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0.0 {
            continue;
        }
        for (j, &bj) in b.iter().enumerate() {
            if bj == 0.0 {
                continue;
            }
            let (sign, k) = OCT_TABLE[i][j];
            debug_assert!(k < 8, "the Fano table must only name real basis indices");
            out[k] += (sign as f64) * ai * bj;
        }
    }
}
