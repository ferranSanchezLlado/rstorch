//! The Gaussian error function and the exact GELU built on it.
//!
//! [`erf`] and [`gelu`] are the definitions, in `f64`. [`erf_narrow`] and
//! [`gelu_narrow`] read a table of polynomials instead: about 20 times faster,
//! and the same value once it is rounded to `f32`.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};
use std::sync::LazyLock;

/// Error function `erf(x)`, evaluated in `f64`.
///
/// `erf` is odd, so the sign is handled up front and the body works on
/// `|x|`. Two convergent, self-contained methods (no external dependency,
/// no magic-constant tables to transcribe) cover the whole range to full f64
/// accuracy:
/// - `|x| < 2`: the Maclaurin series
///   `erf(x) = 2/√π · Σ (−1)ⁿ x^(2n+1) / (n!(2n+1))`, summed until the term
///   is below the running total's ulp.
/// - `2 ≤ |x| < 6`: `erf(x) = 1 − erfc(x)`, with `erfc` from the Lentz
///   evaluation of its standard continued fraction.
/// - `|x| ≥ 6`: `erf` has saturated to `±1` to well within f64.
pub(super) fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let sign = x.is_sign_negative();
    let ax = x.abs();
    let magnitude = if ax < 2.0 {
        erf_series(ax)
    } else if ax >= 6.0 {
        1.0
    } else {
        1.0 - erfc_cont_frac(ax)
    };
    if sign { -magnitude } else { magnitude }
}

/// `erf(x)` for `x ≥ 0` via its Maclaurin series (converges quickly for the
/// small arguments GELU sees).
fn erf_series(x: f64) -> f64 {
    // `term` is (-1)^n x^(2n+1) / n!; the summand is `term / (2n+1)`.
    let mut total = 0.0f64;
    let mut term = x;
    for n in 0..200usize {
        let add = term / (2.0 * n as f64 + 1.0);
        total += add;
        if n > 2 && add.abs() < total.abs() * f64::EPSILON {
            break;
        }
        term *= -x * x / (n as f64 + 1.0);
    }
    FRAC_2_SQRT_PI * total
}

/// `erfc(x)` for `x > 0` via the Lentz evaluation of the continued fraction
/// `erfc(x) = exp(−x²)/√π · 1/(x + ½/(x + 1/(x + 3⁄2/(x + …))))`.
fn erfc_cont_frac(x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let mut b = x;
    let mut c = 1e300;
    let mut d = if b == 0.0 { 1e300 } else { 1.0 / b };
    let mut h = d;
    for i in 1..300usize {
        let a = i as f64 / 2.0;
        b = x;
        d = b + a * d;
        if d == 0.0 {
            d = TINY;
        }
        c = b + a / c;
        if c == 0.0 {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < f64::EPSILON {
            break;
        }
    }
    // 1/√π = ½ · (2/√π); the stable constant is FRAC_2_SQRT_PI.
    (-x * x).exp() * (0.5 * FRAC_2_SQRT_PI) * h
}

/// The **exact** GELU `x·Φ(x) = ½·x·(1 + erf(x/√2))`, evaluated in `f64`.
///
/// Below -3 the sum cancels: it keeps ever fewer digits of `Φ(x)`, and none
/// from -8.5 on. There `Φ(x) = ½·erfc(-x/√2)` is evaluated directly.
pub(super) fn gelu(x: f64) -> f64 {
    let z = x * FRAC_1_SQRT_2;
    if x < -3.0 {
        0.5 * x * erfc_cont_frac(-z)
    } else {
        0.5 * x * (1.0 + erf(z))
    }
}

// ---------------------------------------------------------------------------
// The table
// ---------------------------------------------------------------------------

/// The table covers `1 + erf(z)` for `z` in `FIRST..LAST`. Past `LAST` it is 2,
/// as in [`erf`]; `x·Φ(x)` rounds to zero in `f32` before `z` gets to `FIRST`.
const FIRST: f64 = -10.5;
const LAST: f64 = 6.0;
const CELLS_PER_UNIT: f64 = 16.0;
const CELLS: usize = ((LAST - FIRST) * CELLS_PER_UNIT) as usize;
/// Leaves a relative error of 2e-10 at `FIRST`, where the function is steepest
/// for its size, and none that `f64` can hold from `z = -3` up.
const DEGREE: usize = 10;

fn center(cell: usize) -> f64 {
    FIRST + (cell as f64 + 0.5) / CELLS_PER_UNIT
}

/// The Taylor polynomial of `1 + erf(z)` around the center of each cell.
static CELL_POLYNOMIALS: LazyLock<Vec<[f64; DEGREE + 1]>> = LazyLock::new(|| {
    (0..CELLS)
        .map(|cell| {
            let c = center(cell);
            let mut polynomial = [0.0; DEGREE + 1];
            polynomial[0] = if c < -2.0 {
                erfc_cont_frac(-c)
            } else {
                1.0 + erf(c)
            };
            // The derivative is 2/√π·w with w = exp(-z²), and w' = -2·z·w gives
            // w's own coefficients: (n+1)·w[n+1] = -2·(c·w[n] + w[n-1]).
            let (mut before, mut w) = (0.0, (-c * c).exp());
            for n in 0..DEGREE {
                let next = (n + 1) as f64;
                polynomial[n + 1] = FRAC_2_SQRT_PI * w / next;
                (before, w) = (w, -2.0 * (c * w + before) / next);
            }
            polynomial
        })
        .collect()
});

/// `1 + erf(z)` for `z` in `FIRST..LAST`.
#[inline(always)]
fn one_plus_erf(z: f64) -> f64 {
    let cell = ((z - FIRST) * CELLS_PER_UNIT) as usize;
    let t = z - center(cell);
    let [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10] = CELL_POLYNOMIALS[cell];
    // Even and odd powers apart: two short chains the processor can overlap.
    let s = t * t;
    let even = c0 + s * (c2 + s * (c4 + s * (c6 + s * (c8 + s * c10))));
    let odd = c1 + s * (c3 + s * (c5 + s * (c7 + s * c9)));
    even + t * odd
}

/// Whether `value` is so close to halfway between two `f32`s that the error of
/// the table could decide which one it rounds to.
///
/// "So close" is 2^13 of the last places of an `f64`, ten times what the table
/// and the definitions differ by from `x = -3` up. One value in 30,000 is.
#[inline]
fn rounds_uncertainly(value: f64) -> bool {
    const HALFWAY: u64 = 1 << 28;
    (value.to_bits() & (2 * HALFWAY - 1)).abs_diff(HALFWAY) < 1 << 13
}

/// [`gelu`], for a result that is about to be rounded to `f32` or narrower.
#[inline]
pub(super) fn gelu_narrow(x: f64) -> f64 {
    let z = x * FRAC_1_SQRT_2;
    if x.abs() < 1e-20 {
        // `1 + erf(z)` is 1. Halving an `f32` this small can land exactly
        // halfway between two others, so nothing else will do.
        return 0.5 * x;
    }
    if z >= LAST {
        return x;
    }
    // Written so that a NaN is not in the table.
    if z >= FIRST {
        let value = 0.5 * x * one_plus_erf(z);
        if !rounds_uncertainly(value) {
            return value;
        }
    }
    gelu(x)
}

/// [`erf`], for a result that is about to be rounded to `f32` or narrower.
#[inline]
pub(super) fn erf_narrow(x: f64) -> f64 {
    // Closer to zero, subtracting the 1 leaves too few digits, and the series
    // takes only a few terms.
    if (4e-3..LAST).contains(&x.abs()) {
        let value = one_plus_erf(x.abs()) - 1.0;
        if !rounds_uncertainly(value) {
            return value.copysign(x);
        }
    }
    erf(x)
}

#[cfg(test)]
mod tests;
