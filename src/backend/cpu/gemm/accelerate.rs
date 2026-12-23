//! Apple's Accelerate BLAS as a third kernel for [`gemm`](super::gemm).
//!
//! Accelerate picks its own thread count and kernels per machine, so it is
//! called once per product from the thread that asked for it, never from a
//! rayon task, and the module's reproducibility promise does not cover it.

use std::borrow::Cow;
use std::ffi::c_int;

use super::{Dims, Mat, Out, Real, Write};

const ROW_MAJOR: c_int = 101;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
    fn cblas_dgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );
}

/// An element type with a `cblas_?gemm`.
pub(in crate::backend::cpu) trait Blas: Sized {
    /// `C = op(A) · op(B) + beta · C`, row-major.
    ///
    /// # Safety
    ///
    /// Each pointer must be valid for its matrix at its leading dimension, `c`
    /// for exclusive writes, and every leading dimension at least the length of
    /// the row it strides over.
    unsafe fn cblas(
        dims: [c_int; 3],
        a: (*const Self, c_int, c_int),
        b: (*const Self, c_int, c_int),
        accumulate: bool,
        c: (*mut Self, c_int),
    );
}

macro_rules! impl_blas {
    ($ty:ty, $gemm:ident) => {
        impl Blas for $ty {
            unsafe fn cblas(
                [m, k, n]: [c_int; 3],
                a: (*const Self, c_int, c_int),
                b: (*const Self, c_int, c_int),
                accumulate: bool,
                c: (*mut Self, c_int),
            ) {
                let beta = if accumulate { 1.0 } else { 0.0 };
                // SAFETY: the caller upholds the BLAS contract; the signature
                // matches the framework's `cblas.h`, whose enums are C ints.
                unsafe {
                    $gemm(
                        ROW_MAJOR, a.1, b.1, m, n, k, 1.0, a.0, a.2, b.0, b.2, beta, c.0, c.1,
                    );
                }
            }
        }
    };
}

impl_blas!(f32, cblas_sgemm);
impl_blas!(f64, cblas_dgemm);

/// An operand as BLAS takes it: one unit stride and one leading dimension.
struct Operand<'a, T: Clone> {
    data: Cow<'a, [T]>,
    trans: c_int,
    ld: usize,
}

impl<'a, T: Real> Operand<'a, T> {
    /// Copies only when neither axis is contiguous (or a stride repeats
    /// elements, which a leading dimension cannot express).
    fn new(x: Mat<'a, T>, rows: usize, cols: usize) -> Self {
        // The stride of an axis of length one is never taken.
        let unit = |stride, len| stride == 1 || len == 1;
        let leading = |stride, len, inner: usize| if len == 1 { inner } else { stride };
        let (row_ld, col_ld) = (leading(x.rs, rows, cols), leading(x.cs, cols, rows));
        if unit(x.cs, cols) && row_ld >= cols {
            Operand {
                data: Cow::Borrowed(x.data),
                trans: NO_TRANS,
                ld: row_ld,
            }
        } else if unit(x.rs, rows) && col_ld >= rows {
            Operand {
                data: Cow::Borrowed(x.data),
                trans: TRANS,
                ld: col_ld,
            }
        } else {
            let element = |at: usize| x.data[at / cols * x.rs + at % cols * x.cs];
            Operand {
                data: (0..rows * cols).map(element).collect(),
                trans: NO_TRANS,
                ld: cols,
            }
        }
    }
}

/// Run every product through BLAS, or return `false` having written nothing:
/// on a rayon worker, or when a dimension does not fit a C int.
///
/// Expects what [`run_blocks`](super::run_blocks) has checked: nothing is
/// empty and `out` holds every product.
pub(super) fn gemm<'a, T, F>(d: Dims, operands: F, write: Write, out: &mut Out<'_, T>) -> bool
where
    T: Real,
    F: Fn(usize) -> (Mat<'a, T>, Mat<'a, T>),
{
    #[cfg(feature = "rayon")]
    if rayon::current_thread_index().is_some() {
        return false;
    }
    let int = |len: usize| c_int::try_from(len).ok();
    let (Some(m), Some(k), Some(n), Some(ldc)) = (int(d.m), int(d.k), int(d.n), int(out.rs)) else {
        return false;
    };
    // Same-shaped operands of one call share their strides, so the first pair
    // settles whether the leading dimensions fit.
    for product in 0..out.count {
        let (lhs, rhs) = operands(product);
        lhs.check(d.m, d.k);
        rhs.check(d.k, d.n);
        let (a, b) = (Operand::new(lhs, d.m, d.k), Operand::new(rhs, d.k, d.n));
        let (Some(lda), Some(ldb)) = (int(a.ld), int(b.ld)) else {
            assert_eq!(product, 0, "operand strides differ within one call");
            return false;
        };
        let c = &mut out.data[product * d.m * out.rs..];
        // SAFETY: `check` bounds every element the operands' strides reach,
        // `Operand::new` keeps those strides or makes a dense copy, and its
        // leading dimensions cover a row. `c` starts at this product and the
        // caller checked that all `count` products fit behind an exclusive
        // borrow; `out.rs >= d.n`.
        unsafe {
            T::cblas(
                [m, k, n],
                (a.data.as_ptr(), a.trans, lda),
                (b.data.as_ptr(), b.trans, ldb),
                write == Write::Accumulate,
                (c.as_mut_ptr(), ldc),
            );
        }
    }
    true
}
