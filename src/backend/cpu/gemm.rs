//! The f32/f64 matrix multiply under `matmul` and convolution.
//!
//! [`gemm`] computes `out[b] = lhs(b) @ rhs(b)` for a run of same-shaped
//! matrices, over arbitrary strides. Two kernels do the work, picked from the
//! shape and the memory layout:
//!
//! - **packed** — the `matrixmultiply` crate: both operands are copied into
//!   cache-sized panels and multiplied by a runtime-detected SIMD kernel.
//! - **direct** — one output row at a time from the operands as they lie,
//!   for products with too few rows (or columns, by transposing) to repay the
//!   packing: a KV-cached decode step, batch-1 inference.
//!
//! # Reproducibility
//!
//! Neither kernel adds an element's `k` terms in plain ascending order, so
//! results differ from the generic kernel's in the last bits, within the usual
//! `k · eps · Σ|a·b|` bound. That bound assumes no partial sum overflows, and
//! the partial sums are different ones: with terms near the type's maximum, a
//! sum that cancels in ascending order can reach infinity here, and the reverse.
//! The same values in another layout (transposed, or with gaps between rows)
//! may take another kernel and differ in the last bits too.
//!
//! What does hold is that the split across threads does not change a result:
//! rayon on or off, any pool size, any [`Threads`] choice gives the same bits on
//! the same machine. That rests on each output element being computed by a
//! sequence of operations that depends on `k` and on the kernel, not on where
//! the element sits in the block handed to it. The direct kernel is written that
//! way, and the kernel is chosen for the whole product, never for a block. For
//! `matrixmultiply` it follows from the crate's structure — `k` is cut at
//! multiples of a constant, and full and edge tiles share one micro-kernel. That
//! is not part of its interface, so `every_partition_gives_the_same_bits` checks
//! it for the version in the lockfile, and the crate docs do not promise it.
//! Blocks that ignore the thread count would not need it, but each block packs
//! its own operands, so a single thread would pay for blocks only a pool can
//! use: 10-13% on products from 64x784x128 to 512x512x512, at the best block
//! size found for both.
//!
//! With the `accelerate` feature on macOS, [`Threads::Pool`] products go to
//! Apple's BLAS instead and none of this section applies to them.

use crate::backend::parallel;

#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod accelerate;

/// Whether products outside a rayon task go to Accelerate, which threads
/// itself. Callers then leave all splitting to it.
pub(super) const BLAS: bool = cfg!(all(feature = "accelerate", target_os = "macos"));

/// Up to this many rows (or columns) a product takes the direct kernel: packing
/// touches every element of the larger operand once, and this few rows never
/// earn that back.
const DIRECT_ROWS: usize = 4;

/// [`DIRECT_ROWS`] where the other operand is row-major, whose direct kernel is
/// a little faster than dot products.
const DIRECT_ROWS_ROW_MAJOR: usize = 5;

/// Smallest block, in multiply-adds, worth handing to another thread. A block
/// packs its own copy of the operand panels it reads.
#[cfg(feature = "rayon")]
const MIN_BLOCK_WORK: usize = 1 << 19;

/// Block edges are multiples of this where possible, so only the last block
/// along an axis runs the micro-kernel's partial tiles.
#[cfg(feature = "rayon")]
const BLOCK_ALIGN: usize = 16;

/// Independent partial sums per dot product: enough registers' worth to hide
/// the latency of a fused multiply-add behind its throughput.
const LANES: usize = 32;

/// Matrix rows combined per pass over the output row in the row-major kernel.
const ROWS: usize = 4;

/// Output columns handled per pass in the row-major kernel. The output has to
/// stay cached across all `k` rows, but shorter runs than this lose more to
/// restarting the prefetch of every `rhs` row than they save.
const COLS: usize = 1 << 14;

#[cfg(all(feature = "accelerate", target_os = "macos"))]
use accelerate::Blas;
/// Nothing to ask of an element type where there is no Accelerate.
#[cfg(not(all(feature = "accelerate", target_os = "macos")))]
pub(super) trait Blas {}
#[cfg(not(all(feature = "accelerate", target_os = "macos")))]
impl<T> Blas for T {}

/// The element types with a packed kernel.
pub(super) trait Real: Blas + Copy + Send + Sync + 'static {
    const ZERO: Self;
    fn add(self, other: Self) -> Self;
    fn is_finite(self) -> bool;
    /// `self + a * b`, rounded once if `FUSED`.
    ///
    /// # Safety
    ///
    /// The CPU must have the instruction for `FUSED`.
    unsafe fn mul_add<const FUSED: bool>(self, a: Self, b: Self) -> Self;
    /// `matrixmultiply`'s `C = A·B + beta·C`.
    ///
    /// # Safety
    ///
    /// `a`, `b` and `c` must be valid for the strided `m×k`, `k×n` and `m×n`
    /// accesses, and `c` must alias neither itself nor the operands.
    #[allow(clippy::too_many_arguments)]
    unsafe fn packed(
        m: usize,
        k: usize,
        n: usize,
        a: (*const Self, isize, isize),
        b: (*const Self, isize, isize),
        accumulate: bool,
        c: (*mut Self, isize, isize),
    );
}

macro_rules! impl_real {
    ($ty:ty, $gemm:path, $fused:path) => {
        impl Real for $ty {
            const ZERO: Self = 0.0;

            #[inline(always)]
            fn add(self, other: Self) -> Self {
                self + other
            }

            #[inline(always)]
            fn is_finite(self) -> bool {
                <$ty>::is_finite(self)
            }

            #[inline(always)]
            unsafe fn mul_add<const FUSED: bool>(self, a: Self, b: Self) -> Self {
                if FUSED {
                    // SAFETY: the caller vouches for the instruction.
                    unsafe { $fused(a, b, self) }
                } else {
                    self + a * b
                }
            }

            unsafe fn packed(
                m: usize,
                k: usize,
                n: usize,
                a: (*const Self, isize, isize),
                b: (*const Self, isize, isize),
                accumulate: bool,
                c: (*mut Self, isize, isize),
            ) {
                let beta = if accumulate { 1.0 } else { 0.0 };
                // SAFETY: the caller upholds the same contract.
                unsafe {
                    $gemm(
                        m, k, n, 1.0, a.0, a.1, a.2, b.0, b.1, b.2, beta, c.0, c.1, c.2,
                    );
                }
            }
        }
    };
}

impl_real!(f32, matrixmultiply::sgemm, fused::f32);
impl_real!(f64, matrixmultiply::dgemm, fused::f64);

/// `a * b + c`, rounded once.
///
/// On x86 `mul_add` is only the instruction where the compiler inlines it. Otherwise
/// it calls the C library, and MinGW's `fma` rounds twice.
mod fused {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm_cvtsd_f64, _mm_cvtss_f32, _mm_fmadd_sd, _mm_fmadd_ss, _mm_set_sd, _mm_set_ss,
    };

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "fma")]
    pub(super) fn f32(a: f32, b: f32, c: f32) -> f32 {
        _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "fma")]
    pub(super) fn f64(a: f64, b: f64, c: f64) -> f64 {
        _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
    }

    /// # Safety
    ///
    /// None is needed; the signature is that of x86.
    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) unsafe fn f32(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }

    /// # Safety
    ///
    /// None is needed; the signature is that of x86.
    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) unsafe fn f64(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }
}

/// Evaluate `$body` with `$E` naming the element type when `$dtype` has a
/// packed kernel, as `Some`; `None` sends the caller to its generic kernel.
macro_rules! dispatch_real {
    ($dtype:expr, $E:ident => $body:expr) => {
        match $dtype {
            $crate::dtype::DType::F32 => {
                type $E = f32;
                Some($body)
            }
            $crate::dtype::DType::F64 => {
                type $E = f64;
                Some($body)
            }
            _ => None,
        }
    };
}
pub(super) use dispatch_real;

/// A strided matrix whose element `(i, j)` is `data[i * rs + j * cs]`.
#[derive(Clone, Copy)]
pub(super) struct Mat<'a, T> {
    pub(super) data: &'a [T],
    pub(super) rs: usize,
    pub(super) cs: usize,
}

impl<'a, T> Mat<'a, T> {
    pub(super) fn new(data: &'a [T], rs: usize, cs: usize) -> Self {
        Mat { data, rs, cs }
    }

    pub(super) fn transposed(self) -> Self {
        Mat::new(self.data, self.cs, self.rs)
    }

    /// The submatrix starting at `(i, j)`, which must be a valid element.
    fn at(self, i: usize, j: usize) -> Self {
        Mat::new(&self.data[i * self.rs + j * self.cs..], self.rs, self.cs)
    }

    /// Panic unless a non-empty `rows × cols` read stays inside `data`. This is
    /// what makes the raw-pointer kernels sound behind a safe [`gemm`].
    fn check(&self, rows: usize, cols: usize) {
        let last = (rows - 1) * self.rs + (cols - 1) * self.cs;
        assert!(last < self.data.len(), "gemm operand out of bounds");
    }
}

/// Where the output goes: written over, or added to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Write {
    Replace,
    Accumulate,
}

/// Whether [`gemm`] may use the thread pool. Callers that already split their
/// own work pass `Caller`, so parallel regions never nest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Threads {
    Pool,
    Caller,
}

/// The dimensions of an `m×k @ k×n` product.
#[derive(Clone, Copy)]
pub(super) struct Dims {
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
}

/// Which kernel a whole product runs, decided once from its shape and strides.
#[derive(Clone, Copy)]
enum Kernel {
    Packed,
    /// Row by row; `rhs` has a unit stride along one axis.
    Direct,
    /// [`Direct`](Kernel::Direct) on `outᵀ = rhsᵀ @ lhsᵀ`.
    DirectTransposed,
}

impl Kernel {
    fn pick<T>(d: Dims, lhs: Mat<'_, T>, rhs: Mat<'_, T>) -> Kernel {
        // The most rows the direct kernel takes against a matrix with these
        // strides.
        let limit = |rs, cs| match (rs, cs) {
            (_, 1) => DIRECT_ROWS_ROW_MAJOR,
            (1, _) => DIRECT_ROWS,
            _ => 0,
        };
        if d.m <= limit(rhs.rs, rhs.cs) {
            Kernel::Direct
        } else if d.n <= limit(lhs.cs, lhs.rs) {
            Kernel::DirectTransposed
        } else {
            Kernel::Packed
        }
    }
}

/// The output: `count` row-major matrices, one after another, whose rows start
/// `rs` elements apart.
pub(super) struct Out<'a, T> {
    pub(super) data: &'a mut [T],
    pub(super) rs: usize,
    pub(super) count: usize,
}

/// A shareable pointer to the output, written through disjoint blocks.
struct Target<T>(*mut T);
// SAFETY: `run_blocks` gives every task its own block of the output, so no
// element is reachable from two threads.
unsafe impl<T: Send> Sync for Target<T> {}

impl<T> Target<T> {
    /// # Safety
    ///
    /// `offset` must be inside the output.
    unsafe fn at(&self, offset: usize) -> *mut T {
        // SAFETY: in bounds by the caller's contract.
        unsafe { self.0.add(offset) }
    }
}

/// Multiply `out.count` pairs of same-shaped matrices: product `b` is that of
/// the pair `operands(b)`.
///
/// # Panics
///
/// If the output or an operand is too short for its dimensions.
pub(super) fn gemm<'a, T, F>(d: Dims, operands: F, write: Write, threads: Threads, out: Out<'_, T>)
where
    T: Real,
    F: Fn(usize) -> (Mat<'a, T>, Mat<'a, T>) + Send + Sync,
{
    let block = match threads {
        Threads::Pool => block_shape(d, out.count),
        Threads::Caller => (d.m, d.n),
    };
    run_blocks(d, operands, write, threads, block, out);
}

/// [`gemm`] over a given block shape.
fn run_blocks<'a, T, F>(
    d: Dims,
    operands: F,
    write: Write,
    threads: Threads,
    block: (usize, usize),
    out: Out<'_, T>,
) where
    T: Real,
    F: Fn(usize) -> (Mat<'a, T>, Mat<'a, T>) + Send + Sync,
{
    let Out { data, rs, count } = out;
    if count == 0 || d.m == 0 || d.n == 0 {
        return;
    }
    let rows = count * d.m;
    assert!(
        rs >= d.n && (rows - 1) * rs + d.n <= data.len(),
        "gemm output out of bounds"
    );
    if d.k == 0 {
        if write == Write::Replace {
            for row in data.chunks_mut(rs).take(rows) {
                row[..d.n].fill(T::ZERO);
            }
        }
        return;
    }
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    if threads == Threads::Pool {
        let mut out = Out {
            data: &mut *data,
            rs,
            count,
        };
        if accelerate::gemm(d, &operands, write, &mut out) {
            return;
        }
    }

    let (grid_m, grid_n) = (d.m.div_ceil(block.0), d.n.div_ceil(block.1));
    let per_product = grid_m * grid_n;
    let target = Target(data.as_mut_ptr());
    let run = |index: usize| {
        let (product, cell) = (index / per_product, index % per_product);
        let (i, j) = ((cell / grid_n) * block.0, (cell % grid_n) * block.1);
        let (lhs, rhs) = operands(product);
        lhs.check(d.m, d.k);
        rhs.check(d.k, d.n);
        let part = Dims {
            m: block.0.min(d.m - i),
            k: d.k,
            n: block.1.min(d.n - j),
        };
        let kernel = Kernel::pick(d, lhs, rhs);
        // SAFETY: the extents of the operands and of the output were checked
        // above, `(i, j)` and `part` lie inside product `product`, and distinct
        // indices map to disjoint blocks.
        unsafe {
            let out = target.at((product * d.m + i) * rs + j);
            run_block(kernel, part, lhs.at(i, 0), rhs.at(0, j), write, out, rs);
        }
    };

    let tasks = count * per_product;
    match threads {
        Threads::Caller => (0..tasks).for_each(run),
        Threads::Pool => {
            // A unit slice: the driver only needs something to count.
            let cost = block.0 * block.1 * d.k;
            parallel::for_each_mut(&mut vec![(); tasks], cost, |index, ()| run(index));
        }
    }
}

/// Whether splitting `items` equal pieces of work across threads would keep the
/// pool busy. If so a caller should split those and pass [`Threads::Caller`];
/// otherwise it should leave the pool to [`gemm`].
pub(super) fn splits_across(items: usize) -> bool {
    if BLAS {
        return false;
    }
    #[cfg(feature = "rayon")]
    {
        items * 2 >= rayon::current_num_threads()
    }
    #[cfg(not(feature = "rayon"))]
    {
        items > 1
    }
}

/// The largest block one task computes. Without a pool that is the whole
/// product, which packs each operand once.
#[cfg(not(feature = "rayon"))]
fn block_shape(d: Dims, _count: usize) -> (usize, usize) {
    (d.m, d.n)
}

/// The largest block one task computes: near-square, so the panels a block
/// packs are small next to the work it does with them, and sized to give each
/// thread a couple of them.
#[cfg(feature = "rayon")]
fn block_shape(d: Dims, count: usize) -> (usize, usize) {
    let work = count.saturating_mul(d.m * d.n).saturating_mul(d.k);
    let wanted = (work / MIN_BLOCK_WORK).min(rayon::current_num_threads() * 2);
    let blocks = wanted.div_ceil(count.max(1));
    if blocks <= 1 {
        return (d.m, d.n);
    }
    let area = (d.m * d.n).div_ceil(blocks);
    // The shorter output axis gets the square edge; the other takes the rest.
    let edge = align(area.isqrt());
    if d.m <= d.n {
        let rows = edge.min(d.m);
        (rows, align(area.div_ceil(rows)).min(d.n))
    } else {
        let cols = edge.min(d.n);
        (align(area.div_ceil(cols)).min(d.m), cols)
    }
}

#[cfg(feature = "rayon")]
fn align(len: usize) -> usize {
    len.next_multiple_of(BLOCK_ALIGN)
}

/// Compute one block of a product into `out`, whose rows are `stride` apart.
///
/// # Safety
///
/// `lhs` and `rhs` must cover `d`, and `out` must be valid for exclusive writes
/// of `d.m` rows of `d.n` elements at that stride.
unsafe fn run_block<T: Real>(
    kernel: Kernel,
    d: Dims,
    lhs: Mat<'_, T>,
    rhs: Mat<'_, T>,
    write: Write,
    out: *mut T,
    stride: usize,
) {
    // SAFETY: forwarded from the caller; transposing swaps the output strides
    // along with the operands.
    unsafe {
        match kernel {
            Kernel::Packed => T::packed(
                d.m,
                d.k,
                d.n,
                (lhs.data.as_ptr(), lhs.rs as isize, lhs.cs as isize),
                (rhs.data.as_ptr(), rhs.rs as isize, rhs.cs as isize),
                write == Write::Accumulate,
                (out, stride as isize, 1),
            ),
            Kernel::Direct => direct(d, lhs, rhs, write, out, (stride, 1)),
            Kernel::DirectTransposed => {
                let d = Dims {
                    m: d.n,
                    k: d.k,
                    n: d.m,
                };
                direct(
                    d,
                    rhs.transposed(),
                    lhs.transposed(),
                    write,
                    out,
                    (1, stride),
                );
            }
        }
    }
}

/// Whether every machine of this target fuses multiply-adds.
const FUSED: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));

/// `out[i, j] = lhs[i, :] · rhs[:, j]` without packing. Fuses multiply-adds wherever
/// `matrixmultiply` does, so that a product of a few terms has the same bits from
/// either kernel.
///
/// # Safety
///
/// `out` must be valid for exclusive writes at `(i * strides.0, j * strides.1)`
/// for every `i < d.m`, `j < d.n`.
#[inline(never)] // One copy of the loops is enough for both ways to call it.
unsafe fn direct<T: Real>(
    d: Dims,
    lhs: Mat<'_, T>,
    rhs: Mat<'_, T>,
    write: Write,
    out: *mut T,
    strides: (usize, usize),
) {
    #[cfg(target_arch = "x86_64")]
    if !FUSED && is_x86_feature_detected!("fma") && is_x86_feature_detected!("avx2") {
        /// # Safety
        ///
        /// That of `direct`, on a CPU with both features.
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fused<T: Real>(
            d: Dims,
            lhs: Mat<'_, T>,
            rhs: Mat<'_, T>,
            write: Write,
            out: *mut T,
            strides: (usize, usize),
        ) {
            // SAFETY: the same contract.
            unsafe { direct_by::<T, true>(d, lhs, rhs, write, out, strides) }
        }
        // SAFETY: the features were detected, and the rest is the caller's contract.
        return unsafe { fused(d, lhs, rhs, write, out, strides) };
    }
    // SAFETY: the same contract.
    unsafe { direct_by::<T, FUSED>(d, lhs, rhs, write, out, strides) }
}

/// [`direct`], with fused multiply-adds or without.
///
/// # Safety
///
/// That of [`direct`], and the CPU must have the instruction for `FUSED`.
#[inline(always)]
unsafe fn direct_by<T: Real, const FUSED: bool>(
    d: Dims,
    lhs: Mat<'_, T>,
    rhs: Mat<'_, T>,
    write: Write,
    out: *mut T,
    strides: (usize, usize),
) {
    let mut lhs_row = vec![T::ZERO; d.k];
    let mut out_row = vec![T::ZERO; d.n];
    for i in 0..d.m {
        for (p, slot) in lhs_row.iter_mut().enumerate() {
            *slot = lhs.data[i * lhs.rs + p * lhs.cs];
        }
        // SAFETY: the caller vouches for the instruction.
        unsafe {
            if rhs.cs == 1 {
                row_by_rows::<T, FUSED>(&lhs_row, rhs, &mut out_row);
            } else {
                row_by_dots::<T, FUSED>(&lhs_row, rhs, &mut out_row);
            }
        }
        for (j, &value) in out_row.iter().enumerate() {
            // SAFETY: `i < d.m` and `j < d.n`.
            unsafe {
                let slot = out.add(i * strides.0 + j * strides.1);
                *slot = match write {
                    Write::Replace => value,
                    Write::Accumulate => (*slot).add(value),
                };
            }
        }
    }
}

/// `out = x @ rhs` for a row-major `rhs`: add up scaled rows, [`ROWS`] per pass.
///
/// # Safety
///
/// The CPU must have the instruction for `FUSED`.
#[inline(always)]
unsafe fn row_by_rows<T: Real, const FUSED: bool>(x: &[T], rhs: Mat<'_, T>, out: &mut [T]) {
    out.fill(T::ZERO);
    for (block, out) in out.chunks_mut(COLS).enumerate() {
        let width = out.len();
        let row = |p: usize| &rhs.data[p * rhs.rs + block * COLS..][..width];
        let mut p = 0;
        while p + ROWS <= x.len() {
            let [a0, a1, a2, a3] = [x[p], x[p + 1], x[p + 2], x[p + 3]];
            let (r0, r1, r2, r3) = (row(p), row(p + 1), row(p + 2), row(p + 3));
            for j in 0..width {
                // SAFETY: the caller vouches for the instruction.
                out[j] = unsafe {
                    out[j]
                        .mul_add::<FUSED>(a0, r0[j])
                        .mul_add::<FUSED>(a1, r1[j])
                        .mul_add::<FUSED>(a2, r2[j])
                        .mul_add::<FUSED>(a3, r3[j])
                };
            }
            p += ROWS;
        }
        for (p, &a) in x.iter().enumerate().skip(p) {
            for (slot, &b) in out.iter_mut().zip(row(p)) {
                // SAFETY: the caller vouches for the instruction.
                *slot = unsafe { slot.mul_add::<FUSED>(a, b) };
            }
        }
    }
}

/// `out = x @ rhs` for a `rhs` with contiguous columns: one dot product each.
///
/// # Safety
///
/// The CPU must have the instruction for `FUSED`.
#[inline(always)]
unsafe fn row_by_dots<T: Real, const FUSED: bool>(x: &[T], rhs: Mat<'_, T>, out: &mut [T]) {
    for (j, slot) in out.iter_mut().enumerate() {
        // SAFETY: the caller vouches for the instruction.
        *slot = unsafe { dot::<T, FUSED>(x, &rhs.data[j * rhs.cs..][..x.len()]) };
    }
}

/// # Safety
///
/// The CPU must have the instruction for `FUSED`.
#[inline(always)]
unsafe fn dot<T: Real, const FUSED: bool>(x: &[T], y: &[T]) -> T {
    let (xs, x) = x.as_chunks::<LANES>();
    let (ys, y) = y.as_chunks::<LANES>();
    let mut wide = [T::ZERO; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for lane in 0..LANES {
            // SAFETY: the caller vouches for the instruction.
            wide[lane] = unsafe { wide[lane].mul_add::<FUSED>(x[lane], y[lane]) };
        }
    }
    // Narrow to eight sums before finishing: a plain fold over all the lanes
    // would be one long dependent chain, and so would a scalar tail.
    let mut sums = [T::ZERO; 8];
    for group in wide.as_chunks::<8>().0 {
        for lane in 0..8 {
            sums[lane] = sums[lane].add(group[lane]);
        }
    }
    let (xs, x) = x.as_chunks::<8>();
    let (ys, y) = y.as_chunks::<8>();
    for (x, y) in xs.iter().zip(ys) {
        for lane in 0..8 {
            // SAFETY: the caller vouches for the instruction.
            sums[lane] = unsafe { sums[lane].mul_add::<FUSED>(x[lane], y[lane]) };
        }
    }
    let sum = sums.into_iter().fold(T::ZERO, T::add);
    x.iter().zip(y).fold(sum, |sum, (&a, &b)| {
        // SAFETY: the caller vouches for the instruction.
        unsafe { sum.mul_add::<FUSED>(a, b) }
    })
}

#[cfg(test)]
mod tests;
