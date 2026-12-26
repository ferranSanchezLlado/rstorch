//! Matmul CPU kernel. Semantics on [`BackendOps`](crate::backend::BackendOps).
//!
//! Both operands are rank ≥ 2. The trailing two axes are the matrix axes
//! (`[..., m, k]` × `[..., k, n]` → `[..., m, n]`); the leading axes are
//! batch dims that broadcast against each other under NumPy/PyTorch rules
//! (right-aligned; a size-1 batch axis repeats). Every kernel is stride-aware,
//! so transposed / narrowed / broadcast operand views are handled directly with
//! no pre-materialization.
//!
//! F32 and F64 go through [`gemm`](super::gemm), whose module docs state what
//! is and is not reproducible about the result. The other dtypes run
//! [`matmul_generic`], which accumulates each inner product in the wide
//! [`Acc`](crate::dtype::Element::Acc) type, in ascending `k`, and casts back to
//! the element type exactly once per output element.

use super::cpu_storage;
use crate::backend::View;
use crate::backend::cpu::acc::NumAcc;
use crate::backend::cpu::dispatch::{CpuElement, dispatch_numeric};
use crate::backend::cpu::gemm::{Dims, Mat, Out, Real, Threads, Write, dispatch_real, gemm};
use crate::dtype::Element;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::storage::Storage;

/// The resolved matmul geometry: batch shape (already broadcast), matrix
/// dims, and per-operand leading-batch strides padded to the batch rank.
struct Plan {
    /// Broadcast batch dims (may be empty for the pure 2-D case).
    batch: Vec<usize>,
    m: usize,
    k: usize,
    n: usize,
    /// lhs strides for the batch axes (0 where broadcast), length == batch rank.
    lhs_batch_strides: Vec<usize>,
    /// rhs strides for the batch axes (0 where broadcast), length == batch rank.
    rhs_batch_strides: Vec<usize>,
    lhs_offset: usize,
    rhs_offset: usize,
    // Trailing-axis strides.
    lhs_m_stride: usize,
    lhs_k_stride: usize,
    rhs_k_stride: usize,
    rhs_n_stride: usize,
}

/// Broadcast two batch-shape prefixes right-aligned, returning the output
/// batch dims and, for each operand, the stride to advance along each output
/// batch axis (0 where that axis is broadcast or padded).
fn plan(lhs: &Layout, rhs: &Layout) -> Result<Plan> {
    let lr = lhs.rank();
    let rr = rhs.rank();
    if lr < 2 || rr < 2 {
        return Err(Error::InvalidArg {
            op: "matmul",
            msg: format!("operands must be rank >= 2, got ranks {lr} and {rr}"),
        });
    }
    let ld = lhs.dims();
    let rd = rhs.dims();
    let ls = lhs.strides();
    let rs = rhs.strides();

    let m = ld[lr - 2];
    let k = ld[lr - 1];
    let rk = rd[rr - 2];
    let n = rd[rr - 1];
    if k != rk {
        // The op layer normally raises this; the kernel double-checks so a
        // mis-wired call is a loud error, not silent garbage.
        return Err(Error::ShapeMismatch {
            op: "matmul",
            lhs: lhs.shape().clone(),
            rhs: rhs.shape().clone(),
        });
    }

    let lb = &ld[..lr - 2];
    let rb = &rd[..rr - 2];
    let batch_rank = lb.len().max(rb.len());
    let mut batch = vec![0usize; batch_rank];
    let mut lhs_batch_strides = vec![0usize; batch_rank];
    let mut rhs_batch_strides = vec![0usize; batch_rank];
    for i in 0..batch_rank {
        // Right-aligned index into each operand's batch dims.
        let li = (i + lb.len()).checked_sub(batch_rank);
        let ri = (i + rb.len()).checked_sub(batch_rank);
        let ldim = li.map_or(1, |j| lb[j]);
        let rdim = ri.map_or(1, |j| rb[j]);
        let out = if ldim == rdim {
            ldim
        } else if ldim == 1 {
            rdim
        } else if rdim == 1 {
            ldim
        } else {
            return Err(Error::ShapeMismatch {
                op: "matmul",
                lhs: lhs.shape().clone(),
                rhs: rhs.shape().clone(),
            });
        };
        batch[i] = out;
        // A broadcast (size-1 or padded) batch axis contributes stride 0.
        lhs_batch_strides[i] = match li {
            Some(j) if lb[j] != 1 => ls[j],
            _ => 0,
        };
        rhs_batch_strides[i] = match ri {
            Some(j) if rb[j] != 1 => rs[j],
            _ => 0,
        };
    }

    Ok(Plan {
        batch,
        m,
        k,
        n,
        lhs_batch_strides,
        rhs_batch_strides,
        lhs_offset: lhs.offset(),
        rhs_offset: rhs.offset(),
        lhs_m_stride: ls[lr - 2],
        lhs_k_stride: ls[lr - 1],
        rhs_k_stride: rs[rr - 2],
        rhs_n_stride: rs[rr - 1],
    })
}

/// Number of output columns accumulated together on the strided-RHS path.
/// Each output still consumes its `k` terms in ascending order; this only
/// exposes independent multiply-add chains.
const COL_BLOCK: usize = 8;

/// Split the output across threads by whole rows and hand each contiguous run
/// to `fill`.
///
/// `fill(rows, batch, first)` receives a slice holding `rows.len() / n` complete
/// output rows, the batch index they belong to, and the logical row `first` at
/// which they start; a run never straddles a batch boundary. Work is costed at
/// `k` per output element — the length of the inner product — which is what
/// keeps a small matmul off the thread pool entirely.
fn for_each_row_run<E, F>(out: &mut [E], plan: &Plan, fill: F)
where
    E: Send,
    F: Fn(&mut [E], usize, usize) + Send + Sync,
{
    let (m, n) = (plan.m, plan.n);
    crate::backend::parallel::for_each_window_mut(out, n, plan.k, |base, window| {
        // `base` and every window length are multiples of `n`, the window unit,
        // so no window can split a row.
        let mut row = base / n;
        let mut pos = 0;
        while pos < window.len() {
            let batch = row / m;
            let first = row % m;
            // Stop at the batch boundary: `fill` resolves one pair of operand
            // bases, which are only valid within a single batch.
            let take = (m - first).min((window.len() - pos) / n);
            fill(&mut window[pos..pos + take * n], batch, first);
            pos += take * n;
            row += take;
        }
    });
}

/// The f32/f64 path: every batch item is one product of strided matrices.
///
/// `Linear` on a batch of sequences multiplies them all by one weight. That is
/// a single product with the batch folded into its rows, and running it as one
/// packs the weight once instead of once per item.
fn matmul_real<T: Real>(lhs: &[T], rhs: &[T], plan: &Plan) -> Vec<T> {
    let mut d = Dims {
        m: plan.m,
        k: plan.k,
        n: plan.n,
    };
    let mut count: usize = plan.batch.iter().product();
    let mut lhs_m_stride = plan.lhs_m_stride;
    if let Some(stride) = shared_rhs_row_stride(plan) {
        d.m *= count;
        count = 1;
        lhs_m_stride = stride;
    }
    let mut out = vec![T::ZERO; count * d.m * d.n];
    let operands = |batch| {
        let (lhs_base, rhs_base) = batch_bases(plan, batch);
        (
            Mat::new(&lhs[lhs_base..], lhs_m_stride, plan.lhs_k_stride),
            Mat::new(&rhs[rhs_base..], plan.rhs_k_stride, plan.rhs_n_stride),
        )
    };
    let target = Out {
        data: &mut out,
        rs: d.n,
        count,
    };
    gemm(d, operands, Write::Replace, Threads::Pool, target);
    out
}

/// If all batch items multiply the same rhs and their lhs rows are evenly
/// spaced across the whole batch, that spacing.
fn shared_rhs_row_stride(plan: &Plan) -> Option<usize> {
    let mut rows = (plan.m, plan.lhs_m_stride);
    for (axis, &len) in plan.batch.iter().enumerate().rev() {
        // An axis of length one contributes no rows, whatever its stride.
        if len == 1 {
            continue;
        }
        let stride = plan.lhs_batch_strides[axis];
        if rows.0 == 1 {
            rows = (1, stride);
        }
        if plan.rhs_batch_strides[axis] != 0 || stride != rows.0 * rows.1 {
            return None;
        }
        rows.0 *= len;
    }
    Some(rows.1)
}

/// Generic batched matmul accumulating each inner product in `E::Acc` and
/// casting once at output. `lhs`/`rhs` are the whole backing buffers.
///
/// The loop order follows the `rhs` strides, so the innermost step never jumps
/// a whole `rhs` row: output rows accumulate against consecutive `rhs` rows
/// when those are contiguous, and otherwise [`COL_BLOCK`] dot products advance
/// together. Both add an element's `k` terms in ascending order, so both give
/// the same bits.
fn matmul_generic<E>(lhs: &[E], rhs: &[E], plan: &Plan) -> Vec<E>
where
    E: Element,
    E::Acc: NumAcc,
{
    let (m, k, n) = (plan.m, plan.k, plan.n);
    // A rank-2 operand pair has no batch axes, so the product is 1 and the
    // single "batch" is the matrix itself.
    let batch_count: usize = plan.batch.iter().product();
    // An empty output has nothing to accumulate. Returning here keeps the
    // row-slice below from having to reason about a zero-length `rhs` range
    // whose base may sit past the end of a zero-sized buffer, and keeps
    // `batch_bases` off a zero-extent batch axis (which it would divide by).
    // `k == 0` deliberately does *not* return early: that still produces `ZERO`
    // for every output element, as it always has.
    if batch_count == 0 || m == 0 || n == 0 {
        return Vec::new();
    }
    let zero = E::from_acc(<E::Acc as NumAcc>::ZERO);
    let mut out = vec![zero; batch_count * m * n];
    for_each_row_run(&mut out, plan, |rows, batch, first| {
        let (lhs_base, rhs_base) = batch_bases(plan, batch);
        let count = rows.len() / n;
        if plan.rhs_n_stride == 1 {
            // One wide accumulator slot per output column, allocated once per
            // task and refilled per output row so the hot loops never allocate.
            let mut acc_row = vec![<E::Acc as NumAcc>::ZERO; n];
            for i in 0..count {
                let lhs_row = lhs_base + (first + i) * plan.lhs_m_stride;
                acc_row.fill(<E::Acc as NumAcc>::ZERO);
                for p in 0..k {
                    let a = lhs[lhs_row + p * plan.lhs_k_stride].to_acc();
                    // In bounds for any valid view: with an `n` stride of 1 the
                    // last element of this row is the view's own maximal index
                    // `offset + p*k_stride + (n-1)*1`. Slicing once per `p`
                    // hoists the bounds check out of the `j` loop, which is
                    // what lets it vectorize.
                    let rhs_row = &rhs[rhs_base + p * plan.rhs_k_stride..][..n];
                    for (slot, value) in acc_row.iter_mut().zip(rhs_row) {
                        *slot = slot.mul_add(a, value.to_acc());
                    }
                }
                let out_row = &mut rows[i * n..(i + 1) * n];
                for (slot, &acc) in out_row.iter_mut().zip(acc_row.iter()) {
                    *slot = E::from_acc(acc);
                }
            }
        } else {
            for i in 0..count {
                let lhs_row = lhs_base + (first + i) * plan.lhs_m_stride;
                let out_row = &mut rows[i * n..(i + 1) * n];
                let mut j = 0;
                while j + COL_BLOCK <= n {
                    let mut accs = [<E::Acc as NumAcc>::ZERO; COL_BLOCK];
                    let col_base = rhs_base + j * plan.rhs_n_stride;
                    for p in 0..k {
                        let a = lhs[lhs_row + p * plan.lhs_k_stride].to_acc();
                        let row = col_base + p * plan.rhs_k_stride;
                        for (u, acc) in accs.iter_mut().enumerate() {
                            *acc = acc.mul_add(a, rhs[row + u * plan.rhs_n_stride].to_acc());
                        }
                    }
                    for (slot, acc) in out_row[j..j + COL_BLOCK].iter_mut().zip(accs) {
                        *slot = E::from_acc(acc);
                    }
                    j += COL_BLOCK;
                }
                // Tail columns, and every column when `n < COL_BLOCK`.
                while j < n {
                    let rhs_col = rhs_base + j * plan.rhs_n_stride;
                    let mut acc = <E::Acc as NumAcc>::ZERO;
                    for p in 0..k {
                        let a = lhs[lhs_row + p * plan.lhs_k_stride].to_acc();
                        let bx = rhs[rhs_col + p * plan.rhs_k_stride].to_acc();
                        acc = acc.mul_add(a, bx);
                    }
                    out_row[j] = E::from_acc(acc);
                    j += 1;
                }
            }
        }
    });
    out
}

/// Decode a linear batch index into per-axis coords (row-major over the
/// broadcast batch dims) and return the two operand base offsets it selects.
/// Only called with `b` below the batch count, so every extent is non-zero and
/// the modulo is well defined.
fn batch_bases(plan: &Plan, b: usize) -> (usize, usize) {
    let mut lhs_base = plan.lhs_offset;
    let mut rhs_base = plan.rhs_offset;
    let mut rem = b;
    for ax in (0..plan.batch.len()).rev() {
        let size = plan.batch[ax];
        let coord = rem % size;
        rem /= size;
        lhs_base += coord * plan.lhs_batch_strides[ax];
        rhs_base += coord * plan.rhs_batch_strides[ax];
    }
    (lhs_base, rhs_base)
}

/// See [`BackendOps::matmul`](crate::backend::BackendOps::matmul).
pub(crate) fn matmul(lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
    if lhs.dtype() != rhs.dtype() {
        return Err(Error::DTypeMismatch {
            op: "matmul",
            expected: lhs.dtype(),
            got: rhs.dtype(),
        });
    }
    let plan = plan(lhs.layout(), rhs.layout())?;
    let lhs_cpu = cpu_storage(lhs);
    let rhs_cpu = cpu_storage(rhs);
    if let Some(out) = dispatch_real!(lhs.dtype(), E => {
        E::storage(matmul_real(E::slice(lhs_cpu), E::slice(rhs_cpu), &plan))
    }) {
        return Ok(out);
    }
    dispatch_numeric!(lhs.dtype(), "matmul", lhs.device(), E => {
        Ok(E::storage(matmul_generic(E::slice(lhs_cpu), E::slice(rhs_cpu), &plan)))
    })
}

#[cfg(test)]
mod tests;
