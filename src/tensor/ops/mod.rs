//! Op families (shape, elementwise, reductions, matmul, indexing, conv,
//! losses), one file per family.
//!
//! The operand preconditions every family shares live here, once: there is no
//! implicit device transfer and no implicit dtype promotion, so mixing either
//! is a structured [`Error`](crate::Error) naming the public method. Each
//! family calls these rather than re-deriving them, so the wording of "wrong
//! device" is written in exactly one place.
//!
//! # Reduced precision
//!
//! So does the rule for `F16` and `BF16`: an operation computes in the
//! accumulation dtype (`F32` for them) and rounds its result to its own dtype
//! once. A step in between that is rounded, or that leaves the narrow range,
//! must not cost a result that is representable. A single kernel does that by
//! itself. What takes more than one goes through [`widened`], forward and
//! backward alike, or through [`widened_rows`] where it can be cut into pieces,
//! so that the wide values in between take next to no memory. A backward rule
//! gets the output it is stated in from
//! [`Saved::wide_output`](crate::autograd::Saved::wide_output). All of it is
//! recorded like any other op, and none of it does anything for `F32` or `F64`.

use crate::device::Device;
use crate::dtype::{DType, Element};
use crate::error::{Error, Result};
use crate::tensor::Tensor;

pub(crate) mod conv;
pub(crate) mod elementwise;
pub(crate) mod index;
pub(crate) mod loss;
pub(crate) mod matmul;
pub(crate) mod reduce;
pub(crate) mod shape;
pub(crate) mod sugar;

/// `f` of `x` in the accumulation dtype, narrowed back to the dtype of `x`. In a
/// backward rule `x` is the cotangent, whose dtype all gradients of an op with
/// operands of one dtype have.
pub(crate) fn widened(x: &Tensor, f: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let dtype = x.dtype();
    let wide = dtype.accumulation_dtype();
    if wide == dtype {
        return f(x);
    }
    f(&x.to_dtype(wide)?)?.to_dtype(dtype)
}

/// [`widened`] for an `f` of several operands of one shape that treats every row
/// of `width` elements along the last axis by itself; an elementwise one has a
/// width of 1. It gets the operands as they are or as a matrix of some of their
/// rows: see [`in_runs`].
pub(crate) fn widened_rows<const N: usize>(
    width: usize,
    operands: [&Tensor; N],
    f: impl Fn([Tensor; N]) -> Result<Tensor>,
) -> Result<Tensor> {
    let like = operands[0];
    let owned = operands.map(Tensor::clone);
    let (dtype, wide) = (like.dtype(), like.dtype().accumulation_dtype());
    if wide == dtype {
        return f(owned);
    }
    let narrowed = |operands| f(each(operands, |x| x.to_dtype(wide))?)?.to_dtype(dtype);
    let rows = like.num_elements() / width.max(1);
    // A pass that creates a graph has to record `f` in one piece.
    let traced = operands.iter().any(|operand| operand.node().is_some());
    if traced || rows_at_once(like, rows, width) >= rows {
        return narrowed(owned);
    }
    let matrices = each(owned, |x| x.reshape([rows, width]))?;
    let run = |start, len| narrowed(each(matrices.clone(), |x| x.narrow(0, start, len))?);
    in_runs(&matrices[0], width, run)?.reshape(like.dims())
}

/// `f` of each of `tensors`.
fn each<const N: usize>(
    mut tensors: [Tensor; N],
    f: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<[Tensor; N]> {
    for tensor in &mut tensors {
        *tensor = f(tensor)?;
    }
    Ok(tensors)
}

/// How many of the `rows` of `x` to compute at once: on the CPU a 64th of them,
/// so that a dozen wide copies are small beside a narrow copy of all, but at
/// least 512 elements, below which the calls cost more than the arithmetic. A
/// smaller tensor is computed in one piece, and its wide copies can then take
/// more memory than `F32` would have. An accelerator would pay for every piece.
///
/// With the `rayon` feature, a tensor large enough to be computed in parallel at
/// all is cut into runs large enough for that too: a task of the smallest size
/// for every thread of the pool, 64Ki elements each. The wide copies then hold
/// at most a dozen times that, some 36 MiB on twelve threads, and only for
/// tensors of more elements than the run.
fn rows_at_once(x: &Tensor, rows: usize, width: usize) -> usize {
    if x.device() != Device::Cpu {
        return rows;
    }
    // One row at a time in the tests of this crate, whose tensors are small.
    let elements: usize = if cfg!(test) { 1 } else { 512 };
    let elements = elements.max(parallel_run(x.num_elements()));
    let busy = elements.div_ceil(width.max(1));
    rows.div_ceil(64).max(busy).min(rows)
}

/// The fewest elements a run of `total` needs to keep a parallel kernel parallel,
/// or zero where it would not be parallel anyway. The figures are those of
/// `backend::parallel` for its cheapest kernels: a task is at least `2^18` units
/// of work, an element costs 4, and a job of two tasks goes parallel.
fn parallel_run(total: usize) -> usize {
    #[cfg(feature = "rayon")]
    const TASK: usize = 1 << 16;
    #[cfg(feature = "rayon")]
    {
        let threads = rayon::current_num_threads();
        if threads > 1 && total >= 2 * TASK {
            return threads * TASK;
        }
    }
    let _ = total;
    0
}

/// The rows that `f` computes for those of `x`, which are `width` elements each,
/// given the first row and how many to compute. It is called for a few rows at a
/// time, which keeps its intermediate values small, or once for all of them on an
/// accelerator and for a traced `x`.
pub(crate) fn in_runs(
    x: &Tensor,
    width: usize,
    f: impl Fn(usize, usize) -> Result<Tensor>,
) -> Result<Tensor> {
    fn joined<E: Element>(
        rows: usize,
        first: &Tensor,
        rest: impl Iterator<Item = Result<Tensor>>,
    ) -> Result<Tensor> {
        let mut dims = first.dims().to_vec();
        dims[0] = rows;
        let mut values: Vec<E> = Vec::with_capacity(dims.iter().product());
        values.extend(first.to_vec::<E>()?);
        for run in rest {
            values.extend(run?.to_vec::<E>()?);
        }
        Tensor::from_vec(values, dims, &Device::Cpu)
    }
    let rows = x.dims()[0];
    let step = rows_at_once(x, rows, width);
    if step >= rows || x.node().is_some() {
        return f(0, rows);
    }
    let first = f(0, step)?;
    let starts = (step..rows).step_by(step);
    let rest = starts.map(|start| f(start, step.min(rows - start)));
    match first.dtype() {
        DType::F16 => joined::<half::f16>(rows, &first, rest),
        DType::BF16 => joined::<half::bf16>(rows, &first, rest),
        DType::F32 => joined::<f32>(rows, &first, rest),
        dtype => unreachable!("{dtype} is neither reduced nor what a reduced dtype widens to"),
    }
}

/// The gradient that `f`, a single kernel call, makes of the cotangent `g` and the
/// saved operand `other`, summed back to the shape `broadcast_from` if the
/// operand it is for was broadcast. Only the sum needs terms that are not
/// rounded yet, so only it is worth widening for.
pub(crate) fn gradient_from(
    g: &Tensor,
    other: &Tensor,
    broadcast_from: Option<&[usize]>,
    f: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    match broadcast_from {
        None => f(g, other),
        Some(dims) => widened_sum(dims, [g, other], |[g, other]| f(&g, &other)),
    }
}

/// [`widened`] for the sum of the terms `f` makes of the operands back to the
/// shape `dims`. The first operand has the shape of the terms along all but the
/// last two axes, and `f` treats its slices along the first axis by themselves,
/// so that here too the CPU holds only a few of the terms at a time.
pub(crate) fn widened_sum<const N: usize>(
    dims: &[usize],
    operands: [&Tensor; N],
    f: impl Fn([Tensor; N]) -> Result<Tensor>,
) -> Result<Tensor> {
    let like = operands[0];
    let owned = operands.map(Tensor::clone);
    let (dtype, wide) = (like.dtype(), like.dtype().accumulation_dtype());
    if wide == dtype {
        return f(owned)?.sum_to(dims);
    }
    let sum = |operands, dims: &[usize]| f(each(operands, |x| x.to_dtype(wide))?)?.sum_to(dims);
    let rows = like.dims().first().copied().unwrap_or(1);
    let step = rows_at_once(like, rows, like.num_elements() / rows.max(1));
    let traced = operands.iter().any(|operand| operand.node().is_some());
    if traced || step >= rows {
        return sum(owned, dims)?.to_dtype(dtype);
    }
    let run = |start, len| {
        each(owned.clone(), |x| {
            // An operand without the axis, or with a size of 1, is broadcast.
            let has_rows = x.rank() == like.rank() && x.dims()[0] == rows;
            if has_rows {
                x.narrow(0, start, len)
            } else {
                Ok(x.clone())
            }
        })
    };
    if dims.len() == like.rank() && dims[0] == rows {
        return in_runs(like, like.num_elements() / rows, |start, len| {
            let dims = [&[len], &dims[1..]].concat();
            sum(run(start, len)?, &dims)?.to_dtype(dtype)
        });
    }
    let mut total = Tensor::zeros(dims, DType::F64, &like.device())?;
    for start in (0..rows).step_by(step) {
        let part = sum(run(start, step.min(rows - start))?, dims)?;
        total = total.add(&part.to_dtype(DType::F64)?)?;
    }
    total.to_dtype(dtype)
}

/// Both operands must live on the same device; there are no implicit
/// transfers. `expected` is `lhs`'s device — the op adopts the first operand's
/// placement and reports the second one as the offender.
pub(crate) fn same_device(op: &'static str, lhs: &Tensor, rhs: &Tensor) -> Result<()> {
    if lhs.device() != rhs.device() {
        return Err(Error::DeviceMismatch {
            op,
            expected: lhs.device(),
            got: rhs.device(),
        });
    }
    Ok(())
}

/// Both operands must share a dtype; there is no implicit promotion.
pub(crate) fn same_dtype(op: &'static str, lhs: &Tensor, rhs: &Tensor) -> Result<()> {
    if lhs.dtype() != rhs.dtype() {
        return Err(Error::DTypeMismatch {
            op,
            expected: lhs.dtype(),
            got: rhs.dtype(),
        });
    }
    Ok(())
}

/// Both operands must have the same rank (`cat`/`stack` operand lists).
pub(crate) fn same_rank(op: &'static str, lhs: &Tensor, rhs: &Tensor) -> Result<()> {
    if lhs.rank() != rhs.rank() {
        return Err(Error::RankMismatch {
            op,
            expected: lhs.rank(),
            got: rhs.rank(),
        });
    }
    Ok(())
}

/// The operand must have exactly `expected` dtype — a
/// [`Bool`](DType::Bool) mask/condition, or the
/// [`I64`](DType::I64) of an index or class-label tensor.
pub(crate) fn require_dtype(op: &'static str, t: &Tensor, expected: DType) -> Result<()> {
    if t.dtype() != expected {
        return Err(Error::DTypeMismatch {
            op,
            expected,
            got: t.dtype(),
        });
    }
    Ok(())
}

/// Reject NaN as the value to fill an integer tensor with. An infinity is
/// accepted, unlike in arithmetic: filling with the nearest limit is what a
/// caller masking out a maximum or a minimum wants.
pub(crate) fn require_fillable(op: &'static str, dtype: DType, value: f64) -> Result<()> {
    if dtype == DType::I64 && value.is_nan() {
        return Err(Error::InvalidArg {
            op,
            msg: "NaN has no i64 value to fill with".to_string(),
        });
    }
    Ok(())
}
