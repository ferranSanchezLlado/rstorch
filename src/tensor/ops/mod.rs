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
//! backward alike, and a backward rule reads its operands with
//! [`Saved::wide`](crate::autograd::Saved::wide) and its output with
//! [`Saved::wide_output`](crate::autograd::Saved::wide_output). All of it is
//! recorded like any other op, and none of it does anything for `F32` or `F64`.

use crate::dtype::DType;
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

/// The gradient that `f`, a single kernel call, makes of the cotangent `g` and the
/// saved operand `other`, summed back to the shape `broadcast_from` if the
/// operand it is for was broadcast. Only the sum needs terms that are not
/// rounded yet, so only it is worth widening for.
pub(crate) fn gradient_from(
    g: &Tensor,
    other: &Tensor,
    broadcast_from: Option<&[usize]>,
    f: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    match broadcast_from {
        None => f(g, other),
        Some(dims) => widened(g, |g| f(g, &other.to_dtype(g.dtype())?)?.sum_to(dims)),
    }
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
