//! Element-wise ops: arithmetic (`add`/`sub`/`mul`/`div`/`pow` and their
//! scalar spellings), `maximum`/`minimum`/`clamp`, the unary math family
//! (activations, `exp`/`ln`/`sqrt`, `expm1`/`log1p`, `sin`/`cos`, and the
//! rounding/sign/reciprocal/`erf` set), comparisons to [`Bool`](crate::DType::Bool), `masked_fill` and
//! `where_cond`.
//!
//! Every op here follows the same three-step shape:
//!
//! 1. **Validate** device and dtype in the op layer — there is no implicit
//!    promotion and no silent device hop, so mixing either is a structured
//!    [`Error`](crate::Error) naming the public method.
//! 2. **Broadcast in the layout**, never in a kernel: the operands are
//!    right-aligned with `Shape::broadcast_with` and re-viewed at the common
//!    shape with `Layout::broadcast_to` (stride-0 axes), so the backend always
//!    receives pre-broadcast, shape-identical views.
//! 3. **Dispatch once** through `backend::dispatch::backend` and wrap the
//!    result with the `autograd::record` seam.
//!
//! # Backward conventions
//!
//! - Broadcasting is undone in the backward pass by `Tensor::sum_to`, which
//!   is exactly the transpose of `Layout::broadcast_to`.
//! - A contribution whose input is untraced is skipped, and an operand only
//!   that contribution reads is not captured
//!   (`BackwardCtx::needs`/`BackwardCtx::grad`).
//! - Formulas over an operand or the output capture it as a `Saved`, which
//!   holds the value in **detached** form. For an output that is the handle
//!   that exists before `record` assembles the traced one; capturing the
//!   traced output would create an `Arc` cycle through the closure.
//! - A formula of several steps runs [`widened`], which is what makes it right
//!   for `F16` and `BF16` (see the [parent module](super)).
//! - An operand that is only compared (`relu`, `abs`, `clamp`, `maximum`) has
//!   no influence on the derivative of the gradient, and is captured as a plain
//!   detached tensor.
//! - Comparisons produce [`Bool`](crate::DType::Bool) and are therefore not
//!   differentiable: they do not go through the record seam at all. For the
//!   same reason the [`Bool`](crate::DType::Bool) operand of `masked_fill`
//!   and `where_cond` is not listed as a graph input.

use super::{
    gradient_from, require_dtype, require_fillable, same_device, same_dtype, widened, widened_rows,
    widened_sum,
};
use crate::autograd::{self, BackwardCtx, Saved};
use crate::backend::{BinaryOp, CmpOp, UnaryOp, View, dispatch};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::tensor::Tensor;

/// `1/√(2π)` — the normalization of the standard normal pdf `φ`, which is the
/// second term of the exact-GELU derivative.
const INV_SQRT_2PI: f64 = 0.5 * std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;

/// The coefficient of `x³` in the `tanh` approximation of GELU.
const GELU_TANH_CUBIC: f64 = 0.044715;
/// `2·√(2/π)`, the scale inside it once `tanh` is written as a sigmoid.
const GELU_TANH_SCALE: f64 = 4.0 * INV_SQRT_2PI;

// ---------------------------------------------------------------------------
// Shared plumbing
// ---------------------------------------------------------------------------

/// The untraced forward of a broadcasting binary op.
fn binary_forward(op: &'static str, kind: BinaryOp, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    same_device(op, lhs, rhs)?;
    same_dtype(op, lhs, rhs)?;
    let out_shape = lhs.shape().broadcast_with(rhs.shape(), op)?;
    let ll = lhs.layout().broadcast_to(&out_shape)?;
    let rl = rhs.layout().broadcast_to(&out_shape)?;
    let storage = if crate::lazy::enabled() {
        crate::lazy::binary(
            op,
            kind,
            lhs.storage(),
            &ll,
            rhs.storage(),
            &rl,
            lhs.dtype(),
            lhs.device(),
        )?
    } else {
        dispatch::backend(lhs.device()).binary(
            kind,
            View::ready(lhs.storage(), &ll)?,
            View::ready(rhs.storage(), &rl)?,
        )?
    };
    Ok(Tensor::from_parts(storage, Layout::contiguous(out_shape)?))
}

/// Reject an arithmetic scalar that means nothing to an integer `dtype`: NaN,
/// an infinity, or a magnitude past its range. Narrowing would turn those into
/// `0` or the nearest limit and carry on. A fraction is fine, and is truncated.
fn require_narrowable(op: &'static str, dtype: DType, scalar: f64) -> Result<()> {
    // `i64::MAX as f64` rounds up to 2^63, hence the half-open range.
    let range = i64::MIN as f64..i64::MAX as f64;
    if dtype == DType::I64 && !range.contains(&scalar) {
        return Err(Error::InvalidArg {
            op,
            msg: format!("scalar {scalar} is outside the range of i64"),
        });
    }
    Ok(())
}

/// The untraced forward of a scalar binary op (`x <op> scalar`). The scalar
/// broadcasts trivially, so the output keeps `x`'s shape.
///
/// Kernels name their errors after the op *family* — every `BinaryOp::Add`
/// call reports `"add"`, whichever spelling reached it — so the scalar entry
/// points rewrite the name with `Error::with_op`. Everywhere else the two
/// already coincide.
fn binary_scalar_forward(
    op: &'static str,
    kind: BinaryOp,
    x: &Tensor,
    scalar: f64,
) -> Result<Tensor> {
    // `clamp` chooses its own bounds, and wants the saturation.
    if !matches!(kind, BinaryOp::Maximum | BinaryOp::Minimum) {
        require_narrowable(op, x.dtype(), scalar)?;
    }
    let storage = if crate::lazy::enabled() {
        crate::lazy::scalar(
            op,
            kind,
            x.storage(),
            x.layout(),
            scalar,
            x.dtype(),
            x.device(),
        )?
    } else {
        dispatch::backend(x.device())
            .binary_scalar(kind, x.ready_view()?, scalar)
            .map_err(|e| e.with_op(op))?
    };
    Ok(Tensor::from_parts(
        storage,
        Layout::contiguous(x.shape().clone())?,
    ))
}

fn unary_name(kind: UnaryOp) -> &'static str {
    match kind {
        UnaryOp::Relu => "relu",
        UnaryOp::Gelu => "gelu",
        UnaryOp::Exp => "exp",
        UnaryOp::Ln => "ln",
        UnaryOp::Sqrt => "sqrt",
        UnaryOp::Tanh => "tanh",
        UnaryOp::Sigmoid => "sigmoid",
        UnaryOp::Neg => "neg",
        UnaryOp::Abs => "abs",
        UnaryOp::Sign => "sign",
        UnaryOp::Recip => "recip",
        UnaryOp::Floor => "floor",
        UnaryOp::Ceil => "ceil",
        UnaryOp::Round => "round",
        UnaryOp::Erf => "erf",
        UnaryOp::Softplus => "softplus",
        UnaryOp::Expm1 => "expm1",
        UnaryOp::Log1p => "log1p",
        UnaryOp::Sin => "sin",
        UnaryOp::Cos => "cos",
    }
}

/// The untraced forward of a unary op.
fn unary_forward(kind: UnaryOp, x: &Tensor) -> Result<Tensor> {
    let storage = if crate::lazy::enabled() {
        crate::lazy::unary(
            unary_name(kind),
            kind,
            x.storage(),
            x.layout(),
            x.dtype(),
            x.device(),
        )?
    } else {
        dispatch::backend(x.device()).unary(kind, x.ready_view()?)?
    };
    Ok(Tensor::from_parts(
        storage,
        Layout::contiguous(x.shape().clone())?,
    ))
}

/// The forward of a comparison: broadcast both sides, produce
/// [`Bool`](DType::Bool). Never traced.
fn compare_forward(op: &'static str, kind: CmpOp, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    same_device(op, lhs, rhs)?;
    same_dtype(op, lhs, rhs)?;
    let out_shape = lhs.shape().broadcast_with(rhs.shape(), op)?;
    let ll = lhs.layout().broadcast_to(&out_shape)?;
    let rl = rhs.layout().broadcast_to(&out_shape)?;
    let storage = if crate::lazy::enabled() {
        crate::lazy::compare(
            op,
            kind,
            lhs.storage(),
            &ll,
            rhs.storage(),
            &rl,
            lhs.device(),
        )?
    } else {
        dispatch::backend(lhs.device()).compare(
            kind,
            View::ready(lhs.storage(), &ll)?,
            View::ready(rhs.storage(), &rl)?,
        )?
    };
    Ok(Tensor::from_parts(storage, Layout::contiguous(out_shape)?))
}

/// The density of the standard normal distribution at `x`.
fn normal_pdf(x: &Tensor) -> Result<Tensor> {
    x.mul(x)?.mul_scalar(-0.5)?.exp()?.mul_scalar(INV_SQRT_2PI)
}

/// The factor of [`Tensor::gelu_tanh`] beside `x`, for an `x` in its
/// accumulation dtype. `(1 + tanh(u))/2` is `σ(2u)`, which does not cancel for
/// a negative `u`.
fn gelu_tanh_gate(x: &Tensor) -> Result<Tensor> {
    x.mul(x)?
        .mul_scalar(GELU_TANH_CUBIC)?
        .add_scalar(1.0)?
        .mul(x)?
        .mul_scalar(GELU_TANH_SCALE)?
        .sigmoid()
}

/// The answer of a backward rule with one input: `f` of the cotangent and of
/// what was saved, which treats every element by itself.
fn elementwise_rule(
    ctx: &BackwardCtx<'_>,
    g: &Tensor,
    saved: &Saved,
    f: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Vec<Option<Tensor>>> {
    let dx = widened_rows(1, [g, &saved.get(ctx)], |[g, saved]| f(&g, &saved))?;
    Ok(vec![Some(dx)])
}

/// One side of the `maximum`/`minimum` backward: the cotangent where this
/// operand strictly wins, plus half of it where the two tie (`PyTorch`'s
/// tie-splitting rule), reduced back to `dims`.
fn extremum_side(g: &Tensor, win: &Tensor, tie: &Tensor, dims: &[usize]) -> Result<Tensor> {
    let zero = g.zeros_like()?;
    let full = win.where_cond(g, &zero)?;
    let half = tie.where_cond(&g.mul_scalar(0.5)?, &zero)?;
    full.add(&half)?.sum_to(dims)
}

/// The whole `maximum`/`minimum` backward, over the detached operands.
///
/// A traced operand always receives a gradient — zero where it loses, half
/// where the two tie — so only an unneeded slot is ever `None`.
fn extremum_backward(
    ctx: &BackwardCtx<'_>,
    g: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_dims: &[usize],
    b_dims: &[usize],
    is_max: bool,
) -> Result<Vec<Option<Tensor>>> {
    let side = |wins: Result<Tensor>, dims: &[usize]| -> Result<Tensor> {
        let tie = a.eq(b)?;
        extremum_side(g, &wins?, &tie, dims)
    };
    Ok(vec![
        ctx.grad(0, || side(if is_max { a.gt(b) } else { a.lt(b) }, a_dims))?,
        ctx.grad(1, || side(if is_max { b.gt(a) } else { b.lt(a) }, b_dims))?,
    ])
}

/// Untraced `ln(1 + x)` for `x` in `[0, 1]`, accurate for a tiny `x`: how the
/// devices without a [`UnaryOp::Softplus`] kernel get theirs.
///
/// The rounding of `1 + x` is divided back out: `kept` is the part of `x` that
/// survived it, and `ln(1 + kept) / kept` barely depends on `kept`. Where
/// nothing survived the answer is `x`.
fn ln_1p(x: &Tensor) -> Result<Tensor> {
    let sum = x.detach().add_scalar(1.0)?;
    let kept = sum.sub_scalar(1.0)?;
    let corrected = sum.ln()?.mul(&x.div(&kept)?)?;
    kept.eq(&kept.zeros_like()?)?.where_cond(x, &corrected)
}

/// Untraced `exp(x) - 1` for `x <= 0`, accurate for a tiny `x`, which is all
/// that [`Tensor::elu`] needs, for every device but the CPU: the mirror of [`ln_1p`]'s correction.
/// Below `-1` nothing cancels, and the plain difference also covers an
/// exponential that underflowed to zero.
fn exp_m1(x: &Tensor) -> Result<Tensor> {
    let exp = x.detach().exp()?;
    let plain = exp.sub_scalar(1.0)?;
    let corrected = plain.mul(&x.div(&exp.ln()?)?)?;
    let near = plain.eq(&plain.zeros_like()?)?.where_cond(x, &corrected)?;
    x.lt(&x.full_like(-1.0)?)?.where_cond(&plain, &near)
}

/// The untraced running total along `axis`, from the end when `reverse`.
fn scan(x: &Tensor, axis: usize, reverse: bool) -> Result<Tensor> {
    match dispatch::backend(x.device()).cumsum(x.ready_view()?, axis, reverse) {
        Ok(storage) => Ok(Tensor::from_parts(
            storage,
            Layout::contiguous(x.shape().clone())?,
        )),
        Err(Error::Unsupported { dtype, .. })
            if x.device() != Device::Cpu && dtype != DType::Bool =>
        {
            scan_by_doubling(x, axis, reverse).map_err(|e| e.with_op("cumsum"))
        }
        Err(e) => Err(e),
    }
}

/// [`scan`] with its gradient, which is the scan from the other end.
fn recorded_scan(x: &Tensor, axis: usize, reverse: bool) -> Result<Tensor> {
    let out = scan(x, axis, reverse)?;
    Ok(autograd::record("cumsum", out, &[x], |_| {
        move |_, g| Ok(vec![Some(recorded_scan(g, axis, !reverse)?)])
    }))
}

/// [`scan`] composed for a backend without a scan kernel: add the tensor to
/// itself shifted by 1, 2, 4, … positions, after which every element holds the
/// total of everything before it. That is `log₂ n` passes over `n` elements
/// where a triangular `matmul` needs `n²` memory, and since nothing is ever
/// multiplied by zero, an infinity cannot leak NaN into the totals before it.
///
/// The passes run [`widened`]. Their partial sums are not totals anyone asked
/// for, and one of them can overflow `F16` where no total does.
fn scan_by_doubling(x: &Tensor, axis: usize, reverse: bool) -> Result<Tensor> {
    let n = x.dims()[axis];
    let ax = axis as isize;
    widened(&x.detach(), |x| {
        let mut out = x.clone();
        let mut shift = 1;
        while shift < n {
            let front = out.narrow(ax, 0, n - shift)?;
            let back = out.narrow(ax, shift, n - shift)?;
            let moved = front.add(&back)?;
            // The elements with nothing left to add stay as they are.
            out = if reverse {
                Tensor::cat(&[&moved, &out.narrow(ax, n - shift, shift)?], ax)?
            } else {
                Tensor::cat(&[&out.narrow(ax, 0, shift)?, &moved], ax)?
            };
            shift *= 2;
        }
        Ok(out)
    })
}

impl Tensor {
    // ---- arithmetic ------------------------------------------------------

    /// Element-wise sum, broadcasting `self` and `rhs` to their common shape.
    ///
    /// # Errors
    /// [`Error::DeviceMismatch`](crate::Error::DeviceMismatch) /
    /// [`Error::DTypeMismatch`](crate::Error::DTypeMismatch) when the operands
    /// disagree (no implicit transfer, no implicit promotion),
    /// [`Error::ShapeMismatch`](crate::Error::ShapeMismatch) when the shapes do not broadcast, and
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a dtype without arithmetic (e.g.
    /// [`Bool`](crate::DType::Bool)).
    pub fn add(&self, rhs: &Tensor) -> Result<Tensor> {
        let out = binary_forward("add", BinaryOp::Add, self, rhs)?;
        Ok(autograd::record("add", out, &[self, rhs], |_| {
            let (ld, rd) = (self.dims().to_vec(), rhs.dims().to_vec());
            move |ctx, g| {
                Ok(vec![
                    ctx.grad(0, || g.sum_to(&ld))?,
                    ctx.grad(1, || g.sum_to(&rd))?,
                ])
            }
        }))
    }

    /// Element-wise difference, broadcasting to the common shape.
    ///
    /// # Errors
    /// As [`add`](Tensor::add).
    pub fn sub(&self, rhs: &Tensor) -> Result<Tensor> {
        let out = binary_forward("sub", BinaryOp::Sub, self, rhs)?;
        Ok(autograd::record("sub", out, &[self, rhs], |_| {
            let (ld, rd) = (self.dims().to_vec(), rhs.dims().to_vec());
            move |ctx, g| {
                Ok(vec![
                    ctx.grad(0, || g.sum_to(&ld))?,
                    ctx.grad(1, || g.neg()?.sum_to(&rd))?,
                ])
            }
        }))
    }

    /// Element-wise product, broadcasting to the common shape.
    ///
    /// # Errors
    /// As [`add`](Tensor::add).
    pub fn mul(&self, rhs: &Tensor) -> Result<Tensor> {
        let out = binary_forward("mul", BinaryOp::Mul, self, rhs)?;
        Ok(autograd::record("mul", out, &[self, rhs], |ctx| {
            let (ld, rd) = (self.dims().to_vec(), rhs.dims().to_vec());
            // Each side's gradient reads only the *other* operand.
            let a = ctx.needs(1).then(|| Saved::input(0, self));
            let b = ctx.needs(0).then(|| Saved::input(1, rhs));
            move |ctx, g| {
                let side = |input, other: &Option<Saved>, dims: &[usize]| match other {
                    Some(other) => ctx.grad(input, || {
                        let broadcast_from = (g.dims() != dims).then_some(dims);
                        gradient_from(g, &other.get(ctx), broadcast_from, Tensor::mul)
                    }),
                    None => Ok(None),
                };
                Ok(vec![side(0, &b, &ld)?, side(1, &a, &rd)?])
            }
        }))
    }

    /// Element-wise quotient, broadcasting to the common shape.
    ///
    /// Integer division by zero yields `0` rather than panicking (the kernel's
    /// panic-free contract); float division follows IEEE 754.
    ///
    /// # Errors
    /// As [`add`](Tensor::add).
    pub fn div(&self, rhs: &Tensor) -> Result<Tensor> {
        let out = binary_forward("div", BinaryOp::Div, self, rhs)?;
        // d(a/b)/db = -a/b² = -(a/b)/b, so the output does the work.
        let out_d = out.clone();
        Ok(autograd::record("div", out, &[self, rhs], |ctx| {
            let (ld, rd) = (self.dims().to_vec(), rhs.dims().to_vec());
            let b = Saved::input(1, rhs);
            let quotient = ctx.needs(1).then(|| Saved::for_wide_output(self, &out_d));
            move |ctx, g| {
                let db = match &quotient {
                    Some(quotient) => ctx.grad(1, || {
                        let slope = |[g, a, b]: [Tensor; 3]| {
                            let quotient = quotient.wide_output(ctx, || a.div(&b))?;
                            g.mul(&quotient)?.div(&b)?.neg()
                        };
                        let (a, b) = (quotient.get(ctx), b.get(ctx));
                        if a.dims() == g.dims() && b.dims() == g.dims() {
                            widened_rows(1, [g, &a, &b], slope)
                        } else {
                            widened_sum(&rd, [g, &a, &b], slope)
                        }
                    })?,
                    None => None,
                };
                let da = ctx.grad(0, || {
                    let broadcast_from = (g.dims() != ld).then_some(&ld[..]);
                    gradient_from(g, &b.get(ctx), broadcast_from, Tensor::div)
                })?;
                Ok(vec![da, db])
            }
        }))
    }

    /// Add a scalar to every element (narrowed to this tensor's dtype).
    ///
    /// On an [`I64`](crate::DType::I64) tensor the scalar is truncated toward
    /// zero first, here and in the other scalar arithmetic. That makes
    /// `mul_scalar(0.5)` a multiplication by zero: cast with
    /// [`to_dtype`](Tensor::to_dtype) for fractional arithmetic.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a dtype without arithmetic, and
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) if this tensor is
    /// [`I64`](crate::DType::I64) and `scalar` is NaN, infinite, or outside the
    /// range of `i64`.
    pub fn add_scalar(&self, scalar: f64) -> Result<Tensor> {
        let out = binary_scalar_forward("add_scalar", BinaryOp::Add, self, scalar)?;
        Ok(autograd::record("add_scalar", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.clone())])
        }))
    }

    /// Subtract a scalar from every element (`self - scalar`).
    ///
    /// # Errors
    /// As [`add_scalar`](Tensor::add_scalar).
    pub fn sub_scalar(&self, scalar: f64) -> Result<Tensor> {
        let out = binary_scalar_forward("sub_scalar", BinaryOp::Sub, self, scalar)?;
        Ok(autograd::record("sub_scalar", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.clone())])
        }))
    }

    /// Scale every element by a scalar. On an [`I64`](crate::DType::I64) tensor
    /// the scalar is truncated first, so `mul_scalar(0.5)` gives zeros.
    ///
    /// # Errors
    /// As [`add_scalar`](Tensor::add_scalar).
    pub fn mul_scalar(&self, scalar: f64) -> Result<Tensor> {
        let out = binary_scalar_forward("mul_scalar", BinaryOp::Mul, self, scalar)?;
        Ok(autograd::record("mul_scalar", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.mul_scalar(scalar)?)])
        }))
    }

    /// Divide every element by a scalar (`self / scalar`).
    ///
    /// # Errors
    /// As [`add_scalar`](Tensor::add_scalar).
    pub fn div_scalar(&self, scalar: f64) -> Result<Tensor> {
        let out = binary_scalar_forward("div_scalar", BinaryOp::Div, self, scalar)?;
        Ok(autograd::record("div_scalar", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.div_scalar(scalar)?)])
        }))
    }

    /// Element-wise maximum, broadcasting to the common shape.
    ///
    /// The backward splits the cotangent evenly on ties (`PyTorch`'s
    /// `torch.maximum` rule).
    ///
    /// # Errors
    /// As [`add`](Tensor::add).
    pub fn maximum(&self, rhs: &Tensor) -> Result<Tensor> {
        let out = binary_forward("maximum", BinaryOp::Maximum, self, rhs)?;
        Ok(autograd::record("maximum", out, &[self, rhs], |_| {
            let (ld, rd) = (self.dims().to_vec(), rhs.dims().to_vec());
            let (a, b) = (self.detach(), rhs.detach());
            move |ctx, g| extremum_backward(ctx, g, &a, &b, &ld, &rd, true)
        }))
    }

    /// Element-wise minimum, broadcasting to the common shape.
    ///
    /// The backward splits the cotangent evenly on ties (`PyTorch`'s
    /// `torch.minimum` rule).
    ///
    /// # Errors
    /// As [`add`](Tensor::add).
    pub fn minimum(&self, rhs: &Tensor) -> Result<Tensor> {
        let out = binary_forward("minimum", BinaryOp::Minimum, self, rhs)?;
        Ok(autograd::record("minimum", out, &[self, rhs], |_| {
            let (ld, rd) = (self.dims().to_vec(), rhs.dims().to_vec());
            let (a, b) = (self.detach(), rhs.detach());
            move |ctx, g| extremum_backward(ctx, g, &a, &b, &ld, &rd, false)
        }))
    }

    // ---- unary math ------------------------------------------------------

    /// Rectified linear unit, `max(x, 0)`.
    ///
    /// The subgradient at `0` is `0`.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a dtype the kernel does not implement
    /// (`relu` is float-only).
    pub fn relu(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Relu, self)?;
        Ok(autograd::record("relu", out, &[self], |_| {
            let x = self.detach();
            move |_, g| {
                let zero = x.zeros_like()?;
                Ok(vec![Some(x.gt(&zero)?.where_cond(g, &zero)?)])
            }
        }))
    }

    /// **Exact** Gaussian error linear unit, `0.5·x·(1 + erf(x/√2))` — not the
    /// tanh approximation (the familiar-semantics contract), which is
    /// [`gelu_tanh`](Tensor::gelu_tanh).
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float dtype.
    pub fn gelu(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Gelu, self)?;
        let out_d = out.clone();
        Ok(autograd::record("gelu", out, &[self], |_| {
            let (saved, out) = (Saved::input(0, self), Saved::for_wide_output(self, &out_d));
            move |ctx, g| {
                let dtype = g.dtype();
                elementwise_rule(ctx, g, &saved, |g, x| {
                    // d/dx [x·Φ(x)] = Φ(x) + x·φ(x). The forward already
                    // computed x·Φ(x), so Φ(x) is a division — with the
                    // removable singularity at x == 0 (where Φ(0) = 1/2) filled
                    // in explicitly. `where_cond` evaluates both branches, so
                    // the NaN produced by 0/0 is computed and then discarded.
                    let (xd, zero) = (x.untraced(), x.zeros_like()?);
                    let out = out.wide_output(ctx, || xd.gelu())?.untraced();
                    let half = xd.full_like(0.5)?;
                    let cdf = xd.eq(&zero)?.where_cond(&half, &out.div(&xd)?)?;
                    // That quotient has no usable derivative, but Φ′ is φ.
                    let cdf = ctx.attach("gelu", &cdf, &[0], {
                        let x = saved.clone();
                        move |ctx, c| {
                            let dx = normal_pdf(&x.wide(ctx)?)?.mul(c)?;
                            Ok(vec![Some(dx.to_dtype(dtype)?)])
                        }
                    });
                    cdf.add(&x.mul(&normal_pdf(x)?)?)?.mul(g)
                })
            }
        }))
    }

    /// Element-wise `exp(x)`.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float dtype.
    pub fn exp(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Exp, self)?;
        let out_d = out.clone();
        Ok(autograd::record("exp", out, &[self], |_| {
            let out = Saved::for_wide_output(self, &out_d);
            move |ctx, g| {
                elementwise_rule(ctx, g, &out, |g, x| {
                    g.mul(&out.wide_output(ctx, || x.exp())?)
                })
            }
        }))
    }

    /// Element-wise natural logarithm.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float dtype.
    pub fn ln(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Ln, self)?;
        Ok(autograd::record("ln", out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| Ok(vec![Some(g.div(&x.get(ctx))?)])
        }))
    }

    /// Element-wise square root. Its gradient at zero is infinite.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float dtype.
    pub fn sqrt(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Sqrt, self)?;
        let out_d = out.clone();
        Ok(autograd::record("sqrt", out, &[self], |_| {
            let out = Saved::for_wide_output(self, &out_d);
            // d√x/dx = 1/(2√x), and √x is the output.
            move |ctx, g| {
                elementwise_rule(ctx, g, &out, |g, x| {
                    let root = out.wide_output(ctx, || x.sqrt())?;
                    g.div(&root)?.mul_scalar(0.5)
                })
            }
        }))
    }

    /// Element-wise hyperbolic tangent.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float dtype.
    pub fn tanh(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Tanh, self)?;
        let out_d = out.clone();
        Ok(autograd::record(
            "tanh",
            out,
            &[self],
            // 1 - tanh(x)²
            |_| {
                let out = Saved::for_wide_output(self, &out_d);
                move |ctx, g| {
                    elementwise_rule(ctx, g, &out, |g, x| {
                        let y = out.wide_output(ctx, || x.tanh())?;
                        y.mul(&y)?.neg()?.add_scalar(1.0)?.mul(g)
                    })
                }
            },
        ))
    }

    /// Element-wise logistic sigmoid, `1/(1 + exp(-x))`.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float dtype.
    pub fn sigmoid(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Sigmoid, self)?;
        let out_d = out.clone();
        Ok(autograd::record(
            "sigmoid",
            out,
            &[self],
            // σ(x)·(1 - σ(x))
            |_| {
                let out = Saved::for_wide_output(self, &out_d);
                move |ctx, g| {
                    elementwise_rule(ctx, g, &out, |g, x| {
                        let y = out.wide_output(ctx, || x.sigmoid())?;
                        y.neg()?.add_scalar(1.0)?.mul(&y)?.mul(g)
                    })
                }
            },
        ))
    }

    /// Element-wise negation. Defined for floats and
    /// [`I64`](crate::DType::I64).
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on [`Bool`](crate::DType::Bool).
    pub fn neg(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Neg, self)?;
        Ok(autograd::record("neg", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.neg()?)])
        }))
    }

    /// Element-wise absolute value. Defined for floats and
    /// [`I64`](crate::DType::I64).
    ///
    /// The subgradient at `0` is `0`.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on [`Bool`](crate::DType::Bool).
    pub fn abs(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Abs, self)?;
        Ok(autograd::record("abs", out, &[self], |_| {
            let x = self.detach();
            move |_, g| {
                // sign(x)·g, with sign(0) = 0.
                let zero = x.zeros_like()?;
                let pos = x.gt(&zero)?.where_cond(g, &zero)?;
                let neg = x.lt(&zero)?.where_cond(g, &zero)?;
                Ok(vec![Some(pos.sub(&neg)?)])
            }
        }))
    }

    /// `-1`/`0`/`+1` by the sign of each element, NaN preserved.
    ///
    /// The subgradient is `0` everywhere — `sign` is piecewise constant.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float
    /// dtype, or on CUDA, which has no kernel for it.
    pub fn sign(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Sign, self)?;
        Ok(autograd::record("sign", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.zeros_like()?)])
        }))
    }

    /// Element-wise reciprocal `1/x`. IEEE: `1/±0` is an infinity, not an
    /// error.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float
    /// dtype, or on CUDA, which has no kernel for it.
    pub fn recip(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Recip, self)?;
        let out_d = out.clone();
        Ok(autograd::record(
            "recip",
            out,
            &[self],
            // d(1/x)/dx = -1/x² = -(1/x)².
            |_| {
                let out = Saved::for_wide_output(self, &out_d);
                move |ctx, g| {
                    elementwise_rule(ctx, g, &out, |g, x| {
                        let y = out.wide_output(ctx, || x.recip())?;
                        y.mul(&y)?.neg()?.mul(g)
                    })
                }
            },
        ))
    }

    /// Round toward `-∞`. The subgradient is `0` everywhere.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float
    /// dtype, or on CUDA, which has no kernel for it.
    pub fn floor(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Floor, self)?;
        Ok(autograd::record("floor", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.zeros_like()?)])
        }))
    }

    /// Round toward `+∞`. The subgradient is `0` everywhere.
    ///
    /// # Errors
    /// As [`floor`](Tensor::floor).
    pub fn ceil(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Ceil, self)?;
        Ok(autograd::record("ceil", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.zeros_like()?)])
        }))
    }

    /// Round to the nearest integer, **ties to even** (`PyTorch`'s `round`),
    /// not Rust's away-from-zero [`f64::round`]. The subgradient is `0`
    /// everywhere.
    ///
    /// # Errors
    /// As [`floor`](Tensor::floor).
    pub fn round(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Round, self)?;
        Ok(autograd::record("round", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.zeros_like()?)])
        }))
    }

    /// The Gaussian error function `erf(x)` — the primitive
    /// [`gelu`](Tensor::gelu) is built from, exposed on its own.
    ///
    /// # Errors
    /// As [`floor`](Tensor::floor).
    pub fn erf(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Erf, self)?;
        Ok(autograd::record(
            "erf",
            out,
            &[self],
            // d(erf(x))/dx = (2/√π)·exp(-x²).
            |_| {
                let x = Saved::input(0, self);
                move |ctx, g| {
                    const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
                    elementwise_rule(ctx, g, &x, |g, x| {
                        let density = x.mul(x)?.neg()?.exp()?;
                        density.mul_scalar(TWO_OVER_SQRT_PI)?.mul(g)
                    })
                }
            },
        ))
    }

    /// Element-wise sine of an angle in radians: `torch.sin`. An infinity has
    /// the sine NaN.
    ///
    /// The CPU rounds correctly, or nearly so. Metal is within four units in the
    /// last place of `F32`, and WGPU within two on every driver. That holds for
    /// angles of any size. Mind that the angle itself is rounded: next to `1e6` an
    /// `F32` is a multiple of `1/16`.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float
    /// dtype, or on CUDA, which has no kernel for it.
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// // A sinusoidal positional encoding of the dimensions with one frequency.
    /// let angles = Tensor::from_vec(vec![0.0f32, 0.5, 1.0], [3, 1], &Device::Cpu)?;
    /// let encoding = Tensor::cat(&[&angles.sin()?, &angles.cos()?], 1)?;
    /// assert_eq!(encoding.dims(), [3, 2]);
    /// assert_eq!(encoding.narrow(0, 0, 1)?.to_vec::<f32>()?, vec![0.0, 1.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn sin(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Sin, self)?;
        Ok(autograd::record("sin", out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| elementwise_rule(ctx, g, &x, |g, x| x.cos()?.mul(g))
        }))
    }

    /// Element-wise cosine of an angle in radians: `torch.cos`. The accuracy is
    /// that of [`sin`](Tensor::sin).
    ///
    /// # Errors
    /// As [`sin`](Tensor::sin).
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![0.0f64, std::f64::consts::PI], [2], &Device::Cpu)?;
    /// assert_eq!(x.cos()?.to_vec::<f64>()?, vec![1.0, -1.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn cos(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Cos, self)?;
        Ok(autograd::record("cos", out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| elementwise_rule(ctx, g, &x, |g, x| x.sin()?.neg()?.mul(g))
        }))
    }

    /// Element-wise `exp(x) - 1`: `torch.expm1`. It keeps the digits that the
    /// subtraction loses for a small `x`: `expm1(1e-10)` is `1e-10`, not `0`.
    ///
    /// On Metal and WGPU the result for an `|x|` above `0.4` is as accurate as
    /// [`exp`](Tensor::exp) is there. On Apple GPUs that is within 4 units in
    /// the last place of `F32` up to `x = 3`, and some 60 where it is about to
    /// overflow.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float
    /// dtype, or on CUDA, which has no kernel for it.
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1e-10f32], [1], &Device::Cpu)?;
    /// assert_eq!(x.expm1()?.to_vec::<f32>()?, vec![1e-10]);
    /// assert_eq!(x.exp()?.sub_scalar(1.0)?.to_vec::<f32>()?, vec![0.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn expm1(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Expm1, self)?;
        Ok(autograd::record("expm1", out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| elementwise_rule(ctx, g, &x, |g, x| x.exp()?.mul(g))
        }))
    }

    /// Element-wise `ln(1 + x)`: `torch.log1p`, the inverse of
    /// [`expm1`](Tensor::expm1). It keeps the digits of a small `x` that
    /// adding one loses. `log1p(-1)` is `-inf`, and below that it is NaN.
    ///
    /// # Errors
    /// As [`expm1`](Tensor::expm1).
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1e-10f32], [1], &Device::Cpu)?;
    /// assert_eq!(x.log1p()?.to_vec::<f32>()?, vec![1e-10]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn log1p(&self) -> Result<Tensor> {
        let out = unary_forward(UnaryOp::Log1p, self)?;
        Ok(autograd::record("log1p", out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| elementwise_rule(ctx, g, &x, |g, x| g.div(&x.add_scalar(1.0)?))
        }))
    }

    /// Raise every element to the fixed scalar power `exponent`
    /// (`self^exponent`, `powf` under the hood).
    ///
    /// Float-only: a fractional or negative exponent has no integer meaning,
    /// so this declines rather than invent one.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float
    /// dtype, or on CUDA, which has no kernel for it.
    pub fn pow(&self, exponent: f64) -> Result<Tensor> {
        const OP: &str = "pow";
        if !self.dtype().is_float() {
            return Err(Error::Unsupported {
                op: OP,
                device: self.device(),
                dtype: self.dtype(),
            });
        }
        let out = binary_scalar_forward(OP, BinaryOp::Pow, self, exponent)?;
        Ok(autograd::record(
            OP,
            out,
            &[self],
            // d(xᵖ)/dx = p·xᵖ⁻¹, except that x⁰ is constant: the formula's
            // 0·x⁻¹ would be NaN at zero.
            |_| {
                let x = Saved::input(0, self);
                move |ctx, g| {
                    if exponent == 0.0 {
                        return Ok(vec![Some(g.zeros_like()?)]);
                    }
                    elementwise_rule(ctx, g, &x, |g, x| {
                        x.pow(exponent - 1.0)?.mul_scalar(exponent)?.mul(g)
                    })
                }
            },
        ))
    }

    /// Clamp every element into `[min, max]`. On an [`I64`](crate::DType::I64)
    /// tensor that is the integers inside the interval: `clamp(2.5, 5.5)` keeps
    /// 3, 4 and 5.
    ///
    /// # Errors
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) if either bound is
    /// `NaN` or if `min > max` — the interval would be empty, and the
    /// unordered comparisons would quietly collapse the call to a `max`
    /// or to an all-`NaN` tensor with a zero gradient. Also if this tensor is
    /// [`I64`](crate::DType::I64) and no integer lies between the bounds.
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a dtype without
    /// arithmetic. An infinite bound is fine: `clamp(0.0, f64::INFINITY)` is
    /// the one-sided spelling.
    ///
    /// # Gradient
    /// `1` where `min <= x <= max`, `0` outside — the boundary itself
    /// receives a gradient (a closed interval), matching `PyTorch`.
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![-1.0f32, 0.5, 2.0], [3], &Device::Cpu)?;
    /// assert_eq!(x.clamp(0.0, 1.0)?.to_vec::<f32>()?, vec![0.0, 0.5, 1.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn clamp(&self, min: f64, max: f64) -> Result<Tensor> {
        const OP: &str = "clamp";
        if min.is_nan() || max.is_nan() || min > max {
            return Err(Error::InvalidArg {
                op: OP,
                msg: format!("clamp requires min <= max and neither NaN, got [{min}, {max}]"),
            });
        }
        // Truncating a fractional bound could widen an integer interval, so
        // each is rounded to the nearest integer inside it instead.
        let (lo, hi) = match self.dtype() {
            DType::I64 => (min.ceil(), max.floor()),
            _ => (min, max),
        };
        if lo > hi {
            return Err(Error::InvalidArg {
                op: OP,
                msg: format!("no integer lies in [{min}, {max}]"),
            });
        }
        let raised = binary_scalar_forward(OP, BinaryOp::Maximum, self, lo)?;
        let out = binary_scalar_forward(OP, BinaryOp::Minimum, &raised, hi)?;
        Ok(autograd::record(OP, out, &[self], |_| {
            let x = self.detach();
            move |_, g| {
                let zero = g.zeros_like()?;
                let ge_min = x.ge(&x.full_like(min)?)?;
                let le_max = x.le(&x.full_like(max)?)?;
                let inside = ge_min.where_cond(&le_max.where_cond(g, &zero)?, &zero)?;
                Ok(vec![Some(inside)])
            }
        }))
    }

    // ---- composed activations ---------------------------------------------

    /// The `tanh` approximation of [`gelu`](Tensor::gelu),
    /// `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`: GPT-2's activation, which
    /// `PyTorch` spells `gelu(approximate="tanh")` and Hugging Face `gelu_new`.
    ///
    /// It differs from the exact form by up to about `5e-4`, so use the one a
    /// set of weights was trained with.
    ///
    /// # Errors
    /// [`Error::Unsupported`](crate::Error::Unsupported) on a non-float dtype.
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![-1.0f32, 0.0, 1.0], [3], &Device::Cpu)?;
    /// let y = x.gelu_tanh()?.to_vec::<f32>()?;
    /// assert!((y[0] + 0.158_808).abs() < 1e-5 && (y[2] - 0.841_192).abs() < 1e-5);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn gelu_tanh(&self) -> Result<Tensor> {
        const OP: &str = "gelu_tanh";
        // `x³` overflows `F16` from `|x| = 41`.
        let out = widened_rows(1, [&self.detach()], |[x]| x.mul(&gelu_tanh_gate(&x)?));
        let out = out.map_err(|e| e.with_op(OP))?;
        Ok(autograd::record(OP, out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| {
                elementwise_rule(ctx, g, &x, |g, x| {
                    // d/dx [x·σ(u)] = σ(u) + x·u′·σ(u)·(1 - σ(u)). The second
                    // term vanishes long before the bound, which keeps `x²`
                    // finite.
                    let x = x.clamp(-100.0, 100.0)?;
                    let gate = gelu_tanh_gate(&x)?;
                    let du = x
                        .mul(&x)?
                        .mul_scalar(3.0 * GELU_TANH_CUBIC)?
                        .add_scalar(1.0)?
                        .mul_scalar(GELU_TANH_SCALE)?;
                    let slope = gate.sub(&gate.mul(&gate)?)?.mul(&du)?.mul(&x)?.add(&gate)?;
                    slope.mul(g)
                })
            }
        }))
    }

    /// SiLU / swish: `x · σ(x)`.
    ///
    /// # Errors
    /// As [`sigmoid`](Tensor::sigmoid).
    pub fn silu(&self) -> Result<Tensor> {
        let dtype = self.dtype();
        if dtype.accumulation_dtype() == dtype {
            return self.mul(&self.sigmoid()?);
        }
        // Composed like that in `F32`, it would keep two `F32` tensors.
        let out = widened_rows(1, [&self.detach()], |[x]| x.mul(&x.sigmoid()?))?;
        Ok(autograd::record("silu", out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| {
                elementwise_rule(ctx, g, &x, |g, x| {
                    // σ(x) + x·σ(x)·(1 - σ(x))
                    let y = x.sigmoid()?;
                    let steepness = y.neg()?.add_scalar(1.0)?.mul(&y)?;
                    steepness.mul(x)?.add(&y)?.mul(g)
                })
            }
        }))
    }

    /// Leaky ReLU: `x` where `x > 0`, `negative_slope * x` otherwise.
    ///
    /// # Errors
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) if `negative_slope` is
    /// not finite, as [`mul_scalar`](Tensor::mul_scalar) otherwise.
    ///
    /// # Gradient
    /// `1` above zero and `negative_slope` at or below it — the one-sided
    /// convention `PyTorch` uses, and the one that keeps
    /// `leaky_relu(0.0)` agreeing with [`relu`](Tensor::relu) at the origin.
    ///
    /// Selecting with [`where_cond`](Tensor::where_cond) rather than composing
    /// `max(x, 0) + slope · min(x, 0)` is what buys that: `maximum`/`minimum`
    /// split the cotangent evenly on a tie, so the composed form returns
    /// `(1 + slope)/2` at exactly zero — `0.55` for the usual `0.1`, and `0.5`
    /// where `relu` returns `0`.
    pub fn leaky_relu(&self, negative_slope: f64) -> Result<Tensor> {
        const OP: &str = "leaky_relu";
        if !negative_slope.is_finite() {
            return Err(Error::InvalidArg {
                op: OP,
                msg: format!("negative_slope must be finite, got {negative_slope}"),
            });
        }
        let zero = self.zeros_like()?;
        self.gt(&zero)?
            .where_cond(self, &self.mul_scalar(negative_slope)?)
    }

    /// Numerically stable softplus: `ln(1 + exp(x))`, computed as
    /// `max(x, 0) + ln(1 + exp(-|x|))` so a large `x` never overflows `exp`,
    /// and accurate in the negative tail, where it approaches `exp(x)`.
    ///
    /// # Errors
    /// As [`exp`](Tensor::exp).
    ///
    /// # Gradient
    /// The logistic [`sigmoid`](Tensor::sigmoid).
    pub fn softplus(&self) -> Result<Tensor> {
        let x = self.detach();
        let out = if x.device() == Device::Cpu {
            unary_forward(UnaryOp::Softplus, &x)?
        } else {
            let tail = ln_1p(&x.abs()?.neg()?.exp()?)?;
            x.maximum(&x.zeros_like()?)?.add(&tail)?
        };
        Ok(autograd::record("softplus", out, &[self], |_| {
            let x = Saved::input(0, &x);
            move |ctx, g| elementwise_rule(ctx, g, &x, |g, x| x.sigmoid()?.mul(g))
        }))
    }

    /// Exponential linear unit: `x` where `x > 0`, `alpha * (exp(x) - 1)`
    /// otherwise.
    ///
    /// # Errors
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) if `alpha` is not
    /// finite, as [`exp`](Tensor::exp) otherwise.
    ///
    /// # Gradient
    /// `1` above zero, `alpha · exp(x)` at or below it.
    ///
    /// The exponential is evaluated on `min(x, 0)`, not on `x`: `exp(x)`
    /// saturates to infinity past the dtype's exponent range (about `88` in
    /// `F32`), and `0 · inf` would then poison the product with the cotangent.
    pub fn elu(&self, alpha: f64) -> Result<Tensor> {
        const OP: &str = "elu";
        if !alpha.is_finite() {
            return Err(Error::InvalidArg {
                op: OP,
                msg: format!("alpha must be finite, got {alpha}"),
            });
        }
        let x = self.detach();
        let zero = x.zeros_like()?;
        let positive = x.gt(&zero)?;
        let below = if x.device() == Device::Cpu {
            unary_forward(UnaryOp::Expm1, &x).map_err(|e| e.with_op(OP))?
        } else {
            exp_m1(&positive.where_cond(&zero, &x)?)?
        };
        let out = positive.where_cond(&x, &below.mul_scalar(alpha)?)?;
        Ok(autograd::record(OP, out, &[self], |_| {
            let x = Saved::input(0, &x);
            move |ctx, g| {
                elementwise_rule(ctx, g, &x, |g, x| {
                    let zero = x.zeros_like()?;
                    let positive = x.gt(&zero)?;
                    let slope = positive.where_cond(&zero, x)?.exp()?.mul_scalar(alpha)?;
                    positive.where_cond(g, &slope.mul(g)?)
                })
            }
        }))
    }

    // ---- cumulative sum -----------------------------------------------

    /// Inclusive prefix sum along `axis`: element `i` of each line holds the
    /// running total of elements `0..=i`.
    ///
    /// Defined for floats and [`I64`](crate::DType::I64), whose totals wrap on
    /// overflow. The gradient is the same scan run from the other end. The CPU
    /// has a linear scan kernel; other devices compose it from `log₂ n` shifted
    /// additions, so [`I64`](crate::DType::I64) works wherever its addition
    /// does. A non-finite element affects only the totals from it onwards.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`](crate::Error::InvalidAxis) if `axis` is out of
    /// range, [`Error::Unsupported`](crate::Error::Unsupported) on a dtype
    /// without arithmetic on this device.
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [4], &Device::Cpu)?;
    /// assert_eq!(x.cumsum(0)?.to_vec::<f32>()?, vec![1.0, 3.0, 6.0, 10.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn cumsum(&self, axis: isize) -> Result<Tensor> {
        let ax = self.shape().resolve_axis(axis, "cumsum")?;
        recorded_scan(self, ax, false)
    }

    // ---- comparisons -----------------------------------------------------

    /// Element-wise `self == rhs`, broadcasting to the common shape and
    /// producing a [`Bool`](crate::DType::Bool) tensor.
    ///
    /// Comparisons are not differentiable: the result carries no autograd
    /// graph.
    ///
    /// # Errors
    /// [`Error::DeviceMismatch`](crate::Error::DeviceMismatch),
    /// [`Error::DTypeMismatch`](crate::Error::DTypeMismatch) or
    /// [`Error::ShapeMismatch`](crate::Error::ShapeMismatch) as for [`add`](Tensor::add).
    pub fn eq(&self, rhs: &Tensor) -> Result<Tensor> {
        compare_forward("eq", CmpOp::Eq, self, rhs)
    }

    /// Element-wise `self != rhs` (see [`eq`](Tensor::eq)).
    ///
    /// # Errors
    /// As [`eq`](Tensor::eq).
    pub fn ne(&self, rhs: &Tensor) -> Result<Tensor> {
        compare_forward("ne", CmpOp::Ne, self, rhs)
    }

    /// Element-wise `self < rhs` (see [`eq`](Tensor::eq)).
    ///
    /// # Errors
    /// As [`eq`](Tensor::eq).
    pub fn lt(&self, rhs: &Tensor) -> Result<Tensor> {
        compare_forward("lt", CmpOp::Lt, self, rhs)
    }

    /// Element-wise `self <= rhs` (see [`eq`](Tensor::eq)).
    ///
    /// # Errors
    /// As [`eq`](Tensor::eq).
    pub fn le(&self, rhs: &Tensor) -> Result<Tensor> {
        compare_forward("le", CmpOp::Le, self, rhs)
    }

    /// Element-wise `self > rhs` (see [`eq`](Tensor::eq)).
    ///
    /// # Errors
    /// As [`eq`](Tensor::eq).
    pub fn gt(&self, rhs: &Tensor) -> Result<Tensor> {
        compare_forward("gt", CmpOp::Gt, self, rhs)
    }

    /// Element-wise `self >= rhs` (see [`eq`](Tensor::eq)).
    ///
    /// # Errors
    /// As [`eq`](Tensor::eq).
    pub fn ge(&self, rhs: &Tensor) -> Result<Tensor> {
        compare_forward("ge", CmpOp::Ge, self, rhs)
    }

    // ---- masking ---------------------------------------------------------

    /// Replace the elements where `mask` is true with `value` (narrowed to
    /// this tensor's dtype).
    ///
    /// `mask` is a [`Bool`](crate::DType::Bool) tensor broadcast against
    /// `self`; the result has their common shape, which is `self`'s shape
    /// whenever `mask` broadcasts *into* it (the usual attention-mask case).
    /// The mask is a constant as far as autograd is concerned — the cotangent
    /// simply does not flow through the filled positions.
    ///
    /// # Errors
    /// [`Error::DTypeMismatch`](crate::Error::DTypeMismatch) if `mask` is not
    /// [`Bool`](crate::DType::Bool),
    /// [`Error::DeviceMismatch`](crate::Error::DeviceMismatch) if it lives elsewhere, and
    /// [`Error::ShapeMismatch`](crate::Error::ShapeMismatch) if the shapes do not broadcast.
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) if this tensor is
    /// [`I64`](crate::DType::I64) and `value` is NaN; an infinity saturates.
    pub fn masked_fill(&self, mask: &Tensor, value: f64) -> Result<Tensor> {
        const OP: &str = "masked_fill";
        require_dtype(OP, mask, DType::Bool)?;
        same_device(OP, self, mask)?;
        require_fillable(OP, self.dtype(), value)?;
        let out_shape = self.shape().broadcast_with(mask.shape(), OP)?;
        let xl = self.layout().broadcast_to(&out_shape)?;
        let ml = mask.layout().broadcast_to(&out_shape)?;
        let storage = if crate::lazy::enabled() {
            crate::lazy::masked(
                OP,
                self.storage(),
                &xl,
                mask.storage(),
                &ml,
                value,
                self.dtype(),
                self.device(),
            )?
        } else {
            dispatch::backend(self.device()).masked_fill(
                View::ready(self.storage(), &xl)?,
                View::ready(mask.storage(), &ml)?,
                value,
            )?
        };
        let out = Tensor::from_parts(storage, Layout::contiguous(out_shape)?);
        Ok(autograd::record(OP, out, &[self], |_| {
            let dims = self.dims().to_vec();
            let m = mask.detach();
            move |_, g| Ok(vec![Some(g.masked_fill(&m, 0.0)?.sum_to(&dims)?)])
        }))
    }

    /// Select from `on_true` where `self` (a [`Bool`](crate::DType::Bool)
    /// condition) is true and from `on_false` elsewhere — `torch.where` with
    /// the condition as the receiver.
    ///
    /// All three operands are broadcast to their common shape. The condition
    /// is a constant for autograd; the cotangent is routed to whichever value
    /// operand supplied each element.
    ///
    /// # Errors
    /// [`Error::DTypeMismatch`](crate::Error::DTypeMismatch) if `self` is not
    /// [`Bool`](crate::DType::Bool) or the two value operands disagree,
    /// [`Error::DeviceMismatch`](crate::Error::DeviceMismatch) across devices, and
    /// [`Error::ShapeMismatch`](crate::Error::ShapeMismatch) if the three shapes do not
    /// broadcast.
    pub fn where_cond(&self, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
        const OP: &str = "where";
        require_dtype(OP, self, DType::Bool)?;
        same_device(OP, self, on_true)?;
        same_device(OP, self, on_false)?;
        same_dtype(OP, on_true, on_false)?;
        let out_shape = self
            .shape()
            .broadcast_with(on_true.shape(), OP)?
            .broadcast_with(on_false.shape(), OP)?;
        let cl = self.layout().broadcast_to(&out_shape)?;
        let tl = on_true.layout().broadcast_to(&out_shape)?;
        let fl = on_false.layout().broadcast_to(&out_shape)?;
        let storage = if crate::lazy::enabled() {
            crate::lazy::where_cond(
                OP,
                self.storage(),
                &cl,
                on_true.storage(),
                &tl,
                on_false.storage(),
                &fl,
                on_true.dtype(),
                self.device(),
            )?
        } else {
            dispatch::backend(self.device()).where_cond(
                View::ready(self.storage(), &cl)?,
                View::ready(on_true.storage(), &tl)?,
                View::ready(on_false.storage(), &fl)?,
            )?
        };
        let out = Tensor::from_parts(storage, Layout::contiguous(out_shape)?);
        Ok(autograd::record(OP, out, &[on_true, on_false], |_| {
            let cond = self.detach();
            let (td, fd) = (on_true.dims().to_vec(), on_false.dims().to_vec());
            move |ctx, g| {
                let split = |take_true: bool, dims: &[usize]| -> Result<Tensor> {
                    let zero = g.zeros_like()?;
                    let picked = if take_true {
                        cond.where_cond(g, &zero)?
                    } else {
                        cond.where_cond(&zero, g)?
                    };
                    picked.sum_to(dims)
                };
                Ok(vec![
                    ctx.grad(0, || split(true, &td))?,
                    ctx.grad(1, || split(false, &fd))?,
                ])
            }
        }))
    }
}

#[cfg(test)]
mod tests;
