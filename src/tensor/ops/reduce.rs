//! Reductions: `sum`/`mean`/`max`/`min`/`prod`/`var`/`std` in three spellings
//! each, `logsumexp` in the first two, the `p`-norm `norm`, the normalizations
//! `softmax`/`log_softmax`, and the index reductions `argmax`/`argmin`.
//!
//! # Three spellings, one meaning
//!
//! Every value reduction comes as `op(axis)` (the axis is reduced away and
//! **dropped**), `op_keepdim(axis)` (the axis stays at size 1, so the result
//! still broadcasts against the input) and `op_all()` (every axis reduced, to
//! a rank-0 scalar). Axes are `isize` with negative indexing, so `-1` is
//! always the last axis.
//!
//! # Empty-reduction policy
//!
//! Reducing an axis of size 0 has an answer only where the op has an identity
//! element, and only `sum` is spelled to return one. The rule here is one
//! line:
//!
//! > **`sum`/`sum_all` return the identity (zeros); every other reduction
//! > over an empty axis is a loud [`Error::InvalidArg`] naming the op.**
//!
//! So `sum` of an empty axis is `0`, while `mean`, `max`, `min`, `prod`,
//! `var`, `std`, `norm`, `softmax`, `log_softmax`, `logsumexp`, `argmax` and
//! `argmin` refuse rather than return the `NaN`/`-inf`/arbitrary-index answers a
//! silent implementation would produce. `prod` is in that list even though ∏
//! over nothing is conventionally `1`: the identity is only returned where a
//! caller reduces an empty axis on purpose, which `sum` covers, and an empty
//! `prod` is far more often a shape mistake than a request for ones.
//! `var`/`std` extend the same rule to `correction`: with `correction = 1` an
//! axis of length 1 has no unbiased variance, so it is rejected instead of
//! returning `NaN`.
//!
//! # Numerics
//!
//! - Accumulation happens in at least the wide
//!   [`Acc`](crate::dtype::Element::Acc) type inside the kernel, with a single
//!   cast at output, so a long `f16` sum cannot saturate to infinity on its way
//!   to an in-range total. The CPU totals `sum`/`mean` in `f64`, because an
//!   `f32` total of ones stops growing at 2²⁴.
//! - `var`/`std` use **`correction = 1`** (Bessel's correction), `PyTorch`'s
//!   default, and are float-only.
//! - `softmax`/`log_softmax`/`logsumexp` use the standard max-shifted formulas, so a row
//!   of large logits cannot overflow. The shift is **detached**: softmax is
//!   invariant to it, so no gradient flows through the `max`.
//! - **Mask-aware**: a row that is entirely `-inf` (the fully-masked attention
//!   row) yields all zeros from `softmax` and all `-inf` from `log_softmax` —
//!   the consistent `p = 0` / `log p = -inf` answer — instead of the `0/0`
//!   `NaN` the naive formula produces.
//!
//! # Backwards
//!
//! | forward | backward |
//! |---|---|
//! | `sum(axis)` | broadcast the cotangent back along `axis` |
//! | `mean(axis)` | the same, scaled by `1/n` |
//! | `max`/`min(axis)` | route to the winners, splitting ties evenly; a line whose extremum is `NaN` has no winner and gets an all-`NaN` cotangent |
//! | `prod(axis)` | the leave-one-out product ∏_{j≠k} xⱼ, never `∏/xₖ`, which is `0/0` in a line containing a zero |
//! | `var`/`std`, `norm`, `log_softmax` | *composed* from recorded ops (`mean`/`sub`/`mul`/`sum`/`exp`/`div`), so the engine differentiates the composition; the outer root of `std` and `norm` is the exception, a node of its own whose gradient at zero is zero |
//! | `softmax` | the fused last-axis `F32`/`F64` path records one node with `y · (g − Σ(g · y))`; other variants retain the composed path |
//! | `logsumexp` | `softmax(x) · g` |
//! | `argmax`/`argmin` | not differentiable ([`I64`](crate::DType::I64) output); they never reach the record seam |
//!
//! The `max`/`min` backward only compares its input and output, and captures
//! them detached. `prod`, the outer root and fused softmax compute with theirs,
//! and capture them as `Saved`. The extrema `NaN` rule is stated in full on
//! `route_to_extrema`.

use super::{widened, widened_rows};
use crate::autograd::{BackwardFn, Saved, record};
use crate::backend::{ArgReduceOp, FusedOp, ReduceOp, dispatch};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Shared plumbing
// ---------------------------------------------------------------------------

/// The empty-reduction policy for the axis spellings: only `sum` has an
/// identity element, so every other op refuses a size-0 axis.
fn require_non_empty(op: &'static str, x: &Tensor, axis: usize) -> Result<()> {
    if x.dims()[axis] == 0 {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "{op} over axis {axis} of shape {} is undefined: the axis is empty \
                 (only `sum` has an identity element)",
                x.shape()
            ),
        });
    }
    Ok(())
}

/// The same policy for the `_all` spellings: an empty tensor is exactly one
/// with an empty axis.
fn require_non_empty_all(op: &'static str, x: &Tensor) -> Result<()> {
    if x.num_elements() == 0 {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "{op} over an empty tensor (shape {}) is undefined \
                 (only `sum_all` has an identity element)",
                x.shape()
            ),
        });
    }
    Ok(())
}

/// `var`/`std`/`softmax`/`log_softmax` are float-only: an unbiased variance of
/// integers and an integer softmax are not meaningful, and there is no silent
/// promotion.
fn require_float(op: &'static str, x: &Tensor) -> Result<()> {
    if !x.dtype().is_float() {
        return Err(Error::Unsupported {
            op,
            device: x.device(),
            dtype: x.dtype(),
        });
    }
    Ok(())
}

/// `correction = 1` needs at least two samples along the reduced axis; one
/// sample would divide by zero.
fn require_correction(op: &'static str, n: usize) -> Result<()> {
    if n < 2 {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "{op} uses correction=1 and needs at least 2 elements along the \
                 reduced axis, got {n}"
            ),
        });
    }
    Ok(())
}

/// The result dims of a reduction over `axis`: the axis is dropped, or held at
/// 1 for the `_keepdim` spellings.
fn out_dims(dims: &[usize], axis: usize, keepdim: bool) -> Vec<usize> {
    let mut out = dims.to_vec();
    if keepdim {
        out[axis] = 1;
    } else {
        out.remove(axis);
    }
    out
}

/// The untraced forward of one axis reduction: dispatch once, then describe
/// the (contiguous) kernel output with the reduced shape.
///
/// The kernels name their errors after the family (`"reduce"`), while the
/// user called `sum`, `max`, `mean`, ... — hence the `with_op` at the seam.
fn reduce_values(
    op: &'static str,
    kind: ReduceOp,
    x: &Tensor,
    axis: usize,
    keepdim: bool,
) -> Result<Tensor> {
    let storage = dispatch::backend(x.device())
        .reduce(kind, x.ready_view()?, axis)
        .map_err(|e| e.with_op(op))?;
    let layout = Layout::contiguous(out_dims(x.dims(), axis, keepdim))?;
    Ok(Tensor::from_parts(storage, layout))
}

/// Put the reduced axis back into a cotangent (or a reduction output) so it
/// lines up with the input again: a no-op for the `_keepdim` spellings, an
/// `unsqueeze` otherwise.
fn with_axis(t: &Tensor, axis: usize, keepdim: bool) -> Result<Tensor> {
    if keepdim {
        Ok(t.clone())
    } else {
        t.unsqueeze(axis as isize)
    }
}

/// The `sum`/`mean` backward: optionally scale the cotangent, then spread it
/// back over the reduced axis. Broadcasting is the transpose of summing, so
/// this is a stride-0 view — no elements are duplicated in memory.
fn spread(
    g: &Tensor,
    axis: usize,
    keepdim: bool,
    src_dims: &[usize],
    scale: Option<f64>,
) -> Result<Tensor> {
    let scaled = match scale {
        Some(s) => g.mul_scalar(s)?,
        None => g.clone(),
    };
    with_axis(&scaled, axis, keepdim)?.broadcast_to(src_dims.to_vec())
}

/// The `max`/`min` backward: the cotangent reaches exactly the elements that
/// achieved the extremum, split evenly when several tie (the rule
/// [`Tensor::maximum`] already uses element-wise, and `PyTorch`'s `amax`/`amin`
/// rule).
///
/// `x` and `out` are the **detached** input and output; both are re-viewed
/// with the reduced axis present so they broadcast against each other.
///
/// # NaN lines
///
/// The forward **propagates** NaN: a line containing a NaN reduces to NaN
/// (`backend::cpu::reduce`). That makes the tie count degenerate here —
/// nothing compares equal to NaN, so a NaN line has *zero* winners and the
/// even split is `g / 0`.
///
/// The decision is that **NaN propagates through the backward too**: every
/// element of a line whose extremum is NaN receives a NaN cotangent,
/// whatever `g` was. Rationale:
///
/// - It is the only answer consistent with the forward. The loss that
///   consumed this output is already NaN; handing back a finite (or zero)
///   gradient would let a poisoned step look healthy, which is the failure
///   mode that is hardest to debug.
/// - It is what the even-split formula already *tried* to produce: with no
///   winners the share is `g / 0` and `hit · share` is `0 · ∞` = NaN. The
///   decision here is to keep that answer and make it deliberate, not to
///   overturn it. (`PyTorch`'s `amax`/`amin` backward is the same
///   `mask · (g / mask.sum())` shape and so reaches `0 / 0` the same way,
///   but that was **not** re-measured for this decision — do not cite it as
///   verified parity.)
/// - The alternatives were rejected: routing the cotangent to the NaN's
///   position (`torch.max(dim)`'s index-based backward) contradicts the
///   even-split rule this op chose, and raising an error would make a
///   data-dependent NaN a hard failure deep inside `backward()`, unlike every
///   other op in the crate, which propagates NaN quietly.
///
/// The NaN is written **explicitly** rather than left to fall out of `0 · ∞`:
/// that accident holds under IEEE-754 but not under a backend free to fold
/// `0 · x` to `0`, and a numerics contract should not rest on that.
fn route_to_extrema(
    g: &Tensor,
    x: &Tensor,
    out: &Tensor,
    axis: usize,
    keepdim: bool,
) -> Result<Tensor> {
    let g_kd = with_axis(g, axis, keepdim)?;
    let out_kd = with_axis(out, axis, keepdim)?;
    // The winners are counted in the dtype of `g`: it is widened, and `F16`
    // cannot count past 2048.
    let one = Tensor::ones((), g.dtype(), &x.device())?;
    let zero = Tensor::zeros((), g.dtype(), &x.device())?;
    // 1 at every element that ties the extremum, 0 elsewhere.
    let hit = x.eq(&out_kd)?.where_cond(&one, &zero)?;
    let winners = hit.sum_keepdim(axis as isize)?;
    if !x.dtype().is_float() {
        // An integer line always has a winner: the axis is non-empty and
        // every value compares equal to itself.
        return hit.mul(&g_kd.div(&winners)?);
    }
    // Zero winners means the extremum was NaN. Divide by 1 there so the share
    // stays finite, then overwrite the whole line with NaN.
    let starved = winners.eq(&zero)?;
    let share = g_kd.div(&starved.where_cond(&one, &winners)?)?;
    let nan = Tensor::full((), f64::NAN, g.dtype(), &x.device())?;
    starved.where_cond(&nan, &hit.mul(&share)?)
}

/// One axis reduction, forward plus its recorded backward. `axis` is already
/// resolved and the empty-axis policy already applied.
fn axis_reduce(
    op: &'static str,
    kind: ReduceOp,
    x: &Tensor,
    axis: usize,
    keepdim: bool,
) -> Result<Tensor> {
    if !matches!(kind, ReduceOp::Sum) {
        require_non_empty(op, x, axis)?;
    }
    let out = reduce_values(op, kind, x, axis, keepdim)?;
    record_reduction(op, kind, out, x, axis, keepdim)
}

/// [`axis_reduce`] for a product on the CPU, formed in `F64`: that of the first
/// few elements can leave a narrower range where that of the line does not.
fn wide_prod(op: &'static str, x: &Tensor, axis: usize, keepdim: bool) -> Result<Tensor> {
    require_non_empty(op, x, axis)?;
    let wide = x.detach().to_dtype(DType::F64)?;
    let out = reduce_values(op, ReduceOp::Prod, &wide, axis, keepdim)?.to_dtype(x.dtype())?;
    record_reduction(op, ReduceOp::Prod, out, x, axis, keepdim)
}

/// The product along `axis`. The kernel forms it in `F32` for `F16` and `BF16`,
/// whose many small elements soon need more.
fn axis_prod(op: &'static str, x: &Tensor, axis: usize, keepdim: bool) -> Result<Tensor> {
    if is_reduced(x) && x.device() == Device::Cpu {
        wide_prod(op, x, axis, keepdim)
    } else {
        axis_reduce(op, ReduceOp::Prod, x, axis, keepdim)
    }
}

/// `out`, a reduction of `x`, with its gradient.
fn record_reduction(
    op: &'static str,
    kind: ReduceOp,
    out: Tensor,
    x: &Tensor,
    axis: usize,
    keepdim: bool,
) -> Result<Tensor> {
    let od = out.clone();
    Ok(record(op, out, &[x], |_| -> BackwardFn {
        let src_dims = x.dims().to_vec();
        match kind {
            ReduceOp::Sum => {
                Box::new(move |_, g| Ok(vec![Some(spread(g, axis, keepdim, &src_dims, None)?)]))
            }
            ReduceOp::Mean => {
                let scale = 1.0 / src_dims[axis] as f64;
                Box::new(move |_, g| {
                    Ok(vec![Some(spread(
                        g,
                        axis,
                        keepdim,
                        &src_dims,
                        Some(scale),
                    )?)])
                })
            }
            ReduceOp::Max | ReduceOp::Min => {
                let xd = x.detach();
                Box::new(move |_, g| {
                    let dx = widened(g, |g| route_to_extrema(g, &xd, &od, axis, keepdim))?;
                    Ok(vec![Some(dx)])
                })
            }
            // ∂∏/∂xₖ = ∏_{j≠k} xⱼ. A product is multilinear, so that is finite
            // everywhere — including at a zero, where it is generally *not* zero.
            ReduceOp::Prod => {
                let saved = Saved::input(0, x);
                Box::new(move |ctx, g| {
                    let on_host = saved.get(ctx).device() == Device::Cpu;
                    if ctx.creates_graph() && !on_host {
                        // No accelerator has a kernel for this, and a tensor is
                        // never read back to the host behind the caller's back.
                        return Err(Error::unsupported(
                            "differentiable gradient of prod",
                            g.device(),
                            g.dtype(),
                        ));
                    }
                    let dx = widened(g, |g| {
                        let (g, x) = (with_axis(g, axis, keepdim)?, saved.wide(ctx)?);
                        if on_host {
                            g.mul(&prod_derivative(&x, axis, &[])?)
                        } else {
                            prod_backward_on_device(op, &g, &x, axis)
                        }
                    })?;
                    Ok(vec![Some(dx)])
                })
            }
        }
    }))
}

/// The gradient of `prod` along `axis` in terms of the kernels every device has,
/// for a cotangent `g` that has the axis at size 1.
///
/// Dividing the whole product by xₖ gives the product of the others only when
/// the line holds no zero; at a zero that division is 0/0. So the non-zero
/// elements are multiplied, and then each element picks on how many zeros its
/// line has — none (every position gets ∏/xₖ), exactly one (only the zero
/// position gets the product of the others), or two or more (every position gets
/// zero, since every leave-one-out product still contains a zero).
///
/// Unlike [`prod_derivative`] this is only right where the product of the whole
/// line is in range. A device has nothing wider than `F32` to form it in.
fn prod_backward_on_device(
    op: &'static str,
    g: &Tensor,
    x: &Tensor,
    axis: usize,
) -> Result<Tensor> {
    let ones = x.ones_like()?;
    let zeros = x.zeros_like()?;
    let is_zero = x.eq(&zeros)?;
    // Zeros replaced by the multiplicative identity: the product of this is ∏
    // over the non-zero elements, and dividing by it is always safe.
    let safe = is_zero.where_cond(&ones, x)?;
    let nonzero_prod = reduce_values(op, ReduceOp::Prod, &safe, axis, true)?;
    let indicator = is_zero.where_cond(&ones, &zeros)?;
    let count = reduce_values(op, ReduceOp::Sum, &indicator, axis, true)?;
    let exactly_one = count.eq(&count.ones_like()?)?;
    let none = count.eq(&count.zeros_like()?)?;
    let keep = is_zero.where_cond(
        &exactly_one.where_cond(&ones, &zeros)?,
        &none.where_cond(&ones, &zeros)?,
    )?;
    g.mul(&nonzero_prod)?.div(&safe)?.mul(&keep)
}

/// The derivatives of `prod` along `axis`, of every order: for each element `j`
/// of a line of `x`, the sum over all ways to pick one *other* element per
/// slot, no two the same, of the picked elements' entries in the slots times
/// the product of the elements that are left.
///
/// Without slots that is the leave-one-out product `∏_{i≠j} xᵢ`, the first
/// derivative. Pulling a cotangent `c` back through the function adds `c` as a
/// slot, so it is its own backward rule, and nothing is ever divided by an
/// element that may be zero.
///
/// The products of part of a line can leave the dtype's range where the answer
/// does not, whatever order they are taken in, and so can the first derivative
/// where the second does not. So a line is evaluated in one step, in numbers
/// whose exponent cannot overflow. A line whose products stay in the range of
/// `f64` does not need them for the first derivative, which every backward pass
/// takes (see [`leave_one_out`]). That is most lines of up to about a thousand
/// elements around 1 in size. The product of many more drifts out of any range,
/// and those lines take some forty times as long.
///
/// CPU tensors only, in their accumulation dtype.
fn prod_derivative(x: &Tensor, axis: usize, slots: &[Tensor]) -> Result<Tensor> {
    debug_assert_eq!(x.device(), Device::Cpu);
    let host = |t: &Tensor| -> Result<Vec<f64>> {
        match t.dtype() {
            DType::F64 => t.to_vec::<f64>(),
            _ => Ok(t.to_vec::<f32>()?.into_iter().map(f64::from).collect()),
        }
    };
    let elements = host(x)?;
    let entries = slots.iter().map(host).collect::<Result<Vec<_>>>()?;
    let n = x.dims()[axis];
    let stride: usize = x.dims()[axis + 1..].iter().product();
    let mut values = vec![1.0; elements.len()];
    // A block is `stride` interleaved lines, each with an entry in these.
    let (mut run, mut exact) = (vec![0.0; stride], vec![false; stride]);
    let block = (n * stride).max(1);
    for (start, values) in (0..).step_by(block).zip(values.chunks_mut(block)) {
        let elements = &elements[start..start + values.len()];
        if slots.is_empty() {
            leave_one_out(elements, values, &mut run, &mut exact);
        }
        for offset in (0..stride).filter(|&offset| !exact[offset]) {
            let line: Vec<usize> = (offset..).step_by(stride).take(n).collect();
            // One element: left in the product, or picked for one slot.
            let choices = |i: usize| -> Vec<Scaled> {
                let mut choices = vec![Scaled::ZERO; 1 << entries.len()];
                choices[0] = Scaled::new(elements[i]);
                for (slot, entries) in entries.iter().enumerate() {
                    choices[1 << slot] = Scaled::new(entries[start + i]);
                }
                choices
            };
            // `sums[filled]` is the total over a run of elements that fill
            // exactly the slots in the bit set `filled`.
            let mut empty = vec![Scaled::ZERO; 1 << entries.len()];
            empty[0] = Scaled::new(1.0);
            let mut before = Vec::with_capacity(n);
            let mut sums = empty.clone();
            for &i in &line {
                before.push(sums.clone());
                sums = combine(&sums, &choices(i));
            }
            sums = empty;
            for (&i, before) in line.iter().zip(&before).rev() {
                values[i] = combine(before, &sums)[(1 << entries.len()) - 1].value();
                sums = combine(&choices(i), &sums);
            }
        }
    }
    let out = match x.dtype() {
        DType::F64 => Tensor::from_vec(values, x.dims(), &x.device()),
        _ => {
            let values = values.into_iter().map(|v| v as f32).collect();
            Tensor::from_vec(values, x.dims(), &x.device())
        }
    }?;
    let inputs: Vec<&Tensor> = std::iter::once(x).chain(slots).collect();
    Ok(record("prod", out, &inputs, |_| {
        let saved: Vec<Saved> = inputs
            .iter()
            .enumerate()
            .map(|(i, input)| Saved::input(i, input))
            .collect();
        move |ctx, c| {
            let inputs: Vec<Tensor> = saved.iter().map(|saved| saved.get(ctx)).collect();
            let (x, slots) = inputs.split_first().expect("x is always an input");
            // The function is symmetric in the slots and `c`: for a slot, `c`
            // takes its place, and for `x` it comes in addition.
            (0..inputs.len())
                .map(|input| {
                    ctx.grad(input, || {
                        let mut slots = slots.to_vec();
                        match input {
                            0 => slots.push(c.clone()),
                            slot => slots[slot - 1] = c.clone(),
                        }
                        prod_derivative(x, axis, &slots)
                    })
                })
                .collect()
        }
    }))
}

/// Multiply `values` by the product of the other elements of the line, for every
/// element of a block of as many interleaved lines as `run` and `exact` have
/// entries. It is formed in plain `f64`s, and `exact` says for which lines that
/// is good enough: those where no product of a part of the line leaves the
/// normal range.
fn leave_one_out(elements: &[f64], values: &mut [f64], run: &mut [f64], exact: &mut [bool]) {
    let step = |element: f64, value: &mut f64, run: &mut f64, exact: &mut bool| {
        let before = *run;
        *value *= before;
        *run = before * element;
        // From an element that is zero onwards, zero is right.
        *exact &= run.is_normal() || element == 0.0 || before == 0.0;
    };
    if let [exact] = exact {
        // A single line, whose running product stays in a register.
        let (mut run, mut line_exact) = (1.0, true);
        for (&element, value) in elements.iter().zip(&mut *values) {
            step(element, value, &mut run, &mut line_exact);
        }
        run = 1.0;
        for (&element, value) in elements.iter().zip(values).rev() {
            step(element, value, &mut run, &mut line_exact);
        }
        *exact = line_exact;
        return;
    }
    let stride = run.len();
    let n = elements.len() / stride;
    exact.fill(true);
    for from_the_end in [false, true] {
        run.fill(1.0);
        for i in 0..n {
            let row = if from_the_end { n - 1 - i } else { i } * stride;
            let elements = elements[row..][..stride].iter();
            let lines = elements.zip(&mut values[row..][..stride]);
            for ((&element, value), (run, exact)) in lines.zip(run.iter_mut().zip(&mut *exact)) {
                step(element, value, run, exact);
            }
        }
    }
}

/// The sums over two adjacent runs, from those of each run (see
/// [`prod_derivative`]): each filled slot was filled by one run or the other.
fn combine(left: &[Scaled], right: &[Scaled]) -> Vec<Scaled> {
    (0..left.len())
        .map(|filled| {
            (0..=filled)
                .filter(|by_left| by_left & filled == *by_left)
                .map(|by_left| left[by_left].times(right[filled ^ by_left]))
                .fold(Scaled::ZERO, Scaled::plus)
        })
        .collect()
}

/// `fraction · 2^exponent`, with an exponent no product of elements exhausts.
/// The fraction is in `±[1, 2)`, or it is zero or not finite.
#[derive(Clone, Copy)]
struct Scaled {
    fraction: f64,
    exponent: i64,
}

impl Scaled {
    const ZERO: Scaled = Scaled {
        fraction: 0.0,
        exponent: 0,
    };

    fn new(value: f64) -> Scaled {
        if value == 0.0 || !value.is_finite() {
            return Scaled {
                fraction: value,
                exponent: 0,
            };
        }
        // A subnormal has no exponent field to read until it is scaled up.
        let (value, shift) = match value.is_normal() {
            true => (value, 0),
            false => (value * 2f64.powi(64), 64),
        };
        const EXPONENT: u64 = 0x7ff << 52;
        let bits = value.to_bits();
        Scaled {
            fraction: f64::from_bits((bits & !EXPONENT) | 1f64.to_bits()),
            exponent: ((bits & EXPONENT) >> 52) as i64 - 1023 - shift,
        }
    }

    fn times(self, other: Scaled) -> Scaled {
        let product = Scaled::new(self.fraction * other.fraction);
        Scaled {
            exponent: product.exponent + self.exponent + other.exponent,
            ..product
        }
    }

    fn plus(self, other: Scaled) -> Scaled {
        // Zero has no exponent to align with.
        if self.fraction == 0.0 {
            return other;
        }
        if other.fraction == 0.0 {
            return self;
        }
        let exponent = self.exponent.max(other.exponent);
        let aligned = |term: Scaled| term.fraction * power_of_two(term.exponent - exponent);
        let sum = Scaled::new(aligned(self) + aligned(other));
        Scaled {
            exponent: sum.exponent + exponent,
            ..sum
        }
    }

    fn value(self) -> f64 {
        // In two factors, so that a subnormal result is rounded only once.
        let half = self.exponent / 2;
        self.fraction * power_of_two(half) * power_of_two(self.exponent - half)
    }
}

/// `2ᵉ`, which is zero or infinite outside the range of an `f64`.
fn power_of_two(exponent: i64) -> f64 {
    2f64.powi(exponent.clamp(-1100, 1100) as i32)
}

/// Reduce every axis to a rank-0 scalar, one axis at a time from the last to
/// the first (so the axes still to be reduced keep their indices). A rank-0
/// input is already the answer.
fn fold_all(op: &'static str, kind: ReduceOp, x: &Tensor) -> Result<Tensor> {
    if !matches!(kind, ReduceOp::Sum) {
        require_non_empty_all(op, x)?;
    }
    widened(x, |x| {
        let mut cur = x.clone();
        for axis in (0..x.rank()).rev() {
            cur = axis_reduce(op, kind, &cur, axis, false)?;
        }
        Ok(cur)
    })
}

/// The sum of every element, or their mean, as a rank-0 scalar with one
/// recorded backward. The CPU totals the whole tensor in one go; other devices
/// reduce axis by axis in the accumulation dtype.
pub(crate) fn total_all(op: &'static str, x: &Tensor, mean: bool) -> Result<Tensor> {
    let n = x.num_elements() as f64;
    let storage = match dispatch::backend(x.device()).total(x.ready_view()?, mean) {
        Ok(storage) => storage,
        Err(Error::Unsupported { .. }) if x.device() != Device::Cpu => {
            return widened(x, |x| {
                let sum = fold_all(op, ReduceOp::Sum, x)?;
                if mean { sum.div_scalar(n) } else { Ok(sum) }
            });
        }
        Err(e) => return Err(e.with_op(op)),
    };
    let out = Tensor::from_parts(storage, Layout::contiguous(())?);
    let src_dims = x.dims().to_vec();
    Ok(record(op, out, &[x], |_| {
        move |_, g| {
            let g = if mean { g.div_scalar(n)? } else { g.clone() };
            Ok(vec![Some(g.broadcast_to(src_dims.clone())?)])
        }
    }))
}

/// The shared body of `var`/`var_keepdim`/`std`/`std_keepdim`: the mean of the
/// squared deviations with `correction = 1`, composed from recorded ops (so
/// the gradient — including the path through the mean, which is what makes it
/// exactly `2(xᵢ − x̄)/(n−1)` — comes out of the engine, not a hand-written
/// closure).
///
/// The callers run it [`widened`]: a squared `f16` deviation overflows from 256
/// up, long before the variance or its root need to.
fn variance(op: &'static str, x: &Tensor, axis: usize, keepdim: bool) -> Result<Tensor> {
    require_float(op, x)?;
    let n = x.dims()[axis];
    require_correction(op, n)?;
    let deviation = x.sub(&x.mean_keepdim(axis as isize)?)?;
    let squares = deviation.mul(&deviation)?;
    let summed = if keepdim {
        squares.sum_keepdim(axis as isize)?
    } else {
        squares.sum(axis as isize)?
    };
    summed.div_scalar((n - 1) as f64)
}

/// The whole-tensor variance, same contract as [`variance`].
fn variance_all(op: &'static str, x: &Tensor) -> Result<Tensor> {
    require_float(op, x)?;
    let n = x.num_elements();
    require_correction(op, n)?;
    let deviation = x.sub(&x.mean_all()?)?;
    total_all(op, &deviation.mul(&deviation)?, false)?.div_scalar((n - 1) as f64)
}

/// `total^(1/p)`, the outer root of `norm` (over `Σ|x|ᵖ`) and `std` (over the
/// variance, with `p = 2`).
///
/// Not a plain `sqrt`/`pow`, because of the gradient at zero: the root's slope
/// is infinite there, and the chain rule multiplies it by the zero slope of the
/// powers underneath into a NaN. Zero is the minimum of both statistics, so
/// zero is a valid subgradient, and it is the one `PyTorch` returns.
fn root(op: &'static str, total: &Tensor, p: f64) -> Result<Tensor> {
    let total_d = total.detach();
    let out = if p == 2.0 {
        total_d.sqrt()?
    } else {
        total_d.pow(1.0 / p)?
    };
    let out_d = out.clone();
    Ok(record(op, out, &[total], |_| {
        let (total, out) = (Saved::input(0, &total_d), Saved::output(&out_d));
        move |ctx, g| {
            let total = total.get(ctx);
            // d(t^(1/p))/dt = 1 / (p · t^(1 − 1/p)), and that power is the
            // output itself for a square root.
            let divisor = if p == 2.0 {
                out.get(ctx)
            } else {
                total.pow(1.0 - 1.0 / p)?
            };
            let singular = total.eq(&total.zeros_like()?)?;
            // The mask below discards the quotient at a zero, but not what
            // differentiating a division by zero makes of it.
            let divisor = if ctx.creates_graph() {
                divisor.masked_fill(&singular, 1.0)?
            } else {
                divisor
            };
            Ok(vec![Some(
                g.div(&divisor)?
                    .div_scalar(p)?
                    .masked_fill(&singular, 0.0)?,
            )])
        }
    }))
}

/// The shared, numerically stable core of `softmax`/`log_softmax`.
///
/// Returns `(z, e, denom)` where `z = x − max(x)` (the max **detached**, so no
/// gradient flows through it — softmax is invariant to the shift), `e =
/// exp(z)` and `denom = Σ e` held at size 1 on `axis`.
///
/// Fully-masked rows (every element `-inf`) are the reason this is not three
/// lines: their max is `-inf`, so the shift would be `-inf − -inf = NaN`. The
/// shift is replaced by 0 there — which leaves `z = -inf`, `e = 0` — and the
/// zero denominator is replaced by 1, so the row divides cleanly to zeros
/// (`softmax`) and `-inf` (`log_softmax`).
fn softmax_parts(op: &'static str, x: &Tensor, axis: usize) -> Result<(Tensor, Tensor, Tensor)> {
    require_float(op, x)?;
    let dtype = x.dtype();
    let device = x.device();
    let peak = axis_reduce(op, ReduceOp::Max, x, axis, true)?.detach();
    let dead = peak.eq(&Tensor::full((), f64::NEG_INFINITY, dtype, &device)?)?;
    let shift = dead.where_cond(&Tensor::zeros((), dtype, &device)?, &peak)?;
    let z = x.sub(&shift)?;
    let e = z.exp()?;
    let denom = dead.where_cond(
        &Tensor::ones((), dtype, &device)?,
        &e.sum_keepdim(axis as isize)?,
    )?;
    Ok((z, e, denom))
}

/// The existing composed softmax, kept as the exact fallback for unsupported
/// fused variants and for axes/dtypes outside the initial fused scope.
fn composed_softmax(op: &'static str, x: &Tensor, axis: usize) -> Result<Tensor> {
    let (_z, e, denom) = softmax_parts(op, x, axis)?;
    e.div(&denom)
}

/// Whether the formulas for `x` run in a wider dtype. Composed of recorded ops,
/// they would keep their intermediate values in it for the backward pass.
fn is_reduced(x: &Tensor) -> bool {
    x.dtype().accumulation_dtype() != x.dtype()
}

/// `f` over `axis` by way of the last axis, where it has a rule of its own.
fn over_last_axis(
    x: &Tensor,
    axis: usize,
    f: impl Fn(&Tensor, isize) -> Result<Tensor>,
) -> Result<Tensor> {
    let axis = axis as isize;
    f(&x.transpose(axis, -1)?, -1)?
        .transpose(axis, -1)?
        .contiguous()
}

/// Attempt the fused contract only for its initial production scope. `None`
/// means the caller must run the composed implementation unchanged.
fn try_fused_softmax(x: &Tensor, axis: usize) -> Result<Option<Tensor>> {
    if axis + 1 != x.rank() || !x.dtype().is_float() {
        return Ok(None);
    }

    let mut outputs =
        match dispatch::backend(x.device()).fused(FusedOp::Softmax, &[x.ready_view()?], &[]) {
            Ok(outputs) => outputs,
            Err(Error::Unsupported { .. }) => return Ok(None),
            Err(e) => return Err(e.with_op("softmax")),
        };
    if outputs.len() != 1 {
        return Err(Error::Backend {
            op: "softmax",
            msg: format!(
                "fused softmax returned {} outputs, expected exactly one",
                outputs.len()
            ),
        });
    }
    let storage = outputs.pop().expect("length checked");
    let layout = Layout::contiguous(x.dims())?;
    Ok(Some(Tensor::from_parts(storage, layout)))
}

/// `dx = y * (g - sum(g * y, axis, keepdim=true))`.
fn softmax_backward(g: &Tensor, y: &Tensor, axis: usize) -> Result<Tensor> {
    let projected = g.mul(y)?.sum_keepdim(axis as isize)?;
    y.mul(&g.sub(&projected)?)
}

/// One index reduction (`argmax`/`argmin`). Never differentiable: the result
/// is an [`I64`](crate::DType::I64) tensor of positions, so it does not go
/// through the record seam at all.
fn arg_reduce(
    op: &'static str,
    kind: ArgReduceOp,
    x: &Tensor,
    axis: isize,
    keepdim: bool,
) -> Result<Tensor> {
    let ax = x.shape().resolve_axis(axis, op)?;
    require_non_empty(op, x, ax)?;
    let storage = dispatch::backend(x.device())
        .arg_reduce(kind, x.ready_view()?, ax)
        .map_err(|e| e.with_op(op))?;
    let layout = Layout::contiguous(out_dims(x.dims(), ax, keepdim))?;
    Ok(Tensor::from_parts(storage, layout))
}

impl Tensor {
    // ---- sum -------------------------------------------------------------

    /// Sum over `axis`, dropping it (negative indexing allowed).
    ///
    /// Summing an **empty** axis returns zeros — the identity element, the one
    /// exception to the empty-reduction policy in the module docs.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] if `axis` is out of range, [`Error::Unsupported`]
    /// on a dtype without a sum (e.g. [`Bool`](crate::DType::Bool)).
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], &Device::Cpu)?;
    /// assert_eq!(x.sum(1)?.to_vec::<f32>()?, vec![6.0, 15.0]);
    /// assert_eq!(x.sum(0)?.to_vec::<f32>()?, vec![5.0, 7.0, 9.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn sum(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "sum";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_reduce(OP, ReduceOp::Sum, self, ax, false)
    }

    /// Sum over `axis`, keeping it at size 1 so the result still broadcasts
    /// against the input.
    ///
    /// # Errors
    /// As [`sum`](Tensor::sum).
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], &Device::Cpu)?;
    /// let s = x.sum_keepdim(-1)?;
    /// assert_eq!(s.dims(), &[2, 1]);
    /// assert_eq!(x.div(&s)?.dims(), &[2, 3]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn sum_keepdim(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "sum_keepdim";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_reduce(OP, ReduceOp::Sum, self, ax, true)
    }

    /// Sum every element into a rank-0 scalar. An empty tensor sums to zero.
    ///
    /// # Errors
    /// [`Error::Unsupported`] on a dtype without a sum.
    pub fn sum_all(&self) -> Result<Tensor> {
        total_all("sum_all", self, false)
    }

    // ---- mean ------------------------------------------------------------

    /// Arithmetic mean over `axis`, dropping it.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] out of range, [`Error::InvalidArg`] on an empty
    /// axis (no identity — see the module docs), [`Error::Unsupported`] on a
    /// dtype without arithmetic.
    pub fn mean(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "mean";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_reduce(OP, ReduceOp::Mean, self, ax, false)
    }

    /// Arithmetic mean over `axis`, keeping it at size 1.
    ///
    /// # Errors
    /// As [`mean`](Tensor::mean).
    pub fn mean_keepdim(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "mean_keepdim";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_reduce(OP, ReduceOp::Mean, self, ax, true)
    }

    /// Mean of every element, as a rank-0 scalar.
    ///
    /// Computed as one total divided once at the end, rather than as a cascade
    /// of per-axis means. On the CPU the total cannot overflow where the mean
    /// would not.
    ///
    /// # Errors
    /// [`Error::InvalidArg`] on an empty tensor, [`Error::Unsupported`] on a
    /// dtype without arithmetic.
    pub fn mean_all(&self) -> Result<Tensor> {
        const OP: &str = "mean_all";
        require_non_empty_all(OP, self)?;
        total_all(OP, self, true)
    }

    // ---- max / min -------------------------------------------------------

    /// Maximum over `axis`, dropping it. The backward splits the cotangent
    /// evenly between tied maxima.
    ///
    /// For the *positions* of the maxima use [`argmax`](Tensor::argmax).
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] out of range, [`Error::InvalidArg`] on an empty
    /// axis, [`Error::Unsupported`] on a dtype without an order (e.g.
    /// [`Bool`](crate::DType::Bool)).
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1.0f32, 5.0, 3.0, 4.0], [2, 2], &Device::Cpu)?;
    /// assert_eq!(x.max(1)?.to_vec::<f32>()?, vec![5.0, 4.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn max(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "max";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_reduce(OP, ReduceOp::Max, self, ax, false)
    }

    /// Maximum over `axis`, keeping it at size 1.
    ///
    /// # Errors
    /// As [`max`](Tensor::max).
    pub fn max_keepdim(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "max_keepdim";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_reduce(OP, ReduceOp::Max, self, ax, true)
    }

    /// Maximum over every element, as a rank-0 scalar.
    ///
    /// # Errors
    /// As [`max`](Tensor::max) (an empty tensor is [`Error::InvalidArg`]).
    pub fn max_all(&self) -> Result<Tensor> {
        fold_all("max_all", ReduceOp::Max, self)
    }

    /// Minimum over `axis`, dropping it. The backward splits the cotangent
    /// evenly between tied minima.
    ///
    /// # Errors
    /// As [`max`](Tensor::max).
    pub fn min(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "min";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_reduce(OP, ReduceOp::Min, self, ax, false)
    }

    /// Minimum over `axis`, keeping it at size 1.
    ///
    /// # Errors
    /// As [`max`](Tensor::max).
    pub fn min_keepdim(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "min_keepdim";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_reduce(OP, ReduceOp::Min, self, ax, true)
    }

    /// Minimum over every element, as a rank-0 scalar.
    ///
    /// # Errors
    /// As [`max`](Tensor::max).
    pub fn min_all(&self) -> Result<Tensor> {
        fold_all("min_all", ReduceOp::Min, self)
    }

    // ---- prod --------------------------------------------------------

    /// Product over `axis`, dropping it.
    ///
    /// The elements are multiplied in order, and a running product that
    /// overflows or underflows on the way is not recovered by later ones. It is
    /// kept in the dtype of the tensor, or for `F16` and `BF16` in
    /// [`F64`](crate::DType::F64) on the CPU and in [`F32`](crate::DType::F32)
    /// elsewhere. The result has to fit the dtype all the same: a few dozen
    /// random elements around 1 in size often multiply to less than `6e-8`,
    /// which `F16` rounds to zero.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] out of range, [`Error::InvalidArg`] on an empty
    /// axis (see the module docs), [`Error::Unsupported`] on a dtype without
    /// arithmetic, on CUDA, which has no kernel for it, or for
    /// [`I64`](crate::DType::I64) on WGPU.
    ///
    /// # Gradient
    /// `∂∏/∂xᵢ = ∏_{j≠i} xⱼ`, the leave-one-out product — finite everywhere,
    /// including on a line containing a zero, where it is the product of the
    /// other elements at that one position and zero elsewhere. On the CPU it is
    /// also right where the product of the whole line, or of a part of it,
    /// overflows or underflows. On any other device it is derived from the
    /// product of the non-zero elements, and is only right where that is in the
    /// range of [`F32`](crate::DType::F32).
    ///
    /// That care costs time on the CPU where it is needed: the gradient of a
    /// line that has a product of a part of it outside the range of an `f64`,
    /// as thousands of random elements usually do, takes tens of times longer
    /// than that of any other.
    ///
    /// Under [`with_create_graph`](crate::BackwardOptions::with_create_graph)
    /// it is differentiable on the CPU only. On any other device that backward
    /// pass is an [`Error::Unsupported`], and so is a transform in
    /// [`func`](crate::func) that needs the gradient traced: one of second
    /// order, [`func::jvp`](crate::func::jvp), or any whose function uses
    /// trainable parameters. Move the operand
    /// first, `x.to_device(&Device::Cpu)?.prod(axis)?`, which gradients of every
    /// order flow back through.
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2], &Device::Cpu)?;
    /// assert_eq!(x.prod(1)?.to_vec::<f32>()?, vec![2.0, 12.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn prod(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "prod";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_prod(OP, self, ax, false)
    }

    /// Product over `axis`, keeping it at size 1.
    ///
    /// # Errors
    /// As [`prod`](Tensor::prod).
    pub fn prod_keepdim(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "prod_keepdim";
        let ax = self.shape().resolve_axis(axis, OP)?;
        axis_prod(OP, self, ax, true)
    }

    /// Product of every element, as a rank-0 scalar. On the CPU the running
    /// product is kept in [`F64`](crate::DType::F64) for every float dtype. Other
    /// devices reduce one axis after the other.
    ///
    /// # Errors
    /// As [`prod`](Tensor::prod) (an empty tensor is [`Error::InvalidArg`]).
    pub fn prod_all(&self) -> Result<Tensor> {
        const OP: &str = "prod_all";
        if self.device() == Device::Cpu && self.dtype().is_float() {
            require_non_empty_all(OP, self)?;
            return wide_prod(OP, &self.reshape([self.num_elements()])?, 0, false);
        }
        fold_all(OP, ReduceOp::Prod, self)
    }

    // ---- var / std -------------------------------------------------------

    /// Variance over `axis` with **`correction = 1`** (Bessel's correction —
    /// `PyTorch`'s default), dropping the axis.
    ///
    /// Float-only, and the axis must hold at least two elements: with
    /// `correction = 1` a single sample has no unbiased variance, and this
    /// returns a structured error instead of `NaN`.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] out of range, [`Error::Unsupported`] on a
    /// non-float dtype, [`Error::InvalidArg`] if the axis holds fewer than two
    /// elements.
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [4], &Device::Cpu)?;
    /// // mean 2.5, Σ(x−x̄)² = 5, divided by n−1 = 3.
    /// assert!((x.var(0)?.item()? - 5.0 / 3.0).abs() < 1e-6);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn var(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "var";
        let ax = self.shape().resolve_axis(axis, OP)?;
        widened(self, |x| variance(OP, x, ax, false))
    }

    /// Variance over `axis` (`correction = 1`), keeping the axis at size 1.
    ///
    /// # Errors
    /// As [`var`](Tensor::var).
    pub fn var_keepdim(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "var_keepdim";
        let ax = self.shape().resolve_axis(axis, OP)?;
        widened(self, |x| variance(OP, x, ax, true))
    }

    /// Variance of every element (`correction = 1`), as a rank-0 scalar.
    ///
    /// # Errors
    /// As [`var`](Tensor::var) (fewer than two elements is
    /// [`Error::InvalidArg`]).
    pub fn var_all(&self) -> Result<Tensor> {
        widened(self, |x| variance_all("var_all", x))
    }

    /// Standard deviation over `axis` (`correction = 1`), dropping the axis —
    /// the square root of [`var`](Tensor::var). The gradient of a constant
    /// line is zero.
    ///
    /// # Errors
    /// As [`var`](Tensor::var).
    pub fn std(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "std";
        let ax = self.shape().resolve_axis(axis, OP)?;
        widened(self, |x| root(OP, &variance(OP, x, ax, false)?, 2.0))
    }

    /// Standard deviation over `axis` (`correction = 1`), keeping the axis at
    /// size 1.
    ///
    /// # Errors
    /// As [`var`](Tensor::var).
    pub fn std_keepdim(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "std_keepdim";
        let ax = self.shape().resolve_axis(axis, OP)?;
        widened(self, |x| root(OP, &variance(OP, x, ax, true)?, 2.0))
    }

    /// Standard deviation of every element (`correction = 1`), as a rank-0
    /// scalar.
    ///
    /// # Errors
    /// As [`var`](Tensor::var).
    pub fn std_all(&self) -> Result<Tensor> {
        const OP: &str = "std_all";
        widened(self, |x| root(OP, &variance_all(OP, x)?, 2.0))
    }

    // ---- softmax ---------------------------------------------------------

    /// Softmax over `axis`: `exp(xᵢ − max x) / Σ exp(x − max x)`.
    ///
    /// Numerically stable by construction (the max shift cannot overflow) and
    /// **mask-aware**: a line that is entirely `-inf` — the fully-masked
    /// attention row — produces zeros rather than `NaN`.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] out of range, [`Error::InvalidArg`] on an empty
    /// axis, [`Error::Unsupported`] on a non-float dtype.
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1.0f32, 1.0, 1.0, 1.0], [2, 2], &Device::Cpu)?;
    /// assert_eq!(x.softmax(-1)?.to_vec::<f32>()?, vec![0.5, 0.5, 0.5, 0.5]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn softmax(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "softmax";
        let ax = self.shape().resolve_axis(axis, OP)?;
        require_float(OP, self)?;
        require_non_empty(OP, self, ax)?;
        let Some(out) = try_fused_softmax(self, ax)? else {
            if is_reduced(self) && ax + 1 != self.rank() {
                return over_last_axis(self, ax, Tensor::softmax);
            }
            return widened(self, |x| composed_softmax(OP, x, ax));
        };
        let y = out.clone();
        Ok(record(OP, out, &[self], |_| {
            let y = Saved::for_wide_output(self, &y);
            move |ctx, g| {
                let operands = [g, &y.get(ctx)];
                let dx = widened_rows(g.dims()[ax], operands, |[g, x]| {
                    let y = y.wide_output(ctx, || x.softmax(-1))?;
                    softmax_backward(&g, &y, g.rank() - 1)
                })?;
                Ok(vec![Some(dx)])
            }
        }))
    }

    /// Log-softmax over `axis`: `(xᵢ − max x) − ln Σ exp(x − max x)`.
    ///
    /// The stable spelling — never `ln(softmax(x))`, which loses precision in
    /// the tail. A fully-masked (`-inf`) line yields `-inf`, the logarithm of
    /// the zeros [`softmax`](Tensor::softmax) gives for the same input.
    ///
    /// # Errors
    /// As [`softmax`](Tensor::softmax).
    pub fn log_softmax(&self, axis: isize) -> Result<Tensor> {
        const OP: &str = "log_softmax";
        let ax = self.shape().resolve_axis(axis, OP)?;
        if !is_reduced(self) {
            let (z, _e, denom) = softmax_parts(OP, self, ax)?;
            return z.sub(&denom.ln()?);
        }
        require_non_empty(OP, self, ax)?;
        if ax + 1 != self.rank() {
            return over_last_axis(self, ax, Tensor::log_softmax);
        }
        let width = self.dims()[ax];
        let out = widened_rows(width, [&self.detach()], |[x]| x.log_softmax(-1))?;
        Ok(record(OP, out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| {
                let dx = widened_rows(width, [g, &x.get(ctx)], |[g, x]| {
                    g.sub(&x.softmax(-1)?.mul(&g.sum_keepdim(-1)?)?)
                })?;
                Ok(vec![Some(dx)])
            }
        }))
    }

    // ---- logsumexp -------------------------------------------------------

    /// `ln Σ exp(x)` over `axis`, dropping it: `torch.logsumexp`.
    ///
    /// Computed as `m + ln Σ exp(x − m)` with the maximum `m`, so it overflows
    /// only where its result does. A line of `-inf` gives `-inf`, one with a
    /// `+inf` gives `+inf`, and a NaN gives NaN. The gradient is the
    /// [`softmax`](Tensor::softmax), which for a line of `-inf` is zero.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] out of range, [`Error::InvalidArg`] on an empty
    /// axis (where `PyTorch` returns `-inf`), [`Error::Unsupported`] on a
    /// non-float dtype.
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![1000.0f64, 1000.0], [1, 2], &Device::Cpu)?;
    /// let total = x.logsumexp(1)?.to_vec::<f64>()?;
    /// assert!((total[0] - (1000.0 + 2f64.ln())).abs() < 1e-12);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn logsumexp(&self, axis: isize) -> Result<Tensor> {
        self.logsumexp_impl("logsumexp", axis, false)
    }

    /// [`logsumexp`](Tensor::logsumexp) keeping the reduced axis at size 1.
    ///
    /// # Errors
    /// As [`logsumexp`](Tensor::logsumexp).
    pub fn logsumexp_keepdim(&self, axis: isize) -> Result<Tensor> {
        self.logsumexp_impl("logsumexp_keepdim", axis, true)
    }

    fn logsumexp_impl(&self, op: &'static str, axis: isize, keepdim: bool) -> Result<Tensor> {
        let ax = self.shape().resolve_axis(axis, op)?;
        require_float(op, self)?;
        require_non_empty(op, self, ax)?;
        let axis = ax as isize;
        let out = widened(&self.detach(), |x| {
            let peak = x.max_keepdim(axis)?;
            // An infinite maximum is the answer already, and no use as a shift.
            let finite = peak.abs()?.lt(&peak.full_like(f64::INFINITY)?)?;
            let shift = finite.where_cond(&peak, &peak.zeros_like()?)?;
            let total = x.sub(&shift)?.exp()?.sum_keepdim(axis)?;
            total.ln()?.add(&shift)
        });
        let out = out.map_err(|e| e.with_op(op))?;
        let out = if keepdim { out } else { out.squeeze(axis)? };
        Ok(record(op, out, &[self], |_| {
            let x = Saved::input(0, self);
            move |ctx, g| {
                let x = x.get(ctx);
                let g = if keepdim {
                    g.clone()
                } else {
                    g.unsqueeze(axis)?
                };
                // By way of the last axis, where softmax has a kernel and a
                // reduced dtype can be computed a few rows at a time.
                let x = x.transpose(axis, -1)?.contiguous()?;
                let g = g.transpose(axis, -1)?.broadcast_to(x.dims())?;
                let width = x.dims()[x.rank() - 1];
                let dx = widened_rows(width, [&g, &x], |[g, x]| x.softmax(-1)?.mul(&g))?;
                Ok(vec![Some(dx.transpose(axis, -1)?.contiguous()?)])
            }
        }))
    }

    // ---- norm --------------------------------------------------------

    /// The `p`-norm over `axis`, dropping it: `(Σ|x|ᵖ)^(1/p)` (`p = 2.0` is
    /// the Euclidean/L2 norm the crate's own `RMSNorm` and a manual RoPE need
    /// most).
    ///
    /// Composed from ops the engine already differentiates. The gradient of a
    /// line of zeros is zero, the subgradient `PyTorch` picks too.
    /// `p == 1` is [`abs`](Tensor::abs) + [`sum`](Tensor::sum) and `p == 2` is
    /// [`mul`](Tensor::mul) + `sum` + a square root — both available
    /// on every backend. Any other `p` goes through [`pow`](Tensor::pow),
    /// which CUDA has no kernel for.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] out of range, [`Error::InvalidArg`] on an empty
    /// axis or a `p` that is not finite and positive (there is no `p = ∞`
    /// spelling — use [`max`](Tensor::max) over [`abs`](Tensor::abs)),
    /// [`Error::Unsupported`] on a non-float dtype, or — for a `p` other than
    /// `1` or `2`, which route through [`pow`](Tensor::pow) — on CUDA.
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    /// let x = Tensor::from_vec(vec![3.0f32, 4.0], [2], &Device::Cpu)?;
    /// assert!((x.norm(0, 2.0)?.item()? - 5.0).abs() < 1e-6);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn norm(&self, axis: isize, p: f64) -> Result<Tensor> {
        const OP: &str = "norm";
        self.norm_impl(OP, axis, p, false)
    }

    /// The `p`-norm over `axis`, keeping it at size 1.
    ///
    /// # Errors
    /// As [`norm`](Tensor::norm).
    pub fn norm_keepdim(&self, axis: isize, p: f64) -> Result<Tensor> {
        const OP: &str = "norm_keepdim";
        self.norm_impl(OP, axis, p, true)
    }

    /// The `p`-norm over every element, as a rank-0 scalar — the third
    /// spelling this module promises for every value reduction.
    ///
    /// Flattening first and reducing the one axis is what makes this the
    /// *whole-tensor* norm rather than a fold of per-axis norms: `‖x‖ₚ` over
    /// all elements is `(Σ|xᵢ|ᵖ)^(1/p)`, and folding `norm` axis by axis
    /// would raise the intermediate sums to `1/p` in between.
    ///
    /// # Errors
    /// As [`norm`](Tensor::norm) (an empty tensor is [`Error::InvalidArg`]).
    pub fn norm_all(&self, p: f64) -> Result<Tensor> {
        const OP: &str = "norm_all";
        let flat = self.reshape([self.num_elements()])?;
        flat.norm_impl(OP, 0, p, false)
    }

    fn norm_impl(&self, op: &'static str, axis: isize, p: f64, keepdim: bool) -> Result<Tensor> {
        let ax = self.shape().resolve_axis(axis, op)?;
        require_float(op, self)?;
        // `p` must be finite as well as positive. `p = ∞` would otherwise
        // sail through: `|x|^∞ ∈ {0, 1, ∞}` and the outer exponent is
        // `1/∞ = 0`, and `powf(_, 0) = 1`, so the max-norm spelling people
        // reach for would silently return all ones with a zero gradient.
        if !p.is_finite() || p <= 0.0 {
            return Err(Error::InvalidArg {
                op,
                msg: format!("norm requires a finite p > 0, got {p}"),
            });
        }
        require_non_empty(op, self, ax)?;
        // `p == 1` and `p == 2` are almost every call, and neither needs
        // `pow` — which CUDA has no kernel for, and would make `norm` unusable
        // there for the two exponents people actually ask for.
        // `x * x` is also a shorter and no less accurate route to `|x|²` than
        // an `abs` plus a `powf` round trip.
        let reduce_axis = |t: &Tensor| {
            if keepdim {
                t.sum_keepdim(ax as isize)
            } else {
                t.sum(ax as isize)
            }
        };
        // The powers are what outgrow a narrow dtype, not the norm itself.
        widened(self, |x| {
            if p == 1.0 {
                reduce_axis(&x.abs()?)
            } else if p == 2.0 {
                root(op, &reduce_axis(&x.mul(x)?)?, p)
            } else {
                root(op, &reduce_axis(&x.abs()?.pow(p)?)?, p)
            }
        })
    }

    // ---- argmax / argmin -------------------------------------------------

    /// Positions of the maxima along `axis` as an [`I64`](crate::DType::I64)
    /// tensor, dropping the axis. The **first** occurrence wins a tie.
    ///
    /// Not differentiable — an index has no gradient — so it never enters the
    /// autograd graph. There is no `_all` spelling: flatten first
    /// (`x.reshape([x.num_elements()])?.argmax(0)`).
    ///
    /// `NaN` orders **above** every number, so a line containing one selects
    /// it (the first, on ties) — the only index that agrees with
    /// [`max`](Tensor::max), which propagates `NaN`.
    ///
    /// # Errors
    /// [`Error::InvalidAxis`] out of range, [`Error::InvalidArg`] on an empty
    /// axis, [`Error::Unsupported`] on a dtype without an order.
    ///
    /// ```
    /// use rstorch::{DType, Device, Tensor};
    /// let x = Tensor::from_vec(vec![1.0f32, 5.0, 3.0, 4.0], [2, 2], &Device::Cpu)?;
    /// let idx = x.argmax(1)?;
    /// assert_eq!(idx.dtype(), DType::I64);
    /// assert_eq!(idx.to_vec::<i64>()?, vec![1, 1]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn argmax(&self, axis: isize) -> Result<Tensor> {
        arg_reduce("argmax", ArgReduceOp::ArgMax, self, axis, false)
    }

    /// Positions of the maxima along `axis`, keeping the axis at size 1 — the
    /// shape [`gather`](Tensor::gather) wants.
    ///
    /// # Errors
    /// As [`argmax`](Tensor::argmax).
    pub fn argmax_keepdim(&self, axis: isize) -> Result<Tensor> {
        arg_reduce("argmax_keepdim", ArgReduceOp::ArgMax, self, axis, true)
    }

    /// Positions of the minima along `axis` as an [`I64`](crate::DType::I64)
    /// tensor, dropping the axis. The **first** occurrence wins a tie.
    ///
    /// `NaN` orders **above** every number here too, so a line containing one
    /// selects it rather than the smallest finite element — again agreeing
    /// with [`min`](Tensor::min), which propagates `NaN`.
    ///
    /// # Errors
    /// As [`argmax`](Tensor::argmax).
    pub fn argmin(&self, axis: isize) -> Result<Tensor> {
        arg_reduce("argmin", ArgReduceOp::ArgMin, self, axis, false)
    }

    /// Positions of the minima along `axis`, keeping the axis at size 1.
    ///
    /// # Errors
    /// As [`argmax`](Tensor::argmax).
    pub fn argmin_keepdim(&self, axis: isize) -> Result<Tensor> {
        arg_reduce("argmin_keepdim", ArgReduceOp::ArgMin, self, axis, true)
    }
}

#[cfg(test)]
mod tests;
