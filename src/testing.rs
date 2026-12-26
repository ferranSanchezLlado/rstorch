//! Test utilities shared by the crate and its fixture suite.
//!
//! [`check_grad`] is a finite-difference gradient checker for scalar
//! objectives. The module is public behind the `testing` feature so downstream
//! projects can reuse it, but it is not part of the stable runtime API.

use crate::autograd::BackwardOptions;
use crate::backend::dispatch;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::storage::CpuStorage;
use crate::tensor::Tensor;

#[cfg(feature = "testing")]
use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
#[cfg(feature = "testing")]
use std::sync::atomic::{AtomicUsize, Ordering};

/// A [`System`]-backed allocator that feeds [`allocation_stats`].
///
/// The library never installs it: a program has exactly one global allocator,
/// and that choice belongs to the final binary. A test binary that wants the
/// counters declares it itself; without that, every counter stays at zero.
///
/// ```
/// use rstorch::testing::{CountingAllocator, allocation_stats};
///
/// #[global_allocator]
/// static ALLOCATOR: CountingAllocator = CountingAllocator;
///
/// let before = allocation_stats().allocations;
/// let values = vec![1u8; 64];
/// assert!(allocation_stats().allocations > before);
/// # drop(values);
/// ```
#[cfg(feature = "testing")]
#[derive(Clone, Copy, Debug, Default)]
pub struct CountingAllocator;

#[cfg(feature = "testing")]
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "testing")]
static DEALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "testing")]
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "testing")]
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "testing")]
// SAFETY: every method forwards to `System` unchanged and only updates atomic
// counters around the call, so `System`'s guarantees carry over.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        // SAFETY: delegated unchanged to the process allocator.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        // SAFETY: delegated unchanged to the process allocator.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        // SAFETY: delegated unchanged to the process allocator.
        unsafe { System.dealloc(ptr, layout) };
        DEALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        // SAFETY: delegated unchanged to the process allocator.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            // One atomic adjustment by the difference: a load and a separate
            // store would drop whatever another thread recorded in between.
            if new_size >= layout.size() {
                record_alloc(new_size - layout.size());
            } else {
                ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

#[cfg(feature = "testing")]
fn record_alloc(size: usize) {
    ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    let live = LIVE_BYTES.fetch_add(size, Ordering::Relaxed) + size;
    update_peak(live);
}

#[cfg(feature = "testing")]
fn update_peak(live: usize) {
    let mut peak = PEAK_BYTES.load(Ordering::Relaxed);
    while live > peak {
        match PEAK_BYTES.compare_exchange_weak(peak, live, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => peak = next,
        }
    }
}

/// Allocation counters collected by [`CountingAllocator`].
#[cfg(feature = "testing")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocationStats {
    /// Successful allocation and reallocation calls.
    pub allocations: usize,
    /// Successful deallocation calls.
    pub deallocations: usize,
    /// Bytes currently live.
    pub live_bytes: usize,
    /// Maximum live bytes observed since the last reset.
    pub peak_bytes: usize,
}

/// Reset allocation counters and preserve the bytes that were already live.
#[cfg(feature = "testing")]
pub fn reset_allocation_stats() -> AllocationStats {
    let live = LIVE_BYTES.load(Ordering::Relaxed);
    let previous_peak = PEAK_BYTES.swap(live, Ordering::Relaxed);
    AllocationStats {
        allocations: ALLOCATIONS.swap(0, Ordering::Relaxed),
        deallocations: DEALLOCATIONS.swap(0, Ordering::Relaxed),
        live_bytes: live,
        peak_bytes: previous_peak,
    }
}

/// Read allocation counters without resetting them.
#[cfg(feature = "testing")]
pub fn allocation_stats() -> AllocationStats {
    AllocationStats {
        allocations: ALLOCATIONS.load(Ordering::Relaxed),
        deallocations: DEALLOCATIONS.load(Ordering::Relaxed),
        live_bytes: LIVE_BYTES.load(Ordering::Relaxed),
        peak_bytes: PEAK_BYTES.load(Ordering::Relaxed),
    }
}

/// Slack over the single-evaluation roundoff bound `ε·|f| / h` allowed by the
/// noise floor (see [`check_grad`]). One evaluation of `f` rounds once, but the
/// arithmetic *inside* it rounds too, and a differencing chain amplifies that;
/// measured across the crate's op suites the worst case sits under 10× the
/// single-evaluation bound, so 32× is a ~3× margin.
const ROUNDOFF_SLACK: f64 = 32.0;

/// The relative spacing of `dtype` — the largest relative error one rounding
/// of a value of that dtype can introduce.
fn dtype_epsilon(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => f64::from(half::f16::EPSILON),
        DType::BF16 => f64::from(half::bf16::EPSILON),
        DType::F32 => f64::from(f32::EPSILON),
        DType::F64 => f64::EPSILON,
        // Only reachable through a non-float objective, which cannot be
        // differentiated at all; treat it as exact.
        DType::I64 | DType::Bool => 0.0,
    }
}

/// Read a tensor's elements in row-major logical order as `f64`, whatever its
/// dtype (the dtype-agnostic bulk sibling of [`Tensor::item`]).
fn to_f64_vec(t: &Tensor) -> Result<Vec<f64>> {
    let host = dispatch::backend(t.device()).transfer_out(t.ready_view()?)?;
    Ok(match &host {
        CpuStorage::F16(a) => a.iter().map(|v| v.to_f64()).collect(),
        CpuStorage::BF16(a) => a.iter().map(|v| v.to_f64()).collect(),
        CpuStorage::F32(a) => a.iter().map(|&v| v as f64).collect(),
        CpuStorage::F64(a) => a.to_vec(),
        CpuStorage::I64(a) => a.iter().map(|&v| v as f64).collect(),
        CpuStorage::Bool(a) => a.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect(),
    })
}

/// The inverse of [`to_f64_vec`]: a contiguous tensor with `like`'s shape,
/// float dtype and device, holding `values` narrowed to that dtype.
fn from_f64_vec(values: &[f64], like: &Tensor) -> Result<Tensor> {
    let dims = like.dims().to_vec();
    let device = like.device();
    match like.dtype() {
        DType::F16 => Tensor::from_vec(
            values.iter().map(|&v| half::f16::from_f64(v)).collect(),
            dims,
            &device,
        ),
        DType::BF16 => Tensor::from_vec(
            values.iter().map(|&v| half::bf16::from_f64(v)).collect(),
            dims,
            &device,
        ),
        DType::F32 => Tensor::from_vec(values.iter().map(|&v| v as f32).collect(), dims, &device),
        DType::F64 => Tensor::from_vec(values.to_vec(), dims, &device),
        other => Err(Error::InvalidArg {
            op: "check_grad",
            msg: format!("cannot perturb a {other} tensor: only float inputs have gradients"),
        }),
    }
}

/// Check the analytic gradients of `f` at `inputs` against central finite
/// differences.
///
/// `f` maps the input tensors to a **single-element** output. Each input is
/// wrapped in a fresh [`Tensor::traced`] leaf, `f` is run once on those leaves
/// and differentiated with [`Tensor::backward`]; then, for every element of
/// every float input, the element is perturbed by `±eps` and the numeric
/// gradient `(f(x+eps) − f(x−eps)) / (x₊ − x₋)` is compared to the analytic
/// one.
///
/// The denominator is the **realized** difference of the two perturbed values
/// read back out of the tensor, not `2·eps`, so a perturbation that rounds
/// under the input's dtype still divides by what actually changed.
///
/// An element passes when its absolute **or** relative error is within `tol`
/// (relative to the larger of the two magnitudes) — the usual "is-close" rule,
/// so one `tol` serves both tiny and large gradients. Non-float inputs are
/// skipped: they carry no gradient. An input the analytic pass produced no
/// gradient for is checked against zero rather than ignored.
///
/// # The roundoff-noise floor
///
/// A central difference cannot be more accurate than the values it differences.
/// `f` is evaluated in the objective's own dtype, so it is known only to about
/// `ε·|f|`, and dividing by a step of `h` inflates that to `ε·|f| / h` in the
/// derivative — for an `f32` objective of magnitude 100 stepped by `1e-3`, some
/// `6e-3` of unavoidable noise. `tol` is therefore widened by that floor (times
/// a small slack for the rounding inside `f` itself): below it a disagreement
/// carries no information about the backward formula. Tighten a check by
/// raising `eps` — the floor shrinks with `1 / eps` — or by moving the
/// objective to a wider dtype, not by lowering `tol` past the noise.
///
/// # Errors
///
/// [`Error::InvalidArg`] (`op: "check_grad"`) for a non-positive `eps`, a
/// negative `tol`, an output that is not a single element, an analytic
/// gradient whose shape disagrees with its input, or the first element whose
/// error exceeds `tol` (the message names the input index, the flat element
/// index, and both values). Anything `f`, [`Tensor::traced`] or
/// [`Tensor::backward`] reports is propagated unchanged.
pub fn check_grad<F>(f: F, inputs: &[Tensor], eps: f64, tol: f64) -> Result<()>
where
    F: Fn(&[Tensor]) -> Result<Tensor>,
{
    if !(eps.is_finite() && eps > 0.0) {
        return Err(Error::InvalidArg {
            op: "check_grad",
            msg: format!("eps must be finite and positive, got {eps}"),
        });
    }
    if !(tol.is_finite() && tol >= 0.0) {
        return Err(Error::InvalidArg {
            op: "check_grad",
            msg: format!("tol must be finite and non-negative, got {tol}"),
        });
    }

    // --- analytic pass: trace every float input, differentiate once --------
    let traced: Vec<Tensor> = inputs
        .iter()
        .map(|t| {
            if t.dtype().is_float() {
                t.traced()
            } else {
                Ok(t.clone())
            }
        })
        .collect::<Result<_>>()?;
    let out = f(&traced)?;
    if out.num_elements() != 1 {
        return Err(Error::InvalidArg {
            op: "check_grad",
            msg: format!(
                "f must produce a single-element tensor, got shape {}",
                out.shape()
            ),
        });
    }
    let out_dtype = out.dtype();
    let epsilon = dtype_epsilon(out_dtype);
    let grads = out.backward()?;

    // --- numeric pass: one central difference per input element ------------
    for (i, input) in inputs.iter().enumerate() {
        if !input.dtype().is_float() {
            continue;
        }
        let base = to_f64_vec(input)?;
        // A traced input that never reached the output has an all-zero
        // gradient; checking against zero is stricter than skipping it.
        let analytic = match grads.wrt_input(&traced[i]) {
            Ok(g) => to_f64_vec(&g)?,
            Err(_) => vec![0.0; base.len()],
        };
        if analytic.len() != base.len() {
            return Err(Error::InvalidArg {
                op: "check_grad",
                msg: format!(
                    "input {i}: gradient has {} elements but the input has {}",
                    analytic.len(),
                    base.len()
                ),
            });
        }

        let mut probe: Vec<Tensor> = inputs.to_vec();
        for j in 0..base.len() {
            let mut shifted = base.clone();

            shifted[j] = base[j] + eps;
            let plus = from_f64_vec(&shifted, input)?;
            let x_plus = to_f64_vec(&plus)?[j];
            probe[i] = plus;
            let f_plus = f(&probe)?.item()?;

            shifted[j] = base[j] - eps;
            let minus = from_f64_vec(&shifted, input)?;
            let x_minus = to_f64_vec(&minus)?[j];
            probe[i] = minus;
            let f_minus = f(&probe)?.item()?;

            let denominator = x_plus - x_minus;
            if denominator == 0.0 {
                return Err(Error::InvalidArg {
                    op: "check_grad",
                    msg: format!(
                        "input {i} element {j}: eps {eps} vanishes under {} \
                         (perturbing {} changed nothing)",
                        input.dtype(),
                        base[j]
                    ),
                });
            }
            let numeric = (f_plus - f_minus) / denominator;

            let absolute = (analytic[j] - numeric).abs();
            let scale = analytic[j].abs().max(numeric.abs());
            let relative = if scale > 0.0 { absolute / scale } else { 0.0 };
            // The roundoff-noise floor of a central difference: `f` is only
            // known to `ε·|f|`, and dividing by a step of `h` inflates that to
            // `ε·|f| / h` in the derivative. Below it, a disagreement says
            // nothing about the backward formula.
            let floor =
                ROUNDOFF_SLACK * epsilon * f_plus.abs().max(f_minus.abs()) / denominator.abs();
            if absolute > tol + floor && relative > tol {
                return Err(Error::InvalidArg {
                    op: "check_grad",
                    msg: format!(
                        "input {i} element {j}: analytic {} vs numeric {} \
                         (absolute error {absolute:e}, relative error \
                         {relative:e}, tol {tol:e}, {} noise floor {floor:e})",
                        analytic[j], numeric, out_dtype
                    ),
                });
            }
        }
    }
    Ok(())
}

/// [`check_grad`] one order up: check the second derivatives of `f` at `inputs`
/// against central finite differences of its first ones.
///
/// `f` may have an output of any shape. The function that is checked is a fixed
/// weighted sum of all its first-order gradients, computed by a backward pass
/// that [creates a graph](crate::BackwardOptions::with_create_graph). Those
/// gradients are first compared with the ordinary ones, since a rule may take
/// a different route to them. `eps` and
/// `tol` are as for [`check_grad`], and `F64` inputs are advisable, since the
/// noise of the first derivative adds to that of the difference.
///
/// # Errors
///
/// As [`check_grad`], and [`Error::InvalidArg`] (`op: "check_second_grad"`) if
/// the two kinds of first-order gradient differ by more than `tol`.
pub fn check_second_grad<F>(f: F, inputs: &[Tensor], eps: f64, tol: f64) -> Result<()>
where
    F: Fn(&[Tensor]) -> Result<Tensor>,
{
    /// Weights with no symmetry for an error to hide behind.
    fn weights(like: &Tensor, phase: f64) -> Result<Tensor> {
        let values: Vec<f64> = (0..like.num_elements())
            .map(|i| (1.3 * i as f64 + phase).cos() + 0.4)
            .collect();
        from_f64_vec(&values, like)
    }
    let create_graph = BackwardOptions::new().with_create_graph(true);
    let mut traced = inputs.to_vec();
    for input in traced.iter_mut().filter(|t| t.dtype().is_float()) {
        *input = input.traced()?;
    }
    let y = f(&traced)?;
    let (plain, recorded) = (y.backward()?, y.backward_with(&create_graph)?);
    for (i, input) in traced.iter().enumerate() {
        let (Ok(plain), Ok(recorded)) = (plain.wrt_input(input), recorded.wrt_input(input)) else {
            continue;
        };
        let (plain, recorded) = (to_f64_vec(&plain)?, to_f64_vec(&recorded)?);
        for (j, (p, r)) in plain.iter().zip(&recorded).enumerate() {
            let agree = p == r || (p - r).abs() <= tol * p.abs().max(1.0);
            if !agree {
                return Err(Error::InvalidArg {
                    op: "check_second_grad",
                    msg: format!(
                        "input {i} element {j}: the gradient is {p}, but {r} when a graph is \
                         created"
                    ),
                });
            }
        }
    }
    let weighted_gradients = |inputs: &[Tensor]| -> Result<Tensor> {
        // Already traced by the analytic pass of `check_grad`, not by the
        // numeric one.
        let traced = inputs
            .iter()
            .map(|t| match t.node() {
                None if t.dtype().is_float() => t.traced(),
                _ => Ok(t.clone()),
            })
            .collect::<Result<Vec<Tensor>>>()?;
        let y = f(&traced)?;
        let options = create_graph.clone().with_cotangent(weights(&y, 0.2)?);
        let grads = y.backward_with(&options)?;
        // `f` may change the dtype on the way, so the terms need not share one.
        let is_f64 = |t: &Tensor| t.dtype() == DType::F64;
        let wide = if is_f64(&y) || traced.iter().any(is_f64) {
            DType::F64
        } else {
            DType::F32
        };
        let term = |values: Tensor| values.sum_all()?.to_dtype(wide);
        let mut total = Tensor::zeros((), wide, &y.device())?;
        for (i, input) in traced.iter().enumerate() {
            if !input.dtype().is_float() {
                continue;
            }
            // Keeps the total traced when `f` is linear.
            total = total.add(&term(input.mul_scalar(0.0)?)?)?;
            if let Ok(gradient) = grads.wrt_input(input) {
                let weights = weights(&gradient, 1.0 + i as f64)?;
                total = total.add(&term(gradient.mul(&weights)?)?)?;
            }
        }
        Ok(total)
    };
    check_grad(weighted_gradients, inputs, eps, tol)
}

#[cfg(test)]
mod ops;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    const CPU: Device = Device::Cpu;

    fn t(data: &[f32], shape: impl Into<crate::shape::Shape>) -> Tensor {
        Tensor::from_vec(data.to_vec(), shape, &CPU).unwrap()
    }

    #[test]
    fn accepts_a_correct_backward() {
        // sum(x²·w) — both operands, broadcasting, and a reduction.
        let x = t(&[0.5, -1.25, 2.0], [3]);
        let w = t(&[1.5, -0.5, 0.25], [3]);
        check_grad(
            |i| i[0].mul(&i[0])?.mul(&i[1])?.sum_all(),
            &[x, w],
            1e-3,
            1e-3,
        )
        .unwrap();
    }

    #[test]
    fn rejects_a_wrong_backward() {
        // `detach` cuts the gradient: the analytic answer is zero where the
        // numeric one is not.
        let x = t(&[1.0, 2.0], [2]);
        let err = check_grad(
            |i| i[0].mul(&i[0].detach())?.sum_all(),
            std::slice::from_ref(&x),
            1e-3,
            1e-3,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("check_grad"), "{msg}");
        assert!(msg.contains("analytic"), "{msg}");
    }

    #[test]
    fn a_rule_that_is_wrong_only_at_second_order_is_rejected() {
        // Both rules return the right first derivative of x³. One reads a
        // captured copy of x, so its own derivative misses a term.
        let cube = |honest: bool| {
            move |i: &[Tensor]| {
                let captured = i[0].detach();
                Tensor::with_differentiable_gradient(
                    "cube",
                    &captured.pow(3.0)?,
                    &[&i[0]],
                    move |_, inputs, g| {
                        let x = if honest { &inputs[0] } else { &captured };
                        Ok(vec![Some(x.mul(x)?.mul_scalar(3.0)?.mul(g)?)])
                    },
                )
            }
        };
        let x = Tensor::from_vec(vec![0.5f64, -1.25], [2], &CPU).unwrap();
        let inputs = std::slice::from_ref(&x);
        check_second_grad(cube(true), inputs, 1e-4, 1e-6).unwrap();
        check_second_grad(cube(false), inputs, 1e-4, 1e-6).unwrap_err();
    }

    #[test]
    fn a_non_scalar_output_is_rejected() {
        let x = t(&[1.0, 2.0], [2]);
        assert!(matches!(
            check_grad(|i| i[0].mul_scalar(2.0), &[x], 1e-3, 1e-3),
            Err(Error::InvalidArg {
                op: "check_grad",
                ..
            })
        ));
    }

    #[test]
    fn bad_eps_and_tol_are_rejected() {
        let x = t(&[1.0], [1]);
        for (eps, tol) in [(0.0, 1e-3), (-1e-3, 1e-3), (1e-3, -1.0), (f64::NAN, 1e-3)] {
            assert!(matches!(
                check_grad(|i| i[0].sum_all(), std::slice::from_ref(&x), eps, tol),
                Err(Error::InvalidArg {
                    op: "check_grad",
                    ..
                })
            ));
        }
    }

    #[test]
    fn non_float_inputs_are_skipped_not_traced() {
        // An i64 index tensor rides along untouched; only the float input is
        // perturbed and checked.
        let x = t(&[1.0, -2.0, 3.0], [3]);
        let idx = Tensor::from_vec(vec![2i64], [1], &CPU).unwrap();
        check_grad(
            |i| i[0].index_select(0, &i[1])?.sum_all(),
            &[x, idx],
            1e-3,
            1e-3,
        )
        .unwrap();
    }

    #[test]
    fn an_untraceable_objective_is_reported_as_not_traced() {
        let x = t(&[1.0], [1]);
        assert!(matches!(
            check_grad(|i| i[0].detach().sum_all(), &[x], 1e-3, 1e-3),
            Err(Error::NotTraced { .. })
        ));
    }
}
