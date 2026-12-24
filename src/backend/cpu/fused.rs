//! Fused CPU kernels for last-axis softmax, layer normalization, and optimizer
//! updates. Recorded `LayerNorm` additionally returns its normalized values and
//! inverse standard deviations, and accepts them back for its input gradient.
//!
//! Optimizer variants use the multi-output encoding documented on
//! [`BackendOps::fused`](crate::backend::BackendOps::fused).

use super::cpu_storage;
use crate::backend::cpu::acc::{FloatAcc, NumAcc};
use crate::backend::cpu::dispatch::{CpuElement, CpuFloat, dispatch_float};
use crate::backend::cpu::host::{dense_elements, transfer_out};
use crate::backend::{FusedOp, View};
use crate::dtype::{DType, Element};
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::storage::Storage;

/// See [`BackendOps::fused`](crate::backend::BackendOps::fused).
///
/// Operand encoding:
///
/// - `Softmax`: `[x]`, no scalars; normalizes the last axis.
/// - `LayerNorm`: `[x, weight, bias]`, `[eps]`; `weight` and `bias` are
///   rank-one views matching `x`'s last axis. With `save_stats=1`, `y` keeps
///   the input dtype while `xhat` and `inv_std` use its accumulation dtype.
///   Backward accepts reduced `grad`/`weight` with F32 saved statistics.
pub(crate) fn fused(op: FusedOp, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
    match op {
        FusedOp::Softmax => softmax(inputs, scalars).map(|output| vec![output]),
        FusedOp::LayerNorm => layer_norm(inputs, scalars),
        FusedOp::SgdStep | FusedOp::AdamStep => optimizer_step(op, inputs, scalars),
    }
}

fn optimizer_step(op: FusedOp, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
    validate_optimizer_step(op, inputs, scalars)?;
    // The caller still holds these buffers, so the update moves to copies.
    let mut state: Vec<Storage> = inputs[2..]
        .iter()
        .map(|view| Storage::Cpu(transfer_out(*view)))
        .collect();
    let next = run_optimizer_step(op, inputs[0], inputs[1], &mut state, scalars);
    let mut outputs = vec![next];
    outputs.append(&mut state);
    Ok(outputs)
}

/// An `SgdStep` or `AdamStep` that advances `state` where it lies and returns
/// the new parameter.
///
/// `state` holds what [`fused`] takes after the gradient, as contiguous buffers
/// of the parameter's shape. A buffer something else also holds is replaced by
/// an advanced copy, never written to. An error leaves all of them as they were.
pub(crate) fn optimizer_step_in_place(
    op: FusedOp,
    param: View<'_>,
    grad: View<'_>,
    state: &mut Vec<Storage>,
    scalars: &[f64],
) -> Result<Storage> {
    let dense = Layout::contiguous(param.layout().shape().clone())?;
    let mut inputs = vec![param, grad];
    inputs.extend(state.iter().map(|buffer| View::new(buffer, &dense)));
    validate_optimizer_step(op, &inputs, scalars)?;
    Ok(run_optimizer_step(op, param, grad, state, scalars))
}

/// Everything that can fail in an optimizer step, before anything is written.
fn validate_optimizer_step(op: FusedOp, inputs: &[View<'_>], scalars: &[f64]) -> Result<()> {
    if op == FusedOp::AdamStep {
        const OP: &str = "fused_adam_step";
        require_encoding(OP, inputs, 4, scalars, 8)?;
        validate_optimizer_views(OP, inputs, 2)?;
        return crate::optim::validate::adam_scalars(OP, scalars, inputs[0].dtype());
    }
    const OP: &str = "fused_sgd_step";
    if !(inputs.len() == 2 || inputs.len() == 3) || scalars.len() != 3 {
        return invalid_encoding(OP, inputs, scalars, "2 or 3", 3);
    }
    let [lr, momentum, weight_decay] = scalars else {
        unreachable!("arity validated")
    };
    validate_optimizer_views(OP, inputs, 2)?;
    let dtype = inputs[0].dtype();
    crate::optim::validate::sgd_scalars(OP, *lr, *momentum, *weight_decay, dtype)?;
    if inputs.len() == 3 && crate::optim::validate::effective_scalar(*momentum, dtype) == 0.0 {
        return Err(Error::InvalidArg {
            op: OP,
            msg: "a velocity input requires non-zero momentum".to_owned(),
        });
    }
    Ok(())
}

/// Run a validated step. A first momentum step pushes the velocity it starts.
fn run_optimizer_step(
    op: FusedOp,
    param: View<'_>,
    grad: View<'_>,
    state: &mut Vec<Storage>,
    scalars: &[f64],
) -> Storage {
    dispatch_float!(param.dtype(), E => {
        let param = dense_elements(E::slice(cpu_storage(param)), param.layout());
        let grad = dense_elements(E::slice(cpu_storage(grad)), grad.layout());
        let mut buffers = state.iter_mut().map(|buffer| match buffer {
            Storage::Cpu(buffer) => &mut E::acc_slice_mut(buffer)[..param.len()],
            _ => unreachable!("validated to be on the parameter's device"),
        });
        if op == FusedOp::AdamStep {
            let (Some(first), Some(second)) = (buffers.next(), buffers.next()) else {
                unreachable!("arity validated")
            };
            return E::storage(adam_generic::<E>(&param, &grad, first, second, scalars));
        }
        let (next, velocity) = sgd_generic::<E>(&param, &grad, buffers.next(), scalars);
        state.extend(velocity.map(E::acc_storage));
        E::storage(next)
    })
}

/// One SGD step over dense operands: advances a running velocity in place, and
/// returns the new parameter and the velocity a first momentum step starts.
fn sgd_generic<E: CpuFloat>(
    param: &[E],
    grad: &[E],
    velocity: Option<&mut [E::Acc]>,
    scalars: &[f64],
) -> (Vec<E>, Option<Vec<E::Acc>>)
where
    E::Acc: FloatAcc,
{
    let &[lr, momentum, weight_decay] = scalars else {
        unreachable!("arity validated")
    };
    let [lr, momentum, weight_decay] = [lr, momentum, weight_decay].map(E::scalar);
    let decays = weight_decay != E::Acc::ZERO;
    let len = param.len();
    let mut next = vec![E::ZERO; len];

    if momentum == E::Acc::ZERO {
        crate::backend::parallel::for_each_window_mut(
            &mut next,
            1,
            OPTIMIZER_STEP_COST,
            |base, next| {
                let rows = base..base + next.len();
                let operands = param[rows.clone()].iter().zip(&grad[rows]);
                for (slot, (&p, &g)) in next.iter_mut().zip(operands) {
                    let (p, mut g) = (p.to_acc(), g.to_acc());
                    if decays {
                        g = g + p * weight_decay;
                    }
                    *slot = E::from_acc(p - g * lr);
                }
            },
        );
        return (next, None);
    }

    // The first velocity is the gradient itself, not one decayed from zero.
    let running = velocity.is_some();
    let mut started = None;
    let velocity = match velocity {
        Some(velocity) => velocity,
        None => started.insert(vec![E::Acc::ZERO; len]),
    };
    crate::backend::parallel::for_each_row_mut2(
        len,
        (&mut next, 1),
        (velocity, 1),
        OPTIMIZER_STEP_COST,
        |base, next, velocity| {
            // Copies, so that the loop vectorizes: through the captures these
            // could alias the velocities being written.
            let [lr, momentum, weight_decay] = [lr, momentum, weight_decay];
            let rows = base..base + next.len();
            let operands = param[rows.clone()].iter().zip(&grad[rows]);
            for ((slot, v), (&p, &g)) in next.iter_mut().zip(velocity).zip(operands) {
                let (p, mut g) = (p.to_acc(), g.to_acc());
                if decays {
                    g = g + p * weight_decay;
                }
                if running {
                    g = *v * momentum + g;
                }
                *v = g;
                *slot = E::from_acc(p - g * lr);
            }
        },
    );
    (next, started)
}

/// One Adam step over dense operands: advances both moments in place and
/// returns the new parameter.
fn adam_generic<E: CpuFloat>(
    param: &[E],
    grad: &[E],
    first: &mut [E::Acc],
    second: &mut [E::Acc],
    scalars: &[f64],
) -> Vec<E>
where
    E::Acc: FloatAcc,
{
    let &[
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        correction1,
        correction2,
        decoupled,
    ] = scalars
    else {
        unreachable!("arity validated")
    };
    let decays = E::scalar(weight_decay) != E::Acc::ZERO;
    let (coupled, decoupled) = (decays && decoupled != 1.0, decays && decoupled == 1.0);

    let len = param.len();
    let mut next = vec![E::ZERO; len];
    crate::backend::parallel::for_each_row_mut3(
        len,
        (&mut next, 1),
        (first, 1),
        (second, 1),
        OPTIMIZER_STEP_COST,
        |base, next, first, second| {
            // Narrowed here, so that the loop vectorizes: captured, these could
            // alias the moments being written.
            let (keep1, take1) = (E::scalar(beta1), E::scalar(1.0 - beta1));
            let (keep2, take2) = (E::scalar(beta2), E::scalar(1.0 - beta2));
            let (correction1, correction2) = (E::scalar(correction1), E::scalar(correction2));
            let decoupled_scale = E::scalar(1.0 - lr * weight_decay);
            let [lr, eps, weight_decay] = [lr, eps, weight_decay].map(E::scalar);

            let rows = base..base + next.len();
            let operands = param[rows.clone()].iter().zip(&grad[rows]);
            for (((slot, m), v), (&p, &g)) in next.iter_mut().zip(first).zip(second).zip(operands) {
                let (mut p, mut g) = (p.to_acc(), g.to_acc());
                if coupled {
                    g = g + p * weight_decay;
                }
                *m = *m * keep1 + g * take1;
                *v = *v * keep2 + (g * g) * take2;
                let direction = (*m / correction1) / ((*v / correction2).sqrt() + eps);
                if decoupled {
                    p = p * decoupled_scale;
                }
                *slot = E::from_acc(p - direction * lr);
            }
        },
    );
    next
}

/// What one parameter costs in a fused optimizer step, in the work units
/// [`crate::backend::parallel`] budgets in: up to seven streams, and Adam's
/// divisions and square root.
const OPTIMIZER_STEP_COST: usize = 16;

fn softmax(inputs: &[View<'_>], scalars: &[f64]) -> Result<Storage> {
    const OP: &str = "fused_softmax";
    require_encoding(OP, inputs, 1, scalars, 0)?;
    let x = inputs[0];
    require_last_axis(OP, x.layout())?;
    require_float(OP, x)?;
    validate_view(OP, x)?;

    let values = cpu_storage(x);
    if x.dtype() == DType::F32 {
        // The one dtype with a dedicated flat-slice kernel. It takes a strided
        // view as a dense copy, because `softmax_generic` rounds differently
        // and a view has to give the bits its copy does.
        let width = x.layout().dims()[x.layout().rank() - 1];
        let values = dense_elements(f32::slice(values), x.layout());
        return Ok(f32::storage(softmax_dense_f32(&values, width)));
    }
    Ok(dispatch_float!(x.dtype(), E => {
        E::storage(softmax_generic::<E>(E::slice(values), x.layout()))
    }))
}

fn softmax_dense_f32(values: &[f32], width: usize) -> Vec<f32> {
    let mut output = vec![0.0; values.len()];
    // Rows are independent, so windows are whole rows and each row's three
    // passes stay in one task — nothing is reassociated across a split.
    crate::backend::parallel::for_each_window_mut(
        &mut output,
        width,
        ROW_PASS_COST,
        |base, window| {
            let input = &values[base..base + window.len()];
            for (input_row, output_row) in input
                .chunks_exact(width)
                .zip(window.chunks_exact_mut(width))
            {
                let mut peak = f32::NEG_INFINITY;
                let mut has_nan = false;
                for &value in input_row {
                    peak = peak.max(value);
                    has_nan |= value.is_nan();
                }
                if has_nan {
                    output_row.fill(f32::NAN);
                    continue;
                }

                if peak == f32::NEG_INFINITY {
                    continue;
                }

                let mut denominator = 0.0;
                for (output, &value) in output_row.iter_mut().zip(input_row) {
                    let exponent = (value - peak).exp();
                    denominator += exponent;
                    *output = exponent;
                }
                let scale = denominator.recip();
                for value in output_row {
                    *value *= scale;
                }
            }
        },
    );
    output
}

/// Cost estimate for row-normalizing kernels used by the parallel scheduler.
/// Softmax and layer normalization make several passes over each row, and
/// softmax also evaluates `exp`, so they cost more than a simple elementwise
/// operation. The estimate is per element; row-based drivers scale it by the
/// row width.
const ROW_PASS_COST: usize = 32;

/// Softmax of any layout, for every dtype but F32.
fn softmax_generic<E>(values: &[E], layout: &Layout) -> Vec<E>
where
    E: Element,
    E::Acc: FloatAcc,
{
    let width = layout.dims()[layout.rank() - 1];
    let stride = layout.strides()[layout.rank() - 1];
    crate::backend::parallel::build(
        layout.num_elements(),
        E::from_acc(E::Acc::ZERO),
        width,
        ROW_PASS_COST,
        |base, window| {
            // Per task, not per row: the exponent scratch is reused across
            // every row this window owns.
            let mut exponents: Vec<E::Acc> = Vec::with_capacity(width);
            for (row, output_row) in (base / width..).zip(window.chunks_exact_mut(width)) {
                let base = row_base(layout, row);
                let mut peak = E::Acc::NEG_INFINITY;
                for col in 0..width {
                    let value = values[base + col * stride].to_acc();
                    peak = if peak.is_nan() || value.is_nan() {
                        // Match the composed Max reduction's NaN propagation.
                        peak + value
                    } else if value > peak {
                        value
                    } else {
                        peak
                    };
                }

                if peak == E::Acc::NEG_INFINITY {
                    // The buffer arrives zeroed, which is this row's answer.
                    continue;
                }

                exponents.clear();
                let mut denominator = E::Acc::ZERO;
                for col in 0..width {
                    let exponent = (values[base + col * stride].to_acc() - peak).exp();
                    denominator = denominator + exponent;
                    exponents.push(exponent);
                }
                for (slot, &value) in output_row.iter_mut().zip(exponents.iter()) {
                    *slot = E::from_acc(value / denominator);
                }
            }
        },
    )
}

fn layer_norm(inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
    const OP: &str = "fused_layer_norm";
    if inputs.len() == 4 {
        return layer_norm_backward_input(inputs, scalars);
    }
    if inputs.len() != 3 || !(scalars.len() == 1 || scalars.len() == 2) {
        return Err(Error::InvalidArg {
            op: OP,
            msg: format!(
                "expected 3 input(s) and 1 or 2 scalar(s), got {} and {}",
                inputs.len(),
                scalars.len()
            ),
        });
    }
    let [x, weight, bias] = inputs else {
        unreachable!("arity validated")
    };
    require_last_axis(OP, x.layout())?;
    require_float(OP, *x)?;
    require_same_dtype(OP, *x, *weight)?;
    require_same_dtype(OP, *x, *bias)?;
    validate_view(OP, *x)?;
    validate_view(OP, *weight)?;
    validate_view(OP, *bias)?;

    let width = x.layout().dims()[x.layout().rank() - 1];
    for affine in [weight, bias] {
        if affine.layout().rank() != 1 || affine.layout().dims()[0] != width {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: x.layout().shape().clone(),
                rhs: affine.layout().shape().clone(),
            });
        }
    }
    let eps = scalars[0];
    if !(eps.is_finite() && eps > 0.0) {
        return Err(Error::InvalidArg {
            op: OP,
            msg: format!("eps must be finite and positive, got {eps}"),
        });
    }
    let save_stats = match scalars.get(1) {
        None => false,
        Some(&1.0) => true,
        Some(value) => {
            return Err(Error::InvalidArg {
                op: OP,
                msg: format!("save_stats must be encoded as 1, got {value}"),
            });
        }
    };

    let [x_values, weight_values, bias_values] =
        [cpu_storage(*x), cpu_storage(*weight), cpu_storage(*bias)];
    let (output, stats) = dispatch_float!(x.dtype(), E => {
        let (output, stats) = layer_norm_generic::<E>(
            E::slice(x_values),
            x.layout(),
            E::slice(weight_values),
            weight.layout(),
            E::slice(bias_values),
            bias.layout(),
            E::scalar(eps),
            save_stats,
        );
        (
            E::storage(output),
            stats.map(|(xhat, inv_std)| (E::acc_storage(xhat), E::acc_storage(inv_std))),
        )
    });
    let mut outputs = vec![output];
    if let Some((xhat, inv_std)) = stats {
        outputs.push(xhat);
        outputs.push(inv_std);
    }
    Ok(outputs)
}

fn layer_norm_backward_input(inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
    const OP: &str = "fused_layer_norm_backward_input";
    require_encoding(OP, inputs, 4, scalars, 0)?;
    let [g, xhat, inv_std, weight] = inputs else {
        unreachable!("arity validated")
    };
    require_last_axis(OP, g.layout())?;
    require_float(OP, *g)?;
    require_same_dtype(OP, *g, *weight)?;
    let stats_dtype = match g.dtype() {
        DType::F16 | DType::BF16 => DType::F32,
        dtype => dtype,
    };
    for input in [xhat, inv_std] {
        if input.dtype() != stats_dtype {
            return Err(Error::DTypeMismatch {
                op: OP,
                expected: stats_dtype,
                got: input.dtype(),
            });
        }
    }
    for input in [xhat, inv_std, weight] {
        if input.device() != g.device() {
            return Err(Error::DeviceMismatch {
                op: OP,
                expected: g.device(),
                got: input.device(),
            });
        }
    }
    for input in [g, xhat, inv_std, weight] {
        validate_view(OP, *input)?;
    }
    let rank = g.layout().rank();
    let width = g.layout().dims()[rank - 1];
    if xhat.layout().shape() != g.layout().shape()
        || inv_std.layout().rank() != rank
        || inv_std.layout().dims()[..rank - 1] != g.layout().dims()[..rank - 1]
        || inv_std.layout().dims()[rank - 1] != 1
        || weight.layout().rank() != 1
        || weight.layout().dims()[0] != width
    {
        return Err(Error::ShapeMismatch {
            op: OP,
            lhs: g.layout().shape().clone(),
            rhs: xhat.layout().shape().clone(),
        });
    }

    let [g_values, xhat_values, inv_std_values, weight_values] = [
        cpu_storage(*g),
        cpu_storage(*xhat),
        cpu_storage(*inv_std),
        cpu_storage(*weight),
    ];
    let output = dispatch_float!(g.dtype(), E => {
        E::storage(layer_norm_backward_input_generic::<E>(
            E::slice(g_values),
            g.layout(),
            E::acc_slice(xhat_values),
            xhat.layout(),
            E::acc_slice(inv_std_values),
            inv_std.layout(),
            E::slice(weight_values),
            weight.layout(),
        ))
    });
    Ok(vec![output])
}

#[allow(clippy::too_many_arguments)]
fn layer_norm_backward_input_generic<E: Element>(
    gradients: &[E],
    gradient_layout: &Layout,
    xhat: &[E::Acc],
    xhat_layout: &Layout,
    inv_std: &[E::Acc],
    inv_std_layout: &Layout,
    weights: &[E],
    weight_layout: &Layout,
) -> Vec<E>
where
    E::Acc: FloatAcc,
{
    let width = gradient_layout.dims()[gradient_layout.rank() - 1];
    let width_acc = E::Acc::from_usize(width);
    crate::backend::parallel::build(
        gradient_layout.num_elements(),
        E::from_acc(E::Acc::ZERO),
        width,
        ROW_PASS_COST,
        |base, window| {
            // Per task, not per row.
            let mut weighted: Vec<E::Acc> = Vec::with_capacity(width);
            for (row, output_row) in (base / width..).zip(window.chunks_exact_mut(width)) {
                let g_base = row_base(gradient_layout, row);
                let x_base = row_base(xhat_layout, row);
                let stat_base = row_base(inv_std_layout, row);
                let mut sum = E::Acc::ZERO;
                let mut projected = E::Acc::ZERO;
                weighted.clear();
                for col in 0..width {
                    let g = gradients
                        [g_base + col * gradient_layout.strides()[gradient_layout.rank() - 1]];
                    let x = xhat[x_base + col * xhat_layout.strides()[xhat_layout.rank() - 1]];
                    let weight = weights[weight_layout.offset() + col * weight_layout.strides()[0]];
                    let value = g.to_acc() * weight.to_acc();
                    sum = sum + value;
                    projected = projected + value * x;
                    weighted.push(value);
                }
                let inverse = inv_std[stat_base];
                for (col, slot) in output_row.iter_mut().enumerate() {
                    let x = xhat[x_base + col * xhat_layout.strides()[xhat_layout.rank() - 1]];
                    let centered = weighted[col] * width_acc - sum - x * projected;
                    *slot = E::from_acc(centered * inverse / width_acc);
                }
            }
        },
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn layer_norm_generic<E>(
    values: &[E],
    layout: &Layout,
    weights: &[E],
    weight_layout: &Layout,
    biases: &[E],
    bias_layout: &Layout,
    eps: E::Acc,
    save_stats: bool,
) -> (Vec<E>, Option<(Vec<E::Acc>, Vec<E::Acc>)>)
where
    E: Element,
    E::Acc: FloatAcc,
{
    let width = layout.dims()[layout.rank() - 1];
    let rows = layout.num_elements() / width;
    let stride = layout.strides()[layout.rank() - 1];

    // One row's forward, writing the normalized output and — when the backward
    // pass needs them — that row's saved state. Written once and driven by
    // either the stats or no-stats loop below, so the two cannot diverge.
    let row_forward = |row: usize,
                       output_row: &mut [E],
                       saved: Option<(&mut [E::Acc], &mut E::Acc)>| {
        let base = row_base(layout, row);
        let mut sum = E::Acc::ZERO;
        for col in 0..width {
            sum = sum + values[base + col * stride].to_acc();
        }
        let mean = sum / E::Acc::from_usize(width);
        let mut squared = E::Acc::ZERO;
        for col in 0..width {
            let centered = values[base + col * stride].to_acc() - mean;
            squared = squared + centered * centered;
        }
        let scale = (squared / E::Acc::from_usize(width) + eps).sqrt();
        for (col, slot) in output_row.iter_mut().enumerate() {
            let normalized = (values[base + col * stride].to_acc() - mean) / scale;
            let weight =
                weights[weight_layout.offset() + col * weight_layout.strides()[0]].to_acc();
            let bias = biases[bias_layout.offset() + col * bias_layout.strides()[0]].to_acc();
            *slot = E::from_acc(normalized * weight + bias);
        }
        let Some((xhat_row, inv_slot)) = saved else {
            return;
        };
        if matches!(E::DTYPE, DType::F16 | DType::BF16) {
            let inverse = E::Acc::from_usize(1) / scale;
            *inv_slot = inverse;
            for (col, slot) in xhat_row.iter_mut().enumerate() {
                let centered = values[base + col * stride].to_acc() - mean;
                *slot = centered * inverse;
            }
        } else {
            // Preserve the established F32/F64 state encoding exactly.
            let state_mean = E::from_acc(mean).to_acc();
            let mut state_squared = E::Acc::ZERO;
            for col in 0..width {
                let centered = E::from_acc(values[base + col * stride].to_acc() - state_mean);
                let centered_acc = centered.to_acc();
                state_squared = state_squared + E::from_acc(centered_acc * centered_acc).to_acc();
            }
            let variance = E::from_acc(state_squared / E::Acc::from_usize(width));
            let variance_eps = E::from_acc(variance.to_acc() + eps);
            let std = E::from_acc(variance_eps.to_acc().sqrt());
            let inverse = E::from_acc(E::Acc::from_usize(1) / std.to_acc());
            *inv_slot = inverse.to_acc();
            for (col, slot) in xhat_row.iter_mut().enumerate() {
                let centered = E::from_acc(values[base + col * stride].to_acc() - state_mean);
                *slot = E::from_acc(centered.to_acc() / std.to_acc()).to_acc();
            }
        }
    };

    let zero = E::from_acc(E::Acc::ZERO);
    let mut output = vec![zero; layout.num_elements()];
    if !save_stats {
        crate::backend::parallel::for_each_window_mut(
            &mut output,
            width,
            ROW_PASS_COST,
            |base, window| {
                for (row, output_row) in (base / width..).zip(window.chunks_exact_mut(width)) {
                    row_forward(row, output_row, None);
                }
            },
        );
        return (output, None);
    }

    let mut xhat = vec![E::Acc::ZERO; layout.num_elements()];
    let mut inv_std = vec![E::Acc::ZERO; rows];
    // `inv_std` carries one element per row against the others' `width`, which
    // is exactly what the row driver's per-output widths express.
    crate::backend::parallel::for_each_row_mut3(
        rows,
        (&mut output, width),
        (&mut xhat, width),
        (&mut inv_std, 1),
        width * ROW_PASS_COST,
        |base, outputs, xhats, invs| {
            for (row, ((output_row, xhat_row), inv_slot)) in (base..).zip(
                outputs
                    .chunks_exact_mut(width)
                    .zip(xhats.chunks_exact_mut(width))
                    .zip(invs.iter_mut()),
            ) {
                row_forward(row, output_row, Some((xhat_row, inv_slot)));
            }
        },
    );
    (output, Some((xhat, inv_std)))
}

fn row_base(layout: &Layout, row: usize) -> usize {
    let last = layout.rank() - 1;
    let mut base = layout.offset();
    let mut remainder = row;
    for axis in (0..last).rev() {
        let dim = layout.dims()[axis];
        base += (remainder % dim) * layout.strides()[axis];
        remainder /= dim;
    }
    base
}

fn validate_optimizer_views(
    op: &'static str,
    inputs: &[View<'_>],
    parameter_inputs: usize,
) -> Result<()> {
    let param = inputs[0];
    require_float(op, param)?;
    let acc_dtype = match param.dtype() {
        DType::F16 | DType::BF16 => DType::F32,
        dtype => dtype,
    };
    for (index, &input) in inputs.iter().enumerate() {
        if input.device() != param.device() {
            return Err(Error::DeviceMismatch {
                op,
                expected: param.device(),
                got: input.device(),
            });
        }
        let expected = if index < parameter_inputs {
            param.dtype()
        } else {
            acc_dtype
        };
        if input.dtype() != expected {
            return Err(Error::DTypeMismatch {
                op,
                expected,
                got: input.dtype(),
            });
        }
        if input.layout().shape() != param.layout().shape() {
            return Err(Error::ShapeMismatch {
                op,
                lhs: param.layout().shape().clone(),
                rhs: input.layout().shape().clone(),
            });
        }
        validate_view(op, input)?;
    }
    Ok(())
}

fn invalid_encoding<T>(
    op: &'static str,
    inputs: &[View<'_>],
    scalars: &[f64],
    input_count: &str,
    scalar_count: usize,
) -> Result<T> {
    Err(Error::InvalidArg {
        op,
        msg: format!(
            "expected {input_count} input(s) and {scalar_count} scalar(s), got {} and {}",
            inputs.len(),
            scalars.len()
        ),
    })
}

fn require_encoding(
    op: &'static str,
    inputs: &[View<'_>],
    input_count: usize,
    scalars: &[f64],
    scalar_count: usize,
) -> Result<()> {
    if inputs.len() != input_count || scalars.len() != scalar_count {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "expected {input_count} input(s) and {scalar_count} scalar(s), got {} and {}",
                inputs.len(),
                scalars.len()
            ),
        });
    }
    Ok(())
}

fn require_last_axis(op: &'static str, layout: &Layout) -> Result<()> {
    if layout.rank() == 0 {
        return Err(Error::RankMismatch {
            op,
            expected: 1,
            got: 0,
        });
    }
    if layout.dims()[layout.rank() - 1] == 0 {
        return Err(Error::InvalidArg {
            op,
            msg: "last axis must be non-empty".to_owned(),
        });
    }
    Ok(())
}

fn require_float(op: &'static str, view: View<'_>) -> Result<()> {
    if !view.dtype().is_float() {
        return Err(Error::Unsupported {
            op,
            device: view.device(),
            dtype: view.dtype(),
        });
    }
    Ok(())
}

fn require_same_dtype(op: &'static str, expected: View<'_>, got: View<'_>) -> Result<()> {
    if expected.dtype() != got.dtype() {
        return Err(Error::DTypeMismatch {
            op,
            expected: expected.dtype(),
            got: got.dtype(),
        });
    }
    Ok(())
}

fn validate_view(op: &'static str, view: View<'_>) -> Result<()> {
    if view.layout().num_elements() == 0 {
        return Ok(());
    }
    let mut highest = view.layout().offset();
    for (&dim, &stride) in view.layout().dims().iter().zip(view.layout().strides()) {
        highest = highest
            .checked_add(
                (dim - 1)
                    .checked_mul(stride)
                    .ok_or_else(|| Error::InvalidArg {
                        op,
                        msg: "view address overflows usize".to_owned(),
                    })?,
            )
            .ok_or_else(|| Error::InvalidArg {
                op,
                msg: "view address overflows usize".to_owned(),
            })?;
    }
    if highest >= view.storage().len() {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "view reaches storage index {highest}, but backing storage has length {}",
                view.storage().len()
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
