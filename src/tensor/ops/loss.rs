//! Losses, for classes and for values:
//!
//! - [`cross_entropy_with`](Tensor::cross_entropy_with) and its shorthands
//!   [`cross_entropy`](Tensor::cross_entropy) and
//!   [`cross_entropy_ignore_index`](Tensor::cross_entropy_ignore_index), and
//!   [`nll_loss`](Tensor::nll_loss) for a model that already returns
//!   log-probabilities;
//! - [`binary_cross_entropy_with_logits`](Tensor::binary_cross_entropy_with_logits),
//!   [`mse_loss`](Tensor::mse_loss), [`l1_loss`](Tensor::l1_loss),
//!   [`huber_loss`](Tensor::huber_loss) and [`kl_div`](Tensor::kl_div), which
//!   compare two tensors element by element.
//!
//! The shorthands and `mse_loss` return the mean. The others take a
//! [`Reduction`].
//!
//! # Labels are tensors, and they stay on-device
//!
//! Class labels are an ordinary [`I64`](crate::DType::I64) tensor on the logits'
//! device, the ignore mask is built on-device by comparison, and nothing here
//! reads an element back to the host — not even the count of unmasked rows,
//! which is a device-side `sum` of the mask.
//!
//! # Mask-aware
//!
//! Two independent kinds of masking meet in this file, and both are safe:
//!
//! - **Masked classes.** A `-inf` logit (a forbidden vocabulary entry) has
//!   probability zero and receives no gradient, because the loss is built on
//!   the mask-aware [`log_softmax`](Tensor::log_softmax) rather than on
//!   `ln(softmax(x))`. A row that is entirely `-inf` yields `+inf`, not `NaN`.
//!   A target probability or class weight of zero on such a class contributes
//!   zero, not `0 · inf`.
//! - **Masked rows.** An ignore index drops the rows whose label equals the
//!   sentinel (padding positions in a packed batch) from both the
//!   sum and the divisor, and their gradient is exactly zero as long as their
//!   scores are ordinary numbers: a NaN or `+inf` logit in an ignored row
//!   still makes the gradient of that row NaN. When *every* row is ignored the
//!   mean is `0` with a zero gradient, rather than `0/0`.
//!
//! # Backward
//!
//! Every loss is **fused**: the forward runs on `detach`ed inputs — so its
//! composition of ops records nothing — and the loss contributes a single node
//! whose closure spells the classical gradient directly. For the class losses,
//! with the target distribution `q` of a row (one-hot for a label, then
//! smoothed) times the class weights:
//!
//! | forward | backward w.r.t. the first input |
//! |---|---|
//! | `cross_entropy_with` | `(softmax(x)·Σq − q) · keep / divisor` |
//! | `nll_loss` | `−q · keep / divisor` |
//! | `mse_loss` | `2·(pred − target) / n` (and its negation for `target`) |
//!
//! That is one pass over the logits instead of a scatter-add graph, and it is
//! exact at the `-inf` boundary where `exp(log_softmax(x))` is a clean `0`.
//! Every tensor the closures capture is detached (the detached-output capture
//! rule); labels are integral and take no gradient, so
//! only float inputs are listed as graph inputs.
//!
//! What they capture can be derived from the inputs (`log_softmax` of the
//! logits, the residual), so a backward pass that creates a graph has to be told
//! how: that is what the rules passed to `BackwardCtx::attach` say.

use super::{in_runs, require_dtype, same_device, same_dtype, widened};
use crate::autograd::{self, BackwardCtx, Saved};
use crate::backend::deferred::PublicCall;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// What a loss does with the losses of its rows or elements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Reduction {
    /// Return them as they are, one per row or element.
    None,
    /// Return their mean, a rank-0 scalar. The class losses divide by the total
    /// weight of the rows that count: see
    /// [`cross_entropy_with`](Tensor::cross_entropy_with).
    #[default]
    Mean,
    /// Return their sum, a rank-0 scalar. The sum over nothing is `0`.
    Sum,
}

/// How [`Tensor::cross_entropy_with`] and [`Tensor::nll_loss`] compare scores
/// with targets.
///
/// The default is what [`Tensor::cross_entropy`] does: no class weights, no
/// smoothing, no label to ignore, and the mean over the rows. `PyTorch` ignores
/// the label `-100` by default; here that takes
/// [`with_ignore_index(-100)`](Self::with_ignore_index).
///
/// ```
/// use rstorch::{CrossEntropyOptions, Device, Reduction, Tensor};
/// let dev = Device::Cpu;
/// let logits = Tensor::from_vec(vec![0.0f64; 6], [2, 3], &dev)?;
/// let labels = Tensor::from_vec(vec![2i64, -100], [2], &dev)?;
/// let options = CrossEntropyOptions::new()
///     .with_class_weights(Tensor::from_vec(vec![1.0f64, 1.0, 4.0], [3], &dev)?)
///     .with_ignore_index(-100)
///     .with_reduction(Reduction::None);
/// let losses = logits.cross_entropy_with(&labels, &options)?.to_vec::<f64>()?;
/// assert!((losses[0] - 4.0 * 3f64.ln()).abs() < 1e-12);
/// assert_eq!(losses[1], 0.0);
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Clone, Debug, Default)]
#[must_use]
pub struct CrossEntropyOptions {
    class_weights: Option<Tensor>,
    label_smoothing: f64,
    ignore_index: Option<i64>,
    reduction: Reduction,
}

impl CrossEntropyOptions {
    /// The defaults, which are those of [`Tensor::cross_entropy`].
    pub fn new() -> CrossEntropyOptions {
        CrossEntropyOptions::default()
    }

    /// Scale the loss of each class by its element of `weights` (`PyTorch`'s
    /// `weight`), to make up for unbalanced classes.
    ///
    /// `weights` has one element per class and the dtype and device of the
    /// scores. It counts as a constant: no gradient flows into it. Weights are
    /// meant to be zero or positive, which is not checked.
    pub fn with_class_weights(mut self, weights: Tensor) -> CrossEntropyOptions {
        self.class_weights = Some(weights.detach());
        self
    }

    /// Take `smoothing` of the probability of every target and spread it evenly
    /// over all classes, the target's own included. `0` is none, and `1` leaves
    /// a uniform target. A loss refuses a value outside of that range.
    ///
    /// A class masked out with a logit of negative infinity gets its share too,
    /// which makes the loss infinite unless its class weight is zero.
    pub fn with_label_smoothing(mut self, smoothing: f64) -> CrossEntropyOptions {
        self.label_smoothing = smoothing;
        self
    }

    /// Leave out the rows with this label, which need not be that of a class.
    /// Only for labels: a loss refuses it for targets that are probabilities.
    pub fn with_ignore_index(mut self, label: i64) -> CrossEntropyOptions {
        self.ignore_index = Some(label);
        self
    }

    /// What to return of the losses of the rows. The default is
    /// [`Reduction::Mean`].
    pub fn with_reduction(mut self, reduction: Reduction) -> CrossEntropyOptions {
        self.reduction = reduction;
        self
    }
}

/// Validate the scores of a classification loss: a float `[rows, classes]`
/// matrix with at least one class. Returns `(rows, classes)`.
fn check_scores(op: &'static str, logits: &Tensor) -> Result<(usize, usize)> {
    if !logits.dtype().is_float() {
        return Err(Error::Unsupported {
            op,
            device: logits.device(),
            dtype: logits.dtype(),
        });
    }
    let (rows, classes) = match logits.dims() {
        &[rows, classes] => (rows, classes),
        d => {
            return Err(Error::RankMismatch {
                op,
                expected: 2,
                got: d.len(),
            });
        }
    };
    if classes == 0 {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "{op} needs at least one class, got shape {}",
                logits.shape()
            ),
        });
    }
    Ok((rows, classes))
}

/// Validate the labels: a 1-D [`I64`](DType::I64) tensor of one label per
/// logits row, on the logits' device.
fn check_labels(op: &'static str, logits: &Tensor, targets: &Tensor, rows: usize) -> Result<()> {
    require_dtype(op, targets, DType::I64)?;
    same_device(op, logits, targets)?;
    match targets.dims() {
        &[n] if n == rows => Ok(()),
        &[_] => Err(Error::ShapeMismatch {
            op,
            lhs: logits.shape().clone(),
            rhs: targets.shape().clone(),
        }),
        d => Err(Error::RankMismatch {
            op,
            expected: 1,
            got: d.len(),
        }),
    }
}

/// Validate class weights and return them as a `[1, classes]` row in the dtype
/// the loss computes in.
fn check_class_weights(op: &'static str, scores: &Tensor, weights: &Tensor) -> Result<Tensor> {
    same_dtype(op, scores, weights)?;
    same_device(op, scores, weights)?;
    let classes = scores.dims()[1];
    if weights.dims() != [classes] {
        return Err(Error::ShapeMismatch {
            op,
            lhs: scores.shape().clone(),
            rhs: weights.shape().clone(),
        });
    }
    weights
        .to_dtype(weights.dtype().accumulation_dtype())?
        .reshape([1, classes])
}

/// `weight · x`, and zero where the weight is, whatever `x` is there.
fn weighted(weight: &Tensor, x: &Tensor) -> Result<Tensor> {
    let zero = weight.zeros_like()?;
    weight.eq(&zero)?.where_cond(&zero, &weight.mul(x)?)
}

/// `len` rows of `x` from `start` on, without a view where that is all of them.
fn rows_of(x: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    if len == x.dims()[0] {
        return Ok(x.clone());
    }
    x.narrow(0, start, len)
}

/// Where the log-probabilities of a class loss come from.
enum Scores {
    /// The forward computed them from the logits.
    Kept(Tensor),
    /// To be computed again from the logits, which have a reduced dtype. Kept,
    /// they would be the only wide tensor of the graph, and the size of the
    /// logits.
    Logits(Saved),
    /// They are the input.
    Given(Saved),
}

/// What the scores of a class loss are compared with.
enum Targets {
    /// The labels as `[rows, 1]`, those of ignored rows replaced by a class.
    Labels(Tensor),
    /// A `[rows, classes]` matrix, input 1 of the loss.
    Probabilities(Saved),
}

/// Everything the backward rule of a class loss needs, all of it detached.
/// Except for the inputs, it is in the accumulation dtype.
struct ClassLoss {
    scores: Scores,
    targets: Targets,
    /// The class weights, `[1, classes]`.
    weights: Option<Tensor>,
    smoothing: f64,
    /// One for a row that counts and zero for an ignored one, `[rows, 1]`;
    /// `None` when no row is ignored.
    keep: Option<Tensor>,
    /// What the sum over the rows is divided by, if anything.
    divisor: Option<Tensor>,
}

/// The log-probabilities as a backward rule should read them: with a gradient
/// back to the logits, which are input 0, when a graph is being created.
fn attached_log_softmax(ctx: &BackwardCtx<'_>, logp: &Tensor) -> Tensor {
    let saved = logp.clone();
    ctx.attach("log_softmax", logp, &[0], move |ctx, c| {
        let p = attached_log_softmax(ctx, &saved).exp()?;
        Ok(vec![Some(c.sub(&p.mul(&c.sum_keepdim(1)?)?)?)])
    })
}

/// The target distributions of some rows, smoothed and times the class weights:
/// what `−log p` is multiplied by in their losses. `targets` are the labels of
/// the rows as `[rows, 1]`, or a matrix of probabilities.
fn coefficients(
    targets: &Tensor,
    classes: usize,
    weights: Option<&Tensor>,
    smoothing: f64,
    dtype: DType,
) -> Result<Tensor> {
    let mut q = if targets.dtype() == DType::I64 {
        // onehot[r][c] == (label[r] == c), in the dtype of the probabilities.
        let all = Tensor::index_range(classes, &targets.device())?.reshape([1, classes])?;
        targets.eq(&all)?.to_dtype(dtype)?
    } else {
        targets.to_dtype(dtype)?
    };
    if smoothing != 0.0 {
        q = q
            .mul_scalar(1.0 - smoothing)?
            .add_scalar(smoothing / classes as f64)?;
    }
    match weights {
        Some(weights) => q.mul(weights),
        None => Ok(q),
    }
}

impl ClassLoss {
    /// The gradient of input number `input`: the scores, or the targets where
    /// they are probabilities.
    fn grad(&self, ctx: &BackwardCtx<'_>, input: usize, g: &Tensor) -> Result<Tensor> {
        let dtype = g.dtype();
        let wide = dtype.accumulation_dtype();
        let scores = match &self.scores {
            Scores::Kept(logp) => attached_log_softmax(ctx, logp),
            Scores::Logits(saved) | Scores::Given(saved) => saved.get(ctx),
        };
        let targets = match &self.targets {
            Targets::Labels(labels) => labels.clone(),
            Targets::Probabilities(saved) => saved.get(ctx),
        };
        let &[rows, classes] = scores.dims() else {
            unreachable!("checked by the forward")
        };
        // A cotangent per row, or the one of the scalar.
        let per_row = g.rank() == 1;
        let g = g.to_dtype(wide)?;
        let g = if per_row { g.reshape([rows, 1])? } else { g };

        let run = |start, len| {
            let rows_of = |x: &Tensor| rows_of(x, start, len);
            let logp = match &self.scores {
                Scores::Kept(_) => rows_of(&scores)?,
                Scores::Given(_) => rows_of(&scores)?.to_dtype(wide)?,
                Scores::Logits(_) => rows_of(&scores)?.to_dtype(wide)?.log_softmax(1)?,
            };
            let weights = self.weights.as_ref();
            let d = if input == 1 {
                let d = match weights {
                    Some(weights) => weighted(weights, &logp)?,
                    None => logp,
                };
                d.mul_scalar(self.smoothing - 1.0)?
            } else {
                let q = coefficients(&rows_of(&targets)?, classes, weights, self.smoothing, wide)?;
                if matches!(self.scores, Scores::Given(_)) {
                    q.neg()?
                } else {
                    // `q` of a label adds up to one unless it is weighted.
                    let one = weights.is_none() && matches!(self.targets, Targets::Labels(_));
                    let p = logp.exp()?;
                    let p = if one { p } else { p.mul(&q.sum_keepdim(1)?)? };
                    p.sub(&q)?
                }
            };
            let d = match &self.keep {
                Some(keep) => d.mul(&rows_of(keep)?)?,
                None => d,
            };
            let d = match &self.divisor {
                Some(divisor) => d.div(divisor)?,
                None => d,
            };
            let g = if per_row { rows_of(&g)? } else { g.clone() };
            d.mul(&g)?.to_dtype(dtype)
        };
        // A pass that creates a graph has to record the rule in one piece.
        let traced = [&scores, &targets, &g].iter().any(|x| x.node().is_some());
        if wide == dtype || traced {
            run(0, rows)
        } else {
            in_runs(&scores, classes, run)
        }
    }
}

/// The shared body of the class losses. `scores` are logits, or with `given`
/// log-probabilities.
fn class_loss(
    op: &'static str,
    scores: &Tensor,
    given: bool,
    targets: &Tensor,
    options: &CrossEntropyOptions,
) -> Result<Tensor> {
    let (rows, classes) = check_scores(op, scores)?;
    let has_labels = targets.dtype() == DType::I64;
    if has_labels {
        check_labels(op, scores, targets, rows)?;
    } else {
        require_same_kind(op, scores, targets)?;
        if options.ignore_index.is_some() {
            return Err(Error::InvalidArg {
                op,
                msg: "an ignore index needs class labels, and the targets are probabilities"
                    .to_string(),
            });
        }
    }
    let smoothing = options.label_smoothing;
    if !(0.0..=1.0).contains(&smoothing) {
        return Err(Error::InvalidArg {
            op,
            msg: format!("label smoothing must be between 0 and 1, got {smoothing}"),
        });
    }
    let weights = options.class_weights.as_ref();
    let weights = weights
        .map(|weights| check_class_weights(op, scores, weights))
        .transpose()?;
    let device = scores.device();
    let dtype = scores.dtype();

    // The forward runs on *detached* inputs so this composition records no
    // graph of its own — the fused node recorded at the end is the only one.
    // It is wide throughout: a confident row has a loss, and a gradient, that
    // round to nothing where its probability rounds to one.
    let wide = dtype.accumulation_dtype();
    let scores_d = scores.detach();

    // `keep[r]` is false exactly on an ignored row; the label there, possibly a
    // negative sentinel, is replaced with class 0 so `gather` stays in bounds.
    // Both are built on-device.
    let mut targets_d = targets.detach();
    let mut keep = None;
    if has_labels {
        targets_d = targets_d.reshape([rows, 1])?;
        if let Some(sentinel) = options.ignore_index {
            let s = Tensor::from_vec(vec![sentinel], [1, 1], &device)?;
            let kept = targets_d.ne(&s)?;
            targets_d =
                kept.where_cond(&targets_d, &Tensor::zeros([1, 1], DType::I64, &device)?)?;
            keep = Some(kept);
        }
    }

    // An out-of-range class label surfaces from `gather`; the offending value
    // came from `targets`, not from an index the user handed to `gather`, so
    // the error is re-labelled with the loss method the caller used.
    let call = PublicCall::new(op);
    let pick = |values: &Tensor, targets: &Tensor| call.run(|| values.gather(1, targets));
    let label_weights = match &weights {
        Some(weights) if has_labels => {
            Some(pick(&weights.broadcast_to([rows, classes])?, &targets_d)?)
        }
        _ => None,
    };
    let losses = |logp: &Tensor, start, len| -> Result<Tensor> {
        let rows_of = |x: &Tensor| rows_of(x, start, len);
        let targets = rows_of(&targets_d)?;
        let spread_out = || {
            let q = coefficients(&targets, classes, weights.as_ref(), smoothing, wide)?;
            weighted(&q, logp)?.sum_keepdim(1)?.neg()
        };
        if !has_labels {
            return spread_out();
        }
        let picked = pick(logp, &targets)?;
        if smoothing != 0.0 {
            // No index is read here: a label that is no class would be a row
            // without a target. What `gather` finds wrong with it can be known
            // only later, and then to its result alone, so that is passed on.
            return spread_out()?.inheriting_checks(&picked);
        }
        match &label_weights {
            Some(weights) => weighted(&rows_of(weights)?, &picked)?.neg(),
            None => picked.neg(),
        }
    };
    let (losses, saved) = if wide == dtype {
        if given {
            let losses = losses(&scores_d, 0, rows)?;
            (losses, Scores::Given(Saved::input(0, scores)))
        } else {
            let logp = scores_d.log_softmax(1)?;
            (losses(&logp, 0, rows)?, Scores::Kept(logp))
        }
    } else {
        let losses = in_runs(&scores_d, classes, |start, len| {
            let run = scores_d.narrow(0, start, len)?.to_dtype(wide)?;
            let logp = if given { run } else { run.log_softmax(1)? };
            losses(&logp, start, len)
        })?;
        let saved = Saved::input(0, scores);
        (
            losses,
            if given {
                Scores::Given(saved)
            } else {
                Scores::Logits(saved)
            },
        )
    };
    let (losses, keep) = match keep {
        Some(kept) => {
            let zero = Tensor::zeros((), wide, &device)?;
            (kept.where_cond(&losses, &zero)?, Some(kept.to_dtype(wide)?))
        }
        None => (losses, None),
    };

    let divisor = match options.reduction {
        Reduction::Mean => {
            // One if nothing counts, so that the loss is 0/1 = 0, not 0/0.
            Some(match (label_weights, &keep) {
                (Some(weights), keep) => {
                    let total = match keep {
                        Some(keep) => weights.mul(keep)?.sum_all()?,
                        None => weights.sum_all()?,
                    };
                    let nothing = total.eq(&total.zeros_like()?)?;
                    nothing.where_cond(&total.ones_like()?, &total)?
                }
                (None, Some(keep)) => {
                    let count = keep.sum_all()?;
                    count.maximum(&count.ones_like()?)?
                }
                (None, None) => Tensor::full((), rows.max(1) as f64, wide, &device)?,
            })
        }
        Reduction::None | Reduction::Sum => None,
    };
    let out = match (&divisor, options.reduction) {
        (Some(divisor), _) => losses.sum_all()?.div(divisor)?,
        (None, Reduction::None) => losses.reshape([rows])?,
        (None, _) => losses.sum_all()?,
    };
    let out = out.to_dtype(dtype)?;

    let targets_saved = if has_labels {
        Targets::Labels(targets_d)
    } else {
        Targets::Probabilities(Saved::input(1, targets))
    };
    let backward = ClassLoss {
        scores: saved,
        targets: targets_saved,
        weights,
        smoothing,
        keep,
        divisor,
    };
    let inputs = [scores, targets];
    let inputs = if has_labels { &inputs[..1] } else { &inputs };
    Ok(autograd::record(op, out, inputs, |_| {
        move |ctx, g| {
            let inputs = match backward.targets {
                Targets::Labels(_) => 0..1,
                Targets::Probabilities(_) => 0..2,
            };
            inputs
                .map(|input| ctx.grad(input, || backward.grad(ctx, input, g)))
                .collect()
        }
    }))
}

/// Two float operands of one dtype, device and shape. There is no broadcasting:
/// a silently broadcast `[n]` against `[n, 1]` is the classic way to compute a
/// loss over `n²` phantom pairs.
fn require_same_kind(op: &'static str, input: &Tensor, target: &Tensor) -> Result<()> {
    if !input.dtype().is_float() {
        return Err(Error::Unsupported {
            op,
            device: input.device(),
            dtype: input.dtype(),
        });
    }
    same_dtype(op, input, target)?;
    same_device(op, input, target)?;
    if input.dims() != target.dims() {
        return Err(Error::ShapeMismatch {
            op,
            lhs: input.shape().clone(),
            rhs: target.shape().clone(),
        });
    }
    Ok(())
}

/// The policy of the reductions: a mean of no elements is an error.
fn require_elements(op: &'static str, input: &Tensor) -> Result<()> {
    if input.num_elements() == 0 {
        return Err(Error::InvalidArg {
            op,
            msg: format!("{op} of an empty tensor is undefined (a mean of no elements)"),
        });
    }
    Ok(())
}

/// A loss that treats every element by itself.
///
/// `operands` have one shape: the input, the target, and constants, which have
/// no graph. `value` gives the losses of the elements and `slope` their
/// derivative with respect to an operand, given its position. Both get the
/// operands in the accumulation dtype, and `slope` gets them traced where a graph
/// is created, so it must be the derivative and not only equal to it.
fn elementwise_loss(
    op: &'static str,
    operands: &[&Tensor],
    reduction: Reduction,
    value: impl Fn(&[Tensor]) -> Result<Tensor>,
    slope: impl Fn(&[Tensor], usize) -> Result<Tensor> + Send + Sync + 'static,
) -> Result<Tensor> {
    let dtype = operands[0].dtype();
    let wide = dtype.accumulation_dtype();
    let scale = match reduction {
        Reduction::Mean => {
            require_elements(op, operands[0])?;
            Some(1.0 / operands[0].num_elements() as f64)
        }
        Reduction::None | Reduction::Sum => None,
    };
    let at = operands.iter().map(|x| x.detach().to_dtype(wide));
    let losses = value(&at.collect::<Result<Vec<_>>>()?).map_err(|e| e.with_op(op))?;
    let out = match reduction {
        Reduction::None => losses,
        Reduction::Mean => losses.mean_all()?,
        Reduction::Sum => losses.sum_all()?,
    };
    Ok(autograd::record(op, out.to_dtype(dtype)?, operands, |_| {
        let saved: Vec<Saved> = operands
            .iter()
            .enumerate()
            .map(|(i, x)| Saved::input(i, x))
            .collect();
        move |ctx, g| {
            let at = saved.iter().map(|x| x.wide(ctx));
            let at = at.collect::<Result<Vec<_>>>()?;
            let grad = |i| {
                widened(g, |g| {
                    let g = match scale {
                        Some(scale) => g.mul_scalar(scale)?,
                        None => g.clone(),
                    };
                    slope(&at, i)?.mul(&g)
                })
            };
            (0..at.len()).map(|i| ctx.grad(i, || grad(i))).collect()
        }
    }))
}

/// `2·(pred − target)/n · g`, the cotangent of `mse_loss`'s prediction (the
/// target's is its negation). `scale` is `2/n`, and `diff` is in the
/// accumulation dtype.
fn mse_grad(diff: &Tensor, scale: f64, g: &Tensor) -> Result<Tensor> {
    widened(g, |g| diff.mul_scalar(scale)?.mul(g))
}

impl Tensor {
    /// Mean softmax cross-entropy of `[rows, classes]` logits against one
    /// [`I64`](crate::DType::I64) class label per row.
    ///
    /// `self` is the **logits** — raw scores, never softmax outputs; the
    /// normalization happens inside, in its numerically stable spelling.
    /// `targets` is a 1-D `[rows]` label tensor on the same device. The
    /// result is a rank-0 scalar, the mean over rows of `−log p(target)`.
    ///
    /// Higher-rank inputs are the caller's reshape: a `[batch, time, vocab]`
    /// language-model output is `logits.reshape([batch * time, vocab])` with
    /// its labels reshaped to match. For a batch with padding, see
    /// [`cross_entropy_ignore_index`](Tensor::cross_entropy_ignore_index); for
    /// class weights, label smoothing, soft targets or another reduction,
    /// [`cross_entropy_with`](Tensor::cross_entropy_with), of which this is the
    /// shorthand for the default options.
    /// A zero-row batch has loss `0` (there is nothing to average, and
    /// nothing wrong).
    ///
    /// # Errors
    ///
    /// - [`Unsupported`](crate::Error::Unsupported) if the logits are not a
    ///   float dtype; [`DTypeMismatch`](crate::Error::DTypeMismatch) if
    ///   `targets` is not [`I64`](crate::DType::I64).
    /// - [`RankMismatch`](crate::Error::RankMismatch) if the logits are not
    ///   rank 2 or `targets` is not rank 1;
    ///   [`ShapeMismatch`](crate::Error::ShapeMismatch) if there is not
    ///   exactly one label per row.
    /// - [`DeviceMismatch`](crate::Error::DeviceMismatch) if the labels live
    ///   on another device.
    /// - [`InvalidArg`](crate::Error::InvalidArg) if there are no classes,
    ///   and [`IndexOutOfBounds`](crate::Error::IndexOutOfBounds) for a
    ///   negative label or one at/past `classes`, on an accelerator when the
    ///   loss is [read](crate::Device::synchronize).
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let dev = Device::Cpu;
    /// // Two rows of three equal logits: the loss is ln(3), whatever the labels.
    /// let logits = Tensor::from_vec(vec![0.0f32; 6], [2, 3], &dev)?;
    /// let labels = Tensor::from_vec(vec![2i64, 0], [2], &dev)?;
    /// let loss = logits.cross_entropy(&labels)?;
    /// assert!(loss.dims().is_empty());
    /// assert!((loss.item()? - 3f64.ln()).abs() < 1e-6);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn cross_entropy(&self, targets: &Tensor) -> Result<Tensor> {
        const OP: &str = "cross_entropy";
        check_scores(OP, self)?;
        require_dtype(OP, targets, DType::I64)?;
        class_loss(OP, self, false, targets, &CrossEntropyOptions::new())
    }

    /// [`cross_entropy`](Tensor::cross_entropy) with the rows whose label
    /// equals `ignore_index` dropped — the padded-batch spelling.
    ///
    /// Ignored rows contribute nothing to the sum *and* nothing to the
    /// divisor, so the result is the mean over the kept rows only, and their
    /// logits receive exactly zero gradient (unless one is NaN or `+inf`, which
    /// makes the gradient of its row NaN). The sentinel is an ordinary
    /// `i64` and need not be a valid class (`PyTorch`'s `-100` is the
    /// conventional choice); labels that are neither the sentinel nor a valid
    /// class are still a loud
    /// [`IndexOutOfBounds`](crate::Error::IndexOutOfBounds). A batch in which
    /// every row is ignored has loss `0` and zero gradient. This is
    /// [`cross_entropy_with`](Tensor::cross_entropy_with) and
    /// [`with_ignore_index`](crate::CrossEntropyOptions::with_ignore_index).
    ///
    /// # Errors
    /// As [`cross_entropy`](Tensor::cross_entropy).
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let dev = Device::Cpu;
    /// let logits = Tensor::from_vec(vec![0.0f32; 6], [2, 3], &dev)?;
    /// // The second row is padding: the loss is the first row's alone.
    /// let labels = Tensor::from_vec(vec![2i64, -100], [2], &dev)?;
    /// let loss = logits.cross_entropy_ignore_index(&labels, -100)?;
    /// assert!((loss.item()? - 3f64.ln()).abs() < 1e-6);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn cross_entropy_ignore_index(
        &self,
        targets: &Tensor,
        ignore_index: i64,
    ) -> Result<Tensor> {
        const OP: &str = "cross_entropy_ignore_index";
        check_scores(OP, self)?;
        require_dtype(OP, targets, DType::I64)?;
        let options = CrossEntropyOptions::new().with_ignore_index(ignore_index);
        class_loss(OP, self, false, targets, &options)
    }

    /// Softmax cross-entropy of `[rows, classes]` logits with class weights,
    /// label smoothing, an ignored label and a choice of [`Reduction`]:
    /// `PyTorch`'s `F.cross_entropy` with its keyword arguments.
    ///
    /// `targets` is one of
    ///
    /// - class labels, an [`I64`](crate::DType::I64) tensor of shape `[rows]`;
    /// - probabilities, a tensor of the logits' shape and dtype whose rows
    ///   should each add up to one, which is not checked. They are
    ///   differentiable too. Labels are faster where there is a choice.
    ///
    /// With the weight `w[c]` of each class (`1` by default) and the smoothing
    /// `ε`, the loss of a row with the target distribution `q`, which for a label
    /// is `1` at that class, is
    ///
    /// ```text
    /// −Σ_c w[c] · ((1 − ε)·q[c] + ε/classes) · log_softmax(x)[c]
    /// ```
    ///
    /// The loss of an ignored row is zero. [`Reduction::Mean`] divides the sum
    /// over the rows
    ///
    /// - for labels, by the sum of `w[label]` over the rows that are not
    ///   ignored, with or without smoothing: a *weighted* mean, which without
    ///   weights is the mean over those rows;
    /// - for probabilities, by the number of rows, whatever the weights.
    ///
    /// Two results differ from `PyTorch`'s, which divides zero by zero or
    /// multiplies it by infinity and returns NaN:
    ///
    /// - Where nothing counts towards the mean (no rows, all of them ignored, or
    ///   all of a class of weight zero) the sum is divided by one. The loss is
    ///   then `0` with a zero gradient, except for what smoothing spreads to
    ///   classes that do have a weight.
    /// - A class that is masked out with a logit of `-inf` adds nothing where
    ///   its weight or its target probability is zero.
    ///
    /// A NaN logit makes its row NaN.
    ///
    /// # Errors
    ///
    /// As [`cross_entropy`](Tensor::cross_entropy) for labels. For
    /// probabilities, [`DTypeMismatch`](crate::Error::DTypeMismatch),
    /// [`DeviceMismatch`](crate::Error::DeviceMismatch) or
    /// [`ShapeMismatch`](crate::Error::ShapeMismatch) if they are not like the
    /// logits, and the same for class weights that are not one per class.
    /// [`InvalidArg`](crate::Error::InvalidArg) for a smoothing outside of
    /// `0..=1`, and for an ignore index with probabilities.
    ///
    /// ```
    /// use rstorch::{CrossEntropyOptions, Device, Tensor};
    /// let dev = Device::Cpu;
    /// let logits = Tensor::from_vec(vec![2.0f64, 0.0, 0.0, 1.0], [2, 2], &dev)?;
    /// let labels = Tensor::from_vec(vec![0i64, 1], [2], &dev)?;
    /// let smoothed = CrossEntropyOptions::new().with_label_smoothing(0.1);
    /// let loss = logits.cross_entropy_with(&labels, &smoothed)?;
    ///
    /// // The same targets, written out.
    /// let soft = Tensor::from_vec(vec![0.95f64, 0.05, 0.05, 0.95], [2, 2], &dev)?;
    /// let same = logits.cross_entropy_with(&soft, &CrossEntropyOptions::new())?;
    /// assert!((loss.item()? - same.item()?).abs() < 1e-12);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn cross_entropy_with(
        &self,
        targets: &Tensor,
        options: &CrossEntropyOptions,
    ) -> Result<Tensor> {
        class_loss("cross_entropy_with", self, false, targets, options)
    }

    /// Negative log-likelihood of `[rows, classes]` **log-probabilities**, such
    /// as [`log_softmax`](Tensor::log_softmax) returns: `PyTorch`'s
    /// `F.nll_loss`.
    ///
    /// It is the other half of
    /// [`cross_entropy_with`](Tensor::cross_entropy_with), which is
    /// `x.log_softmax(1)?.nll_loss(targets, options)?` in one step, and takes the
    /// same targets and options. `PyTorch`'s has neither label smoothing nor
    /// probabilities as targets. The scores are not normalized or checked:
    /// passing logits gives a number that means nothing.
    ///
    /// # Errors
    /// As [`cross_entropy_with`](Tensor::cross_entropy_with).
    ///
    /// ```
    /// use rstorch::{CrossEntropyOptions, Device, Tensor};
    /// let dev = Device::Cpu;
    /// let p = Tensor::from_vec(vec![0.5f64, 0.25, 0.25], [1, 3], &dev)?;
    /// let label = Tensor::from_vec(vec![1i64], [1], &dev)?;
    /// let loss = p.ln()?.nll_loss(&label, &CrossEntropyOptions::new())?;
    /// assert!((loss.item()? - 4f64.ln()).abs() < 1e-12);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn nll_loss(&self, targets: &Tensor, options: &CrossEntropyOptions) -> Result<Tensor> {
        class_loss("nll_loss", self, true, targets, options)
    }

    /// Binary cross-entropy between the logits `self` and `targets`, the
    /// probabilities of the positive class: `PyTorch`'s
    /// `F.binary_cross_entropy_with_logits`.
    ///
    /// For a logit `x` and a target `y`, with `p` the weight of the positive
    /// class (`1` without `pos_weight`), it is
    ///
    /// ```text
    /// −p·y·ln σ(x) − (1 − y)·ln(1 − σ(x))
    /// ```
    ///
    /// computed as `p·y·softplus(−x) + (1 − y)·softplus(x)`, which for targets
    /// between 0 and 1 neither overflows nor cancels: a loss of `1e-30` is still
    /// one. Never take a [`sigmoid`](Tensor::sigmoid) first.
    ///
    /// `pos_weight` makes up for rare positives. It broadcasts to the shape of
    /// `self`, so one weight per label of a multi-label `[rows, labels]` batch
    /// has the shape `[labels]`. No gradient flows into it, while the targets are
    /// differentiable. Elements are weighted by multiplying the losses of
    /// [`Reduction::None`].
    ///
    /// NaN propagates, and as in `PyTorch` an infinite logit is NaN where the
    /// target is exactly right.
    ///
    /// # Errors
    ///
    /// As [`mse_loss`](Tensor::mse_loss), except that an empty tensor is only
    /// refused for [`Reduction::Mean`]. A `pos_weight` has to match in dtype and
    /// device, and is a [`ShapeMismatch`](crate::Error::ShapeMismatch) if it does
    /// not broadcast to the shape of `self`.
    ///
    /// ```
    /// use rstorch::{Device, Reduction, Tensor};
    /// let dev = Device::Cpu;
    /// let logits = Tensor::from_vec(vec![0.0f64, 0.0], [2], &dev)?;
    /// let targets = Tensor::from_vec(vec![1.0f64, 0.0], [2], &dev)?;
    /// let three = Tensor::from_vec(vec![3.0f64], [1], &dev)?;
    /// let loss = logits.binary_cross_entropy_with_logits(&targets, Some(&three), Reduction::Mean)?;
    /// assert!((loss.item()? - 2.0 * 2f64.ln()).abs() < 1e-12);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn binary_cross_entropy_with_logits(
        &self,
        targets: &Tensor,
        pos_weight: Option<&Tensor>,
        reduction: Reduction,
    ) -> Result<Tensor> {
        const OP: &str = "binary_cross_entropy_with_logits";
        /// The factors of `softplus(−x)` and `softplus(x)`.
        fn factors(at: &[Tensor]) -> Result<(Tensor, Tensor)> {
            let positive = match at.get(2) {
                Some(pos_weight) => at[1].mul(pos_weight)?,
                None => at[1].clone(),
            };
            Ok((positive, at[1].neg()?.add_scalar(1.0)?))
        }
        require_same_kind(OP, self, targets)?;
        let pos_weight = match pos_weight {
            Some(weight) => {
                same_dtype(OP, self, weight)?;
                same_device(OP, self, weight)?;
                let weight = weight.detach().broadcast_to(self.dims());
                Some(weight.map_err(|e| e.with_op(OP))?)
            }
            None => None,
        };
        let operands: Vec<&Tensor> = [self, targets].into_iter().chain(&pos_weight).collect();
        elementwise_loss(
            OP,
            &operands,
            reduction,
            |at| {
                let (positive, negative) = factors(at)?;
                let missed = positive.mul(&at[0].neg()?.softplus()?)?;
                missed.add(&negative.mul(&at[0].softplus()?)?)
            },
            |at, input| {
                let x = &at[0];
                if input == 0 {
                    // σ(x) − y in two terms, one of which is zero for a target
                    // of 0 or 1: the difference would round to nothing where
                    // the logit is right by a wide margin.
                    let (positive, negative) = factors(at)?;
                    let missed = positive.mul(&x.neg()?.sigmoid()?)?;
                    negative.mul(&x.sigmoid()?)?.sub(&missed)
                } else {
                    let positive = x.neg()?.softplus()?;
                    let positive = match at.get(2) {
                        Some(pos_weight) => positive.mul(pos_weight)?,
                        None => positive,
                    };
                    positive.sub(&x.softplus()?)
                }
            },
        )
    }

    /// Mean squared error between `self` (the prediction) and `target`, as a
    /// rank-0 scalar: `mean((self − target)²)`.
    ///
    /// The two shapes must be **identical** — there is no broadcasting here,
    /// because a silently broadcast `[n]` against `[n, 1]` is the classic way
    /// to compute a loss over `n²` phantom pairs. Both operands are
    /// differentiable (the gradient w.r.t. `target` is the negation of the
    /// gradient w.r.t. `self`). The sum, or the squares themselves, are
    /// `self.sub(target)?.pow(2.0)?` and a reduction.
    ///
    /// # Errors
    ///
    /// [`Unsupported`](crate::Error::Unsupported) on a non-float dtype,
    /// [`DTypeMismatch`](crate::Error::DTypeMismatch) /
    /// [`DeviceMismatch`](crate::Error::DeviceMismatch) if the operands
    /// disagree, [`ShapeMismatch`](crate::Error::ShapeMismatch) if their
    /// shapes are not equal, and [`InvalidArg`](crate::Error::InvalidArg) on
    /// empty inputs (a mean of no elements).
    ///
    /// ```
    /// # use rstorch::{Device, Tensor};
    /// let dev = Device::Cpu;
    /// let pred = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &dev)?;
    /// let target = Tensor::from_vec(vec![1.0f32, 4.0, 6.0], [3], &dev)?;
    /// // (0² + 2² + 3²) / 3
    /// assert!((pred.mse_loss(&target)?.item()? - 13.0 / 3.0).abs() < 1e-6);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn mse_loss(&self, target: &Tensor) -> Result<Tensor> {
        const OP: &str = "mse_loss";
        require_same_kind(OP, self, target)?;
        require_elements(OP, self)?;
        let n = self.num_elements();

        // Detached forward (see the module docs): one fused node, not a
        // sub/mul/sum graph.
        // Wide from the start: a residual can need more range, or more bits,
        // than either operand, and its square more still.
        let wide = |x: &Tensor| x.detach().to_dtype(x.dtype().accumulation_dtype());
        let diff = wide(self)?.sub(&wide(target)?)?;
        let out = diff.mul(&diff)?.mean_all()?.to_dtype(self.dtype())?;

        let scale = 2.0 / n as f64;
        // `d(pred)` and `d(target)` are exact negatives of one another.
        Ok(autograd::record(OP, out, &[self, target], |_| {
            move |ctx, g| {
                let dtype = g.dtype();
                let diff = ctx.attach(OP, &diff, &[0, 1], move |ctx, c| {
                    Ok(vec![
                        ctx.grad(0, || c.to_dtype(dtype))?,
                        ctx.grad(1, || c.neg()?.to_dtype(dtype))?,
                    ])
                });
                let d = mse_grad(&diff, scale, g)?;
                let neg = ctx.grad(1, || d.neg())?;
                Ok(vec![ctx.needs(0).then_some(d), neg])
            }
        }))
    }

    /// Absolute error between `self` (the prediction) and `target`:
    /// `|self − target|`, `PyTorch`'s `F.l1_loss`.
    ///
    /// Shapes must be identical, as for [`mse_loss`](Tensor::mse_loss), and both
    /// operands are differentiable. The gradient is the sign of the difference,
    /// and zero where there is none. A NaN makes the loss NaN, but as in
    /// `PyTorch` the gradient of its element is zero.
    ///
    /// # Errors
    ///
    /// As [`mse_loss`](Tensor::mse_loss), except that an empty tensor is only
    /// refused for [`Reduction::Mean`].
    ///
    /// ```
    /// use rstorch::{Device, Reduction, Tensor};
    /// let dev = Device::Cpu;
    /// let pred = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &dev)?;
    /// let target = Tensor::from_vec(vec![1.0f32, 4.0, -1.0], [3], &dev)?;
    /// assert_eq!(pred.l1_loss(&target, Reduction::Mean)?.item()?, 2.0);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn l1_loss(&self, target: &Tensor, reduction: Reduction) -> Result<Tensor> {
        const OP: &str = "l1_loss";
        require_same_kind(OP, self, target)?;
        elementwise_loss(
            OP,
            &[self, target],
            reduction,
            |at| at[0].sub(&at[1])?.abs(),
            |at, input| {
                let (x, other) = (&at[input], &at[1 - input]);
                let above = x.gt(other)?.to_dtype(x.dtype())?;
                above.sub(&x.lt(other)?.to_dtype(x.dtype())?)
            },
        )
    }

    /// Huber loss between `self` (the prediction) and `target`: squared up to an
    /// error of `delta` and linear beyond it, so that outliers weigh less than in
    /// [`mse_loss`](Tensor::mse_loss). `PyTorch`'s `F.huber_loss`.
    ///
    /// For the difference `d` it is `½·d²` where `|d| <= delta`, and
    /// `delta·(|d| − ½·delta)` elsewhere.
    ///
    /// `PyTorch`'s `F.smooth_l1_loss(beta)` is this loss with `delta = beta`,
    /// divided by `beta`. The two are the same at the usual `1.0`.
    ///
    /// Shapes must be identical, as for [`mse_loss`](Tensor::mse_loss), and both
    /// operands are differentiable. NaN propagates to the loss and the gradient.
    ///
    /// # Errors
    ///
    /// As [`mse_loss`](Tensor::mse_loss), except that an empty tensor is only
    /// refused for [`Reduction::Mean`]. [`InvalidArg`](crate::Error::InvalidArg)
    /// unless `delta` is positive.
    ///
    /// ```
    /// use rstorch::{Device, Reduction, Tensor};
    /// let dev = Device::Cpu;
    /// let pred = Tensor::from_vec(vec![0.5f32, 10.0], [2], &dev)?;
    /// let target = Tensor::zeros([2], pred.dtype(), &dev)?;
    /// let losses = pred.huber_loss(&target, 1.0, Reduction::None)?;
    /// assert_eq!(losses.to_vec::<f32>()?, vec![0.125, 9.5]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn huber_loss(&self, target: &Tensor, delta: f64, reduction: Reduction) -> Result<Tensor> {
        const OP: &str = "huber_loss";
        if delta.is_nan() || delta <= 0.0 {
            return Err(Error::InvalidArg {
                op: OP,
                msg: format!("delta must be positive, got {delta}"),
            });
        }
        require_same_kind(OP, self, target)?;
        elementwise_loss(
            OP,
            &[self, target],
            reduction,
            |at| {
                let size = at[0].sub(&at[1])?.abs()?;
                // c·(|d| − c/2) with c = min(|d|, delta) is both cases.
                let bounded = size.clamp(0.0, delta)?;
                size.sub(&bounded.mul_scalar(0.5)?)?.mul(&bounded)
            },
            move |at, input| at[input].sub(&at[1 - input])?.clamp(-delta, delta),
        )
    }

    /// Kullback-Leibler divergence of the distribution `self`, given as
    /// **log-probabilities**, from the distribution `target`, given as
    /// probabilities: `target·(ln target − self)` for every element.
    /// `PyTorch`'s `F.kl_div`, whose convention of taking the logarithm of one
    /// and not of the other this is.
    ///
    /// [`Reduction::Mean`] divides by the number of *elements*, as it does in
    /// `PyTorch`, which is not the divergence of the distributions. That is
    /// [`Reduction::Sum`] divided by the number of rows, `PyTorch`'s
    /// `"batchmean"`.
    ///
    /// Shapes must be identical, as for [`mse_loss`](Tensor::mse_loss), and both
    /// operands are differentiable. Where the target is zero, the loss and both
    /// gradients are zero, whatever `self` is. `PyTorch` returns NaN for the
    /// gradient of the target there, and for the loss too if `self` is `-inf`. A
    /// negative target makes the loss NaN.
    ///
    /// # Errors
    ///
    /// As [`mse_loss`](Tensor::mse_loss), except that an empty tensor is only
    /// refused for [`Reduction::Mean`].
    ///
    /// ```
    /// use rstorch::{Device, Reduction, Tensor};
    /// let dev = Device::Cpu;
    /// let logits = Tensor::from_vec(vec![0.0f64; 4], [2, 2], &dev)?;
    /// let target = Tensor::from_vec(vec![1.0f64, 0.0, 0.5, 0.5], [2, 2], &dev)?;
    /// let divergence = logits.log_softmax(1)?.kl_div(&target, Reduction::Sum)?;
    /// // ln 2 for the first row and nothing for the second.
    /// assert!((divergence.item()? / 2.0 - 2f64.ln() / 2.0).abs() < 1e-12);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn kl_div(&self, target: &Tensor, reduction: Reduction) -> Result<Tensor> {
        const OP: &str = "kl_div";
        require_same_kind(OP, self, target)?;
        elementwise_loss(
            OP,
            &[self, target],
            reduction,
            |at| weighted(&at[1], &at[1].ln()?.sub(&at[0])?),
            |at, input| {
                if input == 0 {
                    return at[1].neg();
                }
                let zero = at[1].zeros_like()?;
                let absent = at[1].eq(&zero)?;
                // Not only the result is masked: a masked ln(0) would still be
                // differentiated to an infinity, and that times zero is NaN.
                let ln = absent.where_cond(&zero.ones_like()?, &at[1])?.ln()?;
                let slope = ln.sub(&at[0])?.add_scalar(1.0)?;
                absent.where_cond(&zero, &slope)
            },
        )
    }
}

#[cfg(test)]
mod tests;
