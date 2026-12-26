use super::*;
use crate::autograd::BackwardOptions;
use crate::device::Device;
use crate::shape::Shape;

const CPU: Device = Device::Cpu;

fn t(data: &[f32], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_vec(data.to_vec(), shape, &CPU).unwrap()
}

fn labels(data: &[i64]) -> Tensor {
    Tensor::from_vec(data.to_vec(), [data.len()], &CPU).unwrap()
}

/// `ln Σ exp(x)`, computed on the host as the reference.
fn logsumexp(row: &[f32]) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + row
        .iter()
        .map(|&x| (x as f64 - max).exp())
        .sum::<f64>()
        .ln()
}

// ------------------------------------------------------------------
// cross_entropy forward
// ------------------------------------------------------------------

#[test]
fn cross_entropy_matches_the_hand_computed_mean_nll() {
    let row = [1.0f32, 2.0, 3.0];
    let logits = t(&[1.0, 2.0, 3.0, 1.0, 2.0, 3.0], [2, 3]);
    let loss = logits.cross_entropy(&labels(&[2, 0])).unwrap();

    let lse = logsumexp(&row);
    let expected = f64::midpoint(lse - 3.0, lse - 1.0);
    assert!(loss.dims().is_empty(), "the loss is a rank-0 scalar");
    assert!((loss.item().unwrap() - expected).abs() < 1e-6);
}

#[test]
fn cross_entropy_of_uniform_logits_is_ln_classes() {
    let logits = t(&[0.0; 8], [2, 4]);
    let loss = logits.cross_entropy(&labels(&[3, 1])).unwrap();
    assert!((loss.item().unwrap() - 4f64.ln()).abs() < 1e-6);
}

#[test]
fn masked_out_classes_do_not_poison_the_loss() {
    // A `-inf` logit is a forbidden class: it drops out of the
    // normalizer instead of producing a NaN.
    let logits = t(&[0.0, f32::NEG_INFINITY, 1.0], [1, 3]);
    let loss = logits.cross_entropy(&labels(&[2])).unwrap().item().unwrap();
    let expected = logsumexp(&[0.0, 1.0]) - 1.0;
    assert!(loss.is_finite(), "got {loss}");
    assert!((loss - expected).abs() < 1e-6);
}

// ------------------------------------------------------------------
// cross_entropy_ignore_index
// ------------------------------------------------------------------

#[test]
fn ignored_rows_leave_both_the_sum_and_the_divisor() {
    let logits = t(&[1.0, 2.0, 3.0, 9.0, 9.0, 9.0], [2, 3]);
    let kept = logits.narrow(0, 0, 1).unwrap();
    let ignored = logits
        .cross_entropy_ignore_index(&labels(&[2, -100]), -100)
        .unwrap();
    // Exactly the first row's own loss — the divisor is 1, not 2.
    let alone = kept.cross_entropy(&labels(&[2])).unwrap();
    assert!((ignored.item().unwrap() - alone.item().unwrap()).abs() < 1e-6);
}

#[test]
fn an_all_ignored_batch_is_zero_not_nan() {
    let logits = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    let loss = logits
        .cross_entropy_ignore_index(&labels(&[-100, -100]), -100)
        .unwrap();
    assert_eq!(loss.item().unwrap(), 0.0);
}

#[test]
fn the_sentinel_only_excuses_the_rows_that_carry_it() {
    let logits = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    assert!(matches!(
        logits.cross_entropy_ignore_index(&labels(&[5, -100]), -100),
        Err(Error::IndexOutOfBounds {
            op: "cross_entropy_ignore_index",
            index: 5,
            ..
        })
    ));
}

// ------------------------------------------------------------------
// Loud arguments
// ------------------------------------------------------------------

#[test]
fn labels_must_be_i64_one_per_row_and_in_range() {
    let logits = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    assert!(matches!(
        logits.cross_entropy(&t(&[0.0, 1.0], [2])),
        Err(Error::DTypeMismatch {
            op: "cross_entropy",
            expected: DType::I64,
            got: DType::F32,
        })
    ));
    assert!(matches!(
        logits.cross_entropy(&labels(&[0, 1, 0])),
        Err(Error::ShapeMismatch {
            op: "cross_entropy",
            ..
        })
    ));
    assert!(matches!(
        logits.cross_entropy(&labels(&[0, 2])),
        Err(Error::IndexOutOfBounds {
            op: "cross_entropy",
            index: 2,
            ..
        })
    ));
    assert!(matches!(
        logits.cross_entropy(&labels(&[0, -1])),
        Err(Error::IndexOutOfBounds {
            op: "cross_entropy",
            index: -1,
            ..
        })
    ));
}

#[test]
fn an_empty_batch_is_zero_not_nan() {
    // A zero-row batch (the tail of a drop-nothing loader) has no rows to
    // average, and no error to report: the divisor is held at 1.
    let logits = t(&[], [0, 3]);
    assert_eq!(
        logits.cross_entropy(&labels(&[])).unwrap().item().unwrap(),
        0.0
    );
}

#[test]
fn logits_must_be_a_float_matrix() {
    let flat = t(&[1.0, 2.0], [2]);
    assert!(matches!(
        flat.cross_entropy(&labels(&[0, 1])),
        Err(Error::RankMismatch {
            op: "cross_entropy",
            expected: 2,
            got: 1,
        })
    ));
    let ints = Tensor::from_vec(vec![1i64, 2, 3, 4], [2, 2], &CPU).unwrap();
    assert!(matches!(
        ints.cross_entropy(&labels(&[0, 1])),
        Err(Error::Unsupported {
            op: "cross_entropy",
            ..
        })
    ));
}

// ------------------------------------------------------------------
// mse_loss
// ------------------------------------------------------------------

#[test]
fn mse_loss_matches_the_hand_computed_mean_square() {
    let pred = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    let target = t(&[1.0, 4.0, 6.0, 0.0], [2, 2]);
    // (0 + 4 + 9 + 16) / 4
    let loss = pred.mse_loss(&target).unwrap();
    assert!(loss.dims().is_empty());
    assert!((loss.item().unwrap() - 29.0 / 4.0).abs() < 1e-6);
    // A perfect prediction costs nothing.
    assert_eq!(pred.mse_loss(&pred).unwrap().item().unwrap(), 0.0);
}

#[test]
fn mse_loss_refuses_to_broadcast() {
    let pred = t(&[1.0, 2.0], [2]);
    let target = t(&[1.0, 2.0], [2, 1]);
    assert!(matches!(
        pred.mse_loss(&target),
        Err(Error::ShapeMismatch { op: "mse_loss", .. })
    ));
    let empty = t(&[], [0]);
    assert!(matches!(
        empty.mse_loss(&empty),
        Err(Error::InvalidArg { op: "mse_loss", .. })
    ));
}

// ------------------------------------------------------------------
// Backward: the table in `testing::ops` checks every rule against finite
// differences.
// ------------------------------------------------------------------

/// The gradient of the logits for the labels `target` and the cotangent `g`.
fn ce_grad(logits: &Tensor, target: &[i64], g: f32) -> Tensor {
    let x = logits.traced().unwrap();
    let loss = x.cross_entropy_ignore_index(&labels(target), -100);
    let options = BackwardOptions::new().with_cotangent(t(&[g], ()));
    let grads = loss.unwrap().backward_with(&options).unwrap();
    grads.wrt_input(&x).unwrap()
}

#[test]
fn cross_entropy_backward_is_softmax_minus_onehot_over_rows() {
    let logits = t(&[1.0, 2.0, 3.0, 0.0, 0.0, 0.0], [2, 3]);
    // The cotangent is not 1, so that the scale is visible.
    let grad = ce_grad(&logits, &[2, 0], 2.0);

    let mut expected = logits.softmax(1).unwrap().to_vec::<f32>().unwrap();
    expected[2] -= 1.0; // row 0's target
    expected[3] -= 1.0; // row 1's target
    let got = grad.to_vec::<f32>().unwrap();
    assert_eq!(grad.dims(), &[2, 3]);
    for (a, b) in got.iter().zip(&expected) {
        assert!((a - b * 2.0 / 2.0).abs() < 1e-6, "{got:?} vs {expected:?}");
    }
    // A cross-entropy gradient sums to zero along each row.
    assert!(
        got.chunks(3)
            .all(|row| row.iter().sum::<f32>().abs() < 1e-6)
    );
}

#[test]
fn cross_entropy_backward_zeroes_the_ignored_rows() {
    let logits = t(&[1.0, 2.0, 3.0, 0.0, 1.0, 0.0], [2, 3]);
    let grad = ce_grad(&logits, &[2, -100], 1.0);
    let grad = grad.to_vec::<f32>().unwrap();
    assert_eq!(&grad[3..], &[0.0, 0.0, 0.0]);
    // The kept row is undivided: one row, divisor 1.
    let alone = ce_grad(&logits.narrow(0, 0, 1).unwrap(), &[2], 1.0);
    for (a, b) in grad[..3].iter().zip(&alone.to_vec::<f32>().unwrap()) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn mse_backward_is_twice_the_difference_over_n() {
    let diff = t(&[1.0, -2.0, 0.5, 0.0], [2, 2]);
    let grad = mse_grad(&diff, 2.0 / 4.0, &t(&[3.0], ()))
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(grad, vec![1.5, -3.0, 0.75, 0.0]);
}

// ------------------------------------------------------------------
// Options and the other losses. The values are in tests/losses.rs.
// ------------------------------------------------------------------

/// The loss and the gradient of `x`.
fn with_grad(x: &Tensor, loss: impl Fn(&Tensor) -> Result<Tensor>) -> (f64, Vec<f32>) {
    let x = x.traced().unwrap();
    let y = loss(&x).unwrap();
    let grads = y.backward().unwrap();
    let grad = grads.wrt_input(&x).unwrap().to_vec::<f32>().unwrap();
    (y.item().unwrap(), grad)
}

#[test]
fn a_mean_over_nothing_that_counts_is_zero() {
    let logits = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    let last_only = CrossEntropyOptions::new().with_class_weights(t(&[0.0, 0.0, 1.0], [3]));
    let ignoring = last_only.clone().with_ignore_index(2);
    let smoothed = ignoring.clone().with_label_smoothing(0.1);
    for (options, target) in [(last_only, [0, 1]), (ignoring, [2, 2]), (smoothed, [2, 2])] {
        let loss = with_grad(&logits, |x| {
            x.cross_entropy_with(&labels(&target), &options)
        });
        assert_eq!(loss, (0.0, vec![0.0; 6]));
    }
}

#[test]
fn a_masked_class_only_matters_with_a_target_on_it() {
    let logits = t(&[0.0, f32::NEG_INFINITY, 1.0], [1, 3]);
    let loss = |options: &CrossEntropyOptions, target: &Tensor| {
        with_grad(&logits, |x| x.cross_entropy_with(target, options))
    };
    let plain = CrossEntropyOptions::new();
    let smoothed = plain.clone().with_label_smoothing(0.1);
    let weighted = smoothed
        .clone()
        .with_class_weights(t(&[1.0, 0.0, 1.0], [3]));
    let (value, grad) = loss(&plain, &t(&[0.5, 0.0, 0.5], [1, 3]));
    assert!((value - (logsumexp(&[0.0, 1.0]) - 0.5)).abs() < 1e-6);
    assert!(grad[1] == 0.0 && grad.iter().all(|g| g.is_finite()));
    assert_eq!(loss(&smoothed, &labels(&[2])).0, f64::INFINITY);
    let (value, grad) = loss(&weighted, &labels(&[2]));
    assert!(value.is_finite() && grad.iter().all(|g| g.is_finite()));
}

#[test]
fn options_that_do_not_fit_are_refused() {
    let logits = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    let new = CrossEntropyOptions::new;
    let (hard, soft) = (labels(&[0, 1]), t(&[0.5; 4], [2, 2]));
    for smoothing in [-0.1, 1.1, f64::NAN] {
        let options = new().with_label_smoothing(smoothing);
        assert!(matches!(
            logits.cross_entropy_with(&hard, &options),
            Err(Error::InvalidArg {
                op: "cross_entropy_with",
                ..
            })
        ));
    }
    assert!(matches!(
        logits.nll_loss(&soft, &new().with_ignore_index(-100)),
        Err(Error::InvalidArg { op: "nll_loss", .. })
    ));
    assert!(matches!(
        logits.cross_entropy_with(&hard, &new().with_class_weights(t(&[1.0; 3], [3]))),
        Err(Error::ShapeMismatch { .. })
    ));
    let wide = Tensor::ones([2], DType::F64, &CPU).unwrap();
    assert!(matches!(
        logits.cross_entropy_with(&hard, &new().with_class_weights(wide)),
        Err(Error::DTypeMismatch { .. })
    ));
    assert!(matches!(
        logits.cross_entropy_with(&t(&[0.5; 2], [2, 1]), &new()),
        Err(Error::ShapeMismatch { .. })
    ));
    let weighted = new().with_class_weights(t(&[1.0; 2], [2]));
    assert!(matches!(
        logits.cross_entropy_with(&labels(&[0, 2]), &weighted),
        Err(Error::IndexOutOfBounds {
            op: "cross_entropy_with",
            index: 2,
            ..
        })
    ));
    for delta in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            logits.huber_loss(&soft, delta, Reduction::Mean),
            Err(Error::InvalidArg {
                op: "huber_loss",
                ..
            })
        ));
    }
    assert!(matches!(
        logits.binary_cross_entropy_with_logits(&soft, Some(&t(&[1.0; 3], [3])), Reduction::Sum),
        Err(Error::ShapeMismatch {
            op: "binary_cross_entropy_with_logits",
            ..
        })
    ));
}

#[test]
fn only_the_mean_needs_elements() {
    let empty = t(&[], [0, 2]);
    let loss = |reduction| empty.l1_loss(&empty, reduction);
    assert_eq!(loss(Reduction::None).unwrap().dims(), [0, 2]);
    assert_eq!(loss(Reduction::Sum).unwrap().item().unwrap(), 0.0);
    let mean = loss(Reduction::Mean);
    assert!(matches!(mean, Err(Error::InvalidArg { op: "l1_loss", .. })));
    // The class losses are as `cross_entropy` always was.
    let none = labels(&[]);
    for reduction in [Reduction::Mean, Reduction::Sum] {
        let options = CrossEntropyOptions::new().with_reduction(reduction);
        let loss = empty.cross_entropy_with(&none, &options).unwrap();
        assert_eq!(loss.item().unwrap(), 0.0);
    }
}

#[test]
fn a_confident_right_answer_keeps_its_small_loss_and_gradient() {
    let logits = t(&[60.0, -60.0], [2]);
    let targets = t(&[1.0, 0.0], [2]);
    let (loss, grad) = with_grad(&logits, |x| {
        x.binary_cross_entropy_with_logits(&targets, None, Reduction::Sum)
    });
    let tiny = (-60f64).exp();
    assert!((loss / (2.0 * tiny) - 1.0).abs() < 1e-6, "{loss}");
    for (g, want) in grad.iter().zip([-tiny, tiny]) {
        assert!((f64::from(*g) / want - 1.0).abs() < 1e-6, "{g} vs {want}");
    }
}

#[test]
fn a_target_of_zero_has_no_divergence() {
    let logp = t(&[f32::NEG_INFINITY, -1.0, 0.0], [3]).traced().unwrap();
    let target = t(&[0.0, 0.0, 1.0], [3]).traced().unwrap();
    let loss = logp.kl_div(&target, Reduction::Sum).unwrap();
    assert_eq!(loss.item().unwrap(), 0.0);
    let grads = loss.backward().unwrap();
    let grad = |x: &Tensor| grads.wrt_input(x).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(grad(&logp), [0.0, 0.0, -1.0]);
    assert_eq!(grad(&target), [0.0, 0.0, 1.0]);
}
