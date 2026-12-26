//! The autograd engine: graph shape, reverse topological order, cotangent
//! accumulation, the iterative drop, and the detached-capture leak gate.

use super::*;
use crate::backend::launches;
use crate::device::Device;
use crate::dtype::DType;
use crate::nn::{Mode, Param};
use crate::rng::Rng;

const CPU: Device = Device::Cpu;

fn t(data: &[f32], shape: impl Into<crate::shape::Shape>) -> Tensor {
    Tensor::from_vec(data.to_vec(), shape, &CPU).unwrap()
}

fn v(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

/// Element-wise comparison with an f32-sized slack, for the cases whose
/// expected values are not exactly representable.
fn assert_close(got: &Tensor, expected: &[f32]) {
    let got = v(got);
    assert_eq!(got.len(), expected.len(), "{got:?} vs {expected:?}");
    for (g, e) in got.iter().zip(expected) {
        assert!((g - e).abs() < 1e-6, "{got:?} vs {expected:?}");
    }
}

// ------------------------------------------------------------------
// record / make_leaf / traced
// ------------------------------------------------------------------

#[test]
fn record_is_inert_when_no_input_is_traced() {
    let a = t(&[1.0, 2.0], [2]);
    let b = t(&[3.0, 4.0], [2]);
    let out = a.add(&b).unwrap();
    assert!(out.node().is_none());
    assert!(out.backward().is_err());
}

#[test]
fn record_traces_as_soon_as_one_input_carries_a_node() {
    let x = t(&[1.0, 2.0], [2]).traced().unwrap();
    let c = t(&[3.0, 4.0], [2]);
    assert!(x.add(&c).unwrap().node().is_some());
    assert!(c.add(&x).unwrap().node().is_some());
    // …and a value derived from it stays traced.
    assert!(
        x.sigmoid()
            .unwrap()
            .mul_scalar(2.0)
            .unwrap()
            .node()
            .is_some()
    );
}

#[test]
fn record_refuses_to_trace_a_non_float_output() {
    // Casting out of float ends the graph: an i64 value has no cotangent.
    let x = t(&[1.5, -2.5], [2]).traced().unwrap();
    let ints = x.to_dtype(DType::I64).unwrap();
    assert!(ints.node().is_none());
    assert!(matches!(
        ints.backward(),
        Err(Error::NotTraced { op: "backward" })
    ));
}

#[test]
fn make_leaf_shares_storage_and_carries_the_key() {
    let value = t(&[1.0, 2.0, 3.0], [3]);
    let key = GradKey::fresh();
    let leaf = make_leaf("traced", value.clone(), key);
    assert_eq!(leaf.node().unwrap().key(), Some(key));
    assert_eq!(v(&leaf), v(&value));
    assert_eq!(leaf.dims(), value.dims());
}

#[test]
fn traced_rejects_double_tracing_and_non_float_dtypes() {
    let x = t(&[1.0], [1]);
    let xt = x.traced().unwrap();
    assert!(matches!(
        xt.traced(),
        Err(Error::InvalidArg { op: "traced", .. })
    ));
    let ints = Tensor::from_vec(vec![1i64, 2], [2], &CPU).unwrap();
    assert!(matches!(
        ints.traced(),
        Err(Error::InvalidArg { op: "traced", .. })
    ));
    // `detach` undoes tracing, so the detached value may be traced again.
    assert!(xt.detach().traced().is_ok());
}

// ------------------------------------------------------------------
// backward
// ------------------------------------------------------------------

#[test]
fn backward_on_a_graph_less_tensor_is_not_traced() {
    let x = t(&[1.0, 2.0], [2]);
    assert!(matches!(
        x.backward(),
        Err(Error::NotTraced { op: "backward" })
    ));
}

#[test]
fn backward_of_a_small_chain_matches_the_closed_form() {
    // y = sum(3·x²) → dy/dx = 6·x
    let x = t(&[1.0, -2.0, 0.5], [3]);
    let xt = x.traced().unwrap();
    let y = xt.mul(&xt).unwrap().mul_scalar(3.0).unwrap();
    let grads = y.backward().unwrap();
    assert_eq!(grads.len(), 1);
    assert_eq!(v(&grads.wrt_input(&xt).unwrap()), vec![6.0, -12.0, 3.0]);
}

#[test]
fn backward_seeds_with_ones_so_it_differentiates_the_sum() {
    // f = sum(x) over a [2, 2] tensor: every entry gets exactly 1.
    let xt = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]).traced().unwrap();
    let g = xt.mul_scalar(2.0).unwrap().backward().unwrap();
    let g = g.wrt_input(&xt).unwrap();
    assert_eq!(g.dims(), &[2, 2]);
    assert_eq!(v(&g), vec![2.0; 4]);
}

#[test]
fn repeated_use_of_one_leaf_accumulates() {
    // Three uses of the same leaf: x·x + x → 2x + 1.
    let x = t(&[2.0, -1.0], [2]);
    let xt = x.traced().unwrap();
    let y = xt.mul(&xt).unwrap().add(&xt).unwrap();
    let g = y.backward().unwrap();
    assert_eq!(v(&g.wrt_input(&xt).unwrap()), vec![5.0, -1.0]);
}

#[test]
fn a_tied_param_accumulates_both_contributions() {
    // One `Param` read twice in a forward pass is one leaf node reached
    // along two paths — the weight-tying case.
    let p = Param::new(t(&[3.0, 4.0], [2]));
    let a = p.get(Mode::TRAIN);
    let b = p.get(Mode::TRAIN);
    // The two reads are the same node…
    assert!(std::ptr::eq(
        Arc::as_ptr(a.node().unwrap()),
        Arc::as_ptr(b.node().unwrap())
    ));
    // …so d(sum(a·b))/dp = 2p.
    let g = a.mul(&b).unwrap().backward().unwrap();
    assert_eq!(g.len(), 1);
    assert_eq!(v(&g.wrt(&p).unwrap()), vec![6.0, 8.0]);
}

#[test]
fn a_diamond_sums_both_paths_before_the_closure_runs() {
    // y = (2x) + (3x) → dy/dx = 5, and the shared node must be visited
    // once, after both branches have contributed.
    let xt = t(&[1.0, 1.0], [2]).traced().unwrap();
    let shared = xt.mul_scalar(1.0).unwrap();
    let y = shared
        .mul_scalar(2.0)
        .unwrap()
        .add(&shared.mul_scalar(3.0).unwrap())
        .unwrap();
    let g = y.backward().unwrap();
    assert_eq!(v(&g.wrt_input(&xt).unwrap()), vec![5.0, 5.0]);
}

#[test]
fn reduced_graph_fan_in_accumulates_repeated_adds_in_f32() {
    for dtype in [DType::F16, DType::BF16] {
        let x = Tensor::ones((), dtype, &CPU).unwrap().traced().unwrap();
        let mut y = x.mul_scalar(1.0).unwrap();
        for _ in 1..4096 {
            y = y.add(&x.mul_scalar(1.0).unwrap()).unwrap();
        }
        let grad = y.backward().unwrap().wrt_input(&x).unwrap();
        assert_eq!(grad.dtype(), dtype);
        assert_eq!(grad.item().unwrap(), 4096.0);
    }
}

#[test]
fn several_leaves_land_under_their_own_keys() {
    let a = t(&[1.0, 2.0], [2]).traced().unwrap();
    let b = t(&[3.0, 4.0], [2]).traced().unwrap();
    let g = a.mul(&b).unwrap().backward().unwrap();
    assert_eq!(g.len(), 2);
    assert_eq!(v(&g.wrt_input(&a).unwrap()), vec![3.0, 4.0]);
    assert_eq!(v(&g.wrt_input(&b).unwrap()), vec![1.0, 2.0]);
}

#[test]
fn backward_is_pure_and_repeatable() {
    let xt = t(&[1.0, 2.0], [2]).traced().unwrap();
    let y = xt.mul(&xt).unwrap();
    let first = y.backward().unwrap();
    let second = y.backward().unwrap();
    assert_eq!(
        v(&first.wrt_input(&xt).unwrap()),
        v(&second.wrt_input(&xt).unwrap())
    );
}

#[test]
fn broadcast_gradients_reduce_back_to_the_operand_shape() {
    let row = t(&[1.0, 2.0, 3.0], [1, 3]).traced().unwrap();
    let m = t(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [2, 3]);
    let g = row.mul(&m).unwrap().backward().unwrap();
    let g = g.wrt_input(&row).unwrap();
    assert_eq!(g.dims(), &[1, 3]);
    assert_eq!(v(&g), vec![2.0, 2.0, 2.0]);
}

#[test]
fn reduced_broadcast_gradients_keep_multi_axis_sum_to_wide() {
    for dtype in [DType::F16, DType::BF16] {
        let (width, values) = if dtype == DType::F16 {
            let width = 65_520;
            let mut values = vec![1.0f32; width];
            values.extend(vec![-1.0; width]);
            (width, values)
        } else {
            let width = 257;
            let mut values = vec![1.0f32; width];
            values.extend((0..width).map(|index| if index < 256 { -1.0 } else { 0.0 }));
            (width, values)
        };
        let leaf = Tensor::ones([1, 1], dtype, &CPU).unwrap().traced().unwrap();
        let weights = match dtype {
            DType::F16 => Tensor::from_vec(
                values.into_iter().map(half::f16::from_f32).collect(),
                [2, width],
                &CPU,
            ),
            DType::BF16 => Tensor::from_vec(
                values.into_iter().map(half::bf16::from_f32).collect(),
                [2, width],
                &CPU,
            ),
            _ => unreachable!(),
        }
        .unwrap();
        let grad = leaf
            .mul(&weights)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap()
            .wrt_input(&leaf)
            .unwrap();
        let expected = if dtype == DType::F16 { 0.0 } else { 1.0 };
        assert_eq!(grad.item().unwrap(), expected);
    }
}

// ------------------------------------------------------------------
// Demand-driven rules: an untraced input costs nothing
// ------------------------------------------------------------------

type BinaryRule<'a> = dyn Fn(&Tensor, &Tensor) -> Result<Tensor> + 'a;

/// Differentiate `op(a, b)` with each operand traced or not, checking that
/// every traced/untraced combination yields the gradients the fully traced one
/// does. Returns the kernels the backward pass launched for
/// `[both, only a, only b]`.
fn launches_by_demand(op: &BinaryRule<'_>, a: &Tensor, b: &Tensor) -> [Vec<String>; 3] {
    let run = |need_a: bool, need_b: bool| {
        let leaf = |t: &Tensor, need: bool| if need { t.traced() } else { Ok(t.clone()) };
        let (a, b) = (leaf(a, need_a).unwrap(), leaf(b, need_b).unwrap());
        let out = op(&a, &b).unwrap();
        let (grads, launched) = launches::during(|| out.backward().unwrap());
        assert_eq!(grads.len(), usize::from(need_a) + usize::from(need_b));
        let grad = |t: &Tensor, need: bool| need.then(|| v(&grads.wrt_input(t).unwrap()));
        ((grad(&a, need_a), grad(&b, need_b)), launched)
    };
    let ((da, db), both) = run(true, true);
    let (only_a, a_launches) = run(true, false);
    let (only_b, b_launches) = run(false, true);
    assert_eq!(only_a, (da, None));
    assert_eq!(only_b, (None, db));

    let untraced = op(a, b).unwrap();
    assert!(matches!(untraced.backward(), Err(Error::NotTraced { .. })));
    [both, a_launches, b_launches]
}

#[test]
fn matmul_launches_only_the_needed_products() {
    let a = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    // Batched against an unbatched `a`, so `a`'s gradient is also reduced.
    let b = t(&[0.5; 12], [2, 3, 2]);
    let launched = launches_by_demand(&|a, b| a.matmul(b), &a, &b);
    let products = launched.map(|l| l.iter().filter(|k| *k == "matmul").count());
    assert_eq!(products, [2, 1, 1]);
}

#[test]
fn conv2d_launches_only_the_needed_gradient_kernels() {
    let x = t(&(0..32).map(|i| i as f32).collect::<Vec<_>>(), [1, 2, 4, 4]);
    let w = t(
        &(0..24).map(|i| i as f32 * 0.5).collect::<Vec<_>>(),
        [3, 2, 2, 2],
    );
    let conv = |x: &Tensor, w: &Tensor| x.conv2d(w, (2, 1), (1, 0), (1, 1));
    assert_eq!(
        launches_by_demand(&conv, &x, &w),
        [
            vec!["Conv2dInputGrad", "Conv2dWeightGrad"],
            vec!["Conv2dInputGrad"],
            vec!["Conv2dWeightGrad"],
        ]
    );
}

#[test]
fn every_other_two_input_rule_does_less_work_for_one_input() {
    let a = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    let b = t(&[4.0, 2.0], [2]);
    let mask = Tensor::from_vec(vec![true, false, false, true], [2, 2], &CPU).unwrap();
    let rules: [(&str, &BinaryRule<'_>); 6] = [
        ("mul", &|a, b| a.mul(b)),
        ("div", &|a, b| a.div(b)),
        ("maximum", &|a, b| a.maximum(b)),
        ("minimum", &|a, b| a.minimum(b)),
        ("where_cond", &|a, b| mask.where_cond(a, b)),
        ("mse_loss", &|a, b| a.sum(0)?.mse_loss(b)),
    ];
    for (name, rule) in rules {
        let [both, only_a, only_b] = launches_by_demand(rule, &a, &b);
        assert!(only_a.len() < both.len(), "{name}: {only_a:?} vs {both:?}");
        // `d(target)` is the negation of `d(pred)`, so it saves nothing.
        assert!(
            only_b.len() < both.len() || name == "mse_loss",
            "{name}: {only_b:?} vs {both:?}"
        );
    }
}

#[test]
fn a_frozen_operand_keeps_only_what_the_other_gradient_reads() {
    let buffer = |t: &Tensor| match t.storage() {
        crate::storage::Storage::Cpu(crate::storage::CpuStorage::F32(data)) => Arc::downgrade(data),
        _ => unreachable!("an f32 CPU tensor"),
    };
    let input = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]).traced().unwrap();
    let weight = t(&[1.0, 0.0, 0.0, 1.0], [2, 2]);
    let (input_buffer, weight_buffer) = (buffer(&input), buffer(&weight));

    let out = input.matmul(&weight).unwrap();
    drop((input, weight));
    assert!(
        weight_buffer.upgrade().is_some(),
        "d(input) reads the weight"
    );
    assert!(
        input_buffer.upgrade().is_none(),
        "only d(weight) reads the input"
    );
    drop(out);
    assert!(weight_buffer.upgrade().is_none());
}

#[test]
fn an_untraced_op_never_builds_its_backward() {
    let a = t(&[1.0], [1]);
    let out = record("probe", a.clone(), &[&a], |_| -> BackwardFn {
        panic!("built a backward no walk can reach")
    });
    assert!(out.node().is_none());
}

#[test]
fn tied_and_frozen_weights_agree_with_the_unskipped_rules() {
    // w is used on both sides of the tie and `frozen` sits between the uses:
    // y = sum(((x·w)·frozen)·wᵀ). Freezing must change which gradients exist,
    // not the value of the ones that do.
    let x = t(&[1.0, -2.0, 0.5, 3.0], [2, 2]);
    let w = Param::new(t(&[0.5, 1.0, -1.0, 2.0], [2, 2]));
    let mut mid = Param::new(t(&[2.0, 0.0, 1.0, 1.0], [2, 2]));
    let grads = |mid: &Param| {
        let tied = w.get(Mode::TRAIN);
        x.matmul(&tied)
            .and_then(|h| h.matmul(&mid.get(Mode::TRAIN)))
            .and_then(|h| h.matmul(&tied.transpose(0, 1)?))
            .and_then(|y| y.backward())
            .unwrap()
    };
    let trained = grads(&mid);
    assert_eq!(trained.len(), 2);
    mid.freeze();
    let frozen = grads(&mid);
    assert_eq!(frozen.len(), 1);
    assert_eq!(v(&frozen.wrt(&w).unwrap()), v(&trained.wrt(&w).unwrap()));
}

// ------------------------------------------------------------------
// Custom rules and explicit cotangents
// ------------------------------------------------------------------

#[test]
fn a_custom_rule_replaces_the_graph_of_its_value_and_sees_what_is_needed() {
    let a = t(&[1.0, 2.0], [2]).traced().unwrap();
    let b = t(&[3.0, 4.0], [2]);
    // `value` carries a graph of its own; only the custom rule may run.
    let value = a.mul(&b).unwrap();
    let out = Tensor::with_gradient("custom", &value, &[&a, &b], |ctx, g| {
        assert!(ctx.needs(0) && !ctx.needs(1));
        // The entry for the unneeded input is ignored, however wrong.
        Ok(vec![Some(g.mul_scalar(10.0)?), Some(g.sum_all()?)])
    })
    .unwrap();
    assert_eq!(v(&out), v(&value));
    let grads = out.mul_scalar(2.0).unwrap().backward().unwrap();
    assert_eq!(grads.len(), 1);
    assert_eq!(v(&grads.wrt_input(&a).unwrap()), vec![20.0, 20.0]);

    // `None` for a needed input is an answer, not an error.
    let cut = Tensor::with_gradient("cut", &a, &[&a], |_, _| Ok(vec![None])).unwrap();
    assert!(cut.backward().unwrap().is_empty());
}

#[test]
fn a_custom_rule_without_traced_inputs_records_nothing() {
    let x = t(&[1.0], [1]);
    let value = x.traced().unwrap();
    let out = Tensor::with_gradient("custom", &value, &[&x], |_, _| unreachable!()).unwrap();
    assert!(out.node().is_none());

    let ints = Tensor::from_vec(vec![1i64], [1], &CPU).unwrap();
    assert!(matches!(
        Tensor::with_gradient("custom", &ints, &[&value], |_, _| unreachable!()),
        Err(Error::InvalidArg { op: "custom", .. })
    ));
}

#[test]
fn what_a_custom_rule_returns_is_checked_and_its_errors_pass_through() {
    let x = t(&[1.0, 2.0], [2]).traced().unwrap();
    let fail = |rule: fn(&Tensor) -> Result<Vec<Option<Tensor>>>| {
        let out = Tensor::with_gradient("custom", &x, &[&x], move |_, g| rule(g)).unwrap();
        out.backward().err().expect("the rule is wrong")
    };
    assert!(matches!(
        fail(|_| Ok(vec![])),
        Error::InvalidArg { op: "custom", .. }
    ));
    assert!(matches!(
        fail(|g| Ok(vec![Some(g.clone()), None])),
        Error::InvalidArg { op: "custom", .. }
    ));
    assert_eq!(
        fail(|g| Ok(vec![Some(g.reshape([2, 1])?)])).to_string(),
        "custom: shape mismatch: lhs [2] vs rhs [2, 1]"
    );
    assert_eq!(
        fail(|g| Ok(vec![Some(g.to_dtype(DType::F16)?)])).to_string(),
        "custom: dtype mismatch: expected f32, got f16 (no implicit promotion; cast explicitly \
         with to_dtype)"
    );
    assert!(matches!(
        fail(|_| Err(Error::invalid_arg("mine", "no"))),
        Error::InvalidArg { op: "mine", .. }
    ));
}

#[test]
fn an_explicit_cotangent_replaces_the_ones() {
    let x = t(&[1.0, 2.0, 3.0], [3]).traced().unwrap();
    let y = x.mul(&x).unwrap();
    let seeded = |c: Tensor| y.backward_with(&BackwardOptions::new().with_cotangent(c));

    // A traced cotangent is a constant of the walk: only `x` is a leaf.
    let c = t(&[1.0, 0.0, -1.0], [3]).traced().unwrap();
    let grads = seeded(c).unwrap();
    assert_eq!(grads.len(), 1);
    assert_eq!(v(&grads.wrt_input(&x).unwrap()), vec![2.0, 0.0, -6.0]);

    assert!(matches!(
        seeded(t(&[1.0], [1])),
        Err(Error::ShapeMismatch {
            op: "backward_with",
            ..
        })
    ));
    assert!(matches!(
        seeded(Tensor::ones([3], DType::F64, &CPU).unwrap()),
        Err(Error::DTypeMismatch {
            op: "backward_with",
            ..
        })
    ));
}

#[test]
fn anomaly_detection_names_the_first_op_with_a_non_finite_gradient() {
    let checked = BackwardOptions::new().with_anomaly_detection(true);
    let blame = |t: &Tensor| t.backward_with(&checked).err().map(|e| e.to_string());

    // 1/0 appears in `ln`'s gradient, and `mul` upstream of it only spreads it.
    let x = t(&[0.0, 1.0], [2]).traced().unwrap();
    let y = x.mul(&x).unwrap().ln().unwrap().mul_scalar(2.0).unwrap();
    assert_eq!(
        blame(&y).unwrap(),
        "backward_with: non-finite gradient at `ln`: the gradient it computed for input 0"
    );
    // The same graph is fine without the check, and a healthy one with it.
    assert!(!y.backward().unwrap().all_finite().unwrap());
    let healthy = x.mul(&x).unwrap();
    assert_eq!(blame(&healthy), None);
    assert!(healthy.backward().unwrap().all_finite().unwrap());

    // Two finite f16 contributions whose sum leaves the f16 range: no rule
    // computed an infinity, the fan-in into `mul_scalar`'s output did.
    let h = Tensor::ones([1], DType::F16, &CPU)
        .unwrap()
        .traced()
        .unwrap();
    let h = h.mul_scalar(1.0).unwrap();
    let big = || h.mul_scalar(60_000.0).unwrap();
    assert_eq!(
        blame(&big().add(&big()).unwrap()).unwrap(),
        "backward_with: non-finite gradient at `mul_scalar`: the accumulated gradient of its \
         output, as f16"
    );
}

#[test]
fn anomaly_detection_covers_leaves_the_seed_and_every_accumulation() {
    let checked = BackwardOptions::new().with_anomaly_detection(true);
    let blame = |t: &Tensor| match t.backward_with(&checked) {
        Err(Error::NonFiniteGrad { node, msg, .. }) => (node, msg),
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("the anomaly went unnoticed"),
    };

    // Two finite contributions overflow in the leaf itself.
    let z = t(&[0.0, 0.0], [2]).traced().unwrap();
    let big = |x: &Tensor, by: f64| x.mul_scalar(by).unwrap();
    let y = big(&z, 3e38).add(&big(&z, 3e38)).unwrap();
    let (node, msg) = blame(&y.sum_all().unwrap());
    assert_eq!(node, "traced");
    assert!(
        msg.contains("shape [2]") && msg.contains("mul_scalar"),
        "{msg}"
    );

    // Two leaves of one parameter, either side of a `set`, overflow only when
    // their gradients meet under the shared key.
    let mut p = Param::new(t(&[1.0], [1]));
    let before = big(&p.get(Mode::TRAIN), 3e38);
    p.set(t(&[2.0], [1])).unwrap();
    let y = before.sub(&big(&p.get(Mode::TRAIN), -3e38)).unwrap();
    assert_eq!(blame(&y).0, "Param::get");

    // The root is a leaf, so no rule ever runs: only the seed can be wrong.
    let seed = |c: &[f32]| {
        z.backward_with(&checked.clone().with_cotangent(t(c, [2])))
            .err()
            .map(|e| e.to_string())
    };
    assert_eq!(
        seed(&[f32::NAN, 1.0]).unwrap(),
        "backward_with: non-finite gradient at `traced`: the cotangent the walk starts from"
    );
    assert_eq!(seed(&[2.0, 1.0]), None);
}

#[test]
fn anomaly_detection_names_the_earliest_of_several_anomalies() {
    // Three rules feed `mid`, in this order: two finite gradients whose sum
    // overflows, then one that is infinite by itself.
    let x = t(&[1.0], [1]).traced().unwrap();
    let mid = x.mul_scalar(1.0).unwrap();
    let rule = |op, by: f64| {
        Tensor::with_gradient(op, &mid, &[&mid], move |_, g| {
            Ok(vec![Some(g.mul_scalar(by)?)])
        })
        .unwrap()
    };
    let y = Tensor::cat(
        &[
            &rule("first", 2e38),
            &rule("second", 2e38),
            &rule("third", 1e39),
        ],
        0,
    );
    let checked = BackwardOptions::new().with_anomaly_detection(true);
    match y.unwrap().backward_with(&checked) {
        Err(Error::NonFiniteGrad { node, msg, .. }) => {
            assert_eq!(node, "mul_scalar");
            assert!(msg.contains("`second`"), "{msg}");
        }
        other => panic!("{:?}", other.err()),
    }
}

#[test]
fn accumulation_errors_name_the_method_that_was_called() {
    // The parameter changes dtype between two reads that share a gradient.
    let mut p = Param::new(t(&[1.0], [1]));
    let wide = p.get(Mode::TRAIN).to_dtype(DType::F16).unwrap();
    p.set(p.value().to_dtype(DType::F16).unwrap()).unwrap();
    let y = wide.add(&p.get(Mode::TRAIN)).unwrap();
    assert!(matches!(
        y.into_backward(),
        Err(Error::DTypeMismatch {
            op: "into_backward",
            ..
        })
    ));
}

#[test]
fn all_finite_is_not_fooled_by_large_or_empty_gradients() {
    assert!(Grads::from_pairs(HashMap::new()).all_finite().unwrap());
    let grads = |values: &[f32]| {
        Grads::from_pairs(HashMap::from([
            (GradKey::fresh(), t(&[1.0], [1])),
            (GradKey::fresh(), t(values, [values.len()])),
        ]))
    };
    // Their squares overflow; the gradients do not.
    let large = grads(&[f32::MAX, f32::MAX]);
    assert!(large.all_finite().unwrap());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!grads(&[0.0, bad]).all_finite().unwrap());
    }
}

// ------------------------------------------------------------------
// Differentiable gradients
// ------------------------------------------------------------------

fn create_graph() -> BackwardOptions {
    BackwardOptions::new().with_create_graph(true)
}

#[test]
fn gradients_are_traced_only_on_request_and_only_where_they_depend_on_a_leaf() {
    let x = t(&[3.0], [1]).traced().unwrap();
    let cube = x.mul(&x).unwrap().mul(&x).unwrap();
    let slope = |options| {
        let grads = cube.backward_with(&options).unwrap();
        grads.wrt_input(&x).unwrap()
    };
    assert!(slope(BackwardOptions::new()).node().is_none());
    let traced = slope(create_graph());
    assert!(traced.node().is_some());
    assert_eq!(v(&traced), vec![27.0]);

    // The slope of a linear function is a constant.
    let line = x.mul_scalar(2.0).unwrap().backward_with(&create_graph());
    assert!(line.unwrap().wrt_input(&x).unwrap().node().is_none());
}

#[test]
fn a_first_order_custom_rule_yields_a_gradient_that_cannot_be_differentiated() {
    let x = t(&[2.0], [1]).traced().unwrap();
    let c = t(&[5.0], [1]).traced().unwrap();
    // y = c·opaque(x)·x, with d(opaque)/dx = 3.
    let y = Tensor::with_gradient("opaque", &x, &[&x], |_, g| {
        assert!(g.node().is_none());
        Ok(vec![Some(g.mul_scalar(3.0)?)])
    });
    let y = y.unwrap().mul(&x).unwrap().mul(&c).unwrap();
    let grads = y.backward_with(&create_graph()).unwrap();
    let dx = grads.wrt_input(&x).unwrap();
    assert_eq!(v(&dx), vec![40.0]);
    assert_eq!(v(&y.backward().unwrap().wrt_input(&x).unwrap()), vec![40.0]);

    // d(dx) runs into the rule, whichever leaf it is taken for.
    let blocked = |t: &Tensor| t.backward().err().map(|e| e.to_string());
    assert!(
        blocked(&dx)
            .unwrap()
            .starts_with("opaque: its gradient cannot be")
    );
    assert!(matches!(
        dx.backward(),
        Err(Error::NotDifferentiable { op: "opaque" })
    ));
    // d(dc) does not: dy/dc = opaque(x)·x never went through the rule.
    let dc = grads.wrt_input(&c).unwrap();
    assert_eq!(blocked(&dc), None);
}

#[test]
fn a_traced_cotangent_is_differentiated_through_only_when_a_graph_is_created() {
    // g = d(x³)/dx · c², at x = 2 and c = 3.
    let x = t(&[2.0], [1]).traced().unwrap();
    let c = t(&[3.0], [1]).traced().unwrap();
    let y = x.pow(3.0).unwrap();
    let cotangent = || c.mul(&c).unwrap();
    for options in [
        create_graph().with_cotangent(cotangent()),
        BackwardOptions::new()
            .with_cotangent(cotangent())
            .with_create_graph(true),
    ] {
        let g = y.backward_with(&options).unwrap().wrt_input(&x).unwrap();
        assert_eq!(v(&g), vec![108.0]);
        let second = g.backward().unwrap();
        assert_eq!(v(&second.wrt_input(&x).unwrap()), vec![108.0]);
        assert_eq!(v(&second.wrt_input(&c).unwrap()), vec![72.0]);
    }

    let options = BackwardOptions::new().with_cotangent(cotangent());
    let grads = y.backward_with(&options).unwrap();
    assert_eq!(grads.len(), 1);
    assert!(grads.wrt_input(&x).unwrap().node().is_none());

    // The options keep what they were given, and nothing else does.
    let cotangent = cotangent();
    let node = Arc::downgrade(cotangent.node().unwrap());
    let options = create_graph().with_cotangent(cotangent);
    let grads = y.backward_with(&options).unwrap();
    drop(options);
    assert!(node.upgrade().is_some(), "the gradient refers to it");
    drop(grads);
    assert!(node.upgrade().is_none());
}

#[test]
fn creating_a_graph_composes_with_the_other_options() {
    let x = t(&[1.0, 2.0], [2]).traced().unwrap();
    let y = x.mul(&x).unwrap().mul(&x).unwrap();
    // d/dx (c·3x²) = 6cx
    let options = create_graph()
        .with_cotangent(t(&[1.0, 10.0], [2]))
        .with_anomaly_detection(true);
    let slope = y.backward_with(&options).unwrap().wrt_input(&x).unwrap();
    assert_eq!(v(&slope), vec![3.0, 120.0]);
    let second = slope.backward_with(&options).unwrap();
    assert_eq!(v(&second.wrt_input(&x).unwrap()), vec![6.0, 1200.0]);

    // 1/x is finite at 1e-30 and its derivative is not.
    let x = t(&[1e-30], [1]).traced().unwrap();
    let slope = x
        .ln()
        .unwrap()
        .backward_with(&options.with_cotangent(t(&[1.0], [1])));
    let slope = slope.unwrap().wrt_input(&x).unwrap();
    let checked = BackwardOptions::new().with_anomaly_detection(true);
    assert!(matches!(
        slope.backward_with(&checked),
        Err(Error::NonFiniteGrad { node: "div", .. })
    ));
}

#[test]
fn a_traced_gradient_keeps_its_graph_alive_and_nothing_else_does() {
    let x = t(&[0.5, -0.5], [2]).traced().unwrap();
    let interior = x.tanh().unwrap();
    let node = Arc::downgrade(interior.node().unwrap());
    let loss = interior.exp().unwrap();
    drop(interior);
    let grads = loss.into_backward_with(&create_graph()).unwrap();
    // The walk cannot free what the gradient still refers to.
    assert!(node.upgrade().is_some());
    let slope = grads.wrt_input(&x).unwrap();
    drop(grads);
    assert!(slope.backward().is_ok());
    drop(slope);
    assert!(node.upgrade().is_none());
}

#[test]
fn an_optimizer_step_does_not_keep_the_graph_of_a_traced_gradient() {
    use crate::nn::{Forward, Linear};
    let mut rng = crate::rng::Rng::seed(0);
    let mut model = Linear::new(2, 1, &CPU, &mut rng).unwrap();
    let mut optimizer = crate::optim::Adam::new(0.1);
    let y = model.forward(&t(&[1.0, 2.0], [1, 2]), Mode::TRAIN).unwrap();
    let y = y.exp().unwrap();
    let node = Arc::downgrade(y.node().unwrap());
    let grads = y.into_backward_with(&create_graph()).unwrap();
    assert!(node.upgrade().is_some());
    optimizer.step(&mut model, grads).unwrap();
    assert!(node.upgrade().is_none(), "the moments hold the graph");
}

#[test]
fn clipping_traced_gradients_is_differentiated_through_the_norm() {
    let x = Tensor::from_vec(vec![2.0f64], [1], &CPU).unwrap();
    let (x, y) = (
        x.traced().unwrap(),
        x.mul_scalar(1.5).unwrap().traced().unwrap(),
    );
    let f64s = |t: &Tensor| t.to_vec::<f64>().unwrap();
    let clipped = |loss: &Tensor, max_norm| {
        let grads = loss.backward_with(&create_graph()).unwrap();
        grads.clip_norm(max_norm).unwrap()
    };
    let square = |t: &Tensor| t.mul(t).unwrap();

    // One gradient clips to its sign, whose derivative is zero.
    let sign = clipped(&square(&x), 1.0).wrt_input(&x).unwrap();
    assert_eq!(f64s(&sign), vec![1.0]);
    let second = sign.backward().unwrap().wrt_input(&x).unwrap();
    assert!(f64s(&second)[0].abs() < 1e-15);

    // Two depend on each other: with gradients (2x, 2y) = (4, 6), the first
    // clips to x/√(x² + y²), at whatever magnitude.
    for scale in [1.0, 1e-200, 1e200] {
        let loss = square(&x)
            .add(&square(&y))
            .unwrap()
            .mul_scalar(scale)
            .unwrap();
        let norm = 13f64.sqrt();
        let grads = clipped(&loss, scale);
        let dx = grads.wrt_input(&x).unwrap();
        assert!((f64s(&dx)[0] / (scale * 2.0 / norm) - 1.0).abs() < 1e-14);
        let second = dx.backward().unwrap();
        let [dxx, dxy] = [&x, &y].map(|t| f64s(&second.wrt_input(t).unwrap())[0] / scale);
        assert!((dxx - 9.0 / norm.powi(3)).abs() < 1e-13, "{dxx}");
        assert!((dxy + 6.0 / norm.powi(3)).abs() < 1e-13, "{dxy}");
    }

    // Within budget nothing is divided.
    let kept = clipped(&square(&x), 10.0).wrt_input(&x).unwrap();
    let second = kept.backward().unwrap().wrt_input(&x).unwrap();
    assert_eq!(f64s(&second), vec![2.0]);

    // The norm depends on every gradient, one of an opaque rule included.
    let opaque = Tensor::with_gradient("opaque", &y, &[&y], |_, g| Ok(vec![Some(g.clone())]));
    let loss = square(&x).add(&opaque.unwrap()).unwrap();
    let dx = clipped(&loss, 1.0).wrt_input(&x).unwrap();
    assert!(matches!(
        dx.backward(),
        Err(Error::NotDifferentiable { op: "opaque" })
    ));
}

#[test]
fn clipping_traced_gradients_of_several_dtypes() {
    let narrow = t(&[3.0], [1]).traced().unwrap();
    let wide = Tensor::from_vec(vec![4.0f64], [1], &CPU)
        .unwrap()
        .traced()
        .unwrap();
    let grads = |options: &BackwardOptions| {
        let half = |t: &Tensor| t.mul(t).unwrap().mul_scalar(0.5).unwrap();
        let first = half(&narrow).backward_with(options).unwrap();
        first
            .merge(half(&wide).backward_with(options).unwrap())
            .unwrap()
    };
    for options in [BackwardOptions::new(), create_graph()] {
        let clipped = grads(&options).clip_norm(1.0).unwrap();
        assert!((v(&clipped.wrt_input(&narrow).unwrap())[0] - 0.6).abs() < 1e-6);
        let wide = clipped.wrt_input(&wide).unwrap().to_vec::<f64>().unwrap();
        assert!((wide[0] - 0.8).abs() < 1e-6);
    }
}

#[test]
fn second_order_pooling_launches_do_not_grow_with_the_kernel() {
    let launched = |size: usize, kernel: usize| {
        let mut rng = crate::rng::Rng::seed(0);
        let x = Tensor::randn([1, 1, size, size], DType::F32, &CPU, &mut rng);
        let x = x.unwrap().traced().unwrap();
        let y = x.max_pool2d((kernel, kernel), (1, 1), (0, 0)).unwrap();
        let slope = y.mul(&y).unwrap().backward_with(&create_graph()).unwrap();
        let slope = slope.wrt_input(&x).unwrap();
        launches::during(|| slope.backward().unwrap()).1.len()
    };
    let small = launched(8, 2);
    assert!(small < 40, "{small} kernels");
    // Overlapping windows, and a global pool with a single one.
    assert_eq!(launched(8, 5), small);
    assert_eq!(launched(16, 16), small);
}

#[test]
fn a_transform_walks_only_towards_its_input() {
    let x = t(&[0.1, 0.2, 0.3, 0.4], [2, 2]);
    let w = Param::new(t(&[1.0, -1.0, 0.5, 2.0], [2, 2]));
    let matmuls = |log: Vec<String>| log.iter().filter(|k| *k == "matmul").count();

    let transform = Arc::new(());
    let input = fork(&x, &transform);
    let y = input.matmul(&w.get(Mode::TRAIN)).unwrap().tanh().unwrap();
    assert!(depends_beyond(&y, &input));
    let (slope, log) = launches::during(|| pull("test", &y, &input, None, true).unwrap().unwrap());
    // d(x), and not d(w).
    assert_eq!(matmuls(log), 1);

    // The input is no leaf of what is computed from the result. Its gradient
    // would be a fourth product, on top of w by its two uses and of g.
    let (grads, log) = launches::during(|| slope.backward().unwrap());
    assert_eq!(grads.len(), 1);
    assert_eq!(matmuls(log), 3);

    // On its own, a fork leads to nothing an ordinary backward could report.
    assert!(matches!(
        input.exp().unwrap().backward(),
        Err(Error::NotTraced { op: "backward" })
    ));
}

#[test]
fn a_deep_second_order_graph_is_walked_and_dropped_iteratively() {
    on_a_small_stack(|| {
        let x = t(&[0.5], [1]).traced().unwrap();
        let mut y = x.clone();
        for _ in 0..3_000 {
            y = y.tanh().unwrap();
        }
        let grads = y.into_backward_with(&create_graph()).unwrap();
        let slope = grads.wrt_input(&x).unwrap();
        drop(grads);
        assert_eq!(slope.into_backward().unwrap().len(), 1);
    });
}

// ------------------------------------------------------------------
// Mode / Param interaction
// ------------------------------------------------------------------

#[test]
fn eval_mode_and_frozen_params_record_nothing() {
    let mut p = Param::new(t(&[1.0, 2.0], [2]));
    assert!(p.get(Mode::EVAL).node().is_none());
    assert!(p.get(Mode::TRAIN.frozen()).node().is_none());
    assert!(p.get(Mode::EVAL.recorded()).node().is_some());

    p.freeze();
    assert!(p.get(Mode::TRAIN).node().is_none());
    let out = p.get(Mode::TRAIN).mul_scalar(2.0).unwrap();
    assert!(out.node().is_none());
    assert!(out.backward().is_err());

    p.unfreeze();
    assert!(p.get(Mode::TRAIN).node().is_some());
}

#[test]
fn param_set_rebuilds_the_leaf_and_leaves_a_live_graph_intact() {
    let mut p = Param::new(t(&[2.0], [1]));
    let y = p.get(Mode::TRAIN).mul(&p.get(Mode::TRAIN)).unwrap();
    p.set(t(&[10.0], [1])).unwrap();
    // The live graph kept the value it was built from — differentiating
    // it still yields 2·2, not 2·10 — and the identity is unchanged, so
    // the gradient is still found under the parameter's key.
    let g = y.backward().unwrap();
    assert_eq!(v(&g.wrt(&p).unwrap()), vec![4.0]);

    // The fresh leaf is a *different* node carrying the same key.
    let g2 = p
        .get(Mode::TRAIN)
        .mul(&p.get(Mode::TRAIN))
        .unwrap()
        .backward()
        .unwrap();
    assert_eq!(v(&g2.wrt(&p).unwrap()), vec![20.0]);
}

// ------------------------------------------------------------------
// Grads — the linear surface
// ------------------------------------------------------------------

fn grads_of(x: &Tensor, scale: f64) -> (Tensor, Grads) {
    let xt = x.traced().unwrap();
    let g = xt.mul_scalar(scale).unwrap().backward().unwrap();
    (xt, g)
}

#[test]
fn merge_unions_keys_and_sums_the_overlap() {
    let x = t(&[1.0, 1.0], [2]);
    let xt = x.traced().unwrap();
    let a = xt.mul_scalar(2.0).unwrap().backward().unwrap();
    let b = xt.mul_scalar(5.0).unwrap().backward().unwrap();
    let (yt, c) = grads_of(&t(&[1.0], [1]), 3.0);

    let merged = a.merge(b).unwrap().merge(c).unwrap();
    assert_eq!(merged.len(), 2);
    assert_eq!(v(&merged.wrt_input(&xt).unwrap()), vec![7.0, 7.0]);
    assert_eq!(v(&merged.wrt_input(&yt).unwrap()), vec![3.0]);
}

#[test]
fn repeated_reduced_grads_merges_retain_the_wide_accumulator() {
    for dtype in [DType::F16, DType::BF16] {
        let x = Tensor::ones((), dtype, &CPU).unwrap().traced().unwrap();
        let one_grad = || x.mul_scalar(1.0).unwrap().backward().unwrap();
        let mut merged = one_grad();
        for _ in 1..4096 {
            merged = merged.merge(one_grad()).unwrap();
        }
        let grad = merged.wrt_input(&x).unwrap();
        assert_eq!(grad.dtype(), dtype);
        assert_eq!(grad.item().unwrap(), 4096.0);
    }
}

#[test]
fn scale_multiplies_every_entry() {
    let (xt, g) = grads_of(&t(&[1.0, 1.0], [2]), 4.0);
    let g = g.scale(0.25).unwrap();
    assert_eq!(v(&g.wrt_input(&xt).unwrap()), vec![1.0, 1.0]);

    let (_, g) = grads_of(&t(&[1.0], [1]), 1.0);
    assert!(matches!(
        g.scale(f64::NAN),
        Err(Error::InvalidArg { op: "scale", .. })
    ));
}

#[test]
fn clip_norm_only_bites_above_the_budget() {
    // Two leaves with gradients [3, 0] and [4]: global norm 5.
    let a = t(&[1.0, 1.0], [2]).traced().unwrap();
    let b = t(&[1.0], [1]).traced().unwrap();
    let build = || {
        let lhs = a.mul(&t(&[3.0, 0.0], [2])).unwrap();
        let rhs = b.mul_scalar(4.0).unwrap();
        lhs.sum_all().unwrap().add(&rhs.sum_all().unwrap()).unwrap()
    };

    // Under budget: untouched.
    let g = build().backward().unwrap().clip_norm(10.0).unwrap();
    assert_eq!(v(&g.wrt_input(&a).unwrap()), vec![3.0, 0.0]);
    assert_eq!(v(&g.wrt_input(&b).unwrap()), vec![4.0]);

    // Over budget: scaled by 1/5 to land on it.
    let g = build().backward().unwrap().clip_norm(1.0).unwrap();
    assert_close(&g.wrt_input(&a).unwrap(), &[0.6, 0.0]);
    assert_close(&g.wrt_input(&b).unwrap(), &[0.8]);

    let g = build().backward().unwrap();
    assert!(matches!(
        g.clip_norm(0.0),
        Err(Error::InvalidArg {
            op: "clip_norm",
            ..
        })
    ));
}

#[test]
fn norm_is_the_value_clip_norm_measures_against_its_budget() {
    // Two leaves with gradients [3, 0] and [4]: global norm exactly 5 in f64.
    let a = t(&[1.0, 1.0], [2]).traced().unwrap();
    let b = t(&[1.0], [1]).traced().unwrap();
    let build = || {
        let lhs = a.mul(&t(&[3.0, 0.0], [2])).unwrap();
        let rhs = b.mul_scalar(4.0).unwrap();
        lhs.sum_all().unwrap().add(&rhs.sum_all().unwrap()).unwrap()
    };

    let g = build().backward().unwrap();
    assert_eq!(g.norm().unwrap(), 5.0);

    // A clip that does not trigger leaves the norm alone…
    let g = g.clip_norm(10.0).unwrap();
    assert_eq!(g.norm().unwrap(), 5.0);

    // …and one that does reports the clipped gradients: the budget itself.
    let g = g.clip_norm(1.0).unwrap();
    assert!((g.norm().unwrap() - 1.0).abs() < 1e-6);
}

/// The squares of these gradients leave the `f32` range, and in some the
/// largest element's reciprocal or the clip factor does too. The norms do not,
/// so each is measured and clipped like any other.
#[test]
fn norm_and_clip_survive_extreme_gradients() {
    let near = |got: f64, want: f64| (got - want).abs() <= 1e-5 * want.abs() + 1e-36;
    crate::backend::for_each_test_device(|device| {
        for (values, budget) in [
            (vec![1e20f32; 4], 1.0),
            (vec![1e-25; 4], 1e-26),
            (vec![8.6e37, 1.0], 1.0),
            (vec![3e38, 3e38], 1.0),
            (vec![1e38], 1.0),
            (vec![8e37; 16], 1.0),
            (vec![1e30], 1e-20),
        ] {
            let what = format!("{values:?} on {device}");
            let want = values.iter().map(|&g| f64::from(g).powi(2)).sum::<f64>();
            let want = want.sqrt();
            let n = values.len();
            let x = Tensor::ones([n], DType::F32, &device).unwrap();
            let x = x.traced().unwrap();
            let g = Tensor::from_vec(values.clone(), [n], &device).unwrap();
            let grads = x.mul(&g).unwrap().sum_all().unwrap().backward().unwrap();
            let norm = grads.norm().unwrap();
            assert!(near(norm / want, 1.0), "{what}: norm {norm}, want {want}");
            let clipped = grads.clip_norm(budget).unwrap();
            for (got, g) in v(&clipped.wrt_input(&x).unwrap()).into_iter().zip(&values) {
                let want = f64::from(*g) / want * budget;
                assert!(near(f64::from(got), want), "{what}: {got} vs {want}");
            }
        }

        // An infinite gradient is still refused, and zero is zero.
        let x = Tensor::ones([2], DType::F32, &device).unwrap();
        let (_, g) = grads_of(&x, f64::INFINITY);
        assert!(g.norm().unwrap().is_infinite(), "{device}");
        assert!(matches!(
            g.clip_norm(1.0),
            Err(Error::InvalidArg {
                op: "clip_norm",
                ..
            })
        ));
        let (_, g) = grads_of(&x, 0.0);
        assert_eq!(g.norm().unwrap(), 0.0, "{device}");
    });
}

/// Each dtype is measured on its own scale: neither the zero `F32` gradient nor
/// the range of `F32` limits what the `F64` one may hold.
#[test]
fn norm_and_clip_of_mixed_dtypes() {
    for (narrow, wide, budget) in [
        (0.0, 1e-60, 1e-61),
        (0.0, 1e-100, 1.0),
        (3e38, 1e300, 1.0),
        (1e-30, 1e300, 1e-20),
        (3e38, 1e-300, 1.0),
    ] {
        let a = t(&[1.0], [1]).traced().unwrap();
        let b = Tensor::ones([1], DType::F64, &CPU).unwrap();
        let b = b.traced().unwrap();
        let left = a.mul_scalar(narrow).unwrap().to_dtype(DType::F64).unwrap();
        let out = left.add(&b.mul_scalar(wide).unwrap()).unwrap();
        let grads = out.backward().unwrap();
        let want = narrow.hypot(wide);
        let norm = grads.norm().unwrap();
        assert!((norm / want - 1.0).abs() < 1e-6, "{norm} vs {want}");

        let grads = grads.clip_norm(budget).unwrap();
        let factor = budget.min(want);
        let got = grads.wrt_input(&b).unwrap().item().unwrap();
        let want_b = wide / want * factor;
        assert!((got - want_b).abs() <= 1e-6 * want_b, "{got} vs {want_b}");
        let got = grads.wrt_input(&a).unwrap().item().unwrap();
        let want_a = narrow / want * factor;
        assert!(
            (got - want_a).abs() <= 1e-6 * want_a + 1e-44,
            "{got} vs {want_a}"
        );
    }
}

#[test]
fn norm_of_an_empty_grads_is_zero() {
    assert_eq!(Grads::from_pairs(HashMap::new()).norm().unwrap(), 0.0);
}

#[test]
fn clip_norm_of_an_empty_grads_is_a_no_op() {
    let g = Grads::from_pairs(HashMap::new());
    assert!(g.is_empty());
    let g = g.clip_norm(1.0).unwrap();
    assert_eq!(g.len(), 0);
}

#[test]
fn reduced_clip_norm_widens_before_square_and_sum() {
    for dtype in [DType::F16, DType::BF16] {
        let x = Tensor::ones([4096], dtype, &CPU).unwrap().traced().unwrap();
        let grads = x.sum_all().unwrap().backward().unwrap();
        let clipped = grads.clip_norm(32.0).unwrap().wrt_input(&x).unwrap();
        assert_eq!(clipped.dtype(), dtype);
        assert!(
            clipped
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|&value| value == 0.5)
        );
    }
}

#[test]
fn lookups_are_loud_about_the_wrong_binding() {
    let x = t(&[1.0, 2.0], [2]);
    let (xt, g) = grads_of(&x, 2.0);

    // The original, untraced tensor.
    assert!(matches!(
        g.wrt_input(&x),
        Err(Error::NotTraced { op: "wrt_input" })
    ));
    // An interior value rather than the leaf.
    let interior = xt.mul_scalar(1.0).unwrap();
    assert!(matches!(
        g.wrt_input(&interior),
        Err(Error::InvalidArg {
            op: "wrt_input",
            ..
        })
    ));
    // A leaf that took no part in the computation.
    let other = t(&[1.0], [1]).traced().unwrap();
    assert!(matches!(
        g.wrt_input(&other),
        Err(Error::InvalidArg {
            op: "wrt_input",
            ..
        })
    ));
    // An untrained parameter.
    let p = Param::new(t(&[1.0], [1]));
    assert!(matches!(g.wrt(&p), Err(Error::NotTraced { op: "wrt" })));
}

#[test]
fn take_and_contains_drain_by_key() {
    let p = Param::new(t(&[2.0], [1]));
    let mut g = p
        .get(Mode::TRAIN)
        .mul_scalar(3.0)
        .unwrap()
        .backward()
        .unwrap();
    assert!(g.contains(p.grad_key()));
    assert_eq!(v(&g.take(p.grad_key()).unwrap().unwrap()), vec![3.0]);
    assert!(!g.contains(p.grad_key()));
    assert!(g.take(p.grad_key()).unwrap().is_none());
    assert!(g.is_empty());
}

// ------------------------------------------------------------------
// Leak / capture discipline
// ------------------------------------------------------------------

#[test]
fn a_dropped_sigmoid_chain_frees_every_node() {
    // The detached-output capture rule: `sigmoid`'s backward needs its own
    // output, and capturing the *traced* one would make node → closure →
    // node an `Arc` cycle that never frees. Strong counts are the witness.
    let leaf = t(&[0.5, -0.25, 0.75], [3]).traced().unwrap();
    let leaf_node = Arc::clone(leaf.node().unwrap());
    assert_eq!(Arc::strong_count(&leaf_node), 2);

    let mut y = leaf.clone();
    for _ in 0..16 {
        y = y.sigmoid().unwrap().tanh().unwrap().mul(&y).unwrap();
    }
    assert!(Arc::strong_count(&leaf_node) > 2);

    // Backward must not extend the graph either.
    let g = y.backward().unwrap();
    assert_eq!(g.len(), 1);
    let count_after_backward = Arc::strong_count(&leaf_node);
    drop(g);

    drop(y);
    drop(leaf);
    assert_eq!(
        Arc::strong_count(&leaf_node),
        1,
        "graph leaked (count after backward was {count_after_backward})"
    );
}

#[test]
fn gradients_carry_no_graph_of_their_own() {
    let xt = t(&[0.5, 1.5], [2]).traced().unwrap();
    let g = xt.sigmoid().unwrap().backward().unwrap();
    assert!(g.wrt_input(&xt).unwrap().node().is_none());
}

// ------------------------------------------------------------------
// 100k-node stress: neither the walk nor the drop may use the stack
// ------------------------------------------------------------------

/// A synthetic identity chain `depth` nodes deep over a rank-0 tensor,
/// built without touching the op layer so the stress test measures the
/// engine rather than 100k kernel launches. Returns the head tensor and a
/// `Weak` to the leaf node (alive iff the graph has not been freed).
fn identity_chain(depth: usize) -> (Tensor, Weak<Node>) {
    let value = Tensor::full((), 1.0, DType::F32, &CPU).unwrap();
    let leaf = Arc::new(Node {
        op: "leaf",
        leaf: Some(Leaf::Keyed(GradKey::fresh())),
        inputs: Vec::new(),
        backward: None,
    });
    let weak = Arc::downgrade(&leaf);
    let mut head = leaf;
    for _ in 0..depth {
        head = Arc::new(Node {
            op: "identity",
            leaf: None,
            inputs: vec![Some(head)],
            backward: Some(Box::new(|_, g: &Tensor| Ok(vec![Some(g.clone())]))),
        });
    }
    let tensor = Tensor::from_parts_traced(value.storage().clone(), value.layout().clone(), head);
    (tensor, weak)
}

/// Run `body` on a thread with a deliberately small stack: a recursive
/// drop or walk over 100k nodes overflows it, an iterative one does not.
fn on_a_small_stack(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(body)
        .expect("spawn")
        .join()
        .expect("the engine must not recurse per node");
}

#[test]
fn dropping_a_100k_node_graph_is_iterative() {
    on_a_small_stack(|| {
        let (head, leaf) = identity_chain(100_000);
        assert!(leaf.upgrade().is_some());
        drop(head);
        assert!(leaf.upgrade().is_none(), "the chain must be freed");
    });
}

#[test]
fn backward_over_a_100k_node_graph_is_iterative() {
    on_a_small_stack(|| {
        let (head, _) = identity_chain(100_000);
        let grads = head.backward().unwrap();
        assert_eq!(grads.len(), 1);
    });
}

/// A chain of custom ops whose rules hold the traced input they differentiate,
/// so that every node is reachable through its consumer's closure as well.
fn capturing_chain(depth: usize) -> Tensor {
    let mut y = Tensor::ones((), DType::F32, &CPU)
        .unwrap()
        .traced()
        .unwrap();
    for _ in 0..depth {
        let input = y.clone();
        y = Tensor::with_gradient("capturing", &y, &[&y], move |_, g| {
            assert!(input.dims().is_empty());
            Ok(vec![Some(g.clone())])
        })
        .unwrap();
    }
    y
}

#[test]
fn dropping_a_graph_held_by_its_own_closures_is_iterative() {
    on_a_small_stack(|| {
        let y = capturing_chain(100_000);
        let leaf = {
            let mut node = Arc::clone(y.node().unwrap());
            while let Some(Some(parent)) = node.inputs.first() {
                node = Arc::clone(parent);
            }
            Arc::downgrade(&node)
        };
        assert_eq!(y.backward().unwrap().len(), 1);
        drop(y);
        assert!(leaf.upgrade().is_none(), "the chain must be freed");

        assert_eq!(capturing_chain(100_000).into_backward().unwrap().len(), 1);
    });
}

#[test]
fn a_graph_freed_by_thread_exit_is_dropped_iteratively() {
    thread_local! {
        static HELD: std::cell::RefCell<Option<Tensor>> = const { std::cell::RefCell::new(None) };
    }
    on_a_small_stack(|| {
        // Run one drop first, so the engine's own thread-local is in use.
        drop(capturing_chain(2));
        HELD.set(Some(capturing_chain(100_000)));
    });
}

#[test]
fn a_long_chain_of_real_ops_walks_and_drops_iteratively() {
    // The same stress through the op layer, at a size where 20k kernel
    // launches stay cheap: `x` scaled by 1.0 twenty thousand times still
    // has gradient 1.
    on_a_small_stack(|| {
        let _fusion = crate::lazy::set_fusion(crate::lazy::Fusion::On);
        let xt = Tensor::full((), 2.0, DType::F32, &CPU)
            .unwrap()
            .traced()
            .unwrap();
        let mut y = xt.clone();
        for _ in 0..20_000 {
            y = y.mul_scalar(1.0).unwrap();
        }
        let g = y.backward().unwrap();
        assert_eq!(g.wrt_input(&xt).unwrap().item().unwrap(), 1.0);
        drop(g);
        drop(y);
    });
}

#[test]
fn the_graph_is_shareable_across_threads() {
    // `backward` is a pure function over an immutable `Arc` graph, so two
    // threads may differentiate the same tensor concurrently.
    let xt = t(&[1.0, 2.0, 3.0], [3]).traced().unwrap();
    let y = xt.mul(&xt).unwrap();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let y = y.clone();
                s.spawn(move || y.backward().unwrap().len())
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), 1);
        }
    });
}

/// The terms of a norm add up in one order however the map was filled, or the
/// last bit, and with it every clipped gradient, would differ from run to run.
#[test]
fn norms_and_clipping_do_not_depend_on_insertion_order() {
    let mut rng = Rng::seed(0);
    let keys: Vec<GradKey> = (0..64).map(|_| GradKey::fresh()).collect();
    let values: Vec<f32> = (0..64).map(|_| rng.normal(0.0, 1.0) as f32).collect();
    // The last two leave the range in which gradients can be squared.
    for (scale, traced) in [(1.0, false), (1.0, true), (1e30, false), (1e-30, false)] {
        let results = |order: &[usize]| {
            let build = || {
                let mut grads = HashMap::new();
                for &i in order {
                    let value = Tensor::from_vec(vec![values[i] * scale], [1], &CPU).unwrap();
                    let value = if traced {
                        value.traced().unwrap()
                    } else {
                        value
                    };
                    grads.insert(keys[i], value);
                }
                Grads::from_pairs(grads)
            };
            let norm = build().norm().unwrap();
            let mut clipped = build().clip_norm(norm / 3.0).unwrap();
            let clipped = keys
                .iter()
                .map(|&key| {
                    clipped
                        .take(key)
                        .unwrap()
                        .unwrap()
                        .item()
                        .unwrap()
                        .to_bits()
                })
                .collect::<Vec<_>>();
            (norm.to_bits(), clipped)
        };
        let forward: Vec<usize> = (0..64).collect();
        let backward: Vec<usize> = (0..64).rev().collect();
        let expected = results(&forward);
        for _ in 0..10 {
            assert_eq!(
                results(&backward),
                expected,
                "scale {scale}, traced {traced}"
            );
        }
    }
}
