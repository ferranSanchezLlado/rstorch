//! The element-wise op surface: broadcasting, dtype rules, scalar variants,
//! and gradients.

use super::*;
use crate::autograd::BackwardOptions;
use crate::backend::for_each_test_device;
use crate::device::Device;
use crate::error::Error;
use crate::shape::Shape;
use crate::testing::check_grad;

const CPU: Device = Device::Cpu;

fn t(data: &[f32], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_vec(data.to_vec(), shape, &CPU).unwrap()
}

fn v(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

/// Re-view `x` through `layout` over the same storage — the only way to
/// build a non-contiguous tensor without the public view ops.
fn re_view(x: &Tensor, layout: Layout) -> Tensor {
    Tensor::from_parts(x.storage().clone(), layout)
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "length: {a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{a:?} vs {b:?}");
    }
}

// ------------------------------------------------------------------
// Arithmetic
// ------------------------------------------------------------------

#[test]
fn same_shape_arithmetic() {
    let a = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    let b = t(&[10.0, 20.0, 30.0, 40.0], [2, 2]);
    assert_eq!(v(&a.add(&b).unwrap()), vec![11.0, 22.0, 33.0, 44.0]);
    assert_eq!(v(&a.sub(&b).unwrap()), vec![-9.0, -18.0, -27.0, -36.0]);
    assert_eq!(v(&a.mul(&b).unwrap()), vec![10.0, 40.0, 90.0, 160.0]);
    close(&v(&b.div(&a).unwrap()), &[10.0, 10.0, 10.0, 10.0], 1e-6);
    // Shape, dtype and device survive.
    let s = a.add(&b).unwrap();
    assert_eq!(s.dims(), &[2, 2]);
    assert_eq!(s.dtype(), DType::F32);
    assert_eq!(s.device(), CPU);
    assert!(s.is_contiguous());
}

#[test]
fn broadcasting_follows_numpy_rules() {
    let m = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);

    // Row vector against a matrix.
    let row = t(&[10.0, 20.0, 30.0], [3]);
    let out = m.add(&row).unwrap();
    assert_eq!(out.dims(), &[2, 3]);
    assert_eq!(v(&out), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

    // Column vector against a matrix.
    let col = t(&[100.0, 200.0], [2, 1]);
    assert_eq!(
        v(&m.add(&col).unwrap()),
        vec![101.0, 102.0, 103.0, 204.0, 205.0, 206.0]
    );

    // Outer-product style: [2, 1] × [1, 3] -> [2, 3].
    let a = t(&[1.0, 2.0], [2, 1]);
    let b = t(&[10.0, 20.0, 30.0], [1, 3]);
    let out = a.mul(&b).unwrap();
    assert_eq!(out.dims(), &[2, 3]);
    assert_eq!(v(&out), vec![10.0, 20.0, 30.0, 20.0, 40.0, 60.0]);

    // A rank-0 operand broadcasts against anything.
    let s = t(&[2.0], ());
    assert_eq!(v(&m.mul(&s).unwrap()), vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
}

#[test]
fn scalar_variants() {
    let a = t(&[1.0, 2.0, 4.0], [3]);
    assert_eq!(v(&a.add_scalar(1.0).unwrap()), vec![2.0, 3.0, 5.0]);
    assert_eq!(v(&a.sub_scalar(1.0).unwrap()), vec![0.0, 1.0, 3.0]);
    assert_eq!(v(&a.mul_scalar(2.5).unwrap()), vec![2.5, 5.0, 10.0]);
    assert_eq!(v(&a.div_scalar(2.0).unwrap()), vec![0.5, 1.0, 2.0]);
    // The scalar is narrowed to the tensor's dtype.
    let i = Tensor::from_vec(vec![1i64, 2, 3], [3], &CPU).unwrap();
    let out = i.add_scalar(2.9).unwrap();
    assert_eq!(out.dtype(), DType::I64);
    assert_eq!(out.to_vec::<i64>().unwrap(), vec![3, 4, 5]);
}

#[test]
fn scalar_variants_walk_strided_inputs_and_name_themselves_in_errors() {
    let base = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    let transposed = re_view(&base, base.layout().transpose(0, 1).unwrap());
    let out = transposed.mul_scalar(10.0).unwrap();
    assert_eq!(out.dims(), &[3, 2]);
    assert!(out.is_contiguous());
    assert_eq!(v(&out), vec![10.0, 40.0, 20.0, 50.0, 30.0, 60.0]);

    // The kernel reports the op *family* (`"add"`); the op layer relabels
    // it with the public method the caller actually used.
    let b = Tensor::from_vec(vec![true, false], [2], &CPU).unwrap();
    assert!(matches!(
        b.add_scalar(1.0),
        Err(Error::Unsupported {
            op: "add_scalar",
            ..
        })
    ));
    assert!(matches!(
        b.div_scalar(1.0),
        Err(Error::Unsupported {
            op: "div_scalar",
            ..
        })
    ));
}

#[test]
fn maximum_and_minimum() {
    let a = t(&[1.0, 5.0, -2.0], [3]);
    let b = t(&[3.0, 3.0, -3.0], [3]);
    assert_eq!(v(&a.maximum(&b).unwrap()), vec![3.0, 5.0, -2.0]);
    assert_eq!(v(&a.minimum(&b).unwrap()), vec![1.0, 3.0, -3.0]);
    // Broadcasting works here too.
    let s = t(&[0.0], ());
    assert_eq!(v(&a.maximum(&s).unwrap()), vec![1.0, 5.0, 0.0]);
}

/// Differentiate `op(a, b)` under the cotangent `g`, one gradient per operand.
fn extremum_grads(
    op: fn(&Tensor, &Tensor) -> Result<Tensor>,
    a: &Tensor,
    b: &Tensor,
    g: &Tensor,
) -> (Tensor, Tensor) {
    let (a, b) = (a.traced().unwrap(), b.traced().unwrap());
    let grads = op(&a, &b).unwrap().mul(g).unwrap().backward().unwrap();
    (grads.wrt_input(&a).unwrap(), grads.wrt_input(&b).unwrap())
}

#[test]
fn extremum_backward_splits_ties_and_reduces_broadcasts() {
    let a = t(&[1.0, 3.0, 5.0], [3]);
    let b = t(&[2.0, 3.0, 4.0], [3]);
    let g = t(&[10.0, 10.0, 10.0], [3]);

    // b, tie, a wins: the tied element hands each side half the cotangent.
    let (da, db) = extremum_grads(Tensor::maximum, &a, &b, &g);
    assert_eq!(v(&da), vec![0.0, 5.0, 10.0]);
    assert_eq!(v(&db), vec![10.0, 5.0, 0.0]);

    // `minimum` flips which side wins, tie handling unchanged.
    let (da, db) = extremum_grads(Tensor::minimum, &a, &b, &g);
    assert_eq!(v(&da), vec![10.0, 5.0, 0.0]);
    assert_eq!(v(&db), vec![0.0, 5.0, 10.0]);

    // A broadcast operand's cotangent comes back at that operand's own
    // shape: max([[1,1],[4,4]], [[2,3],[2,3]]) takes the row in the top
    // half and the column in the bottom half.
    let col = t(&[1.0, 4.0], [2, 1]);
    let row = t(&[2.0, 3.0], [2]);
    let g = t(&[1.0, 1.0, 1.0, 1.0], [2, 2]);
    let (dcol, drow) = extremum_grads(Tensor::maximum, &col, &row, &g);
    assert_eq!(dcol.dims(), &[2, 1]);
    assert_eq!(v(&dcol), vec![0.0, 2.0]);
    assert_eq!(drow.dims(), &[2]);
    assert_eq!(v(&drow), vec![1.0, 1.0]);
}

#[test]
fn integer_arithmetic_and_bool_rejection() {
    let a = Tensor::from_vec(vec![7i64, -7, 6], [3], &CPU).unwrap();
    let b = Tensor::from_vec(vec![2i64, 2, 0], [3], &CPU).unwrap();
    assert_eq!(a.add(&b).unwrap().to_vec::<i64>().unwrap(), vec![9, -5, 6]);
    // Integer division truncates; a zero divisor yields 0, never a panic.
    assert_eq!(a.div(&b).unwrap().to_vec::<i64>().unwrap(), vec![3, -3, 0]);

    let x = Tensor::from_vec(vec![true, false], [2], &CPU).unwrap();
    assert!(matches!(
        x.add(&x),
        Err(Error::Unsupported { op: "add", .. })
    ));
}

#[test]
fn strided_operands_are_broadcast_through_the_layout() {
    let base = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    let transposed = re_view(&base, base.layout().transpose(0, 1).unwrap()); // [3, 2]
    assert!(!transposed.is_contiguous());
    let other = t(&[10.0, 100.0], [2]);
    let out = transposed.add(&other).unwrap();
    assert_eq!(out.dims(), &[3, 2]);
    assert!(out.is_contiguous());
    // Transposed rows are [1,4], [2,5], [3,6].
    assert_eq!(v(&out), vec![11.0, 104.0, 12.0, 105.0, 13.0, 106.0]);
}

#[test]
fn mismatched_operands_are_structured_errors() {
    let f = t(&[1.0, 2.0], [2]);
    let i = Tensor::from_vec(vec![1i64, 2], [2], &CPU).unwrap();
    assert!(matches!(
        f.add(&i),
        Err(Error::DTypeMismatch {
            op: "add",
            expected: DType::F32,
            got: DType::I64
        })
    ));
    let wide = t(&[1.0, 2.0, 3.0], [3]);
    match f.mul(&wide) {
        Err(Error::ShapeMismatch { op, lhs, rhs }) => {
            assert_eq!(op, "mul");
            assert_eq!(lhs, Shape::from([2]));
            assert_eq!(rhs, Shape::from([3]));
        }
        Err(e) => panic!("expected a ShapeMismatch, got {e}"),
        Ok(_) => panic!("expected a ShapeMismatch, got a tensor"),
    }
}

// ------------------------------------------------------------------
// Unary math
// ------------------------------------------------------------------

#[test]
fn unary_values() {
    let x = t(&[-2.0, -0.5, 0.0, 0.5, 2.0], [5]);
    assert_eq!(v(&x.relu().unwrap()), vec![0.0, 0.0, 0.0, 0.5, 2.0]);
    assert_eq!(v(&x.neg().unwrap()), vec![2.0, 0.5, -0.0, -0.5, -2.0]);
    assert_eq!(v(&x.abs().unwrap()), vec![2.0, 0.5, 0.0, 0.5, 2.0]);
    close(
        &v(&x.exp().unwrap()),
        &[0.135_335_28, 0.606_530_66, 1.0, 1.648_721_3, 7.389_056],
        1e-6,
    );
    close(
        &v(&x.tanh().unwrap()),
        &[-0.964_027_6, -0.462_117_16, 0.0, 0.462_117_16, 0.964_027_6],
        1e-6,
    );
    close(
        &v(&x.sigmoid().unwrap()),
        &[0.119_202_92, 0.377_540_67, 0.5, 0.622_459_33, 0.880_797_1],
        1e-6,
    );

    let p = t(&[1.0, 4.0, 9.0], [3]);
    close(&v(&p.sqrt().unwrap()), &[1.0, 2.0, 3.0], 1e-6);
    close(&v(&p.ln().unwrap()), &[0.0, 1.386_294_4, 2.197_224_6], 1e-6);
}

#[test]
fn gelu_is_exact_not_the_tanh_approximation() {
    let x = t(&[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0], [6]);
    // 0.5·x·(1 + erf(x/√2)) evaluated in f64.
    let expected = [
        -0.045_500_264,
        -0.158_655_25,
        0.0,
        0.841_344_8,
        1.954_499_7,
        2.995_950_2,
    ];
    close(&v(&x.gelu().unwrap()), &expected, 1e-6);

    // The tanh approximation `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`
    // deviates from the exact form by ~4e-4 around x = 3 — two orders of
    // magnitude outside the tolerance asserted above — so this test fails
    // loudly if a backend ever swaps the approximation in.
    let tanh_approx = |x: f32| 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh());
    let worst = v(&x)
        .iter()
        .zip(&expected)
        .map(|(&xi, &e)| (tanh_approx(xi) - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst > 1e-4,
        "tanh-approximation deviation was only {worst}"
    );
}

#[test]
fn unary_dtype_rules() {
    let i = Tensor::from_vec(vec![-3i64, 0, 4], [3], &CPU).unwrap();
    // Sign-preserving integer unaries are defined...
    assert_eq!(i.neg().unwrap().to_vec::<i64>().unwrap(), vec![3, 0, -4]);
    assert_eq!(i.abs().unwrap().to_vec::<i64>().unwrap(), vec![3, 0, 4]);
    // ...the float-only ones are loud.
    assert!(matches!(i.exp(), Err(Error::Unsupported { op: "exp", .. })));
    assert!(matches!(
        i.relu(),
        Err(Error::Unsupported { op: "relu", .. })
    ));
    let b = Tensor::from_vec(vec![true], [1], &CPU).unwrap();
    assert!(matches!(b.neg(), Err(Error::Unsupported { op: "neg", .. })));
}

#[test]
fn unary_materializes_strided_inputs() {
    let base = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    let transposed = re_view(&base, base.layout().transpose(0, 1).unwrap());
    let out = transposed.neg().unwrap();
    assert_eq!(out.dims(), &[3, 2]);
    assert!(out.is_contiguous());
    assert_eq!(v(&out), vec![-1.0, -4.0, -2.0, -5.0, -3.0, -6.0]);
}

#[test]
fn sign_recip_and_erf_values() {
    let x = t(&[-2.0, -0.5, 0.0, 0.5, 2.0], [5]);
    assert_eq!(v(&x.sign().unwrap()), vec![-1.0, -1.0, 0.0, 1.0, 1.0]);

    // Reciprocals chosen to be exact in binary floating point, so this is an
    // equality and not a tolerance.
    let r = t(&[-2.0, -0.5, 0.25, 4.0], [4]);
    assert_eq!(v(&r.recip().unwrap()), vec![-0.5, -2.0, 4.0, 0.25]);

    // erf at points a high-precision reference was evaluated at.
    close(
        &v(&x.erf().unwrap()),
        &[-0.995_322_3, -0.520_499_9, 0.0, 0.520_499_9, 0.995_322_3],
        1e-6,
    );
    // The identity `gelu(x) = ½·x·(1 + erf(x/√2))` ties the exposed
    // primitive to the activation it was factored out of.
    let scaled = x.mul_scalar(std::f64::consts::FRAC_1_SQRT_2).unwrap();
    let composed = x
        .mul(&scaled.erf().unwrap().add_scalar(1.0).unwrap())
        .unwrap()
        .mul_scalar(0.5)
        .unwrap();
    close(&v(&composed), &v(&x.gelu().unwrap()), 1e-6);
}

#[test]
fn round_breaks_ties_to_even_not_away_from_zero() {
    // Halves in both signs, plus one non-tie for the ordinary case.
    let x = t(&[-2.5, -0.5, 0.5, 1.5, 2.5, 2.7], [6]);
    assert_eq!(v(&x.floor().unwrap()), vec![-3.0, -1.0, 0.0, 1.0, 2.0, 2.0]);
    assert_eq!(v(&x.ceil().unwrap()), vec![-2.0, -0.0, 1.0, 2.0, 3.0, 3.0]);
    // Ties to even: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2. Rust's away-from-zero
    // `f32::round` would answer 1, 2, 3 and fail here.
    assert_eq!(v(&x.round().unwrap()), vec![-2.0, -0.0, 0.0, 2.0, 2.0, 3.0]);
    let away_from_zero: Vec<f32> = v(&x).iter().map(|v| v.round()).collect();
    assert_ne!(v(&x.round().unwrap()), away_from_zero);
}

#[test]
fn sign_and_recip_follow_ieee_at_zero_and_nan() {
    let x = t(&[f32::NAN, 0.0, -0.0, -3.0], [4]);
    let s = v(&x.sign().unwrap());
    // NaN is propagated, not collapsed to one of the three outcomes.
    assert!(s[0].is_nan(), "sign(NaN) was {}", s[0]);
    // Both zeros answer `+0`: the sign of a zero is not its direction.
    for (i, z) in [(1usize, 0.0f32), (2, -0.0)] {
        assert_eq!(s[i], 0.0, "sign({z}) was {}", s[i]);
        assert!(s[i].is_sign_positive(), "sign({z}) was a negative zero");
    }
    assert_eq!(s[3], -1.0);

    // `1/±0` is an infinity, not an error — and it keeps the zero's sign.
    let z = t(&[0.0, -0.0], [2]);
    let r = v(&z.recip().unwrap());
    assert_eq!(r[0], f32::INFINITY);
    assert_eq!(r[1], f32::NEG_INFINITY);
    // …and NaN survives the round trip too.
    assert!(v(&t(&[f32::NAN], [1]).recip().unwrap())[0].is_nan());
}

#[test]
fn clamp_rejects_an_empty_or_nan_interval() {
    let x = t(&[-1.0, 0.5, 2.0], [3]);
    for (min, max) in [(1.0, 0.0), (f64::NAN, 1.0), (0.0, f64::NAN)] {
        let got = x.clamp(min, max);
        assert!(
            matches!(got, Err(Error::InvalidArg { op: "clamp", .. })),
            "clamp({min}, {max}) should be an InvalidArg"
        );
    }

    // An *infinite* bound is not degenerate: it is the one-sided spelling,
    // and it must keep working.
    assert_eq!(
        v(&x.clamp(0.0, f64::INFINITY).unwrap()),
        vec![0.0, 0.5, 2.0]
    );
    assert_eq!(
        v(&x.clamp(f64::NEG_INFINITY, 1.0).unwrap()),
        vec![-1.0, 0.5, 1.0]
    );
    // An empty interval is rejected even when the two bounds are equal only
    // by a hair, so the check is `min > max` and not a tolerance.
    assert!(x.clamp(1.0, 1.0).is_ok());

    // The ordinary two-sided case, for reference.
    assert_eq!(v(&x.clamp(0.0, 1.0).unwrap()), vec![0.0, 0.5, 1.0]);
}

#[test]
fn pow_values_and_dtype_rule() {
    let x = t(&[1.0, 4.0, 9.0], [3]);
    close(&v(&x.pow(0.5).unwrap()), &[1.0, 2.0, 3.0], 1e-6);
    close(&v(&x.pow(2.0).unwrap()), &[1.0, 16.0, 81.0], 1e-5);
    close(&v(&x.pow(-1.0).unwrap()), &[1.0, 0.25, 1.0 / 9.0], 1e-6);
    // `x^0` is 1 everywhere, the `powf` convention.
    assert_eq!(v(&x.pow(0.0).unwrap()), vec![1.0, 1.0, 1.0]);

    // A fractional exponent has no integer meaning, so integers decline
    // rather than invent one.
    let i = Tensor::from_vec(vec![2i64, 3], [2], &CPU).unwrap();
    assert!(matches!(
        i.pow(2.0),
        Err(Error::Unsupported { op: "pow", .. })
    ));
}

// ------------------------------------------------------------------
// Comparisons
// ------------------------------------------------------------------

#[test]
fn comparisons_produce_bool() {
    let a = t(&[1.0, 2.0, 3.0], [3]);
    let b = t(&[3.0, 2.0, 1.0], [3]);
    let out = a.lt(&b).unwrap();
    assert_eq!(out.dtype(), DType::Bool);
    assert_eq!(out.to_vec::<bool>().unwrap(), vec![true, false, false]);
    assert_eq!(
        a.le(&b).unwrap().to_vec::<bool>().unwrap(),
        vec![true, true, false]
    );
    assert_eq!(
        a.gt(&b).unwrap().to_vec::<bool>().unwrap(),
        vec![false, false, true]
    );
    assert_eq!(
        a.ge(&b).unwrap().to_vec::<bool>().unwrap(),
        vec![false, true, true]
    );
    assert_eq!(
        a.eq(&b).unwrap().to_vec::<bool>().unwrap(),
        vec![false, true, false]
    );
    assert_eq!(
        a.ne(&b).unwrap().to_vec::<bool>().unwrap(),
        vec![true, false, true]
    );
}

#[test]
fn comparisons_broadcast_and_stay_untraced() {
    let m = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    let s = t(&[2.5], ());
    let out = m.gt(&s).unwrap();
    assert_eq!(out.dims(), &[2, 2]);
    assert_eq!(
        out.to_vec::<bool>().unwrap(),
        vec![false, false, true, true]
    );
    assert!(out.node().is_none());
    // Bool operands compare fine against each other.
    let x = Tensor::from_vec(vec![true, false], [2], &CPU).unwrap();
    let y = Tensor::from_vec(vec![true, true], [2], &CPU).unwrap();
    assert_eq!(
        x.eq(&y).unwrap().to_vec::<bool>().unwrap(),
        vec![true, false]
    );
    // Mixed dtypes are still an error, not a promotion.
    let i = Tensor::from_vec(vec![1i64, 2], [2], &CPU).unwrap();
    assert!(matches!(
        i.eq(&t(&[1.0, 2.0], [2])),
        Err(Error::DTypeMismatch { op: "eq", .. })
    ));
}

// ------------------------------------------------------------------
// masked_fill / where_cond
// ------------------------------------------------------------------

#[test]
fn masked_fill_replaces_true_positions() {
    let x = t(&[1.0, 2.0, 3.0, 4.0], [2, 2]);
    let mask = Tensor::from_vec(vec![false, true, true, false], [2, 2], &CPU).unwrap();
    let out = x.masked_fill(&mask, -1.0).unwrap();
    assert_eq!(out.dims(), &[2, 2]);
    assert_eq!(v(&out), vec![1.0, -1.0, -1.0, 4.0]);

    // The mask broadcasts (the causal-attention shape).
    let row_mask = Tensor::from_vec(vec![true, false], [2], &CPU).unwrap();
    assert_eq!(
        v(&x.masked_fill(&row_mask, 0.0).unwrap()),
        vec![0.0, 2.0, 0.0, 4.0]
    );

    // A non-bool mask is a dtype error.
    assert!(matches!(
        x.masked_fill(&x, 0.0),
        Err(Error::DTypeMismatch {
            op: "masked_fill",
            expected: DType::Bool,
            ..
        })
    ));
}

#[test]
fn where_cond_selects_per_element() {
    let cond = Tensor::from_vec(vec![true, false, true], [3], &CPU).unwrap();
    let a = t(&[1.0, 2.0, 3.0], [3]);
    let b = t(&[10.0, 20.0, 30.0], [3]);
    assert_eq!(v(&cond.where_cond(&a, &b).unwrap()), vec![1.0, 20.0, 3.0]);

    // All three operands broadcast: [2, 1] cond, [3] values.
    let cond = Tensor::from_vec(vec![true, false], [2, 1], &CPU).unwrap();
    let a = t(&[1.0, 2.0, 3.0], [3]);
    let b = t(&[-1.0], ());
    let out = cond.where_cond(&a, &b).unwrap();
    assert_eq!(out.dims(), &[2, 3]);
    assert_eq!(v(&out), vec![1.0, 2.0, 3.0, -1.0, -1.0, -1.0]);

    // A non-bool condition, and value operands of differing dtypes, are
    // both structured errors.
    assert!(matches!(
        a.where_cond(&a, &b),
        Err(Error::DTypeMismatch { op: "where", .. })
    ));
    let i = Tensor::from_vec(vec![1i64, 2, 3], [3], &CPU).unwrap();
    assert!(matches!(
        cond.where_cond(&a, &i),
        Err(Error::DTypeMismatch { op: "where", .. })
    ));
}

// ------------------------------------------------------------------
// Backward — finite differences against the single `check_grad` harness.
//
// `check_grad` requires `f` to produce a **scalar**, so every case
// scalarizes with the weighted sum `wsum`.
//
// The weighting is load-bearing. A one-element input cannot distinguish a
// correct backward from one that mixes elements up, and an *unweighted*
// `sum_all` hands every element the same cotangent — which cannot tell a
// gradient placed in the right slot from one transposed, reversed, or
// broadcast-summed into the wrong slot. `wsum`'s weights are pairwise
// distinct, so any misplacement shows up as a wrong number.
// ------------------------------------------------------------------

const EPS: f64 = 1e-3;
const TOL: f64 = 1e-3;

/// `Σ w ⊙ x` with pairwise-distinct constant weights: a scalar objective
/// whose gradient w.r.t. `x` is `w` rather than a constant.
fn wsum(x: &Tensor) -> Result<Tensor> {
    let w: Vec<f32> = (0..x.num_elements())
        .map(|i| 0.25 + 0.5 * (i as f32))
        .collect();
    x.mul(&Tensor::from_vec(w, x.dims().to_vec(), &CPU)?)?
        .sum_all()
}

/// The left operand of the binary cases: no element equals its `rhs`
/// partner, so `maximum`/`minimum` are locally smooth (a tie is a kink
/// finite differences cannot see through).
fn lhs() -> Tensor {
    t(&[1.5, -0.75, 2.25, 0.5, -1.25, 3.0], [2, 3])
}

fn rhs() -> Tensor {
    t(&[-0.5, 2.0, 1.25, -2.5, 0.75, -1.5], [2, 3])
}

#[test]
fn grad_binary_arithmetic() {
    type BinaryCase = fn(&[Tensor]) -> Result<Tensor>;
    let cases: [BinaryCase; 6] = [
        |i| wsum(&i[0].add(&i[1])?),
        |i| wsum(&i[0].sub(&i[1])?),
        |i| wsum(&i[0].mul(&i[1])?),
        |i| wsum(&i[0].div(&i[1])?),
        |i| wsum(&i[0].maximum(&i[1])?),
        |i| wsum(&i[0].minimum(&i[1])?),
    ];
    for f in cases {
        check_grad(f, &[lhs(), rhs()], EPS, TOL).unwrap();
    }
}

#[test]
fn grad_binary_broadcast_reduces_through_sum_to() {
    // A rank-0 operand against a rank-1 one: the lhs cotangent has to be
    // summed back down over the padded leading axis.
    check_grad(
        |i: &[Tensor]| i[0].mul(&i[1]),
        &[t(&[2.0], ()), t(&[-3.0], [1])],
        EPS,
        TOL,
    )
    .unwrap();

    // A [3] operand against a [2, 3] one: the rhs cotangent is summed
    // over the *padded* axis only, keeping its per-column placement.
    check_grad(
        |i: &[Tensor]| wsum(&i[0].mul(&i[1])?),
        &[lhs(), t(&[-0.5, 2.0, 1.25], [3])],
        EPS,
        TOL,
    )
    .unwrap();

    // …and a [2, 1] operand, summed over the *existing* size-1 axis, so
    // the two reduction paths in `sum_to` are both exercised.
    check_grad(
        |i: &[Tensor]| wsum(&i[0].div(&i[1])?),
        &[lhs(), t(&[-2.5, 0.75], [2, 1])],
        EPS,
        TOL,
    )
    .unwrap();
}

#[test]
fn grad_scalar_variants() {
    type ScalarCase = fn(&[Tensor]) -> Result<Tensor>;
    let cases: [ScalarCase; 4] = [
        |i| wsum(&i[0].add_scalar(2.0)?),
        |i| wsum(&i[0].sub_scalar(2.0)?),
        |i| wsum(&i[0].mul_scalar(-3.0)?),
        |i| wsum(&i[0].div_scalar(4.0)?),
    ];
    for f in cases {
        check_grad(f, &[lhs()], EPS, TOL).unwrap();
    }

    // `pow` needs its own point: a non-integer exponent is undefined on the
    // negatives `lhs` holds, and `p·xᵖ⁻¹` is best conditioned away from 0.
    check_grad(
        |i: &[Tensor]| wsum(&i[0].pow(1.5)?),
        &[t(&[0.7, 1.3, 2.5], [3])],
        EPS,
        TOL,
    )
    .unwrap();

    // `clamp`'s mask has three regions, and `lhs` straddles [0, 2]: two
    // elements below, two inside, two above. None sits *on* a bound, so
    // ±EPS never crosses one and the closed-interval rule stays visible as
    // a gradient of exactly 1 inside and exactly 0 outside.
    check_grad(
        |i: &[Tensor]| wsum(&i[0].clamp(0.0, 2.0)?),
        &[lhs()],
        EPS,
        TOL,
    )
    .unwrap();
}

#[test]
fn grad_unary_family() {
    // Several points per op, both signs where the domain allows, all far
    // enough from a kink (`relu`/`abs` at 0, the step of a rounding op at an
    // integer or of `round` at a half-integer) that `±EPS` stays on one side.
    type UnaryCase = (fn(&[Tensor]) -> Result<Tensor>, &'static [f32]);
    let cases: [UnaryCase; 16] = [
        (|i| wsum(&i[0].relu()?), &[0.7, -1.3, 2.5]),
        (|i| wsum(&i[0].gelu()?), &[0.7, -1.3, 2.5, -0.2]),
        (|i| wsum(&i[0].gelu_tanh()?), &[0.7, -1.3, 2.5, 0.0]),
        (|i| wsum(&i[0].exp()?), &[0.3, -1.1, 1.4]),
        (|i| wsum(&i[0].ln()?), &[1.7, 0.4, 3.2]),
        (|i| wsum(&i[0].sqrt()?), &[2.3, 0.6, 4.1]),
        (|i| wsum(&i[0].tanh()?), &[0.4, -1.5, 2.2]),
        (|i| wsum(&i[0].sigmoid()?), &[0.4, -1.5, 2.2]),
        (|i| wsum(&i[0].neg()?), &[0.9, -2.0, 0.1]),
        (|i| wsum(&i[0].abs()?), &[-1.2, 0.8, 2.6]),
        (|i| wsum(&i[0].erf()?), &[0.4, -1.1, 1.6]),
        (|i| wsum(&i[0].recip()?), &[0.7, -1.3, 2.5]),
        // The four piecewise-constant ops. Their gradient is an exact zero
        // away from a step, and the finite difference agrees only because
        // both perturbed evaluations land in the same step — which is what
        // pins the "subgradient is 0" contract rather than skipping it.
        (|i| wsum(&i[0].sign()?), &[0.7, -1.3, 2.5]),
        (|i| wsum(&i[0].floor()?), &[0.3, -1.2, 2.7]),
        (|i| wsum(&i[0].ceil()?), &[0.3, -1.2, 2.7]),
        (|i| wsum(&i[0].round()?), &[0.3, -1.2, 2.7]),
    ];
    for (f, at) in cases {
        check_grad(f, &[t(at, [at.len()])], EPS, TOL).unwrap();
    }
    // GELU's backward has a special case at exactly zero (Φ(0) = 1/2).
    check_grad(|i| i[0].gelu(), &[t(&[0.0], ())], EPS, TOL).unwrap();
}

#[test]
fn grad_masking_ops() {
    // A mixed mask, so one call covers both the kept and the dropped
    // branch and the gradient has to land on the right elements.
    let mask = Tensor::from_vec(vec![false, true, true, false, true, false], [2, 3], &CPU).unwrap();

    let m = mask.clone();
    check_grad(
        move |i: &[Tensor]| wsum(&i[0].masked_fill(&m, 0.0)?),
        &[lhs()],
        EPS,
        TOL,
    )
    .unwrap();

    let c = mask;
    check_grad(
        move |i: &[Tensor]| wsum(&c.where_cond(&i[0], &i[1])?),
        &[lhs(), rhs()],
        EPS,
        TOL,
    )
    .unwrap();
}

/// `ln(1 + e)` and `exp(x) - 1` as written cancel every digit once the small
/// term falls below the dtype's epsilon.
fn softplus_and_elu_keep_small_values(device: Device) {
    // Metal's own `ln` and `exp` are looser than the CPU's.
    let tolerance = if device == CPU { 1e-6 } else { 1e-4 };
    let relative = |what: &str, got: &Tensor, want: &[f64]| {
        for (g, w) in v(got).into_iter().zip(want) {
            let error = (f64::from(g) - w).abs() / w.abs();
            assert!(error < tolerance, "{what} on {device}: {g} vs {w}");
        }
    };
    let slope = |x: &Tensor, f: &dyn Fn(&Tensor) -> Result<Tensor>| {
        let x = x.traced().unwrap();
        let grads = f(&x).unwrap().sum_all().unwrap().backward().unwrap();
        grads.wrt_input(&x).unwrap()
    };

    let at = [-50.0f64, -20.0, -8.0, -0.5, 0.0, 3.0, 40.0];
    let x = t(&at.map(|x| x as f32), [7]).to_device(&device).unwrap();
    relative(
        "softplus",
        &x.softplus().unwrap(),
        &at.map(|x| x.exp().ln_1p()),
    );
    let sigmoid = at.map(|x| 1.0 / (1.0 + (-x).exp()));
    relative("softplus'", &slope(&x, &Tensor::softplus), &sigmoid);

    let at = [-200.0f64, -20.0, -1.0, -1e-3, -1e-9, 1e-9, 2.0];
    let x = t(&at.map(|x| x as f32), [7]).to_device(&device).unwrap();
    let elu = |x: f64| if x > 0.0 { x } else { 1.5 * x.exp_m1() };
    let want = at.map(|x| elu(f64::from(x as f32)));
    relative("elu", &x.elu(1.5).unwrap(), &want);
    let got = v(&slope(&x, &|x| x.elu(1.5)));
    let want = at.map(|x| if x > 0.0 { 1.0 } else { (1.5 * x.exp()) as f32 });
    close(&got, &want, 1e-6);

    let ends = t(&[f32::NEG_INFINITY, f32::INFINITY], [2]);
    let ends = ends.to_device(&device).unwrap();
    assert_eq!(v(&ends.softplus().unwrap()), vec![0.0, f32::INFINITY]);
    assert_eq!(v(&ends.elu(1.5).unwrap()), vec![-1.5, f32::INFINITY]);
}

#[test]
fn softplus_and_elu_keep_small_values_everywhere() {
    for_each_test_device(softplus_and_elu_keep_small_values);
}

/// The slope alone may underflow where the slope times the cotangent does not.
#[test]
fn softplus_and_elu_backpropagate_tiny_slopes() {
    let grad = |x: &Tensor, upstream: f64, f: &dyn Fn(&Tensor) -> Result<Tensor>| {
        let x = x.traced().unwrap();
        let out = f(&x).unwrap().mul_scalar(upstream).unwrap();
        let grads = out.backward().unwrap();
        grads.wrt_input(&x).unwrap().item().unwrap()
    };
    let x = Tensor::from_vec(vec![-710.0f64], [1], &CPU).unwrap();
    let want = (-710.0 + 1e308f64.ln()).exp();
    let got = grad(&x, 1e308, &Tensor::softplus);
    assert!((got / want - 1.0).abs() < 1e-9, "{got} vs {want}");

    for_each_test_device(|device| {
        for dtype in [DType::F16, DType::BF16] {
            let x = t(&[-16.5], [1]).to_dtype(dtype).unwrap();
            let Ok(x) = x.to_device(&device) else {
                continue; // The device does not store this dtype.
            };
            let want = (-16.5f64).exp() * 4096.0;
            let got = grad(&x, 4096.0, &Tensor::softplus);
            assert!(
                (got - want).abs() < 2e-6,
                "softplus {dtype} {device}: {got}"
            );
            let got = grad(&x, 4096.0, &|x| x.elu(0.25));
            assert!(
                (got - want / 4.0).abs() < 5e-7,
                "elu {dtype} {device}: {got}"
            );
        }
    });
}

/// Against `torch.nn.functional.gelu(x, approximate="tanh")` in `f64`.
fn gelu_tanh_matches_pytorch(device: Device) {
    let at = [
        -1e20f32, -5.0, -3.0, -1.0, -0.1, 0.0, 0.5, 1.0, 2.5, 60.0, 1e20,
    ];
    let value = [
        0.0,
        -2.291_796_2e-7,
        -0.003_637_392,
        -0.158_808,
        -0.046_017_25,
        0.0,
        0.345_714,
        0.841_192,
        2.484_915_7,
        60.0,
        1e20,
    ];
    let slope = [
        0.0,
        -1.546_362e-6,
        -0.011_584_167,
        -0.082_964_08,
        0.420_478_2,
        0.5,
        0.867_369_9,
        1.082_964_1,
        1.037_951_6,
        1.0,
        1.0,
    ];
    let curvature = [
        0.0,
        -9.934_132e-6,
        -0.031_767_66,
        0.242_148_2,
        0.789_896_8,
        0.797_884_6,
        0.615_506_9,
        0.242_148_2,
        -0.076_245_39,
        0.0,
        0.0,
    ];
    // Relative as well, so that the negative tail counts.
    let check = |what: &str, got: &Tensor, want: [f32; 11]| {
        for ((x, g), w) in at.iter().zip(v(got)).zip(want) {
            let error = (g - w).abs();
            assert!(
                error <= 2e-4 * w.abs() && error <= 2e-6 * w.abs().max(1.0),
                "{what} at {x} on {device}: {g} vs {w}"
            );
        }
    };

    let x = t(&at, [11]).to_device(&device).unwrap().traced().unwrap();
    let y = x.gelu_tanh().unwrap();
    check("gelu_tanh", &y, value);
    let options = BackwardOptions::new().with_create_graph(true);
    let first = y.sum_all().unwrap().backward_with(&options).unwrap();
    let first = first.wrt_input(&x).unwrap();
    check("gelu_tanh'", &first, slope);
    let second = first.sum_all().unwrap().backward().unwrap();
    check("gelu_tanh''", &second.wrt_input(&x).unwrap(), curvature);
}

#[test]
fn gelu_tanh_matches_pytorch_everywhere() {
    for_each_test_device(gelu_tanh_matches_pytorch);
}

/// `x³` is past the range of `F16` for every element here.
#[test]
fn gelu_tanh_does_not_overflow_in_half_precision() {
    for_each_test_device(|device| {
        for dtype in [DType::F16, DType::BF16] {
            let x = t(&[-300.0, -41.0, 41.0, 300.0], [4]);
            let Ok(x) = x.to_dtype(dtype).unwrap().to_device(&device) else {
                continue; // The device does not store this dtype.
            };
            let x = x.traced().unwrap();
            let y = x.gelu_tanh().unwrap();
            assert_eq!(y.dtype(), dtype);
            let host = |x: &Tensor| v(&x.to_device(&CPU).unwrap().to_dtype(DType::F32).unwrap());
            let grads = y.sum_all().unwrap().backward().unwrap();
            assert_eq!(host(&y), [0.0, 0.0, 41.0, 300.0], "{dtype} {device}");
            let slope = host(&grads.wrt_input(&x).unwrap());
            assert_eq!(slope, [0.0, 0.0, 1.0, 1.0], "{dtype} {device}");
        }
    });
}

#[test]
fn gelu_tanh_is_float_only() {
    let x = Tensor::from_vec(vec![1i64], [1], &CPU).unwrap();
    assert!(matches!(
        x.gelu_tanh(),
        Err(Error::Unsupported {
            op: "gelu_tanh",
            ..
        })
    ));
}

// ------------------------------------------------------------------
// Cumulative sum
// ------------------------------------------------------------------

fn cumsum_everywhere(device: Device) {
    let on = |x: &Tensor| x.to_device(&device).unwrap();
    // Every axis of a strided view, against a plain loop.
    let base = t(&(1..=24).map(|i| i as f32).collect::<Vec<_>>(), [2, 3, 4]);
    let x = on(&base).transpose(0, 2).unwrap(); // [4, 3, 2]
    let host = v(&x);
    let at = |i: usize, j: usize, k: usize| host[(i * 3 + j) * 2 + k];
    for axis in 0..3 {
        let mut want = Vec::new();
        for (i, j, k) in (0..24).map(|n| (n / 6, n / 2 % 3, n % 2)) {
            let line = |a: usize| match axis {
                0 => at(a, j, k),
                1 => at(i, a, k),
                _ => at(i, j, a),
            };
            want.push((0..=[i, j, k][axis]).map(line).sum::<f32>());
        }
        assert_eq!(v(&x.cumsum(axis as isize).unwrap()), want, "axis {axis}");
    }

    // A non-finite element reaches the totals after it and no others.
    let x = on(&t(&[1.0, 2.0, f32::INFINITY, 4.0], [4]));
    let inf = f32::INFINITY;
    assert_eq!(v(&x.cumsum(0).unwrap()), vec![1.0, 3.0, inf, inf]);

    // The backward is the same scan from the other end.
    let x = on(&t(&[5.0; 5], [5])).traced().unwrap();
    let w = on(&t(&[1.0, 2.0, 3.0, 4.0, 5.0], [5]));
    let out = x.cumsum(0).unwrap().mul(&w).unwrap();
    let grads = out.sum_all().unwrap().backward().unwrap();
    let grad = grads.wrt_input(&x).unwrap();
    assert_eq!(v(&grad), vec![15.0, 14.0, 12.0, 9.0, 5.0]);

    // A single element is its own total, gradient included.
    let x = on(&t(&[7.0], [1])).traced().unwrap();
    let out = x.cumsum(0).unwrap();
    assert_eq!(v(&out), vec![7.0]);
    let grads = out.mul_scalar(3.0).unwrap().backward().unwrap();
    assert_eq!(v(&grads.wrt_input(&x).unwrap()), vec![3.0]);
    let mask = x.eq(&x).unwrap();
    assert!(matches!(
        mask.cumsum(0),
        Err(Error::Unsupported { op: "cumsum", .. })
    ));
}

#[test]
fn cumsum_scans_every_axis() {
    for_each_test_device(cumsum_everywhere);
}

/// The running total may pass through values the dtype cannot hold; only the
/// totals themselves are rounded to it.
#[test]
fn reduced_cumsum_rounds_each_total_once() {
    for_each_test_device(|device| {
        for dtype in [DType::F16, DType::BF16] {
            let on = |data: &[f32]| {
                let x = t(data, [data.len()]).to_dtype(dtype).unwrap();
                x.to_device(&device)
            };
            let Ok(x) = on(&[4e4, 4e4, -4e4, -4e4, 1.0]) else {
                continue; // The device does not store this dtype.
            };
            let host = |x: &Tensor| {
                let x = x.to_device(&CPU).unwrap();
                x.to_dtype(DType::F64).unwrap().to_vec::<f64>().unwrap()
            };
            let top = host(&x)[0];
            let twice = if dtype == DType::F16 {
                f64::INFINITY
            } else {
                2.0 * top
            };
            let got = host(&x.cumsum(0).unwrap());
            assert_eq!(got, vec![top, twice, top, 0.0, 1.0], "{dtype} {device}");

            let x = on(&[1.0; 4]).unwrap().traced().unwrap();
            let w = on(&[-4e4, 4e4, 4e4, 1.0]).unwrap();
            let out = x.cumsum(0).unwrap().mul(&w).unwrap();
            let grads = out.sum_all().unwrap().backward().unwrap();
            let got = host(&grads.wrt_input(&x).unwrap());
            // 1, 4e4 + 1, 8e4 + 1 and 4e4 + 1, each rounded once.
            assert_eq!(got, vec![top, twice, top, 1.0], "{dtype} {device}");
        }
    });
}

#[test]
fn cumsum_of_an_empty_tensor_visits_nothing() {
    // A trillion empty lines one way, no line at all the other.
    let dims = [1_000_000_000_000, 0];
    let x = Tensor::zeros(dims, DType::F32, &CPU).unwrap();
    for axis in [0, 1] {
        assert_eq!(x.cumsum(axis).unwrap().dims(), dims);
    }
}

#[test]
fn cumsum_is_linear_and_covers_integers() {
    // An n×n intermediate would need 40 GB here.
    let n = 100_000;
    let x = Tensor::ones([n], DType::F32, &CPU).unwrap();
    let out = v(&x.cumsum(0).unwrap());
    assert!(out.iter().enumerate().all(|(i, &s)| s == (i + 1) as f32));

    let big = (1i64 << 53) + 1;
    let i = Tensor::from_vec(vec![big, 1, -big], [3], &CPU).unwrap();
    let out = i.cumsum(-1).unwrap().to_vec::<i64>().unwrap();
    assert_eq!(out, vec![big, big + 1, 1]);

    let empty = Tensor::zeros([2, 0], DType::F32, &CPU).unwrap();
    assert_eq!(empty.cumsum(1).unwrap().dims(), &[2, 0]);
    assert_eq!(empty.cumsum(0).unwrap().dims(), &[2, 0]);
}

/// `x⁰` is the constant one, so its gradient is zero even where `x⁻¹` is not
/// finite. A bare `√` keeps its honest infinite slope.
#[test]
fn grad_at_zero_of_pow_zero_and_sqrt() {
    let slope = |f: fn(&Tensor) -> Result<Tensor>| {
        let x = t(&[0.0, 4.0], [2]).traced().unwrap();
        let grads = f(&x).unwrap().sum_all().unwrap().backward().unwrap();
        v(&grads.wrt_input(&x).unwrap())
    };
    assert_eq!(slope(|x| x.pow(0.0)), vec![0.0, 0.0]);
    assert_eq!(slope(|x| x.pow(1.0)), vec![1.0, 1.0]);
    assert_eq!(slope(Tensor::sqrt), vec![f32::INFINITY, 0.25]);
}

// ------------------------------------------------------------------
// Scalars against an integer dtype
// ------------------------------------------------------------------

#[test]
fn integer_scalar_arithmetic_truncates_fractions_and_rejects_the_rest() {
    let x = Tensor::from_vec(vec![2i64, 4, 6], [3], &CPU).unwrap();
    let i = |t: &Tensor| t.to_vec::<i64>().unwrap();
    assert_eq!(i(&x.sub_scalar(-1.9).unwrap()), vec![3, 5, 7]);
    assert_eq!(i(&x.div_scalar(2.9).unwrap()), vec![1, 2, 3]);
    // The operators and `leaky_relu` share the rule, so none of them panics
    // over a finite fraction.
    assert_eq!(i(&(&x * 0.5)), vec![0, 0, 0]);
    assert_eq!(i(&(2.9 - &x)), vec![0, -2, -4]);
    assert_eq!(i(&(9.9 / &x)), vec![4, 2, 1]);
    let signed = x.neg().unwrap();
    assert_eq!(i(&signed.leaky_relu(0.5).unwrap()), vec![0, 0, 0]);
    assert_eq!(i(&signed.leaky_relu(2.5).unwrap()), vec![-4, -8, -12]);

    // `NaN as i64` is 0 and an infinity saturates: neither is the scalar the
    // caller wrote.
    let nan = f64::NAN;
    for bad in [nan, f64::INFINITY, f64::NEG_INFINITY, 2f64.powi(63), -1e300] {
        for (op, result) in [
            ("add_scalar", x.add_scalar(bad)),
            ("sub_scalar", x.sub_scalar(bad)),
            ("mul_scalar", x.mul_scalar(bad)),
            ("div_scalar", x.div_scalar(bad)),
        ] {
            assert!(
                matches!(&result, Err(Error::InvalidArg { op: got, .. }) if *got == op),
                "{op}({bad}): {result:?}"
            );
        }
    }
    let lowest = Tensor::zeros([1], DType::I64, &CPU).unwrap();
    let lowest = lowest.add_scalar(-(2f64.powi(63))).unwrap();
    assert_eq!(i(&lowest), vec![i64::MIN]);
}

#[test]
fn integer_fills_narrow_their_value() {
    let x = Tensor::from_vec(vec![2i64, 4], [2], &CPU).unwrap();
    let mask = Tensor::from_vec(vec![true, false], [2], &CPU).unwrap();
    for (value, stored) in [
        (2.9, 2),
        (-2.9, -2),
        (f64::INFINITY, i64::MAX),
        (f64::NEG_INFINITY, i64::MIN),
    ] {
        let out = x.masked_fill(&mask, value).unwrap();
        assert_eq!(out.to_vec::<i64>().unwrap(), vec![stored, 4], "{value}");
        let full = Tensor::full([1], value, DType::I64, &CPU).unwrap();
        assert_eq!(full.to_vec::<i64>().unwrap(), vec![stored], "{value}");
    }
    for (op, result) in [
        ("masked_fill", x.masked_fill(&mask, f64::NAN)),
        ("full", Tensor::full([1], f64::NAN, DType::I64, &CPU)),
        ("full", x.full_like(f64::NAN)),
    ] {
        assert!(
            matches!(&result, Err(Error::InvalidArg { op: got, .. }) if *got == op),
            "{op}: {result:?}"
        );
    }
}

/// Truncating a bound can move it outwards: `clamp(2.5, 5.0)` returned `2`.
#[test]
fn integer_clamp_rounds_its_bounds_inwards() {
    let x = Tensor::from_vec(vec![-9i64, -3, 0, 2, 4, 9], [6], &CPU).unwrap();
    let clamp = |min, max| x.clamp(min, max).unwrap().to_vec::<i64>().unwrap();
    assert_eq!(clamp(2.5, 5.0), vec![3, 3, 3, 3, 4, 5]);
    assert_eq!(clamp(0.0, 5.5), vec![0, 0, 0, 2, 4, 5]);
    assert_eq!(clamp(-5.5, -2.5), vec![-5, -3, -3, -3, -3, -3]);
    assert_eq!(clamp(3.0, f64::INFINITY), vec![3, 3, 3, 3, 4, 9]);
    assert_eq!(clamp(-1e300, 1e300), vec![-9, -3, 0, 2, 4, 9]);
    for (min, max) in [(2.2, 2.8), (3.0, 2.0), (f64::NAN, 1.0)] {
        assert!(matches!(
            x.clamp(min, max),
            Err(Error::InvalidArg { op: "clamp", .. })
        ));
    }
}
