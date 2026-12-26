//! Second derivatives: closed forms, delicate inputs, and losses built from
//! gradients. The finite differences of every op's gradient are in the table of
//! `src/testing/ops.rs`.

use rstorch::nn::Forward;
use rstorch::prelude::*;
use rstorch::testing::{check_grad, check_second_grad};
use rstorch::{BackwardOptions, func};
use std::slice::from_ref;

const CPU: Device = Device::Cpu;

type Op = fn(&[Tensor]) -> Result<Tensor>;

fn t(values: &[f64], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape, &CPU).unwrap()
}

fn randn(shape: impl Into<Shape>, seed: u64) -> Tensor {
    Tensor::randn(shape, DType::F64, &CPU, &mut Rng::seed(seed)).unwrap()
}

fn v(t: &Tensor) -> Vec<f64> {
    t.to_vec::<f64>().unwrap()
}

fn assert_close(got: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected) {
        assert!(
            (g - e).abs() <= tol * (1.0 + e.abs()),
            "{got:?} vs {expected:?}"
        );
    }
}

/// Away from zero, from ±1 and from each other, so that no kink is in reach.
fn smooth() -> Tensor {
    t(&[0.7, -1.3, 2.1, -0.4, 1.6, -2.2], [2, 3])
}

#[test]
fn prod_at_zeros() {
    // One zero in the first line and two in the second. The first derivative is
    // mostly zero there, and its own derivative is not.
    let x = t(&[0.0, 2.0, 3.0, 0.0, 0.0, 5.0], [2, 3]);
    let hessian = func::hessian(|x| x.prod(1)?.sum_all(), &x).unwrap();
    let h = v(&hessian);
    let at = |i: usize, j: usize| h[i * 6 + j];
    assert_eq!((at(0, 1), at(0, 2), at(1, 2)), (3.0, 2.0, 0.0));
    assert_eq!((at(3, 4), at(3, 5), at(4, 5)), (5.0, 0.0, 0.0));
    check_second_grad(|x| x[0].prod(1), &[x], 1e-4, 1e-6).unwrap();
}

#[test]
fn prod_of_lines_of_every_short_length() {
    // Lengths around powers of two, where the passes of the running products
    // change in number, with zeros to divide by.
    for n in 1..=9 {
        let x = randn([2, n], 70 + n as u64);
        let holes: Vec<bool> = (0..2 * n).map(|i| i == 1 || i == n + n / 2).collect();
        let holes = Tensor::from_vec(holes, [2, n], &CPU).unwrap();
        let x = x.masked_fill(&holes, 0.0).unwrap();
        check_second_grad(|x| x[0].prod(1), &[x], 1e-4, 1e-6)
            .unwrap_or_else(|e| panic!("{n}: {e}"));
    }
}

// ---------------------------------------------------------------------------
// Singular points: finite where a naive second derivative is 0/0
// ---------------------------------------------------------------------------

#[test]
fn second_derivatives_stay_finite_at_removable_singularities() {
    let hessian = |f: Op, x: &Tensor| v(&func::hessian(|x| f(from_ref(x)), x).unwrap());
    let zeros = t(&[0.0, 0.0], [2]);
    // gelu''(0) = 2φ(0).
    let curvature = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
    assert_close(
        &hessian(|x| x[0].gelu()?.sum_all(), &zeros),
        &[curvature, 0.0, 0.0, curvature],
        1e-12,
    );
    // The root under `norm` and `std` has a zero subgradient there, which is
    // what a gradient penalty meets on a critic that ignores its input.
    for f in [
        (|x| x[0].norm_all(2.0)) as Op,
        |x| x[0].norm(0, 3.0),
        |x| x[0].std_all(),
        |x| x[0].relu()?.sum_all(),
        |x| x[0].abs()?.sum_all(),
    ] {
        assert_eq!(hessian(f, &zeros), vec![0.0; 4]);
    }
    // x² by `pow` divides nothing.
    assert_eq!(
        hessian(|x| x[0].pow(2.0)?.sum_all(), &zeros),
        vec![2.0, 0.0, 0.0, 2.0]
    );
    // A masked class takes no part, at any order.
    let masked = t(&[0.3, f64::NEG_INFINITY, -0.2], [1, 3]);
    let with_mask = hessian(
        |x| x[0].cross_entropy(&Tensor::from_vec(vec![2i64], [1], &CPU)?),
        &masked,
    );
    let without = hessian(
        |x| x[0].cross_entropy(&Tensor::from_vec(vec![1i64], [1], &CPU)?),
        &t(&[0.3, -0.2], [1, 2]),
    );
    let [a, b, c, d] = without[..] else {
        unreachable!()
    };
    assert_close(&with_mask, &[a, 0.0, b, 0.0, 0.0, 0.0, c, 0.0, d], 1e-12);
    let softmax = hessian(|x| x[0].softmax(1)?.pow(2.0)?.sum_all(), &masked);
    assert!(softmax.iter().all(|h| h.is_finite()), "{softmax:?}");
}

// ---------------------------------------------------------------------------
// Closed forms
// ---------------------------------------------------------------------------

#[test]
fn softmax_cross_entropy_hessian_is_the_covariance() {
    let logits = t(&[0.2, -1.0, 0.7, 1.5], [1, 4]);
    let label = Tensor::from_vec(vec![2i64], [1], &CPU).unwrap();
    let hessian = func::hessian(|x| x.cross_entropy(&label), &logits).unwrap();
    assert_eq!(hessian.dims(), &[1, 4, 1, 4]);
    let p = v(&logits.softmax(1).unwrap());
    let expected: Vec<f64> = (0..16)
        .map(|k| (k / 4, k % 4))
        .map(|(i, j)| p[i] * (f64::from(u8::from(i == j)) - p[j]))
        .collect();
    assert_close(&v(&hessian), &expected, 1e-12);
}

#[test]
fn two_layer_mlp_hessian_is_symmetric_and_matches_the_closed_form() {
    // f(x) = w2ᵀ·tanh(W1·x), so H = W1ᵀ·diag(w2 ⊙ tanh''(W1·x))·W1.
    let (w1, w2) = (randn([5, 3], 31), randn([1, 5], 32));
    let x = randn([3, 1], 33);
    let f = |x: &Tensor| w2.matmul(&w1.matmul(x)?.tanh()?);
    let hessian = func::hessian(f, &x).unwrap().reshape([3, 3]).unwrap();
    let h = w1.matmul(&x).unwrap().tanh().unwrap();
    let second = h.mul(&h).unwrap().sub_scalar(1.0).unwrap().mul(&h).unwrap();
    let diagonal = second
        .mul_scalar(2.0)
        .unwrap()
        .mul(&w2.transpose(0, 1).unwrap());
    let scaled = w1.mul(&diagonal.unwrap()).unwrap();
    let expected = w1.transpose(0, 1).unwrap().matmul(&scaled).unwrap();
    assert_close(&v(&hessian), &v(&expected), 1e-12);
    assert_close(&v(&hessian), &v(&hessian.transpose(0, 1).unwrap()), 1e-12);

    // The cheap products agree with the matrix.
    let direction = randn([3, 1], 34);
    let product = func::hvp(f, &x, &direction).unwrap();
    assert_close(
        &v(&product),
        &v(&expected.matmul(&direction).unwrap()),
        1e-12,
    );
}

// ---------------------------------------------------------------------------
// Losses built from derivatives, against finite differences in the parameters
// ---------------------------------------------------------------------------

/// `mean((‖∂critic/∂x‖ − 1)²)` for a two-layer critic with parameters `w`.
fn gradient_penalty(w: &[Tensor], x: &Tensor) -> Result<Tensor> {
    let critic = |x: &Tensor| x.matmul(&w[0])?.gelu()?.matmul(&w[1])?.sum_all();
    let slope = func::grad(critic, x)?;
    slope.norm(1, 2.0)?.sub_scalar(1.0)?.pow(2.0)?.mean_all()
}

#[test]
fn gradient_penalty_trains_the_parameters() {
    let x = randn([4, 3], 41);
    let w = [randn([3, 5], 42), randn([5, 1], 43)];
    check_grad(|w| gradient_penalty(w, &x), &w, 1e-5, 1e-7).unwrap();

    // The same penalty through `backward_with`, with parameters and an optimizer.
    let mut model: Sequential = Sequential::new()
        .push(Linear::new(3, 8, &CPU, &mut Rng::seed(1)).unwrap())
        .push(Gelu)
        .push(Linear::new(8, 1, &CPU, &mut Rng::seed(2)).unwrap());
    let x = x.to_dtype(DType::F32).unwrap();
    let mut optimizer = Adam::new(0.02);
    let create_graph = BackwardOptions::new().with_create_graph(true);
    let mut penalties = Vec::new();
    for _ in 0..60 {
        let traced = x.traced().unwrap();
        let score = model.forward(&traced, Mode::TRAIN).unwrap();
        let grads = score.sum_all().unwrap().into_backward_with(&create_graph);
        let slope = grads.unwrap().wrt_input(&traced).unwrap();
        let penalty = slope.norm(1, 2.0).unwrap().sub_scalar(1.0).unwrap();
        let penalty = penalty.pow(2.0).unwrap().mean_all().unwrap();
        penalties.push(penalty.item().unwrap());
        // The slope does not involve the last bias; the scores do.
        let loss = score.pow(2.0).unwrap().mean_all().unwrap().add(&penalty);
        let grads = loss.unwrap().into_backward().unwrap();
        optimizer.step(&mut model, grads).unwrap();
    }
    assert!(penalties[59] < 0.05 * penalties[0], "{penalties:?}");
}

#[test]
fn a_differential_equation_residual_trains_the_parameters() {
    // u″(x) + u(x), with u a small network: third-order terms in the weights.
    let x = t(&[0.1, 0.5, 0.9], [3, 1]);
    let w = [randn([1, 4], 51), randn([4, 1], 52)];
    check_grad(
        |w| {
            let u = |x: &Tensor| x.matmul(&w[0])?.tanh()?.matmul(&w[1]);
            let slope = |x: &Tensor| func::grad(|x| u(x)?.sum_all(), x);
            let curvature = func::grad(|x| slope(x)?.sum_all(), &x)?;
            curvature.add(&u(&x)?)?.pow(2.0)?.mean_all()
        },
        &w,
        1e-5,
        1e-7,
    )
    .unwrap();
}

#[test]
fn fusion_changes_nothing() {
    let x = randn([4, 3], 61);
    let w = [randn([3, 5], 62), randn([5, 1], 63)];
    let run = || {
        let w = [w[0].traced()?, w[1].traced()?];
        let grads = gradient_penalty(&w, &x)?.backward()?;
        Ok([v(&grads.wrt_input(&w[0])?), v(&grads.wrt_input(&w[1])?)].concat())
    };
    let eager: Result<Vec<f64>> = run();
    let fused: Result<Vec<f64>> = {
        let _fusion = rstorch::lazy::set_fusion(rstorch::lazy::Fusion::On);
        run()
    };
    assert_eq!(eager.unwrap(), fused.unwrap());
}

#[test]
fn reduced_precision_agrees_with_the_wide_dtype() {
    let functions: [(&str, Op); 11] = [
        ("activations", |x| {
            x[0].gelu()?.add(&x[0].softplus()?)?.add(&x[0].elu(0.7)?)
        }),
        ("division", |x| x[0].div(&x[0].mul(&x[0])?.add_scalar(1.0)?)),
        ("statistics", |x| {
            x[0].std_keepdim(1)?.mul(&x[0].norm_keepdim(0, 2.0)?)
        }),
        ("prod", |x| x[0].prod(1)),
        ("softmax", |x| x[0].softmax(-1)),
        ("cumsum", |x| x[0].cumsum(1)?.tanh()),
        ("broadcast", |x| x[0].mul(&x[0].narrow(0, 0, 1)?)),
        ("mse", |x| x[0].tanh()?.mse_loss(&x[0])),
        ("cross_entropy", |x| {
            x[0].cross_entropy(&Tensor::from_vec(vec![2i64, 0], [2], &CPU)?)
        }),
        ("layer norm", |x| {
            let mut norm = LayerNorm::new([3], &CPU)?;
            norm.to_dtype(x[0].dtype())?;
            norm.forward(&x[0], Mode::TRAIN)
        }),
        ("convolution and pooling", |x| {
            let image = x[0].reshape([1, 1, 2, 3])?;
            let weight = x[0].narrow(1, 0, 2)?.reshape([1, 1, 2, 2])?;
            let h = image.conv2d(&weight, (1, 1), (1, 1), (1, 1))?;
            h.max_pool2d((2, 2), (1, 1), (0, 0))?
                .mul(&h.avg_pool2d((2, 2), (1, 1), (0, 0))?)
        }),
    ];
    let direction = t(&[1.0, -0.5, 0.25, 0.75, 1.0, -1.0], [2, 3]);
    for (name, function) in functions {
        let product = |dtype: DType| {
            let x = smooth().to_dtype(dtype)?;
            let hvp = func::hvp(
                |x| function(from_ref(x))?.sum_all(),
                &x,
                &direction.to_dtype(dtype)?,
            )?;
            assert_eq!(hvp.dtype(), dtype, "{name}");
            hvp.to_dtype(DType::F64)?.to_vec::<f64>()
        };
        let wide = product(DType::F64).unwrap();
        for (dtype, tol) in [(DType::F32, 1e-5), (DType::F16, 2e-2), (DType::BF16, 1e-1)] {
            let narrow = product(dtype).unwrap_or_else(|e| panic!("{name}, {dtype}: {e}"));
            let scale = wide.iter().fold(1.0f64, |scale, v| scale.max(v.abs()));
            for (n, w) in narrow.iter().zip(&wide) {
                assert!(
                    (n - w).abs() <= tol * scale,
                    "{name}, {dtype}: {narrow:?} vs {wide:?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The traced formula is as good as the ordinary one
// ---------------------------------------------------------------------------

#[test]
fn a_traced_prod_gradient_is_finite_wherever_the_ordinary_one_is() {
    let create_graph = BackwardOptions::new().with_create_graph(true);
    let check = |x: &Tensor, tol: f64| {
        let x = x.traced().unwrap();
        let y = x.prod(0).unwrap();
        let f64s = |grads: Grads| v(&grads.wrt_input(&x).unwrap().to_dtype(DType::F64).unwrap());
        let plain = f64s(y.backward().unwrap());
        assert!(plain.iter().all(|g| g.is_finite()), "{plain:?}");
        assert_close(&f64s(y.backward_with(&create_graph).unwrap()), &plain, tol);
    };
    let hessian = |x: &Tensor| {
        let hessian = func::hessian(|x| x.prod(0), x).unwrap();
        v(&hessian.to_dtype(DType::F64).unwrap())
    };
    // The powers of two in between leave the range that the answers are in.
    let powers =
        |exponents: &[i32]| -> Vec<f64> { exponents.iter().map(|&e| 2f64.powi(e)).collect() };
    for (dtype, exponents) in [
        (DType::F16, [-4, -4, -4, 8, 8]),
        (DType::F16, [8, 8, -4, -4, -4]),
        (DType::F32, [-42, -42, -42, 65, 65]),
        (DType::F32, [-50, -45, -45, 70, 70]),
        (DType::F64, [-340, -340, -340, 515, 515]),
    ] {
        let x = t(&powers(&exponents), [5]).to_dtype(dtype).unwrap();
        check(&x, 1e-6);
        let total: i32 = exponents.iter().sum();
        for (k, got) in hessian(&x).iter().enumerate() {
            let (i, j) = (k / 5, k % 5);
            let expected = match i == j {
                true => 0.0,
                false => 2f64.powi(total - exponents[i] - exponents[j]),
            };
            assert!(
                (got - expected).abs() <= 1e-6 * expected,
                "{dtype} {i} {j}: {got}"
            );
        }
    }
    // Lines long enough that factors of a constant size would overflow if they
    // were not balanced against each other.
    let signs = randn([4096], 91).sign().unwrap();
    check(&signs.mul_scalar(1.0002).unwrap(), 1e-9);
    let long = randn([600], 92).tanh().unwrap().exp().unwrap();
    check(&long.to_dtype(DType::F32).unwrap(), 1e-4);
    // A zero whose own entry is the only one that is not zero, and underflow.
    let holed = t(&[1e30, 0.0, 1e-20, 1e5], [4])
        .to_dtype(DType::F32)
        .unwrap();
    check(&holed, 1e-6);
    let entries = hessian(&holed);
    assert!(entries.iter().all(|h| h.is_finite()), "{entries:?}");
    let tiny = t(&[1e-20, 1e-20, 1e-20, 1e10], [4]);
    check(&tiny.to_dtype(DType::F32).unwrap(), 1e-6);
}

#[test]
fn a_prod_hessian_is_right_where_the_gradient_is_out_of_range() {
    // Lines with an element whose own first derivative under- or overflows,
    // although second derivatives do not.
    let lines: [&[f64]; 9] = [
        &[1e-25, 1e-25, 1.0],
        &[1e25, 1e25, 1.0],
        &[1e-12; 5],
        &[1e-3; 14],
        &[1e-10; 5],
        &[1e12, 1e12, 1e12, 1e-30, 1e-6],
        &[1e-25, 1e-25, 1e-25, 1e33, 1.0, -2.0],
        &[1e-30, 1e30, 1e30, 1e-30, 1e30, 0.0],
        &[1e38, 1e-38, 1e38, 1e-38],
    ];
    for line in lines {
        let n = line.len();
        let x = t(line, [n]).to_dtype(DType::F32).unwrap();
        let hessian = func::hessian(|x| x.prod(0), &x).unwrap();
        let hessian = hessian.to_vec::<f32>().unwrap();
        for (k, &got) in hessian.iter().enumerate() {
            let (i, j) = (k / n, k % n);
            assert_eq!(got.to_bits(), hessian[j * n + i].to_bits(), "not symmetric");
            // In logarithms, which do not overflow on the way.
            let rest = || (0..n).filter(|&l| l != i && l != j).map(|l| line[l]);
            let sign: f64 = rest()
                .map(|v| if v == 0.0 { 0.0 } else { v.signum() })
                .product();
            let size = rest()
                .filter(|&v| v != 0.0)
                .map(|v| v.abs().ln())
                .sum::<f64>();
            let expected = if i == j {
                0.0
            } else {
                (sign * size.exp()) as f32
            };
            let close = (got - expected).abs() <= 1e-5 * expected.abs() + f32::MIN_POSITIVE;
            assert!(
                got == expected || close,
                "{line:?} [{i}, {j}]: {got} vs {expected}"
            );
        }
    }
    // The same in F64, which nothing is wider than.
    let x = t(&[1e-200, 1e-200, 1.0], [3]);
    let hessian = v(&func::hessian(|x| x.prod(0), &x).unwrap());
    assert_close(
        &[hessian[2] / 1e-200, hessian[6] / 1e-200],
        &[1.0, 1.0],
        1e-12,
    );
}

#[test]
fn prod_has_a_third_derivative() {
    let x = t(&[0.7, 0.0, -1.3, 2.1, 0.0, 1.6, -0.4, 0.9], [2, 4]);
    let slope = |x: &[Tensor]| func::grad(|x| x.prod(1)?.exp()?.sum_all(), &x[0]);
    check_second_grad(slope, &[x], 1e-4, 1e-6).unwrap();
}

#[test]
fn max_pool_picks_the_winners_of_its_kernel() {
    // ⟨J·v, u⟩ = ⟨v, Jᵀ·u⟩ for inputs where the choice is delicate: ties,
    // infinities, NaN, the lowest finite value, and padding around them.
    let low = f64::from(half_min());
    let inf = f64::INFINITY;
    let values = [
        -inf,
        low,
        1.0,
        1.0,
        low,
        -inf,
        -inf,
        -inf,
        inf,
        inf,
        f64::NAN,
        2.0,
        0.0,
        -0.0,
        -inf,
        low,
        3.0,
        f64::NAN,
        -inf,
        low,
    ];
    let x = t(&values, [1, 1, 4, 5]).to_dtype(DType::F16).unwrap();
    let v_in = randn([1, 1, 4, 5], 95).to_dtype(DType::F16).unwrap();
    for (kernel, stride, padding) in [
        ((1, 2), (1, 2), (0, 0)),
        ((2, 2), (2, 2), (0, 0)),
        ((2, 2), (1, 1), (1, 1)),
        ((3, 3), (2, 1), (1, 1)),
        ((3, 2), (1, 2), (1, 0)),
        ((2, 3), (3, 2), (1, 1)),
    ] {
        let pool = |x: &Tensor| x.max_pool2d(kernel, stride, padding);
        let jacobian = func::jacobian(pool, &x).unwrap();
        let product = func::jvp(pool, &x, &v_in).unwrap().1;
        let outputs = product.num_elements();
        let expected = jacobian.reshape([outputs, 20]).unwrap();
        let expected = expected.matmul(&v_in.reshape([20, 1]).unwrap()).unwrap();
        assert_eq!(
            product
                .reshape([outputs, 1])
                .unwrap()
                .to_vec::<half::f16>()
                .unwrap(),
            expected.to_vec::<half::f16>().unwrap(),
            "kernel {kernel:?}, stride {stride:?}, padding {padding:?}"
        );
    }
}

fn half_min() -> f32 {
    half::f16::MIN.to_f32()
}

#[test]
fn the_checker_accepts_a_function_that_changes_dtype() {
    check_second_grad(
        |x| x[0].pow(2.0)?.to_dtype(DType::F32),
        &[smooth()],
        1e-4,
        1e-5,
    )
    .unwrap();
}
