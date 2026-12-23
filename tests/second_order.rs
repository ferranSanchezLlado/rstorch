//! Second derivatives: finite differences of the first-order gradient of every
//! differentiable op, and closed forms where one is at hand.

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

/// Check every case at the same inputs, reporting all that fail.
fn check_all(cases: &[(&str, Op)], inputs: &[Tensor]) {
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(name, op)| {
            let checked = check_second_grad(op, inputs, 1e-5, 1e-6);
            checked.err().map(|e| format!("{name}: {e}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Away from zero, from ±1 and from each other, so that no kink is in reach.
fn smooth() -> Tensor {
    t(&[0.7, -1.3, 2.1, -0.4, 1.6, -2.2], [2, 3])
}

fn positive() -> Tensor {
    t(&[0.7, 1.3, 2.1, 0.4, 1.6, 2.2], [2, 3])
}

#[test]
fn elementwise_unary() {
    check_all(
        &[
            ("relu", |x| x[0].relu()?.mul(&x[0])),
            ("gelu", |x| x[0].gelu()),
            ("gelu_tanh", |x| x[0].gelu_tanh()),
            ("exp", |x| x[0].exp()),
            ("tanh", |x| x[0].tanh()),
            ("sigmoid", |x| x[0].sigmoid()),
            ("neg", |x| x[0].neg()?.exp()),
            ("abs", |x| x[0].abs()?.mul(&x[0])),
            ("sign", |x| x[0].sign()?.mul(&x[0].exp()?)),
            ("recip", |x| x[0].recip()),
            ("floor", |x| x[0].floor()?.mul(&x[0].exp()?)),
            ("ceil", |x| x[0].ceil()?.mul(&x[0].exp()?)),
            ("round", |x| x[0].round()?.mul(&x[0].exp()?)),
            ("erf", |x| x[0].erf()),
            ("pow 3", |x| x[0].pow(3.0)),
            ("pow -2", |x| x[0].pow(-2.0)),
            ("pow 1", |x| x[0].pow(1.0)?.exp()),
            ("pow 0", |x| x[0].pow(0.0)?.mul(&x[0].exp()?)),
            ("clamp", |x| x[0].exp()?.clamp(0.5, 4.0)),
            ("silu", |x| x[0].silu()),
            ("leaky_relu", |x| {
                x[0].exp()?.sub_scalar(1.0)?.leaky_relu(0.1)
            }),
            ("softplus", |x| x[0].softplus()),
            ("elu", |x| x[0].elu(0.7)),
            ("add_scalar", |x| x[0].add_scalar(2.0)?.tanh()),
            ("sub_scalar", |x| x[0].sub_scalar(2.0)?.tanh()),
            ("mul_scalar", |x| x[0].mul_scalar(0.3)?.tanh()),
            ("div_scalar", |x| x[0].div_scalar(3.0)?.tanh()),
            ("cumsum", |x| x[0].cumsum(1)?.tanh()),
            ("masked_fill", |x| {
                let mask = x[0].gt(&x[0].zeros_like()?)?;
                x[0].exp()?.masked_fill(&mask, 2.0)
            }),
        ],
        &[smooth()],
    );
    check_all(
        &[
            ("ln", |x| x[0].ln()),
            ("sqrt", |x| x[0].sqrt()),
            ("pow 1.5", |x| x[0].pow(1.5)),
        ],
        &[positive()],
    );
}

#[test]
fn elementwise_binary_with_broadcasting() {
    let cases: [(&str, Op); 8] = [
        ("add", |x| x[0].add(&x[1])?.tanh()),
        ("sub", |x| x[0].sub(&x[1])?.tanh()),
        ("mul", |x| x[0].mul(&x[1])),
        ("div", |x| x[0].div(&x[1])),
        ("rdiv", |x| x[1].div(&x[0])),
        ("maximum", |x| x[0].exp()?.maximum(&x[1].exp()?)),
        ("minimum", |x| x[0].exp()?.minimum(&x[1].exp()?)),
        ("where", |x| {
            let condition = x[0].gt(&x[0].zeros_like()?)?;
            condition.where_cond(&x[0].exp()?, &x[1].tanh()?)
        }),
    ];
    // Same shape, a missing leading axis, a size-1 axis, and a scalar.
    for (values, dims) in [
        (&[1.1, 0.9, -1.7, 0.5, -0.8, 1.2][..], vec![2, 3]),
        (&[1.1, 0.9, -1.7], vec![3]),
        (&[1.1, -0.9], vec![2, 1]),
        (&[1.1], vec![]),
    ] {
        check_all(&cases, &[smooth(), t(values, dims)]);
    }
}

#[test]
fn reductions() {
    check_all(
        &[
            ("sum", |x| x[0].exp()?.sum(0)?.tanh()),
            ("sum_keepdim", |x| x[0].mul(&x[0].sum_keepdim(1)?)),
            ("sum_all", |x| x[0].mul(&x[0])?.sum_all()?.sqrt()),
            ("mean", |x| x[0].exp()?.mean(1)?.tanh()),
            ("mean_all", |x| x[0].exp()?.mean_all()?.tanh()),
            ("max", |x| x[0].exp()?.max(1)?.tanh()),
            ("min_keepdim", |x| x[0].exp()?.min_keepdim(0)?.tanh()),
            ("max_all", |x| x[0].exp()?.max_all()),
            ("prod", |x| x[0].prod(1)),
            ("prod inner axis", |x| x[0].prod_keepdim(0)),
            ("prod_all", |x| x[0].prod_all()),
            ("var", |x| x[0].tanh()?.var(1)),
            ("var_all", |x| x[0].tanh()?.var_all()),
            ("std", |x| x[0].std(0)),
            ("std_all", |x| x[0].std_all()),
            ("norm 1", |x| x[0].tanh()?.norm(1, 1.0)),
            ("norm 2", |x| x[0].norm(1, 2.0)),
            ("norm 3", |x| x[0].norm_keepdim(0, 3.0)),
            ("norm_all", |x| x[0].norm_all(2.0)),
            ("softmax", |x| x[0].softmax(-1)),
            ("softmax, composed", |x| x[0].softmax(0)),
            ("log_softmax", |x| x[0].log_softmax(1)),
        ],
        &[smooth()],
    );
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

#[test]
fn matmul_and_shape_ops() {
    let cases: [(&str, Op); 12] = [
        ("matmul", |x| x[0].matmul(&x[1])),
        ("matmul, broadcast batch", |x| {
            let a = Tensor::stack(&[&x[0], &x[0].tanh()?], 0)?;
            a.matmul(&x[1])
        }),
        ("reshape", |x| x[0].reshape([3, 2])?.mul(&x[1])),
        ("transpose", |x| x[0].transpose(0, 1)?.mul(&x[1])),
        ("permute", |x| x[0].permute(&[1, 0])?.mul(&x[1])),
        ("squeeze", |x| x[0].unsqueeze(1)?.exp()?.squeeze(1)),
        ("narrow", |x| {
            x[0].narrow(1, 1, 2)?.matmul(&x[1].narrow(0, 1, 2)?)
        }),
        ("broadcast_to", |x| x[0].broadcast_to([2, 2, 3])?.tanh()),
        ("cat", |x| {
            Tensor::cat(&[&x[0], &x[1].transpose(0, 1)?], 0)?.tanh()
        }),
        ("stack", |x| Tensor::stack(&[&x[0], &x[0]], 1)?.tanh()),
        ("repeat", |x| x[0].repeat(&[2, 1])?.tanh()),
        ("to_device, contiguous", |x| {
            x[0].transpose(0, 1)?.contiguous()?.to_device(&CPU)?.exp()
        }),
    ];
    check_all(&cases, &[smooth(), randn([3, 2], 1)]);
}

#[test]
fn indexing() {
    check_all(
        &[
            ("index_select", |x| {
                x[0].index_select(0, &Tensor::index_vec(&[1, 0, 1], &CPU)?)?
                    .tanh()
            }),
            ("index_select, inner", |x| {
                x[0].index_select(1, &Tensor::index_vec(&[2, 2], &CPU)?)?
                    .tanh()
            }),
            ("gather", |x| {
                let at = Tensor::from_vec(vec![2i64, 2, 0], [1, 3], &CPU)?;
                x[0].gather(0, &at.eq(&at)?.to_dtype(DType::I64)?)?.tanh()
            }),
            ("sort", |x| {
                let (values, _) = x[0].sort(1, true)?;
                values.mul(&values.cumsum(1)?)
            }),
            ("topk", |x| Ok(x[0].exp()?.topk(2, 1, true)?.0)),
            ("flip", |x| x[0].flip(1)?.mul(&x[0])),
        ],
        &[smooth()],
    );
}

#[test]
fn losses() {
    check_all(
        &[
            ("cross_entropy", |x| {
                x[0].cross_entropy(&Tensor::from_vec(vec![2i64, 0], [2], &CPU)?)
            }),
            ("cross_entropy_ignore_index", |x| {
                let labels = Tensor::from_vec(vec![2i64, -100], [2], &CPU)?;
                x[0].cross_entropy_ignore_index(&labels, -100)
            }),
            ("mse_loss", |x| x[0].tanh()?.mse_loss(&x[1])),
        ],
        &[smooth(), randn([2, 3], 5)],
    );
}

#[test]
fn normalization_layers() {
    type Layer = fn(&Tensor) -> Result<Tensor>;
    let x = randn([2, 3, 2, 2], 7);
    let layers: [(&str, Layer); 5] = [
        // The rank-1 affine over the last axis is the fused path.
        ("LayerNorm, fused", |x| {
            LayerNorm::new([2], &CPU)?
                .to_dtype_f64()?
                .forward(x, Mode::TRAIN)
        }),
        ("LayerNorm, composed", |x| {
            LayerNorm::new([2, 2], &CPU)?
                .to_dtype_f64()?
                .forward(x, Mode::TRAIN)
        }),
        ("RMSNorm", |x| {
            RMSNorm::new([2], &CPU)?
                .to_dtype_f64()?
                .forward(x, Mode::TRAIN)
        }),
        ("BatchNorm2d", |x| {
            BatchNorm2d::new(3, &CPU)?
                .to_dtype_f64()?
                .forward(x, Mode::TRAIN)
        }),
        ("BatchNorm2d, eval", |x| {
            let x = x.tanh()?;
            BatchNorm2d::new(3, &CPU)?
                .to_dtype_f64()?
                .forward(&x, Mode::EVAL.recorded())
        }),
    ];
    for (name, layer) in layers {
        check_second_grad(|x| layer(&x[0])?.tanh(), from_ref(&x), 1e-5, 1e-5)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// `ModuleExt::to_dtype` by value, for building an `F64` layer in one line.
trait F64Layer: Module + Sized {
    fn to_dtype_f64(mut self) -> Result<Self> {
        self.to_dtype(DType::F64)?;
        Ok(self)
    }
}
impl<M: Module + Sized> F64Layer for M {}

#[test]
fn convolution_and_pooling() {
    let x = randn([2, 2, 5, 4], 11);
    let w = randn([4, 2, 3, 2], 12);
    let cases: [(&str, Op); 8] = [
        ("conv2d", |x| x[0].conv2d(&x[1], (1, 1), (0, 0), (1, 1))),
        ("conv2d, stride and padding", |x| {
            x[0].conv2d(&x[1], (2, 1), (1, 1), (1, 1))?.tanh()
        }),
        ("conv2d, dilation", |x| {
            x[0].conv2d(&x[1], (1, 2), (2, 0), (2, 1))?.tanh()
        }),
        // Leaves input rows and columns that no window reaches.
        ("conv2d, remainder", |x| {
            x[0].conv2d(&x[1], (3, 3), (0, 0), (1, 1))?.tanh()
        }),
        ("avg_pool2d", |x| {
            x[0].avg_pool2d((3, 2), (2, 1), (1, 1))?.tanh()
        }),
        ("avg_pool2d, remainder", |x| {
            x[0].avg_pool2d((2, 2), (2, 3), (0, 0))?.tanh()
        }),
        ("max_pool2d", |x| {
            x[0].max_pool2d((3, 2), (2, 1), (1, 1))?.tanh()
        }),
        ("max_pool2d, remainder", |x| {
            x[0].max_pool2d((2, 2), (2, 3), (0, 0))?.tanh()
        }),
    ];
    check_all(&cases, &[x, w]);
}

#[test]
fn attention_and_recurrent_layers() {
    let x = randn([1, 3, 4], 21);
    check_second_grad(
        |x| {
            let attention =
                MultiHeadAttention::new(4, 2, &CPU, &mut Rng::seed(3))?.to_dtype_f64()?;
            let mask = Tensor::causal_mask(3, &CPU)?;
            attention.attend(&x[0], Some(&mask), Mode::TRAIN)
        },
        from_ref(&x),
        1e-5,
        1e-5,
    )
    .unwrap();
    check_second_grad(
        |x| {
            let lstm = rstorch::nn::LstmCell::new(4, 2, &CPU, &mut Rng::seed(3))?.to_dtype_f64()?;
            Ok(lstm.step(&x[0].reshape([3, 4])?, None, Mode::TRAIN)?.h)
        },
        from_ref(&x),
        1e-5,
        1e-5,
    )
    .unwrap();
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
