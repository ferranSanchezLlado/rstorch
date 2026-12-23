//! The matrix-product convolution against the generic loops it replaces.

use super::super::{
    conv, conv2d_forward_generic, conv2d_input_grad_generic, conv2d_weight_grad_generic,
};
use super::*;
use crate::backend::{Conv2dParams, ConvOp, View};
use crate::layout::Layout;
use crate::storage::{CpuStorage, Storage};
use std::sync::Arc;

/// Reproducible values in `[-1, 1)`.
fn noise(seed: u64, len: usize) -> Vec<f32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn len(dims: [usize; 4]) -> usize {
    dims.iter().product()
}

fn params(
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
) -> Conv2dParams {
    Conv2dParams {
        kernel,
        stride,
        padding,
        dilation,
    }
}

/// The three products `(name, fast, generic)` for one geometry, each over the
/// two operands it multiplies.
type Kernels = [(
    &'static str,
    fn(&[f32], &[f32], &Conv2dGeometry) -> Vec<f32>,
    fn(&[f32], &[f32], &Conv2dGeometry) -> Vec<f32>,
); 3];

fn dense(dims: [usize; 4]) -> Layout {
    Layout::contiguous(dims).unwrap()
}

const KERNELS: Kernels = [
    ("forward", forward, |x, w, geo| {
        conv2d_forward_generic(
            x,
            &dense(geo.input_dims()),
            w,
            &dense(geo.weight_dims()),
            geo,
        )
    }),
    ("input_grad", input_grad, |g, w, geo| {
        conv2d_input_grad_generic(
            g,
            &dense(geo.output_dims()),
            w,
            &dense(geo.weight_dims()),
            geo,
        )
    }),
    ("weight_grad", weight_grad, |g, x, geo| {
        conv2d_weight_grad_generic(
            g,
            &dense(geo.output_dims()),
            x,
            &dense(geo.input_dims()),
            geo,
        )
    }),
];

/// Operands for each of [`KERNELS`], in order.
fn operands(geo: &Conv2dGeometry) -> [(Vec<f32>, Vec<f32>); 3] {
    let x = noise(3, len(geo.input_dims()));
    let w = noise(5, len(geo.weight_dims()));
    let g = noise(7, len(geo.output_dims()));
    [(x.clone(), w.clone()), (g.clone(), w), (g, x)]
}

/// Both sum the same products in different orders, so they agree within
/// `terms · eps · Σ|a·b|`, once for each side. The generic loops over absolute
/// values give that sum exactly where it is needed.
fn assert_matches_the_generic_loops(input: [usize; 4], out_channels: usize, p: &Conv2dParams) {
    let weight = [out_channels, input[1], p.kernel.0, p.kernel.1];
    let Ok(geo) = Conv2dGeometry::conv2d("conv2d", &input, &weight, p) else {
        return;
    };
    let terms = [
        input[1] * geo.window(),
        out_channels * geo.window(),
        input[0] * geo.out_h * geo.out_w,
    ];
    for (((name, fast, generic), (a, b)), terms) in KERNELS.iter().zip(operands(&geo)).zip(terms) {
        let got = fast(&a, &b, &geo);
        let expected = generic(&a, &b, &geo);
        let abs = |v: &[f32]| v.iter().map(|v| v.abs()).collect::<Vec<_>>();
        let magnitude = generic(&abs(&a), &abs(&b), &geo);
        assert_eq!(got.len(), expected.len(), "{name} {input:?} {p:?}");
        for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
            let bound = 2.0 * (terms + 2) as f32 * f32::EPSILON * magnitude[i];
            assert!(
                (g - e).abs() <= bound,
                "{name} {input:?} {p:?}: element {i} is {g}, expected {e}"
            );
        }
    }
}

#[test]
fn matches_the_generic_loops_over_a_parameter_grid() {
    for kernel in [(1, 1), (3, 3), (2, 3), (4, 1)] {
        for stride in [(1, 1), (2, 1), (3, 2)] {
            // Up to more padding than kernel, where whole windows see none of
            // the image.
            for padding in [(0, 0), (1, 1), (0, 2), (5, 4)] {
                for dilation in [(1, 1), (2, 1), (1, 3)] {
                    let p = params(kernel, stride, padding, dilation);
                    assert_matches_the_generic_loops([3, 3, 7, 8], 5, &p);
                }
            }
        }
    }
}

#[test]
fn matches_the_generic_loops_at_the_edges() {
    let same = params((3, 3), (1, 1), (1, 1), (1, 1));
    // One row or column, and extents of zero on every axis.
    assert_matches_the_generic_loops([1, 1, 1, 1], 1, &same);
    assert_matches_the_generic_loops([2, 3, 1, 9], 2, &same);
    assert_matches_the_generic_loops([0, 3, 5, 5], 2, &same);
    assert_matches_the_generic_loops([2, 0, 5, 5], 2, &same);
    assert_matches_the_generic_loops([2, 3, 5, 5], 0, &same);
    let wide = params((2, 2), (1, 1), (2, 2), (1, 1));
    assert_matches_the_generic_loops([2, 3, 0, 5], 2, &wide);
    assert_matches_the_generic_loops([2, 3, 5, 0], 2, &wide);

    // Several strips per image, strips that are pieces of one row (with and
    // without steps between the columns they read), and more batch items than weight-grad groups.
    let strips = [1, 8, 66, 66];
    const { assert!(8 * 9 * 66 * 66 > STRIP) };
    assert_matches_the_generic_loops(strips, 2, &same);
    for stride in [1, 3] {
        let wide = params((1, 129), (1, stride), (0, 70), (1, 2));
        assert_matches_the_generic_loops([1, 4, 2, 2048], 3, &wide);
    }
    assert_matches_the_generic_loops([GROUPS + 9, 2, 5, 5], 3, &same);
    // A weight too large to give every group its own copy.
    const { assert!(90 * 90 * 9 * GROUPS > GROUPS_LEN) };
    assert_matches_the_generic_loops([2, 90, 3, 3], 90, &same);
}

/// The scratch a thread holds is bounded even when one output row of `col` is
/// far over the budget, and the strips still visit every position once.
#[test]
fn a_strip_never_outgrows_its_budget() {
    // The last one has a single column of `col` larger than the budget.
    for (input, kernel) in [
        ([1, 4, 3, 2048], (1, 257)),
        ([1, 16, 80, 80], (3, 3)),
        ([1, 1024, 1, 260], (1, 257)),
    ] {
        let p = params(kernel, (1, 1), (0, 0), (1, 1));
        let weight = [1, input[1], kernel.0, kernel.1];
        let geo = Conv2dGeometry::conv2d("conv2d", &input, &weight, &p).unwrap();
        let unfold = Unfold::new(&geo);
        assert!(unfold.rows * geo.out_h * geo.out_w > STRIP);

        let image = vec![1.0f32; len(input)];
        let mut buffer = Vec::new();
        let mut next = 0;
        for strip in unfold.strips() {
            assert_eq!(unfold.start(&strip), next, "strips are consecutive");
            next += strip.len();
            unfold.columns(&image, &strip, &mut buffer);
            assert!(
                buffer.capacity() <= STRIP.max(unfold.rows),
                "{input:?} {kernel:?}: {} elements of scratch",
                buffer.capacity()
            );
        }
        assert_eq!(next, geo.out_h * geo.out_w);
    }
}

fn f32_storage(data: Vec<f32>) -> Storage {
    Storage::Cpu(CpuStorage::F32(Arc::new(data)))
}

fn as_f32(storage: &Storage) -> &[f32] {
    match storage {
        Storage::Cpu(CpuStorage::F32(values)) => values,
        _ => panic!("expected f32 storage"),
    }
}

/// Every operand of every op as a transposed, offset view gives the same bits
/// as its contiguous copy.
#[test]
fn strided_operands_match_their_contiguous_copies() {
    let p = params((3, 2), (2, 1), (1, 1), (1, 1));
    let (x, w) = ([2, 3, 6, 7], [4, 3, 3, 2]);
    let geo = Conv2dGeometry::conv2d("conv2d", &x, &w, &p).unwrap();
    let g = geo.output_dims();
    for (op, dims) in [
        (ConvOp::Conv2d, vec![x, w]),
        (ConvOp::Conv2dInputGrad, vec![g, w, x]),
        (ConvOp::Conv2dWeightGrad, vec![g, x, w]),
    ] {
        let mut strided = Vec::new();
        let mut copies = Vec::new();
        for (seed, [a, b, c, d]) in (11..).zip(dims) {
            // Stored as `[a + 1, d, c, b]`, viewed as `[a, b, c, d]`.
            let stored = noise(seed, (a + 1) * b * c * d);
            let view = Layout::contiguous([a + 1, d, c, b]).unwrap();
            let view = view.transpose(1, 3).unwrap().narrow(0, 1, a).unwrap();
            let copy = super::super::dense(&stored, &view).into_owned();
            strided.push((f32_storage(stored), view));
            copies.push((f32_storage(copy), dense([a, b, c, d])));
        }
        let run = |operands: &[(Storage, Layout)]| {
            let views: Vec<_> = operands.iter().map(|(s, l)| View::new(s, l)).collect();
            conv(op, &views, &p).unwrap()
        };
        assert_eq!(as_f32(&run(&strided)), as_f32(&run(&copies)), "{op:?}");
    }
}

/// An infinite weight only reaches outputs whose window reads it over the
/// image. Multiplying the padding by it instead would give NaN.
#[test]
fn padding_never_meets_an_infinite_factor() {
    let p = params((1, 2), (1, 1), (0, 1), (1, 1));
    let (il, wl) = (dense([1, 1, 1, 14]), dense([1, 1, 1, 2]));
    let geo = Conv2dGeometry::conv2d("conv2d", il.dims(), wl.dims(), &p).unwrap();
    assert!(pays_off(&geo, FORWARD_WIDTH) && pays_off(&geo, WEIGHT_GRAD_WIDTH));
    let input = f32_storage(vec![1.0; 14]);
    let weight = f32_storage(vec![f32::INFINITY, 1.0]);
    let views = [View::new(&input, &il), View::new(&weight, &wl)];
    let out = conv(ConvOp::Conv2d, &views, &p).unwrap();
    assert_eq!(as_f32(&out)[0], 1.0);
    assert_eq!(as_f32(&out)[1..], [f32::INFINITY; 14]);

    let gl = dense(geo.output_dims());
    let mut grad = vec![0.0; 15];
    grad[0] = f32::INFINITY;
    let grad = f32_storage(grad);
    let views = [
        View::new(&grad, &gl),
        View::new(&input, &il),
        View::new(&weight, &wl),
    ];
    let out = conv(ConvOp::Conv2dWeightGrad, &views, &p).unwrap();
    assert_eq!(as_f32(&out), [0.0, f32::INFINITY]);
}

/// Few and many batch items take different parallel routes, and a wide weight
/// gradient a third; none of them may show in the result.
#[cfg(feature = "rayon")]
#[test]
fn every_pool_size_gives_the_same_bits() {
    let p = params((3, 3), (1, 1), (1, 1), (1, 1));
    for (input, out_channels) in [
        ([1, 16, 24, 24], 16),
        ([19, 8, 12, 12], 16),
        ([4, 90, 3, 3], 90),
    ] {
        let weight = [out_channels, input[1], 3, 3];
        let geo = Conv2dGeometry::conv2d("conv2d", &input, &weight, &p).unwrap();
        for ((name, fast, _), (a, b)) in KERNELS.iter().zip(operands(&geo)) {
            let on = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let out = pool.install(|| fast(&a, &b, &geo));
                out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            // Largest first: `parallel` keeps the first pool size it sees, and
            // with one thread it would never split anything.
            let most = on(12);
            for threads in [3, 2, 1] {
                assert!(on(threads) == most, "{name} {input:?} on {threads} threads");
            }
        }
    }
}
