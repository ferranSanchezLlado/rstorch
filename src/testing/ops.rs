//! One table of every differentiable operation, and the checks all of them have
//! to pass.
//!
//! [`table`] holds an [`Entry`] per operation: its name, the function, and what
//! to feed it. The tests below run each entry through
//!
//! - finite differences of its gradient, and of the gradient of that gradient,
//!   in `F64`;
//! - `F32` against the `F64` result narrowed, for gradients of both orders;
//! - strided operands against dense ones, forward and backward, to the bit on
//!   the CPU;
//! - `F16` and `BF16` against the `F32` result narrowed, over eight decades of
//!   inputs and six of cotangents. This is what holds an operation to the
//!   crate's rule for them: compute wide, narrow once;
//! - zeros, infinities and NaN in every dtype;
//! - Metal, CUDA and WGPU against the CPU, where the feature and a device are there;
//! - an operand that comes from an index out of range, which those only find out
//!   later: the output and every gradient have to report it, also where they or
//!   the operand have no elements.
//!
//! # Adding an operation
//!
//! Add a line to [`table`], named after the public method or layer. Anything
//! after a space or a comma in the name tells variants apart. Without a line the
//! tests at the end of this file fail: they compare the table with the public
//! functions and methods of `src/tensor`, `src/nn` and `src/models` that return
//! tensors (those of layers and models only when they return one they made),
//! with the types there that implement `Forward`, and with the names that reach
//! [`record`](crate::autograd::record) while the table runs. What has no gradient
//! goes in [`NOT_DIFFERENTIABLE`] instead, and what is written so that a scan of
//! the source misses it in [`REQUIRED`] as well.
//!
//! The function takes only tensors and must not capture. It gets inputs of
//! every float dtype and on every device, so constants it needs are made from
//! `x[0]`. Without further calls an input is a tensor of distinct values between
//! 0.15 and 2.85 in size and of either sign, none within 0.15 of an integer, so
//! that a kink at an integer is out of reach of the finite differences.
//!
//! A reduced-precision result has to be within one unit in the last place of
//! its own. An operation made of several rounded ones cannot promise that:
//! [`Entry::composite`] measures against the largest element instead, and says
//! up to what magnitude of input the steps in between are in range.
//! [`Entry::cancels`] is for a gradient that is what remains of larger terms.

use super::{check_grad, check_second_grad, from_f64_vec, to_f64_vec};
use crate::autograd::{BackwardOptions, recorded_during};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::Result;
use crate::models::{Activation, DecoderTransformer, TransformerConfig};
use crate::nn::{self, Forward, Mode, Module, ModuleExt};
use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::tensor::ops::loss::{CrossEntropyOptions, Reduction};
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;

const CPU: Device = Device::Cpu;
const REDUCED: [DType; 2] = [DType::F16, DType::BF16];

type Op = fn(&[Tensor]) -> Result<Tensor>;

struct Entry {
    name: &'static str,
    op: Op,
    inputs: Vec<Vec<usize>>,
    /// Whether the function is only defined for positive inputs.
    positive: bool,
    /// The largest scale of inputs a composite is checked at in `F16`/`BF16`,
    /// and the error it may make there, in units in the last place of the
    /// largest element.
    composite: Option<(f64, f64)>,
    /// Why an output or gradient is a sum whose terms nearly cancel, so that
    /// rounding them leaves little of it. Such an entry is held to its error
    /// against the largest element of anything it computes.
    cancels: Option<&'static str>,
    /// The same, but only shown by the rounding of CUDA. The other devices are held to
    /// the ordinary error.
    cancels_on_cuda: Option<&'static str>,
}

impl Entry {
    fn positive(mut self) -> Entry {
        self.positive = true;
        self
    }

    fn cancels(mut self, why: &'static str) -> Entry {
        self.cancels = Some(why);
        self
    }

    fn cancels_on_cuda(mut self, why: &'static str) -> Entry {
        self.cancels_on_cuda = Some(why);
        self
    }

    fn composite(mut self, up_to: f64, ulps: f64) -> Entry {
        self.composite = Some((up_to, ulps));
        self
    }

    /// The public method or layer it is an entry for.
    fn method(&self) -> &'static str {
        let end = self.name.find([' ', ',']).unwrap_or(self.name.len());
        &self.name[..end]
    }

    /// The inputs of the module docs, times `scale`, on the CPU.
    fn inputs(&self, scale: f64, dtype: DType) -> Vec<Tensor> {
        let mut n = 0u32;
        let mut next = || {
            n += 1;
            // Multiples of the golden ratio never come close to each other.
            let spread = (f64::from(n) * 0.618_033_988_749_895).fract();
            let size = f64::from(n * 7 % 3) + 0.15 + 0.7 * spread;
            let negative = !self.positive && (n * 5 % 7) % 2 == 1;
            scale * if negative { -size } else { size }
        };
        let mut of = |dims: &Vec<usize>| {
            let values = (0..dims.iter().product()).map(|_| next()).collect();
            Tensor::from_vec(values, dims.as_slice(), &CPU)?.to_dtype(dtype)
        };
        self.inputs.iter().map(|dims| of(dims).unwrap()).collect()
    }
}

/// An operation on one 2-by-3 matrix.
fn unary(name: &'static str, op: Op) -> Entry {
    on(name, &[&[2, 3]], op)
}

/// An operation on inputs of the given shapes.
fn on(name: &'static str, inputs: &[&[usize]], op: Op) -> Entry {
    Entry {
        name,
        op,
        inputs: inputs.iter().map(|dims| dims.to_vec()).collect(),
        positive: false,
        composite: None,
        cancels: None,
        cancels_on_cuda: None,
    }
}

/// Run a layer built in `F32`, with the same parameter values whatever the dtype
/// of `x`: those that fit in the narrowest one.
fn layer<M: Module>(
    x: &Tensor,
    build: impl FnOnce(&mut Rng) -> Result<M>,
    run: impl FnOnce(&mut M) -> Result<Tensor>,
) -> Result<Tensor> {
    let mut layer = build(&mut Rng::seed(3))?;
    layer.to_dtype(DType::BF16)?;
    layer.to_dtype(x.dtype())?;
    layer.to_device(&x.device())?;
    run(&mut layer)
}

/// Run a small attention layer, as [`layer`] does.
fn attention(
    x: &Tensor,
    run: impl FnOnce(&mut nn::MultiHeadAttention) -> Result<Tensor>,
) -> Result<Tensor> {
    let build = |rng: &mut Rng| nn::MultiHeadAttention::new(4, 2, &CPU, rng);
    layer(x, build, run)
}

/// Run a small model with GPT-2's options, as [`layer`] does.
fn gpt(x: &Tensor, run: impl FnOnce(&mut DecoderTransformer) -> Result<Tensor>) -> Result<Tensor> {
    let build = |rng: &mut Rng| {
        let config = TransformerConfig::new(11, 4, 8, 2, 1)
            .with_attention_bias(true)
            .with_tied_output(true)
            .with_activation(Activation::GeluTanh);
        DecoderTransformer::new(config, &CPU, rng)
    };
    layer(x, build, run)
}

/// The rows of an embedding table plus the same rows of `x`, which is shaped like
/// the table: what is differentiated is the table, and it has to be an input.
fn embedding(x: &Tensor, run: impl FnOnce(&mut nn::Embedding) -> Result<Tensor>) -> Result<Tensor> {
    let mut table = nn::Embedding::new(3, 2, &CPU, &mut Rng::seed(3))?;
    table.to_dtype(x.dtype())?;
    table.to_device(&x.device())?;
    let rows = run(&mut table)?;
    x.index_select(0, &ids(x, &[2, 0], &[2])?)?.add(&rows)
}

thread_local! {
    /// How many calls of [`ids`] are left until the one to spoil, and the bad
    /// index to do it with.
    static SPOILED_IDS: Cell<Option<(usize, i64)>> = const { Cell::new(None) };
    /// What the function of an entry computed [`beside`] its output, if anyone
    /// wants to know.
    static BESIDE: RefCell<Option<Vec<Tensor>>> = const { RefCell::new(None) };
}

fn ids(like: &Tensor, values: &[i64], dims: &[usize]) -> Result<Tensor> {
    let ids = Tensor::from_vec(values.to_vec(), dims, &like.device())?;
    match SPOILED_IDS.take() {
        Some((0, index)) => spoiled(&ids, index),
        later => {
            SPOILED_IDS.set(later.map(|(calls, index)| (calls - 1, index)));
            Ok(ids)
        }
    }
}

/// `x`, computed from what the bad `index` selected as well.
fn spoiled(x: &Tensor, index: i64) -> Result<Tensor> {
    let device = x.device();
    let index = Tensor::from_vec(vec![index], [1], &device)?;
    let failed = Tensor::zeros([1], x.dtype(), &device)?.index_select(0, &index)?;
    x.add(&failed.reshape(vec![1; x.rank()])?.mul_scalar(0.0)?)
}

/// The `output` of an operation that has other results too.
fn beside(output: Tensor, others: &[&Tensor]) -> Tensor {
    BESIDE.with_borrow_mut(|beside| {
        if let Some(beside) = beside {
            beside.extend(others.iter().map(|&other| other.detach()));
        }
    });
    output
}

/// A weight for each of three classes, in values every float dtype holds.
fn class_weights(like: &Tensor) -> Result<Tensor> {
    from_f64_vec(&[0.5, 2.0, 1.25], &like.detach().narrow(0, 0, 1)?)?.reshape([3])
}

fn weighted_classes(like: &Tensor) -> Result<CrossEntropyOptions> {
    Ok(CrossEntropyOptions::new().with_class_weights(class_weights(like)?))
}

fn is_positive(x: &Tensor) -> Result<Tensor> {
    x.gt(&x.zeros_like()?)
}

/// The pullback of `f` at zero as a function of the cotangent: the gradient ops
/// that are only recorded inside a backward pass.
fn pullback(dims: &[usize], g: &Tensor, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let at = Tensor::zeros(dims, g.dtype(), &g.device())?.traced()?;
    let options = BackwardOptions::new().with_create_graph(true);
    let grads = f(&at)?.backward_with(&options.with_cotangent(g.clone()))?;
    grads.wrt_input(&at)
}

fn table() -> Vec<Entry> {
    let mut table = vec![
        // ---- elementwise, one operand ----
        unary("relu", |x| x[0].relu()),
        unary("gelu", |x| x[0].gelu()),
        unary("gelu_tanh", |x| x[0].gelu_tanh()),
        unary("exp", |x| x[0].exp()),
        unary("tanh", |x| x[0].tanh()),
        unary("sigmoid", |x| x[0].sigmoid()),
        unary("neg", |x| x[0].neg()),
        unary("abs", |x| x[0].abs()),
        unary("sign", |x| x[0].sign()),
        unary("recip", |x| x[0].recip()),
        unary("floor", |x| x[0].floor()),
        unary("ceil", |x| x[0].ceil()),
        unary("round", |x| x[0].round()),
        unary("erf", |x| x[0].erf()),
        unary("sin", |x| x[0].sin()),
        unary("cos", |x| x[0].cos()),
        unary("expm1", |x| x[0].expm1()),
        unary("log1p", |x| x[0].log1p()).positive(),
        unary("ln", |x| x[0].ln()).positive(),
        unary("sqrt", |x| x[0].sqrt()).positive(),
        unary("pow 3", |x| x[0].pow(3.0)),
        unary("pow -1", |x| x[0].pow(-1.0)),
        unary("pow -2", |x| x[0].pow(-2.0)),
        unary("pow 1", |x| x[0].pow(1.0)),
        unary("pow 0", |x| x[0].pow(0.0)),
        unary("pow 1.5", |x| x[0].pow(1.5)).positive(),
        unary("clamp", |x| x[0].clamp(-1.0, 2.0)),
        unary("silu", |x| x[0].silu()),
        unary("leaky_relu", |x| x[0].leaky_relu(0.1)),
        unary("softplus", |x| x[0].softplus()),
        unary("elu", |x| x[0].elu(0.7)),
        unary("add_scalar", |x| x[0].add_scalar(2.0)),
        unary("sub_scalar", |x| x[0].sub_scalar(2.0)),
        unary("mul_scalar", |x| x[0].mul_scalar(0.3)),
        unary("div_scalar", |x| x[0].div_scalar(3.0)),
        unary("cumsum", |x| x[0].cumsum(1)),
        unary("cumsum, outer axis", |x| x[0].cumsum(0)),
        unary("masked_fill", |x| {
            x[0].masked_fill(&is_positive(&x[0])?, 2.0)
        }),
        unary("masked_fill, broadcasting", |x| {
            let mask = is_positive(&x[0].detach().narrow(0, 0, 1)?)?.unsqueeze(1)?;
            x[0].masked_fill(&mask.broadcast_to([2, 1, 3])?, 2.0)
        }),
        // ---- reductions ----
        unary("sum", |x| x[0].sum(0)),
        unary("sum_keepdim", |x| x[0].sum_keepdim(1)),
        unary("sum_all", |x| x[0].sum_all()),
        unary("mean", |x| x[0].mean(1)),
        unary("mean_keepdim", |x| x[0].mean_keepdim(0)),
        unary("mean_all", |x| x[0].mean_all()),
        unary("max", |x| x[0].max(1)),
        unary("max_keepdim", |x| x[0].max_keepdim(0)),
        unary("max_all", |x| x[0].max_all()),
        unary("min", |x| x[0].min(0)),
        unary("min_keepdim", |x| x[0].min_keepdim(1)),
        unary("min_all", |x| x[0].min_all()),
        unary("prod", |x| x[0].prod(1)),
        unary("prod_keepdim", |x| x[0].prod_keepdim(0)),
        unary("prod_all", |x| x[0].prod_all()),
        unary("var", |x| x[0].var(1)),
        unary("var_keepdim", |x| x[0].var_keepdim(0)),
        unary("var_all", |x| x[0].var_all()),
        unary("std", |x| x[0].std(0)),
        unary("std_keepdim", |x| x[0].std_keepdim(1)),
        unary("std_all", |x| x[0].std_all()),
        unary("norm 1", |x| x[0].norm(1, 1.0)),
        unary("norm 2", |x| x[0].norm(1, 2.0)),
        unary("norm_keepdim 3", |x| x[0].norm_keepdim(0, 3.0)),
        unary("norm_all", |x| x[0].norm_all(2.0)),
        unary("softmax", |x| x[0].softmax(-1)),
        unary("softmax, outer axis", |x| x[0].softmax(0)),
        unary("log_softmax", |x| x[0].log_softmax(-1)),
        unary("log_softmax, outer axis", |x| x[0].log_softmax(0)),
        unary("logsumexp", |x| x[0].logsumexp(-1)),
        unary("logsumexp_keepdim, outer axis", |x| {
            x[0].logsumexp_keepdim(0)
        }),
        // ---- shape ----
        unary("reshape", |x| x[0].reshape([3, 2])),
        unary("reshape, copying", |x| x[0].transpose(0, 1)?.reshape([6])),
        unary("transpose", |x| x[0].transpose(0, 1)),
        unary("permute", |x| x[0].permute(&[1, 0])),
        on("permute, three axes", &[&[2, 1, 3]], |x| {
            x[0].permute(&[2, 0, 1])
        }),
        unary("unsqueeze", |x| x[0].unsqueeze(1)),
        on("squeeze", &[&[2, 1, 3]], |x| x[0].squeeze(1)),
        unary("narrow", |x| x[0].narrow(1, 1, 2)),
        unary("narrow, first rows", |x| x[0].narrow(0, 0, 1)),
        unary("broadcast_to", |x| x[0].broadcast_to([2, 2, 3])),
        on("broadcast_to, size-1 axis", &[&[1, 3]], |x| {
            x[0].broadcast_to([2, 3])
        }),
        on("cat", &[&[2, 3], &[1, 3]], |x| {
            Tensor::cat(&[&x[0], &x[1]], 0)
        }),
        on("stack", &[&[2, 3], &[2, 3]], |x| {
            Tensor::stack(&[&x[0], &x[1]], 1)
        }),
        on("cat, last axis", &[&[2, 2], &[2, 1]], |x| {
            Tensor::cat(&[&x[0], &x[1]], -1)
        }),
        unary("repeat", |x| x[0].repeat(&[2, 2])),
        // Swapped, so that a gradient in the wrong piece is a wrong number.
        unary("split", |x| {
            let pieces = x[0].split(&[1, 2], 1)?;
            Tensor::cat(&[&pieces[1], &pieces[0]], 1)
        }),
        unary("chunk", |x| {
            let pieces = x[0].chunk(2, 1)?;
            Tensor::cat(&pieces.iter().rev().collect::<Vec<_>>(), 1)
        }),
        unary("contiguous", |x| x[0].transpose(0, 1)?.contiguous()),
        unary("to_device", |x| x[0].to_device(&CPU)),
        unary("to_dtype", |x| {
            let wide = x[0].dtype().accumulation_dtype();
            x[0].to_dtype(wide)?.to_dtype(x[0].dtype())
        }),
        // ---- indexing ----
        unary("index_select", |x| {
            x[0].index_select(0, &ids(&x[0], &[1, 0, 1], &[3])?)
        }),
        unary("index_select, last axis", |x| {
            x[0].index_select(1, &ids(&x[0], &[2, 2], &[2])?)
        }),
        unary("gather", |x| {
            x[0].gather(1, &ids(&x[0], &[2, 0, 2, 1, 1, 1], &[2, 3])?)
        }),
        unary("gather, smaller index", |x| {
            x[0].gather(0, &ids(&x[0], &[1, 0], &[1, 2])?)
        }),
        unary("take_along_dim", |x| {
            x[0].take_along_dim(1, &ids(&x[0], &[2, 0], &[2, 1])?)
        }),
        unary("sort", |x| {
            let (values, positions) = x[0].sort(1, true)?;
            Ok(beside(values, &[&positions]))
        }),
        unary("topk", |x| {
            let (values, positions) = x[0].topk(2, 1, false)?;
            Ok(beside(values, &[&positions]))
        }),
        unary("flip", |x| x[0].flip(1)),
        unary("tril", |x| x[0].tril(0)),
        unary("triu", |x| x[0].triu(1)),
        // ---- matmul ----
        on("matmul", &[&[2, 3], &[3, 2]], |x| x[0].matmul(&x[1])),
        on("matmul, batched", &[&[2, 2, 3], &[2, 3, 1]], |x| {
            x[0].matmul(&x[1])
        }),
        on("matmul, broadcasting", &[&[2, 2, 3], &[3, 2]], |x| {
            x[0].matmul(&x[1])
        }),
        on("matmul, size-1 batch", &[&[2, 2, 3], &[1, 3, 2]], |x| {
            x[0].matmul(&x[1])
        }),
        on("matmul, broadcasting left", &[&[2, 3], &[2, 3, 2]], |x| {
            x[0].matmul(&x[1])
        }),
        // ---- losses ----
        unary("cross_entropy", |x| {
            x[0].cross_entropy(&ids(&x[0], &[2, 0], &[2])?)
        }),
        unary("cross_entropy_ignore_index", |x| {
            x[0].cross_entropy_ignore_index(&ids(&x[0], &[2, -100], &[2])?, -100)
        }),
        on("mse_loss", &[&[2, 3], &[2, 3]], |x| x[0].mse_loss(&x[1])),
        unary("cross_entropy_with, everything", |x| {
            let options = weighted_classes(&x[0])?
                .with_label_smoothing(0.1)
                .with_ignore_index(-100);
            let x = Tensor::cat(&[&x[0], &x[0].neg()?], 0)?;
            x.cross_entropy_with(&ids(&x, &[2, -100, 0, 1], &[4])?, &options)
        }),
        unary("cross_entropy_with, weighted rows", |x| {
            let options = weighted_classes(&x[0])?.with_reduction(Reduction::None);
            x[0].cross_entropy_with(&ids(&x[0], &[2, 0], &[2])?, &options)
        }),
        on("cross_entropy_with, soft", &[&[2, 3], &[2, 3]], |x| {
            x[0].cross_entropy_with(&x[1], &CrossEntropyOptions::new())
        }),
        on(
            "cross_entropy_with, soft and weighted",
            &[&[2, 3], &[2, 3]],
            |x| {
                let options = weighted_classes(&x[0])?
                    .with_label_smoothing(0.1)
                    .with_reduction(Reduction::None);
                x[0].cross_entropy_with(&x[1], &options)
            },
        ),
        unary("nll_loss", |x| {
            let options = weighted_classes(&x[0])?;
            x[0].nll_loss(&ids(&x[0], &[2, 0], &[2])?, &options)
        }),
        on("nll_loss, soft", &[&[2, 3], &[2, 3]], |x| {
            let options = CrossEntropyOptions::new().with_reduction(Reduction::Sum);
            x[0].nll_loss(&x[1], &options)
        }),
        on(
            "binary_cross_entropy_with_logits",
            &[&[2, 3], &[2, 3]],
            |x| x[0].binary_cross_entropy_with_logits(&x[1], None, Reduction::Mean),
        ),
        on(
            "binary_cross_entropy_with_logits, weighted",
            &[&[2, 3], &[2, 3]],
            |x| {
                let weight = class_weights(&x[0])?;
                x[0].binary_cross_entropy_with_logits(&x[1], Some(&weight), Reduction::None)
            },
        ),
        on("l1_loss", &[&[2, 3], &[2, 3]], |x| {
            x[0].l1_loss(&x[1], Reduction::Mean)
        }),
        on("huber_loss", &[&[2, 3], &[2, 3]], |x| {
            x[0].huber_loss(&x[1], 1.5, Reduction::Mean)
        }),
        on("huber_loss, rows", &[&[2, 3], &[2, 3]], |x| {
            x[0].huber_loss(&x[1], 0.7, Reduction::None)
        }),
        on("kl_div", &[&[2, 3], &[2, 3]], |x| {
            x[0].kl_div(&x[1], Reduction::Sum)
        })
        .positive(),
        // ---- convolution and pooling ----
        on("conv2d", &[&[1, 2, 4, 3], &[2, 2, 2, 2]], |x| {
            x[0].conv2d(&x[1], (1, 1), (0, 0), (1, 1))
        }),
        on(
            "conv2d, stride and padding",
            &[&[2, 1, 4, 3], &[2, 1, 3, 2]],
            |x| x[0].conv2d(&x[1], (2, 1), (1, 1), (1, 1)),
        ),
        // The next three leave input rows and columns that no window reaches.
        on("conv2d, remainder", &[&[1, 2, 5, 4], &[1, 2, 2, 2]], |x| {
            x[0].conv2d(&x[1], (3, 3), (0, 0), (1, 1))
        }),
        on("max_pool2d, remainder", &[&[1, 1, 5, 4]], |x| {
            x[0].max_pool2d((2, 2), (2, 3), (0, 0))
        }),
        on("avg_pool2d, remainder", &[&[1, 1, 5, 4]], |x| {
            x[0].avg_pool2d((2, 2), (2, 3), (0, 0))
        }),
        on("conv2d, dilation", &[&[1, 2, 5, 5], &[1, 2, 2, 2]], |x| {
            x[0].conv2d(&x[1], (2, 2), (1, 1), (2, 2))
        }),
        on("conv2d, pointwise", &[&[1, 2, 2, 2], &[2, 2, 1, 1]], |x| {
            x[0].conv2d(&x[1], (1, 1), (0, 0), (1, 1))
        }),
        on("max_pool2d", &[&[1, 2, 4, 4]], |x| {
            x[0].max_pool2d((2, 2), (2, 2), (0, 0))
        }),
        on("max_pool2d, overlapping", &[&[1, 1, 5, 4]], |x| {
            x[0].max_pool2d((3, 2), (2, 1), (1, 1))
        }),
        on("avg_pool2d", &[&[1, 2, 4, 4]], |x| {
            x[0].avg_pool2d((2, 2), (2, 2), (0, 0))
        }),
        on("avg_pool2d, overlapping", &[&[1, 1, 5, 4]], |x| {
            x[0].avg_pool2d((3, 2), (2, 1), (1, 1))
        }),
        // ---- what only a backward pass records ----
        on("sum_to", &[&[2, 2, 3]], |x| x[0].sum_to(&[2, 1])),
        on("sum_to, everything", &[&[2, 3]], |x| x[0].sum_to(&[1, 1])),
        on("index_add", &[&[3, 2]], |g| {
            pullback(&[2, 2], &g[0], |at| {
                at.index_select(0, &ids(at, &[1, 1, 0], &[3])?)
            })
        }),
        on("scatter_add", &[&[2, 3]], |g| {
            pullback(&[2, 2], &g[0], |at| {
                at.gather(1, &ids(at, &[1, 1, 0, 0, 1, 0], &[2, 3])?)
            })
        }),
        // ---- normalization, with the parameters as inputs ----
        on("LayerNorm::forward", &[&[2, 4], &[4], &[4]], |x| {
            nn::layer_norm_forward(&x[0], &x[1], Some(&x[2]), 1e-5)
        }),
        on(
            "LayerNorm, two axes",
            &[&[2, 2, 3], &[2, 3], &[2, 3]],
            |x| nn::layer_norm_forward(&x[0], &x[1], Some(&x[2]), 1e-5),
        ),
        on("RMSNorm", &[&[2, 4], &[4]], |x| {
            nn::rms_norm_forward(&x[0], &x[1], 1e-6)
        }),
        on("BatchNorm2d", &[&[2, 2, 1, 3], &[2], &[2]], |x| {
            batch_norm(x, Mode::TRAIN)
        }),
        on("BatchNorm2d, eval", &[&[2, 2, 1, 3], &[2], &[2]], |x| {
            batch_norm(x, Mode::EVAL)
        }),
        // ---- layers ----
        unary("Relu", |x| nn::Relu.forward(&x[0], Mode::TRAIN)),
        unary("Gelu", |x| nn::Gelu.forward(&x[0], Mode::TRAIN)),
        unary("GeluTanh", |x| nn::GeluTanh.forward(&x[0], Mode::TRAIN)),
        unary("Identity", |x| {
            nn::Identity.forward(&x[0], Mode::TRAIN)?.add_scalar(0.0)
        }),
        on("Flatten", &[&[2, 1, 3]], |x| {
            nn::Flatten::new().forward(&x[0], Mode::TRAIN)
        }),
        unary("Dropout", |x| {
            nn::Dropout::new(0.5, &mut Rng::seed(4))?.forward(&x[0], Mode::TRAIN)
        }),
        on("MaxPool2d", &[&[1, 1, 4, 4]], |x| {
            nn::MaxPool2d::new((2, 2)).forward(&x[0], Mode::TRAIN)
        }),
        on("AvgPool2d", &[&[1, 1, 4, 4]], |x| {
            nn::AvgPool2d::new((2, 2)).forward(&x[0], Mode::TRAIN)
        }),
        on("Embedding", &[&[3, 2]], |x| {
            let ids = ids(&x[0], &[2, 0], &[2])?;
            embedding(&x[0], |l| l.forward(&ids, Mode::EVAL))
        }),
        on("lookup", &[&[3, 2]], |x| {
            let ids = ids(&x[0], &[2, 0], &[2])?;
            embedding(&x[0], |l| l.lookup(&ids, Mode::EVAL))
        }),
        on("Linear", &[&[2, 3]], |x| {
            let build = |rng: &mut Rng| nn::Linear::new(3, 2, &CPU, rng);
            layer(&x[0], build, |l| l.forward(&x[0], Mode::TRAIN))
        })
        .composite(1e2, 2.0),
        on("Conv2d", &[&[1, 1, 3, 3]], |x| {
            let build = |rng: &mut Rng| nn::Conv2d::new(1, 2, (2, 2), &CPU, rng);
            layer(&x[0], build, |l| l.forward(&x[0], Mode::TRAIN))
        })
        .composite(1e2, 2.0),
        on("Sequential", &[&[2, 3]], |x| {
            let build = |rng: &mut Rng| {
                let first = nn::Linear::new(3, 4, &CPU, rng)?;
                let last = nn::Linear::new(4, 2, &CPU, rng)?;
                Ok(nn::Sequential::new().push(first).push(nn::Gelu).push(last))
            };
            layer(&x[0], build, |l| l.forward(&x[0], Mode::TRAIN))
        })
        .composite(1e2, 4.0),
        // ---- attention ----
        on(
            "scaled_dot_product_attention",
            &[&[2, 3], &[4, 3], &[4, 2]],
            |x| nn::scaled_dot_product_attention(&x[0], &x[1], &x[2], None),
        )
        .composite(1.0, 16.0)
        // Rounding each step to F32 moves it by up to 286 units in the last place.
        .cancels_on_cuda(
            "one row's weights are nearly one-hot, where a softmax's gradient cancels",
        ),
        on(
            "scaled_dot_product_attention, masked",
            &[&[2, 3, 4], &[2, 3, 4], &[2, 3, 4]],
            |x| {
                let mask = Tensor::causal_mask(3, &x[0].device())?;
                nn::scaled_dot_product_attention(&x[0], &x[1], &x[2], Some(&mask))
            },
        )
        .composite(1.0, 16.0),
        // Large keys and small queries: the gradient has to be divided by √64
        // before it meets either, or `F16` loses it to overflow or underflow.
        on(
            "scaled_dot_product_attention, large",
            &[&[1, 64], &[4, 64], &[4, 1]],
            |x| {
                let (q, k) = (x[0].div_scalar(128.0)?, x[1].mul_scalar(32.0)?);
                nn::scaled_dot_product_attention(&q, &k, &x[2].mul_scalar(8.0)?, None)
            },
        )
        .composite(1.0, 16.0),
        on("MultiHeadAttention", &[&[1, 3, 4]], |x| {
            let input = nn::AttentionInput::new(x[0].clone(), None);
            attention(&x[0], |l| l.forward(&input, Mode::TRAIN))
        })
        .composite(5.0, 16.0),
        on("attend", &[&[1, 3, 4]], |x| {
            attention(&x[0], |l| l.attend(&x[0], None, Mode::TRAIN))
        })
        .composite(5.0, 16.0),
        on("attend_to", &[&[1, 2, 4], &[1, 3, 4]], |x| {
            attention(&x[0], |l| l.attend_to(&x[0], &x[1], None, Mode::TRAIN))
        })
        .composite(5.0, 16.0),
        on("project_query", &[&[1, 3, 4]], |x| {
            attention(&x[0], |l| l.project_query(&x[0], Mode::TRAIN))
        })
        .composite(1e2, 2.0),
        on("project_keys", &[&[1, 3, 4]], |x| {
            attention(&x[0], |l| l.project_keys(&x[0], Mode::TRAIN))
        })
        .composite(1e2, 2.0),
        on("project_values", &[&[1, 3, 4]], |x| {
            attention(&x[0], |l| l.project_values(&x[0], Mode::TRAIN))
        })
        .composite(1e2, 2.0),
        on("project_keys_values", &[&[1, 3, 4]], |x| {
            attention(&x[0], |l| {
                let (keys, values) = l.project_keys_values(&x[0], Mode::TRAIN)?;
                Tensor::cat(&[&keys, &values], 0)
            })
        })
        .composite(1e2, 2.0),
        on("project_output", &[&[1, 2, 3, 2]], |x| {
            attention(&x[0], |l| l.project_output(&x[0], Mode::TRAIN))
        })
        .composite(1e2, 2.0),
        // ---- models ----
        // The parameters are no inputs of the table, so the logits are what is
        // checked, through the gradient of the input.
        on("DecoderTransformer", &[&[1, 3, 11]], |x| {
            let ids = ids(&x[0], &[3, 1, 7], &[1, 3])?;
            gpt(&x[0], |l| l.forward(&ids, Mode::TRAIN)?.mul(&x[0]))
        })
        .composite(1.0, 16.0),
        on("logits", &[&[1, 3, 11]], |x| {
            let ids = ids(&x[0], &[3, 1, 7], &[1, 3])?;
            gpt(&x[0], |l| l.logits(&ids, Mode::TRAIN)?.mul(&x[0]))
        })
        .composite(1.0, 16.0),
        on("prefill", &[&[1, 1, 11]], |x| {
            let ids = ids(&x[0], &[3, 1, 7], &[1, 3])?;
            gpt(&x[0], |l| {
                let mut cache = l.empty_cache();
                l.prefill(&ids, &mut cache, Mode::TRAIN)?.mul(&x[0])
            })
        })
        .composite(1.0, 16.0),
        on("logits_cached", &[&[1, 1, 11]], |x| {
            let (prompt, next) = (ids(&x[0], &[3, 1], &[1, 2])?, ids(&x[0], &[7], &[1, 1])?);
            gpt(&x[0], |l| {
                let mut cache = l.empty_cache();
                l.prefill(&prompt, &mut cache, Mode::TRAIN)?;
                l.logits_cached(&next, &mut cache, Mode::TRAIN)?.mul(&x[0])
            })
        })
        .composite(1.0, 16.0),
        // ---- recurrence ----
        on("RnnCell", &[&[2, 3]], |x| {
            let build = |rng: &mut Rng| nn::RnnCell::new(3, 2, &CPU, rng);
            layer(&x[0], build, |l| l.step(&x[0], None, Mode::TRAIN))
        })
        .composite(5.0, 8.0),
        on("LstmCell", &[&[2, 3], &[2, 2], &[2, 2]], |x| {
            let build = |rng: &mut Rng| nn::LstmCell::new(3, 2, &CPU, rng);
            layer(&x[0], build, |l| {
                let state = nn::LstmState::new(x[1].clone(), x[2].clone());
                let next = l.step(&x[0], Some(&state), Mode::TRAIN)?;
                Tensor::cat(&[&next.h, &next.c], 1)
            })
        })
        .composite(5.0, 8.0)
        // Inputs of 300 that are off by half a unit move it by up to 498.
        .cancels_on_cuda(
            "a saturated gate's gradient magnifies the rounding of what it is a gate of",
        ),
        on("GruCell", &[&[2, 3], &[2, 2]], |x| {
            let build = |rng: &mut Rng| nn::GruCell::new(3, 2, &CPU, rng);
            layer(&x[0], build, |l| l.step(&x[0], Some(&x[1]), Mode::TRAIN))
        })
        .composite(5.0, 8.0),
        on("Rnn", &[&[2, 3, 2]], |x| {
            let build = |rng: &mut Rng| nn::Rnn::new(2, 2, &CPU, rng);
            let input = nn::RecurrentInput::new(x[0].clone(), None);
            layer(&x[0], build, |l| {
                let (output, state) = l.forward(&input, Mode::TRAIN)?;
                Ok(beside(output, &[&state]))
            })
        })
        .composite(5.0, 8.0),
        on("Lstm", &[&[2, 3, 2]], |x| {
            let build = |rng: &mut Rng| nn::Lstm::new(2, 2, &CPU, rng);
            let input = nn::RecurrentInput::new(x[0].clone(), None).with_lengths([3, 2]);
            layer(&x[0], build, |l| {
                let (output, state) = l.forward(&input, Mode::TRAIN)?;
                Ok(beside(output, &[&state.h, &state.c]))
            })
        })
        .composite(5.0, 8.0),
        on("Gru", &[&[2, 3, 2]], |x| {
            let build = |rng: &mut Rng| nn::Gru::new(2, 2, &CPU, rng);
            let input = nn::RecurrentInput::new(x[0].clone(), None);
            layer(&x[0], build, |l| {
                let (output, state) = l.forward(&input, Mode::TRAIN)?;
                Ok(beside(output, &[&state]))
            })
        })
        .composite(5.0, 8.0),
    ];
    // Same shape, a missing leading axis, a size-1 axis, and a scalar, which
    // the gradients have to be summed back to.
    let binary: [(&'static str, Op); 7] = [
        ("add", |x| x[0].add(&x[1])),
        ("sub", |x| x[0].sub(&x[1])),
        ("mul", |x| x[0].mul(&x[1])),
        ("div", |x| x[0].div(&x[1])),
        ("maximum", |x| x[0].maximum(&x[1])),
        ("minimum", |x| x[0].minimum(&x[1])),
        ("where_cond", |x| {
            is_positive(&x[0])?.where_cond(&x[0], &x[1])
        }),
    ];
    for rhs in [&[2, 3][..], &[3], &[2, 1], &[]] {
        for (name, op) in binary {
            let entry = on(name, &[&[2, 3], rhs], op);
            table.push(match (name, rhs.is_empty()) {
                ("mul" | "div", true) => {
                    entry.cancels("the scalar's gradient sums six terms of either sign")
                }
                _ => entry,
            });
        }
    }
    table.push(on("div, broadcasting left", &[&[3], &[2, 3]], |x| {
        x[0].div(&x[1])
    }));
    table
}

fn batch_norm(x: &[Tensor], mode: Mode) -> Result<Tensor> {
    let mean = Tensor::full([2], 0.25, x[0].dtype(), &x[0].device())?;
    let var = Tensor::full([2], 1.5, x[0].dtype(), &x[0].device())?;
    let out = nn::batch_norm2d_forward(&x[0], &x[1], &x[2], &mean, &var, 1e-5, 0.1, mode)?;
    Ok(out.0)
}

/// Public functions returning tensors that need no entry: no gradient flows
/// through their integer or boolean results, they make a tensor out of nothing
/// traced, or the gradient is the caller's (`with_gradient`).
const NOT_DIFFERENTIABLE: &[&str] = &[
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "argmax",
    "argmax_keepdim",
    "argmin",
    "argmin_keepdim",
    "index_range",
    "index_vec",
    "causal_mask",
    "one_hot",
    // Constructors, and `nn::init`.
    "zeros",
    "ones",
    "full",
    "zeros_like",
    "ones_like",
    "full_like",
    "from_vec",
    "rand",
    "randn",
    "arange",
    "kaiming_uniform",
    "kaiming_normal",
    "xavier_uniform",
    "xavier_normal",
    "trunc_normal",
    "orthogonal",
    // Graph plumbing, and rules the caller writes.
    "traced",
    "detach",
    "with_gradient",
    "with_differentiable_gradient",
    // Token ids.
    "sample",
    "generate_tokens",
    "generate",
    "generate_with_cache",
    // `Param::get`, which hands out the leaf a gradient is for.
    "get",
];

/// What needs an entry whether or not the scans below find it. They cannot see
/// the recurrent layers, whose `Forward` a macro implements for a `$layer`, nor
/// the cells, which have `step` instead. Attention and the model they do find,
/// but by where and how it is written today.
const REQUIRED: &[&str] = &[
    "Rnn",
    "Lstm",
    "Gru",
    "RnnCell",
    "LstmCell",
    "GruCell",
    "scaled_dot_product_attention",
    "MultiHeadAttention",
    "DecoderTransformer",
];

// ---------------------------------------------------------------------------
// Running an entry
// ---------------------------------------------------------------------------

/// The output of an operation followed by the gradient of each input.
type Outcome = Vec<Vec<f64>>;

/// Run `entry` forward and backward, from a cotangent of the size `cotangent`.
fn run(entry: &Entry, inputs: &[Tensor], cotangent: f64) -> Result<Outcome> {
    let leaves = inputs.iter().map(Tensor::traced);
    let leaves = leaves.collect::<Result<Vec<Tensor>>>()?;
    let y = (entry.op)(&leaves)?;
    // The same values in every dtype: those the narrowest can hold.
    let g: Vec<f64> = (0..y.num_elements())
        .map(|i| cotangent * ((1.3 * i as f64 + 0.2).cos() + 0.4))
        .map(|g| narrowed(DType::BF16, g))
        .collect();
    let options = BackwardOptions::new().with_cotangent(from_f64_vec(&g, &y)?);
    let grads = y.backward_with(&options)?;
    let mut outcome = vec![to_f64_vec(&y)?];
    for leaf in &leaves {
        outcome.push(to_f64_vec(&grads.wrt_input(leaf)?)?);
    }
    Ok(outcome)
}

fn cast(tensors: &[Tensor], dtype: DType) -> Vec<Tensor> {
    let cast = tensors.iter().map(|x| x.to_dtype(dtype).unwrap());
    cast.collect()
}

/// The distance between neighboring numbers of `dtype` around `value`.
fn spacing(dtype: DType, value: f64) -> f64 {
    let (digits, min_exponent) = match dtype {
        DType::F16 => (10, -14),
        DType::BF16 => (7, -126),
        DType::F32 => (23, -126),
        _ => (52, -1022),
    };
    let exponent = match value == 0.0 {
        true => min_exponent,
        false => (value.abs().log2().floor() as i32).max(min_exponent),
    };
    2f64.powi(exponent - digits)
}

/// `value` as the nearest number of `dtype`.
fn narrowed(dtype: DType, value: f64) -> f64 {
    match dtype {
        DType::F16 => half::f16::from_f64(value).to_f64(),
        DType::BF16 => half::bf16::from_f64(value).to_f64(),
        DType::F32 => f64::from(value as f32),
        _ => value,
    }
}

/// Compare two outcomes, the second of which counts as right, as numbers of
/// `dtype`: up to `own` units in the last place of each element, or `largest`
/// ones of the largest element of the same output or gradient, or of the whole
/// outcome where that is below `floor` times it.
fn compare(got: &Outcome, want: &Outcome, dtype: DType, own: f64, largest: f64) -> Checked {
    compare_with_floor(got, want, dtype, own, largest, 0.0)
}

/// [`compare`] with a `floor`.
fn compare_with_floor(
    got: &Outcome,
    want: &Outcome,
    dtype: DType,
    own: f64,
    largest: f64,
    floor: f64,
) -> Checked {
    let finite_peak = |values: &[f64]| {
        let finite = values
            .iter()
            .map(|&w| narrowed(dtype, w))
            .filter(|w| w.is_finite());
        finite.fold(0.0f64, |peak, w| peak.max(w.abs()))
    };
    let overall = want
        .iter()
        .map(|part| finite_peak(part))
        .fold(0.0, f64::max);
    // Past the largest number by one step, which is where rounding begins to
    // make infinities. `BF16` and `F32` have the same exponents.
    let limit = 2f64.powi(if dtype == DType::F16 { 16 } else { 128 });
    let bounded = |v: f64| v.clamp(-limit, limit);
    for (part, (got, want)) in got.iter().zip(want).enumerate() {
        let what = match part {
            0 => "output".to_string(),
            input => format!("gradient {}", input - 1),
        };
        let wants: Vec<f64> = want.iter().map(|&w| narrowed(dtype, w)).collect();
        let peak = finite_peak(want);
        let peak = if peak < floor * overall {
            overall
        } else {
            peak
        };
        for (&g, &w) in got.iter().zip(&wants) {
            let same = g == w || (g.is_nan() && w.is_nan());
            let error = (bounded(g) - bounded(w)).abs();
            let bound = (own * spacing(dtype, bounded(w))).max(largest * spacing(dtype, peak));
            // Asked this way round, a NaN is not close.
            let close = error <= bound;
            if !(same || close) {
                return Err(format!("{what}: {got:?}, should be {wants:?}").into());
            }
        }
        assert_eq!(got.len(), wants.len());
    }
    Ok(())
}

/// What a check has to say about an entry: nothing, or how it failed.
type Checked = std::result::Result<(), Box<dyn std::error::Error>>;

/// Run `check` on every entry and report all that fail.
fn check_all(check: impl Fn(&Entry) -> Checked) {
    let failures: Vec<String> = table()
        .iter()
        .filter_map(|entry| {
            let shapes = &entry.inputs;
            let failed = |e| format!("{} {shapes:?}: {e}", entry.name);
            check(entry).err().map(failed)
        })
        .collect();
    let n = failures.len();
    assert!(failures.is_empty(), "{n} failed\n{}", failures.join("\n"));
}

// ---------------------------------------------------------------------------
// The checks
// ---------------------------------------------------------------------------

#[test]
fn gradients_are_the_finite_differences() {
    check_all(|entry| {
        let weighted = |x: &[Tensor]| {
            let y = (entry.op)(x)?;
            let w: Vec<f64> = (0..y.num_elements()).map(|i| 0.3 + i as f64).collect();
            y.mul(&from_f64_vec(&w, &y)?)?.sum_all()
        };
        Ok(check_grad(
            weighted,
            &entry.inputs(1.0, DType::F64),
            1e-5,
            1e-6,
        )?)
    });
}

#[test]
fn second_derivatives_are_the_finite_differences_of_the_gradients() {
    check_all(|entry| {
        // Squared, so that the cotangent the rule gets depends on the inputs
        // too. The gradient of a linear operation is constant by itself.
        let square = |x: &[Tensor]| {
            let y = (entry.op)(x)?;
            y.mul(&y)
        };
        Ok(check_second_grad(
            square,
            &entry.inputs(1.0, DType::F64),
            1e-5,
            1e-5,
        )?)
    });
}

/// The same shapes in layouts that are not dense. A `broadcast` one repeats its
/// first slice, and what lies around a `narrowed` one must not leak into it.
fn strided(inputs: &[Tensor], kind: &str) -> Vec<Tensor> {
    let of = |x: &Tensor| -> Result<Tensor> {
        let rank = x.rank();
        if rank == 0 {
            return Ok(x.clone());
        }
        match kind {
            "permuted" => {
                let reversed: Vec<isize> = (0..rank as isize).rev().collect();
                let stored = x.permute(&reversed)?.contiguous()?;
                stored.permute(&reversed)
            }
            "narrowed" => {
                let around = x.full_like(f64::NAN)?;
                let width = x.dims()[rank - 1];
                Tensor::cat(&[&around, x, &around], -1)?.narrow(-1, width, width)
            }
            _ => x.narrow(0, 0, 1)?.broadcast_to(x.dims()),
        }
    };
    inputs.iter().map(|x| of(x).unwrap()).collect()
}

/// Whether two outcomes are the same bits, signed zeros included; any NaN is the
/// same as any other. Where they are not, how far apart in units in the last
/// place of `dtype` they are at most.
fn same_bits(got: &Outcome, want: &Outcome, dtype: DType) -> Checked {
    let mut worst: Option<(String, f64)> = None;
    for (part, (got, want)) in got.iter().zip(want).enumerate() {
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()) {
                continue;
            }
            let ulps = (g - w).abs() / spacing(dtype, w);
            let what = format!("part {part} element {i}: {g:e} vs {w:e}");
            if worst
                .as_ref()
                .is_none_or(|(_, most)| ulps > *most || ulps.is_nan())
            {
                worst = Some((what, ulps));
            }
        }
    }
    match worst {
        None => Ok(()),
        Some((what, ulps)) => Err(format!("{ulps} ULP at most, {what}").into()),
    }
}

#[test]
fn strided_operands_compute_the_bits_dense_ones_do() {
    check_all(|entry| {
        // Scales with many digits: six inputs at one scale can round alike
        // by chance where two kernels do not.
        let scales = [1.0, 0.713, 1.937, 3.059];
        let cases = scales.iter().flat_map(|&scale| {
            let dtypes = [DType::F64, DType::F32, DType::F16, DType::BF16];
            dtypes.map(|dtype| (scale, dtype))
        });
        for (scale, dtype) in cases {
            for kind in ["permuted", "narrowed", "broadcast"] {
                let inputs = strided(&entry.inputs(scale, dtype), kind);
                let dense = inputs.iter().map(|x| from_f64_vec(&to_f64_vec(x)?, x));
                let dense = dense.collect::<Result<Vec<Tensor>>>()?;
                let (got, want) = (run(entry, &inputs, 1.0)?, run(entry, &dense, 1.0)?);
                same_bits(&got, &want, dtype)
                    .map_err(|e| format!("{dtype}, {kind}, inputs of {scale}: {e}"))?;
            }
        }
        Ok(())
    });
}

/// [`run`], then the gradient of `Σ w·∂y/∂x` for fixed weights `w`, which takes
/// every second derivative of the entry to compute. Those follow the first-order
/// gradients and are numbered on from them.
fn run_twice(entry: &Entry, inputs: &[Tensor]) -> Result<Outcome> {
    let leaves = inputs.iter().map(Tensor::traced);
    let leaves = leaves.collect::<Result<Vec<Tensor>>>()?;
    let y = (entry.op)(&leaves)?;
    let options = BackwardOptions::new().with_create_graph(true);
    let first = y.backward_with(&options.with_cotangent(weights(&y, 0.2)?))?;
    let mut total = Tensor::zeros((), y.dtype(), &y.device())?;
    for leaf in &leaves {
        // Keeps the total traced when the entry is linear.
        total = total.add(&leaf.mul_scalar(0.0)?.sum_all()?)?;
        let gradient = first.wrt_input(leaf)?;
        total = total.add(&gradient.mul(&weights(&gradient, 1.0)?)?.sum_all()?)?;
    }
    let second = total.backward()?;
    let mut outcome = run(entry, inputs, 1.0)?;
    for leaf in &leaves {
        outcome.push(to_f64_vec(&second.wrt_input(leaf)?)?);
    }
    Ok(outcome)
}

/// Weights of the shape of `like` with no symmetry for an error to hide behind,
/// in values every float dtype holds.
fn weights(like: &Tensor, phase: f64) -> Result<Tensor> {
    let values: Vec<f64> = (0..like.num_elements())
        .map(|i| narrowed(DType::BF16, (1.3 * i as f64 + phase).cos() + 0.4))
        .collect();
    from_f64_vec(&values, like)
}

/// How far an `F32` result may be from the `F64` one narrowed, in units in the
/// last place of the largest element of the same output or gradient: rounding
/// that cancels can leave little of a small element. A 1% error stays visible
/// in any element above a thousandth of the largest. A part of which every
/// element is below a millionth of the largest of the outcome is measured
/// against that instead, since it is all cancellation.
const F32_ULPS_OF_THE_LARGEST: f64 = 64.0;

/// The fraction of the largest element of an outcome below which a part of it
/// counts as zero, or for an entry that [cancels](Entry::cancels) all of it.
fn floor(entry: &Entry) -> f64 {
    if entry.cancels.is_some() {
        1.0
    } else {
        2f64.powi(-20)
    }
}

#[test]
fn single_precision_is_the_double_precision_result_narrowed() {
    check_all(|entry| {
        let inputs = entry.inputs(1.0, DType::F64);
        let want = run_twice(entry, &inputs)?;
        let got = run_twice(entry, &cast(&inputs, DType::F32))?;
        compare_with_floor(
            &got,
            &want,
            DType::F32,
            0.0,
            F32_ULPS_OF_THE_LARGEST,
            floor(entry),
        )
    });
}

/// How far a reduced-precision result of `entry` may be off, for [`compare`].
fn reduced_tolerance(entry: &Entry) -> (f64, f64) {
    (1.0, entry.composite.map_or(0.0, |(_, ulps)| ulps))
}

#[test]
fn reduced_precision_is_the_wide_result_narrowed() {
    check_all(|entry| {
        let up_to = entry.composite.map_or(f64::INFINITY, |(up_to, _)| up_to);
        let (own, largest) = reduced_tolerance(entry);
        for dtype in REDUCED {
            for scale in [1e-3, 1.0, 5.0, 300.0, 1e4] {
                if scale > up_to {
                    continue;
                }
                let narrow = entry.inputs(scale, dtype);
                let wide = cast(&narrow, DType::F32);
                for cotangent in [1e-3, 1.0, 64.0, 1e3] {
                    let got = run(entry, &narrow, cotangent)?;
                    let want = run(entry, &wide, cotangent)?;
                    compare(&got, &want, dtype, own, largest).map_err(|e| {
                        format!("{dtype}, inputs of {scale:e}, cotangent {cotangent:e}: {e}")
                    })?;
                }
            }
        }
        Ok(())
    });
}

/// `inputs` with one element of each replaced by `value`.
fn with_special(inputs: &[Tensor], value: f64, at: usize) -> Vec<Tensor> {
    let replaced = inputs.iter().map(|x| {
        let mut values = to_f64_vec(x)?;
        let n = values.len();
        values[at % n] = value;
        from_f64_vec(&values, x)
    });
    replaced.collect::<Result<_>>().unwrap()
}

#[test]
fn zeros_infinities_and_nan_mean_the_same_in_every_dtype() {
    /// Only what kind of number it is.
    fn kinds(outcome: Outcome) -> Outcome {
        let kind = |v: f64| if v.is_finite() { 0.0 } else { v };
        let of = |values: Vec<f64>| values.into_iter().map(kind).collect();
        outcome.into_iter().map(of).collect()
    }
    check_all(|entry| {
        let (own, largest) = reduced_tolerance(entry);
        for value in [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for at in [0, 4] {
                let of = |dtype: DType| with_special(&entry.inputs(1.0, dtype), value, at);
                let run = |inputs: &[Tensor]| run(entry, inputs, 1.0).map_err(|e| e.to_string());
                let failed = |e| format!("{value} at {at}, {e}");
                let double = kinds(run(&of(DType::F64))?);
                let single = kinds(run(&of(DType::F32))?);
                compare(&single, &double, DType::F32, 0.0, 0.0)
                    .map_err(|e| failed(format!("kinds in F32 and F64: {e}")))?;
                for dtype in REDUCED {
                    let narrow = of(dtype);
                    let want = run(&cast(&narrow, DType::F32))?;
                    compare(&run(&narrow)?, &want, dtype, own, largest)
                        .map_err(|e| failed(format!("{dtype}: {e}")))?;
                }
            }
        }
        Ok(())
    });
}

/// `device` against the CPU, on inputs of the given scales, on strided ones, and
/// on ones with an infinity or a NaN in the first operand. A device rounds less exactly than the CPU,
/// and what is left of terms that cancel can be small, so all of it is measured
/// against the largest element. An entry in `unsupported` has to be refused.
#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", any(target_os = "linux", target_os = "windows")),
    feature = "wgpu"
))]
fn matches_the_cpu(device: Device, scales: &[f64], unsupported: &[&str]) {
    let dtypes: Vec<DType> = [DType::F32, DType::F16]
        .into_iter()
        // Not every WGPU adapter has F16.
        .filter(|&dtype| dtype == DType::F32 || Tensor::zeros([1], dtype, &device).is_ok())
        .collect();
    check_all(|entry| {
        for &dtype in &dtypes {
            // A device rounds less exactly than the CPU, which shows most where
            // terms cancel.
            let on_cuda = device.to_string().starts_with("cuda");
            let cancels = entry.cancels.or(entry.cancels_on_cuda.filter(|_| on_cuda));
            let ulps = match (dtype, cancels) {
                (DType::F32, None) => 64.0,
                (DType::F32, Some(_)) => 2048.0,
                _ => 4.0,
            };
            let base = entry.inputs(1.0, dtype);
            let first = |value: f64| {
                let special = with_special(&base[..1], value, 4);
                special.into_iter().chain(base[1..].to_vec()).collect()
            };
            let mut cases: Vec<(String, Vec<Tensor>)> =
                vec![("permuted".into(), strided(&base, "permuted"))];
            // The gradient of `prod` is documented to need a finite product here.
            if !entry.method().starts_with("prod") {
                cases.push(("infinite".into(), first(f64::INFINITY)));
                cases.push(("NaN".into(), first(f64::NAN)));
            }
            for &scale in scales {
                cases.push((format!("of {scale:e}"), entry.inputs(scale, dtype)));
            }
            for (case, inputs) in cases {
                let want = run(entry, &inputs, 1.0)?;
                let there = inputs.iter().map(|x| x.to_device(&device));
                let there = there.collect::<Result<Vec<Tensor>>>().unwrap();
                let got = match run(entry, &there, 1.0) {
                    Err(crate::Error::Unsupported { .. })
                        if unsupported.contains(&entry.method()) =>
                    {
                        continue;
                    }
                    got => got?,
                };
                compare(&got, &want, dtype, 0.0, ulps)
                    .map_err(|e| format!("{dtype}, inputs {case}: {e}"))?;
            }
        }
        Ok(())
    });
}

/// An index out of range is only found while a device runs, and then belongs to
/// everything computed from the result: for every operation, from each operand
/// and each [`ids`] of its function, for its output, what is [`beside`] that, and
/// all gradients. That holds as well for results that nothing has to run for,
/// because they have no elements.
///
/// What this does not see:
///
/// - Masks, class weights and running statistics that a function makes itself.
/// - The input of `DecoderTransformer`, `logits`, `prefill` and `logits_cached`,
///   and that of `Embedding` and `lookup`, which is only combined with what the
///   model returned. Their token ids are spoiled, and through those the cache.
/// - Gradients of a layer's parameters, buffers it updates, and caches.
/// - Operands without elements for operations that take none. How many cases do
///   is counted below.
/// - Any dtype but `F32`, and what is not in the table: comparisons, `argmax`,
///   `one_hot` and the like, `func`, optimizers, the typed tensors, and rules a
///   caller writes. `tests/device_failures.rs` has some of them.
#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", any(target_os = "linux", target_os = "windows")),
    feature = "wgpu"
))]
fn a_failed_operand_fails_the_result(device: Device, unsupported: &[&str]) {
    let without_elements = Cell::new(0);
    let spoiled_ids = Cell::new(0);
    check_all(|entry| {
        if unsupported.contains(&entry.method()) {
            return Ok(());
        }
        let base = entry.inputs(1.0, DType::F32);
        let there = base.iter().map(|x| x.to_device(&device));
        let there: Vec<Tensor> = there.collect::<Result<_>>().unwrap();
        // As they are, and without elements: one operand along each of its axes,
        // or all along their first or last one.
        let mut cases = vec![("whole".to_owned(), there.clone())];
        let empty = |x: &Tensor, axis: isize| match x.rank() {
            0 => Ok(x.clone()),
            _ => x.narrow(axis, 0, 0),
        };
        for axis in [0, -1] {
            let all = there.iter().map(|x| empty(x, axis));
            cases.push((format!("empty axis {axis}"), all.collect::<Result<_>>()?));
        }
        for i in 0..there.len() {
            for axis in 0..there[i].rank() {
                let mut inputs = there.clone();
                inputs[i] = empty(&inputs[i], axis as isize)?;
                cases.push((format!("empty axis {axis} of operand {i}"), inputs));
            }
        }
        for (case, inputs) in cases {
            // Nothing that went wrong before may be reported to this run.
            let _ = device.synchronize();
            match run(entry, &inputs, 1.0) {
                Ok(_) => {}
                // Not every operation takes operands without elements.
                Err(
                    crate::Error::InvalidArg { .. }
                    | crate::Error::ShapeMismatch { .. }
                    | crate::Error::ReshapeMismatch { .. }
                    | crate::Error::IndexOutOfBounds { .. },
                ) if case != "whole" => continue,
                Err(error) => return Err(format!("{case}: {error}").into()),
            }
            if case != "whole" {
                without_elements.set(without_elements.get() + 1);
            }
            for i in 0..inputs.len() {
                let index = 1000 + i as i64;
                let mut inputs = inputs.clone();
                inputs[i] = spoiled(&inputs[i], index)?;
                fails(entry, &inputs, index).map_err(|e| format!("{case}, operand {i}: {e}"))?;
            }
            for call in 0.. {
                let index = 2000 + call as i64;
                SPOILED_IDS.set(Some((call, index)));
                let result = fails(entry, &inputs, index);
                if SPOILED_IDS.take().is_some() {
                    // There were no more, so nothing failed.
                    break;
                }
                result.map_err(|e| format!("{case}, ids {call}: {e}"))?;
                spoiled_ids.set(spoiled_ids.get() + 1);
            }
        }
        Ok(())
    });
    let counts = (without_elements.get(), spoiled_ids.get());
    assert!(counts.0 > 500 && counts.1 > 25, "{counts:?}");
}

/// Require that whatever `entry` makes of `inputs` reports the bad `index`, twice.
#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", any(target_os = "linux", target_os = "windows")),
    feature = "wgpu"
))]
fn fails(entry: &Entry, inputs: &[Tensor], index: i64) -> std::result::Result<(), String> {
    let verify = |what: &str, result: std::result::Result<Tensor, String>| {
        for _ in 0..2 {
            let read = result.as_ref().map_err(Clone::clone);
            match read.and_then(|x| x.realize().map_err(|e| e.to_string())) {
                Err(e) if e.contains(&format!("index {index} ")) => {}
                other => return Err(format!("{what}: {other:?}")),
            }
        }
        Ok(())
    };
    let leaves = inputs.iter().map(Tensor::traced);
    let leaves: Vec<Tensor> = leaves.collect::<Result<_>>().map_err(|e| e.to_string())?;
    BESIDE.set(Some(Vec::new()));
    let y = (entry.op)(&leaves).map_err(|e| e.to_string());
    let beside = BESIDE.take().unwrap_or_default();
    verify("output", y.clone())?;
    let Ok(y) = y else { return Ok(()) };
    for (i, other) in beside.into_iter().enumerate() {
        verify(&format!("result {} beside it", i + 1), Ok(other))?;
    }
    let ones = y.ones_like();
    let options = ones.map(|ones| BackwardOptions::new().with_cotangent(ones));
    match options.and_then(|options| y.backward_with(&options)) {
        Ok(grads) => leaves.iter().enumerate().try_for_each(|(j, leaf)| {
            let gradient = grads.wrt_input(leaf).map_err(|e| e.to_string());
            verify(&format!("gradient of {j}"), gradient)
        }),
        Err(e) => verify("backward", Err(e.to_string())),
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn a_failed_operand_fails_every_operation_on_metal() {
    use crate::backend::metal::tests::{SPOILED, hardware_lane};
    if let Some(_lane) = hardware_lane() {
        let _ = SPOILED.synchronize();
        a_failed_operand_fails_the_result(SPOILED, &[]);
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
fn a_failed_operand_fails_every_operation_on_cuda() {
    use crate::backend::cuda::tests::{SPOILED, hardware_lane};
    if let Some(_lane) = hardware_lane() {
        let _ = SPOILED.synchronize();
        a_failed_operand_fails_the_result(SPOILED, &[]);
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn a_failed_operand_fails_every_operation_on_wgpu() {
    if std::env::var_os("RSTORCH_SKIP_WGPU_TESTS").is_none() {
        a_failed_operand_fails_the_result(Device::Wgpu(0), &["sort", "topk"]);
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_matches_the_cpu() {
    if std::env::var_os("RSTORCH_SKIP_METAL_TESTS").is_none() {
        matches_the_cpu(Device::Metal(0), &[1.0, 300.0], &[]);
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
fn cuda_matches_the_cpu() {
    if let Some(_lane) = crate::backend::cuda::tests::hardware_lane() {
        matches_the_cpu(Device::Cuda(0), &[1.0, 300.0], &[]);
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_matches_the_cpu() {
    if std::env::var_os("RSTORCH_SKIP_WGPU_TESTS").is_none() {
        matches_the_cpu(Device::Wgpu(0), &[1.0, 300.0], &["sort", "topk"]);
    }
}

// ---------------------------------------------------------------------------
// The table is complete
// ---------------------------------------------------------------------------

fn methods() -> BTreeSet<&'static str> {
    let mut methods: BTreeSet<_> = table().iter().map(Entry::method).collect();
    // `where_cond` records under the name the operation has elsewhere.
    methods.insert("where");
    methods
}

#[test]
fn every_recorded_operation_has_an_entry() {
    let recorded = recorded_during(|| {
        for entry in table() {
            let inputs = entry.inputs(1.0, DType::F16);
            run(&entry, &inputs, 1.0).unwrap();
            // The backward pass records only when it creates a graph.
            check_second_grad(entry.op, &entry.inputs(1.0, DType::F32), 1.0, f64::MAX).unwrap();
        }
    });
    let methods = methods();
    let missing: Vec<_> = recorded
        .iter()
        .filter(|op| !methods.contains(*op))
        .collect();
    assert!(missing.is_empty(), "no entry for {missing:?}");
    assert!(recorded.len() > 60, "{recorded:?}");
}

/// The lines of the Rust files right below `dir`, without the test modules.
fn source_lines(dir: &str) -> Vec<String> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
    let mut lines = Vec::new();
    for file in std::fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        let is_tests = path.file_stem().is_some_and(|stem| stem == "tests");
        if path.extension().is_some_and(|extension| extension == "rs") && !is_tests {
            let source = std::fs::read_to_string(path).unwrap();
            let code = source.split("#[cfg(test)]").next().unwrap();
            lines.extend(code.lines().map(str::to_owned));
        }
    }
    lines
}

/// The identifier that `line` starts with after `prefix`.
fn name_after<'a>(line: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(prefix)?;
    let end = rest.find(|c: char| !c.is_alphanumeric() && c != '_');
    Some(&rest[..end.unwrap_or(rest.len())]).filter(|name| !name.is_empty())
}

/// The public functions and methods in the files below `dir` that return a
/// tensor, at any indentation. A layer has methods that hand out a reference to
/// a tensor it holds, an iterator over them, or `None`: with `owned`, a function
/// only counts if what it returns is a tensor, or a `Result` of one or a tuple
/// of them.
fn functions_returning_tensors(dir: &str, owned: bool) -> Vec<String> {
    let lines = source_lines(dir);
    let mut names = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let Some(name) = name_after(trimmed, "pub fn ") else {
            continue;
        };
        // The signature, up to the body.
        let signature: String = lines[i..]
            .iter()
            .take_while(|line| !line.contains('{'))
            .chain(lines[i..].iter().find(|line| line.contains('{')))
            .map(String::as_str)
            .collect();
        // The last arrow: one before it can be that of a closure argument.
        let head = signature.split('{').next().unwrap_or("");
        let head = head.split(" where").next().unwrap_or("");
        let returns = head.rsplit_once("->").map_or("", |(_, returns)| returns);
        let returns = returns.trim();
        let owns = ["Tensor", "Result<Tensor", "Result<(Tensor"];
        let counts = match owned {
            true => owns.iter().any(|start| returns.starts_with(start)),
            false => returns.contains("Tensor"),
        };
        if counts {
            names.push(name.to_owned());
        }
    }
    names
}

/// The types below `dir` that implement `Forward`, at any indentation.
fn layers(dir: &str) -> Vec<String> {
    let lines = source_lines(dir);
    lines
        .iter()
        .map(|line| line.trim_start())
        .filter(|line| line.starts_with("impl") && line.contains(" for "))
        .filter(|line| line.split(" for ").next().unwrap().contains("Forward"))
        .filter_map(|line| name_after(line.split(" for ").nth(1)?, ""))
        // The blanket implementation behind `Sequential`.
        .filter(|name| *name != "T")
        .map(str::to_owned)
        .collect()
}

#[test]
fn every_public_operation_and_layer_has_an_entry() {
    let methods = methods();
    let missing = |names: &[String]| -> Vec<String> {
        let known = |name: &str| methods.contains(name) || NOT_DIFFERENTIABLE.contains(&name);
        names.iter().filter(|name| !known(name)).cloned().collect()
    };
    let ops = functions_returning_tensors("src/tensor/ops", false);
    assert!(ops.len() > 90, "{ops:?}");
    let tensor = functions_returning_tensors("src/tensor", false);
    assert!(tensor.len() > 10, "{tensor:?}");
    let layer_methods_and_functions = [
        functions_returning_tensors("src/nn", true),
        functions_returning_tensors("src/models", true),
    ]
    .concat();
    for name in ["scaled_dot_product_attention", "attend", "lookup", "logits"] {
        assert!(
            layer_methods_and_functions.contains(&name.to_owned()),
            "{name}"
        );
    }
    let layers = [layers("src/nn"), layers("src/models")].concat();
    assert!(layers.len() >= 16, "{layers:?}");
    let required: Vec<String> = REQUIRED.iter().map(|&name| name.to_owned()).collect();
    for names in [ops, tensor, layer_methods_and_functions, layers, required] {
        assert_eq!(missing(&names), Vec::<String>::new());
    }
}
