//! On the CPU a view computes exactly what a dense copy of it does.
//!
//! A checkpoint stores every tensor densely, so a model that holds a transposed
//! or narrowed tensor gets a dense one back. The promise of
//! `persist::TrainState` that a resumed run continues bit for bit rests on this.
//!
//! The exception is an F32 or F64 `matmul` with at most five rows or columns,
//! such as a matrix times a vector, which picks its kernel by memory layout.
//! These shapes are left out below. So are ops that only move elements or compute
//! each one by itself with the same kernel as one that is here.
//!
//! With the `accelerate` feature every product goes to Apple's BLAS, which makes
//! no such promise, so there is nothing to test.
#![cfg(not(all(feature = "accelerate", target_os = "macos")))]

use rstorch::persist::HostTensor;
use rstorch::prelude::*;

const CPU: Device = Device::Cpu;

/// The bits of `x`, whatever its dtype. Widening to `f64` loses nothing.
fn bits(x: &Tensor) -> Vec<u64> {
    let wide = x.to_dtype(DType::F64).unwrap().to_vec::<f64>().unwrap();
    wide.into_iter().map(f64::to_bits).collect()
}

/// `x` after a trip through a checkpoint.
fn dense(x: &Tensor) -> Result<Tensor> {
    HostTensor::from_tensor(x)?.to_tensor(&CPU)
}

fn in_dtype_of<M: Module>(mut layer: M, x: &Tensor) -> Result<M> {
    layer.to_dtype(x.dtype())?;
    Ok(layer)
}

type Op = Box<dyn Fn(&Tensor) -> Result<Tensor>>;

/// One of each kind of kernel, on a `[6, 8]` matrix whose values are all positive.
fn ops() -> Vec<(String, Op)> {
    let mut ops: Vec<(String, Op)> = Vec::new();
    let mut op = |name: &str, f: fn(&Tensor) -> Result<Tensor>| {
        ops.push((name.to_owned(), Box::new(f)));
    };
    op("gelu", Tensor::gelu);
    op("gelu_tanh", Tensor::gelu_tanh);
    op("exp", Tensor::exp);
    op("ln", Tensor::ln);
    op("sqrt", Tensor::sqrt);
    op("tanh", Tensor::tanh);
    op("sigmoid", Tensor::sigmoid);
    op("silu", Tensor::silu);
    op("softplus", Tensor::softplus);
    op("erf", Tensor::erf);
    op("recip", Tensor::recip);
    op("pow", |x| x.pow(2.7));
    op("square", |x| x.mul(x));
    op("div by a row", |x| x.div(&x.narrow(0, 1, 1)?));
    op("sum_all", Tensor::sum_all);
    op("mean_all", Tensor::mean_all);
    op("prod_all", Tensor::prod_all);
    op("var_all", Tensor::var_all);
    op("norm_all", |x| x.norm_all(2.0));
    op("gram, rows", |x| x.matmul(&x.transpose(0, 1)?));
    op("gram, columns", |x| x.transpose(0, 1)?.matmul(x));
    op("batched matmul", |x| {
        let x = x.unsqueeze(0)?.broadcast_to([2, 6, 8])?;
        x.matmul(&x.transpose(1, 2)?)
    });
    op("cross_entropy", |x| {
        x.cross_entropy(&Tensor::from_vec(vec![0i64, 7, 3, 1, 1, 5], [6], &CPU)?)
    });
    // `unsqueeze` keeps the strides, where `reshape` may copy.
    op("conv2d", |x| {
        let image = x.unsqueeze(0)?.unsqueeze(0)?;
        let kernel = image.narrow(2, 0, 3)?.narrow(3, 0, 3)?;
        image.conv2d(&kernel, (1, 1), (1, 1), (1, 1))
    });
    op("avg_pool2d", |x| {
        x.unsqueeze(0)?
            .unsqueeze(0)?
            .avg_pool2d((2, 2), (2, 2), (0, 0))
    });
    op("max_pool2d", |x| {
        x.unsqueeze(0)?
            .unsqueeze(0)?
            .max_pool2d((3, 3), (2, 2), (1, 1))
    });
    op("mse_loss", |x| x.mse_loss(&x.flip(1)?));
    op("cross_entropy_ignore_index", |x| {
        let targets = Tensor::from_vec(vec![0i64, -1, 3, -1, 1, 5], [6], &CPU)?;
        x.cross_entropy_ignore_index(&targets, -1)
    });
    op("where", |x| x.gt(&x.mean_all()?)?.where_cond(x, &x.mul(x)?));
    op("masked_fill", |x| {
        x.masked_fill(&x.lt(&x.mean_all()?)?, 0.5)
    });
    op("clamp", |x| x.clamp(0.3, 0.8));
    op("leaky_relu", |x| x.sub_scalar(0.5)?.leaky_relu(0.1));
    op("elu", |x| x.sub_scalar(0.5)?.elu(1.1));
    op("tril", |x| x.tril(1));
    op("index_select", |x| {
        x.index_select(0, &Tensor::index_vec(&[4, 0, 0, 5], &CPU)?)
    });
    op("gather", |x| x.gather(1, &x.argmax_keepdim(1)?));
    op("sort", |x| Ok(x.sort(1, true)?.0));
    op("topk", |x| Ok(x.topk(3, 0, false)?.0));
    op("cat", |x| Tensor::cat(&[x, &x.flip(0)?], 1));
    op("layer_norm", |x| {
        in_dtype_of(LayerNorm::new([8], &CPU)?, x)?.forward(x, Mode::TRAIN)
    });
    op("rms_norm", |x| {
        in_dtype_of(RMSNorm::new([8], &CPU)?, x)?.forward(x, Mode::TRAIN)
    });
    op("batch_norm2d", |x| {
        let images = x.unsqueeze(0)?.unsqueeze(0)?;
        in_dtype_of(BatchNorm2d::new(1, &CPU)?, x)?.forward(&images, Mode::TRAIN)
    });
    op("linear", |x| {
        in_dtype_of(Linear::new(8, 7, &CPU, &mut Rng::seed(1))?, x)?.forward(x, Mode::TRAIN)
    });
    op("attention", |x| {
        let attention = MultiHeadAttention::new(8, 1, &CPU, &mut Rng::seed(1))?;
        let input = AttentionInput::new(x.unsqueeze(0)?, None);
        in_dtype_of(attention, x)?.forward(&input, Mode::TRAIN)
    });
    // The view is both a step of six sequences and the state carried into it.
    op("lstm", |x| {
        let lstm = Lstm::new(8, 8, &CPU, &mut Rng::seed(1))?;
        let state = LstmState::new(x.unsqueeze(0)?, x.unsqueeze(0)?);
        let input = RecurrentInput::new(x.unsqueeze(1)?, Some(state));
        let (output, state) = in_dtype_of(lstm, x)?.forward(&input, Mode::TRAIN)?;
        output.reshape([6, 8])?.add(&state.c.reshape([6, 8])?)
    });
    op("gru", |x| {
        let gru = Gru::new(8, 8, &CPU, &mut Rng::seed(1))?;
        let input = RecurrentInput::new(x.unsqueeze(1)?, Some(x.unsqueeze(0)?));
        Ok(in_dtype_of(gru, x)?.forward(&input, Mode::TRAIN)?.0)
    });
    for axis in [0, 1] {
        for (name, f) in [
            (
                "softmax",
                Tensor::softmax as fn(&Tensor, isize) -> Result<Tensor>,
            ),
            ("log_softmax", Tensor::log_softmax),
            ("sum", Tensor::sum),
            ("mean", Tensor::mean),
            ("prod", Tensor::prod),
            ("cumsum", Tensor::cumsum),
            ("var", Tensor::var),
            ("norm", |x, axis| x.norm(axis, 2.0)),
            ("std", Tensor::std),
            ("max", Tensor::max),
            ("min", Tensor::min),
            ("sum_keepdim", Tensor::sum_keepdim),
            ("mean_keepdim", Tensor::mean_keepdim),
        ] {
            ops.push((format!("{name}({axis})"), Box::new(move |x| f(x, axis))));
        }
    }
    ops
}

/// Values and gradients of every op above for a view and its copy.
#[test]
fn views_compute_what_their_dense_copies_do() -> Result<()> {
    let mut differ = Vec::new();
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let mut rng = Rng::seed(3);
        let mut random = |dims: &[usize]| -> Result<Tensor> {
            Tensor::rand(dims, DType::F32, &CPU, &mut rng)?
                .add_scalar(0.1)?
                .to_dtype(dtype)
        };
        let views = [
            ("transposed", random(&[8, 6])?.transpose(0, 1)?),
            (
                "narrowed",
                random(&[9, 11])?.narrow(0, 2, 6)?.narrow(1, 1, 8)?,
            ),
            ("broadcast", random(&[6, 1])?.broadcast_to([6, 8])?),
        ];
        for (view_name, view) in views {
            for (name, op) in ops() {
                let run = |x: &Tensor| -> Result<(Vec<u64>, Vec<u64>)> {
                    let x = x.traced()?;
                    let y = op(&x)?;
                    // A weight, or the gradient of a normalized value is zero.
                    let weight = Tensor::rand(y.dims(), DType::F32, &CPU, &mut Rng::seed(9))?;
                    let loss = y.mul(&weight.to_dtype(y.dtype())?)?.sum_all()?;
                    Ok((bits(&y), bits(&loss.backward()?.wrt_input(&x)?)))
                };
                let (of_view, of_copy) = (run(&view)?, run(&dense(&view)?)?);
                if of_view.0 != of_copy.0 {
                    differ.push(format!("{name} of a {view_name} {dtype}"));
                } else if of_view.1 != of_copy.1 {
                    differ.push(format!("gradient of {name} of a {view_name} {dtype}"));
                }
            }
        }
    }
    assert!(differ.is_empty(), "{differ:#?}");
    Ok(())
}
