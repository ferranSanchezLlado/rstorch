//! CPU matmul and convolution at the sizes real models use, plus two training
//! steps built from them.
//!
//! `tensor_ops.rs` and `training.rs` mostly time shapes where per-op overhead
//! decides the number. Here the inner kernels do, so this is the target to run
//! before and after touching `src/backend/cpu/{gemm,matmul,conv}.rs`:
//!
//! ```text
//! cargo bench --bench cpu_kernels                          # one thread
//! cargo bench --bench cpu_kernels --features rayon         # the thread pool
//! cargo bench --bench cpu_kernels -- 'kernel_matmul/linear' # one family
//! cargo bench --bench cpu_kernels -- kernel_conv
//! ```
//!
//! Only the CPU is measured. On a busy machine compare the lower bound of the
//! interval criterion prints, or the fastest sample, not the mean.

use std::hint::black_box;
use std::time::Duration;

use criterion::{
    BatchSize, BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group, criterion_main,
};
use rstorch::models::{DecoderTransformer, TransformerConfig};
use rstorch::prelude::*;

#[path = "support/resnet.rs"]
mod support;

use support::{HostData, ResNet, ResNetSpec, Source, train_step};

const CPU: Device = Device::Cpu;

fn uniform(rng: &mut Rng, dims: &[usize]) -> Tensor {
    let len: usize = dims.iter().product();
    let values: Vec<f32> = (0..len).map(|_| rng.uniform(-1.0, 1.0) as f32).collect();
    Tensor::from_vec(values, dims.to_vec(), &CPU).expect("bench tensor")
}

/// `a @ b` with a row-major `b`, and `a @ w.T` as [`Linear`] spells it.
fn bench_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("kernel_matmul");
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));

    let mut rng = Rng::seed(1);
    for (m, k, n) in [
        // An MNIST MLP's first layer.
        (64, 784, 128),
        (512, 512, 512),
        (1024, 1024, 1024),
        // One row: a KV-cached decode step or batch-1 inference.
        (1, 256, 1024),
        // A GPT-2 sized LM head for one token, and for a few of them.
        (1, 768, 50257),
        (4, 768, 50257),
    ] {
        let a = uniform(&mut rng, &[m, k]);
        let id = format!("{m}x{k}x{n}");
        group.throughput(Throughput::Elements((m * k * n) as u64));

        let b = uniform(&mut rng, &[k, n]);
        group.bench_function(BenchmarkId::new("plain", &id), |bench| {
            bench.iter(|| black_box(black_box(&a).matmul(black_box(&b)).unwrap()));
        });
        drop(b);

        let w = uniform(&mut rng, &[n, k]);
        let wt = w.transpose(0, 1).unwrap();
        group.bench_function(BenchmarkId::new("linear", &id), |bench| {
            bench.iter(|| black_box(black_box(&a).matmul(black_box(&wt)).unwrap()));
        });
    }

    // Attention scores: many independent products of moderate size.
    let q = uniform(&mut rng, &[8, 4, 128, 32]);
    let k = uniform(&mut rng, &[8, 4, 128, 32]);
    let kt = k.transpose(-2, -1).unwrap();
    group.throughput(Throughput::Elements(8 * 4 * 128 * 128 * 32));
    group.bench_function("attention/8x4x128x32", |bench| {
        bench.iter(|| black_box(black_box(&q).matmul(black_box(&kt)).unwrap()));
    });
    group.finish();
}

/// 3x3 same-padding convolutions over a batch of 32, at the three stages of a
/// CIFAR-style network.
///
/// A backward row traces only the operand it names. Whatever autograd computes
/// for the other operand is part of the row.
fn bench_conv(c: &mut Criterion) {
    let mut group = c.benchmark_group("kernel_conv3x3");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));

    let mut rng = Rng::seed(2);
    for (channels, side) in [(16, 28), (32, 14), (64, 7)] {
        let x = uniform(&mut rng, &[32, channels, side, side]);
        let w = uniform(&mut rng, &[channels, channels, 3, 3]);
        let id = format!("32x{channels}x{side}x{side}");
        let conv = |x: &Tensor, w: &Tensor| x.conv2d(w, (1, 1), (1, 1), (1, 1)).unwrap();
        group.throughput(Throughput::Elements(
            (32 * channels * channels * side * side * 9) as u64,
        ));

        group.bench_function(BenchmarkId::new("forward", &id), |bench| {
            bench.iter(|| black_box(conv(black_box(&x), black_box(&w))));
        });
        let traced = [
            ("input_grad", x.traced().unwrap(), w.clone()),
            ("weight_grad", x.clone(), w.traced().unwrap()),
        ];
        for (name, x, w) in &traced {
            group.bench_function(BenchmarkId::new(*name, &id), |bench| {
                bench.iter_batched(
                    || conv(x, w).sum_all().unwrap(),
                    |loss| black_box(loss.backward().unwrap()),
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

/// Whole training steps: a 4-layer, 128-wide decoder over 8 sequences of 128
/// tokens, and the residual network of `support/resnet.rs` over MNIST-sized
/// images.
fn bench_train_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("kernel_train_step");
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(3));

    let (batch, seq, vocab) = (8, 128, 256);
    let mut rng = Rng::seed(3);
    let config = TransformerConfig::new(vocab, seq, 128, 4, 4);
    let mut model = DecoderTransformer::new(config, &CPU, &mut rng).unwrap();
    let tokens = |step: usize| -> Vec<i64> {
        (0..batch * seq)
            .map(|i| (i * step % vocab) as i64)
            .collect()
    };
    let ids = Tensor::from_vec(tokens(7), [batch, seq], &CPU).unwrap();
    let targets = Tensor::from_vec(tokens(11), [batch * seq], &CPU).unwrap();
    let mut optimizer = AdamW::new(1e-3, 0.01);
    group.bench_function("transformer/d128_l4_8x128", |bench| {
        bench.iter(|| {
            let grads = model
                .logits(&ids, Mode::TRAIN)
                .unwrap()
                .reshape([batch * seq, vocab])
                .unwrap()
                .cross_entropy(&targets)
                .unwrap()
                .backward()
                .unwrap();
            optimizer.step(&mut model, grads).unwrap();
        });
    });

    // Fixed rather than read from the environment: a row has to mean the same
    // network on every run. `resnet_mnist.rs` is the configurable one.
    let spec = ResNetSpec {
        width: 16,
        blocks_per_stage: 1,
        stages: 3,
        classes: 10,
    };
    let (batches, _) = HostData::load(Source::Synthetic, 32, 0, 7)
        .unwrap()
        .batches(&CPU, 32, 1, 0, 7)
        .unwrap();
    let (inputs, targets) = &batches[0];
    let mut resnet = ResNet::new(spec, 1, &CPU, &mut rng).unwrap();
    let mut sgd = Sgd::new(0.05).momentum(0.9);
    group.bench_function(format!("resnet_{}/32x1x28x28", spec.id()), |bench| {
        bench.iter(|| black_box(train_step(&mut resnet, &mut sgd, inputs, targets).unwrap()));
    });
    group.finish();
}

criterion_group!(benches, bench_matmul, bench_conv, bench_train_step);
criterion_main!(benches);
