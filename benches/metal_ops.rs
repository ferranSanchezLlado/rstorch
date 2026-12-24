//! Synchronized CPU-vs-Metal kernel-family benchmarks.
//!
//! Every measured operation is followed by a `Tensor::realize`, so what is
//! timed is *completed* work: Metal's asynchronous encoder is never compared
//! against already-finished CPU work. See `finish`.

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
mod macos {
    use std::hint::black_box;
    use std::time::Duration;

    use criterion::{Criterion, SamplingMode, Throughput};
    use rstorch::models::{DecoderTransformer, TransformerConfig};
    use rstorch::prelude::*;

    fn values(len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 17 + 11) % 257) as f32 - 128.0) * scale)
            .collect()
    }

    fn tensor(dims: &[usize], device: &Device) -> Tensor {
        Tensor::from_vec(
            values(dims.iter().product(), 1.0 / 128.0),
            dims.to_vec(),
            device,
        )
        .unwrap()
    }

    /// Force the measured work to completion.
    ///
    /// This used to be `to_vec::<f32>()`, which drained the queue only as a
    /// side effect of copying the whole result to the host.
    /// `Tensor::realize` drains it on purpose, so **every row in
    /// `bench_device` changed meaning**: the device-to-host transfer of the
    /// result is no longer inside the measurement — 4 MB per iteration for the
    /// 1024×1024 rows, 8 MB for `gather_backward` — on either device. Metal
    /// rows still include commit and wait; CPU rows lose a copy they were never
    /// meant to be paying for. What is left on both sides is the kernel.
    ///
    /// Deferred bounds verdicts are still collected by the flush, so the
    /// `embedding_backward` and `gather_backward` rows continue to pay for the
    /// validation read that a host boundary would have charged them.
    fn finish(tensor: Tensor) {
        black_box(&tensor).realize().unwrap();
    }

    fn bench_device(c: &mut Criterion, device: Device) {
        let mut group = c.benchmark_group(format!("metal_ops/{device}"));
        group.sampling_mode(SamplingMode::Flat);
        group.sample_size(10);
        group.warm_up_time(Duration::from_secs(1));
        group.measurement_time(Duration::from_secs(3));

        let a = tensor(&[1024, 1024], &device);
        let b = tensor(&[1024, 1024], &device);
        group.bench_function("elementwise_add/1m", |bench| {
            bench.iter(|| finish(black_box(&a).add(black_box(&b)).unwrap()));
        });
        group.bench_function("transpose_copy/1024x1024", |bench| {
            bench.iter(|| finish(black_box(&a).transpose(0, 1).unwrap().contiguous().unwrap()));
        });
        group.bench_function("reduce_last/1024x1024", |bench| {
            bench.iter(|| finish(black_box(&a).sum(-1).unwrap()));
        });
        group.bench_function("reduce_all/1024x1024", |bench| {
            bench.iter(|| finish(black_box(&a).sum_all().unwrap()));
        });
        group.bench_function("softmax_last/1024x1024", |bench| {
            bench.iter(|| finish(black_box(&a).softmax(-1).unwrap()));
        });

        let mut norm = LayerNorm::new([1024], &device).unwrap();
        group.bench_function("layer_norm/1024x1024", |bench| {
            bench.iter(|| finish(norm.forward(black_box(&a), Mode::EVAL).unwrap()));
        });

        // A small vocabulary repeats every index many times; a large one barely
        // touches its table. The two stress opposite ends of `index_add`.
        for (rows, width, picks, dtype) in [
            (2048usize, 128usize, 128usize, DType::F32),
            (65, 32, 1024, DType::F32),
            (1024, 64, 256, DType::F16),
        ] {
            let table = tensor(&[rows, width], &device)
                .to_dtype(dtype)
                .unwrap()
                .traced()
                .unwrap();
            let ids = Tensor::from_vec(
                (0..picks).map(|i| ((i * 37) % rows) as i64).collect(),
                [picks],
                &device,
            )
            .unwrap();
            let name = format!("embedding_backward/{rows}x{width}_{picks}ids_{dtype}");
            group.bench_function(name, |bench| {
                bench.iter(|| {
                    let loss = table
                        .index_select(0, black_box(&ids))
                        .unwrap()
                        .sum_all()
                        .unwrap();
                    let grads = loss.backward().unwrap();
                    finish(grads.wrt_input(&table).unwrap());
                });
            });
        }

        let logits = tensor(&[4096, 512], &device).traced().unwrap();
        let classes = Tensor::from_vec(
            (0..4096).map(|row| (row % 512) as i64).collect(),
            [4096, 1],
            &device,
        )
        .unwrap();
        group.bench_function("gather_backward/4096x512", |bench| {
            bench.iter(|| {
                let loss = logits
                    .gather(1, black_box(&classes))
                    .unwrap()
                    .sum_all()
                    .unwrap();
                let grads = loss.backward().unwrap();
                finish(grads.wrt_input(&logits).unwrap());
            });
        });

        let image = tensor(&[4, 16, 28, 28], &device);
        let weight = tensor(&[32, 16, 3, 3], &device);
        group.bench_function("conv2d/4x16x28x28_32x3x3", |bench| {
            bench.iter(|| {
                finish(
                    black_box(&image)
                        .conv2d(black_box(&weight), (1, 1), (1, 1), (1, 1))
                        .unwrap(),
                );
            });
        });

        for (batch, channels, side, filters) in
            [(32usize, 1usize, 28usize, 16usize), (8, 64, 32, 64)]
        {
            let image = tensor(&[batch, channels, side, side], &device)
                .traced()
                .unwrap();
            let weight = tensor(&[filters, channels, 3, 3], &device)
                .traced()
                .unwrap();
            let name = format!("conv2d_backward/{batch}x{channels}x{side}x{side}_{filters}x3x3");
            group.bench_function(name, |bench| {
                bench.iter(|| {
                    let y = image.conv2d(&weight, (1, 1), (1, 1), (1, 1)).unwrap();
                    let grads = y.sum_all().unwrap().backward().unwrap();
                    finish(grads.wrt_input(&image).unwrap());
                    finish(grads.wrt_input(&weight).unwrap());
                });
            });
        }

        let rows = tensor(&[256, 1024], &device);
        group.bench_function("sort/256x1024", |bench| {
            bench.iter(|| finish(black_box(&rows).sort(-1, false).unwrap().0));
        });

        for (width, layers, context) in [(32usize, 1usize, 64usize), (128, 4, 128)] {
            const BATCH: usize = 16;
            const VOCAB: usize = 65;
            let config = TransformerConfig::new(VOCAB, context, width, 4, layers)
                .with_feed_forward_dim(4 * width);
            let mut model = DecoderTransformer::new(config, &device, &mut Rng::seed(1)).unwrap();
            let mut optimizer = AdamW::new(1e-3, 0.1);
            let tokens = |shift: usize| -> Vec<i64> {
                (0..BATCH * context)
                    .map(|i| ((i * 7 + shift) % VOCAB) as i64)
                    .collect()
            };
            let ids = Tensor::from_vec(tokens(0), [BATCH, context], &device).unwrap();
            let targets = Tensor::from_vec(tokens(7), [BATCH * context], &device).unwrap();
            group.bench_function(format!("lm_adamw_step/d{width}_l{layers}"), |bench| {
                bench.iter(|| {
                    let loss = model
                        .logits(&ids, Mode::TRAIN)
                        .unwrap()
                        .reshape([BATCH * context, VOCAB])
                        .unwrap()
                        .cross_entropy(&targets)
                        .unwrap();
                    optimizer
                        .step(&mut model, loss.backward().unwrap())
                        .unwrap();
                    device.synchronize().unwrap();
                });
            });
        }

        // Throughput is in flops, two per multiply-add: read `elem/s` as FLOPS.
        // These rows come last because a group's throughput cannot be unset.
        for size in [128usize, 512, 1024] {
            let lhs = tensor(&[size, size], &device);
            let rhs = tensor(&[size, size], &device);
            // The transposed weight every `Linear` multiplies by.
            let weight = rhs.transpose(0, 1).unwrap();
            group.throughput(Throughput::Elements(2 * (size as u64).pow(3)));
            group.bench_function(format!("matmul/{size}x{size}"), |bench| {
                bench.iter(|| finish(black_box(&lhs).matmul(black_box(&rhs)).unwrap()));
            });
            group.bench_function(format!("matmul_transposed/{size}x{size}"), |bench| {
                bench.iter(|| finish(black_box(&lhs).matmul(black_box(&weight)).unwrap()));
            });
        }

        group.finish();
    }

    fn benchmarks(c: &mut Criterion) {
        bench_device(c, Device::Cpu);
        if std::env::var_os("RSTORCH_SKIP_METAL_TESTS").is_some() {
            eprintln!("skipping Metal benchmark: RSTORCH_SKIP_METAL_TESTS is set");
            return;
        }
        match Tensor::zeros([1], DType::F32, &Device::Metal(0)) {
            Ok(_) => bench_device(c, Device::Metal(0)),
            Err(error) => eprintln!("skipping Metal benchmark: {error}"),
        }
    }

    pub fn run() {
        let mut criterion = Criterion::default().configure_from_args();
        benchmarks(&mut criterion);
        criterion.final_summary();
    }
}

#[cfg(target_os = "macos")]
fn main() {
    macos::run();
}
