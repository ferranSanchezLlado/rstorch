//! Synchronized CPU-vs-wgpu-vs-Metal kernel-family benchmarks.
//!
//! Every operation ends in a host read so asynchronous backends are measured
//! through completion rather than only through command submission.

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, SamplingMode};
use half::f16;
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

fn finish(tensor: Tensor) {
    black_box(tensor.to_vec::<f32>().unwrap());
}

fn finish_f16(tensor: Tensor) {
    black_box(tensor.to_vec::<f16>().unwrap());
}

fn bench_device(c: &mut Criterion, device: Device) {
    let mut group = c.benchmark_group(format!("wgpu_ops/{device}"));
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

    // Submission cost rather than kernel cost: tiny tensors, so what is timed is
    // encoding, batching, and the host round trip.
    let small = tensor(&[16], &device);
    group.bench_function("add_and_read/16", |bench| {
        bench.iter(|| finish(black_box(&small).add(black_box(&small)).unwrap()));
    });
    group.bench_function("chain_600/16", |bench| {
        bench.iter(|| {
            let mut x = small.clone();
            for _ in 0..600 {
                x = x.add_scalar(black_box(0.5)).unwrap();
            }
            finish(x);
        });
    });

    let lhs = tensor(&[512, 512], &device);
    let rhs = tensor(&[512, 512], &device);
    group.bench_function("matmul/512x512", |bench| {
        bench.iter(|| finish(black_box(&lhs).matmul(black_box(&rhs)).unwrap()));
    });

    let table = tensor(&[2048, 128], &device).traced().unwrap();
    let ids = Tensor::from_vec(
        (0..128).map(|i| ((i * 37) % 2048) as i64).collect(),
        [128],
        &device,
    )
    .unwrap();
    group.bench_function("embedding_backward/2048x128_128ids", |bench| {
        bench.iter(|| {
            let loss = table
                .index_select(0, black_box(&ids))
                .unwrap()
                .sum_all()
                .unwrap();
            finish(loss.backward().unwrap().wrt_input(&table).unwrap());
        });
    });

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
            finish(loss.backward().unwrap().wrt_input(&logits).unwrap());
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

    // The image doubles along each side: time per pixel should not change.
    for side in [28usize, 56] {
        let image = tensor(&[16, 16, side, side], &device).traced().unwrap();
        group.bench_function(
            format!("conv2d_input_grad/16x16x{side}x{side}_16x3x3"),
            |bench| {
                let weight = tensor(&[16, 16, 3, 3], &device);
                bench.iter(|| {
                    let y = image.conv2d(&weight, (1, 1), (1, 1), (1, 1)).unwrap();
                    let grads = y.sum_all().unwrap().backward().unwrap();
                    finish(grads.wrt_input(&image).unwrap());
                });
            },
        );
        group.bench_function(
            format!("max_pool2d_backward/16x16x{side}x{side}_2x2"),
            |bench| {
                bench.iter(|| {
                    let y = image.max_pool2d((2, 2), (2, 2), (0, 0)).unwrap();
                    let grads = y.sum_all().unwrap().backward().unwrap();
                    finish(grads.wrt_input(&image).unwrap());
                });
            },
        );
    }

    let f16_supported = Tensor::from_vec(vec![f16::ONE], [1], &device).is_ok();
    if f16_supported {
        let a16 = a.to_dtype(DType::F16).unwrap();
        let b16 = b.to_dtype(DType::F16).unwrap();
        group.bench_function("f16/elementwise_add/1m", |bench| {
            bench.iter(|| finish_f16(black_box(&a16).add(black_box(&b16)).unwrap()));
        });
        group.bench_function("f16/reduce_last/1024x1024", |bench| {
            bench.iter(|| finish_f16(black_box(&a16).sum(-1).unwrap()));
        });
        group.bench_function("f16/softmax_last/1024x1024", |bench| {
            bench.iter(|| finish_f16(black_box(&a16).softmax(-1).unwrap()));
        });

        let lhs16 = lhs.to_dtype(DType::F16).unwrap();
        let rhs16 = rhs.to_dtype(DType::F16).unwrap();
        group.bench_function("f16/matmul/512x512", |bench| {
            bench.iter(|| finish_f16(black_box(&lhs16).matmul(black_box(&rhs16)).unwrap()));
        });
    }

    group.finish();
}

fn benchmarks(c: &mut Criterion) {
    bench_device(c, Device::Cpu);
    bench_device(c, Device::Wgpu(0));
    #[cfg(all(feature = "metal", target_os = "macos"))]
    bench_device(c, Device::Metal(0));
}

fn main() {
    let mut criterion = Criterion::default().configure_from_args();
    benchmarks(&mut criterion);
    criterion.final_summary();
}
