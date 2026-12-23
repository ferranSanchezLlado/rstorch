//! Allocation behaviour, measured with the counting allocator.
//!
//! The counters are process-wide, so this binary owns the allocator and every
//! test holds [`SERIAL`] while it measures.

use std::sync::{Mutex, MutexGuard, PoisonError};

use rstorch::lazy::{Fusion, set_fusion};
use rstorch::models::{DecoderTransformer, TransformerConfig};
use rstorch::prelude::*;
use rstorch::testing::{CountingAllocator, allocation_stats, reset_allocation_stats};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn eager_and_fused_chains_both_report_allocations() {
    let _serial = serial();
    let x = Tensor::from_vec(vec![1.0f32; 1024], [1024], &Device::Cpu).unwrap();
    for fusion in [Fusion::Off, Fusion::On] {
        let _guard = set_fusion(fusion);
        reset_allocation_stats();
        let value = x
            .add_scalar(1.0)
            .and_then(|v| v.mul_scalar(2.0))
            .and_then(|v| v.neg())
            .and_then(|v| v.sub_scalar(0.5))
            .unwrap();
        assert_eq!(value.to_vec::<f32>().unwrap()[0], -4.5);
        let stats = allocation_stats();
        eprintln!("{fusion:?}: {stats:?}");
        assert!(stats.allocations > 0);
    }
}

/// Growing and shrinking blocks on several threads at once must balance: a
/// lost update would leave the live count permanently off.
#[test]
fn concurrent_reallocations_balance() {
    let _serial = serial();
    let churn = || {
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..2_000 {
                        let mut block = vec![0u8; 1_000];
                        block.reserve_exact(3_000);
                        block.shrink_to_fit();
                    }
                });
            }
        });
    };
    churn();
    let before = allocation_stats().live_bytes;
    churn();
    let after = allocation_stats().live_bytes;
    assert!(
        after.abs_diff(before) < 8_192,
        "live bytes drifted from {before} to {after}"
    );
}

/// Dropping a deferred chain must release every node, including the ones the
/// iterative teardown dismantles by hand.
#[test]
fn dropped_lazy_chains_leave_no_live_bytes() {
    let _serial = serial();
    let _guard = set_fusion(Fusion::On);
    let x = Tensor::from_vec(vec![1.0f32; 8], [8], &Device::Cpu).unwrap();
    let build_and_drop = || {
        let mut chain = x.clone();
        for _ in 0..2_000 {
            chain = chain.add_scalar(1.0).unwrap();
        }
    };
    build_and_drop();
    let before = allocation_stats().live_bytes;
    for _ in 0..10 {
        build_and_drop();
    }
    let after = allocation_stats().live_bytes;
    assert!(
        after.abs_diff(before) < 8_192,
        "live bytes grew from {before} to {after} over 20000 dropped nodes"
    );
}

// ---------------------------------------------------------------------------
// Ceilings: what an op may allocate, and what a training step may hold
// ---------------------------------------------------------------------------

/// The fewest allocations and the lowest peak (in bytes above what was live
/// before) of a few runs of `run`, whose result is dropped after measuring.
///
/// The test harness allocates on the same counters from its own threads, which
/// can only add to a run, so the least one is the run itself.
fn least<T>(mut run: impl FnMut() -> T) -> (usize, usize) {
    // Tables built on first use are not a cost of the op.
    drop(run());
    let mut least = (usize::MAX, usize::MAX);
    for _ in 0..5 {
        let before = reset_allocation_stats().live_bytes;
        let result = run();
        let stats = allocation_stats();
        drop(result);
        least.0 = least.0.min(stats.allocations);
        least.1 = least.1.min(stats.peak_bytes.saturating_sub(before));
    }
    least
}

fn assert_at_most(what: &str, got: usize, ceiling: usize) {
    eprintln!("{what}: {got} (ceiling {ceiling})");
    assert!(got > 0, "{what}: the counting allocator is not installed");
    assert!(
        got <= ceiling,
        "{what}: {got} is over the ceiling {ceiling}"
    );
}

fn random(dims: &[usize], rng: &mut Rng) -> Tensor {
    Tensor::randn(dims.to_vec(), DType::F32, &Device::Cpu, rng).unwrap()
}

#[test]
fn ops_stay_under_their_allocation_ceilings() {
    let _serial = serial();
    let _guard = set_fusion(Fusion::Off);
    let mut rng = Rng::seed(0);

    let x = random(&[32, 64], &mut rng);
    let traced = x.traced().unwrap();
    let (plain, _) = least(|| x.mul(&x).unwrap());
    assert_at_most("untraced mul", plain, 10);
    let (recorded, _) = least(|| traced.mul(&x).unwrap());
    assert_at_most("traced mul", recorded, 22);

    let mut linear = Linear::new(64, 48, &Device::Cpu, &mut rng).unwrap();
    let (eval, _) = least(|| linear.forward(&x, Mode::EVAL).unwrap());
    assert_at_most("Linear eval", eval, 21);
    let (train, _) = least(|| linear.forward(&x, Mode::TRAIN).unwrap());
    assert_at_most("Linear train", train, 48);

    // One more layer costs exactly one more block.
    let ids = Tensor::from_vec((0..32i64).collect(), [2, 16], &Device::Cpu).unwrap();
    for (name, mode, ceiling) in [
        ("transformer block eval", Mode::EVAL, 285),
        ("transformer block train", Mode::TRAIN, 630),
    ] {
        let mut allocations = |layers| {
            let config = TransformerConfig::new(32, 16, 32, 4, layers);
            let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut rng).unwrap();
            least(|| model.logits(&ids, mode).unwrap()).0
        };
        let block = allocations(2) - allocations(1);
        assert_at_most(name, block, ceiling);
    }
}

/// The peak of one steady-state training step of `model`: the first step also
/// creates the optimizer's state, and [`least`] does not measure it.
fn step_peak<M: Module>(
    model: &mut M,
    mut loss: impl FnMut(&mut M) -> Tensor,
    mut update: impl FnMut(&mut M, Grads),
) -> usize {
    least(|| {
        let grads = loss(model).into_backward().unwrap();
        update(model, grads);
    })
    .1
}

#[test]
fn training_steps_stay_under_their_peak_byte_ceilings() {
    let _serial = serial();
    let _guard = set_fusion(Fusion::Off);
    let mut rng = Rng::seed(0);
    let classes = |n: i64| {
        let targets: Vec<i64> = (0..n).map(|i| i % 10).collect();
        Tensor::from_vec(targets, [n as usize], &Device::Cpu).unwrap()
    };
    const KIB: usize = 1024;

    let mut mlp = Sequential::new()
        .push(Linear::new(784, 128, &Device::Cpu, &mut rng).unwrap())
        .push(Relu)
        .push(Linear::new(128, 10, &Device::Cpu, &mut rng).unwrap());
    let (x, y) = (random(&[64, 784], &mut rng), classes(64));
    let mut adam = Adam::new(1e-3);
    let peak = step_peak(
        &mut mlp,
        |m| {
            m.forward(&x, Mode::TRAIN)
                .unwrap()
                .cross_entropy(&y)
                .unwrap()
        },
        |m, grads| adam.step(m, grads).unwrap(),
    );
    assert_at_most("MLP step peak, KiB", peak / KIB, 1750);

    let conv = |from, to, rng: &mut Rng| {
        Conv2d::new(from, to, (3, 3), &Device::Cpu, rng)
            .unwrap()
            .with_padding((1, 1))
    };
    let norm = |channels| BatchNorm2d::new(channels, &Device::Cpu).unwrap();
    let mut cnn = Sequential::new()
        .push(conv(1, 8, &mut rng))
        .push(norm(8))
        .push(Relu)
        .push(conv(8, 8, &mut rng))
        .push(norm(8))
        .push(Relu)
        .push(conv(8, 8, &mut rng))
        .push(norm(8))
        .push(Relu)
        .push(Flatten::new())
        .push(Linear::new(8 * 14 * 14, 10, &Device::Cpu, &mut rng).unwrap());
    let (x, y) = (random(&[8, 1, 14, 14], &mut rng), classes(8));
    let mut sgd = Sgd::new(1e-2).momentum(0.9);
    let peak = step_peak(
        &mut cnn,
        |m| {
            m.forward(&x, Mode::TRAIN)
                .unwrap()
                .cross_entropy(&y)
                .unwrap()
        },
        |m, grads| sgd.step(m, grads).unwrap(),
    );
    assert_at_most("conv step peak, KiB", peak / KIB, 1050);

    let config = TransformerConfig::new(64, 32, 64, 4, 2);
    let mut decoder = DecoderTransformer::new(config, &Device::Cpu, &mut rng).unwrap();
    let ids: Vec<i64> = (0..4 * 32).map(|i| i * 7 % 64).collect();
    let ids = Tensor::from_vec(ids, [4, 32], &Device::Cpu).unwrap();
    let y = classes(4 * 32);
    let mut adamw = AdamW::new(1e-3, 0.01);
    let peak = step_peak(
        &mut decoder,
        |m| {
            let logits = m.logits(&ids, Mode::TRAIN).unwrap();
            logits
                .reshape([4 * 32, 64])
                .unwrap()
                .cross_entropy(&y)
                .unwrap()
        },
        |m, grads| adamw.step(m, grads).unwrap(),
    );
    assert_at_most("transformer step peak, KiB", peak / KIB, 2550);
}
