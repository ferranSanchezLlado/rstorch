//! Allocation behaviour, measured with the counting allocator.
//!
//! The counters are process-wide, so this binary owns the allocator and every
//! test holds [`SERIAL`] while it measures.

use std::sync::{Mutex, MutexGuard, PoisonError};

use rstorch::lazy::{Fusion, set_fusion};
use rstorch::persist::{HostTensor, Limits, LoadOptions, WeightImporter, save_safetensors};
use rstorch::prelude::*;
use rstorch::testing::{CountingAllocator, allocation_stats, reset_allocation_stats};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static SERIAL: Mutex<()> = Mutex::new(());

/// How far the live bytes may move without this test's doing: the harness
/// starts, reports and joins the other tests' threads whenever it gets to.
const HARNESS_NOISE: usize = 64 << 10;

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The most bytes `run` had live at once, on top of those live before it.
fn peak_of<T>(run: impl FnOnce() -> T) -> usize {
    let before = allocation_stats().live_bytes;
    reset_allocation_stats();
    let result = run();
    let peak = allocation_stats().peak_bytes;
    drop(result);
    peak.saturating_sub(before)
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
/// lost update would leave the live count permanently off. The blocks are small
/// to keep the threads on the counter: they then lose updates by the hundred,
/// far more than [`HARNESS_NOISE`].
#[test]
fn concurrent_reallocations_balance() {
    let _serial = serial();
    let churn = || {
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..10_000 {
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
        after.abs_diff(before) < HARNESS_NOISE,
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
        after.abs_diff(before) < HARNESS_NOISE,
        "live bytes grew from {before} to {after} over 20000 dropped nodes"
    );
}

/// The causal mask of a cached step covers the new positions, not the square of
/// everything cached: a long prompt fed in chunks would pay that every time.
#[test]
fn extending_a_long_cache_allocates_for_the_new_rows_only() {
    let _serial = serial();
    const CONTEXT: usize = 1024;
    let config = TransformerConfig::new(8, CONTEXT, 4, 1, 1).with_feed_forward_dim(4);
    let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut Rng::seed(0)).unwrap();
    let ids = Tensor::zeros([1, CONTEXT], DType::I64, &Device::Cpu).unwrap();
    let mut cache = model.empty_cache();
    let prompt = ids.narrow(1, 0, CONTEXT - 2).unwrap();
    model.prefill(&prompt, &mut cache, Mode::EVAL).unwrap();

    let next = ids.narrow(1, 0, 2).unwrap();
    let peak = peak_of(|| model.prefill(&next, &mut cache, Mode::EVAL).unwrap());
    assert_eq!(cache.len(), CONTEXT);
    assert!(peak < CONTEXT * CONTEXT / 2, "{peak} bytes for two tokens");
}

/// Casting a weight while importing it needs the source and the result, and
/// loading the result into the model a second copy of it. Nothing more, or a
/// large embedding does not fit.
#[test]
fn an_imported_cast_holds_one_copy_of_each_side() {
    #[derive(Module)]
    struct One {
        weight: Param,
    }

    let _serial = serial();
    const ELEMENTS: usize = 1 << 20;
    let zeros = |dtype| Tensor::zeros([ELEMENTS], dtype, &Device::Cpu).unwrap();
    let name = format!("rstorch-import-peak-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(name);
    for (from, to) in [
        (DType::BF16, DType::F32),
        (DType::F32, DType::F16),
        (DType::F64, DType::F32),
    ] {
        let host = HostTensor::from_tensor(&zeros(from)).unwrap();
        let tensors = [("weight".to_string(), host)].into();
        save_safetensors(&path, &tensors, &Limits::default()).unwrap();
        drop(tensors);
        let mut model = One {
            weight: Param::new(zeros(to)),
        };
        let importer = WeightImporter::new(&path).cast_floats();
        let peak = peak_of(|| {
            importer
                .load_into(&mut model, &LoadOptions::strict())
                .unwrap()
        });

        let [source, result] = [from, to].map(|dtype| ELEMENTS * dtype.size_in_bytes());
        let needed = (source + result).max(2 * result);
        assert!(
            peak < needed + HARNESS_NOISE,
            "{from} to {to}: {peak} bytes at peak, {needed} needed"
        );
    }
    std::fs::remove_file(path).unwrap();
}
