//! Allocation behaviour, measured with the counting allocator.
//!
//! The counters are process-wide, so this binary owns the allocator and every
//! test holds [`SERIAL`] while it measures.

use std::sync::{Mutex, MutexGuard, PoisonError};

use rstorch::lazy::{Fusion, set_fusion};
use rstorch::testing::{CountingAllocator, allocation_stats, reset_allocation_stats};
use rstorch::{Device, Tensor};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static SERIAL: Mutex<()> = Mutex::new(());

/// How far the live bytes may move without this test's doing: the harness
/// starts, reports and joins the other tests' threads whenever it gets to.
const HARNESS_NOISE: usize = 64 << 10;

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
