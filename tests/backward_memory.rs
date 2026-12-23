//! What a backward pass leaves allocated, measured with the counting allocator
//! of the `testing` feature.
//!
//! The counters are process-wide, so this file holds a single test.

use rstorch::prelude::*;
use rstorch::testing::{CountingAllocator, allocation_stats, reset_allocation_stats};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const LAYERS: usize = 16;
const ELEMENTS: usize = 64 * 1024;
const LAYER_BYTES: usize = ELEMENTS * size_of::<f32>();

/// `h ← h · pᵢ` over [`LAYERS`] parameters: every layer saves one activation
/// and yields one gradient, all of [`LAYER_BYTES`].
fn loss(params: &[Param]) -> Result<Tensor> {
    let mut h = Tensor::ones([ELEMENTS], DType::F32, &Device::Cpu)?;
    for p in params {
        h = h.mul(&p.get(Mode::TRAIN))?;
    }
    h.sum_all()
}

/// `(live after, peak during)` one backward pass, in layers above what was
/// live before the forward pass.
fn measure(params: &[Param], run: impl FnOnce(Tensor) -> Result<Grads>) -> Result<(f64, f64)> {
    let layers = |bytes: usize, base: usize| (bytes - base) as f64 / LAYER_BYTES as f64;
    let base = allocation_stats().live_bytes;
    let loss = loss(params)?;
    assert!(
        allocation_stats().live_bytes > base,
        "the counting allocator is not installed"
    );
    reset_allocation_stats();
    let grads = run(loss)?;
    let stats = allocation_stats();
    assert_eq!(grads.len(), LAYERS);
    Ok((
        layers(stats.live_bytes, base),
        layers(stats.peak_bytes, base),
    ))
}

#[test]
fn into_backward_frees_the_graph_during_the_walk() -> Result<()> {
    let params = (0..LAYERS)
        .map(|_| {
            Ok(Param::new(Tensor::ones(
                [ELEMENTS],
                DType::F32,
                &Device::Cpu,
            )?))
        })
        .collect::<Result<Vec<_>>>()?;
    let n = LAYERS as f64;

    // Holding the loss holds the activations next to the finished gradients.
    let mut held = None;
    let (live, _) = measure(&params, |loss| held.insert(loss).backward())?;
    assert!(live > 1.9 * n, "{live} layers live");
    drop(held);

    // Consuming it leaves the gradients alone, and gradients replace
    // activations one by one rather than piling up on top of them.
    let (live, peak) = measure(&params, Tensor::into_backward)?;
    assert!(live < 1.1 * n, "{live} layers live");
    assert!(peak < 1.4 * n, "{peak} layers at peak");
    Ok(())
}
