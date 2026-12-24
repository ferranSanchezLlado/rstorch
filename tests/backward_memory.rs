//! What a backward pass leaves allocated, measured with the counting allocator
//! of the `testing` feature.
//!
//! The counters are process-wide, so the tests take turns. The test harness
//! still allocates now and then to report one, so exact counts are the least of
//! several runs.

use rstorch::models::{DecoderTransformer, TransformerConfig};
use rstorch::prelude::*;
use rstorch::testing::{CountingAllocator, allocation_stats, reset_allocation_stats};
use rstorch::{BackwardOptions, func};
use std::sync::{Mutex, MutexGuard, PoisonError};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn take_turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

const RUNS: usize = 5;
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
    let _turn = take_turn();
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

/// A loss that touches every family of backward rule, of ops whose kernels
/// allocate nothing but their output.
fn varied_loss(x: &Tensor, scale: &Tensor, labels: &Tensor, mode: Mode) -> Result<Tensor> {
    let mut norm = LayerNorm::new([8], &Device::Cpu)?;
    let h = norm.forward(&x.gelu()?, mode)?;
    let h = h.softmax(-1)?.add(&h.elu(1.0)?.div(&h.std_keepdim(0)?)?)?;
    let h = h.sub(&h.cumsum(1)?)?.mul(scale)?.maximum(&h.tanh()?)?;
    let h = Tensor::cat(&[&h, &h.index_select(0, &labels.narrow(0, 0, 1)?)?], 0)?;
    let h = h
        .prod_keepdim(1)?
        .exp()?
        .add(&h.norm_keepdim(1, 2.0)?)?
        .mul(&h)?;
    let penalty = h.mse_loss(&h.detach().sigmoid()?)?;
    h.cross_entropy(labels)?.add(&penalty)
}

#[test]
fn a_default_backward_pays_nothing_for_differentiable_gradients() -> Result<()> {
    let _turn = take_turn();
    let mut rng = Rng::seed(0);
    let x = Tensor::randn([2, 8], DType::F32, &Device::Cpu, &mut rng)?.traced()?;
    let scale = Tensor::ones([8], DType::F32, &Device::Cpu)?.traced()?;
    let labels = Tensor::from_vec(vec![1i64, 0, 5], [3], &Device::Cpu)?;
    let counts = || -> Result<(usize, usize)> {
        reset_allocation_stats();
        let loss = varied_loss(&x, &scale, &labels, Mode::TRAIN)?;
        let forward = reset_allocation_stats().allocations;
        let grads = loss.backward()?;
        let backward = allocation_stats().allocations;
        assert_eq!(grads.len(), 4);
        Ok((forward, backward))
    };
    let runs = (0..RUNS).map(|_| counts()).collect::<Result<Vec<_>>>()?;
    let forward = runs.iter().map(|run| run.0).min().unwrap();
    let backward = runs.iter().map(|run| run.1).min().unwrap();
    // No more than this step allocated before rules could be differentiated.
    // Lower the numbers when it gets cheaper; a new op or kernel buffer may
    // raise them, support for `with_create_graph` must not.
    assert!(forward <= 677, "{forward} allocations in the forward pass");
    assert!(
        backward <= 1163,
        "{backward} allocations in the backward pass"
    );
    Ok(())
}

/// Bytes still live after `f`, whose result is dropped.
fn leaked<T>(f: impl Fn() -> Result<T>) -> Result<usize> {
    let mut least = usize::MAX;
    for _ in 0..RUNS {
        let before = allocation_stats().live_bytes;
        drop(f()?);
        let after = allocation_stats().live_bytes;
        least = least.min(after.saturating_sub(before));
    }
    Ok(least)
}

#[test]
fn traced_gradients_release_their_graph_when_dropped() -> Result<()> {
    let _turn = take_turn();
    let create_graph = BackwardOptions::new().with_create_graph(true);
    let mut rng = Rng::seed(0);
    let x = Tensor::randn([2, 8], DType::F32, &Device::Cpu, &mut rng)?;
    let scale = Tensor::ones([8], DType::F32, &Device::Cpu)?;
    let labels = Tensor::from_vec(vec![1i64, 0, 5], [3], &Device::Cpu)?;

    // The leaf, the gradient, and the second-order gradient all end here. If a
    // gradient were reachable from the graph it came from, none of it would go.
    let second_order = || {
        let (x, scale) = (x.traced()?, scale.traced()?);
        let loss = varied_loss(&x, &scale, &labels, Mode::TRAIN)?;
        let slope = loss.into_backward_with(&create_graph)?.wrt_input(&x)?;
        let grads = slope.mul(&slope)?.sum_all()?.backward_with(&create_graph)?;
        Ok((grads.wrt_input(&scale)?, x))
    };
    assert_eq!(leaked(second_order)?, 0);
    let hvp = || func::hvp(|x| varied_loss(x, &scale, &labels, Mode::EVAL), &x, &x);
    assert_eq!(leaked(hvp)?, 0);

    // A result that depends on nothing traced keeps no graph at all, even if
    // the function used something that was.
    let before = allocation_stats().live_bytes;
    let product = hvp()?;
    let live = allocation_stats().live_bytes - before;
    assert!(
        live < 1024,
        "{live} bytes behind a {} tensor",
        product.shape()
    );
    Ok(())
}

#[test]
fn a_traced_prod_gradient_is_not_quadratic() -> Result<()> {
    let _turn = take_turn();
    const N: usize = 4096;
    let x = Tensor::ones([N], DType::F32, &Device::Cpu)?.traced()?;
    let y = x.prod(0)?;
    let before = allocation_stats().live_bytes;
    reset_allocation_stats();
    let grads = y.backward_with(&BackwardOptions::new().with_create_graph(true))?;
    let copies = (allocation_stats().peak_bytes - before) / (N * size_of::<f32>());
    assert_eq!(grads.wrt_input(&x)?.to_vec::<f32>()?, vec![1.0; N]);
    assert!(copies <= 20, "{copies} copies of the input at peak");
    Ok(())
}

/// Reduced precision is there to save memory, and its rules compute in `F32`.
/// The peak of a step may not give away what the narrow activations save.
#[test]
fn a_reduced_precision_step_peaks_well_below_an_f32_one() -> Result<()> {
    let _turn = take_turn();
    /// The peak of a forward and a backward pass, in bytes above what was live.
    fn peak(mut loss: impl FnMut() -> Result<Tensor>) -> Result<usize> {
        let mut least = usize::MAX;
        for _ in 0..RUNS {
            let before = reset_allocation_stats().live_bytes;
            let grads = loss()?.into_backward()?;
            least = least.min(allocation_stats().peak_bytes - before);
            drop(grads);
        }
        Ok(least)
    }
    let labels = |rows: usize| {
        let labels = (0..rows as i64).map(|i| i % 10).collect();
        Tensor::from_vec(labels, [rows], &Device::Cpu)
    };
    let mlp = |dtype: DType| -> Result<usize> {
        let mut rng = Rng::seed(0);
        let mut model: Sequential = Sequential::new()
            .push(Linear::new(64, 128, &Device::Cpu, &mut rng)?)
            .push(Gelu)
            .push(Linear::new(128, 10, &Device::Cpu, &mut rng)?);
        model.to_dtype(dtype)?;
        let x = Tensor::randn([64, 64], dtype, &Device::Cpu, &mut rng)?;
        let y = labels(64)?;
        peak(|| model.forward(&x, Mode::TRAIN)?.cross_entropy(&y))
    };
    let transformer = |dtype: DType| -> Result<usize> {
        let config = TransformerConfig::new(64, 32, 64, 4, 2);
        let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut Rng::seed(0))?;
        model.to_dtype(dtype)?;
        let ids = (0..4 * 32).map(|i| i * 7 % 64).collect::<Vec<i64>>();
        let ids = Tensor::from_vec(ids, [4, 32], &Device::Cpu)?;
        let y = labels(4 * 32)?;
        peak(|| {
            let logits = model.logits(&ids, Mode::TRAIN)?;
            logits.reshape([4 * 32, 64])?.cross_entropy(&y)
        })
    };
    // Ceilings just above what each takes now. Lower them when it gets cheaper.
    for (name, wide, narrow, ceiling) in [
        ("MLP", mlp(DType::F32)?, mlp(DType::F16)?, 155),
        (
            "transformer",
            transformer(DType::F32)?,
            transformer(DType::F16)?,
            // 1.0.0 peaked at 1307 KiB. The weight gradients are formed in
            // `F32`, where the CPU's matrix kernel is fast, and with `rayon`
            // that kernel packs its operands once for every thread.
            if cfg!(feature = "rayon") { 1300 } else { 1150 },
        ),
    ] {
        let kib = narrow >> 10;
        assert!(kib <= ceiling, "{name}: {kib} KiB in F16");
        assert!(2 * narrow <= wide + wide / 8, "{name}: {narrow} of {wide}");
    }
    Ok(())
}
