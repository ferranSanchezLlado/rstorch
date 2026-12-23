//! The crate's two flagship training loops, run on a device and on CPU.
//!
//! These are the programs the README and `models` advertise, driven only
//! through the public API: a backend that cannot run one of them cannot train,
//! however many individual kernels it has. Every step's loss, gradients, and
//! updated parameters are compared against the CPU reference.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use rstorch::models::{DecoderTransformer, TransformerConfig};
use rstorch::prelude::*;

/// Largest accepted `|device - cpu|`, relative to the largest CPU magnitude in
/// the same tensor, so that small gradients are held to the same standard as
/// large ones. Kernels accumulate in different orders, and Adam divides by the
/// root of a small second moment, so rounding differences grow over the steps.
/// Hardware GPUs agree to about 2e-5; the rest is headroom for the software
/// adapter CI runs on, whose `exp` and `sqrt` need not be as precise.
const TOLERANCE: f32 = 1e-4;

const STEPS: usize = 6;

type Values = BTreeMap<String, Vec<f32>>;

struct Trace {
    losses: Vec<f32>,
    metrics: Vec<f32>,
    gradients: Vec<Values>,
    parameters: Vec<Values>,
}

fn values<M: Module>(model: &M) -> Result<Values> {
    let state = model.state_dict()?;
    state
        .paths()
        .map(|path| Ok((path.to_owned(), state.get(path).unwrap().to_vec::<f32>()?)))
        .collect()
}

/// Every parameter's gradient, by path. A model's parameters are private, so
/// `Grads::wrt` cannot name them; a unit SGD step from zero writes each one's
/// negated gradient where `state_dict` can read it.
fn gradients<M: Module>(model: &mut M, grads: Grads) -> Result<Values> {
    let saved = model.state_dict()?;
    let mut zeros = StateDict::new();
    for path in saved.paths() {
        zeros.insert(path, saved.get(path).unwrap().zeros_like()?)?;
    }
    model.load_state_dict(&zeros)?;
    Sgd::new(1.0).step(model, grads)?;
    let mut result = values(model)?;
    for value in result.values_mut().flatten() {
        *value = -*value;
    }
    model.load_state_dict(&saved)?;
    Ok(result)
}

fn assert_close(what: &str, cpu: &[f32], device: &[f32]) {
    assert_eq!(cpu.len(), device.len(), "{what}: length differs");
    let scale = cpu.iter().fold(0.0f32, |scale, v| scale.max(v.abs()));
    for (index, (want, got)) in cpu.iter().zip(device).enumerate() {
        // Negated so that a NaN on either side fails.
        assert!(
            (want - got).abs() <= TOLERANCE * scale,
            "{what}[{index}] = {got} on the device, {want} on CPU"
        );
    }
}

fn assert_matches_cpu(run: impl Fn(&Device) -> Result<Trace>, device: &Device) -> Result<()> {
    let cpu = run(&Device::Cpu)?;
    assert!(
        cpu.losses.last() < cpu.losses.first(),
        "the reference run does not learn: {:?}",
        cpu.losses
    );
    let got = run(device)?;
    assert_close("losses", &cpu.losses, &got.losses);
    assert_close("metrics", &cpu.metrics, &got.metrics);
    for (kind, cpu, got) in [
        ("gradient", &cpu.gradients, &got.gradients),
        ("parameter", &cpu.parameters, &got.parameters),
    ] {
        for (step, (cpu, got)) in cpu.iter().zip(got).enumerate() {
            assert!(cpu.keys().eq(got.keys()), "{kind} paths differ");
            for (path, want) in cpu {
                assert_close(&format!("step {step} {kind} {path}"), want, &got[path]);
            }
        }
    }
    Ok(())
}

#[derive(Module)]
struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Forward for Mlp {
    type Output = Tensor;

    fn forward(&mut self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let hidden = self.fc1.forward(x, mode)?.relu()?;
        self.fc2.forward(&hidden, mode)
    }
}

fn run_classifier(device: &Device) -> Result<Trace> {
    const ROWS: usize = 24;
    let mut rng = Rng::seed(3);
    let inputs = (0..ROWS * 5)
        .map(|_| rng.normal(0.0, 1.0) as f32)
        .collect::<Vec<_>>();
    // The class is the largest of the first three features: learnable.
    let labels = inputs
        .chunks(5)
        .map(|row| (0..3).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as i64)
        .collect::<Vec<_>>();
    let x = Tensor::from_vec(inputs, [ROWS, 5], device)?;
    let y = Tensor::from_vec(labels, [ROWS], device)?;
    let mut model = Mlp {
        fc1: Linear::new(5, 16, device, &mut rng)?,
        fc2: Linear::new(16, 3, device, &mut rng)?,
    };
    let mut optimizer = Adam::new(0.01);
    let mut trace = Trace {
        losses: Vec::new(),
        metrics: Vec::new(),
        gradients: Vec::new(),
        parameters: Vec::new(),
    };
    for _ in 0..STEPS {
        let grads = model
            .forward(&x, Mode::TRAIN)?
            .cross_entropy(&y)?
            .backward()?;
        trace.gradients.push(gradients(&mut model, grads)?);

        let loss = model.forward(&x, Mode::TRAIN)?.cross_entropy(&y)?;
        optimizer.step(&mut model, loss.backward()?)?;
        trace.losses.push(loss.item()? as f32);
        trace.parameters.push(values(&model)?);

        let accuracy = model
            .forward(&x, Mode::EVAL)?
            .argmax(-1)?
            .eq(&y)?
            .to_dtype(DType::F32)?
            .mean_all()?;
        trace.metrics.push(accuracy.item()? as f32);
    }
    Ok(trace)
}

fn run_transformer(device: &Device) -> Result<Trace> {
    const IGNORED: i64 = -100;
    const MAX_NORM: f64 = 0.5;
    let config = TransformerConfig::new(11, 6, 8, 2, 2).with_feed_forward_dim(16);
    let mut model = DecoderTransformer::new(config, device, &mut Rng::seed(7))?;
    // Repeated ids make the embedding gradient accumulate; the ignored labels
    // are the padding of the second and third sequences.
    let ids = Tensor::from_vec(
        vec![1i64, 2, 1, 2, 1, 2, 3, 3, 3, 4, 0, 0, 5, 9, 5, 0, 0, 0],
        [3, 6],
        device,
    )?;
    let labels = Tensor::from_vec(
        vec![
            2i64, 1, 2, 1, 2, 1, 3, 3, 4, 10, IGNORED, IGNORED, 9, 5, 9, IGNORED, IGNORED, IGNORED,
        ],
        [18],
        device,
    )?;
    let backward = |model: &mut DecoderTransformer| {
        let loss = model
            .logits(&ids, Mode::TRAIN)?
            .reshape([18, 11])?
            .cross_entropy_ignore_index(&labels, IGNORED)?;
        let grads = loss.backward()?;
        let norm = grads.norm()?;
        assert!(norm > MAX_NORM, "clipping is not exercised: norm {norm}");
        Ok::<_, Error>((loss, norm, grads.clip_norm(MAX_NORM)?))
    };
    let mut optimizer = AdamW::new(0.01, 0.01);
    let mut trace = Trace {
        losses: Vec::new(),
        metrics: Vec::new(),
        gradients: Vec::new(),
        parameters: Vec::new(),
    };
    for _ in 0..STEPS {
        let (_, _, grads) = backward(&mut model)?;
        trace.gradients.push(gradients(&mut model, grads)?);

        let (loss, norm, grads) = backward(&mut model)?;
        optimizer.step(&mut model, grads)?;
        trace.losses.push(loss.item()? as f32);
        trace.metrics.push(norm as f32);
        trace.parameters.push(values(&model)?);
    }
    Ok(trace)
}

/// Takes one optimizer step on a batch with an out-of-range label, then reads
/// `target` of the result: the loss, or one parameter.
fn step_on_a_bad_label(device: &Device, ignore: bool, target: Option<&str>) -> Result<()> {
    let mut rng = Rng::seed(3);
    let mut model = Mlp {
        fc1: Linear::new(4, 5, device, &mut rng)?,
        fc2: Linear::new(5, 3, device, &mut rng)?,
    };
    let x = Tensor::ones([3, 4], DType::F32, device)?;
    let y = Tensor::from_vec(vec![0i64, 7, 2], [3], device)?;
    let logits = model.forward(&x, Mode::TRAIN)?;
    let loss = if ignore {
        logits.cross_entropy_ignore_index(&y, 0)?
    } else {
        logits.cross_entropy(&y)?
    };
    AdamW::new(0.01, 0.01).step(&mut model, loss.backward()?)?;
    match target {
        None => loss.item().map(drop),
        Some(path) => {
            let state = model.state_dict()?;
            state.get(path).unwrap().to_vec::<f32>().map(drop)
        }
    }
}

/// A label no class has must not train anything silently. Devices may notice it
/// late, but no later than the first read of the loss or of any parameter it
/// updated, and as the same kind of error.
pub(crate) fn bad_labels_are_reported(device: &Device) {
    let _exclusive = exclusive();
    for ignore in [false, true] {
        for target in [
            None,
            Some("fc1.weight"),
            Some("fc1.bias"),
            Some("fc2.weight"),
            Some("fc2.bias"),
        ] {
            for device in [&Device::Cpu, device] {
                let result = step_on_a_bad_label(device, ignore, target);
                assert!(
                    matches!(result, Err(Error::IndexOutOfBounds { index: 7, .. })),
                    "{device}, ignore {ignore}, first read of {target:?}: {result:?}"
                );
            }
        }
    }
}

/// Some backends collect failed bounds checks per device, so whichever test
/// synchronizes next receives them. The workloads of one binary take turns.
fn exclusive() -> MutexGuard<'static, ()> {
    static DEVICE: Mutex<()> = Mutex::new(());
    DEVICE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The README classifier: MLP, cross-entropy, Adam, and on-device accuracy.
pub(crate) fn classifier_matches_cpu(device: &Device) -> Result<()> {
    let _exclusive = exclusive();
    assert_matches_cpu(run_classifier, device)
}

/// `DecoderTransformer`: embeddings, causal attention, ignored labels, global
/// norm clipping, and `AdamW`.
pub(crate) fn transformer_matches_cpu(device: &Device) -> Result<()> {
    let _exclusive = exclusive();
    assert_matches_cpu(run_transformer, device)
}
