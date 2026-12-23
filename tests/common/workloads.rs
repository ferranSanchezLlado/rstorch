//! The crate's two flagship training loops, and second derivatives, run on a
//! device and on CPU.
//!
//! These are the programs the README and `models` advertise, driven only
//! through the public API: a backend that cannot run one of them cannot train,
//! however many individual kernels it has. Every step's loss, gradients, and
//! updated parameters are compared against the CPU reference.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use rstorch::lazy::set_fusion;
use rstorch::models::{DecoderTransformer, TransformerConfig};
use rstorch::prelude::*;
use rstorch::{BackwardOptions, func};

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
    for fusion in [false, true] {
        let _fusion = set_fusion(fusion);
        assert_same_trace(&cpu, &run(device)?);
    }
    Ok(())
}

fn assert_same_trace(cpu: &Trace, got: &Trace) {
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

/// Where an out-of-range index enters a training step.
#[derive(Clone, Copy, Debug)]
enum BadIndex {
    Label,
    LabelBesideIgnored,
    /// In a term of the loss that no gradient depends on.
    AddedTerm,
    /// The same, multiplied by zero first.
    ZeroedTerm,
    /// The same, with the backward pass started from an explicit cotangent.
    AddedTermWithCotangent,
    /// In the explicit cotangent, so the loss itself is fine.
    Cotangent,
    /// Beside an op whose backward rule ignores the cotangent it is given.
    BesideConstantRule,
}

/// Takes one optimizer step that involves index 7 of an axis of three, then
/// reads `target` of the result: the loss, or one parameter. `create_graph` is
/// the option of that name, which walks the graph in a different way.
fn step_on_a_bad_index(
    device: &Device,
    case: BadIndex,
    create_graph: bool,
    target: Option<&str>,
) -> Result<()> {
    let mut rng = Rng::seed(3);
    let mut model = Mlp {
        fc1: Linear::new(4, 5, device, &mut rng)?,
        fc2: Linear::new(5, 3, device, &mut rng)?,
    };
    let x = Tensor::ones([3, 4], DType::F32, device)?;
    let indices = Tensor::from_vec(vec![0i64, 7, 2], [3], device)?;
    let table = Tensor::ones([3, 3], DType::F32, device)?;
    let selected = || table.index_select(0, &indices);
    let logits = model.forward(&x, Mode::TRAIN)?;
    let options = BackwardOptions::new().with_create_graph(create_graph);
    let with = |cotangent| options.clone().with_cotangent(cotangent);
    let (loss, grads) = match case {
        BadIndex::Label | BadIndex::LabelBesideIgnored => {
            let loss = match case {
                BadIndex::Label => logits.cross_entropy(&indices)?,
                _ => logits.cross_entropy_ignore_index(&indices, 0)?,
            };
            let grads = loss.backward_with(&options)?;
            (loss, grads)
        }
        BadIndex::AddedTerm => {
            let loss = logits.add(&selected()?)?.mean_all()?;
            let grads = loss.backward_with(&options)?;
            (loss, grads)
        }
        BadIndex::ZeroedTerm => {
            let zeroed = selected()?.mul_scalar(0.0)?;
            let loss = logits.add(&zeroed)?.mean_all()?;
            (loss.clone(), loss.into_backward_with(&options)?)
        }
        BadIndex::AddedTermWithCotangent => {
            let output = logits.add(&selected()?)?;
            let grads = output.backward_with(&with(table.clone()))?;
            (output.mean_all()?, grads)
        }
        BadIndex::Cotangent => {
            let grads = logits.into_backward_with(&with(selected()?))?;
            (Tensor::zeros((), DType::F32, device)?, grads)
        }
        BadIndex::BesideConstantRule => {
            let constant = table.clone();
            let flat = Tensor::with_differentiable_gradient(
                "constant",
                &logits,
                &[&logits],
                move |_, _, _| Ok(vec![Some(constant.clone())]),
            )?;
            let loss = flat.add(&selected()?)?.mean_all()?;
            let grads = loss.backward_with(&options)?;
            (loss, grads)
        }
    };
    AdamW::new(0.01, 0.01).step(&mut model, grads)?;
    match target {
        None => loss.item().map(drop),
        Some(path) => {
            let state = model.state_dict()?;
            state.get(path).unwrap().to_vec::<f32>().map(drop)
        }
    }
}

/// An index out of range must not train anything silently, whether or not the
/// gradients depend on what it selected. Devices may notice it late, but no
/// later than the first read of the loss or of any updated parameter, and as
/// the same kind of error.
pub(crate) fn bad_indices_are_reported(device: &Device) {
    let _exclusive = exclusive();
    let mut missed = Vec::new();
    for case in [
        BadIndex::Label,
        BadIndex::LabelBesideIgnored,
        BadIndex::AddedTerm,
        BadIndex::ZeroedTerm,
        BadIndex::AddedTermWithCotangent,
        BadIndex::Cotangent,
        BadIndex::BesideConstantRule,
    ] {
        for target in [
            None,
            Some("fc1.weight"),
            Some("fc1.bias"),
            Some("fc2.weight"),
            Some("fc2.bias"),
        ] {
            if target.is_none() && matches!(case, BadIndex::Cotangent) {
                continue;
            }
            for device in [&Device::Cpu, device] {
                for (fusion, create_graph) in [(false, false), (true, false), (false, true)] {
                    let _fusion = set_fusion(fusion);
                    let result = step_on_a_bad_index(device, case, create_graph, target);
                    if !matches!(result, Err(Error::IndexOutOfBounds { index: 7, .. })) {
                        missed.push(format!(
                            "{device}, fusion {fusion}, create_graph {create_graph}: {case:?}, \
                             reading {target:?}: {result:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(missed.is_empty(), "not reported:\n{}", missed.join("\n"));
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

/// A transform must report an index out of range that its function used, also
/// where the derivative is a zero that nothing was computed for.
pub(crate) fn transforms_report_bad_indices(device: &Device) -> Result<()> {
    let _exclusive = exclusive();
    let x = Tensor::ones([2], DType::F32, device)?;
    let indices = Tensor::from_vec(vec![7i64], [1], device)?;
    let linear = |x: &Tensor| x.index_select(0, &indices)?.sum_all();
    let constant = |x: &Tensor| linear(&x.detach());
    let read = |t: Result<Tensor>| t.and_then(|t| t.to_vec::<f32>());
    let product = |pair: Result<(Tensor, Tensor)>| read(pair.map(|(_, product)| product));
    let seed = Tensor::ones((), DType::F32, device)?;
    for (name, result) in [
        ("grad", read(func::grad(linear, &x))),
        ("vjp", product(func::vjp(linear, &x, &seed))),
        ("jvp", product(func::jvp(linear, &x, &x))),
        ("hvp", read(func::hvp(linear, &x, &x))),
        ("jacobian", read(func::jacobian(linear, &x))),
        ("hessian", read(func::hessian(linear, &x))),
        ("grad, constant", read(func::grad(constant, &x))),
        ("vjp, constant", product(func::vjp(constant, &x, &seed))),
        ("jvp, constant", product(func::jvp(constant, &x, &x))),
        ("hvp, constant", read(func::hvp(constant, &x, &x))),
        ("jacobian, constant", read(func::jacobian(constant, &x))),
        ("hessian, constant", read(func::hessian(constant, &x))),
    ] {
        assert!(
            matches!(result, Err(Error::IndexOutOfBounds { index: 7, .. })),
            "{device}, {name}: {result:?}"
        );
    }
    Ok(())
}

/// Second derivatives, which take the backward rules through paths that a
/// first-order pass has no use for: Hessian-vector products of one function per
/// family of rule, and the parameter gradients of a gradient penalty.
pub(crate) fn second_order_matches_cpu(device: &Device) -> Result<()> {
    type Function = fn(&Tensor) -> Result<Tensor>;
    let _exclusive = exclusive();
    let functions: [(&str, Function); 12] = [
        ("activations", |x| {
            let h = x.gelu()?.add(&x.tanh()?)?.add(&x.sigmoid()?)?;
            h.add(&x.softplus()?)?.add(&x.elu(1.0)?)
        }),
        ("division and roots", |x| {
            let positive = x.mul(x)?.add_scalar(0.5)?;
            x.div(&positive)?.add(&positive.sqrt()?.ln()?)
        }),
        ("extrema", |x| {
            x.max_keepdim(1)?.mul(&x.exp()?.min_keepdim(0)?)
        }),
        ("statistics", |x| {
            x.std_keepdim(1)?.mul(&x.norm_keepdim(0, 2.0)?)
        }),
        ("softmax", |x| x.softmax(-1)?.mul(&x.log_softmax(0)?)),
        ("cumsum", |x| x.cumsum(1)?.exp()),
        ("matmul", |x| x.matmul(&x.transpose(0, 1)?)?.tanh()),
        ("indexing", |x| {
            let rows = Tensor::index_vec(&[2, 0, 2], &x.device())?;
            let picked = x.index_select(0, &rows)?;
            Tensor::cat(&[&picked.exp()?, &x.narrow(0, 1, 2)?.tanh()?], 0)
        }),
        ("losses", |x| {
            let labels = Tensor::from_vec(vec![1i64, 3, 0], [3], &x.device())?;
            x.cross_entropy(&labels)?.add(&x.tanh()?.mse_loss(x)?)
        }),
        ("layer norm", |x| {
            LayerNorm::new([4], &x.device())?
                .forward(x, Mode::EVAL.recorded())?
                .tanh()
        }),
        ("convolution", |x| {
            let weight = x.narrow(0, 0, 2)?.narrow(1, 1, 2)?.reshape([1, 1, 2, 2])?;
            let image = x.reshape([1, 1, 3, 4])?;
            image.conv2d(&weight, (1, 2), (1, 1), (1, 1))?.tanh()
        }),
        ("pooling", |x| {
            let image = x.exp()?.reshape([1, 1, 3, 4])?;
            let largest = image.max_pool2d((2, 2), (1, 1), (1, 1))?;
            largest.mul(&image.avg_pool2d((2, 2), (1, 1), (1, 1))?)
        }),
    ];
    let mut rng = Rng::seed(17);
    let x = Tensor::randn([3, 4], DType::F32, &Device::Cpu, &mut rng)?;
    let direction = Tensor::randn([3, 4], DType::F32, &Device::Cpu, &mut rng)?;
    for (name, function) in functions {
        let product = |device: &Device| {
            let (x, direction) = (x.to_device(device)?, direction.to_device(device)?);
            func::hvp(|x| function(x)?.sum_all(), &x, &direction)?.to_vec::<f32>()
        };
        let cpu = product(&Device::Cpu)?;
        assert!(cpu.iter().any(|v| v.abs() > 1e-3), "{name}: {cpu:?}");
        assert_close(name, &cpu, &product(device)?);
    }

    let penalty = |device: &Device| {
        let mut rng = Rng::seed(3);
        let mut model = Mlp {
            fc1: Linear::new(4, 5, device, &mut rng)?,
            fc2: Linear::new(5, 3, device, &mut rng)?,
        };
        let x = x.to_device(device)?;
        let score = model.forward(&x, Mode::TRAIN)?.mean_all()?;
        let slope = func::grad(|x| model.forward(x, Mode::TRAIN)?.sum_all(), &x)?;
        let excess = slope.norm(1, 2.0)?.sub_scalar(1.0)?;
        // Not `pow`, which CUDA has no kernel for.
        let penalty = excess.mul(&excess)?.mean_all()?;
        let grads = score.add(&penalty)?.into_backward()?;
        gradients(&mut model, grads)
    };
    let (cpu, got) = (penalty(&Device::Cpu)?, penalty(device)?);
    for (path, cpu) in &cpu {
        assert_close(path, cpu, &got[path]);
    }
    Ok(())
}
