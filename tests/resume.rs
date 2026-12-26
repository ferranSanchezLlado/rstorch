//! "Stop, restart, same loss": a run that is saved, dropped, rebuilt and
//! restored takes the same steps as one that was never interrupted.

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[path = "common/cuda.rs"]
mod cuda;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[path = "common/metal.rs"]
mod metal;

use std::path::PathBuf;

use rstorch::data::transforms::{RandomCrop, RandomHorizontalFlip, Transformed};
use rstorch::data::{PrefetchBatches, PrefetchLoader};
use rstorch::persist::{Limits, TrainState, load_model_state, save_model_state};
use rstorch::prelude::*;

/// What one step computed: its loss and other values it depends on.
type Step = (f64, Vec<Vec<f32>>);

/// A training run as an application would hold it.
trait Run: Sized {
    /// Build from scratch. A resumed run passes another `seed`, since nothing
    /// that comes from it may matter after [`restore`](Run::restore).
    fn build(seed: u64, device: &Device) -> Result<Self>;
    fn step(&mut self) -> Result<Step>;
    fn save(&self) -> Result<TrainState>;
    fn restore(&mut self, state: &TrainState) -> Result<()>;
}

fn file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("rstorch-resume-{name}-{}", std::process::id()))
}

/// `state` after a trip through a file.
fn through_disk(name: &str, state: &TrainState) -> Result<TrainState> {
    let path = file(name);
    state.save(&path, &Limits::default())?;
    let loaded = TrainState::load(&path, &Limits::default());
    std::fs::remove_file(&path).ok();
    loaded
}

/// Stop after every step, including none, and compare all the later ones. The
/// saved states cover parameters, buffers, optimizer, streams and extras.
fn check_every_stop<R: Run>(name: &str, steps: usize) -> Result<()> {
    let mut run = R::build(0, &Device::Cpu)?;
    let start = run.save()?;
    let mut log = Vec::new();
    for _ in 0..steps {
        log.push((run.step()?, run.save()?));
    }
    drop(run);
    for stop in 0..steps {
        let saved = stop.checked_sub(1).map_or(&start, |last| &log[last].1);
        let mut run = R::build(1000, &Device::Cpu)?;
        run.restore(&through_disk(name, saved)?)?;
        for (step, (expected, state)) in log.iter().enumerate().skip(stop) {
            assert_eq!(
                &run.step()?,
                expected,
                "{name}: step {step} after a stop at {stop}"
            );
            assert!(
                &run.save()? == state,
                "{name}: state after step {step}, stop at {stop}"
            );
        }
    }
    Ok(())
}

// ---- dropout, Adam, shuffled and augmented data, prefetching --------------

#[derive(Module)]
struct Mlp {
    norm: BatchNorm2d,
    first: Linear,
    dropout: Dropout,
    /// A stream of the model's own.
    #[module(rng)]
    noise: Rng,
    head: Linear,
}

struct MlpRun {
    model: Mlp,
    optimizer: Adam,
    loader: PrefetchLoader<Transformed<TensorDataset>>,
    batches: PrefetchBatches<(Tensor, Tensor)>,
    /// The epoch and how many batches of it are done.
    position: (u64, usize),
    device: Device,
}

impl Run for MlpRun {
    fn build(seed: u64, device: &Device) -> Result<Self> {
        let mut rng = Rng::seed(seed);
        let model = Mlp {
            norm: BatchNorm2d::new(1, device)?,
            first: Linear::new(16, 12, device, &mut rng)?,
            dropout: Dropout::new(0.35, &mut rng)?,
            noise: rng.split(),
            head: Linear::new(12, 3, device, &mut rng)?,
        };
        // The data and its seeds are the same in every process.
        let mut rng = Rng::seed(42);
        let images = Tensor::randn([18, 1, 4, 4], DType::F32, &Device::Cpu, &mut rng)?;
        let labels = (0..18).map(|i| i % 3).collect::<Vec<i64>>();
        let labels = Tensor::from_vec(labels, [18], &Device::Cpu)?;
        let data = Transformed::new(TensorDataset::new(images, labels)?, 5)
            .with(RandomCrop::new((4, 4)).with_padding((1, 1)))
            .with(RandomHorizontalFlip::new(0.5)?)
            .with(|x: &Tensor, rng: &mut Rng| x.add_scalar(rng.normal(0.0, 0.1)));
        // Five batches an epoch, the last one short.
        let loader = DataLoader::new(data, 4).shuffle(6).prefetch(2, 3);
        Ok(MlpRun {
            model,
            optimizer: Adam::new(1e-2),
            batches: loader.batches(),
            loader,
            position: (0, 0),
            device: *device,
        })
    }

    fn step(&mut self) -> Result<Step> {
        let (x, y) = match self.batches.next() {
            Some(batch) => batch?,
            None => {
                self.position = (self.position.0 + 1, 0);
                self.batches = self.loader.batches_for_epoch(self.position.0);
                self.batches.next().unwrap()?
            }
        };
        self.position.1 += 1;
        let (x, y) = (x.to_device(&self.device)?, y.to_device(&self.device)?);
        let mode = Mode::TRAIN;
        let model = &mut self.model;
        let hidden = model.norm.forward(&x, mode)?.reshape([x.dims()[0], 16])?;
        let hidden = model.first.forward(&hidden, mode)?.relu()?;
        let masked = model.dropout.forward(&hidden, mode)?;
        let jitter = Tensor::randn(masked.dims(), DType::F32, &self.device, &mut model.noise)?;
        let logits = model
            .head
            .forward(&masked.add(&jitter.mul_scalar(0.1)?)?, mode)?;
        let loss = logits.cross_entropy(&y)?;
        let step = (loss.item()?, vec![x.to_vec()?, masked.to_vec()?]);
        self.optimizer.set_lr(self.optimizer.lr() * 0.95);
        self.optimizer.step(model, loss.into_backward()?)?;
        Ok(step)
    }

    fn save(&self) -> Result<TrainState> {
        TrainState::new(&self.model, &self.optimizer)?
            .with_counter("epoch", self.position.0)?
            .with_counter("batch", self.position.1 as u64)
    }

    fn restore(&mut self, state: &TrainState) -> Result<()> {
        state.restore(&mut self.model, &mut self.optimizer)?;
        self.position = (state.counter("epoch")?, state.counter("batch")? as usize);
        self.batches = self.loader.batches_from(self.position.0, self.position.1);
        Ok(())
    }
}

#[test]
fn an_mlp_on_augmented_prefetched_data_resumes_exactly() -> Result<()> {
    check_every_stop::<MlpRun>("mlp", 12)
}

/// The control: the tensors and the optimizer alone are not enough.
#[test]
fn without_the_random_streams_the_same_run_diverges() -> Result<()> {
    let mut run = MlpRun::build(0, &Device::Cpu)?;
    run.step()?;
    let mut envelope = rstorch::persist::Envelope::new();
    save_model_state(&run.model, &mut envelope)?;
    run.optimizer.save_state(&run.model, &mut envelope)?;

    let mut resumed = MlpRun::build(1000, &Device::Cpu)?;
    let strict = rstorch::persist::LoadOptions::strict();
    load_model_state(&mut resumed.model, &envelope, &strict)?;
    resumed.optimizer.load_state(&resumed.model, &envelope)?;
    resumed.batches = resumed.loader.batches_from(0, 1);
    let ((loss, seen), (other_loss, other_seen)) = (run.step()?, resumed.step()?);
    assert_eq!(
        seen[0], other_seen[0],
        "the batch does not depend on a stream"
    );
    assert_ne!(seen[1], other_seen[1]);
    assert_ne!(loss, other_loss);
    Ok(())
}

// ---- stacked LSTM, dropout between layers, carried state, late momentum ---

#[derive(Module)]
struct Recurrent {
    lstm: Lstm,
    head: Linear,
}

struct LstmRun {
    model: Recurrent,
    optimizer: Sgd,
    steps: u64,
    carried: Option<LstmState>,
    /// Draws the next chunk of the sequence.
    source: Rng,
    device: Device,
}

impl Run for LstmRun {
    fn build(seed: u64, device: &Device) -> Result<Self> {
        let mut rng = Rng::seed(seed);
        let config = RecurrentConfig::new(3, 5)
            .with_num_layers(2)
            .with_dropout(0.3);
        Ok(LstmRun {
            model: Recurrent {
                lstm: Lstm::from_config(config, device, &mut rng)?,
                head: Linear::new(5, 3, device, &mut rng)?,
            },
            optimizer: Sgd::new(0.1),
            steps: 0,
            carried: None,
            source: rng.split(),
            device: *device,
        })
    }

    fn step(&mut self) -> Result<Step> {
        let x = Tensor::randn([2, 4, 3], DType::F32, &self.device, &mut self.source)?;
        let input = RecurrentInput::new(x.clone(), self.carried.take());
        let (hidden, state) = self.model.lstm.forward(&input, Mode::TRAIN)?;
        let output = self.model.head.forward(&hidden, Mode::TRAIN)?;
        let loss = output.mse_loss(&x.mul_scalar(0.5)?)?;
        let state = state.detach();
        let step = (loss.item()?, vec![x.to_vec()?, state.h.to_vec()?]);
        self.carried = Some(state);
        self.optimizer
            .step(&mut self.model, loss.into_backward()?)?;
        self.steps += 1;
        // Saved right after this, the optimizer has taken steps but has no
        // velocity yet.
        if self.steps == 2 {
            self.optimizer = std::mem::replace(&mut self.optimizer, Sgd::new(0.0)).momentum(0.9);
        }
        Ok(step)
    }

    fn save(&self) -> Result<TrainState> {
        let state = TrainState::new(&self.model, &self.optimizer)?
            .with_rng("source", &self.source)?
            .with_counter("steps", self.steps)?
            .with_counter("carried", u64::from(self.carried.is_some()))?;
        match &self.carried {
            Some(carried) => state
                .with_tensor("lstm.h", &carried.h)?
                .with_tensor("lstm.c", &carried.c),
            None => Ok(state),
        }
    }

    fn restore(&mut self, state: &TrainState) -> Result<()> {
        state.restore(&mut self.model, &mut self.optimizer)?;
        self.source = state.rng("source")?;
        self.steps = state.counter("steps")?;
        if state.counter("carried")? == 1 {
            self.carried = Some(LstmState::new(
                state.tensor("lstm.h", &self.device)?,
                state.tensor("lstm.c", &self.device)?,
            ));
        }
        Ok(())
    }
}

#[test]
fn truncated_backpropagation_through_an_lstm_resumes_exactly() -> Result<()> {
    check_every_stop::<LstmRun>("lstm", 6)
}

// ---- transformer, three dropouts, parameter groups, gradual unfreezing ----

struct TransformerRun {
    model: DecoderTransformer,
    optimizer: Adam,
    sampler: Rng,
    steps: u64,
    device: Device,
}

impl Run for TransformerRun {
    fn build(seed: u64, device: &Device) -> Result<Self> {
        let mut rng = Rng::seed(seed);
        let config = TransformerConfig::new(7, 6, 8, 2, 2)
            .with_embedding_dropout(0.1)
            .with_attention_dropout(0.2)
            .with_residual_dropout(0.3);
        let mut model = DecoderTransformer::new(config, device, &mut rng)?;
        assert!(model.freeze(&mut |path| path.starts_with("blocks.0.")) > 0);
        let optimizer = AdamW::new(1e-2, 0.1)
            .group(
                |path| path.ends_with("bias") || path.contains("norm"),
                |group| group.weight_decay(0.0),
            )
            .group(
                |path| path.starts_with("blocks.0."),
                |group| group.lr_scale(0.1),
            );
        Ok(TransformerRun {
            model,
            optimizer,
            sampler: rng.split(),
            steps: 0,
            device: *device,
        })
    }

    fn step(&mut self) -> Result<Step> {
        // From here on the prefix trains too, also in a run that was resumed
        // later and froze it while building the model.
        if self.steps == 3 {
            self.model.unfreeze(&mut |_| true);
        }
        self.steps += 1;
        let ids = (0..2 * 7).map(|_| self.sampler.uniform(0.0, 7.0) as i64);
        let ids = Tensor::from_vec(ids.collect::<Vec<_>>(), [2, 7], &self.device)?;
        let logits = self.model.logits(&ids.narrow(1, 0, 6)?, Mode::TRAIN)?;
        let targets = ids.narrow(1, 1, 6)?.reshape([12])?;
        let loss = logits.reshape([12, 7])?.cross_entropy(&targets)?;
        let step = (loss.item()?, vec![logits.to_vec()?]);
        // Always over the budget, so that every gradient is scaled by the norm.
        let grads = loss.into_backward()?;
        assert!(grads.norm()? > 0.1);
        self.optimizer
            .step(&mut self.model, grads.clip_norm(0.1)?)?;
        Ok(step)
    }

    fn save(&self) -> Result<TrainState> {
        TrainState::new(&self.model, &self.optimizer)?
            .with_rng("sampler", &self.sampler)?
            .with_counter("steps", self.steps)
    }

    fn restore(&mut self, state: &TrainState) -> Result<()> {
        state.restore(&mut self.model, &mut self.optimizer)?;
        self.sampler = state.rng("sampler")?;
        self.steps = state.counter("steps")?;
        Ok(())
    }
}

#[test]
fn fine_tuning_a_transformer_resumes_exactly() -> Result<()> {
    check_every_stop::<TransformerRun>("transformer", 6)
}

// ---- a transposed buffer, which comes back dense ----------------------------

#[derive(Module)]
struct Mixture {
    logits: Tensor,
    scale: Param,
}

struct MixtureRun {
    model: Mixture,
    optimizer: Sgd,
}

impl Run for MixtureRun {
    fn build(seed: u64, device: &Device) -> Result<Self> {
        let logits = Tensor::randn([6, 4], DType::F32, device, &mut Rng::seed(seed))?;
        let model = Mixture {
            logits: logits.transpose(0, 1)?,
            scale: Param::new(Tensor::ones([1], DType::F32, device)?),
        };
        let optimizer = Sgd::new(0.5);
        Ok(MixtureRun { model, optimizer })
    }

    fn step(&mut self) -> Result<Step> {
        let scale = self.model.scale.get(Mode::TRAIN);
        let weights = self.model.logits.mul(&scale)?.softmax(-1)?;
        let loss = weights.pow(2.0)?.sum_all()?;
        let raw = self.model.logits.softmax(-1)?;
        let step = (loss.item()?, vec![weights.to_vec()?, raw.to_vec()?]);
        self.optimizer
            .step(&mut self.model, loss.into_backward()?)?;
        Ok(step)
    }

    fn save(&self) -> Result<TrainState> {
        TrainState::new(&self.model, &self.optimizer)
    }

    fn restore(&mut self, state: &TrainState) -> Result<()> {
        state.restore(&mut self.model, &mut self.optimizer)
    }
}

#[test]
fn a_model_with_a_transposed_buffer_resumes_exactly() -> Result<()> {
    check_every_stop::<MixtureRun>("mixture", 4)
}

// ---- a traced buffer, which comes back without its history -----------------

#[derive(Module)]
struct Adversarial {
    w: Param,
    x: Tensor,
}

fn clipped_step(model: &mut Adversarial, optimizer: &mut Sgd) -> Result<(f64, f64)> {
    let grads = model.w.get(Mode::TRAIN).mul(&model.x)?.into_backward()?;
    let norm = grads.norm()?;
    optimizer.step(model, grads.clip_norm(1.0)?)?;
    Ok((norm, model.w.value().item()?))
}

/// The documented exception: tensors are saved without their autograd history,
/// so what the loop differentiates through has to be traced again.
#[test]
fn a_traced_buffer_has_to_be_traced_again() -> Result<()> {
    let build = |w: f64| -> Result<Adversarial> {
        let full = |value| Tensor::full([1], value, DType::F32, &Device::Cpu);
        Ok(Adversarial {
            w: Param::new(full(w)?),
            x: full(4.0)?.traced()?,
        })
    };
    let (mut model, mut optimizer) = (build(3.0)?, Sgd::new(1.0));
    clipped_step(&mut model, &mut optimizer)?;
    let state = TrainState::new(&model, &optimizer)?;
    let expected = clipped_step(&mut model, &mut optimizer)?;

    for traced_again in [false, true] {
        let (mut model, mut optimizer) = (build(7.0)?, Sgd::new(1.0));
        state.restore(&mut model, &mut optimizer)?;
        if traced_again {
            model.x = model.x.traced()?;
        }
        let resumed = clipped_step(&mut model, &mut optimizer)?;
        assert_eq!(
            resumed == expected,
            traced_again,
            "{resumed:?} vs {expected:?}"
        );
    }
    Ok(())
}

/// These names are in saved files, so they must not change.
#[test]
fn every_layer_that_drops_has_a_named_stream() -> Result<()> {
    let names = |model: &dyn Module| -> Result<Vec<String>> {
        Ok(model.rng_states()?.into_keys().collect())
    };
    let cpu = &Device::Cpu;
    assert_eq!(
        names(&MlpRun::build(0, cpu)?.model)?,
        ["dropout.rng", "noise"]
    );
    assert_eq!(names(&LstmRun::build(0, cpu)?.model)?, ["lstm.dropout.rng"]);
    assert_eq!(
        names(&TransformerRun::build(0, cpu)?.model)?,
        [
            "dropouts.attention.rng",
            "dropouts.embedding.rng",
            "dropouts.residual.rng"
        ]
    );
    let mut rng = Rng::seed(0);
    let config = RecurrentConfig::new(2, 2).with_dropout(0.1);
    let lstm = Lstm::from_config(config.clone(), cpu, &mut rng)?;
    let rnn = Rnn::from_config(config.clone(), cpu, &mut rng)?;
    let gru = Gru::from_config(config, cpu, &mut rng)?;
    for layer in [&lstm as &dyn Module, &rnn, &gru] {
        assert_eq!(names(layer)?, ["dropout.rng"]);
    }
    assert_eq!(names(&Dropout::new(0.1, &mut rng)?)?, ["rng"]);
    // Nothing is drawn without dropout, so there is nothing to save.
    assert!(Lstm::new(2, 2, cpu, &mut rng)?.rng_states()?.is_empty());
    let config = TransformerConfig::new(7, 6, 8, 2, 1);
    assert!(
        DecoderTransformer::new(config, cpu, &mut rng)?
            .rng_states()?
            .is_empty()
    );
    Ok(())
}

/// On a GPU some gradients are summed in a varying order, so two runs differ
/// after a step whether or not one was interrupted. What is restored, and the
/// first forward pass from there, still have to be exact.
#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
fn a_restored_run_starts_from_the_same_point(device: Device) -> Result<()> {
    fn check<R: Run>(name: &str, device: Device) -> Result<()> {
        let mut run = R::build(0, &device)?;
        for _ in 0..4 {
            run.step()?;
        }
        let saved = run.save()?;
        let mut resumed = R::build(1000, &device)?;
        resumed.restore(&through_disk(name, &saved)?)?;
        assert!(resumed.save()? == saved, "{name}");
        assert_eq!(resumed.step()?, run.step()?, "{name}");
        Ok(())
    }
    check::<MlpRun>("gpu-mlp", device)?;
    check::<LstmRun>("gpu-lstm", device)?;
    check::<TransformerRun>("gpu-transformer", device)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn a_restored_run_starts_from_the_same_point_on_metal() -> Result<()> {
    if metal::available() {
        a_restored_run_starts_from_the_same_point(Device::Metal(0))?;
    }
    Ok(())
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
fn a_restored_run_starts_from_the_same_point_on_cuda() -> Result<()> {
    if cuda::available() {
        a_restored_run_starts_from_the_same_point(Device::Cuda(0))?;
    }
    Ok(())
}
