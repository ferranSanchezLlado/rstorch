//! [`TrainState`]: everything a training run needs to continue, in one file.
//!
//! The file is an ordinary [`Envelope`]: the model's tensors under their paths
//! and the optimizer's `optim.*` tensors and `optimizer` section. What this
//! module adds goes next to them:
//!
//! - application tensors as `@app.<name>`, and
//! - the `train_state` section, `key=value` lines like the optimizer's. It is
//!   always there, since having no `frozen` line says something too:
//!
//! ```text
//! version=1
//! counter.epoch=3
//! frozen.backbone.weight=1
//! model_rng.dropout.rng=1234
//! rng.sampler=5678
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::nn::util::{check_rng_states, set_rng_states};
use crate::nn::visit::{LeafMut, visit_all_mut};
use crate::nn::{Module, ModuleExt, StateDict, load_partial_state_dict};
use crate::optim::{Adam, Sgd};
use crate::persist::{
    Envelope, HostTensor, Limits, LoadOptions, model_tensors, reject_reserved_model_paths,
    reserved_optimizer_path, save_model_state, stage_model_state,
};
use crate::rng::Rng;
use crate::tensor::Tensor;

const SECTION: &str = "train_state";
/// Version of the section's text, apart from the envelope's own.
const ENCODING_VERSION: u64 = 1;
/// `@` cannot start a Rust field name, so no derived module has such a path.
const APP_TENSOR: &str = "@app.";

const COUNTER: &str = "counter.";
const FROZEN: &str = "frozen.";
const MODEL_RNG: &str = "model_rng.";
const RNG: &str = "rng.";

/// Whether `path` is a tensor that [`TrainState::with_tensor`] stored.
pub(super) fn is_app_tensor(path: &str) -> bool {
    path.starts_with(APP_TENSOR)
}

/// An optimizer whose state a [`TrainState`] can save and restore.
///
/// [`Sgd`] and [`Adam`], which [`AdamW::new`](crate::optim::AdamW::new) returns
/// too, are. Implement it for an optimizer of your own (as
/// `examples/custom_optimizer.rs` does), or for an enum that chooses between
/// several.
///
/// # Wrapping another optimizer
///
/// `Sgd` and `Adam` own the `optimizer` section and refuse `optim.*` tensors
/// they do not know, except those under `optim.@`. So an optimizer that builds
/// on one of them calls its `save_state` first, then adds tensors under
/// `optim.@` and, for anything else, a section with a name of its own:
///
/// ```
/// use rstorch::persist::{Envelope, HostTensor, OptimizerState, TrainState};
/// use rstorch::prelude::*;
///
/// /// Adam, plus an average of the weight it is given.
/// struct Averaged {
///     adam: Adam,
///     average: Tensor,
/// }
///
/// impl OptimizerState for Averaged {
///     fn save_state(&self, model: &dyn Module, envelope: &mut Envelope) -> Result<()> {
///         self.adam.save_state(model, envelope)?;
///         envelope.insert_tensor("optim.@average", HostTensor::from_tensor(&self.average)?);
///         Ok(())
///     }
///
///     fn load_state(&mut self, model: &dyn Module, envelope: &Envelope) -> Result<()> {
///         let average = envelope
///             .tensor("optim.@average")
///             .ok_or_else(|| Error::persistence("no `optim.@average`"))?
///             .to_tensor(&self.average.device())?;
///         if average.dims() != self.average.dims() {
///             return Err(Error::persistence("`optim.@average` has another shape"));
///         }
///         // Last, because it changes `adam` if it succeeds.
///         self.adam.load_state(model, envelope)?;
///         self.average = average;
///         Ok(())
///     }
/// }
///
/// # fn main() -> Result<()> {
/// let mut model = Linear::new(2, 1, &Device::Cpu, &mut Rng::seed(0))?;
/// let build = |value: f64| -> Result<Averaged> {
///     let average = Tensor::full([1, 2], value, DType::F32, &Device::Cpu)?;
///     Ok(Averaged { adam: Adam::new(1e-3), average })
/// };
/// let mut optimizer = build(1.0)?;
/// let loss = model.forward(&Tensor::ones([1, 2], DType::F32, &Device::Cpu)?, Mode::TRAIN)?;
/// optimizer.adam.step(&mut model, loss.sum_all()?.into_backward()?)?;
///
/// let state = TrainState::new(&model, &optimizer)?;
/// let mut resumed = build(0.0)?;
/// state.restore(&mut model, &mut resumed)?;
/// assert_eq!(resumed.adam.steps(), 1);
/// assert_eq!(resumed.average.to_vec::<f32>()?, [1.0, 1.0]);
/// # Ok(())
/// # }
/// ```
pub trait OptimizerState {
    /// Write this optimizer's state into `envelope`, naming parameters by their
    /// path in `model`.
    ///
    /// Tensors go under `optim.`, which no model path may use, and everything
    /// else into the `optimizer` section, or into another one when wrapping an
    /// optimizer that has it.
    ///
    /// # Errors
    ///
    /// Implementation-defined.
    fn save_state(&self, model: &dyn Module, envelope: &mut Envelope) -> Result<()>;

    /// Replace this optimizer's state by what
    /// [`save_state`](Self::save_state) wrote.
    ///
    /// All or nothing: check everything first, and on an error leave the state
    /// as it was. The saved values are not in `model` yet at this point, so use
    /// its parameters for their paths, shapes, dtypes, devices and identities
    /// only.
    ///
    /// # Errors
    ///
    /// Implementation-defined. State that does not fit `model` or this
    /// optimizer has to be one.
    fn load_state(&mut self, model: &dyn Module, envelope: &Envelope) -> Result<()>;
}

macro_rules! impl_optimizer_state {
    ($($optimizer:ty),*) => {$(
        impl OptimizerState for $optimizer {
            fn save_state(&self, model: &dyn Module, envelope: &mut Envelope) -> Result<()> {
                <$optimizer>::save_state(self, model, envelope)
            }

            fn load_state(&mut self, model: &dyn Module, envelope: &Envelope) -> Result<()> {
                <$optimizer>::load_state(self, model, envelope)
            }
        }
    )*};
}
impl_optimizer_state!(Sgd, Adam);

/// A training run at one moment, to stop it and continue later as if nothing
/// had happened.
///
/// It holds
///
/// - the model's parameters and buffers,
/// - which parameters were [frozen](crate::nn::ModuleExt::freeze),
/// - the model's [random streams](crate::nn::ModuleExt::rng_states), so that
///   dropout continues with the mask it would have drawn next,
/// - the optimizer's state, and
/// - whatever the application adds by name: its own [`Rng`]s, tensors such as a
///   carried recurrent state or averaged weights, and counters.
///
/// A resumed run then computes the same losses and weights as an uninterrupted
/// one, bit for bit where the device is deterministic. The CPU is, for a given
/// build and thread count. Metal is not: it adds up some gradients in an order
/// that varies, so two runs drift apart whether or not one was interrupted.
///
/// What is code has to be the same again: the architecture, the optimizer's
/// parameter groups, the data and its seeds. A
/// [`DataLoader`](crate::data::DataLoader) has no state of its own. Save the
/// epoch and the number of batches done as counters, and continue with
/// [`batches_from`](crate::data::DataLoader::batches_from).
///
/// # What makes a resume inexact
///
/// Nothing reports these:
///
/// - An [`Rng`] in a layer of your own whose field is marked `#[module(skip)]`,
///   which was the only way to have one before. Mark it `#[module(rng)]`
///   instead, or add it with [`with_rng`](Self::with_rng).
/// - Saving in the middle of accumulating gradients. [`Grads`](crate::Grads) are
///   not saved, so save between two optimizer steps.
/// - A generator, tensor or counter of the application that was not added.
///
/// # Several models
///
/// A state holds one model and one optimizer. Save a pair of each, as in a GAN,
/// to two files, and give both the same step counter: if the program stops
/// between the two saves, the counters differ. Keep the previous files until
/// both new ones are written.
///
/// # Example
///
/// ```
/// use rstorch::persist::{Limits, TrainState};
/// use rstorch::prelude::*;
///
/// fn build(rng: &mut Rng) -> Result<(Sequential, Adam)> {
///     let model = Sequential::new()
///         .push(Linear::new(4, 8, &Device::Cpu, rng)?)
///         .push(Dropout::new(0.5, rng)?)
///         .push(Linear::new(8, 1, &Device::Cpu, rng)?);
///     Ok((model, AdamW::new(1e-2, 1e-2)))
/// }
/// fn step(model: &mut Sequential, optimizer: &mut Adam, noise: &mut Rng) -> Result<f64> {
///     let x = Tensor::randn([16, 4], DType::F32, &Device::Cpu, noise)?;
///     let loss = model.forward(&x, Mode::TRAIN)?.pow(2.0)?.mean_all()?;
///     let value = loss.item()?;
///     optimizer.step(model, loss.into_backward()?)?;
///     Ok(value)
/// }
///
/// # fn main() -> Result<()> {
/// # let path = std::env::temp_dir()
/// #     .join(format!("rstorch-doctest-train-state-{}.rstorch", std::process::id()));
/// let mut noise = Rng::seed(7);
/// let (mut model, mut optimizer) = build(&mut Rng::seed(0))?;
/// step(&mut model, &mut optimizer, &mut noise)?;
/// TrainState::new(&model, &optimizer)?
///     .with_rng("noise", &noise)?
///     .with_counter("step", 1)?
///     .save(&path, &Limits::default())?;
/// let expected = step(&mut model, &mut optimizer, &mut noise)?;
///
/// // Later, in another process. The seed of the new model does not matter.
/// let (mut model, mut optimizer) = build(&mut Rng::seed(99))?;
/// let state = TrainState::load(&path, &Limits::default())?;
/// state.restore(&mut model, &mut optimizer)?;
/// let mut noise = state.rng("noise")?;
/// assert_eq!(state.counter("step")?, 1);
/// assert_eq!(step(&mut model, &mut optimizer, &mut noise)?, expected);
/// # std::fs::remove_file(&path).ok();
/// # Ok(())
/// # }
/// ```
///
/// # The file
///
/// It is an [`Envelope`] with one more section, `train_state`, and the
/// application's tensors under `@app.`. So
/// [`load_checkpoint`](crate::persist::load_checkpoint) can also load just the
/// model from it, for evaluation.
///
/// rstorch 1.0.0 loads the model and the optimizer from such a file and ignores
/// the section. Application tensors are the exception: it takes them for tensors
/// of another model and refuses the file, unless told to
/// [allow unexpected ones](LoadOptions::allow_unexpected).
///
/// Models of the `typed` API have separate checkpoint functions, which do not
/// use this type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainState {
    /// Always up to date: every change to `entries` is written to its section.
    envelope: Envelope,
    /// The lines of the section, by key.
    entries: BTreeMap<String, u64>,
}

impl TrainState {
    /// Copy the current state of `model` and `optimizer` to the host.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] for a malformed module walk or a path that cannot
    /// be stored, any error of the optimizer's `save_state`, or a failed
    /// transfer from the device.
    pub fn new(model: &dyn Module, optimizer: &dyn OptimizerState) -> Result<TrainState> {
        const OP: &str = "TrainState::new";
        let mut envelope = Envelope::new();
        optimizer.save_state(model, &mut envelope)?;
        let mut tensors = envelope.tensors().keys();
        if let Some(path) = tensors.find(|path| !reserved_optimizer_path(path)) {
            return Err(Error::invalid_arg(
                OP,
                format!("the optimizer saved a tensor `{path}` outside of `optim.*`"),
            ));
        }
        save_model_state(model, &mut envelope)?;
        reject_app_paths(envelope.tensors().keys().map(String::as_str), OP)?;

        let mut entries = BTreeMap::new();
        for (path, state) in model.rng_states()? {
            check_name(OP, &path)?;
            entries.insert(format!("{MODEL_RNG}{path}"), state);
        }
        model.for_each_param(&mut |path, param| {
            if param.is_frozen() {
                check_name(OP, path)?;
                entries.insert(format!("{FROZEN}{path}"), 1);
            }
            Ok(())
        })?;
        TrainState { envelope, entries }.record()
    }

    /// Add a random generator of the application's, or replace the one of the
    /// same name.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] if `name` is empty or contains `=` or a line break.
    pub fn with_rng(self, name: &str, rng: &Rng) -> Result<TrainState> {
        self.with_entry("TrainState::with_rng", RNG, name, rng.state())
    }

    /// Add a number, such as the epoch or the steps done, or replace the one of
    /// the same name.
    ///
    /// # Errors
    ///
    /// As [`with_rng`](Self::with_rng).
    pub fn with_counter(self, name: &str, value: u64) -> Result<TrainState> {
        self.with_entry("TrainState::with_counter", COUNTER, name, value)
    }

    /// Add a copy of a tensor, or replace the one of the same name. Its autograd
    /// history is not saved.
    ///
    /// # Errors
    ///
    /// As [`with_rng`](Self::with_rng), or a failed transfer from the device.
    pub fn with_tensor(mut self, name: &str, tensor: &Tensor) -> Result<TrainState> {
        check_name("TrainState::with_tensor", name)?;
        let host = HostTensor::from_tensor(tensor)?;
        self.envelope
            .insert_tensor(format!("{APP_TENSOR}{name}"), host);
        self.record()
    }

    fn with_entry(
        mut self,
        op: &'static str,
        prefix: &str,
        name: &str,
        value: u64,
    ) -> Result<TrainState> {
        check_name(op, name)?;
        self.entries.insert(format!("{prefix}{name}"), value);
        self.record()
    }

    /// Write `entries` to the envelope.
    fn record(mut self) -> Result<TrainState> {
        let mut text = format!("version={ENCODING_VERSION}\n");
        for (key, value) in &self.entries {
            let _ = writeln!(text, "{key}={value}");
        }
        self.envelope.set_section(SECTION, text)?;
        Ok(self)
    }

    /// Save to `path`, atomically: an interrupted save leaves the previous file
    /// there.
    ///
    /// # Errors
    ///
    /// As [`Envelope::save`].
    pub fn save(&self, path: impl AsRef<Path>, limits: &Limits) -> Result<()> {
        self.envelope.save(path, limits)
    }

    /// Read a saved state from `path` into host memory.
    ///
    /// A checkpoint put together with [`save_model_state`] and an optimizer's
    /// `save_state` loads as well, though it says nothing about random streams
    /// or frozen parameters. [`restore`](Self::restore) refuses it for a model
    /// that has any.
    ///
    /// # Errors
    ///
    /// As [`Envelope::load`], and [`Error::Persistence`] if the `train_state`
    /// section is malformed or from a later version of the crate.
    pub fn load(path: impl AsRef<Path>, limits: &Limits) -> Result<TrainState> {
        let envelope = Envelope::load(path, limits)?;
        let entries = match envelope.section(SECTION) {
            Some(text) => parse(text)?,
            None => BTreeMap::new(),
        };
        Ok(TrainState { envelope, entries })
    }

    /// Put the saved state into `model` and `optimizer`, which have to be built
    /// as they were for the saved run.
    ///
    /// Parameters end up frozen or not as they were in that run, whatever they
    /// are in `model` now.
    ///
    /// Everything is checked first. On an error, `model`, its random streams and
    /// `optimizer` are as they were before the call. (The walk of a hand-written
    /// [`Module`] must be stable, as that trait asks, and an
    /// [`OptimizerState`] of your own must keep its side of this.)
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] or [`Error::InvalidArg`], naming the path, if a
    /// tensor, random stream or frozen parameter is missing on either side, or a
    /// shape or dtype differs. The same if one of `model`'s parameters is frozen
    /// and the file was not written by [`save`](Self::save), so that it does not
    /// say which ones were. Also any error of the optimizer's `load_state`, or a
    /// failed transfer to the device.
    pub fn restore(
        &self,
        model: &mut dyn Module,
        optimizer: &mut dyn OptimizerState,
    ) -> Result<()> {
        const OP: &str = "TrainState::restore";
        let strict = LoadOptions::strict();
        let current = model.state_dict()?;
        reject_reserved_model_paths(current.paths(), OP)?;
        reject_app_paths(current.paths(), OP)?;
        let values = stage_model_state(&current, model_tensors(&self.envelope, &current), &strict)?;
        let rngs = self
            .entries_under(MODEL_RNG)
            .map(|(path, state)| (path.to_owned(), state))
            .collect();
        check_rng_states(model, &rngs, &strict)?;
        let frozen = self.check_frozen(model)?;
        // Writes nothing, but finds out whether the mutable walk would accept
        // the values, while the optimizer is still untouched.
        load_partial_state_dict(model, &StateDict::new())?;

        optimizer.load_state(model, &self.envelope)?;
        load_partial_state_dict(model, &values)?;
        set_rng_states(model, &rngs);
        visit_all_mut(model, &mut |path, leaf| {
            if let LeafMut::Param(param) = leaf {
                if frozen.contains(path) {
                    param.freeze();
                } else {
                    param.unfreeze();
                }
            }
        });
        Ok(())
    }

    /// The paths that were frozen, all of which `model` has.
    fn check_frozen(&self, model: &dyn Module) -> Result<BTreeSet<&str>> {
        let frozen: BTreeSet<&str> = self.entries_under(FROZEN).map(|(path, _)| path).collect();
        let recorded = self.envelope.section(SECTION).is_some();
        let mut unknown = frozen.clone();
        model.for_each_param(&mut |path, param| {
            unknown.remove(path);
            if param.is_frozen() && !recorded {
                return Err(Error::persistence(format!(
                    "the checkpoint does not record frozen parameters, but `{path}` is frozen; \
                     unfreeze it before restoring, and freeze it afterwards if the saved run \
                     had it frozen"
                )));
            }
            Ok(())
        })?;
        match unknown.first() {
            Some(path) => Err(Error::persistence(format!(
                "the checkpoint has a frozen parameter `{path}`, which this model does not have"
            ))),
            None => Ok(frozen),
        }
    }

    /// The generator saved as `name`, in the state it had.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] if there is none.
    pub fn rng(&self, name: &str) -> Result<Rng> {
        self.entry(RNG, name)
            .map(Rng::from_state)
            .ok_or_else(|| missing("random generator", name))
    }

    /// The counter saved as `name`.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] if there is none.
    pub fn counter(&self, name: &str) -> Result<u64> {
        self.entry(COUNTER, name)
            .ok_or_else(|| missing("counter", name))
    }

    /// The application tensor saved as `name`, on `device`.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] if there is none, or a failed transfer to the
    /// device.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        self.envelope
            .tensor(&format!("{APP_TENSOR}{name}"))
            .ok_or_else(|| missing("application tensor", name))?
            .to_tensor(device)
    }

    fn entry(&self, prefix: &str, name: &str) -> Option<u64> {
        self.entries.get(&format!("{prefix}{name}")).copied()
    }

    fn entries_under<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = (&'a str, u64)> {
        self.entries
            .iter()
            .filter_map(move |(key, &value)| Some((key.strip_prefix(prefix)?, value)))
    }
}

fn missing(what: &str, name: &str) -> Error {
    Error::persistence(format!("the checkpoint has no {what} `{name}`"))
}

/// Names become part of a `key=value` line.
fn check_name(op: &'static str, name: &str) -> Result<()> {
    if name.is_empty() || name.contains(['=', '\n', '\r']) {
        return Err(Error::invalid_arg(
            op,
            format!("{name:?} cannot name a saved value: it is empty or has `=` or a line break"),
        ));
    }
    Ok(())
}

fn reject_app_paths<'a>(mut paths: impl Iterator<Item = &'a str>, op: &'static str) -> Result<()> {
    match paths.find(|path| is_app_tensor(path)) {
        Some(path) => Err(Error::invalid_arg(
            op,
            format!("model path `{path}` conflicts with the application tensors, `{APP_TENSOR}*`"),
        )),
        None => Ok(()),
    }
}

fn parse(text: &str) -> Result<BTreeMap<String, u64>> {
    let mut entries = BTreeMap::new();
    for line in text.lines() {
        let malformed = || Error::persistence(format!("malformed `{SECTION}` line {line:?}"));
        let (key, value) = line.split_once('=').ok_or_else(malformed)?;
        let value = value.parse::<u64>().map_err(|_| malformed())?;
        if entries.insert(key.to_owned(), value).is_some() {
            return Err(Error::persistence(format!(
                "duplicate `{SECTION}` key `{key}`"
            )));
        }
    }
    match entries.remove("version") {
        Some(ENCODING_VERSION) => {}
        version => {
            return Err(Error::persistence(format!(
                "`{SECTION}` section has version {version:?} (this build reads {ENCODING_VERSION})"
            )));
        }
    }
    // Ignoring an entry would resume a run that differs from the saved one.
    let known = |key: &str| {
        [COUNTER, FROZEN, MODEL_RNG, RNG]
            .iter()
            .any(|prefix| key.starts_with(prefix))
    };
    match entries.keys().find(|key| !known(key)) {
        Some(key) => Err(Error::persistence(format!(
            "unknown `{SECTION}` key `{key}`"
        ))),
        None => Ok(entries),
    }
}

#[cfg(test)]
mod tests;
