//! [`TrainState`]: everything a training run needs to continue, in one file.
//!
//! The file is an ordinary [`Envelope`]: the model's tensors under their paths
//! and the optimizer's `optim.*` tensors and `optimizer` section. What this
//! module adds goes next to them:
//!
//! - tensors whose name starts with `@`, which no path of the model may:
//!   `@app.<name>` for the application's, `@optim.<name>` for what an optimizer
//!   keeps beyond `optim.*`; and
//! - the `train_state` section, `key=value` lines like the optimizer's:
//!
//! ```text
//! version=1
//! counter.epoch=3
//! frozen.backbone.weight=1
//! model_rng.dropout.rng=1234
//! rng.sampler=5678
//! ```
//!
//! The section is always there. It tells a file of this kind from other
//! envelopes, where `@` means nothing, and without a `frozen` line it says that
//! no parameter was frozen. What an envelope of another origin does not say is
//! recorded as `frozen_unknown=1`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use crate::device::Device;
use crate::error::{Error, Result};
use crate::nn::param::ParamSnapshot;
use crate::nn::util::check_rng_states;
use crate::nn::visit::{Leaf, LeafMut, visit_all, visit_all_mut, visit_rngs, visit_rngs_mut};
use crate::nn::{Module, ModuleExt, Param, StateDict, load_partial_state_dict};
use crate::optim::{Adam, Sgd};
use crate::persist::{
    Envelope, HostTensor, Limits, LoadOptions, model_tensors, reject_reserved_model_paths,
    save_model_state, stage_model_state,
};
use crate::rng::Rng;
use crate::tensor::Tensor;

const SECTION: &str = "train_state";
/// Version of the section's text, apart from the envelope's own.
const ENCODING_VERSION: u64 = 1;
/// The first character of every tensor that is neither the model's nor under
/// `optim.`. It cannot start a Rust field name, so no derived module has such a
/// path.
pub(super) const RESERVED: char = '@';
const APP_TENSOR: &str = "@app.";
const OPTIM_TENSOR: &str = "@optim.";

const COUNTER: &str = "counter.";
const FROZEN: &str = "frozen.";
const FROZEN_UNKNOWN: &str = "frozen_unknown";
const MODEL_RNG: &str = "model_rng.";
const RNG: &str = "rng.";

/// Whether `envelope` is the file of a [`TrainState`], where a tensor that starts
/// with `@` has an owner other than the model. Anywhere else such a name means
/// nothing special, even next to a section that only has the same name.
pub(super) fn is_training_file(envelope: &Envelope) -> bool {
    envelope
        .section(SECTION)
        .is_some_and(|text| parse(text).is_ok())
}

/// Refuse a model with one of `paths` that `envelope` reserves, before its
/// tensors go in or come out.
pub(crate) fn reject_reserved_names<'a>(
    envelope: &Envelope,
    mut paths: impl Iterator<Item = &'a str>,
    op: &'static str,
) -> Result<()> {
    match paths.find(|path| path.starts_with(RESERVED)) {
        Some(path) if is_training_file(envelope) => Err(reserved_path(path, op)),
        _ => Ok(()),
    }
}

fn reserved_path(path: &str, op: &'static str) -> Error {
    Error::invalid_arg(
        op,
        format!(
            "model path `{path}` starts with `{RESERVED}`, which the files of `TrainState` reserve"
        ),
    )
}

/// An optimizer whose state a [`TrainState`] can save and restore.
///
/// [`Sgd`] and [`Adam`], which [`AdamW::new`](crate::optim::AdamW::new) returns
/// too, are. Implement it for an optimizer of your own (as
/// `examples/custom_optimizer.rs` does), or for an enum that chooses between
/// several.
///
/// # What to write
///
/// Put tensors under `optim.` or `@optim.` and everything else into a section.
/// Check on loading that the file is yours, since it may come from a run with
/// another optimizer: write a kind and a version, and refuse any other. Save the
/// hyperparameters too, or a resumed run uses those it was built with.
///
/// # Wrapping another optimizer
///
/// `Sgd` and `Adam` own the `optimizer` section and refuse any `optim.*` tensor
/// they do not know. So an optimizer that builds on one of them keeps its own
/// tensors under `@optim.`, where they never look, and anything else in a
/// section with a name of its own:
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
///         // Spelled like this it also refuses a model that `adam` did not train.
///         OptimizerState::save_state(&self.adam, model, envelope)?;
///         envelope.insert_tensor("@optim.average", HostTensor::from_tensor(&self.average)?);
///         Ok(())
///     }
///
///     fn load_state(&mut self, model: &dyn Module, envelope: &Envelope) -> Result<()> {
///         let average = envelope
///             .tensor("@optim.average")
///             .ok_or_else(|| Error::persistence("no `@optim.average`"))?
///             .to_tensor(&self.average.device())?;
///         if average.dims() != self.average.dims() {
///             return Err(Error::persistence("`@optim.average` has another shape"));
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
    /// Tensors go under `optim.` or `@optim.`, neither of which a model may use,
    /// and everything else into the `optimizer` section, or another one but
    /// `train_state`. [`TrainState::new`] refuses anything else.
    ///
    /// # Errors
    ///
    /// Implementation-defined. `Sgd` and `Adam` refuse a `model` that lacks a
    /// parameter they have state for, which their own `save_state` methods leave
    /// out.
    fn save_state(&self, model: &dyn Module, envelope: &mut Envelope) -> Result<()>;

    /// Replace this optimizer's state by what
    /// [`save_state`](Self::save_state) wrote.
    ///
    /// All or nothing: check everything first, and on an error leave the state
    /// as it was. Nobody else can: [`TrainState::restore`] puts the model back
    /// when this fails, but not the optimizer.
    ///
    /// When `restore` calls this, `model` is completely restored: it holds the
    /// saved values, streams and frozen flags, on the devices it was on before.
    /// `envelope` is the whole file, other tensors and sections included. Each
    /// `Param` still has the identity it had before the call, by which
    /// [`Grads::wrt`](crate::Grads::wrt) finds its gradient, and not the one in
    /// the saved run, so keep state by path or build it anew here. This is the
    /// last step: if it returns `Ok`, so does `restore`.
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
                self.engine.check_trained(model)?;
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
/// one, bit for bit on the CPU with a given build and thread count. Metal adds
/// up some gradients in an order that varies, so there two runs drift apart
/// whether or not one was interrupted.
///
/// What is code has to be the same again: see below. A
/// [`DataLoader`](crate::data::DataLoader) has no state of its own. Save the
/// epoch and the number of batches done as counters, and continue with
/// [`batches_from`](crate::data::DataLoader::batches_from).
///
/// # What makes a resume inexact
///
/// Nothing reports these. About the program that saves:
///
/// - An [`Rng`] in a layer of your own whose field is marked `#[module(skip)]`,
///   which was the only way to have one before. Mark it `#[module(rng)]`
///   instead, or add it with [`with_rng`](Self::with_rng).
/// - Saving in the middle of accumulating gradients. [`Grads`](crate::Grads) are
///   not saved, so save between two optimizer steps.
/// - A generator, tensor or counter of the application that was not added.
///
/// About the program that restores, whose configuration is not in the file:
///
/// - Other optimizer groups, another positive dropout probability, another
///   activation, other data or other seeds for it.
/// - A parameter that became a buffer of the same path and shape, or the
///   reverse.
/// - Parameters and [traced](Tensor::traced) inputs created in another order, if
///   the run uses [`Grads::clip_norm`](crate::Grads::clip_norm), whose sum is
///   taken in that order. Replacing a `Param` in the middle of the saved run, instead of its
///   value with [`Param::set`](crate::nn::Param::set), and building layers on
///   several threads at once change the order as well.
///
/// About memory layout: a restored tensor is always dense. If the model held a
/// transposed or narrowed view, that makes no difference to the CPU kernels
/// (`tests/layout.rs` compares them), with one exception. An F32 or F64 `matmul`
/// with at most five rows or columns picks its kernel by layout. The
/// `accelerate` feature makes no promise at all. Parameters are dense after
/// their first update, so this concerns buffers, frozen parameters and tensors
/// carried between steps. Restoring a state once before the first step makes
/// everything in the model dense from the start.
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
/// It is an [`Envelope`] with one more section, `train_state`. Tensors of the
/// application are named `@app.<name>`, and an optimizer may add
/// `@optim.<name>`. So no path of the model may start with `@`.
/// [`load_checkpoint`](crate::persist::load_checkpoint) can also load just the
/// model from the file, for evaluation.
///
/// rstorch 1.0.0 loads the model and the optimizer from such a file and ignores
/// the section. Tensors with an `@` are the exception: it takes them for tensors
/// of another model and refuses to load the model, unless told to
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
    /// [`Error::InvalidArg`] for a malformed module walk, a path that cannot be
    /// stored, such as one that starts with `@`, or an optimizer with state for
    /// parameters that `model` does not have or has converted since. Any error of the optimizer's
    /// `save_state`, or a failed transfer from the device.
    pub fn new(model: &dyn Module, optimizer: &dyn OptimizerState) -> Result<TrainState> {
        const OP: &str = "TrainState::new";
        let state = model.state_dict()?;
        reject_reserved_paths(state.paths(), OP)?;
        let mut envelope = Envelope::new();
        optimizer.save_state(model, &mut envelope)?;
        let mut tensors = envelope.tensors().keys();
        if let Some(path) = tensors.find(|path| !is_optimizer_tensor(path)) {
            return Err(Error::invalid_arg(
                OP,
                format!(
                    "the optimizer saved a tensor `{path}` outside of `optim.*` and `@optim.*`"
                ),
            ));
        }
        if envelope.section(SECTION).is_some() {
            return Err(Error::invalid_arg(
                OP,
                format!("the optimizer saved a section `{SECTION}`, which is reserved"),
            ));
        }
        save_model_state(model, &mut envelope)?;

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
    /// that has any. Extending or saving the loaded state does not change that:
    /// it stays unknown which parameters were frozen.
    ///
    /// # Errors
    ///
    /// As [`Envelope::load`], and [`Error::Persistence`] if the `train_state`
    /// section is malformed or from a later version of the crate, or if a
    /// tensor starts with `@` that such a file cannot have.
    pub fn load(path: impl AsRef<Path>, limits: &Limits) -> Result<TrainState> {
        let envelope = Envelope::load(path, limits)?;
        let section = envelope.section(SECTION);
        let is_known = |path: &str| {
            let name = path.strip_prefix(APP_TENSOR);
            name.or_else(|| path.strip_prefix(OPTIM_TENSOR))
                .is_some_and(is_valid_name)
        };
        let mut reserved = envelope
            .tensors()
            .keys()
            .filter(|path| path.starts_with(RESERVED));
        if let Some(path) = reserved.find(|path| section.is_none() || !is_known(path)) {
            return Err(Error::persistence(format!(
                "unexpected tensor `{path}` in file: names with `{RESERVED}` are only for \
                 `{APP_TENSOR}<name>` and `{OPTIM_TENSOR}<name>` next to a `{SECTION}` section"
            )));
        }
        match section {
            Some(text) => {
                let entries = parse(text)?;
                Ok(TrainState { envelope, entries })
            }
            None => {
                let entries = BTreeMap::from([(FROZEN_UNKNOWN.to_owned(), 1)]);
                TrainState { envelope, entries }.record()
            }
        }
    }

    /// Put the saved state into `model` and `optimizer`, which have to be built
    /// as they were for the saved run.
    ///
    /// Parameters end up frozen or not as they were in that run, whatever they
    /// are in `model` now.
    ///
    /// On an error, `model` and `optimizer` are as they were before the call,
    /// down to the tensors that [`Param::get`](crate::nn::Param::get) returns.
    /// Almost everything is checked before the first change. What can fail later
    /// is the optimizer's `load_state`, after which the model is put back. Two
    /// things are not covered. An [`OptimizerState`] of your own that fails
    /// halfway through changing itself stays that way. And a panic, in its code
    /// or in the walk of a hand-written [`Module`], leaves the model with some
    /// or all of the saved values.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] or [`Error::InvalidArg`], naming the path, if a
    /// tensor, random stream or frozen parameter is missing on either side, or a
    /// shape or dtype differs. The same if one of `model`'s parameters is frozen
    /// and the file does not say which ones were, because a `TrainState` did not
    /// write it. Also any error of the optimizer's `load_state`, or a failed
    /// transfer to the device.
    pub fn restore(
        &self,
        model: &mut dyn Module,
        optimizer: &mut dyn OptimizerState,
    ) -> Result<()> {
        const OP: &str = "TrainState::restore";
        let strict = LoadOptions::strict();
        let current = model.state_dict()?;
        reject_reserved_model_paths(current.paths(), OP)?;
        reject_reserved_paths(current.paths(), OP)?;
        let values = stage_model_state(&current, model_tensors(&self.envelope), &strict)?;
        let rngs = self
            .entries_under(MODEL_RNG)
            .map(|(path, state)| (path.to_owned(), state))
            .collect();
        check_rng_states(model, &rngs, &strict)?;
        let frozen = self.check_frozen(model)?;
        // Compares the two walks of the tensors, as `check_rng_states` did for
        // the streams. Writes nothing.
        load_partial_state_dict(model, &StateDict::new())?;

        // Nothing was written so far, and only two things can fail from here:
        // the saved values change what the model's walk emits, or the optimizer
        // refuses its state. It comes last, because only it cannot be put back.
        // That also lets it check its state against the parameters as they were
        // saved, frozen or not.
        let slots = Slots::of(model, &values, &rngs, &frozen);
        let restored = slots
            .load(model)
            .and_then(|()| optimizer.load_state(model, &self.envelope));
        if restored.is_err() {
            slots.put_back(model);
        }
        restored
    }

    /// The paths that were frozen, all of which `model` has.
    fn check_frozen(&self, model: &dyn Module) -> Result<BTreeSet<&str>> {
        let frozen: BTreeSet<&str> = self.entries_under(FROZEN).map(|(path, _)| path).collect();
        let is_unknown = self.entries.contains_key(FROZEN_UNKNOWN);
        let mut absent = frozen.clone();
        model.for_each_param(&mut |path, param| {
            absent.remove(path);
            if param.is_frozen() && is_unknown {
                return Err(Error::persistence(format!(
                    "the checkpoint does not record frozen parameters, but `{path}` is frozen; \
                     unfreeze it before restoring, and freeze it afterwards if the saved run \
                     had it frozen"
                )));
            }
            Ok(())
        })?;
        match absent.first() {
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

/// Every place in a model that [`TrainState::restore`] writes to, with what goes
/// there and what was there before.
///
/// They are found by path once, before the first write, and by the address of
/// the field from then on. A hand-written module may name its leaves by a value,
/// stream state or frozen flag it holds, so its paths can mean something else
/// halfway through.
struct Slots<'a> {
    params: HashMap<usize, (&'a Tensor, bool, ParamSnapshot)>,
    buffers: HashMap<usize, (&'a Tensor, Tensor)>,
    rngs: HashMap<usize, (Rng, Rng)>,
    /// The path and address of every leaf and stream, in walk order.
    walk: Vec<(String, usize)>,
}

fn address<T>(field: &T) -> usize {
    std::ptr::from_ref(field) as usize
}

impl<'a> Slots<'a> {
    /// `values` and `rngs` must have every path of `model`.
    fn of(
        model: &dyn Module,
        values: &'a StateDict,
        rngs: &BTreeMap<String, u64>,
        frozen: &BTreeSet<&str>,
    ) -> Slots<'a> {
        let mut slots = Slots {
            params: HashMap::new(),
            buffers: HashMap::new(),
            rngs: HashMap::new(),
            walk: walk(model),
        };
        visit_all(model, &mut |path, leaf| match leaf {
            Leaf::Param(p) => {
                let slot = (&values[path], frozen.contains(path), p.snapshot());
                slots.params.insert(address(p), slot);
            }
            Leaf::Buffer(t) => {
                slots.buffers.insert(address(t), (&values[path], t.clone()));
            }
        });
        visit_rngs(model, &mut |path, rng| {
            let slot = (Rng::from_state(rngs[path]), rng.clone());
            slots.rngs.insert(address(rng), slot);
        });
        slots
    }

    /// Write the new contents. On an error some of them stay.
    fn load(&self, model: &mut dyn Module) -> Result<()> {
        let mut failure = None;
        let reached_all = self.write(model, &mut |slot| match slot {
            Slot::Param(param, (value, frozen, _)) => {
                failure = failure.take().or(param.set((*value).clone()).err());
                if *frozen {
                    param.freeze();
                } else {
                    param.unfreeze();
                }
            }
            Slot::Buffer(buffer, (value, _)) => *buffer = (*value).clone(),
            Slot::Rng(rng, (state, _)) => *rng = state.clone(),
        });
        if let Some(error) = failure {
            return Err(error);
        }
        if reached_all && walk(model) == self.walk {
            return Ok(());
        }
        Err(Error::invalid_arg(
            "TrainState::restore",
            "the leaves of the module or their paths depend on what it holds; build it with \
             the values, streams and frozen parameters that decide them as in the saved run",
        ))
    }

    /// Write the old contents, whatever `model` holds now.
    fn put_back(&self, model: &mut dyn Module) {
        self.write(model, &mut |slot| match slot {
            Slot::Param(param, (_, _, before)) => param.put_back(before),
            Slot::Buffer(buffer, (_, before)) => *buffer = before.clone(),
            Slot::Rng(rng, (_, before)) => *rng = before.clone(),
        });
    }

    /// Give every slot to `f`, and return whether all of them were found.
    fn write(&self, model: &mut dyn Module, f: &mut dyn FnMut(Slot<'_>)) -> bool {
        let count = self.params.len() + self.buffers.len() + self.rngs.len();
        let mut reached = HashSet::new();
        // A walk that depends on what the module holds may miss a slot in the
        // first pass, which has settled it for the second.
        for _ in 0..2 {
            visit_all_mut(model, &mut |_, leaf| match leaf {
                LeafMut::Param(param) => {
                    if let Some(slot) = self.params.get(&address(param)) {
                        reached.insert(address(param));
                        f(Slot::Param(param, slot));
                    }
                }
                LeafMut::Buffer(buffer) => {
                    if let Some(slot) = self.buffers.get(&address(buffer)) {
                        reached.insert(address(buffer));
                        f(Slot::Buffer(buffer, slot));
                    }
                }
            });
            visit_rngs_mut(model, &mut |_, rng| {
                if let Some(slot) = self.rngs.get(&address(rng)) {
                    reached.insert(address(rng));
                    f(Slot::Rng(rng, slot));
                }
            });
            if reached.len() == count {
                return true;
            }
        }
        false
    }
}

/// One place of [`Slots`], and what is known about it.
enum Slot<'a> {
    Param(&'a mut Param, &'a (&'a Tensor, bool, ParamSnapshot)),
    Buffer(&'a mut Tensor, &'a (&'a Tensor, Tensor)),
    Rng(&'a mut Rng, &'a (Rng, Rng)),
}

fn walk(model: &dyn Module) -> Vec<(String, usize)> {
    let mut walk = Vec::new();
    visit_all(model, &mut |path, leaf| {
        let address = match leaf {
            Leaf::Param(p) => address(p),
            Leaf::Buffer(t) => address(t),
        };
        walk.push((path.to_owned(), address));
    });
    visit_rngs(model, &mut |path, rng| {
        walk.push((path.to_owned(), address(rng)));
    });
    walk
}

/// Names become part of a `key=value` line, and nobody can ask for an empty one.
fn is_valid_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['=', '\n', '\r'])
}

fn check_name(op: &'static str, name: &str) -> Result<()> {
    if is_valid_name(name) {
        return Ok(());
    }
    Err(Error::invalid_arg(
        op,
        format!("{name:?} cannot name a saved value: it is empty or has `=` or a line break"),
    ))
}

fn is_optimizer_tensor(path: &str) -> bool {
    let name = path.strip_prefix("optim.");
    name.or_else(|| path.strip_prefix(OPTIM_TENSOR))
        .is_some_and(is_valid_name)
}

fn reject_reserved_paths<'a>(
    mut paths: impl Iterator<Item = &'a str>,
    op: &'static str,
) -> Result<()> {
    match paths.find(|path| path.starts_with(RESERVED)) {
        Some(path) => Err(reserved_path(path, op)),
        None => Ok(()),
    }
}

/// Reads what [`TrainState::record`] writes, and refuses everything else:
/// ignoring an entry would resume a run that differs from the saved one.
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
    let is_known = |key: &str, value: u64| {
        let named = |prefix| key.strip_prefix(prefix).is_some_and(is_valid_name);
        if key == FROZEN_UNKNOWN || named(FROZEN) {
            return value == 1;
        }
        named(COUNTER) || named(MODEL_RNG) || named(RNG)
    };
    if let Some((key, value)) = entries.iter().find(|&(key, &value)| !is_known(key, value)) {
        return Err(Error::persistence(format!(
            "unknown `{SECTION}` entry `{key}={value}`"
        )));
    }
    let has_frozen = entries.keys().any(|key| key.starts_with(FROZEN));
    if has_frozen && entries.contains_key(FROZEN_UNKNOWN) {
        return Err(Error::persistence(format!(
            "`{SECTION}` section has frozen parameters and says they are unknown"
        )));
    }
    Ok(entries)
}

#[cfg(test)]
mod tests;
