//! Neural-network modules: [`Module`], [`Forward`], [`Param`], [`Mode`],
//! parameter visitors, model utilities, initializers, [`Sequential`], and the
//! built-in layer types.
//!
//! The dynamic core has five foundational public traits; two of them —
//! [`Module`] and [`Forward`] — live here. The optional `typed` namespace adds
//! compile-time contract traits of its own. Both dynamic traits are object-safe.
//!
//! # Parameters, buffers, and paths
//!
//! A [`Param`] is trainable and optimizer-visited; a plain `Tensor` field
//! declared as a buffer is non-trainable persistent state (`BatchNorm` running
//! statistics). Both are moved by [`ModuleExt::to_device`]/[`ModuleExt::to_dtype`]
//! and both land in [`ModuleExt::state_dict`], so a checkpoint reconstructs a
//! model — only `Param`s count toward [`ModuleExt::num_params`] and receive
//! gradients. [`ModuleExt::for_each_param`] and
//! [`ModuleExt::for_each_param_mut`] hand every `Param` of a model to a closure
//! together with its path. A layer's random stream is neither: it is reached with
//! [`ModuleExt::rng_states`] and saved by
//! [`TrainState`](crate::persist::TrainState). Every leaf is named by the dotted path its walk emits (for
//! example, `fc1.weight` or `blocks.3.attention.q_proj.weight`); those names
//! are the `state_dict` keys.
//!
//! # Replication (EMA, target networks, per-thread inference)
//!
//! [`Param`] is deliberately not `Clone`, so a model holding one is not
//! `Clone` either. The sanctioned way to obtain a second copy is to construct
//! a fresh model of the same shape and load the original's values into it —
//! in memory, no disk:
//!
//! ```
//! # use rstorch::nn::{Module, ModuleExt, Param};
//! # use rstorch::{DType, Device, Tensor};
//! # #[derive(rstorch::Module)]
//! # struct Mlp { w: Param }
//! # impl Mlp {
//! #     fn new(dev: &Device) -> rstorch::Result<Mlp> {
//! #         Ok(Mlp { w: Param::new(Tensor::zeros([2, 2], DType::F32, dev)?) })
//! #     }
//! # }
//! # fn main() -> rstorch::Result<()> {
//! let dev = Device::Cpu;
//! let model = Mlp::new(&dev)?;
//! let mut target = Mlp::new(&dev)?;
//! target.load_state_dict(&model.state_dict()?)?;
//! # Ok(())
//! # }
//! ```
//!
//! Nothing is copied element-wise: values are `Arc`-backed and immutable, so
//! the replica shares storage until either side's parameters are replaced (an
//! optimizer step, another load), which always writes a *new* tensor.
//!
//! An exponential moving average (EMA) of the weights is that replica plus one
//! walk after every optimizer step:
//!
//! ```
//! use rstorch::prelude::*;
//!
//! fn update_ema(ema: &mut dyn Module, model: &dyn Module, decay: f64) -> Result<()> {
//!     let live = model.state_dict()?;
//!     ema.for_each_param_mut(&mut |path, average| {
//!         let kept = average.value().mul_scalar(decay)?;
//!         average.set(kept.add(&live[path].mul_scalar(1.0 - decay)?)?)
//!     })
//! }
//!
//! let (dev, mut rng) = (Device::Cpu, Rng::seed(0));
//! let mut model = Linear::new(2, 1, &dev, &mut rng)?;
//! let mut ema = Linear::new(2, 1, &dev, &mut rng)?;
//! ema.load_state_dict(&model.state_dict()?)?;
//!
//! // Stands in for an optimizer step.
//! model.for_each_param_mut(&mut |_, p| p.set(p.value().add_scalar(1.0)?))?;
//! update_ema(&mut ema, &model, 0.75)?;
//! // The bias went from 0 to 1, and its average a quarter of the way.
//! assert_eq!(ema.bias().unwrap().value().to_vec::<f32>()?, [0.25]);
//! # Ok::<(), rstorch::Error>(())
//! ```
//!
//! Buffers such as `BatchNorm` statistics are averages already, so they are
//! copied rather than averaged. Loading the model's state dict as it is would
//! also overwrite the averaged weights; put those into it first:
//!
//! ```
//! use rstorch::prelude::*;
//!
//! fn copy_buffers(ema: &mut dyn Module, model: &dyn Module) -> Result<()> {
//!     let mut state = model.state_dict()?;
//!     ema.for_each_param(&mut |path, average| {
//!         state.insert(path, average.value().clone())?;
//!         Ok(())
//!     })?;
//!     ema.load_state_dict(&state)
//! }
//!
//! let dev = Device::Cpu;
//! let mut model = BatchNorm2d::new(1, &dev)?;
//! let mut ema = BatchNorm2d::new(1, &dev)?;
//! ema.for_each_param_mut(&mut |_, p| p.set(p.value().full_like(0.5)?))?;
//! // A training pass moves the running mean from 0 towards 10.
//! model.forward(&Tensor::full([1, 1, 2, 2], 10.0, DType::F32, &dev)?, Mode::TRAIN)?;
//!
//! copy_buffers(&mut ema, &model)?;
//! assert_eq!(ema.running_mean().to_vec::<f32>()?, [1.0]);
//! assert_eq!(ema.state_dict()?["weight"].to_vec::<f32>()?, [0.5]);
//! # Ok::<(), rstorch::Error>(())
//! ```
//!
//! # Freezing and fine-tuning
//!
//! [`ModuleExt::freeze`] stops training the parameters whose paths match. To
//! train a new head on a pretrained backbone, freeze everything else:
//!
//! ```
//! use rstorch::prelude::*;
//!
//! #[derive(Module)]
//! struct Classifier {
//!     backbone: Linear,
//!     head: Linear,
//! }
//!
//! let (dev, mut rng) = (Device::Cpu, Rng::seed(0));
//! let mut model = Classifier {
//!     backbone: Linear::new(4, 8, &dev, &mut rng)?, // load its weights here
//!     head: Linear::new(8, 3, &dev, &mut rng)?,
//! };
//! model.freeze(&mut |path| !path.starts_with("head."));
//! assert_eq!(model.num_trainable_params(), 8 * 3 + 3);
//! let before = model.state_dict()?;
//!
//! let x = Tensor::randn([16, 4], DType::F32, &dev, &mut rng)?;
//! let y = Tensor::from_vec((0..16).map(|i| i % 3).collect::<Vec<i64>>(), [16], &dev)?;
//! let mut optimizer = AdamW::new(1e-2, 1e-2);
//! for _ in 0..5 {
//!     // EVAL also keeps dropout and BatchNorm statistics out of the backbone.
//!     let features = model.backbone.forward(&x, Mode::EVAL)?.relu()?;
//!     let loss = model.head.forward(&features, Mode::TRAIN)?.cross_entropy(&y)?;
//!     optimizer.step(&mut model, loss.backward()?)?;
//! }
//!
//! for (path, value) in model.state_dict()?.iter() {
//!     let unchanged = value.to_vec::<f32>()? == before[path].to_vec::<f32>()?;
//!     assert_eq!(unchanged, path.starts_with("backbone."), "{path}");
//! }
//! # Ok::<(), rstorch::Error>(())
//! ```
//!
//! # Loading and conversion are all-or-nothing
//!
//! [`ModuleExt::load_state_dict`], [`ModuleExt::to_device`], and
//! [`ModuleExt::to_dtype`] validate (or convert) the entire walk before
//! swapping anything — the in-memory sibling of
//! [`persist::stage`](crate::persist::stage). A rejected load or a failed
//! conversion leaves the model exactly as it was, because a half-loaded model
//! that silently produces wrong results is the failure mode they exist to
//! prevent. Every rejection names the offending path.

mod activation;
mod attention;
mod conv;
mod dropout;
mod embedding;
pub mod init;
mod linear;
mod mode;
mod norm;
pub(crate) mod param;
mod pool;
mod recurrent;
mod sequential;
pub(crate) mod slots;
pub(crate) mod util;
pub(crate) mod visit;

pub use activation::{Gelu, GeluTanh, Relu};
pub use attention::{AttentionInput, MultiHeadAttention, scaled_dot_product_attention};
// The head axis motion, shared with the typed attention wrapper
// (`typed::nn::attention`), which splits and merges heads identically.
pub(crate) use attention::attention_with;
#[cfg(feature = "typed")]
pub(crate) use attention::{merge_heads, split_heads};
pub use conv::Conv2d;
pub use dropout::Dropout;
pub use embedding::Embedding;
pub use linear::Linear;
// Shared with the typed `Linear` (`typed::nn::linear`), whose `Debug` line is
// this one.
#[cfg(feature = "typed")]
pub(crate) use linear::debug_linear;
pub use mode::Mode;
pub use norm::{BatchNorm2d, LayerNorm, RMSNorm};
pub use pool::{AvgPool2d, Flatten, Identity, MaxPool2d};
// Shared with the typed normalization wrappers (`typed::nn::norm`), the only
// consumers outside `nn::norm` itself and the table of operations under test.
#[cfg(any(test, feature = "typed"))]
pub(crate) use norm::{batch_norm2d_forward, layer_norm_forward, rms_norm_forward};
#[cfg(feature = "typed")]
pub(crate) use norm::{check_eps, check_momentum, check_normalized_shape, check_suffix};
pub use param::Param;
pub use recurrent::{
    Gru, GruCell, Lstm, LstmCell, LstmState, RecurrentConfig, RecurrentInput, Rnn, RnnCell,
};
pub use sequential::Sequential;
// Model-level utilities, discoverable as methods via `ModuleExt`.
pub(crate) use util::load_partial_state_dict;
pub use util::{ModuleExt, StateDict};
pub use visit::{Visitor, VisitorMut};

use crate::error::Result;
use crate::tensor::Tensor;

/// A module is anything with parameters to visit.
///
/// The two methods are symmetric — read-only and mutable walks over the
/// module's own [`Param`]s and child modules, emitting dotted parameter
/// paths. `#[derive(Module)]` (the `rstorch-derive` crate) writes both;
/// the derive is **loud by default** — every non-whitelisted field must be a
/// child `Module` or bear `#[module(skip)]`, so a silently unvisited (and
/// therefore untrained) parameter is a compile error unless the caller has
/// explicitly opted that field out with `skip`.
///
/// A safe implementation must emit each parameter or buffer exactly once from
/// both walks, under the same dotted path and leaf kind. The model utilities
/// validate this contract before mutating state, but the trait itself remains
/// safe so custom implementations can report malformed walks as ordinary
/// errors rather than creating undefined behavior. The same holds for a random
/// stream emitted with [`Visitor::rng`].
///
/// Both walks must also be *stable*: called again with nothing changed in
/// between, they emit the same leaves under the same paths. An optimizer step
/// walks a module mutably twice, once to check it against the validated plan and
/// once to update it. A `visit_mut` that changes between those two calls is
/// reported as an error, but parameters it had already reached stay updated.
///
/// `visit_mut` must also be *complete while it runs*. A visitor changes what it
/// is handed (values, stream states, frozen flags), and the rest of that walk
/// has to reach every other field regardless, each at its place in memory. So
/// let nothing that a walk emits decide what it emits or under which name.
/// Restoring a [`TrainState`](crate::persist::TrainState) is all or nothing only
/// for such a module. One that breaks this is refused where that shows, or
/// panics if its walk cannot cope with a mix of old and new values.
///
/// Object-safe: `&dyn Module` drives the model-level utilities and, via
/// stable dyn upcasting (Rust 1.86), the crate-private `Sequential` layer.
pub trait Module {
    /// Walk parameters read-only (see [`Visitor`]).
    fn visit(&self, visitor: &mut Visitor);

    /// Walk parameters mutably (see [`VisitorMut`]).
    fn visit_mut(&mut self, visitor: &mut VisitorMut);
}

/// A module that maps an `Input` to an [`Output`](Forward::Output) under a
/// [`Mode`).
///
/// `&mut self` allows stateful layers to update their own state, such as a
/// dropout RNG or `BatchNorm` running statistics.
///
/// # Why `Input` is a type parameter
///
/// `Mode` carries layer behavior and parameter recording. A layer that needs
/// additional per-call data puts it in `Input`; for example,
/// `MultiHeadAttention` takes an input containing an optional mask.
///
/// `Input` defaults to [`Tensor`], so the single-tensor spelling
/// `impl Forward for Relu` is unchanged. A trait object must still name the
/// associated type, so the tensor-to-tensor object is spelled
/// `dyn Forward<Tensor, Output = Tensor>`.
///
/// # What this is not
///
/// It does not produce a heterogeneous [`Sequential`] where some layers take a
/// mask and others do not: every member of one `Sequential<I>` shares `I`. A
/// context-carrying model destructures at the top and calls its inner layers
/// with tensors. The win is that multi-input layers live *inside* the trait
/// system and that user context has a statically checked home.
pub trait Forward<Input = Tensor> {
    /// What the forward pass produces. `Tensor` for every layer in the crate's
    /// own zoo; a tuple or a struct for a layer that returns more than one
    /// value.
    type Output;

    /// Run the forward pass.
    ///
    /// `mode` selects layer behavior and whether parameter access returns
    /// traced leaves. It is not a global no-grad switch: operations can still
    /// propagate an existing input graph, and layers without parameters (such
    /// as [`Dropout`]) follow the input's tracing state.
    ///
    /// # Errors
    ///
    /// Implementation-defined: propagates whatever error the layer's own
    /// tensor ops return, typically a shape or dtype mismatch against `input`.
    fn forward(&mut self, input: &Input, mode: Mode) -> Result<Self::Output>;
}
