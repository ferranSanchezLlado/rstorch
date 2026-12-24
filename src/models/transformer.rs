//! A config-driven decoder-only transformer with incremental KV caching.

use std::collections::{BTreeMap, HashSet};
use std::ops::ControlFlow;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::models::cache::{CacheStep, KvCache};
use crate::models::generate::{GenerateOptions, generate_tokens};
use crate::nn::{
    Dropout, Embedding, Forward, LayerNorm, Linear, Mode, MultiHeadAttention, attention_with, init,
};
use crate::persist::{Envelope, Limits, reserved_optimizer_path};
use crate::rng::Rng;
use crate::tensor::Tensor;

/// The standard deviation of new embedding tables when the output is tied.
const TIED_EMBEDDING_STD: f64 = 0.02;

/// The function between the two linear maps of a feed-forward block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Activation {
    /// The exact GELU, [`Tensor::gelu`].
    #[default]
    Gelu,
    /// Its `tanh` approximation, [`Tensor::gelu_tanh`], which GPT-2 uses.
    GeluTanh,
}

impl Activation {
    /// The spelling in a checkpoint's config section.
    fn name(self) -> &'static str {
        match self {
            Activation::Gelu => "gelu",
            Activation::GeluTanh => "gelu_tanh",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        [Activation::Gelu, Activation::GeluTanh]
            .into_iter()
            .find(|activation| activation.name() == name)
    }

    fn apply(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Activation::Gelu => x.gelu(),
            Activation::GeluTanh => x.gelu_tanh(),
        }
    }
}

/// An `f64` by its bits, because [`TransformerConfig`] is `Eq`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Probability(u64);

impl Probability {
    fn new(p: f64) -> Self {
        // Adding zero turns `-0.0` into the default, `0.0`.
        Self((p + 0.0).to_bits())
    }

    fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

impl std::fmt::Debug for Probability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.get().fmt(f)
    }
}

/// The architecture of a [`DecoderTransformer`]: its dimensions, and options
/// whose defaults are the model as it was in 1.0.
///
/// The complete value is stored in every model checkpoint, so loading a
/// checkpoint reconstructs the model without a separately supplied
/// architecture definition.
///
/// `#[non_exhaustive]`: the knob set is crate-owned and may grow in a minor
/// release, so build a config with [`TransformerConfig::new`] and the `with_*`
/// setters rather than a struct literal. That is what keeps a later field
/// addition non-breaking — a new field arrives with its own `with_*` setter
/// and a default, and existing builder chains keep compiling untouched.
///
/// # Checkpoint compatibility
///
/// A model whose options all have their defaults is saved as a version 1
/// config, which rstorch 1.0.0 can load. Any other is saved as version 2, which
/// lists the options that differ. In 1.0.0,
/// [`load_checkpoint`](DecoderTransformer::load_checkpoint) refuses that version,
/// and in this release it refuses an option it does not know, so it never gives
/// a different architecture than the checkpoint was saved from.
///
/// That is a property of this one loader. The generic
/// [`persist::load_checkpoint`](crate::persist::load_checkpoint) and
/// [`persist::load_model_state`](crate::persist::load_model_state) load weights
/// into whatever model they are given and do not look at the config. They notice
/// an option that changes which tensors there are, but not another activation or
/// dropout probability.
///
/// # Examples
///
/// ```
/// use rstorch::models::TransformerConfig;
///
/// let config = TransformerConfig::new(16, 8, 4, 2, 1).with_num_layers(2);
/// assert_eq!(config.num_layers(), 2);
/// assert_eq!(config.feed_forward_dim(), 16); // 4 * embed_dim, the default
/// ```
///
/// The architecture of GPT-2, whose weights
/// [`load_gpt2`](DecoderTransformer::load_gpt2) reads:
///
/// ```
/// use rstorch::models::{Activation, TransformerConfig};
///
/// let gpt2 = TransformerConfig::new(50257, 1024, 768, 12, 12)
///     .with_attention_bias(true)
///     .with_tied_output(true)
///     .with_activation(Activation::GeluTanh)
///     .with_embedding_dropout(0.1)
///     .with_attention_dropout(0.1)
///     .with_residual_dropout(0.1);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TransformerConfig {
    /// Number of tokens in the vocabulary.
    vocab_size: usize,
    /// Longest sequence accepted by the learned positional embedding.
    max_seq_len: usize,
    /// Width of each token representation.
    embed_dim: usize,
    /// Number of attention heads in each block.
    num_heads: usize,
    /// Number of decoder blocks.
    num_layers: usize,
    /// Width of each block's feed-forward hidden layer.
    feed_forward_dim: usize,
    /// Whether the four attention projections have biases.
    attention_bias: bool,
    /// Whether the token embedding doubles as the output projection.
    tied_output: bool,
    /// Whether a separate output projection has a bias.
    output_bias: bool,
    /// The feed-forward activation.
    activation: Activation,
    /// Dropout on the sum of the token and position embeddings.
    embedding_dropout: Probability,
    /// Dropout on the attention weights.
    attention_dropout: Probability,
    /// Dropout on what each attention and feed-forward layer adds.
    residual_dropout: Probability,
}

impl TransformerConfig {
    /// Assemble a config from the five dimensions that have no defensible
    /// default. `feed_forward_dim` defaults to `4 * embed_dim` — the standard
    /// convention — and is overridable with
    /// [`with_feed_forward_dim`](TransformerConfig::with_feed_forward_dim).
    ///
    /// That default exists to close a specific hazard, not for brevity: with
    /// all six dimensions positional and the same type, transposing
    /// `embed_dim` and `feed_forward_dim` at a call site compiles, and
    /// `validate` — which only checks
    /// non-zero and `embed_dim % num_heads == 0` — accepts the swap whenever
    /// the new `embed_dim` still happens to divide evenly, silently training
    /// and checkpointing the wrong architecture. Removing the field from the
    /// positional list removes the transposition. `num_heads` and
    /// `num_layers` stay required and adjacent (transposing *them* is usually
    /// invisible because the two are often equal, but neither has a default a
    /// caller would want silently applied) — an omitted dimension is a
    /// missing-argument compile error, which is the failure mode this
    /// signature is designed to convert transpositions into.
    ///
    /// Infallible: the dimensions are checked where they are used, by
    /// [`DecoderTransformer::new`] and by `decode`.
    /// The `4 * embed_dim` default saturates rather than overflowing, so a
    /// nonsense `embed_dim` — from a corrupt checkpoint, say — still reaches
    /// that validation instead of panicking here in a debug build.
    #[must_use]
    pub fn new(
        vocab_size: usize,
        max_seq_len: usize,
        embed_dim: usize,
        num_heads: usize,
        num_layers: usize,
    ) -> Self {
        Self {
            vocab_size,
            max_seq_len,
            embed_dim,
            num_heads,
            num_layers,
            feed_forward_dim: embed_dim.saturating_mul(4),
            attention_bias: false,
            tied_output: false,
            output_bias: true,
            activation: Activation::default(),
            embedding_dropout: Probability::default(),
            attention_dropout: Probability::default(),
            residual_dropout: Probability::default(),
        }
    }

    /// Number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Longest sequence accepted by the learned positional embedding.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Width of each token representation.
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    /// Number of attention heads in each block.
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Number of decoder blocks.
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Width of each block's feed-forward hidden layer.
    pub fn feed_forward_dim(&self) -> usize {
        self.feed_forward_dim
    }

    /// Whether the query, key, value and output projections of each attention
    /// layer have biases. `false` by default.
    pub fn attention_bias(&self) -> bool {
        self.attention_bias
    }

    /// Whether the output logits are computed with the token embedding table.
    /// `false` by default. See [`with_tied_output`](Self::with_tied_output).
    pub fn tied_output(&self) -> bool {
        self.tied_output
    }

    /// Whether an output layer that is not tied has a bias. `true` by default.
    pub fn output_bias(&self) -> bool {
        self.output_bias
    }

    /// The feed-forward activation. [`Activation::Gelu`] by default.
    pub fn activation(&self) -> Activation {
        self.activation
    }

    /// Dropout probability on the sum of the token and position embeddings.
    /// `0.0` by default.
    pub fn embedding_dropout(&self) -> f64 {
        self.embedding_dropout.get()
    }

    /// Dropout probability on the attention weights. `0.0` by default.
    pub fn attention_dropout(&self) -> f64 {
        self.attention_dropout.get()
    }

    /// Dropout probability on the output of each attention and feed-forward
    /// layer, before it is added to its input. `0.0` by default.
    pub fn residual_dropout(&self) -> f64 {
        self.residual_dropout.get()
    }

    /// Replace the vocabulary size.
    #[must_use]
    pub fn with_vocab_size(mut self, vocab_size: usize) -> Self {
        self.vocab_size = vocab_size;
        self
    }

    /// Replace the longest accepted sequence length.
    #[must_use]
    pub fn with_max_seq_len(mut self, max_seq_len: usize) -> Self {
        self.max_seq_len = max_seq_len;
        self
    }

    /// Replace the token representation width.
    #[must_use]
    pub fn with_embed_dim(mut self, embed_dim: usize) -> Self {
        self.embed_dim = embed_dim;
        self
    }

    /// Replace the per-block attention head count.
    #[must_use]
    pub fn with_num_heads(mut self, num_heads: usize) -> Self {
        self.num_heads = num_heads;
        self
    }

    /// Replace the decoder block count.
    #[must_use]
    pub fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Replace the feed-forward hidden width.
    #[must_use]
    pub fn with_feed_forward_dim(mut self, feed_forward_dim: usize) -> Self {
        self.feed_forward_dim = feed_forward_dim;
        self
    }

    /// Give the four projections of each attention layer biases, or not.
    #[must_use]
    pub fn with_attention_bias(mut self, attention_bias: bool) -> Self {
        self.attention_bias = attention_bias;
        self
    }

    /// Compute the output logits with the token embedding table instead of a
    /// separate output layer.
    ///
    /// The model then has a single parameter for both, `token_embedding.weight`,
    /// which receives the gradients of both uses, and no `output.weight` or
    /// `output.bias`. In a new model both embedding tables start at GPT-2's
    /// standard deviation of 0.02 instead of 1, which as an output projection
    /// would make the first logits far too large.
    #[must_use]
    pub fn with_tied_output(mut self, tied_output: bool) -> Self {
        self.tied_output = tied_output;
        self
    }

    /// Give the output layer a bias, or not. A
    /// [tied](Self::with_tied_output) output has none in either case.
    #[must_use]
    pub fn with_output_bias(mut self, output_bias: bool) -> Self {
        self.output_bias = output_bias;
        self
    }

    /// Replace the feed-forward activation.
    #[must_use]
    pub fn with_activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    /// Replace the dropout probability on the embeddings.
    ///
    /// Like the other two, it must be in `[0, 1)`, which
    /// [`DecoderTransformer::new`] checks, and acts under a training [`Mode`]
    /// only.
    #[must_use]
    pub fn with_embedding_dropout(mut self, p: f64) -> Self {
        self.embedding_dropout = Probability::new(p);
        self
    }

    /// Replace the dropout probability on the attention weights.
    #[must_use]
    pub fn with_attention_dropout(mut self, p: f64) -> Self {
        self.attention_dropout = Probability::new(p);
        self
    }

    /// Replace the dropout probability on the output of each attention and
    /// feed-forward layer.
    #[must_use]
    pub fn with_residual_dropout(mut self, p: f64) -> Self {
        self.residual_dropout = Probability::new(p);
        self
    }

    /// The dropout probabilities by the names they have in a checkpoint.
    fn dropouts(&self) -> [(&'static str, f64); 3] {
        [
            ("embedding_dropout", self.embedding_dropout()),
            ("attention_dropout", self.attention_dropout()),
            ("residual_dropout", self.residual_dropout()),
        ]
    }

    fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.max_seq_len == 0
            || self.embed_dim == 0
            || self.num_heads == 0
            || self.num_layers == 0
            || self.feed_forward_dim == 0
            || !self.embed_dim.is_multiple_of(self.num_heads)
        {
            return Err(Error::InvalidArg {
                op: "DecoderTransformer::new",
                msg: format!(
                    "all dimensions must be non-zero and num_heads must divide embed_dim: {self:?}"
                ),
            });
        }
        for (name, p) in self.dropouts() {
            if !(0.0..1.0).contains(&p) {
                return Err(Error::InvalidArg {
                    op: "DecoderTransformer::new",
                    msg: format!("{name} must be in [0, 1), got {p}"),
                });
            }
        }
        Ok(())
    }

    /// The config section of a checkpoint.
    ///
    /// Version 1 is the six dimensions. Version 2 is those and any options that
    /// differ from their defaults, and is written only if one does, so that
    /// every model 1.0.0 can represent stays readable there. A reader rejects
    /// fields it does not know, so a new option does not need a new version.
    fn encode(&self) -> String {
        let mut options = String::new();
        if self.attention_bias {
            options.push_str(";attention_bias=true");
        }
        if self.tied_output {
            options.push_str(";tied_output=true");
        }
        if !self.output_bias {
            options.push_str(";output_bias=false");
        }
        if self.activation != Activation::default() {
            options.push_str(&format!(";activation={}", self.activation.name()));
        }
        for (name, p) in self.dropouts() {
            if p != 0.0 {
                options.push_str(&format!(";{name}={p}"));
            }
        }
        let version = if options.is_empty() { 1 } else { 2 };
        format!(
            "version={version};vocab_size={};max_seq_len={};embed_dim={};num_heads={};num_layers={};feed_forward_dim={}{options}",
            self.vocab_size,
            self.max_seq_len,
            self.embed_dim,
            self.num_heads,
            self.num_layers,
            self.feed_forward_dim
        )
    }

    fn decode(value: &str) -> Result<Self> {
        let mut fields = BTreeMap::new();
        for part in value.split(';') {
            let (name, raw) = part.split_once('=').ok_or_else(|| {
                Error::persistence(format!("invalid transformer config field {part:?}"))
            })?;
            if fields.insert(name, raw).is_some() {
                return Err(Error::persistence(format!(
                    "duplicate transformer config field {name:?}"
                )));
            }
        }

        let mut required = |name: &str| -> Result<usize> {
            take_field(&mut fields, name)?
                .ok_or_else(|| Error::persistence(format!("transformer config missing {name:?}")))
        };
        let version = required("version")?;
        if !(1..=2).contains(&version) {
            return Err(Error::persistence(format!(
                "unsupported transformer config version {version} (expected 1 or 2)"
            )));
        }
        let mut config = Self::new(
            required("vocab_size")?,
            required("max_seq_len")?,
            required("embed_dim")?,
            required("num_heads")?,
            required("num_layers")?,
        )
        .with_feed_forward_dim(required("feed_forward_dim")?);
        if version >= 2 {
            config.attention_bias = take_field(&mut fields, "attention_bias")?.unwrap_or_default();
            config.tied_output = take_field(&mut fields, "tied_output")?.unwrap_or_default();
            config.output_bias = take_field(&mut fields, "output_bias")?.unwrap_or(true);
            if let Some(name) = fields.remove("activation") {
                config.activation = Activation::from_name(name).ok_or_else(|| {
                    Error::persistence(format!("unknown transformer config activation {name:?}"))
                })?;
            }
            for (name, slot) in [
                ("embedding_dropout", &mut config.embedding_dropout),
                ("attention_dropout", &mut config.attention_dropout),
                ("residual_dropout", &mut config.residual_dropout),
            ] {
                *slot = Probability::new(take_field(&mut fields, name)?.unwrap_or_default());
            }
        }
        if let Some(name) = fields.keys().next() {
            return Err(Error::persistence(format!(
                "unknown transformer config field {name:?}"
            )));
        }
        config.validate().map_err(|error| {
            Error::persistence_with(
                "checkpoint's transformer config is internally inconsistent",
                error,
            )
        })?;
        Ok(config)
    }

    /// Check that `envelope` holds exactly the tensors this architecture owns, in
    /// the shapes the config implies and in one shared float dtype.
    fn check_tensors(&self, envelope: &Envelope) -> Result<()> {
        let tensors = envelope.tensors().iter();
        // Optimizer tensors share the envelope without belonging to the model.
        let tensors = tensors.filter(|(path, _)| !reserved_optimizer_path(path));
        let shapes = tensors.clone().map(|(path, t)| (path.as_str(), t.dims()));
        self.check_shapes(&shapes.collect())?;

        let mut shared = None;
        for (path, tensor) in tensors {
            let dtype = tensor.dtype();
            let first = *shared.get_or_insert(dtype);
            if !dtype.is_float() || dtype != first {
                return Err(Error::persistence(format!(
                    "tensor `{path}` has dtype {dtype}: model tensors must share one float \
                     dtype (the first is {first})"
                )));
            }
        }
        Ok(())
    }

    /// Check that `tensors`, the shapes in a file by path, are exactly those of
    /// this architecture.
    ///
    /// The config is untrusted text, while the tensors have already passed the
    /// reader's [`Limits`]. Matching each dimension against a tensor that is
    /// actually present means a model built from this config needs no more
    /// elements than the file contained. The walk stops at the first absent
    /// tensor, so `num_layers` cannot drive it past the file's contents either.
    pub(super) fn check_shapes(&self, tensors: &BTreeMap<&str, &[usize]>) -> Result<()> {
        let (width, hidden) = (self.embed_dim, self.feed_forward_dim);
        let mut expected = HashSet::new();
        let mut check = |path: &str, dims: &[usize]| -> Result<()> {
            let found = tensors.get(path).ok_or_else(|| {
                Error::persistence(format!("missing tensor `{path}` (required by the config)"))
            })?;
            if *found != dims {
                return Err(Error::persistence(format!(
                    "tensor `{path}` shape mismatch: file has {found:?}, its config implies \
                     {dims:?}"
                )));
            }
            expected.insert(path.to_string());
            Ok(())
        };

        check("token_embedding.weight", &[self.vocab_size, width])?;
        check("position_embedding.weight", &[self.max_seq_len, width])?;
        for layer in 0..self.num_layers {
            let mut check =
                |name: &str, dims: &[usize]| check(&format!("blocks.{layer}.{name}"), dims);
            for norm in ["norm1", "norm2"] {
                check(&format!("{norm}.weight"), &[width])?;
                check(&format!("{norm}.bias"), &[width])?;
            }
            for projection in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                check(&format!("attention.{projection}.weight"), &[width, width])?;
                if self.attention_bias {
                    check(&format!("attention.{projection}.bias"), &[width])?;
                }
            }
            check("feed_forward1.weight", &[hidden, width])?;
            check("feed_forward1.bias", &[hidden])?;
            check("feed_forward2.weight", &[width, hidden])?;
            check("feed_forward2.bias", &[width])?;
        }
        check("final_norm.weight", &[width])?;
        check("final_norm.bias", &[width])?;
        if !self.tied_output {
            check("output.weight", &[self.vocab_size, width])?;
            if self.output_bias {
                check("output.bias", &[self.vocab_size])?;
            }
        }

        match tensors.keys().find(|path| !expected.contains(**path)) {
            Some(path) => Err(Error::persistence(format!(
                "unexpected tensor `{path}` (not part of the architecture in the config)"
            ))),
            None => Ok(()),
        }
    }
}

/// Remove field `name` and parse it, or `None` if it is absent.
fn take_field<T>(fields: &mut BTreeMap<&str, &str>, name: &str) -> Result<Option<T>>
where
    T: FromStr<Err: std::error::Error + Send + Sync + 'static>,
{
    let parsed = fields.remove(name).map(str::parse).transpose();
    parsed.map_err(|source| {
        let expected = std::any::type_name::<T>();
        Error::persistence_with(
            format!("transformer config {name:?} is not a {expected}"),
            source,
        )
    })
}

/// The dropout layers of a model. All blocks share them, so that each kind
/// draws from one random stream whatever the number of blocks.
///
/// The names of these fields, and of the one that holds this struct, are the
/// paths of the streams in a saved [`TrainState`](crate::persist::TrainState).
/// Renaming one breaks existing files.
#[derive(rstorch::Module)]
struct Dropouts {
    embedding: Dropout,
    attention: Dropout,
    residual: Dropout,
}

impl Dropouts {
    fn new(config: &TransformerConfig) -> Result<Self> {
        let mut stream = Rng::seed(0);
        Ok(Self {
            embedding: Dropout::new(config.embedding_dropout(), &mut stream)?,
            attention: Dropout::new(config.attention_dropout(), &mut stream)?,
            residual: Dropout::new(config.residual_dropout(), &mut stream)?,
        })
    }

    /// Start new random streams, split off `rng`.
    fn reseed(&mut self, rng: &mut Rng) {
        let layers = [&mut self.embedding, &mut self.attention, &mut self.residual];
        // Without dropout `rng` must be left alone: what the caller draws from
        // it next is part of a seeded result.
        if layers.iter().any(|layer| layer.p() > 0.0) {
            let mut stream = rng.split();
            for layer in layers {
                layer.reseed(&mut stream);
            }
        }
    }
}

/// Where the parameters of a model under construction come from.
enum Weights<'a> {
    Random(&'a mut Rng),
    /// Matrices of zeros that take no memory, for a loader that goes on to
    /// replace every parameter.
    Placeholder,
}

impl Weights<'_> {
    fn placeholder(rows: usize, columns: usize, device: &Device) -> Result<Tensor> {
        Tensor::zeros([1, 1], DType::F32, device)?.broadcast_to([rows, columns])
    }

    fn embedding(
        &mut self,
        rows: usize,
        config: &TransformerConfig,
        device: &Device,
    ) -> Result<Embedding> {
        let width = config.embed_dim;
        match self {
            Weights::Random(rng) if config.tied_output => {
                let table = Tensor::randn([rows, width], DType::F32, device, rng)?;
                Embedding::from_weight(table.mul_scalar(TIED_EMBEDDING_STD)?)
            }
            Weights::Random(rng) => Embedding::new(rows, width, device, rng),
            Weights::Placeholder => Embedding::from_weight(Self::placeholder(rows, width, device)?),
        }
    }

    fn linear(&mut self, inputs: usize, outputs: usize, device: &Device) -> Result<Linear> {
        match self {
            Weights::Random(rng) => Linear::new(inputs, outputs, device, rng),
            Weights::Placeholder => Linear::with_init(inputs, outputs, device, |_, device| {
                Self::placeholder(outputs, inputs, device)
            }),
        }
    }

    fn attention(
        &mut self,
        config: &TransformerConfig,
        device: &Device,
    ) -> Result<MultiHeadAttention> {
        let (width, heads) = (config.embed_dim, config.num_heads);
        match self {
            Weights::Random(rng) if config.attention_bias => {
                MultiHeadAttention::new(width, heads, device, rng)
            }
            Weights::Random(rng) => MultiHeadAttention::new_without_bias(width, heads, device, rng),
            Weights::Placeholder => MultiHeadAttention::build(
                "MultiHeadAttention::new",
                width,
                heads,
                config.attention_bias,
                device,
                || Self::placeholder(width, width, device),
            ),
        }
    }
}

#[derive(rstorch::Module)]
struct Block {
    norm1: LayerNorm,
    attention: MultiHeadAttention,
    norm2: LayerNorm,
    feed_forward1: Linear,
    feed_forward2: Linear,
    #[module(skip)]
    activation: Activation,
}

impl Block {
    fn new(config: &TransformerConfig, device: &Device, weights: &mut Weights<'_>) -> Result<Self> {
        let (width, hidden) = (config.embed_dim, config.feed_forward_dim);
        Ok(Self {
            norm1: LayerNorm::new([width], device)?,
            attention: weights.attention(config, device)?,
            norm2: LayerNorm::new([width], device)?,
            feed_forward1: weights.linear(width, hidden, device)?,
            feed_forward2: weights.linear(hidden, width, device)?,
            activation: config.activation,
        })
    }

    /// One pass over the positions in `x`. With a `cache`, their keys and
    /// values are added to the given layer of it, and attention reaches
    /// everything the layer holds.
    fn forward(
        &mut self,
        x: &Tensor,
        cache: Option<(&mut CacheStep<'_>, usize)>,
        mask: Option<&Tensor>,
        dropouts: &mut Dropouts,
        mode: Mode,
    ) -> Result<Tensor> {
        let normalized = self.norm1.forward(x, mode)?;
        let query = self.attention.project_query(&normalized, mode)?;
        let (mut keys, mut values) = self.attention.project_keys_values(&normalized, mode)?;
        if let Some((cache, layer)) = cache {
            (keys, values) = cache.append(layer, &keys, &values, mode)?;
        }
        let context = attention_with(&query, &keys, &values, mask, |weights| {
            dropouts.attention.forward(&weights, mode)
        })?;
        let attended = self.attention.project_output(&context, mode)?;
        let x = x.add(&dropouts.residual.forward(&attended, mode)?)?;

        let normalized = self.norm2.forward(&x, mode)?;
        let hidden = self.feed_forward1.forward(&normalized, mode)?;
        let hidden = self.activation.apply(&hidden)?;
        let hidden = self.feed_forward2.forward(&hidden, mode)?;
        x.add(&dropouts.residual.forward(&hidden, mode)?)
    }
}

/// A pre-normalized decoder-only transformer with learned token and position
/// embeddings, causal self-attention, GELU feed-forward blocks, and a linear
/// vocabulary head. [`TransformerConfig`] has options for the variations GPT-2
/// makes on that.
///
/// Parameter paths are stable dotted checkpoint keys. In particular, blocks
/// are stored in a derived `Vec<Block>` and therefore use paths such as
/// `blocks.0.attention.q_proj.weight`.
///
/// # Examples
///
/// ```
/// use rstorch::models::{DecoderTransformer, TransformerConfig};
/// use rstorch::{Device, Rng, Tensor};
///
/// # fn main() -> rstorch::Result<()> {
/// let config = TransformerConfig::new(16, 8, 4, 2, 1).with_feed_forward_dim(8);
/// let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut Rng::seed(0))?;
///
/// let prompt = Tensor::from_vec(vec![1i64, 2, 3], [1, 3], &Device::Cpu)?;
/// let generated = model.generate(&prompt, 2)?;
/// assert_eq!(generated.dims(), &[1, 5]);
/// # Ok(())
/// # }
/// ```
#[derive(rstorch::Module)]
pub struct DecoderTransformer {
    token_embedding: Embedding,
    position_embedding: Embedding,
    blocks: Vec<Block>,
    final_norm: LayerNorm,
    /// `None` if the token embedding is the output projection too. Holding a
    /// second copy of that parameter instead would make optimizers see one
    /// parameter under two paths.
    output: Option<Linear>,
    dropouts: Dropouts,
    #[module(skip)]
    config: TransformerConfig,
    #[module(skip)]
    cache_id: Arc<()>,
}

impl DecoderTransformer {
    /// Construct a model from `config`, drawing all random parameters from
    /// `rng` in a deterministic order.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] if a dimension is zero, `num_heads` does not
    /// divide `embed_dim`, or a dropout probability is not in `[0, 1)`, plus
    /// allocation errors from the constituent layers.
    pub fn new(config: TransformerConfig, device: &Device, rng: &mut Rng) -> Result<Self> {
        Self::build(config, device, Weights::Random(rng))
    }

    /// A model for a loader that replaces every parameter. Until then its
    /// matrices are zeros that take no memory.
    pub(super) fn placeholder(config: TransformerConfig, device: &Device) -> Result<Self> {
        Self::build(config, device, Weights::Placeholder)
    }

    fn build(config: TransformerConfig, device: &Device, mut weights: Weights<'_>) -> Result<Self> {
        config.validate()?;
        let token_embedding = weights.embedding(config.vocab_size, &config, device)?;
        let position_embedding = weights.embedding(config.max_seq_len, &config, device)?;
        let blocks = (0..config.num_layers)
            .map(|_| Block::new(&config, device, &mut weights))
            .collect::<Result<_>>()?;
        let final_norm = LayerNorm::new([config.embed_dim], device)?;
        let output = if config.tied_output {
            None
        } else {
            let output = weights.linear(config.embed_dim, config.vocab_size, device)?;
            Some(if config.output_bias {
                output
            } else {
                output.without_bias()
            })
        };
        let mut dropouts = Dropouts::new(&config)?;
        if let Weights::Random(rng) = weights {
            dropouts.reseed(rng);
        }
        Ok(Self {
            token_embedding,
            position_embedding,
            blocks,
            final_norm,
            output,
            dropouts,
            config,
            cache_id: Arc::new(()),
        })
    }

    /// The architecture dimensions persisted with this model.
    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    /// Start new random streams for the dropout layers, split off `rng`, as
    /// [`new`](Self::new) does. Nothing happens in a model without dropout.
    ///
    /// A loaded model needs this for its masks to differ between runs: neither
    /// a model checkpoint nor a GPT-2 file says where the streams were, so the
    /// loaders always start the same ones. A run saved as a
    /// [`TrainState`](crate::persist::TrainState) continues its own.
    ///
    /// ```
    /// use rstorch::models::{DecoderTransformer, TransformerConfig};
    /// use rstorch::{Device, Rng};
    ///
    /// let mut rng = Rng::seed(0);
    /// let config = TransformerConfig::new(16, 8, 4, 2, 1).with_residual_dropout(0.1);
    /// let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut rng)?;
    /// model.reseed_dropout(&mut Rng::seed(1));
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn reseed_dropout(&mut self, rng: &mut Rng) {
        self.dropouts.reseed(rng);
    }

    /// Create an empty key/value cache owned by this model.
    ///
    /// The returned cache is accepted by [`prefill`](Self::prefill) and
    /// [`logits_cached`](Self::logits_cached), and is tied to this model
    /// instance.
    pub fn empty_cache(&self) -> KvCache {
        KvCache::new(
            self.blocks.len(),
            self.config.max_seq_len,
            Arc::clone(&self.cache_id),
        )
    }

    /// Compute causal language-model logits for an `I64` token-id tensor of
    /// shape `[batch, sequence]`.
    ///
    /// # Errors
    ///
    /// Returns a rank/shape error for inputs other than a non-empty rank-2
    /// batch or for a sequence longer than `max_seq_len`; embedding, attention,
    /// and projection errors otherwise propagate.
    pub fn logits(&mut self, token_ids: &Tensor, mode: Mode) -> Result<Tensor> {
        let (_batch, sequence) = checked_tokens(
            token_ids,
            self.config.max_seq_len,
            "DecoderTransformer::logits",
        )?;
        let positions = Tensor::index_range(sequence, &token_ids.device())?;
        let mut hidden = self.embed(token_ids, &positions, mode)?;
        let mask = Tensor::causal_mask(sequence, &token_ids.device())?;
        for block in &mut self.blocks {
            hidden = block.forward(&hidden, None, Some(&mask), &mut self.dropouts, mode)?;
        }
        self.project(&hidden, mode)
    }

    /// The input of the first block.
    fn embed(&mut self, token_ids: &Tensor, positions: &Tensor, mode: Mode) -> Result<Tensor> {
        let embedded = self
            .token_embedding
            .lookup(token_ids, mode)?
            .add(&self.position_embedding.lookup(positions, mode)?)?;
        self.dropouts.embedding.forward(&embedded, mode)
    }

    /// The logits for the output of the last block.
    fn project(&mut self, hidden: &Tensor, mode: Mode) -> Result<Tensor> {
        let hidden = self.final_norm.forward(hidden, mode)?;
        match &mut self.output {
            Some(output) => output.forward(&hidden, mode),
            None => {
                let table = self.token_embedding.weight().get(mode);
                hidden.matmul(&table.transpose(0, 1)?)
            }
        }
    }

    /// Process a whole `[batch, sequence]` prompt in one pass, adding it to
    /// `cache`.
    ///
    /// The result is `[batch, 1, vocab_size]`: the logits that follow the last
    /// position, which are the only ones computed. They match the last position
    /// of [`logits`](Self::logits) up to rounding, and decoding continues from
    /// `cache` with [`logits_cached`](Self::logits_cached). A cache that already
    /// holds tokens is extended.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArg`] if the cache belongs to a different model
    /// or the tokens do not fit within `max_seq_len`, and a rank or
    /// [`Error::InvalidArg`] error for inputs other than a non-empty rank-2
    /// batch. The cache is unchanged after an error.
    ///
    /// A GPU reports an id outside the vocabulary only when a result is read
    /// back to the host. By then this call has returned and `cache` counts the
    /// token, so the cache must be discarded.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::nn::Mode;
    /// use rstorch::models::{DecoderTransformer, TransformerConfig};
    /// use rstorch::{Device, Rng, Tensor};
    ///
    /// let config = TransformerConfig::new(16, 8, 4, 2, 1);
    /// let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut Rng::seed(0))?;
    /// let mut cache = model.empty_cache();
    ///
    /// let prompt = Tensor::from_vec(vec![1i64, 2, 3], [1, 3], &Device::Cpu)?;
    /// let logits = model.prefill(&prompt, &mut cache, Mode::EVAL)?;
    /// assert_eq!(logits.dims(), &[1, 1, 16]);
    /// assert_eq!(cache.len(), 3);
    ///
    /// let next = logits.argmax(-1)?;
    /// model.logits_cached(&next, &mut cache, Mode::EVAL)?;
    /// assert_eq!(cache.len(), 4);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn prefill(
        &mut self,
        token_ids: &Tensor,
        cache: &mut KvCache,
        mode: Mode,
    ) -> Result<Tensor> {
        self.extend_cache("DecoderTransformer::prefill", token_ids, cache, mode)
    }

    /// Process one `[batch, 1]` token using and extending `cache`.
    ///
    /// The result is `[batch, 1, vocab_size]`. Keys and values for the new
    /// token are projected once per layer and appended to the stored prefix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArg`] if the cache belongs to a different model,
    /// is full, or `token_ids` is not one token per batch. The cache is
    /// unchanged after an error; for an id outside the vocabulary on a GPU see
    /// [`prefill`](Self::prefill).
    pub fn logits_cached(
        &mut self,
        token_ids: &Tensor,
        cache: &mut KvCache,
        mode: Mode,
    ) -> Result<Tensor> {
        const OP: &str = "DecoderTransformer::logits_cached";
        checked_tokens(token_ids, 1, OP)?;
        self.extend_cache(OP, token_ids, cache, mode)
    }

    /// Run the tokens that follow the cached ones and return the logits of the
    /// last position.
    fn extend_cache(
        &mut self,
        op: &'static str,
        token_ids: &Tensor,
        cache: &mut KvCache,
        mode: Mode,
    ) -> Result<Tensor> {
        let (_batch, sequence) = checked_tokens(token_ids, self.config.max_seq_len, op)?;
        let (start, end) = (cache.len(), cache.len() + sequence);
        let mut step = cache.begin(op, &self.cache_id, sequence)?;
        let device = token_ids.device();
        let positions: Vec<usize> = (start..end).collect();
        let positions = Tensor::index_vec(&positions, &device)?;
        let mut hidden = self.embed(token_ids, &positions, mode)?;
        // The new positions are the last rows of the full causal mask: each is
        // blocked from what comes after it. A single one needs no mask.
        let mask = if sequence > 1 {
            Some(Tensor::causal_mask_from(start, end, &device)?)
        } else {
            None
        };
        for (layer, block) in self.blocks.iter_mut().enumerate() {
            let cache = Some((&mut step, layer));
            hidden = block.forward(&hidden, cache, mask.as_ref(), &mut self.dropouts, mode)?;
        }
        let logits = self.project(&hidden.narrow(1, sequence - 1, 1)?, mode)?;

        step.commit();
        Ok(logits)
    }

    /// Greedily append `max_new_tokens` tokens using a real per-layer KV cache.
    ///
    /// The prompt populates the cache in one [`prefill`](Self::prefill); each
    /// generated token then attends to those cached projections. The returned
    /// tensor has shape `[batch, prompt_len + max_new_tokens]`. For sampling,
    /// stop tokens or streaming see [`generate_with`](Self::generate_with).
    ///
    /// # Errors
    ///
    /// As [`logits_cached`](Self::logits_cached), and
    /// [`Error::InvalidArg`] if the requested total exceeds `max_seq_len`.
    pub fn generate(&mut self, prompt: &Tensor, max_new_tokens: usize) -> Result<Tensor> {
        self.generate_with_cache_impl(prompt, max_new_tokens, "DecoderTransformer::generate")
            .map(|(tokens, _)| tokens)
    }

    /// The cached variant of [`generate`](Self::generate), returning the
    /// populated cache as evidence and for continued generation.
    ///
    /// # Errors
    ///
    /// As [`generate`](Self::generate).
    pub fn generate_with_cache(
        &mut self,
        prompt: &Tensor,
        max_new_tokens: usize,
    ) -> Result<(Tensor, KvCache)> {
        self.generate_with_cache_impl(
            prompt,
            max_new_tokens,
            "DecoderTransformer::generate_with_cache",
        )
    }

    fn generate_with_cache_impl(
        &mut self,
        prompt: &Tensor,
        max_new_tokens: usize,
        op: &'static str,
    ) -> Result<(Tensor, KvCache)> {
        let total = self.check_generation(prompt, max_new_tokens, op)?;
        let mut cache = self.empty_cache().with_capacity(total);
        let mut tokens = prompt.clone();
        let mut logits = self.prefill(prompt, &mut cache, Mode::EVAL)?;
        for _ in 0..max_new_tokens {
            let next = logits.argmax(-1)?;
            tokens = Tensor::cat(&[&tokens, &next], 1)?;
            logits = self.logits_cached(&next, &mut cache, Mode::EVAL)?;
        }
        Ok((tokens, cache))
    }

    /// Sample up to [`max_new_tokens`](GenerateOptions::max_new_tokens) tokens
    /// after each row of `prompt`, stopping early at a stop token.
    ///
    /// Returns the new ids of each row, ready for
    /// [`Tokenizer::decode`](crate::text::Tokenizer::decode), without the prompt
    /// and including the stop token that ended it, so rows may differ in length.
    /// `on_token` is called with the row and the id of every token as soon as it
    /// is chosen; returning [`ControlFlow::Break`] ends that row. Each row samples
    /// from its own stream, split off `rng`, so its draws do not depend on the
    /// other rows. See [`generate_tokens`] for the details, and to generate from
    /// another kind of model.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] if an option is out of range, the model produces a
    /// logit that is NaN or positive infinity, or the prompt plus `max_new_tokens`
    /// exceeds `max_seq_len`, even if a stop token would end the output before
    /// that. Otherwise as [`prefill`](Self::prefill).
    ///
    /// # Examples
    ///
    /// ```
    /// use std::ops::ControlFlow;
    ///
    /// use rstorch::models::{DecoderTransformer, GenerateOptions, TransformerConfig};
    /// use rstorch::text::{CharTokenizer, Tokenizer};
    /// use rstorch::{Device, Rng, Tensor};
    ///
    /// let mut rng = Rng::seed(0);
    /// let tokenizer = CharTokenizer::from_text("hello world");
    /// let config = TransformerConfig::new(tokenizer.vocab_size(), 32, 4, 2, 1);
    /// let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut rng)?;
    /// let options = GenerateOptions::new(20).with_temperature(0.8).with_top_k(5);
    ///
    /// let prompt = tokenizer.encode("hell", false)?;
    /// let prompt = Tensor::index_vec(&prompt, &Device::Cpu)?.unsqueeze(0)?;
    /// let until_end = options.clone().with_stop_tokens(tokenizer.eos_id().as_slice());
    /// let rows = model.generate_with(&prompt, &until_end, &mut rng, None)?;
    /// println!("hell{}", tokenizer.decode(&rows[0])?);
    ///
    /// // Print tokens as they arrive, and give up after three.
    /// let mut count = 0;
    /// let mut print = |_row: usize, id: usize| {
    ///     print!("{id} ");
    ///     count += 1;
    ///     if count == 3 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    /// };
    /// let rows = model.generate_with(&prompt, &options, &mut rng, Some(&mut print))?;
    /// assert_eq!(rows[0].len(), 3);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn generate_with(
        &mut self,
        prompt: &Tensor,
        options: &GenerateOptions,
        rng: &mut Rng,
        on_token: Option<&mut dyn FnMut(usize, usize) -> ControlFlow<()>>,
    ) -> Result<Vec<Vec<usize>>> {
        let total = self.check_generation(
            prompt,
            options.max_new_tokens(),
            "DecoderTransformer::generate_with",
        )?;
        let mut cache = self.empty_cache().with_capacity(total);
        generate_tokens(prompt, options, rng, on_token, |ids| {
            self.prefill(ids, &mut cache, Mode::EVAL)
        })
    }

    /// Check that `prompt` is a batch of tokens with room for `max_new_tokens`
    /// more, and return the total length.
    fn check_generation(
        &self,
        prompt: &Tensor,
        max_new_tokens: usize,
        op: &'static str,
    ) -> Result<usize> {
        let max_seq_len = self.config.max_seq_len;
        let (_batch, prompt_len) = checked_tokens(prompt, max_seq_len, op)?;
        let total = prompt_len
            .checked_add(max_new_tokens)
            .ok_or_else(|| Error::InvalidArg {
                op,
                msg: "generated sequence length overflow".to_string(),
            })?;
        if total > max_seq_len {
            return Err(Error::InvalidArg {
                op,
                msg: format!("prompt plus generation is {total}, above max_seq_len {max_seq_len}"),
            });
        }
        Ok(total)
    }

    /// Atomically save model configuration and model tensor state in the
    /// versioned [`Envelope`] format. Optimizer, RNG, and application sections
    /// are not included by this model-only convenience method.
    ///
    /// # Errors
    ///
    /// Host transfer, envelope validation, and filesystem errors propagate.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::models::{DecoderTransformer, TransformerConfig};
    /// use rstorch::persist::Limits;
    /// use rstorch::{Device, Rng};
    ///
    /// # fn main() -> rstorch::Result<()> {
    /// let config = TransformerConfig::new(16, 8, 4, 2, 1).with_feed_forward_dim(8);
    /// let model = DecoderTransformer::new(config, &Device::Cpu, &mut Rng::seed(0))?;
    ///
    /// let path = std::env::temp_dir().join(format!(
    ///     "rstorch-doctest-transformer-{}.safetensors",
    ///     std::process::id()
    /// ));
    /// model.save_checkpoint(&path, &Limits::default())?;
    ///
    /// let restored = DecoderTransformer::load_checkpoint(
    ///     &path,
    ///     &Device::Cpu,
    ///     &Limits::default(),
    /// )?;
    /// assert_eq!(restored.config(), model.config());
    /// # let _ = std::fs::remove_file(&path);
    /// # Ok(())
    /// # }
    /// ```
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, limits: &Limits) -> Result<()> {
        let mut envelope = Envelope::new();
        envelope.set_section("config", self.config.encode())?;
        crate::persist::save_model_state(self, &mut envelope)?;
        envelope.save(path, limits)
    }

    /// Load an [`Envelope`] from disk, reconstruct the architecture from its
    /// config section, and load its exact model tensor state on `device`.
    ///
    /// The model comes back in the float dtype its tensors were saved in, so
    /// `device` has to support that dtype. The config is checked against the
    /// tensors in the file before anything is built, so a corrupt or hostile one
    /// cannot make construction allocate more elements than the file holds.
    ///
    /// This file holds the model only: a loaded model with dropout always
    /// starts the same sequence of masks, unless
    /// [`reseed_dropout`](Self::reseed_dropout) starts another. To continue a
    /// training run where it stopped, masks included, save it as a
    /// [`TrainState`](crate::persist::TrainState) instead.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] if the config is missing or invalid, disagrees
    /// with the file's tensors, or if those tensors do not share one float dtype
    /// or cannot be placed on `device`. Construction, reader-limit, and
    /// filesystem errors propagate.
    pub fn load_checkpoint(
        path: impl AsRef<Path>,
        device: &Device,
        limits: &Limits,
    ) -> Result<Self> {
        let envelope = Envelope::load(path, limits)?;
        let encoded = envelope
            .section("config")
            .ok_or_else(|| Error::persistence("checkpoint has no config section"))?;
        let config = TransformerConfig::decode(encoded)?;
        config.check_tensors(&envelope)?;
        let mut model = Self::placeholder(config, device)?;
        // Every parameter is replaced by the stored tensor as it is, dtype
        // included. Layers are constructed in F32, and casting them first would
        // tie loading to the casts a device happens to implement.
        init::apply(&mut model, |path, _| {
            let host = envelope.tensor(path).ok_or_else(|| {
                Error::persistence(format!("missing tensor `{path}` in the checkpoint"))
            })?;
            crate::checkpoint::from_host_tensor(host, device).map_err(|source| {
                Error::persistence_with(
                    format!(
                        "cannot place tensor `{path}` of dtype {} on {device}",
                        host.dtype()
                    ),
                    source,
                )
            })
        })?;
        Ok(model)
    }
}

impl Forward for DecoderTransformer {
    type Output = Tensor;

    fn forward(&mut self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        self.logits(x, mode)
    }
}

fn checked_tokens(
    token_ids: &Tensor,
    max_sequence: usize,
    op: &'static str,
) -> Result<(usize, usize)> {
    let (batch, sequence) = token_ids.dims2().map_err(|_| Error::RankMismatch {
        op,
        expected: 2,
        got: token_ids.rank(),
    })?;
    if batch == 0 || sequence == 0 || sequence > max_sequence {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "expected non-empty [batch, sequence] with sequence <= {max_sequence}, got {}",
                token_ids.shape()
            ),
        });
    }

    Ok((batch, sequence))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::nn::ModuleExt;

    const CPU: Device = Device::Cpu;

    fn config() -> TransformerConfig {
        TransformerConfig::new(11, 8, 8, 2, 2).with_feed_forward_dim(16)
    }

    /// [`config`] with every option off its default.
    fn gpt2_config() -> TransformerConfig {
        config()
            .with_attention_bias(true)
            .with_tied_output(true)
            .with_output_bias(false)
            .with_activation(Activation::GeluTanh)
            .with_embedding_dropout(0.1)
            .with_attention_dropout(0.25)
            .with_residual_dropout(1e-3)
    }

    #[test]
    fn config_v1_round_trips_and_requires_supported_version() {
        let config = config();
        let encoded = config.encode();
        // What 1.0.0 writes, and the only text it reads.
        assert_eq!(
            encoded,
            "version=1;vocab_size=11;max_seq_len=8;embed_dim=8;num_heads=2;num_layers=2;\
             feed_forward_dim=16"
        );
        assert_eq!(TransformerConfig::decode(&encoded).unwrap(), config);

        let without_version = encoded.split_once(';').map(|(_, rest)| rest).unwrap();
        assert!(TransformerConfig::decode(without_version).is_err());
        assert!(TransformerConfig::decode(&encoded.replacen("version=1", "version=3", 1)).is_err());
    }

    #[test]
    fn config_v2_lists_the_options_that_differ() {
        let encoded = gpt2_config().encode();
        assert_eq!(
            encoded,
            "version=2;vocab_size=11;max_seq_len=8;embed_dim=8;num_heads=2;num_layers=2;\
             feed_forward_dim=16;attention_bias=true;tied_output=true;output_bias=false;\
             activation=gelu_tanh;embedding_dropout=0.1;attention_dropout=0.25;\
             residual_dropout=0.001"
        );
        assert_eq!(TransformerConfig::decode(&encoded).unwrap(), gpt2_config());

        for one in [
            config().with_attention_bias(true),
            config().with_tied_output(true),
            config().with_output_bias(false),
            config().with_activation(Activation::GeluTanh),
            config().with_embedding_dropout(0.5),
            config().with_attention_dropout(0.5),
            config().with_residual_dropout(0.5),
        ] {
            let encoded = one.encode();
            assert!(encoded.starts_with("version=2;"), "{encoded}");
            assert_eq!(TransformerConfig::decode(&encoded).unwrap(), one);
        }
        // A setter given the default is not a difference.
        assert_eq!(config().with_residual_dropout(-0.0), config());
    }

    #[test]
    fn config_v2_rejects_what_it_does_not_understand() {
        let encoded = gpt2_config().encode();
        let v1 = encoded.replacen("version=2", "version=1", 1);
        for bad in [
            v1,
            format!("{encoded};future=1"),
            encoded.replace("gelu_tanh", "swish"),
            encoded.replace("tied_output=true", "tied_output=1"),
            encoded.replace("=0.25", "=1.0"),
            encoded.replace("=0.25", "=NaN"),
            encoded.replace("=0.25", "=a quarter"),
        ] {
            let error = TransformerConfig::decode(&bad).unwrap_err();
            assert!(matches!(error, Error::Persistence { .. }), "{bad}: {error}");
        }
    }

    #[test]
    fn dropout_probabilities_are_checked_before_construction() {
        for p in [-0.1, 1.0, f64::NAN] {
            let config = config().with_attention_dropout(p);
            let result = DecoderTransformer::new(config, &CPU, &mut Rng::seed(0));
            let error = result.err().expect("an invalid probability");
            assert!(error.to_string().contains("attention_dropout"), "{error}");
        }
    }

    /// The options decide which tensors a checkpoint must and must not have.
    #[test]
    fn a_checkpoint_must_match_the_options_in_its_config() {
        let state = |config: &TransformerConfig| {
            let model = DecoderTransformer::new(config.clone(), &CPU, &mut Rng::seed(12)).unwrap();
            let mut envelope = Envelope::new();
            crate::persist::save_model_state(&model, &mut envelope).unwrap();
            envelope
        };
        let (plain, biased, tied, unbiased) = (
            config(),
            config().with_attention_bias(true),
            config().with_tied_output(true),
            config().with_output_bias(false),
        );
        for config in [&plain, &biased, &tied, &unbiased, &gpt2_config()] {
            config.check_tensors(&state(config)).unwrap();
        }
        for (config, envelope, path) in [
            (&plain, state(&biased), "blocks.0.attention.k_proj.bias"),
            (&biased, state(&plain), "blocks.0.attention.q_proj.bias"),
            (&plain, state(&tied), "output.weight"),
            (&tied, state(&plain), "output.bias"),
            (&unbiased, state(&plain), "output.bias"),
            (&plain, state(&unbiased), "output.bias"),
        ] {
            let error = config.check_tensors(&envelope).unwrap_err().to_string();
            assert!(error.contains(path), "{path}: {error}");
        }
    }

    #[test]
    fn config_v1_rejects_duplicate_and_unknown_fields() {
        let encoded = config().encode();
        assert!(TransformerConfig::decode(&format!("{encoded};num_layers=2")).is_err());
        assert!(TransformerConfig::decode(&format!("{encoded};future=1")).is_err());
    }

    #[test]
    fn public_token_operations_attribute_metadata_errors() {
        let mut model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(8)).unwrap();
        let rank_one = Tensor::from_vec(vec![1i64], [1], &CPU).unwrap();
        assert!(matches!(
            model.logits(&rank_one, Mode::EVAL),
            Err(Error::RankMismatch {
                op: "DecoderTransformer::logits",
                ..
            })
        ));
        let mut cache = model.empty_cache();
        assert!(matches!(
            model.logits_cached(&rank_one, &mut cache, Mode::EVAL),
            Err(Error::RankMismatch {
                op: "DecoderTransformer::logits_cached",
                ..
            })
        ));
        assert!(matches!(
            model.generate_with_cache(&rank_one, 0),
            Err(Error::RankMismatch {
                op: "DecoderTransformer::generate_with_cache",
                ..
            })
        ));
    }

    #[test]
    fn direct_generation_overflow_uses_the_public_operation_label() {
        let mut model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(9)).unwrap();
        let prompt = Tensor::from_vec(vec![1i64], [1, 1], &CPU).unwrap();
        assert!(matches!(
            model.generate(&prompt, usize::MAX),
            Err(Error::InvalidArg {
                op: "DecoderTransformer::generate",
                ..
            })
        ));
        assert!(matches!(
            model.generate_with_cache(&prompt, usize::MAX),
            Err(Error::InvalidArg {
                op: "DecoderTransformer::generate_with_cache",
                ..
            })
        ));
    }

    #[test]
    fn derived_block_paths_are_indexed() {
        let model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(3)).unwrap();
        let state = model.state_dict().unwrap();
        assert!(state.contains_key("blocks.0.attention.q_proj.weight"));
        assert!(state.contains_key("blocks.1.feed_forward2.bias"));
        assert!(!state.keys().any(|key| key.starts_with("0.")));
    }

    fn assert_close(actual: &Tensor, expected: &Tensor, context: &str) {
        assert_eq!(actual.dims(), expected.dims(), "{context}");
        let actual = actual.to_vec::<f32>().unwrap();
        for (a, e) in actual.iter().zip(expected.to_vec::<f32>().unwrap()) {
            assert!((a - e).abs() < 2e-5, "{context}: {a} vs {e}");
        }
    }

    /// Every device this build can reach.
    fn devices() -> Vec<Device> {
        #[allow(unused_mut)]
        let mut devices = vec![CPU];
        #[cfg(all(feature = "metal", target_os = "macos"))]
        devices.push(Device::Metal(0));
        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        devices.push(Device::Wgpu(0));
        devices.retain(|device| {
            Tensor::from_vec(vec![1.0f32], [1], device)
                .and_then(|probe| probe.to_vec::<f32>())
                .is_ok()
        });
        devices
    }

    /// However the sequence is split between one prefill and cached steps, each
    /// position's logits are those of the uncached causal pass.
    #[test]
    fn cached_steps_match_full_causal_logits() {
        let context = config().max_seq_len();
        for (device, config) in devices()
            .into_iter()
            .flat_map(|device| [config(), gpt2_config()].map(|config| (device, config)))
        {
            let mut model = DecoderTransformer::new(config, &CPU, &mut Rng::seed(4)).unwrap();
            let ids: Vec<i64> = (0..2 * context as i64).map(|i| (i * i + 4) % 11).collect();
            let ids = Tensor::from_vec(ids, [2, context], &CPU).unwrap();
            let reference = model.logits(&ids, Mode::EVAL).unwrap();
            model.to_device(&device).unwrap();
            let ids = ids.to_device(&device).unwrap();
            let full = model.logits(&ids, Mode::EVAL).unwrap();
            assert_close(&full, &reference, &format!("{device}, uncached"));
            let at = |position: usize| full.narrow(1, position, 1).unwrap();

            for prompt_len in [1, 2, context - 1, context] {
                let mut cache = model.empty_cache();
                assert!(cache.is_empty());
                let prompt = ids.narrow(1, 0, prompt_len).unwrap();
                let prefilled = model.prefill(&prompt, &mut cache, Mode::EVAL).unwrap();
                let label = format!("{device}, prompt {prompt_len}");
                assert_close(&prefilled, &at(prompt_len - 1), &label);
                assert_eq!(cache.len(), prompt_len);
                for position in prompt_len..context {
                    let token = ids.narrow(1, position, 1).unwrap();
                    let step = model.logits_cached(&token, &mut cache, Mode::EVAL).unwrap();
                    assert_close(&step, &at(position), &format!("{label}, step {position}"));
                }
                assert_eq!(cache.len(), context);
            }

            // A second prefill continues after the first.
            let mut cache = model.empty_cache();
            for (start, len) in [(0, 3), (3, 4)] {
                let part = ids.narrow(1, start, len).unwrap();
                let logits = model.prefill(&part, &mut cache, Mode::EVAL).unwrap();
                assert_close(&logits, &at(start + len - 1), &format!("{device}, resumed"));
            }
        }
    }

    #[test]
    fn a_cache_cannot_be_reused_with_another_model() {
        let first = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(4)).unwrap();
        let mut second = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(4)).unwrap();
        let ids = Tensor::from_vec(vec![4i64], [1, 1], &CPU).unwrap();
        let mut cache = first.empty_cache();

        let error = second
            .logits_cached(&ids, &mut cache, Mode::EVAL)
            .unwrap_err();
        assert!(matches!(
            error,
            Error::InvalidArg {
                op: "DecoderTransformer::logits_cached",
                ..
            }
        ));
    }

    /// A rejected cached step must leave the cache byte-for-byte usable.
    ///
    /// The step is rejected *after* the per-layer projections have been
    /// computed, which is exactly the window in which a half-committed cache
    /// used to survive: the next legitimate step then returned wrong logits
    /// with no error to explain them.
    #[test]
    fn a_rejected_cached_step_does_not_corrupt_the_cache() {
        let mut model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(4)).unwrap();
        let ids = Tensor::from_vec(vec![4i64, 5, 6, 7], [1, 4], &CPU).unwrap();

        // Reference: three clean steps.
        let mut clean = model.empty_cache();
        let mut expected = Vec::new();
        for position in 0..3 {
            let step = model
                .logits_cached(&ids.narrow(1, position, 1).unwrap(), &mut clean, Mode::EVAL)
                .unwrap();
            expected.push(step.to_vec::<f32>().unwrap());
        }

        // Same run, but with a rejected step wedged in after the second.
        let mut cache = model.empty_cache();
        let mut actual = Vec::new();
        for position in 0..3 {
            if position == 2 {
                // Batch 2, sequence 1: this passes every up-front guard, so it
                // reaches the per-layer loop and fails inside it, when the
                // batch-2 projection is appended to the batch-1 prefix.
                // That is the only window in which a partially updated cache
                // can survive, so it is the case worth pinning.
                let wide = Tensor::from_vec(vec![4i64, 5], [2, 1], &CPU).unwrap();
                assert!(model.logits_cached(&wide, &mut cache, Mode::EVAL).is_err());
                assert_eq!(cache.len(), 2, "a rejected step must not advance the cache");
            }
            let step = model
                .logits_cached(&ids.narrow(1, position, 1).unwrap(), &mut cache, Mode::EVAL)
                .unwrap();
            actual.push(step.to_vec::<f32>().unwrap());
        }

        assert_eq!(cache.len(), clean.len());
        for (position, (got, want)) in actual.iter().zip(&expected).enumerate() {
            for (a, b) in got.iter().zip(want) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "step {position} diverged after a rejected step: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn a_rejected_prefill_leaves_the_cache_usable() {
        let mut model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(4)).unwrap();
        let ids = |values: &[i64], batch: usize| {
            Tensor::from_vec(values.to_vec(), [batch, values.len() / batch], &CPU).unwrap()
        };
        let full = model.logits(&ids(&[4, 5, 6, 7], 1), Mode::EVAL).unwrap();

        let mut cache = model.empty_cache();
        // An unknown id on the very first call, which has sized nothing yet.
        let unknown = ids(&[1, 99], 2);
        assert!(model.prefill(&unknown, &mut cache, Mode::EVAL).is_err());
        assert!(cache.is_empty());
        model
            .prefill(&ids(&[4, 5], 1), &mut cache, Mode::EVAL)
            .unwrap();
        // Another batch size, more tokens than fit, and an unknown id.
        for bad in [ids(&[1, 2, 3, 4], 2), ids(&[1; 7], 1), ids(&[1, 99], 1)] {
            assert!(model.prefill(&bad, &mut cache, Mode::EVAL).is_err());
            assert_eq!(cache.len(), 2);
        }
        let logits = model
            .prefill(&ids(&[6, 7], 1), &mut cache, Mode::EVAL)
            .unwrap();
        assert_close(&logits, &full.narrow(1, 3, 1).unwrap(), "after rejections");
    }

    /// Run `step` while the second block cannot, and expect the failure.
    fn failing_late(
        model: &mut DecoderTransformer,
        step: impl FnOnce(&mut DecoderTransformer) -> Result<Tensor>,
    ) {
        let device = model.token_embedding.weight().value().device();
        let mut misfit = Linear::new(3, 3, &device, &mut Rng::seed(0)).unwrap();
        std::mem::swap(&mut model.blocks[1].feed_forward2, &mut misfit);
        assert!(step(model).is_err());
        std::mem::swap(&mut model.blocks[1].feed_forward2, &mut misfit);
    }

    #[test]
    fn a_step_that_fails_in_a_late_layer_leaves_no_trace() {
        for device in devices() {
            let mut model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(4)).unwrap();
            model.to_device(&device).unwrap();
            let ids = Tensor::from_vec(vec![4i64, 5, 6, 7], [1, 4], &device).unwrap();
            let full = model.logits(&ids, Mode::EVAL).unwrap();
            let token = ids.narrow(1, 2, 1).unwrap();
            for mode in [Mode::EVAL, Mode::EVAL.recorded()] {
                let mut cache = model.empty_cache();
                // On an empty cache, with another batch size than the next call.
                let wide = Tensor::from_vec(vec![1i64, 2, 3, 4], [2, 2], &device).unwrap();
                failing_late(&mut model, |model| model.prefill(&wide, &mut cache, mode));
                assert!(cache.is_empty());
                let prompt = ids.narrow(1, 0, 2).unwrap();
                model.prefill(&prompt, &mut cache, Mode::EVAL).unwrap();

                failing_late(&mut model, |model| {
                    model.logits_cached(&token, &mut cache, mode)
                });
                assert_eq!(cache.len(), 2);
                let label = format!("{device}, {mode:?}");
                let step = model.logits_cached(&token, &mut cache, Mode::EVAL).unwrap();
                assert!(
                    step.node().is_none(),
                    "{label}: an untraced step has a graph"
                );
                assert_close(&step, &full.narrow(1, 2, 1).unwrap(), &label);
            }
        }
    }

    /// The gradient reaches a recorded prefix through a step that records
    /// nothing itself.
    #[test]
    fn an_unrecorded_step_stays_connected_to_a_recorded_prefix() {
        let mut model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(4)).unwrap();
        let ids = Tensor::from_vec(vec![4i64, 5, 6], [1, 3], &CPU).unwrap();
        let mut cache = model.empty_cache();
        let prompt = ids.narrow(1, 0, 2).unwrap();
        model
            .prefill(&prompt, &mut cache, Mode::EVAL.recorded())
            .unwrap();
        let token = ids.narrow(1, 2, 1).unwrap();
        let step = model.logits_cached(&token, &mut cache, Mode::EVAL).unwrap();
        let grads = step.sum_all().unwrap().backward().unwrap();
        assert!(grads.norm().unwrap() > 0.0);
    }

    /// The cached prefix stays part of the graph when parameters are recorded.
    #[test]
    fn gradients_flow_through_the_cache() {
        let mut model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(4)).unwrap();
        let ids = Tensor::from_vec(vec![4i64, 5, 6, 7], [1, 4], &CPU).unwrap();
        let mode = Mode::EVAL.recorded();
        let last = |logits: &Tensor| logits.narrow(1, logits.dims()[1] - 1, 1);

        let full = last(&model.logits(&ids, mode).unwrap()).unwrap();
        let expected = full.sum_all().unwrap().backward().unwrap();
        let mut cache = model.empty_cache();
        model
            .prefill(&ids.narrow(1, 0, 2).unwrap(), &mut cache, mode)
            .unwrap();
        for position in 2..4 {
            let token = ids.narrow(1, position, 1).unwrap();
            let step = model.logits_cached(&token, &mut cache, mode).unwrap();
            if position == 3 {
                let actual = step.sum_all().unwrap().backward().unwrap();
                let (actual, expected) = (actual.norm().unwrap(), expected.norm().unwrap());
                assert!(
                    (actual - expected).abs() < 1e-4 * expected,
                    "{actual} vs {expected}"
                );
            }
        }
    }

    /// A scratch checkpoint path, removed when the test ends however it ends.
    struct Scratch(std::path::PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Scratch {
            Scratch(std::env::temp_dir().join(format!(
                "rstorch-transformer-{tag}-{}.safetensors",
                std::process::id()
            )))
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The config section is as untrusted as the tensors: a few digits in it
    /// must not be able to request memory the file does not back up.
    #[test]
    fn a_config_the_tensors_do_not_back_is_rejected_before_construction() {
        let model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(5)).unwrap();
        let mut honest = Envelope::new();
        crate::persist::save_model_state(&model, &mut honest).unwrap();

        const MAX: usize = usize::MAX;
        let hostile = [
            ("vocab", config().with_vocab_size(MAX / 8)),
            ("vocab overflow", config().with_vocab_size(MAX)),
            ("sequence", config().with_max_seq_len(MAX / 8)),
            ("layers", config().with_num_layers(MAX)),
            ("one layer too many", config().with_num_layers(3)),
            ("feed-forward", config().with_feed_forward_dim(MAX / 8)),
            ("width", config().with_embed_dim(MAX / 8).with_num_heads(1)),
            (
                "everything",
                TransformerConfig::new(MAX, MAX, MAX, MAX, MAX).with_feed_forward_dim(MAX),
            ),
        ];
        let limits = Limits::default().with_max_total_bytes(1 << 20);
        let file = Scratch::new("hostile");
        for (name, config) in hostile {
            for mut envelope in [honest.clone(), Envelope::new()] {
                envelope.set_section("config", config.encode()).unwrap();
                envelope.save(&file.0, &limits).unwrap();
                let result = DecoderTransformer::load_checkpoint(&file.0, &CPU, &limits);
                assert!(
                    matches!(result, Err(Error::Persistence { .. })),
                    "{name}: {:?}",
                    result.err()
                );
            }
        }
    }

    #[test]
    fn a_model_round_trips_in_its_own_dtype() {
        let file = Scratch::new("dtype");
        for (dtype, config) in [
            (DType::F32, config()),
            (DType::F16, config()),
            (DType::BF16, config()),
            (DType::F32, gpt2_config()),
            (DType::F16, gpt2_config()),
        ] {
            let mut model = DecoderTransformer::new(config, &CPU, &mut Rng::seed(6)).unwrap();
            model.to_dtype(dtype).unwrap();
            model.save_checkpoint(&file.0, &Limits::default()).unwrap();

            let restored =
                DecoderTransformer::load_checkpoint(&file.0, &CPU, &Limits::default()).unwrap();
            assert_eq!(restored.config(), model.config());
            let (mut saved, mut loaded) = (Envelope::new(), Envelope::new());
            crate::persist::save_model_state(&model, &mut saved).unwrap();
            crate::persist::save_model_state(&restored, &mut loaded).unwrap();
            assert_eq!(loaded, saved, "{dtype}");
        }
    }

    #[test]
    fn a_checkpoint_mixing_float_dtypes_is_rejected() {
        let mut model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(7)).unwrap();
        let mut envelope = Envelope::new();
        crate::persist::save_model_state(&model, &mut envelope).unwrap();
        model.to_dtype(DType::F16).unwrap();
        let mut half = Envelope::new();
        crate::persist::save_model_state(&model, &mut half).unwrap();
        let path = "output.weight";
        envelope.insert_tensor(path, half.tensor(path).unwrap().clone());
        envelope.set_section("config", config().encode()).unwrap();

        let file = Scratch::new("mixed");
        envelope.save(&file.0, &Limits::default()).unwrap();
        let error = DecoderTransformer::load_checkpoint(&file.0, &CPU, &Limits::default())
            .err()
            .expect("mixed dtypes must not load");
        assert!(matches!(error, Error::Persistence { .. }), "{error}");
        assert!(error.to_string().contains(path), "{error}");
    }

    /// Extra tensors must be refused from the file alone. Building the model
    /// first and letting the state dict disagree afterwards gives the same
    /// verdict at the cost of a whole model.
    #[test]
    fn tensors_the_config_does_not_account_for_are_rejected_before_construction() {
        let model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(10)).unwrap();
        let mut envelope = Envelope::new();
        crate::persist::save_model_state(&model, &mut envelope).unwrap();

        let error = config()
            .with_num_layers(1)
            .check_tensors(&envelope)
            .unwrap_err();
        assert!(matches!(error, Error::Persistence { .. }), "{error}");
        assert!(error.to_string().contains("blocks.1."), "{error}");

        // Optimizer tensors share the envelope without belonging to the model.
        let moment = envelope.tensor("output.bias").unwrap().clone();
        envelope.insert_tensor("optim.output.bias.m", moment);
        config().check_tensors(&envelope).unwrap();
    }

    /// The loader never casts, so any dtype the device can store loads, and the
    /// calling thread's fusion setting cannot change the outcome.
    #[test]
    fn an_f64_checkpoint_loads_the_same_with_and_without_fusion() {
        let model = DecoderTransformer::new(config(), &CPU, &mut Rng::seed(11)).unwrap();
        let mut envelope = Envelope::new();
        for (path, tensor) in model.state_dict().unwrap() {
            let wide = tensor.to_vec::<f32>().unwrap();
            let wide = wide.into_iter().map(f64::from).collect();
            let wide = Tensor::from_vec(wide, tensor.dims(), &CPU).unwrap();
            envelope.insert_tensor(path, crate::checkpoint::to_host_tensor(&wide).unwrap());
        }
        envelope.set_section("config", config().encode()).unwrap();
        let file = Scratch::new("f64");
        envelope.save(&file.0, &Limits::default()).unwrap();

        for fusion in [false, true] {
            let _guard = crate::lazy::set_fusion(fusion);
            let mut restored =
                DecoderTransformer::load_checkpoint(&file.0, &CPU, &Limits::default()).unwrap();
            let ids = Tensor::from_vec(vec![1i64, 2, 3], [1, 3], &CPU).unwrap();
            let logits = restored.logits(&ids, Mode::EVAL).unwrap();
            assert_eq!(logits.to_vec::<f64>().unwrap().len(), 3 * 11);
            let mut loaded = Envelope::new();
            crate::persist::save_model_state(&restored, &mut loaded).unwrap();
            assert_eq!(loaded.tensors(), envelope.tensors(), "fusion {fusion}");

            // Metal cannot store F64: the refusal says which dtype and device.
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                let metal = Device::Metal(0);
                if Tensor::zeros([1], DType::F32, &metal).is_err() {
                    continue; // no usable Metal device on this machine
                }
                let error =
                    DecoderTransformer::load_checkpoint(&file.0, &metal, &Limits::default())
                        .err()
                        .expect("Metal has no F64 storage");
                assert!(matches!(error, Error::Persistence { .. }), "{error}");
                let text = error.to_string();
                assert!(text.contains("f64") && text.contains("metal"), "{text}");
            }
        }
    }
}
