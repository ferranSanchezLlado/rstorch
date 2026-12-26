//! Recurrent layers: [`Rnn`], [`Lstm`], [`Gru`] and their single-step cells.
//!
//! All six types share one implementation. A [`Weights`] is one direction of
//! one layer — the four `PyTorch` parameters — and a [`Step`] runs the
//! recurrence they parameterize, named by its [`Kind`], over a sequence. A
//! cell wraps one `Weights`; a layer wraps a [`Stack`] of them.
//!
//! # Where the work goes
//!
//! The input projection `x·W_ihᵀ + b` does not depend on the hidden state, so
//! it is computed once for the whole sequence as a single matmul over
//! `[seq * batch, input]`. Only the hidden recurrence is inherently
//! sequential, and only it is in the loop. Everything runs time-major
//! internally, which makes each step's row a contiguous slice.

use crate::backend::cpu::host::try_from_fn;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::nn::{Dropout, Forward, Mode, Module, Param, Visitor, VisitorMut};
use crate::rng::Rng;
use crate::tensor::Tensor;
use std::alloc::Layout;

/// Which recurrence to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Tanh,
    Relu,
    Lstm,
    Gru,
}

impl Kind {
    /// How many `hidden_size`-wide blocks the weights stack along their
    /// leading axis.
    fn gates(self) -> usize {
        match self {
            Kind::Tanh | Kind::Relu => 1,
            Kind::Lstm => 4,
            Kind::Gru => 3,
        }
    }
}

/// The recurrent state as a flat list of tensors — `[h]`, or `[h, c]` for the
/// LSTM — so seeding, freezing and collecting it are written once.
trait State: Sized {
    const PARTS: usize;
    fn parts(&self) -> Vec<Tensor>;
    fn from_parts(parts: Vec<Tensor>) -> Self;
}

impl State for Tensor {
    const PARTS: usize = 1;

    fn parts(&self) -> Vec<Tensor> {
        vec![self.clone()]
    }

    fn from_parts(mut parts: Vec<Tensor>) -> Tensor {
        parts.swap_remove(0)
    }
}

/// The state of an [`Lstm`] or [`LstmCell`]: the hidden state and the cell
/// state.
///
/// ```
/// # use rstorch::nn::LstmState;
/// # use rstorch::{DType, Device, Tensor};
/// let zeros = Tensor::zeros([2, 4], DType::F32, &Device::Cpu)?;
/// let state = LstmState::new(zeros.clone(), zeros);
/// assert_eq!(state.h.dims(), state.c.dims());
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LstmState {
    /// The hidden state, which is also the layer's output at that step.
    pub h: Tensor,
    /// The cell state.
    pub c: Tensor,
}

impl LstmState {
    /// Pair a hidden state with a cell state.
    #[must_use]
    pub fn new(h: Tensor, c: Tensor) -> LstmState {
        LstmState { h, c }
    }

    /// The same values with no autograd graph behind them, as
    /// [`Tensor::detach`]. Call it on a state carried into the next training
    /// chunk; see [`RecurrentInput`].
    #[must_use]
    pub fn detach(&self) -> LstmState {
        LstmState::new(self.h.detach(), self.c.detach())
    }
}

impl State for LstmState {
    const PARTS: usize = 2;

    fn parts(&self) -> Vec<Tensor> {
        vec![self.h.clone(), self.c.clone()]
    }

    fn from_parts(mut parts: Vec<Tensor>) -> LstmState {
        let c = parts.swap_remove(1);
        LstmState::new(parts.swap_remove(0), c)
    }
}

/// The [`Forward`] input of the recurrent layers: the sequences, the optional
/// initial state, and the optional sequence lengths.
///
/// `S` is the state type: a [`Tensor`] for [`Rnn`] and [`Gru`], an
/// [`LstmState`] for [`Lstm`]. It is inferred from the layer the input is
/// passed to, so it rarely has to be written. Each state tensor is
/// `[num_layers * directions, batch, hidden_size]`.
///
/// ```
/// # use rstorch::nn::{Forward, Gru, Mode, RecurrentInput};
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// # let mut rng = Rng::seed(0);
/// let mut gru = Gru::new(3, 8, &dev, &mut rng)?;
/// let x = Tensor::rand([2, 5, 3], DType::F32, &dev, &mut rng)?;
///
/// // The second sequence is only three steps long.
/// let input = RecurrentInput::new(x, None).with_lengths([5, 3]);
/// let (output, state) = gru.forward(&input, Mode::EVAL)?;
/// assert_eq!(output.dims(), &[2, 5, 8]);
/// assert_eq!(state.dims(), &[1, 2, 8]);
/// # Ok(())
/// # }
/// ```
///
/// # Training on a long sequence in chunks
///
/// A state returned under a recording [`Mode`] carries the graph that produced
/// it. Passed on as it is, the next chunk's backward pass runs through every
/// earlier chunk again, and each step costs more than the last. Detach the
/// state between chunks — truncated backpropagation through time — to carry
/// its value and leave the graph behind:
///
/// ```
/// # use rstorch::nn::{Forward, Lstm, Mode, RecurrentInput};
/// # use rstorch::optim::Sgd;
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// # let mut rng = Rng::seed(0);
/// # let mut optimizer = Sgd::new(0.1);
/// let mut lstm = Lstm::new(3, 8, &dev, &mut rng)?;
/// let long = Tensor::rand([2, 20, 3], DType::F32, &dev, &mut rng)?;
///
/// let mut state = None;
/// for chunk in long.chunk(4, 1)? {
///     let (output, last) = lstm.forward(&RecurrentInput::new(chunk, state), Mode::TRAIN)?;
///     optimizer.step(&mut lstm, output.mean_all()?.backward()?)?;
///     state = Some(last.detach());
/// }
/// // Nothing is left to differentiate through.
/// assert!(state.unwrap().h.sum_all()?.backward().is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RecurrentInput<S = Tensor> {
    /// The input sequences, `[batch, seq, input_size]`.
    pub x: Tensor,
    /// The initial state; `None` starts from zeros.
    pub state: Option<S>,
    /// The real length of each sequence in a right-padded batch; `None` means
    /// every sequence is full length. See
    /// [`with_lengths`](RecurrentInput::with_lengths).
    pub lengths: Option<Vec<usize>>,
}

impl<S> RecurrentInput<S> {
    /// An input whose sequences are all full length. `state` is positional
    /// rather than defaulted, so forgetting to carry it between chunks of one
    /// sequence is visible at the call site.
    #[must_use]
    pub fn new(x: Tensor, state: Option<S>) -> RecurrentInput<S> {
        RecurrentInput {
            x,
            state,
            lengths: None,
        }
    }

    /// Mark sequence `i` of a right-padded batch as `lengths[i]` steps long.
    ///
    /// Past its end a sequence's state is frozen and its output is zero, so
    /// the final state is the one at its last real step and the padding
    /// values never matter — in the reverse direction too, which starts at
    /// the last real step. This is what `PyTorch` spells
    /// `pack_padded_sequence`, except that the lengths need not be sorted and
    /// may be zero: an empty sequence's output is all zeros and its final
    /// state is its initial state.
    ///
    /// [`pad_sequences`](crate::data::pad_sequences) makes such a batch, but
    /// returns the padding mask attention takes. The lengths come from what it
    /// was given: `sequences.iter().map(|s| s.dims()[0]).collect::<Vec<_>>()`.
    #[must_use]
    pub fn with_lengths(mut self, lengths: impl Into<Vec<usize>>) -> RecurrentInput<S> {
        self.lengths = Some(lengths.into());
        self
    }
}

/// The shape of a recurrent layer: sizes, depth, directions, biases, dropout,
/// and an [`Rnn`]'s nonlinearity. Shared by [`Rnn`], [`Lstm`] and [`Gru`].
///
/// ```
/// # use rstorch::nn::{Lstm, ModuleExt, RecurrentConfig};
/// # use rstorch::{Device, Rng};
/// # fn main() -> rstorch::Result<()> {
/// let config = RecurrentConfig::new(10, 20)
///     .with_num_layers(2)
///     .with_bidirectional(true)
///     .with_dropout(0.1);
/// let lstm = Lstm::from_config(config, &Device::Cpu, &mut Rng::seed(0))?;
/// assert!(lstm.state_dict()?.contains_key("weight_ih_l1_reverse"));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RecurrentConfig {
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    bias: bool,
    dropout: f64,
    relu: bool,
}

impl RecurrentConfig {
    /// One forward layer with biases, no dropout and, for an [`Rnn`], `tanh`.
    #[must_use]
    pub fn new(input_size: usize, hidden_size: usize) -> RecurrentConfig {
        RecurrentConfig {
            input_size,
            hidden_size,
            num_layers: 1,
            bidirectional: false,
            bias: true,
            dropout: 0.0,
            relu: false,
        }
    }

    /// Stack `num_layers` layers, each consuming the previous one's output
    /// (default: 1).
    #[must_use]
    pub fn with_num_layers(mut self, num_layers: usize) -> RecurrentConfig {
        self.num_layers = num_layers;
        self
    }

    /// Also run every layer over the reversed sequence and concatenate the two
    /// outputs, forward first, on the feature axis (default: off).
    #[must_use]
    pub fn with_bidirectional(mut self, bidirectional: bool) -> RecurrentConfig {
        self.bidirectional = bidirectional;
        self
    }

    /// Drop activations with probability `p` **between** layers in training
    /// (default: 0). The last layer's output is never dropped, so this has no
    /// effect on a single layer.
    ///
    /// As with [`Dropout`], the random stream behind the masks is not part of
    /// the layer's state dictionary. Resuming a run exactly takes a
    /// [`TrainState`](crate::persist::TrainState), or
    /// [`ModuleExt::rng_states`](crate::nn::ModuleExt::rng_states), where the
    /// stream is named `dropout.rng` under the path of the layer.
    #[must_use]
    pub fn with_dropout(mut self, p: f64) -> RecurrentConfig {
        self.dropout = p;
        self
    }

    /// Omit both bias vectors of every layer.
    #[must_use]
    pub fn without_bias(mut self) -> RecurrentConfig {
        self.bias = false;
        self
    }

    /// Use `ReLU` instead of `tanh` (default: `tanh`). Only an [`Rnn`] has the
    /// choice; [`Lstm`] and [`Gru`] reject a config that sets this.
    #[must_use]
    pub fn with_relu(mut self) -> RecurrentConfig {
        self.relu = true;
        self
    }

    /// The width of the input's feature axis.
    pub fn input_size(&self) -> usize {
        self.input_size
    }

    /// The width of the hidden state in one direction.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// How many layers are stacked.
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Whether every layer runs in both directions.
    pub fn bidirectional(&self) -> bool {
        self.bidirectional
    }

    /// Whether the layers have bias vectors.
    pub fn bias(&self) -> bool {
        self.bias
    }

    /// The drop probability between layers.
    pub fn dropout(&self) -> f64 {
        self.dropout
    }

    /// Whether an [`Rnn`] uses `ReLU` rather than `tanh`.
    pub fn relu(&self) -> bool {
        self.relu
    }

    /// 2 when bidirectional, 1 otherwise.
    fn directions(&self) -> usize {
        1 + usize::from(self.bidirectional)
    }
}

/// One direction of one layer: the parameters `PyTorch` names `weight_ih`
/// (`[gates * hidden, input]`), `weight_hh` (`[gates * hidden, hidden]`),
/// `bias_ih` and `bias_hh` (`[gates * hidden]`).
struct Weights {
    weight_ih: Param,
    weight_hh: Param,
    /// `bias_ih` and `bias_hh`: a layer has both or neither.
    bias: Option<(Param, Param)>,
}

impl Weights {
    /// Every parameter from `U(-1/√hidden, 1/√hidden)`, in `PyTorch`'s order.
    fn new(
        op: &'static str,
        kind: Kind,
        (input_size, hidden_size): (usize, usize),
        bias: bool,
        device: &Device,
        rng: &mut Rng,
    ) -> Result<Weights> {
        if input_size == 0 || hidden_size == 0 {
            return Err(Error::invalid_arg(
                op,
                format!(
                    "input_size and hidden_size must be non-zero \
                     (got {input_size} and {hidden_size})"
                ),
            ));
        }
        // Both weights must be allocatable before either is drawn.
        let rows = kind
            .gates()
            .checked_mul(hidden_size)
            .filter(|rows| {
                let largest = rows.checked_mul(input_size.max(hidden_size));
                largest.is_some_and(|count| Layout::array::<f32>(count).is_ok())
            })
            .ok_or_else(|| {
                Error::invalid_arg(
                    op,
                    format!(
                        "the weights for input_size {input_size} and hidden_size {hidden_size} \
                         are too large to allocate"
                    ),
                )
            })?;

        let bound = 1.0 / (hidden_size as f64).sqrt();
        let mut draw = |dims: &[usize]| -> Result<Param> {
            let count = dims.iter().product();
            let values = try_from_fn(op, count, |_| rng.uniform(-bound, bound) as f32)?;
            Ok(Param::new(Tensor::from_vec(values, dims, device)?))
        };
        Ok(Weights {
            weight_ih: draw(&[rows, input_size])?,
            weight_hh: draw(&[rows, hidden_size])?,
            bias: if bias {
                Some((draw(&[rows])?, draw(&[rows])?))
            } else {
                None
            },
        })
    }

    fn input_size(&self) -> usize {
        self.weight_ih.value().dims()[1]
    }

    fn hidden_size(&self) -> usize {
        self.weight_hh.value().dims()[1]
    }

    /// Emit the parameters with `suffix` on every name. Hand-written rather
    /// than derived because a layer's names carry the layer and direction
    /// (`weight_ih_l0_reverse`) in the segment itself, not as a child path.
    fn visit(&self, suffix: &str, visitor: &mut Visitor) {
        visitor.param(&format!("weight_ih{suffix}"), &self.weight_ih);
        visitor.param(&format!("weight_hh{suffix}"), &self.weight_hh);
        if let Some((ih, hh)) = &self.bias {
            visitor.param(&format!("bias_ih{suffix}"), ih);
            visitor.param(&format!("bias_hh{suffix}"), hh);
        }
    }

    fn visit_mut(&mut self, suffix: &str, visitor: &mut VisitorMut) {
        visitor.param(&format!("weight_ih{suffix}"), &mut self.weight_ih);
        visitor.param(&format!("weight_hh{suffix}"), &mut self.weight_hh);
        if let Some((ih, hh)) = &mut self.bias {
            visitor.param(&format!("bias_ih{suffix}"), ih);
            visitor.param(&format!("bias_hh{suffix}"), hh);
        }
    }

    /// Project `x` (`[n, input]`) for every step at once, and bind the hidden
    /// weights for the steps of `kind` that consume it.
    fn project(&self, kind: Kind, x: &Tensor, mode: Mode) -> Result<(Tensor, Step)> {
        // Each bias stays with its own projection. Adding the two together up
        // front would save an add per step, but rounds differently: in half
        // precision it can lose an update that `PyTorch` keeps.
        let mut projected = x.matmul(&self.weight_ih.get(mode).transpose(0, 1)?)?;
        let mut bias_hh = None;
        if let Some((ih, hh)) = &self.bias {
            projected = projected.add(&ih.get(mode))?;
            bias_hh = Some(hh.get(mode));
        }
        let step = Step {
            kind,
            weight_hh: self.weight_hh.get(mode).transpose(0, 1)?,
            bias_hh,
        };
        Ok((projected, step))
    }
}

/// The hidden half of a recurrence, with its parameters read out once per
/// forward pass.
struct Step {
    kind: Kind,
    /// `W_hhᵀ`, `[hidden, gates * hidden]`.
    weight_hh: Tensor,
    bias_hh: Option<Tensor>,
}

impl Step {
    /// Run over a sequence, given its projected input flattened time-major to
    /// `[seq * batch, gates * hidden]`. Returns the hidden states stacked in
    /// **time** order (`[seq, batch, hidden]`) whichever way the recurrence
    /// ran, and the state after its last step.
    fn run(
        &self,
        projected: &Tensor,
        seq: usize,
        mut state: Vec<Tensor>,
        reverse: bool,
        padding: Option<&Padding>,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let (rows, width) = projected.dims2()?;
        let inputs = unstack(&projected.reshape([seq, rows / seq, width])?)?;
        let mut outputs = Vec::with_capacity(seq);
        for i in 0..seq {
            let t = if reverse { seq - 1 - i } else { i };
            state = match padding.filter(|p| t >= p.shortest) {
                None => self.apply(&inputs[t], &state)?,
                Some(padding) => {
                    // Selecting the old state afterwards is not enough: a step
                    // that overflows would still turn its zero cotangent into
                    // NaN on the way back. So an ended sequence also takes the
                    // step from zeros. Its input there is zero already, which
                    // leaves only the biases.
                    let ended = padding.mask.narrow(0, t, 1)?.squeeze(0)?;
                    let live = state
                        .iter()
                        .map(|part| part.masked_fill(&ended, 0.0))
                        .collect::<Result<Vec<_>>>()?;
                    self.apply(&inputs[t], &live)?
                        .iter()
                        .zip(&state)
                        .map(|(new, old)| ended.where_cond(old, new))
                        .collect::<Result<_>>()?
                }
            };
            outputs.push(state[0].clone());
        }
        if reverse {
            outputs.reverse();
        }
        let outputs: Vec<&Tensor> = outputs.iter().collect();
        Ok((Tensor::stack(&outputs, 0)?, state))
    }

    /// Advance `state` by one step, given that step's projected input
    /// (`[batch, gates * hidden]`).
    fn apply(&self, x: &Tensor, state: &[Tensor]) -> Result<Vec<Tensor>> {
        let h = &state[0];
        let mut hidden = h.matmul(&self.weight_hh)?;
        if let Some(bias) = &self.bias_hh {
            hidden = hidden.add(bias)?;
        }
        match self.kind {
            Kind::Tanh => Ok(vec![x.add(&hidden)?.tanh()?]),
            Kind::Relu => Ok(vec![x.add(&hidden)?.relu()?]),
            Kind::Lstm => {
                let gates = x.add(&hidden)?.chunk(4, 1)?;
                let input = gates[0].sigmoid()?;
                let forget = gates[1].sigmoid()?;
                let candidate = gates[2].tanh()?;
                let output = gates[3].sigmoid()?;
                let c = forget.mul(&state[1])?.add(&input.mul(&candidate)?)?;
                Ok(vec![output.mul(&c.tanh()?)?, c])
            }
            Kind::Gru => {
                let x = x.chunk(3, 1)?;
                let hidden = hidden.chunk(3, 1)?;
                let reset = x[0].add(&hidden[0])?.sigmoid()?;
                let update = x[1].add(&hidden[1])?.sigmoid()?;
                let candidate = x[2].add(&reset.mul(&hidden[2])?)?.tanh()?;
                // (1 - z)·n + z·h
                Ok(vec![candidate.add(&update.mul(&h.sub(&candidate)?)?)?])
            }
        }
    }
}

/// Split `[n, ..]` into its `n` rows.
///
/// Halving recursively instead of narrowing each row out of `x` directly is
/// what keeps the backward pass from being quadratic in `n`: a narrow's
/// backward pads the cotangent to the size of the tensor it narrowed, so `n`
/// narrows of the whole sequence would write (and then add up) the whole
/// sequence `n` times. Halving writes it once per level, `log2(n)` times.
fn unstack(x: &Tensor) -> Result<Vec<Tensor>> {
    let n = x.dims()[0];
    if n == 1 {
        return Ok(vec![x.squeeze(0)?]);
    }
    let mut rows = unstack(&x.narrow(0, 0, n / 2)?)?;
    rows.extend(unstack(&x.narrow(0, n / 2, n - n / 2)?)?);
    Ok(rows)
}

/// Which positions of a right-padded batch are past their sequence's end.
struct Padding {
    /// `[seq, batch, 1]`, `true` where the step is padding.
    mask: Tensor,
    /// The shortest length: before it no sequence has ended.
    shortest: usize,
}

impl Padding {
    /// `None` when no sequence is actually short.
    fn new(
        op: &'static str,
        lengths: &[usize],
        (batch, seq): (usize, usize),
        device: &Device,
    ) -> Result<Option<Padding>> {
        if lengths.len() != batch || lengths.iter().any(|&len| len > seq) {
            return Err(Error::invalid_arg(
                op,
                format!(
                    "lengths must hold one length of at most {seq} for each of the {batch} \
                     sequences, got {lengths:?}"
                ),
            ));
        }
        let shortest = lengths.iter().copied().min().unwrap_or(seq);
        if shortest == seq {
            return Ok(None);
        }
        let mask: Vec<bool> = (0..seq)
            .flat_map(|t| lengths.iter().map(move |&len| t >= len))
            .collect();
        Ok(Some(Padding {
            mask: Tensor::from_vec(mask, [seq, batch, 1], device)?,
            shortest,
        }))
    }
}

/// The caller's initial state, or zeros like `x`, as parts of shape `dims`.
fn initial_state<S: State>(
    op: &'static str,
    state: Option<&S>,
    dims: &[usize],
    x: &Tensor,
) -> Result<Vec<Tensor>> {
    let Some(state) = state else {
        return Ok(vec![Tensor::zeros(dims, x.dtype(), &x.device())?; S::PARTS]);
    };
    let parts = state.parts();
    for part in &parts {
        if part.dims() != dims {
            return Err(Error::shape_mismatch(op, dims, part.shape()));
        }
        if part.device() != x.device() {
            return Err(Error::device_mismatch(op, x.device(), part.device()));
        }
        if part.dtype() != x.dtype() {
            return Err(Error::dtype_mismatch(op, x.dtype(), part.dtype()));
        }
    }
    Ok(parts)
}

/// Check that `x` has `rank` axes and `input_size` features.
fn check_input(op: &'static str, x: &Tensor, rank: usize, input_size: usize) -> Result<()> {
    if x.rank() != rank {
        return Err(Error::RankMismatch {
            op,
            expected: rank,
            got: x.rank(),
        });
    }
    if x.dims()[rank - 1] != input_size {
        let mut expected = x.dims().to_vec();
        expected[rank - 1] = input_size;
        return Err(Error::shape_mismatch(op, expected, x.shape()));
    }
    Ok(())
}

/// Run a constructor that draws from `rng`, advancing it only on success, so a
/// rejected construction does not change what the next one draws.
fn drawing<T>(rng: &mut Rng, build: impl FnOnce(&mut Rng) -> Result<T>) -> Result<T> {
    let mut draws = rng.clone();
    let built = build(&mut draws)?;
    *rng = draws;
    Ok(built)
}

/// The stacked, optionally bidirectional layer behind [`Rnn`], [`Lstm`] and
/// [`Gru`].
struct Stack {
    /// `Tanh` for every [`Rnn`]: which of its two nonlinearities to use is the
    /// config's to say.
    kind: Kind,
    config: RecurrentConfig,
    /// Layer-major, forward direction before reverse — the order of the
    /// state's leading axis.
    weights: Vec<Weights>,
    dropout: Dropout,
}

impl Stack {
    fn new(
        op: &'static str,
        kind: Kind,
        config: RecurrentConfig,
        device: &Device,
        rng: &mut Rng,
    ) -> Result<Stack> {
        if config.num_layers == 0 {
            return Err(Error::invalid_arg(op, "num_layers must be non-zero"));
        }
        if config.relu && kind != Kind::Tanh {
            return Err(Error::invalid_arg(
                op,
                "only an Rnn can use ReLU as its nonlinearity",
            ));
        }
        // Rejects a bad probability before any weight is drawn. The real layer
        // comes last, where it splits the stream after the weights.
        Dropout::new(config.dropout, &mut rng.clone())?;
        let mut weights = Vec::new();
        config
            .num_layers
            .checked_mul(config.directions())
            .and_then(|count| weights.try_reserve_exact(count).ok())
            .ok_or_else(|| {
                Error::invalid_arg(
                    op,
                    format!("{} layers are too many to allocate", config.num_layers),
                )
            })?;
        for layer in 0..config.num_layers {
            let input_size = if layer == 0 {
                config.input_size
            } else {
                config.hidden_size * config.directions()
            };
            for _ in 0..config.directions() {
                let sizes = (input_size, config.hidden_size);
                weights.push(Weights::new(op, kind, sizes, config.bias, device, rng)?);
            }
        }
        let dropout = Dropout::new(config.dropout, rng)?;
        Ok(Stack {
            kind,
            config,
            weights,
            dropout,
        })
    }

    /// `PyTorch`'s name suffix for the `index`-th [`Weights`].
    fn suffix(directions: usize, index: usize) -> String {
        let reverse = if index % directions == 1 {
            "_reverse"
        } else {
            ""
        };
        format!("_l{}{reverse}", index / directions)
    }

    fn visit(&self, visitor: &mut Visitor) {
        for (i, weights) in self.weights.iter().enumerate() {
            weights.visit(&Stack::suffix(self.config.directions(), i), visitor);
        }
        // The name is part of the file format of `persist::TrainState`.
        visitor.module("dropout", &self.dropout);
    }

    fn visit_mut(&mut self, visitor: &mut VisitorMut) {
        for (i, weights) in self.weights.iter_mut().enumerate() {
            weights.visit_mut(&Stack::suffix(self.config.directions(), i), visitor);
        }
        visitor.module("dropout", &mut self.dropout);
    }

    fn forward<S: State>(
        &mut self,
        op: &'static str,
        input: &RecurrentInput<S>,
        mode: Mode,
    ) -> Result<(Tensor, S)> {
        check_input(op, &input.x, 3, self.config.input_size)?;
        let (batch, seq, _) = input.x.dims3()?;
        if seq == 0 {
            return Err(Error::invalid_arg(op, "the sequence axis is empty"));
        }
        let padding = match &input.lengths {
            Some(lengths) => Padding::new(op, lengths, (batch, seq), &input.x.device())?,
            None => None,
        };
        let state_dims = [self.weights.len(), batch, self.config.hidden_size];
        let initial = initial_state(op, input.state.as_ref(), &state_dims, &input.x)?;

        let mut x = input.x.transpose(0, 1)?;
        // Every layer reads zeros at the padded steps, and so does the caller:
        // a frozen state left there could overflow in the next layer's dropout
        // or projection, and reach the weights' gradients as a NaN.
        let clear_padding = |x: Tensor| match &padding {
            Some(padding) => x.masked_fill(&padding.mask, 0.0),
            None => Ok(x),
        };
        x = clear_padding(x)?;
        let kind = if self.config.relu {
            Kind::Relu
        } else {
            self.kind
        };
        let mut finals: Vec<Vec<Tensor>> = vec![Vec::new(); S::PARTS];
        for (layer, directions) in self.weights.chunks(self.config.directions()).enumerate() {
            if layer > 0 {
                x = self.dropout.forward(&x, mode)?;
            }
            let flat = x.reshape([seq * batch, directions[0].input_size()])?;
            let mut outputs = Vec::with_capacity(directions.len());
            for (direction, weights) in directions.iter().enumerate() {
                let index = layer * directions.len() + direction;
                let state = initial
                    .iter()
                    .map(|part| part.narrow(0, index, 1)?.squeeze(0))
                    .collect::<Result<Vec<_>>>()?;
                let (projected, step) = weights.project(kind, &flat, mode)?;
                let (output, last) =
                    step.run(&projected, seq, state, direction == 1, padding.as_ref())?;
                outputs.push(output);
                for (all, part) in finals.iter_mut().zip(last) {
                    all.push(part);
                }
            }
            x = match outputs.as_slice() {
                [forward, reverse] => Tensor::cat(&[forward, reverse], 2)?,
                _ => outputs.swap_remove(0),
            };
            x = clear_padding(x)?;
        }
        let finals = finals
            .iter()
            .map(|parts| Tensor::stack(&parts.iter().collect::<Vec<_>>(), 0))
            .collect::<Result<Vec<_>>>()?;
        Ok((x.transpose(0, 1)?, S::from_parts(finals)))
    }
}

/// The parts of a cell's API that do not depend on which recurrence it runs.
macro_rules! cell {
    ($cell:ident, $kind:expr, $state:ty) => {
        impl $cell {
            /// A cell with biases, every parameter drawn from
            /// `U(-1/√hidden_size, 1/√hidden_size)`.
            ///
            /// # Errors
            ///
            #[doc = concat!("[`Error::InvalidArg`] (`op: \"", stringify!($cell), "::new\"`) if either")]
            /// size is zero or the weights are too large to address, and
            /// [`Error::Backend`] if the host cannot allocate them. `rng` is
            /// not advanced on an error.
            pub fn new(
                input_size: usize,
                hidden_size: usize,
                device: &Device,
                rng: &mut Rng,
            ) -> Result<$cell> {
                const OP: &str = concat!(stringify!($cell), "::new");
                let sizes = (input_size, hidden_size);
                Ok($cell {
                    kind: $kind,
                    weights: drawing(rng, |rng| {
                        Weights::new(OP, $kind, sizes, true, device, rng)
                    })?,
                })
            }

            /// Drop both bias vectors.
            #[must_use]
            pub fn without_bias(mut self) -> $cell {
                self.weights.bias = None;
                self
            }

            /// The width of the input's feature axis.
            pub fn input_size(&self) -> usize {
                self.weights.input_size()
            }

            /// The width of the hidden state.
            pub fn hidden_size(&self) -> usize {
                self.weights.hidden_size()
            }

            /// Advance `state` (zeros when `None`) by one step: `x` is
            /// `[batch, input_size]`, every state tensor `[batch, hidden_size]`.
            ///
            /// # Errors
            ///
            /// [`Error::RankMismatch`] or [`Error::ShapeMismatch`] if `x` or
            /// the state has the wrong shape, [`Error::DeviceMismatch`] or
            /// [`Error::DTypeMismatch`] if the state disagrees with `x`, and
            /// whatever the underlying ops report if `x` disagrees with the
            /// parameters.
            pub fn step(&self, x: &Tensor, state: Option<&$state>, mode: Mode) -> Result<$state> {
                const OP: &str = concat!(stringify!($cell), "::step");
                check_input(OP, x, 2, self.input_size())?;
                let dims = [x.dims()[0], self.hidden_size()];
                let state = initial_state(OP, state, &dims, x)?;
                let (projected, step) = self.weights.project(self.kind, x, mode)?;
                Ok(State::from_parts(step.apply(&projected, &state)?))
            }
        }

        impl Module for $cell {
            fn visit(&self, visitor: &mut Visitor) {
                self.weights.visit("", visitor);
            }

            fn visit_mut(&mut self, visitor: &mut VisitorMut) {
                self.weights.visit_mut("", visitor);
            }
        }

        impl std::fmt::Debug for $cell {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(
                    f,
                    concat!(stringify!($cell), "({} -> {}{})"),
                    self.input_size(),
                    self.hidden_size(),
                    if self.kind == Kind::Relu { ", relu" } else { "" }
                )
            }
        }
    };
}

/// The parts of a sequence layer's API that do not depend on which recurrence
/// it runs.
macro_rules! layer {
    ($layer:ident, $kind:expr, $state:ty) => {
        impl $layer {
            /// A single forward layer with biases. Use
            #[doc = concat!("[`from_config`](", stringify!($layer), "::from_config) for a deeper or bidirectional one.")]
            ///
            /// # Errors
            ///
            #[doc = concat!("As [`from_config`](", stringify!($layer), "::from_config).")]
            pub fn new(
                input_size: usize,
                hidden_size: usize,
                device: &Device,
                rng: &mut Rng,
            ) -> Result<$layer> {
                $layer::from_config(RecurrentConfig::new(input_size, hidden_size), device, rng)
            }

            /// A layer of the shape `config` describes, every parameter drawn
            /// from `U(-1/√hidden_size, 1/√hidden_size)`.
            ///
            /// # Errors
            ///
            /// [`Error::InvalidArg`] if a size or the layer count is zero or
            /// too large to address, the dropout probability is outside
            /// `[0, 1)`, or an [`Lstm`] or [`Gru`] is asked for
            /// [`ReLU`](RecurrentConfig::with_relu), and [`Error::Backend`] if
            /// the host cannot allocate the weights. `rng` is not advanced on
            /// an error.
            pub fn from_config(
                config: RecurrentConfig,
                device: &Device,
                rng: &mut Rng,
            ) -> Result<$layer> {
                const OP: &str = concat!(stringify!($layer), "::from_config");
                Ok($layer {
                    stack: drawing(rng, |rng| Stack::new(OP, $kind, config, device, rng))?,
                })
            }

            /// The sizes and options this layer was built with.
            pub fn config(&self) -> &RecurrentConfig {
                &self.stack.config
            }
        }

        impl Forward<RecurrentInput<$state>> for $layer {
            /// The last layer's output at every step
            /// (`[batch, seq, directions * hidden_size]`) and the final state.
            type Output = (Tensor, $state);

            /// Run the whole sequence.
            ///
            /// # Errors
            ///
            /// [`Error::RankMismatch`] or [`Error::ShapeMismatch`] if the
            /// input or the initial state has the wrong shape,
            /// [`Error::InvalidArg`] for an empty sequence axis or lengths
            /// that do not describe the batch, [`Error::DeviceMismatch`] or
            /// [`Error::DTypeMismatch`] if the state disagrees with the input,
            /// and whatever the underlying ops report if the input disagrees
            /// with the parameters.
            fn forward(
                &mut self,
                input: &RecurrentInput<$state>,
                mode: Mode,
            ) -> Result<(Tensor, $state)> {
                self.stack
                    .forward(concat!(stringify!($layer), "::forward"), input, mode)
            }
        }

        impl Module for $layer {
            fn visit(&self, visitor: &mut Visitor) {
                self.stack.visit(visitor);
            }

            fn visit_mut(&mut self, visitor: &mut VisitorMut) {
                self.stack.visit_mut(visitor);
            }
        }

        impl std::fmt::Debug for $layer {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let config = self.config();
                write!(
                    f,
                    concat!(stringify!($layer), "({} -> {}, layers={}{}{})"),
                    config.input_size,
                    config.hidden_size,
                    config.num_layers,
                    if config.bidirectional {
                        ", bidirectional"
                    } else {
                        ""
                    },
                    if config.relu { ", relu" } else { "" }
                )
            }
        }
    };
}

/// One step of an Elman network: `h' = tanh(W_ih·x + b_ih + W_hh·h + b_hh)`.
///
/// Parameter paths and shapes are `PyTorch`'s `nn.RNNCell`: `weight_ih`
/// `[hidden, input]`, `weight_hh` `[hidden, hidden]`, `bias_ih` and `bias_hh`
/// `[hidden]`. The state is a `[batch, hidden]` tensor.
///
/// ```
/// # use rstorch::nn::{Mode, RnnCell};
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// let cell = RnnCell::new(3, 8, &dev, &mut Rng::seed(0))?;
/// let x = Tensor::ones([2, 3], DType::F32, &dev)?;
/// let h = cell.step(&x, None, Mode::EVAL)?;
/// let h = cell.step(&x, Some(&h), Mode::EVAL)?;
/// assert_eq!(h.dims(), &[2, 8]);
/// # Ok(())
/// # }
/// ```
pub struct RnnCell {
    kind: Kind,
    weights: Weights,
}

cell!(RnnCell, Kind::Tanh, Tensor);

impl RnnCell {
    /// Use `ReLU` instead of `tanh`.
    #[must_use]
    pub fn with_relu(mut self) -> RnnCell {
        self.kind = Kind::Relu;
        self
    }

    /// Whether this cell uses `ReLU` rather than `tanh`.
    pub fn relu(&self) -> bool {
        self.kind == Kind::Relu
    }
}

/// One step of a long short-term memory network.
///
/// ```text
/// i, f, g, o = split(W_ih·x + b_ih + W_hh·h + b_hh)
/// c' = σ(f)·c + σ(i)·tanh(g)
/// h' = σ(o)·tanh(c')
/// ```
///
/// Parameter paths, shapes and gate order are `PyTorch`'s `nn.LSTMCell`:
/// `weight_ih` `[4 * hidden, input]`, `weight_hh` `[4 * hidden, hidden]`,
/// `bias_ih` and `bias_hh` `[4 * hidden]`. The state is an [`LstmState`] of
/// two `[batch, hidden]` tensors.
///
/// ```
/// # use rstorch::nn::{LstmCell, Mode};
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// let cell = LstmCell::new(3, 8, &dev, &mut Rng::seed(0))?;
/// let x = Tensor::ones([2, 3], DType::F32, &dev)?;
/// let state = cell.step(&x, None, Mode::EVAL)?;
/// let state = cell.step(&x, Some(&state), Mode::EVAL)?;
/// assert_eq!(state.h.dims(), &[2, 8]);
/// # Ok(())
/// # }
/// ```
pub struct LstmCell {
    kind: Kind,
    weights: Weights,
}

cell!(LstmCell, Kind::Lstm, LstmState);

/// One step of a gated recurrent unit.
///
/// ```text
/// r = σ(W_ir·x + b_ir + W_hr·h + b_hr)
/// z = σ(W_iz·x + b_iz + W_hz·h + b_hz)
/// n = tanh(W_in·x + b_in + r·(W_hn·h + b_hn))
/// h' = (1 - z)·n + z·h
/// ```
///
/// This is `PyTorch`'s variant, which applies the reset gate *after* the
/// hidden projection; the original paper applies it before. Parameter paths,
/// shapes and gate order are `nn.GRUCell`'s: `weight_ih` `[3 * hidden, input]`,
/// `weight_hh` `[3 * hidden, hidden]`, `bias_ih` and `bias_hh` `[3 * hidden]`.
/// The state is a `[batch, hidden]` tensor.
///
/// ```
/// # use rstorch::nn::{GruCell, Mode};
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// let cell = GruCell::new(3, 8, &dev, &mut Rng::seed(0))?;
/// let x = Tensor::ones([2, 3], DType::F32, &dev)?;
/// let h = cell.step(&x, None, Mode::EVAL)?;
/// let h = cell.step(&x, Some(&h), Mode::EVAL)?;
/// assert_eq!(h.dims(), &[2, 8]);
/// # Ok(())
/// # }
/// ```
pub struct GruCell {
    kind: Kind,
    weights: Weights,
}

cell!(GruCell, Kind::Gru, Tensor);

/// An Elman network over a `[batch, seq, input_size]` sequence: [`RnnCell`]
/// applied at every step, optionally stacked and bidirectional.
///
/// Called through [`Forward`] with a [`RecurrentInput`]; the output is the
/// last layer's hidden state at every step (`[batch, seq, directions *
/// hidden_size]`) and the final hidden state of every layer and direction
/// (`[num_layers * directions, batch, hidden_size]`).
///
/// Parameter paths are `PyTorch`'s `nn.RNN` — `weight_ih_l0`, `weight_hh_l0`,
/// `bias_ih_l0`, `bias_hh_l0`, then `_l1`…, with `_reverse` appended for the
/// backward direction — so its `state_dict` loads unchanged. It holds these
/// parameters and nothing else; see [`RecurrentConfig::with_dropout`] for
/// what else a resumed run needs.
///
/// To keep some of them fixed while the rest of a model trains, put them in an
/// optimizer group with a zero learning rate, matched by path:
///
/// ```
/// # use rstorch::nn::{Forward, Mode, ModuleExt, RecurrentInput, Rnn};
/// # use rstorch::optim::Adam;
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// # let mut rnn = Rnn::new(3, 8, &dev, &mut Rng::seed(0))?;
/// # let x = Tensor::ones([2, 5, 3], DType::F32, &dev)?;
/// let mut optimizer =
///     Adam::new(1e-3).group(|path| path.starts_with("weight_hh"), |g| g.lr_scale(0.0));
/// # let before = rnn.state_dict()?;
/// let (output, _) = rnn.forward(&RecurrentInput::new(x, None), Mode::TRAIN)?;
/// optimizer.step(&mut rnn, output.sum_all()?.backward()?)?;
/// # let after = rnn.state_dict()?;
/// # let same = |p: &str| before[p].to_vec::<f32>().unwrap() == after[p].to_vec::<f32>().unwrap();
/// # assert!(same("weight_hh_l0") && !same("weight_ih_l0"));
/// # Ok(())
/// # }
/// ```
///
/// # Example
///
/// ```
/// # use rstorch::nn::{Forward, Mode, RecurrentInput, Rnn};
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// let mut rnn = Rnn::new(3, 8, &dev, &mut Rng::seed(0))?;
/// let x = Tensor::ones([2, 5, 3], DType::F32, &dev)?;
/// let (output, h) = rnn.forward(&RecurrentInput::new(x, None), Mode::EVAL)?;
/// assert_eq!(output.dims(), &[2, 5, 8]);
/// assert_eq!(h.dims(), &[1, 2, 8]);
/// # Ok(())
/// # }
/// ```
pub struct Rnn {
    stack: Stack,
}

layer!(Rnn, Kind::Tanh, Tensor);

impl Rnn {
    /// Use `ReLU` instead of `tanh` in every layer: shorthand for building from
    /// a config with [`RecurrentConfig::with_relu`].
    #[must_use]
    pub fn with_relu(mut self) -> Rnn {
        self.stack.config = self.stack.config.with_relu();
        self
    }
}

/// A long short-term memory network over a `[batch, seq, input_size]`
/// sequence: [`LstmCell`] applied at every step, optionally stacked and
/// bidirectional.
///
/// Called through [`Forward`] with a [`RecurrentInput`]; the output is the
/// last layer's hidden state at every step (`[batch, seq, directions *
/// hidden_size]`) and the final [`LstmState`] of every layer and direction
/// (each tensor `[num_layers * directions, batch, hidden_size]`).
///
/// Parameter paths are `PyTorch`'s `nn.LSTM`, as described on [`Rnn`], which also
/// covers checkpoints and keeping parameters fixed.
///
/// ```
/// # use rstorch::nn::{Forward, Lstm, Mode, RecurrentConfig, RecurrentInput};
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// let config = RecurrentConfig::new(3, 8).with_num_layers(2).with_dropout(0.2);
/// let mut lstm = Lstm::from_config(config, &dev, &mut Rng::seed(0))?;
/// let x = Tensor::ones([2, 5, 3], DType::F32, &dev)?;
/// let (output, state) = lstm.forward(&RecurrentInput::new(x, None), Mode::TRAIN)?;
/// assert_eq!(output.dims(), &[2, 5, 8]);
/// assert_eq!(state.c.dims(), &[2, 2, 8]);
/// # Ok(())
/// # }
/// ```
pub struct Lstm {
    stack: Stack,
}

layer!(Lstm, Kind::Lstm, LstmState);

/// A gated recurrent unit network over a `[batch, seq, input_size]` sequence:
/// [`GruCell`] applied at every step, optionally stacked and bidirectional.
///
/// Called through [`Forward`] with a [`RecurrentInput`]; the output is the
/// last layer's hidden state at every step (`[batch, seq, directions *
/// hidden_size]`) and the final hidden state of every layer and direction
/// (`[num_layers * directions, batch, hidden_size]`).
///
/// Parameter paths are `PyTorch`'s `nn.GRU`, as described on [`Rnn`], which also
/// covers checkpoints and keeping parameters fixed.
///
/// ```
/// # use rstorch::nn::{Forward, Gru, Mode, RecurrentConfig, RecurrentInput};
/// # use rstorch::{DType, Device, Rng, Tensor};
/// # fn main() -> rstorch::Result<()> {
/// # let dev = Device::Cpu;
/// let config = RecurrentConfig::new(3, 8).with_bidirectional(true);
/// let mut gru = Gru::from_config(config, &dev, &mut Rng::seed(0))?;
/// let x = Tensor::ones([2, 5, 3], DType::F32, &dev)?;
/// let (output, h) = gru.forward(&RecurrentInput::new(x, None), Mode::EVAL)?;
/// assert_eq!(output.dims(), &[2, 5, 16]);
/// assert_eq!(h.dims(), &[2, 2, 8]);
/// # Ok(())
/// # }
/// ```
pub struct Gru {
    stack: Stack,
}

layer!(Gru, Kind::Gru, Tensor);

#[cfg(test)]
mod tests;
