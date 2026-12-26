//! The machinery both optimizers share: path-predicate parameter groups, the
//! parameter walk that makes the `MissingGrad` check loud, and the step
//! skeleton around each optimizer's update formula.
//!
//! `Sgd` and `Adam` differ only in their per-parameter update formula, the
//! moment state that formula keeps, and the scalars a checkpoint carries.
//! Everything around it — resolving hyperparameters for a dotted path,
//! validating the gradient set, advancing step clocks, widening and narrowing
//! values, swapping them in, and writing the whole lot into an envelope — is
//! [`Engine`], so the two cannot drift. What each optimizer supplies is one
//! [`Rule`] impl.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::autograd::{GradKey, Grads};
use crate::backend::FusedOp;
use crate::backend::cpu::fused::optimizer_step_in_place;
use crate::backend::deferred::{self, Deferred};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::nn::visit::{Leaf, LeafMut, visit_all, visit_all_mut};
use crate::nn::{Module, Param};
use crate::persist::Envelope;
use crate::storage::Storage;
use crate::tensor::Tensor;

use super::state::{self, Incoming, IncomingParam};

/// One optimizer, reduced to what only it can supply: the shape of a parameter
/// group, the buffers it carries between updates, its two formulas, and the
/// scalars it persists.
///
/// A rule value holds an optimizer's *non*-group configuration (Adam's
/// `decoupled` flag); the base learning rate, the groups, the buffers and the
/// clocks are [`Engine`]'s, because they are the same for both.
pub(crate) trait Rule: Copy {
    /// One parameter group's hyperparameters
    /// ([`SgdGroup`](crate::optim::SgdGroup), [`AdamGroup`](crate::optim::AdamGroup)).
    type Hyper: Copy;
    /// What one parameter carries between updates (SGD's optional velocity,
    /// Adam's `m`/`v` pair).
    type Buffers;

    /// How this optimizer names itself in an error message ("SGD"/"Adam").
    const NAME: &'static str;
    /// The `kind` tag of a saved state section ("sgd"/"adam").
    const KIND: &'static str;
    /// Exactly the hyperparameter names a checkpoint carries, `lr` included.
    const HYPERS: &'static [&'static str];

    /// This group's learning-rate multiplier. The effective rate is always
    /// `optimizer lr × scale`, which is what keeps `set_lr` and the schedules
    /// moving every group together — so the engine, not the rule, applies it.
    fn lr_scale(hyper: &Self::Hyper) -> f64;

    /// Reject out-of-range scalars for a parameter accumulated in `dtype`, given
    /// the effective learning rate and the step clock its update will use.
    fn check(&self, dtype: DType, hyper: Self::Hyper, lr: f64, clock: u64) -> Result<()>;

    /// The buffers a parameter shaped like `weights` starts from.
    fn start(&self, weights: &Tensor) -> Result<Self::Buffers>;

    /// The update formula for one parameter: returns the new value, and leaves
    /// in [`Update::buffers`] what the next update carries forward. An error
    /// leaves them as they were.
    fn update(&self, update: Update<'_, Self>) -> Result<Tensor>;

    /// The hyperparameters this optimizer persists beyond `lr`, which the
    /// engine writes itself.
    fn hypers(&self, base: Self::Hyper) -> Vec<(&'static str, f64)>;

    /// One parameter's buffers under the names [`decode`](Rule::decode) reads
    /// them back by.
    fn buffers(buffers: &Self::Buffers) -> Vec<(&'static str, &Tensor)>;

    /// The buffers the next update of a parameter of `dtype` will read.
    fn read_by_update(
        buffers: &Self::Buffers,
        hyper: Self::Hyper,
        dtype: DType,
    ) -> [Option<&Tensor>; 2];

    /// Whether an updated parameter with these buffers has fewer than it might.
    fn lacks_buffer(_buffers: &Self::Buffers) -> bool {
        false
    }

    /// Whether an update with `hyper` of a parameter accumulated in `dtype`
    /// leaves every buffer behind.
    fn keeps_buffers(_hyper: Self::Hyper, _dtype: DType) -> bool {
        true
    }

    /// Take a checkpoint's hyperparameters, rejecting a file this optimizer
    /// cannot resume. Called on a *copy* of the optimizer's configuration, so a
    /// rejection here has changed nothing.
    fn adopt(&mut self, base: &mut Self::Hyper, incoming: &Incoming) -> Result<()>;

    /// Rebuild one parameter's buffers from a checkpoint. Adam refuses half a
    /// moment pair here. SGD cannot say yet whether a velocity is missing, since
    /// that depends on the parameter's group: see
    /// [`lacks_buffer`](Rule::lacks_buffer).
    fn decode(&self, decode: Decode<'_>) -> Result<Self::Buffers>;
}

/// A parameter-path predicate: given a dotted visitor path
/// (`blocks.3.attn.qkv.weight`), does this group apply?
pub(crate) type PathPredicate = Box<dyn Fn(&str) -> bool + Send + Sync>;

/// A group's override: the group's hyperparameters as a function of the
/// optimizer's base hyperparameters. Stored as a function (not a snapshot) so
/// a group states only its *differences* and later changes to the base — a
/// `set_lr`, a builder call made after the group — still reach it.
type Override<H> = Box<dyn Fn(H) -> H + Send + Sync>;

/// Base hyperparameters plus path-predicate overrides.
///
/// The first predicate that matches a path wins; a path no predicate matches
/// gets the base hyperparameters unchanged.
pub(crate) struct Groups<H> {
    base: H,
    overrides: Vec<(PathPredicate, Override<H>)>,
}

impl<H: Clone> Groups<H> {
    /// Start from `base` with no groups.
    pub(crate) fn new(base: H) -> Groups<H> {
        Groups {
            base,
            overrides: Vec::new(),
        }
    }

    /// The base hyperparameters (what an unmatched path gets).
    pub(crate) fn base(&self) -> &H {
        &self.base
    }

    /// Mutate the base hyperparameters (the optimizer's own builder methods).
    pub(crate) fn base_mut(&mut self) -> &mut H {
        &mut self.base
    }

    /// Append a group: paths matching `predicate` get `configure(base)`.
    pub(crate) fn push(
        &mut self,
        predicate: impl Fn(&str) -> bool + Send + Sync + 'static,
        configure: impl Fn(H) -> H + Send + Sync + 'static,
    ) {
        self.overrides
            .push((Box::new(predicate), Box::new(configure)));
    }

    /// The hyperparameters in force for `path` — the first matching group's
    /// override applied to the base, or the base itself.
    pub(crate) fn resolve(&self, path: &str) -> H {
        self.resolve_with_base(self.base.clone(), path)
    }

    /// [`resolve`](Self::resolve) against a caller-supplied base instead of the
    /// stored one.
    ///
    /// Group predicates and overrides are *code*, so they are never persisted;
    /// a checkpoint carries only the base hyperparameters. Restoring one
    /// therefore needs the effective value for a path under the **saved** base
    /// but the **current** overrides, without mutating the optimizer before its
    /// validation has finished.
    pub(crate) fn resolve_with_base(&self, base: H, path: &str) -> H {
        for (matches, configure) in &self.overrides {
            if matches(path) {
                return configure(base);
            }
        }
        base
    }
}

/// One parameter's optimizer state: its own step clock plus whatever moment
/// buffers the rule keeps.
///
/// The clock lives out here rather than inside each rule's buffers so that
/// advancing it, persisting it and reporting it are written once.
pub(crate) struct ParamState<B> {
    pub(crate) clock: u64,
    pub(crate) buffers: B,
}

/// An optimizer's per-parameter state, keyed by gradient identity rather than
/// by path: a parameter that moves in the module tree keeps its own moments.
pub(crate) type States<B> = HashMap<GradKey, ParamState<B>>;

/// What planning decided for one parameter: the only source the update reads
/// these values from.
///
/// Group predicates and overrides are arbitrary closures, so resolving them
/// again during the mutating walk could yield values nobody range-checked.
struct Planned<H> {
    /// The path the hyperparameters were resolved for.
    path: String,
    hyper: H,
    /// The effective learning rate: the base rate times the group's scale.
    lr: f64,
    /// This parameter's own step count once the update lands.
    clock: u64,
    /// Whether the dry mutable walk has reached this parameter.
    reached: bool,
}

/// Every parameter one step will update.
type Plan<H> = HashMap<GradKey, Planned<H>>;

/// Everything one parameter's update formula is handed, with the parts that are
/// the same for both optimizers already done.
pub(crate) struct Update<'a, R: Rule> {
    /// The hyperparameters in force for this parameter's path — the same values
    /// the pre-pass range-checked.
    pub(crate) hyper: R::Hyper,
    /// The effective learning rate: the optimizer's base rate times this
    /// group's [`lr_scale`](Rule::lr_scale).
    pub(crate) lr: f64,
    /// The parameter's current value, widened to its accumulation dtype.
    pub(crate) weights: Tensor,
    /// The gradient, in the same (wide) dtype as `weights`.
    pub(crate) grad: Tensor,
    /// This parameter's buffers as the last update left them, or as
    /// [`start`](Rule::start) made them.
    pub(crate) buffers: &'a mut R::Buffers,
    /// This parameter's **own** step count once this update lands: `1` for a
    /// first update, whatever the optimizer's global `steps` says.
    pub(crate) clock: u64,
}

/// Everything one parameter's buffers are decoded from, on the way back in.
pub(crate) struct Decode<'a> {
    /// The dotted path the checkpoint filed this parameter under.
    pub(crate) path: &'a str,
    /// Its saved clock and its host-side buffers, by name.
    pub(crate) saved: &'a IncomingParam,
    /// The parameter itself, to check those buffers against.
    pub(crate) value: &'a Tensor,
}

/// One optimizer's whole state — base learning rate, the rule's own
/// configuration, parameter groups, per-parameter buffers and step clocks, and
/// the global step count — and the operations over it that `Sgd` and `Adam`
/// share verbatim.
pub(crate) struct Engine<R: Rule> {
    lr: f64,
    /// The rule's own configuration (Adam's `decoupled` flag): data the
    /// optimizer owns outright, with no invariant here to protect.
    pub(crate) rule: R,
    groups: Groups<R::Hyper>,
    state: States<R::Buffers>,
    steps: u64,
    /// Whether hyperparameters or groups were changed after a step, so that a
    /// parameter can lack a buffer that its next update would read.
    reconfigured: bool,
}

impl<R: Rule> Engine<R> {
    /// A fresh optimizer at learning rate `lr`, with `base` as the
    /// hyperparameters of every unmatched path and no groups yet.
    pub(crate) fn new(lr: f64, rule: R, base: R::Hyper) -> Engine<R> {
        Engine {
            lr,
            rule,
            groups: Groups::new(base),
            state: States::new(),
            steps: 0,
            reconfigured: false,
        }
    }

    /// Mutate the base hyperparameters (the optimizer's builder methods).
    pub(crate) fn base_mut(&mut self) -> &mut R::Hyper {
        self.reconfigured |= !self.state.is_empty();
        self.groups.base_mut()
    }

    /// Append a parameter group; the first matching predicate wins.
    pub(crate) fn group(
        &mut self,
        predicate: impl Fn(&str) -> bool + Send + Sync + 'static,
        configure: impl Fn(R::Hyper) -> R::Hyper + Send + Sync + 'static,
    ) {
        self.reconfigured |= !self.state.is_empty();
        self.groups.push(predicate, configure);
    }

    /// The current base learning rate.
    pub(crate) fn lr(&self) -> f64 {
        self.lr
    }

    /// Set the base learning rate — the hook every schedule uses.
    pub(crate) fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    /// How many times [`step`](Self::step) has **succeeded**.
    pub(crate) fn steps(&self) -> u64 {
        self.steps
    }

    /// The number of updates `param` has had from this optimizer, and `0` for
    /// one it has never updated.
    pub(crate) fn param_steps(&self, param: &Param) -> u64 {
        self.state
            .get(&param.grad_key())
            .map_or(0, |entry| entry.clock)
    }

    /// The one read-only walk of a step: validate every parameter and gradient,
    /// and record what the update will need.
    ///
    /// For every non-frozen parameter, in walk order: its step clock — absent
    /// for a parameter this optimizer has never updated — must have room for one
    /// more update, [`Rule::check`] must accept the hyperparameters resolved for
    /// that path together with the clock value the step would give it, and it
    /// must be a float tensor with a gradient of matching shape, dtype and
    /// device, and so must the buffers this update reads: a parameter converted
    /// after an earlier step left them behind. No parameter, frozen or not, may
    /// be visited twice. In particular a non-frozen parameter with no gradient
    /// is [`Error::MissingGrad`] naming its path, never a silent skip.
    ///
    /// Hyperparameters are range-checked here, before a single `Param::set`. The
    /// kernel checks them too, but it runs once per parameter *during* the
    /// mutating walk, so an out-of-range value in a group that matches only some
    /// parameters would stop the step half-applied — with the already-updated
    /// parameters' clocks advanced and `steps` not, which no retry can repair.
    /// `optim`'s module docs promise the opposite.
    ///
    /// The whole walk runs before anything is reported, and the kinds of
    /// rejection are ranked: an exhausted clock, then an invalid hyperparameter,
    /// then everything else, each wherever in the walk it was met. Which one a
    /// caller sees is observable, so the order is part of the contract rather
    /// than an accident.
    fn plan(&self, op: &'static str, model: &dyn Module, grads: &Grads) -> Result<Plan<R::Hyper>> {
        // Every parameter this optimizer has updated before is likely in this
        // step too.
        let mut plan: Plan<R::Hyper> = HashMap::with_capacity(self.state.len());
        let mut frozen: HashMap<GradKey, String> = HashMap::new();
        let mut exhausted = None;
        let mut invalid = None;
        let mut rejected = None;
        visit_all(model, &mut |path, leaf| {
            let Leaf::Param(param) = leaf else {
                return;
            };
            let key = param.grad_key();
            let first = plan.get(&key).map(|planned| &planned.path);
            if let Some(first) = first.or_else(|| frozen.get(&key)) {
                rejected.get_or_insert_with(|| Error::InvalidArg {
                    op,
                    msg: format!(
                        "one parameter is visited twice (as `{first}` and as `{path}`): the \
                         optimizer would step it twice in one update. Own a tied parameter \
                         once and write both uses inline"
                    ),
                });
            }
            if param.is_frozen() {
                frozen.insert(key, path.to_string());
                return;
            }
            let state = self.state.get(&key);
            let Some(clock) = state.map_or(0, |state| state.clock).checked_add(1) else {
                exhausted.get_or_insert_with(|| path.to_string());
                return;
            };
            if invalid.is_some() {
                return;
            }
            let hyper = self.groups.resolve(path);
            let lr = self.lr * R::lr_scale(&hyper);
            let dtype = param.value().dtype().accumulation_dtype();
            if let Err(error) = self.rule.check(dtype, hyper, lr, clock) {
                invalid = Some(error);
                return;
            }
            if rejected.is_some() {
                return;
            }
            let checked = check_gradient(op, path, param, grads).and_then(|()| match state {
                Some(state) => check_buffers::<R>(op, param.value(), &state.buffers, hyper),
                None => Ok(()),
            });
            if let Err(error) = checked {
                rejected = Some(error);
                return;
            }
            plan.insert(
                key,
                Planned {
                    path: path.to_string(),
                    hyper,
                    lr,
                    clock,
                    reached: false,
                },
            );
        });
        if let Some(path) = exhausted {
            return Err(Error::InvalidArg {
                op,
                msg: format!(
                    "{} step clock for parameter `{path}` cannot be advanced past u64::MAX",
                    R::NAME
                ),
            });
        }
        match invalid.or(rejected) {
            Some(error) => Err(error),
            None => Ok(plan),
        }
    }

    /// The first parameter, gradient or state that a step would read and that is
    /// known to be invalid. This does not wait for the device to find out. A step
    /// on a bad batch can still go through, but then the next ones are refused,
    /// from when the device has got that far.
    fn known_failure(&self, model: &dyn Module, grads: &Grads) -> Option<Arc<dyn Deferred>> {
        let mut known = None;
        visit_all(model, &mut |path, leaf| {
            let Leaf::Param(param) = leaf else {
                return;
            };
            let value = param.value();
            if known.is_some() || param.is_frozen() || value.device().is_cpu() {
                return;
            }
            let key = param.grad_key();
            known = value.known_failure().or_else(|| grads.known_failure(key));
            if let (None, Some(state)) = (&known, self.state.get(&key)) {
                let hyper = self.groups.resolve(path);
                let read = R::read_by_update(&state.buffers, hyper, value.dtype());
                let mut read = read.into_iter().flatten();
                known = read.find_map(Tensor::known_failure);
            }
        });
        known
    }

    /// One optimizer step over `model`, consuming `grads`.
    ///
    /// Three walks, because a half-applied step is exactly the silent-corruption
    /// class this library exists to remove:
    ///
    /// 1. [`plan`](Self::plan) validates everything the read-only walk reports
    ///    and records the hyperparameters and clock of every update;
    /// 2. [`check_mutable_walk`] proves, touching no value, that the mutable walk
    ///    reaches exactly the planned parameters under their planned paths;
    /// 3. the mutable walk runs again and consumes the plan. For each parameter
    ///    it widens the value and the gradient to the accumulation dtype, calls
    ///    [`Rule::update`] for the new value and buffers, narrows the value back
    ///    to the parameter's own dtype and records the new state.
    ///
    /// Between the last two, a walk that only looks refuses what a device
    /// [is known](Self::known_failure) to have failed at.
    ///
    /// Nothing has been modified if any of those refuses. The third
    /// can only be stopped by a backend failure, or by a module whose mutable
    /// walk differs between two consecutive calls. The latter is an error here
    /// rather than an undo: holding every old value and buffer until the walk
    /// ends would double the optimizer's memory for the sake of a module that
    /// breaks [`Module`]'s contract.
    ///
    /// A panic in the third walk (a thread pool that cannot start, a module's own
    /// code) leaves the same thing behind as an error there: parameters it had
    /// reached are updated, state and clocks included, and the one it was at and
    /// all later ones are as they were before the step.
    ///
    /// `steps` advances only once the whole walk has succeeded, so a rejected
    /// step leaves the schedule and the model agreeing about how far the run got.
    ///
    /// Frozen parameters are skipped legitimately, because freezing is explicit.
    /// Gradient entries for anything the walk does not reach (a traced input, a
    /// parameter of another model) are dropped with `grads`.
    pub(crate) fn step(&mut self, model: &mut dyn Module, mut grads: Grads) -> Result<()> {
        const OP: &str = "step";
        let next_steps = self.steps.checked_add(1).ok_or_else(|| Error::InvalidArg {
            op: OP,
            msg: format!(
                "{} global step clock cannot be advanced past u64::MAX",
                R::NAME
            ),
        })?;
        let mut plan = self.plan(OP, model, &grads)?;
        check_mutable_walk(OP, model, &mut plan)?;
        // Last, because what is known grows all the time.
        if let Some(failure) = deferred::undisturbed(|| self.known_failure(model, &grads)) {
            return Err(deferred::report(&*failure));
        }

        let mut failure = None;
        visit_all_mut(model, &mut |path, leaf| {
            if failure.is_some() {
                return;
            }
            let LeafMut::Param(param) = leaf else {
                return;
            };
            if param.is_frozen() {
                return;
            }
            failure = match plan.remove(&param.grad_key()) {
                Some(planned) if planned.path == path => {
                    self.update_param(OP, param, planned, &mut grads).err()
                }
                _ => Some(unstable_walk(OP, path)),
            };
        });
        if let Some(error) = failure {
            return Err(error);
        }
        if let Some(planned) = plan.values().next() {
            return Err(unstable_walk(OP, &planned.path));
        }

        if crate::lazy::enabled() {
            let mut roots = Vec::new();
            visit_all(model, &mut |_, leaf| {
                roots.push(match leaf {
                    Leaf::Param(param) => param.value().clone(),
                    Leaf::Buffer(tensor) => tensor.clone(),
                });
            });
            let values: Vec<&Tensor> = roots.iter().collect();
            crate::lazy::flush_tensors(&values)?;
        }
        // The public clock counts only steps whose final realization boundary
        // succeeded. A deferred backend failure is still fatal and may have
        // partially applied the update, but it must not advance this counter.
        self.steps = next_steps;
        Ok(())
    }

    /// Apply one planned update: the only place a step writes to a parameter or
    /// to this optimizer's per-parameter state.
    fn update_param(
        &mut self,
        op: &'static str,
        param: &mut Param,
        planned: Planned<R::Hyper>,
        grads: &mut Grads,
    ) -> Result<()> {
        let key = param.grad_key();
        // Drained *wide*: planning already checked the gradient against the
        // parameter's own dtype, and both optimizers widen to the accumulation
        // dtype anyway, so narrowing here would only throw precision away (see
        // `Grads::take_wide`).
        let grad = grads.take_wide(key)?.ok_or(Error::MissingGrad {
            op,
            path: planned.path,
        })?;
        let dtype = param.value().dtype();
        // Wide arithmetic: an f16/bf16 parameter's moments are kept in f32 and
        // the replacement value is narrowed back exactly once, at the end.
        let acc = dtype.accumulation_dtype();
        let clock = planned.clock;
        let weights = param.value().to_dtype(acc)?;
        let mut started = None;
        let buffers = match self.state.get_mut(&key) {
            Some(state) => &mut state.buffers,
            None => started.insert(self.rule.start(&weights)?),
        };
        let next = self.rule.update(Update {
            hyper: planned.hyper,
            lr: planned.lr,
            weights,
            grad: grad.to_dtype(acc)?,
            buffers,
            clock,
        })?;
        param.set(next.to_dtype(dtype)?)?;
        if let Some(buffers) = started {
            self.state.insert(key, ParamState { clock, buffers });
        } else if let Some(state) = self.state.get_mut(&key) {
            state.clock = clock;
        }
        Ok(())
    }

    /// Write this optimizer's state into `envelope`, keyed by `model`'s dotted
    /// paths. Groups are *not* saved: they are closures.
    pub(crate) fn save(&self, model: &dyn Module, envelope: &mut Envelope) -> Result<()> {
        let mut hypers = vec![("lr", self.lr)];
        hypers.extend(self.rule.hypers(*self.groups.base()));
        // Groups are closures of the user's, and asking them has side effects if
        // they have. So only ask where the answer is not known.
        let is_unstarted = |path: &str, value: &Tensor, state: &ParamState<R::Buffers>| {
            self.reconfigured
                && state.clock > 0
                && R::lacks_buffer(&state.buffers)
                && R::keeps_buffers(
                    self.groups.resolve(path),
                    value.dtype().accumulation_dtype(),
                )
        };
        let steps = self.steps;
        state::store::<R>(envelope, &hypers, steps, model, &self.state, is_unstarted)
    }

    /// Refuse a `model` that is not the one this optimizer trained, or that was
    /// converted since. [`save`](Self::save) leaves out what `model` does not
    /// have, which for a whole training run would lose moments without a word,
    /// and writes what [`load_run`](Self::load_run) refuses.
    pub(crate) fn check_trained(&self, model: &dyn Module) -> Result<()> {
        const OP: &str = "TrainState::new";
        let base = *self.groups.base();
        self.rule.check(DType::F64, base, self.lr, 1)?;
        let known: HashSet<GradKey> = param_paths(model).into_iter().map(|(_, key)| key).collect();
        let foreign = self.state.keys().filter(|key| !known.contains(key)).count();
        if foreign > 0 {
            return Err(Error::invalid_arg(
                OP,
                format!(
                    "the optimizer has state for {foreign} parameter(s) that this model does not \
                     have: it trained another model, or one of the model's `Param`s was replaced \
                     since. To drop that state, put the optimizer's `save_state` into an \
                     `Envelope` and give that back to its `load_state`, both with this model"
                ),
            ));
        }
        let values = param_values(model);
        for (path, key) in param_paths(model) {
            let Some(state) = self.state.get(&key) else {
                continue;
            };
            if state.clock == 0 || state.clock > self.steps {
                return Err(Error::invalid_arg(
                    OP,
                    format!(
                        "`{path}` has {} updates in {} steps of the optimizer, which no run of \
                         successful steps can have",
                        state.clock, self.steps
                    ),
                ));
            }
            let value = &values[&path];
            let dtype = value.dtype().accumulation_dtype();
            for (name, buffer) in R::buffers(&state.buffers) {
                if buffer.dtype() != dtype || buffer.dims() != value.dims() {
                    return Err(Error::invalid_arg(
                        OP,
                        format!(
                            "the optimizer's `{name}` of `{path}` is {} {}, which a parameter of \
                             dtype {} cannot be resumed with: the model was converted after a step",
                            buffer.dtype(),
                            buffer.shape(),
                            value.dtype()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Restore the state [`save`](Self::save) wrote, resolving paths against
    /// `model`.
    ///
    /// All-or-nothing: the hyperparameters are adopted onto copies, range
    /// checked, and every buffer is decoded and checked against its parameter
    /// before *any* of this optimizer's own state is replaced.
    ///
    /// The groups are asked last, because asking may have side effects.
    pub(crate) fn load(&mut self, model: &dyn Module, envelope: &Envelope) -> Result<()> {
        self.adopt(model, state::load(envelope, R::KIND)?)
    }

    /// [`load`](Self::load), refusing clocks that no run can have.
    pub(crate) fn load_run(&mut self, model: &dyn Module, envelope: &Envelope) -> Result<()> {
        let incoming = state::load(envelope, R::KIND)?;
        incoming.check_clocks()?;
        self.adopt(model, incoming)
    }

    fn adopt(&mut self, model: &dyn Module, incoming: Incoming) -> Result<()> {
        incoming.expect_hypers(R::HYPERS)?;
        let lr = incoming.hyper("lr")?;
        let mut rule = self.rule;
        let mut base = *self.groups.base();
        rule.adopt(&mut base, &incoming)?;
        // Whatever the groups make of them, and also if every parameter is
        // frozen, these have to be numbers that some parameter could use.
        rule.check(DType::F64, base, lr, 1)?;
        let restored = state::restore(model, &incoming, &rule)?;
        self.check_adopted(model, &incoming, &restored, &rule, lr, base)?;

        self.lr = lr;
        self.rule = rule;
        *self.groups.base_mut() = base;
        self.steps = incoming.steps();
        self.state = restored;
        self.reconfigured = incoming.params().values().any(|param| param.unstarted);
        Ok(())
    }

    /// Range-check hyperparameters read off disk, against the same validator
    /// [`plan`](Self::plan) uses, before they are committed.
    ///
    /// Without this a file carrying `lr=-1` or `beta1=nan` loads successfully
    /// and then makes every subsequent `step` fail while planning, with no
    /// way to repair the optimizer — the opposite of the all-or-nothing load
    /// this method's caller documents. The clock is `1` rather than the
    /// restored count: the checked quantity is the *scalars*, and every
    /// reachable clock produces a bias correction in the same validated range.
    ///
    /// Whether a velocity is *required* depends on the momentum in force for a
    /// parameter's group as well, not on the base the file recorded. A group
    /// that sets `momentum(0.0)` keeps none however large the base is, and one
    /// that sets a non-zero momentum over a zero base keeps one.
    fn check_adopted(
        &self,
        model: &dyn Module,
        incoming: &Incoming,
        restored: &States<R::Buffers>,
        rule: &R,
        lr: f64,
        base: R::Hyper,
    ) -> Result<()> {
        let mut result = Ok(());
        visit_all(model, &mut |path, leaf| {
            let Leaf::Param(param) = leaf else {
                return;
            };
            let lacking = restored
                .get(&param.grad_key())
                .filter(|state| state.clock > 0 && R::lacks_buffer(&state.buffers));
            if result.is_err() || (param.is_frozen() && lacking.is_none()) {
                return;
            }
            let hyper = self.groups.resolve_with_base(base, path);
            let dtype = param.value().dtype().accumulation_dtype();
            if !param.is_frozen() {
                result = rule.check(dtype, hyper, lr * R::lr_scale(&hyper), 1);
            }
            let Some(state) = lacking.filter(|_| result.is_ok()) else {
                return;
            };
            result = match (
                R::keeps_buffers(hyper, dtype),
                incoming.params()[path].unstarted,
            ) {
                (true, false) => Err(Error::persistence(format!(
                    "optimizer state for `{path}` has no velocity buffer, but it was saved by a \
                     momentum run after {} update(s), which always writes one",
                    state.clock
                ))),
                (false, true) => Err(Error::persistence(format!(
                    "optimizer state says that `{path}` has yet to start a velocity, but its \
                     momentum is zero"
                ))),
                _ => Ok(()),
            };
        });
        result
    }
}

/// Clock pokes, so a test can reach an exhaustion an honest run would need 2⁶⁴
/// updates to hit. Kept out of the impl above, which is the real surface.
#[cfg(test)]
impl<R: Rule> Engine<R> {
    pub(crate) fn set_clock(&mut self, param: &Param, clock: u64) {
        self.state.get_mut(&param.grad_key()).unwrap().clock = clock;
    }

    pub(crate) fn set_steps(&mut self, steps: u64) {
        self.steps = steps;
    }
}

/// Require a float parameter with a gradient that matches it.
fn check_gradient(op: &'static str, path: &str, param: &Param, grads: &Grads) -> Result<()> {
    let value = param.value();
    if !value.dtype().is_float() {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "parameter `{path}` has dtype {}: only floating-point parameters \
                 can be optimized (an integer buffer is structure, not precision)",
                value.dtype()
            ),
        });
    }
    // Validate only the stored gradient metadata. The public `wrt` accessor
    // intentionally narrows reduced-precision gradients for callers; the
    // optimizer must not perform that conversion only to widen the value again
    // when it applies the update.
    grads
        .validate_wrt(param.grad_key(), value, op)
        .map_err(|error| match error {
            Error::NotTraced { .. } => Error::MissingGrad {
                op,
                path: path.to_string(),
            },
            error => error,
        })
}

/// Require the buffers the next update reads to match the parameter, in its
/// accumulation dtype.
fn check_buffers<R: Rule>(
    op: &'static str,
    value: &Tensor,
    buffers: &R::Buffers,
    hyper: R::Hyper,
) -> Result<()> {
    let expected = value.dtype().accumulation_dtype();
    let read = R::read_by_update(buffers, hyper, value.dtype());
    for buffer in read.into_iter().flatten() {
        if buffer.dtype() != expected {
            return Err(Error::dtype_mismatch(op, expected, buffer.dtype()));
        }
        if buffer.device() != value.device() {
            return Err(Error::device_mismatch(op, value.device(), buffer.device()));
        }
        if buffer.dims() != value.dims() {
            return Err(Error::shape_mismatch(op, value.dims(), buffer.dims()));
        }
    }
    Ok(())
}

/// Prove that the mutable walk reaches exactly the planned parameters, each
/// once and under its planned path, without touching a value.
///
/// A hand-written `Module` whose `visit_mut` forgets a leaf would otherwise
/// leave that parameter silently untrained, which is the same bug class as a
/// missing gradient and gets the same loud treatment (the sibling of the check
/// in [`ModuleExt::load_state_dict`](crate::nn::ModuleExt::load_state_dict)). One
/// that renames a leaf would have it updated under another name's
/// hyperparameters.
fn check_mutable_walk<H>(
    op: &'static str,
    model: &mut dyn Module,
    plan: &mut Plan<H>,
) -> Result<()> {
    let mut failure = None;
    visit_all_mut(model, &mut |path, leaf| {
        if failure.is_some() {
            return;
        }
        let LeafMut::Param(param) = leaf else {
            return;
        };
        if param.is_frozen() {
            return;
        }
        let problem = match plan.get_mut(&param.grad_key()) {
            Some(planned) if !planned.reached && planned.path == path => {
                planned.reached = true;
                return;
            }
            Some(planned) if !planned.reached => format!(
                "`{}` is emitted by visit_mut as `{path}`: the module's two walks \
                 disagree, so that parameter would be stepped with another one's \
                 hyperparameters",
                planned.path
            ),
            _ => format!(
                "`{path}` is emitted by visit_mut but was not validated by visit: \
                 the module's two walks disagree, so a parameter would be stepped \
                 unchecked or twice"
            ),
        };
        failure = Some(Error::InvalidArg { op, msg: problem });
    });
    if let Some(error) = failure {
        return Err(error);
    }
    match plan.values().find(|planned| !planned.reached) {
        Some(planned) => Err(Error::InvalidArg {
            op,
            msg: format!(
                "`{}` is emitted by visit but not by visit_mut: the module's two \
                 walks disagree, so that parameter would silently never be updated",
                planned.path
            ),
        }),
        None => Ok(()),
    }
}

/// The error for a mutable walk that changed after [`check_mutable_walk`] had
/// accepted it.
fn unstable_walk(op: &'static str, path: &str) -> Error {
    Error::InvalidArg {
        op,
        msg: format!(
            "`{path}` was not reached the same way by two consecutive visit_mut walks: \
             the module's walk is not stable, and the step may be partially applied"
        ),
    }
}

/// Run an optimizer kernel on the CPU, advancing the `state` tensors it reads
/// after the gradient, and return the new value of `weights`.
///
/// Optimizer state is private, so its buffers normally have no other holder and
/// are written in place. One that is shared (a checkpoint being written may hold
/// it) is replaced by an advanced copy instead. `weights` itself is never
/// written: clones of a parameter and live graphs keep the value they captured.
///
/// An error or a panic leaves `state` as it was. The kernel's loops cannot panic;
/// what can is entering a thread pool that fails to start, before they run.
pub(crate) fn step_on_cpu(
    op: FusedOp,
    weights: &Tensor,
    grad: &Tensor,
    state: &mut [&mut Tensor],
    scalars: &[f64],
) -> Result<Tensor> {
    let (param, grad) = (weights.ready_view()?, grad.ready_view()?);
    let dense = Layout::contiguous(weights.shape().clone())?;
    let mut lent = Lent::new(state, weights, &dense)?;
    let next = optimizer_step_in_place(op, param, grad, &mut lent.buffers, scalars)?;
    drop(lent);
    Ok(Tensor::from_parts(next, dense))
}

/// The buffers of some optimizer state, taken out of their tensors so that these
/// are the only handles to them.
///
/// Dropping it puts them back, whatever they hold by then. That happens on
/// success, on an error and while a panic unwinds, so state that outlives a step
/// is never left with the stand-ins.
struct Lent<'a, 'b> {
    state: &'a mut [&'b mut Tensor],
    dense: &'a Layout,
    buffers: Vec<Storage>,
}

impl<'a, 'b> Lent<'a, 'b> {
    fn new(
        state: &'a mut [&'b mut Tensor],
        stand_in: &Tensor,
        dense: &'a Layout,
    ) -> Result<Lent<'a, 'b>> {
        // Everything fallible comes before the first tensor is emptied.
        for tensor in state.iter_mut() {
            let ready = tensor.contiguous()?.storage().ready()?.clone();
            **tensor = Tensor::from_parts(ready, dense.clone());
        }
        let buffers = state
            .iter_mut()
            .map(|tensor| {
                let emptied = std::mem::replace(*tensor, stand_in.clone());
                emptied.storage().clone()
            })
            .collect();
        Ok(Lent {
            state,
            dense,
            buffers,
        })
    }
}

impl Drop for Lent<'_, '_> {
    fn drop(&mut self) {
        for (tensor, buffer) in self.state.iter_mut().zip(self.buffers.drain(..)) {
            **tensor = Tensor::from_parts(buffer, self.dense.clone());
        }
    }
}

/// Re-attach the `count` storages a fused optimizer kernel returned to tensors
/// shaped like `like`, where `kind` names the optimizer ("SGD"/"Adam").
///
/// A backend that answers with the wrong number of buffers, or with one whose
/// dtype/device/length does not match the parameter it belongs to, is a
/// [`Error::Backend`] rather than a silently mis-shaped parameter.
pub(crate) fn fused_outputs(
    kind: &'static str,
    outputs: Vec<Storage>,
    count: usize,
    like: &Tensor,
) -> Result<Vec<Tensor>> {
    if outputs.len() != count {
        return Err(Error::Backend {
            op: "step",
            msg: format!(
                "fused {kind} returned {} outputs, expected {count}",
                outputs.len()
            ),
        });
    }
    let mut tensors = Vec::with_capacity(count);
    for (index, storage) in outputs.into_iter().enumerate() {
        // Three genuinely different fields (dtype, device, element count), not
        // a copy-paste slip clippy's heuristic mistakes it for.
        #[allow(clippy::suspicious_operation_groupings)]
        if storage.dtype() != like.dtype()
            || storage.device() != like.device()
            || storage.len() != like.num_elements()
        {
            return Err(Error::Backend {
                op: "step",
                msg: format!(
                    "fused {kind} output {index} has dtype {}, device {}, and {} elements; \
                     expected dtype {}, device {}, and shape {}",
                    storage.dtype(),
                    storage.device(),
                    storage.len(),
                    like.dtype(),
                    like.device(),
                    like.shape()
                ),
            });
        }
        tensors.push(Tensor::from_parts(
            storage,
            Layout::contiguous(like.shape().clone())?,
        ));
    }
    Ok(tensors)
}

/// The dotted paths of every parameter of `model`, paired with its gradient
/// identity — the path ↔ state key mapping optimizer-state persistence needs
/// (state lives under `GradKey`, files are keyed by path).
///
/// Deliberately **not** filtered by [`Param::is_frozen`]: a parameter frozen for
/// a warmup phase still owns optimizer state and a step clock, and dropping its
/// path here would silently lose both across a checkpoint — so unfreezing it
/// later would restart its moments from zero.
pub(crate) fn param_paths(model: &dyn Module) -> Vec<(String, GradKey)> {
    let mut out = Vec::new();
    visit_all(model, &mut |path, leaf| {
        if let Leaf::Param(param) = leaf {
            out.push((path.to_string(), param.grad_key()));
        }
    });
    out
}

/// The value tensor of the parameter at `path`, for validating a loaded
/// moment buffer against the parameter it belongs to.
pub(crate) fn param_values(model: &dyn Module) -> HashMap<String, Tensor> {
    let mut out = HashMap::new();
    visit_all(model, &mut |path, leaf| {
        if let Leaf::Param(param) = leaf {
            out.insert(path.to_string(), param.value().clone());
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Mode;
    use crate::nn::visit::{Visitor, VisitorMut};
    use crate::optim::testkit::{CPU, t};
    use crate::optim::{Adam, AdamW, Sgd};
    use crate::storage::CpuStorage;

    /// One plain SGD step, for tests about the walks rather than the arithmetic.
    fn step(model: &mut dyn Module, grads: Grads) -> Result<()> {
        Sgd::new(0.1).step(model, grads)
    }

    /// A `Grads` built by hand, so a test can hand the engine a deliberately
    /// mismatched gradient the autograd engine would never produce.
    fn forged(pairs: Vec<(&Param, Tensor)>) -> Grads {
        Grads::from_pairs(
            pairs
                .into_iter()
                .map(|(p, g)| (p.grad_key(), g))
                .collect::<HashMap<_, _>>(),
        )
    }

    #[test]
    fn groups_resolve_by_first_match() {
        #[derive(Clone, Copy, PartialEq, Debug)]
        struct Hyper {
            decay: f64,
        }
        let mut groups = Groups::new(Hyper { decay: 0.1 });
        groups.push(|p| p.ends_with("bias"), |_| Hyper { decay: 0.0 });
        // A second, wider predicate that also matches every bias: it must never
        // win, because the first match does.
        groups.push(|_| true, |_| Hyper { decay: 9.0 });

        assert_eq!(groups.resolve("fc.bias").decay, 0.0);
        assert_eq!(groups.resolve("fc.weight").decay, 9.0);
        // The base is what an unmatched path would get…
        assert_eq!(groups.base().decay, 0.1);
        // …and mutating it reaches the groups that do not override that field,
        // because an override is a function of the base, not a snapshot.
        groups.base_mut().decay = 0.5;
        assert_eq!(groups.resolve("fc.bias").decay, 0.0);
    }

    /// A model whose *read* walk emits one parameter under two names — the
    /// double-step hazard the design forbids (own a tied parameter once).
    struct Doubled {
        p: Param,
    }
    impl Module for Doubled {
        fn visit(&self, v: &mut Visitor) {
            v.param("a", &self.p);
            v.param("b", &self.p);
        }
        fn visit_mut(&mut self, v: &mut VisitorMut) {
            v.param("a", &mut self.p);
        }
    }

    #[test]
    fn a_parameter_reached_twice_is_rejected_before_any_update() {
        let mut m = Doubled {
            p: Param::new(t(&[1.0])),
        };
        let grads = m.p.get(Mode::TRAIN).sum_all().unwrap().backward().unwrap();
        let err = step(&mut m, grads).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("visited twice"), "{msg}");
        assert!(msg.contains('`') && msg.contains("`b`"), "{msg}");
    }

    /// A hand-written `Module` whose mutable walk forgets `b`: under a naive
    /// implementation `b` would silently never be updated.
    struct Lopsided {
        a: Param,
        b: Param,
    }
    impl Module for Lopsided {
        fn visit(&self, v: &mut Visitor) {
            v.param("a", &self.a);
            v.param("b", &self.b);
        }
        fn visit_mut(&mut self, v: &mut VisitorMut) {
            v.param("a", &mut self.a);
        }
    }

    #[test]
    fn a_parameter_the_mutable_walk_forgets_is_loud() {
        let mut m = Lopsided {
            a: Param::new(t(&[1.0])),
            b: Param::new(t(&[1.0])),
        };
        let grads =
            m.a.get(Mode::TRAIN)
                .add(&m.b.get(Mode::TRAIN))
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
        let msg = step(&mut m, grads).unwrap_err().to_string();
        assert!(
            msg.contains("`b` is emitted by visit but not by visit_mut"),
            "{msg}"
        );
    }

    /// The mirror image: a mutable walk that reaches a parameter the read walk
    /// never validated, so its gradient would be applied unchecked.
    struct Extra {
        a: Param,
        b: Param,
    }
    impl Module for Extra {
        fn visit(&self, v: &mut Visitor) {
            v.param("a", &self.a);
        }
        fn visit_mut(&mut self, v: &mut VisitorMut) {
            v.param("a", &mut self.a);
            v.param("b", &mut self.b);
        }
    }

    #[test]
    fn a_parameter_only_the_mutable_walk_reaches_is_loud() {
        let mut m = Extra {
            a: Param::new(t(&[1.0])),
            b: Param::new(t(&[1.0])),
        };
        let grads = m.a.get(Mode::TRAIN).sum_all().unwrap().backward().unwrap();
        let msg = step(&mut m, grads).unwrap_err().to_string();
        assert!(
            msg.contains("`b` is emitted by visit_mut but was not validated by visit"),
            "{msg}"
        );
    }

    #[derive(rstorch::Module)]
    struct One {
        w: Param,
    }

    #[test]
    fn an_integer_parameter_cannot_be_optimized() {
        let mut m = One {
            w: Param::new(Tensor::from_vec(vec![1i64, 2], [2], &CPU).unwrap()),
        };
        // An i64 parameter has no gradient at all, but the dtype rejection
        // comes first so the message names the real problem.
        let msg = step(&mut m, Grads::from_pairs(HashMap::new()))
            .unwrap_err()
            .to_string();
        assert!(msg.contains("only floating-point parameters"), "{msg}");
        assert!(msg.contains("`w`"), "{msg}");
    }

    #[test]
    fn a_mismatched_gradient_is_rejected_by_kind() {
        let mut m = One {
            w: Param::new(t(&[1.0, 2.0])),
        };

        // Wrong shape.
        let grads = forged(vec![(&m.w, t(&[1.0, 2.0, 3.0]))]);
        assert!(matches!(
            step(&mut m, grads),
            Err(Error::ShapeMismatch { op: "step", .. })
        ));

        // Wrong dtype.
        let ints = Tensor::from_vec(vec![1i64, 1], [2], &CPU).unwrap();
        let grads = forged(vec![(&m.w, ints)]);
        assert!(matches!(
            step(&mut m, grads),
            Err(Error::DTypeMismatch { op: "step", .. })
        ));

        // …and the rejections changed nothing.
        assert_eq!(m.w.value().to_vec::<f32>().unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn frozen_parameters_are_skipped_and_need_no_gradient() {
        #[derive(rstorch::Module)]
        struct Two {
            a: Param,
            b: Param,
        }
        let mut m = Two {
            a: Param::new(t(&[1.0])),
            b: Param::new(t(&[1.0])),
        };
        m.b.freeze();
        // Only `a` is traced, because a frozen `Param::get` hands out the value.
        let grads =
            m.a.get(Mode::TRAIN)
                .add(&m.b.get(Mode::TRAIN))
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
        step(&mut m, grads).unwrap();
        assert_eq!(m.a.value().to_vec::<f32>().unwrap(), vec![0.9]);
        assert_eq!(m.b.value().to_vec::<f32>().unwrap(), vec![1.0]);
    }

    #[test]
    fn param_paths_and_values_agree_with_the_walk() {
        let m = One {
            w: Param::new(t(&[3.0])),
        };
        let paths = param_paths(&m);
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].0, "w");
        assert_eq!(paths[0].1, m.w.grad_key());
        assert_eq!(param_values(&m)["w"].to_vec::<f32>().unwrap(), vec![3.0f32]);
    }

    /// A parameter that trains next to one that does not.
    #[derive(rstorch::Module)]
    struct Pair {
        w: Param,
        frozen: Param,
    }

    fn bits(tensor: &Tensor) -> Vec<u64> {
        let wide = tensor.to_dtype(DType::F64).unwrap();
        let values = wide.to_vec::<f64>().unwrap();
        values.into_iter().map(f64::to_bits).collect()
    }

    /// Every buffer `opt` keeps for `model.w`.
    fn state<R: Rule>(opt: &Engine<R>, model: &Pair) -> Vec<Tensor> {
        let buffers = opt.state.get(&model.w.grad_key()).map(|s| &s.buffers);
        buffers
            .map(|b| R::buffers(b).into_iter().map(|(_, t)| t.clone()).collect())
            .unwrap_or_default()
    }

    fn address(tensor: &Tensor) -> *const f32 {
        match tensor.storage() {
            Storage::Cpu(CpuStorage::F32(values)) => values.as_ptr(),
            _ => panic!("moments of these dtypes are F32 on the CPU"),
        }
    }

    /// Two runs from one start: `plain` owns everything it updates and gets
    /// contiguous gradients; `held` has every tensor it updates held by someone
    /// else and gets transposed views. They must agree bit for bit, and what is
    /// held must never move.
    fn check_state_is_advanced_in_place<R: Rule>(build: impl Fn() -> Engine<R>, dtype: DType) {
        const DIMS: [usize; 2] = [19, 34];
        let mut rng = crate::Rng::seed(3);
        let mut random = |dims: [usize; 2]| {
            let values = Tensor::randn(dims, DType::F32, &CPU, &mut rng).unwrap();
            values.to_dtype(dtype).unwrap()
        };
        let (w, frozen) = (random(DIMS), random(DIMS));
        let model = || Pair {
            w: Param::new(w.contiguous().unwrap()),
            frozen: Param::new(frozen.clone()),
        };
        let (mut plain, mut held) = (model(), model());
        plain.frozen.freeze();
        held.frozen.freeze();
        let (mut plain_opt, mut held_opt) = (build(), build());

        for step in 0..5 {
            let transposed = random([DIMS[1], DIMS[0]]).transpose(0, 1).unwrap();
            assert!(!transposed.is_contiguous());
            let dense = transposed.contiguous().unwrap();

            let addresses: Vec<_> = state(&plain_opt, &plain).iter().map(address).collect();
            let grads = forged(vec![(&plain.w, dense)]);
            plain_opt.step(&mut plain, grads).unwrap();
            if step > 0 {
                let after: Vec<_> = state(&plain_opt, &plain).iter().map(address).collect();
                assert_eq!(after, addresses, "the state moved");
            }

            let graph = held.w.get(Mode::TRAIN).mul_scalar(2.0).unwrap();
            let mut holders = state(&held_opt, &held);
            holders.extend([held.w.value().clone(), graph.clone()]);
            let before: Vec<_> = holders.iter().map(bits).collect();
            let grads = forged(vec![(&held.w, transposed)]);
            held_opt.step(&mut held, grads).unwrap();
            let after: Vec<_> = holders.iter().map(bits).collect();
            assert_eq!(after, before, "a held tensor changed");
            assert_ne!(bits(held.w.value()), before[before.len() - 2]);

            assert_eq!(bits(plain.w.value()), bits(held.w.value()), "{dtype}");
            let (a, b) = (state(&plain_opt, &plain), state(&held_opt, &held));
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(&b) {
                assert_eq!(bits(a), bits(b), "{dtype}");
            }
            assert_eq!(bits(held.frozen.value()), bits(&frozen));
        }
    }

    #[test]
    fn state_is_advanced_in_place_and_nothing_held_ever_changes() {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            check_state_is_advanced_in_place(|| Sgd::new(0.1).weight_decay(0.01).engine, dtype);
            check_state_is_advanced_in_place(|| Sgd::new(0.1).momentum(0.9).engine, dtype);
            check_state_is_advanced_in_place(|| Adam::new(0.1).weight_decay(0.1).engine, dtype);
            check_state_is_advanced_in_place(|| AdamW::new(0.1, 0.1).engine, dtype);
        }
    }

    #[test]
    fn a_panic_returns_the_state_that_was_lent() {
        let (mut m, mut v) = (t(&[3.0, 4.0]), t(&[5.0, 6.0]));
        let (weights, dense) = (t(&[1.0, 2.0]), Layout::contiguous([2]).unwrap());
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let state = &mut [&mut m, &mut v];
            let _lent = Lent::new(state, &weights, &dense).unwrap();
            panic!("mid-step");
        }));
        assert!(unwound.is_err());
        assert_eq!(m.to_vec::<f32>().unwrap(), vec![3.0, 4.0]);
        assert_eq!(v.to_vec::<f32>().unwrap(), vec![5.0, 6.0]);
    }

    /// An empty view can start past the end of its storage.
    #[test]
    fn an_empty_parameter_steps_like_any_other() {
        #[derive(rstorch::Module)]
        struct Two {
            w: Param,
            other: Param,
        }
        fn check<R: Rule>(mut opt: Engine<R>) {
            let empty = Tensor::zeros([2, 3], DType::F32, &CPU)
                .and_then(|x| x.narrow(0, 2, 0)?.narrow(1, 1, 1)?.reshape([0]))
                .unwrap();
            assert!(empty.layout().offset() > empty.storage().len());
            let mut alone = One {
                w: Param::new(empty.clone()),
            };
            let mut beside = Two {
                w: Param::new(t(&[1.0, 2.0])),
                other: Param::new(empty),
            };
            for step in 1..=3 {
                let loss = alone.w.get(Mode::TRAIN).sum_all().unwrap();
                opt.step(&mut alone, loss.backward().unwrap()).unwrap();
                assert_eq!(opt.param_steps(&alone.w), step);
                let sum = |p: &Param| p.get(Mode::TRAIN).sum_all().unwrap();
                let loss = sum(&beside.w).add(&sum(&beside.other)).unwrap();
                opt.step(&mut beside, loss.backward().unwrap()).unwrap();
                assert_eq!(opt.param_steps(&beside.w), step);
                assert_eq!(opt.param_steps(&beside.other), step);
            }
            assert!(alone.w.value().to_vec::<f32>().unwrap().is_empty());
        }
        check(Sgd::new(0.1).engine);
        check(Sgd::new(0.1).momentum(0.9).engine);
        check(AdamW::new(0.1, 0.1).engine);
    }

    /// The kernel validates again what planning already did. Should it refuse,
    /// the state it was lent comes back as it was.
    #[test]
    fn a_refused_kernel_returns_the_state_it_was_lent() {
        let weights = t(&[1.0, 2.0]);
        let mut velocity = t(&[3.0, 4.0]);
        let refused = step_on_cpu(
            FusedOp::SgdStep,
            &weights,
            &t(&[1.0, 1.0]),
            &mut [&mut velocity],
            &[f64::NAN, 0.9, 0.0],
        );
        assert!(matches!(refused, Err(Error::InvalidArg { .. })));
        assert_eq!(velocity.to_vec::<f32>().unwrap(), vec![3.0, 4.0]);
    }
}
