//! Autograd traces tensors through data flow and returns gradients as a linear
//! value.
//!
//! A [`Node`] stores the operation that produced a value and how to send a
//! cotangent to its parents. Nodes form a DAG with shared `Arc`s, so using a
//! parameter twice accumulates both paths.
//!
//! - [`record`] adds a node when an input is already traced.
//! - [`with_gradient`] adds one whose backward rule the user supplies.
//! - [`make_leaf`] and [`traced`] create the two kinds of leaf.
//! - [`Grads`] is the `!Clone`, `#[must_use]` result consumed by optimizers.
//!
//! Only floating-point tensors are traced. Casting to `i64` or `bool` stops a
//! graph, and `backward` returns [`Error::NotTraced`](crate::Error::NotTraced)
//! for an untraced result.
//!
//! `backward` walks the graph iteratively, accumulates fan-in in F32 for
//! reduced-precision nodes, and drops cotangents after processing each node.
//! It holds each node only until it is processed, so
//! [`Tensor::into_backward`], which gives up the caller's handle too, frees the
//! graph as it goes.
//! Dropping a graph is iterative too, whether a node is held by its consumers
//! or by a closure that captured it, so long chains do not recurse on the stack.
//!
//! Backward closures that need the output must capture a detached copy. Holding
//! the traced output would create a reference cycle and keep the graph alive.
//! The corresponding strong-count test guards this rule.
//!
//! # Demand-driven rules
//!
//! Every closure receives a [`BackwardCtx`] beside the cotangent, and skips a
//! contribution whose input is untraced instead of computing a value the
//! engine would discard: the first layer never differentiates the data, and a
//! frozen weight costs nothing. [`record`] shows the same context to the code
//! that *builds* the closure, so an operand only such a contribution reads is
//! not kept alive either.
//!
//! # Differentiable gradients
//!
//! By default closures work on detached captures and the engine detaches what
//! they return, so a gradient carries no graph and costs none. A walk with
//! [`BackwardOptions::with_create_graph`] records itself instead: the ops a
//! closure runs are ordinary recorded ops, and its operands are given their
//! place in the graph back. The result is a traced gradient.
//!
//! For that to be right, a closure may treat a float it captured as a constant
//! only if it really is one. The pieces that ensure it:
//!
//! - An operand or the output is captured as a [`Saved`], which still holds
//!   only the detached value, so the no-cycle rule above stands. The closure
//!   reads it through the context, which re-attaches it during such a walk.
//! - A capture *derived* from the operands (`log_softmax` of the logits, say)
//!   has no node of its own to return to. [`BackwardCtx::attach`] gives it one,
//!   with the rule that differentiates it.
//! - A plain detached capture is for what has no derivative: masks, indices,
//!   and operands that are only compared.
//! - A closure that calls a kernel directly wraps the result in [`record`] like
//!   any other op (`sum_to`, the convolution gradients, `index_add`).
//! - A rule the engine cannot see into is run on detached values, and its
//!   answer for every input, `None` included, is tied to all it may depend on
//!   with a node that fails when it is differentiated ([`with_custom_rule`]).
//!   The gradient can be used, but never passes for a constant.
//!
//! The new nodes point at the old graph, never the other way round, so a traced
//! gradient keeps the graph it came from alive and forms no cycle with it.
//!
//! # Differentiating with respect to one input
//!
//! The [`func`](crate::func) transforms differentiate with respect to one
//! tensor, made by [`fork`], and [`pull`] walks only the nodes that lead to it.
//! A fork of an untraced tensor is a leaf without a key, and a live one only
//! while the transform runs. [`settle`] detaches a result that leads to no live
//! leaf. One that is traced for another reason may still lead back to a dead
//! leaf, and an ordinary walk prunes such paths.

use crate::backend::deferred::Deferred;
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::shape::Shape;
use crate::tensor::Tensor;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

/// A stable identity for one gradient slot: either a
/// [`Param`](crate::nn::Param) leaf or a [`traced`]-created input leaf.
///
/// Minted from a single process-wide atomic counter. This is *identity*,
/// not ambient grad state — nothing about tracing is decided by a global;
/// recording happens iff an input actually carries a [`Node`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct GradKey(u64);

static NEXT_GRAD_KEY: AtomicU64 = AtomicU64::new(1);

impl GradKey {
    /// Mint a fresh, unique key.
    pub(crate) fn fresh() -> GradKey {
        GradKey(NEXT_GRAD_KEY.fetch_add(1, Ordering::Relaxed))
    }
}

/// What a backward rule may ask about the op it differentiates.
///
/// Handed to the closures of [`Tensor::with_gradient`] and
/// [`Tensor::with_differentiable_gradient`] alongside the cotangent.
pub struct BackwardCtx<'a> {
    /// The node's parent slots: `None` marks an untraced input.
    parents: &'a [Option<Arc<Node>>],
    /// The nodes whose gradient is wanted, or `None` when all of them are.
    wanted: Option<&'a HashSet<usize>>,
    /// The node being differentiated, during a walk that creates a graph.
    recording: Option<&'a Arc<Node>>,
}

impl BackwardCtx<'_> {
    /// Whether the gradient of input number `input` will be used. A gradient
    /// returned for any other input is discarded, and a rule can skip computing
    /// it.
    ///
    /// It is not used when the input carries no graph. Nor is it when the
    /// input does carry one, but not one that leads to what this backward pass
    /// differentiates with respect to: the transforms in
    /// [`func`](crate::func) want the gradient of their argument alone. The
    /// answer can therefore differ from one backward pass to the next, so ask
    /// inside the rule rather than remembering it.
    ///
    /// # Panics
    ///
    /// If `input` is not the position of one of the op's inputs.
    pub fn needs(&self, input: usize) -> bool {
        self.parents[input]
            .as_ref()
            .is_some_and(|parent| is_wanted(self.wanted, parent))
    }

    /// `Some(f()?)` when input number `input` [needs](Self::needs) a gradient,
    /// else `None` without running `f`.
    pub(crate) fn grad(
        &self,
        input: usize,
        f: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Option<Tensor>> {
        self.needs(input).then(f).transpose()
    }

    /// Whether the gradients of this walk will be differentiated in turn. A
    /// rule whose usual formula is only good for its value (it divides zero by
    /// zero and masks the result, or calls a fused kernel) switches on this.
    pub(crate) fn creates_graph(&self) -> bool {
        self.recording.is_some()
    }

    /// A captured `value` that the op derived from its inputs number `inputs`,
    /// as the rule should read it: unchanged, except in a walk that creates a
    /// graph, where it is recorded as an op named `op` over those inputs with
    /// the backward rule `rule`.
    pub(crate) fn attach<F>(
        &self,
        op: &'static str,
        value: &Tensor,
        inputs: &[usize],
        rule: F,
    ) -> Tensor
    where
        F: Fn(&BackwardCtx<'_>, &Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
    {
        if !self.creates_graph() {
            return value.clone();
        }
        let parents = inputs.iter().map(|&i| self.parents[i].clone()).collect();
        record_on(op, value.clone(), parents, |_| rule)
    }
}

/// Whether a walk that wants only `wanted` wants the gradient of `node`.
fn is_wanted(wanted: Option<&HashSet<usize>>, node: &Arc<Node>) -> bool {
    wanted.is_none_or(|wanted| wanted.contains(&node_id(node)))
}

/// An operand or the output of an op, captured by its backward closure.
///
/// Only the detached value is held, and it can only be read through the
/// [`BackwardCtx`], which knows whether this walk needs it traced.
#[derive(Clone)]
pub(crate) struct Saved {
    value: Tensor,
    /// The input it is, or `None` for the output.
    input: Option<usize>,
}

impl Saved {
    /// Capture `value`, input number `input` of the op.
    pub(crate) fn input(input: usize, value: &Tensor) -> Saved {
        Saved {
            value: value.untraced(),
            input: Some(input),
        }
    }

    /// Capture the op's output.
    pub(crate) fn output(value: &Tensor) -> Saved {
        Saved {
            value: value.untraced(),
            input: None,
        }
    }

    /// Capture what [`wide_output`](Self::wide_output) needs of an op with the
    /// one input `input`: the output, or the input in a dtype the output was
    /// rounded to.
    pub(crate) fn for_wide_output(input: &Tensor, output: &Tensor) -> Saved {
        if output.dtype().accumulation_dtype() == output.dtype() {
            Saved::output(output)
        } else {
            Saved::input(0, input)
        }
    }

    /// The output in the accumulation dtype, without the rounding to a narrow
    /// one: `tanh(5)` is 1 in `F16`, and the derivative `1 - tanh²` is not 0.
    /// Where the input is what was captured, `recompute` has to give it.
    pub(crate) fn wide_output(
        &self,
        ctx: &BackwardCtx<'_>,
        recompute: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Tensor> {
        match self.input {
            None => Ok(self.get(ctx)),
            Some(_) => recompute(),
        }
    }

    /// [`get`](Self::get) in the accumulation dtype.
    pub(crate) fn wide(&self, ctx: &BackwardCtx<'_>) -> Result<Tensor> {
        self.get(ctx)
            .to_dtype(self.value.dtype().accumulation_dtype())
    }

    /// The captured value, traced if and only if the walk creates a graph and
    /// the value has a place in it.
    pub(crate) fn get(&self, ctx: &BackwardCtx<'_>) -> Tensor {
        let node = ctx.recording.and_then(|node| match self.input {
            Some(input) => ctx.parents[input].as_ref(),
            None => Some(node),
        });
        match node {
            Some(node) => Tensor::from_parts_traced(
                self.value.storage().clone(),
                self.value.layout().clone(),
                Arc::clone(node),
            ),
            None => self.value.clone(),
        }
    }
}

/// A backward closure: given the cotangent (upstream gradient) of the op's
/// output, produce the cotangent contribution for each input in order.
///
/// The two ways of "no tensor here" are deliberately distinct:
///
/// - `None` in the vector means *this input receives no gradient*: either the
///   context says it does not [need](BackwardCtx::needs) one, or the
///   derivative legitimately has none. It is not a failure.
/// - `Err` means the backward computation itself failed (an unsupported
///   kernel, an allocation failure). It aborts [`backward`] and surfaces to
///   the caller unchanged, so a backend error never masquerades as a missing
///   gradient.
///
/// `Send + Sync` so the immutable graph is shareable across threads
/// (`backward` is a pure function over it).
pub(crate) type BackwardFn =
    Box<dyn Fn(&BackwardCtx<'_>, &Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync>;

/// A node in the autograd graph. Immutable once built; shared via
/// `Arc<Node>` from every [`Tensor`] that participates in the computation.
///
/// Node *identity* is the address of its `Arc` allocation: the engine holds an
/// `Arc` to every node it is walking, so two live nodes can never share one.
/// That keeps the struct free of an id field and makes "the same value used
/// twice" literally the same node.
pub(crate) struct Node {
    /// The public op name that created this node (for diagnostics); on a leaf,
    /// the method that hands it out.
    op: &'static str,
    /// What kind of leaf it is; `None` on interior nodes.
    leaf: Option<Leaf>,
    /// Parent nodes, one slot per input (`None` = a non-traced input).
    inputs: Vec<Option<Arc<Node>>>,
    /// The backward closure; `None` on leaves.
    backward: Option<BackwardFn>,
}

/// A node without parents, where a graph starts.
enum Leaf {
    /// From [`make_leaf`]: gradients are reported under the key.
    Keyed(GradKey),
    /// The argument of a [`func`](crate::func) transform, from [`fork`]. The
    /// token lives as long as the transform runs.
    Argument(Weak<()>),
}

impl Node {
    fn key(&self) -> Option<GradKey> {
        match self.leaf {
            Some(Leaf::Keyed(key)) => Some(key),
            _ => None,
        }
    }

    /// Whether this is a leaf that anyone can still differentiate with respect
    /// to.
    fn is_live_leaf(&self) -> bool {
        match &self.leaf {
            Some(Leaf::Keyed(_)) => true,
            Some(Leaf::Argument(transform)) => transform.strong_count() > 0,
            None => false,
        }
    }
}

/// Identity of a node: the address of its `Arc` allocation.
///
/// Sound as a map key only while an `Arc` to the node is held — which the
/// engine does for the whole walk (the topological order owns one per node),
/// so no address can be recycled underneath it.
fn node_id(node: &Arc<Node>) -> usize {
    Arc::as_ptr(node) as usize
}

/// What a dead node still owned: its parents and its backward closure, either
/// of which may hold the last reference to further nodes.
type Remains = (Vec<Option<Arc<Node>>>, Option<BackwardFn>);

thread_local! {
    /// Remains waiting for the outermost [`Node`] drop on this thread, or
    /// `None` when no drop is running. `ManuallyDrop` keeps the slot free of a
    /// destructor, so a graph that dies in another thread-local's destructor
    /// still finds it; the drop that installs a queue always takes it out.
    static DYING: RefCell<Option<ManuallyDrop<Vec<Remains>>>> = const { RefCell::new(None) };
}

/// Free a graph **iteratively**.
///
/// The natural recursive drop costs stack frames per node, so a 100k-op chain
/// (a long unrolled RNN, a deep residual stack) would overflow the stack when
/// its head tensor goes out of scope. A node can die through its consumer's
/// `inputs` or through a closure that captured a traced tensor, and the engine
/// cannot see into the latter. So a node never frees what it owned itself:
/// the outermost drop on the thread works through a queue, and every node that
/// dies meanwhile, by whichever path, only adds to it.
impl Drop for Node {
    fn drop(&mut self) {
        /// Uninstalls the queue, also when a captured value's drop panics.
        struct Uninstall;
        impl Drop for Uninstall {
            fn drop(&mut self) {
                let rest = DYING.with_borrow_mut(Option::take);
                drop(rest.map(ManuallyDrop::into_inner));
            }
        }

        if self.inputs.is_empty() && self.backward.is_none() {
            return;
        }
        let mut remains = Some((std::mem::take(&mut self.inputs), self.backward.take()));
        // Where thread-locals do get torn down, `remains` just drops here.
        let outermost = DYING
            .try_with(|dying| {
                let mut dying = dying.borrow_mut();
                if let Some(queue) = dying.as_mut() {
                    queue.extend(remains.take());
                    return false;
                }
                *dying = Some(ManuallyDrop::new(Vec::new()));
                true
            })
            .unwrap_or(false);
        if !outermost {
            return;
        }
        let _uninstall = Uninstall;
        while let Some(dead) = remains {
            // The queue is not borrowed here: dropping `dead` may push to it.
            drop(dead);
            remains = DYING.with_borrow_mut(|dying| dying.as_mut()?.pop());
        }
    }
}

/// Add a graph node after computing `output` when any input is traced.
///
/// `build` makes the backward closure, and runs only when a node is actually
/// added: an untraced op neither captures its operands nor boxes a closure.
/// It is given the same context the closure will be, so it can also leave out
/// an operand that only an unneeded contribution reads.
///
/// `output` must be untraced because the backward closure may capture it.
/// The closure receives the output cotangent and returns one contribution per
/// input, in the same order.
///
/// Integer and boolean outputs are never traced because they have no
/// cotangent.
pub(crate) fn record<F>(
    op: &'static str,
    output: Tensor,
    inputs: &[&Tensor],
    build: impl FnOnce(&BackwardCtx<'_>) -> F,
) -> Tensor
where
    F: Fn(&BackwardCtx<'_>, &Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
{
    debug_assert!(output.node().is_none(), "{op}: record takes a raw output");
    // With nothing upstream traced, a node would be one no `backward` could
    // ever reach a leaf through.
    if !output.dtype().is_float() || inputs.iter().all(|t| t.node().is_none()) {
        return output;
    }
    let parents = inputs.iter().map(|t| t.node().cloned()).collect();
    record_on(op, output, parents, build)
}

/// [`record`] over the parent nodes themselves, for a value whose operands are
/// no longer at hand.
fn record_on<F>(
    op: &'static str,
    output: Tensor,
    parents: Vec<Option<Arc<Node>>>,
    build: impl FnOnce(&BackwardCtx<'_>) -> F,
) -> Tensor
where
    F: Fn(&BackwardCtx<'_>, &Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
{
    if parents.iter().all(Option::is_none) {
        return output;
    }
    #[cfg(test)]
    RECORDED.with_borrow_mut(|log| log.extend([op]));
    let backward = build(&BackwardCtx {
        parents: &parents,
        wanted: None,
        recording: None,
    });
    let node = Arc::new(Node {
        op,
        leaf: None,
        inputs: parents,
        backward: Some(Box::new(backward)),
    });
    Tensor::from_parts_traced(output.storage().clone(), output.layout().clone(), node)
}

#[cfg(test)]
thread_local! {
    /// The names of the ops recorded on this thread.
    static RECORDED: RefCell<std::collections::BTreeSet<&'static str>> =
        const { RefCell::new(std::collections::BTreeSet::new()) };
}

/// The names of the ops that `f` records.
#[cfg(test)]
pub(crate) fn recorded_during(f: impl FnOnce()) -> std::collections::BTreeSet<&'static str> {
    RECORDED.take();
    f();
    RECORDED.take()
}

/// The engine half of [`Tensor::with_gradient`] and its differentiable sibling:
/// [`record`] around a rule this crate did not write, whose every answer is
/// therefore checked against the input it is for before the engine accumulates
/// it.
///
/// A rule that is `once` differentiable sees detached values in a walk that
/// creates a graph, and each gradient becomes the output of a node over the
/// inputs of the op and the cotangent. A later walk that reaches the node fails
/// with [`Error::NotDifferentiable`]. That goes for `None` too, as an explicit
/// zero: the rule may return it for this cotangent only, and `func::jvp`
/// differentiates at a cotangent of its own choosing.
pub(crate) fn with_custom_rule<F>(
    op: &'static str,
    value: &Tensor,
    inputs: &[&Tensor],
    once: bool,
    build: impl FnOnce(&BackwardCtx<'_>) -> F,
) -> Result<Tensor>
where
    F: Fn(&BackwardCtx<'_>, &Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
{
    if !value.dtype().is_float() {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "a custom gradient needs a float value, got {}",
                value.dtype()
            ),
        });
    }
    Ok(record(op, value.detach(), inputs, |ctx| {
        let backward = build(ctx);
        // Metadata only: retaining an input is the rule's own choice.
        let expected: Vec<_> = inputs
            .iter()
            .map(|t| (t.shape().clone(), t.dtype(), t.device()))
            .collect();
        move |ctx, g| {
            let opaque = once && ctx.creates_graph();
            let mut grads = if opaque {
                backward(ctx, &g.untraced())?
            } else {
                backward(ctx, g)?
            };
            if grads.len() != expected.len() {
                return Err(Error::InvalidArg {
                    op,
                    msg: format!(
                        "the backward rule returned {} gradients for {} inputs",
                        grads.len(),
                        expected.len()
                    ),
                });
            }
            for (i, (grad, (shape, dtype, device))) in grads.iter().zip(&expected).enumerate() {
                if let Some(grad) = grad
                    && ctx.needs(i)
                {
                    require_like(op, grad, shape, *dtype, *device)?;
                }
            }
            if opaque {
                let sources: Vec<_> = [ctx.parents, &[g.node().cloned()]].concat();
                for (i, (grad, (shape, dtype, device))) in
                    grads.iter_mut().zip(&expected).enumerate()
                {
                    if !ctx.needs(i) {
                        continue;
                    }
                    let value = match grad.take() {
                        Some(grad) => grad.detach(),
                        None => Tensor::zeros(shape.clone(), *dtype, device)?,
                    };
                    *grad = Some(record_on(op, value, sources.clone(), |_| {
                        move |_, _| Err(Error::NotDifferentiable { op })
                    }));
                }
            }
            Ok(grads)
        }
    }))
}

/// Check that a caller-supplied cotangent has exactly the metadata of the
/// value it belongs to.
pub(crate) fn require_like(
    op: &'static str,
    cotangent: &Tensor,
    shape: &Shape,
    dtype: DType,
    device: Device,
) -> Result<()> {
    if cotangent.shape() != shape {
        return Err(Error::shape_mismatch(
            op,
            shape.clone(),
            cotangent.shape().clone(),
        ));
    }
    if cotangent.dtype() != dtype {
        return Err(Error::dtype_mismatch(op, dtype, cotangent.dtype()));
    }
    if cotangent.device() != device {
        return Err(Error::device_mismatch(op, device, cotangent.device()));
    }
    Ok(())
}

/// Build a leaf tensor: `value` with a fresh leaf [`Node`] carrying `key`, so
/// that using it in a computation records a graph rooted at `key`. Shares
/// `value`'s storage (no copy). Used by [`Param::get`](crate::nn::Param::get)
/// (cached leaf) and [`traced`].
///
/// One `Param` has **one** leaf node, so using it twice in a forward pass
/// (weight tying) reaches the same node along two paths and [`backward`]
/// accumulates both contributions under the one `key`.
///
/// `op` is the public method the leaf comes from, which is all a diagnostic
/// can say about it: a parameter does not know its path.
pub(crate) fn make_leaf(op: &'static str, value: Tensor, key: GradKey) -> Tensor {
    let node = Arc::new(Node {
        op,
        leaf: Some(Leaf::Keyed(key)),
        inputs: Vec::new(),
        backward: None,
    });
    Tensor::from_parts_traced(value.storage().clone(), value.layout().clone(), node)
}

/// Turn `t` into a traced leaf for grad-wrt-input:
/// `let xt = x.traced(); let y = f(&xt)?; let g = y.backward()?;
/// g.wrt_input(&xt)`. The **returned** binding must be the one used in the
/// computation *and* in the lookup.
///
/// # Errors
///
/// [`Error::InvalidArg`] (`op: "traced"`) if `t` already carries a graph —
/// double-tracing is a bug — or if `t` is not a float tensor, since only
/// floating-point values have gradients. ([`Error::NotTraced`] is reserved for
/// the opposite no-graph condition.)
pub(crate) fn traced(t: &Tensor) -> Result<Tensor> {
    if t.node().is_some() {
        return Err(Error::InvalidArg {
            op: "traced",
            msg: "tensor is already traced; traced() takes an untraced value \
                  (use the binding it returned, not a fresh traced() call)"
                .to_string(),
        });
    }
    if !t.dtype().is_float() {
        return Err(Error::InvalidArg {
            op: "traced",
            msg: format!(
                "traced() requires a float dtype, got {} (only floating-point \
                 tensors have gradients)",
                t.dtype()
            ),
        });
    }
    Ok(make_leaf("traced", t.clone(), GradKey::fresh()))
}

/// How a backward pass runs, for
/// [`Tensor::backward_with`](crate::Tensor::backward_with) and
/// [`Tensor::into_backward_with`](crate::Tensor::into_backward_with).
///
/// The default is what [`Tensor::backward`](crate::Tensor::backward) does.
///
/// # Examples
///
/// A vector-Jacobian product: the gradient of `y` weighted by `v`, without
/// building `sum(y · v)` first.
///
/// ```
/// use rstorch::BackwardOptions;
/// use rstorch::prelude::*;
///
/// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &Device::Cpu)?.traced()?;
/// let y = x.mul(&x)?;
/// let v = Tensor::from_vec(vec![1.0f32, 0.0, -1.0], [3], &Device::Cpu)?;
/// let grads = y.backward_with(&BackwardOptions::new().with_cotangent(v))?;
/// assert_eq!(grads.wrt_input(&x)?.to_vec::<f32>()?, vec![2.0, 0.0, -6.0]);
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Clone, Debug, Default)]
#[must_use]
pub struct BackwardOptions {
    cotangent: Option<Tensor>,
    detect_anomaly: bool,
    create_graph: bool,
}

impl BackwardOptions {
    /// The defaults: start from a cotangent of ones, without anomaly detection,
    /// and return gradients that carry no graph.
    pub fn new() -> BackwardOptions {
        BackwardOptions::default()
    }

    /// Start the walk from `cotangent` instead of ones, so that it computes
    /// `Jᵀ·cotangent`, where `J` is the Jacobian of the output. For a cotangent
    /// that does not depend on the inputs, that is the gradient of
    /// `sum(output · cotangent)`; how one does depend on them is not included.
    ///
    /// It must have the shape, dtype and device of the tensor `backward_with`
    /// is called on.
    ///
    /// If it is traced, then under
    /// [`with_create_graph`](Self::with_create_graph) the gradients are
    /// differentiable with respect to what it was computed from as well.
    /// Otherwise it counts as a constant. The options hold on to the tensor as
    /// it was given, and so to its graph; [`detach`](crate::Tensor::detach) it
    /// before storing options that outlive a step.
    pub fn with_cotangent(mut self, cotangent: Tensor) -> BackwardOptions {
        // Detaching here would depend on the order of the setters.
        self.cotangent = Some(cotangent);
        self
    }

    /// Check every gradient as it is computed, and stop at the first one that
    /// holds a NaN or an infinity with
    /// [`Error::NonFiniteGrad`](crate::Error::NonFiniteGrad), which names the
    /// op it came from.
    ///
    /// For finding the origin of a diverged step, not for routine training:
    /// each check waits for the device. To only learn *whether* a step
    /// diverged, use [`Grads::all_finite`].
    ///
    /// A sum of several finite gradients can overflow too. The error then names
    /// the op whose output they belong to, or `"Param::get"` or `"traced"` for
    /// a parameter or a traced input, with its shape.
    ///
    /// The walk goes from the output towards the inputs. When the forward pass
    /// itself already produced a non-finite value, the op named is the first
    /// one in that direction whose gradient reads it.
    ///
    /// ```
    /// use rstorch::BackwardOptions;
    /// use rstorch::prelude::*;
    ///
    /// // ln has an infinite slope at zero.
    /// let x = Tensor::from_vec(vec![0.0f32, 4.0], [2], &Device::Cpu)?.traced()?;
    /// let loss = x.ln()?.mul_scalar(3.0)?.sum_all()?;
    /// let checked = BackwardOptions::new().with_anomaly_detection(true);
    /// assert!(matches!(
    ///     loss.backward_with(&checked),
    ///     Err(Error::NonFiniteGrad { node: "ln", .. })
    /// ));
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn with_anomaly_detection(mut self, enabled: bool) -> BackwardOptions {
        self.detect_anomaly = enabled;
        self
    }

    /// Return gradients that are traced themselves, so that a loss computed
    /// from them can be differentiated again (`PyTorch`'s `create_graph`).
    ///
    /// This is what a gradient penalty needs. The default gradients are plain
    /// values, and a loss term built from them is a constant to the next
    /// backward pass.
    ///
    /// A traced gradient keeps alive the graph it was computed from, saved
    /// activations included, even after
    /// [`into_backward_with`](crate::Tensor::into_backward_with). Dropping the
    /// gradients and what was computed from them releases it. A gradient that
    /// does not depend on anything traced, such as that of a linear function,
    /// comes back untraced here too.
    ///
    /// To differentiate a function rather than a loss at hand, see
    /// [`func`](crate::func).
    ///
    /// # What supports it
    ///
    /// On the CPU, every operation of this crate can be differentiated again, to
    /// any order. On the other devices all but [`prod`](crate::Tensor::prod)
    /// can: this backward pass is an
    /// [`Error::Unsupported`](crate::Error::Unsupported) where it meets one, and
    /// the operand has to be moved to the CPU first.
    ///
    /// The gradient of an operation defined with [`Tensor::with_gradient`] can be used
    /// but not differentiated: a backward pass that tries to is an
    /// [`Error::NotDifferentiable`](crate::Error::NotDifferentiable) naming the
    /// operation. Define it with
    /// [`Tensor::with_differentiable_gradient`](crate::Tensor::with_differentiable_gradient)
    /// instead.
    ///
    /// # Cost and accuracy
    ///
    /// Every gradient computation saves what differentiating it takes, like a
    /// second forward pass. Differentiating the gradient of
    /// [`max_pool2d`](crate::Tensor::max_pool2d) stands out, with several
    /// times a kernel's area times the memory of its output where windows
    /// overlap.
    ///
    /// The gradients agree with the ordinary ones up to rounding, not always
    /// bit for bit: [`LayerNorm`](crate::nn::LayerNorm) takes a formula that can
    /// be differentiated. In `F32` the difference stays within about 1e-5 of the
    /// largest entry of the gradient.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::BackwardOptions;
    /// use rstorch::prelude::*;
    ///
    /// // d/dx [x³ + (d(x³)/dx)²] = 3x² + 36x³
    /// let x = Tensor::from_vec(vec![3.0f64], [1], &Device::Cpu)?.traced()?;
    /// let cube = x.mul(&x)?.mul(&x)?;
    /// let grads = cube.backward_with(&BackwardOptions::new().with_create_graph(true))?;
    /// let slope = grads.wrt_input(&x)?;
    /// let loss = cube.add(&slope.mul(&slope)?)?;
    /// assert_eq!(loss.backward()?.wrt_input(&x)?.to_vec::<f64>()?, vec![999.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    ///
    /// A penalty on the gradient of a parameter. It is built from the traced
    /// tensors [`Grads::wrt`] returns. [`Grads::norm`] would not do: it returns
    /// an `f64`, which is a constant to the loss.
    ///
    /// ```
    /// use rstorch::BackwardOptions;
    /// use rstorch::prelude::*;
    ///
    /// let w = Param::new(Tensor::from_vec(vec![1.0f64, 2.0], [2], &Device::Cpu)?);
    /// let traced = w.get(Mode::TRAIN);
    /// let loss = traced.pow(3.0)?.sum_all()?;
    /// let grads = loss.backward_with(&BackwardOptions::new().with_create_graph(true))?;
    ///
    /// // Σ w³ + Σ (3w²)², with the gradient 3w² + 36w³
    /// let penalty = grads.wrt(&w)?.pow(2.0)?.sum_all()?;
    /// let grads = loss.add(&penalty)?.into_backward()?;
    /// assert_eq!(grads.wrt(&w)?.to_vec::<f64>()?, vec![39.0, 300.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn with_create_graph(mut self, enabled: bool) -> BackwardOptions {
        self.create_graph = enabled;
        self
    }
}

/// Run reverse-mode autodiff from `t`, returning a fresh [`Grads`].
///
/// Unless `options` supplies one, the walk starts with a cotangent of ones
/// shaped like `t`, so `t.backward()` differentiates `sum(t)` with respect to
/// every leaf. For a scalar loss this is the usual gradient used by an
/// optimizer.
///
/// # Errors
///
/// Returns [`Error::NotTraced`] naming `op` when `t` carries no graph, and a
/// mismatch naming it when the supplied cotangent does not fit `t`. With
/// anomaly detection on, [`Error::NonFiniteGrad`] at the first non-finite
/// gradient. Errors from backward closures propagate unchanged.
pub(crate) fn backward(op: &'static str, t: Tensor, options: &BackwardOptions) -> Result<Grads> {
    if let Some(cotangent) = &options.cotangent
        && t.node().is_some()
    {
        require_like(op, cotangent, t.shape(), t.dtype(), t.device())?;
    }
    let seed = options.cotangent.as_ref();
    let gradients = walk(op, t, seed, None, options)?.ok_or(Error::NotTraced { op })?;
    let grads = gradients.leaves;
    if grads
        .values()
        .any(|accumulated| accumulated.value.storage().is_pending())
    {
        let values: Vec<&Tensor> = grads
            .values()
            .map(|accumulated| &accumulated.value)
            .collect();
        crate::lazy::flush_tensors(&values)?;
    }
    Ok(Grads { grads })
}

/// `x` as a graph input of its own, for [`pull`] to differentiate with respect
/// to. It continues the graph of a traced `x`, so what is computed from it can
/// still be differentiated with respect to whatever `x` came from, while being
/// a different node: another use of `x` is not a use of the fork.
///
/// `transform` is held by the transform that asks, for as long as it runs.
pub(crate) fn fork(x: &Tensor, transform: &Arc<()>) -> Tensor {
    const OP: &str = "func input";
    if x.node().is_some() {
        return record(OP, x.detach(), &[x], |_| {
            move |_, g| Ok(vec![Some(g.clone())])
        });
    }
    let node = Arc::new(Node {
        op: OP,
        leaf: Some(Leaf::Argument(Arc::downgrade(transform))),
        inputs: Vec::new(),
        backward: None,
    });
    Tensor::from_parts_traced(x.storage().clone(), x.layout().clone(), node)
}

/// The gradient of `sum(y · seed)` with respect to `input`, a [`fork`] that `y`
/// was computed from. `seed` defaults to ones and keeps any graph it carries;
/// `create_graph` is as in [`BackwardOptions::with_create_graph`]. `None` when
/// `y` does not depend on `input`.
pub(crate) fn pull(
    op: &'static str,
    y: &Tensor,
    input: &Tensor,
    seed: Option<&Tensor>,
    create_graph: bool,
) -> Result<Option<Tensor>> {
    if y.node().is_none() {
        return Ok(None);
    }
    let options = BackwardOptions::new().with_create_graph(create_graph);
    walk(op, y.clone(), seed, input.node(), &options)?
        .and_then(|gradients| gradients.target)
        .map(Accumulated::finish)
        .transpose()
}

/// Whether `y` depends on anything traced besides `input`, a [`fork`]: another
/// leaf, or what `input` was forked from.
pub(crate) fn depends_beyond(y: &Tensor, input: &Tensor) -> bool {
    let (Some(root), Some(target)) = (y.node(), input.node()) else {
        return y.node().is_some();
    };
    !target.inputs.is_empty()
        || topological_order(Arc::clone(root), Some(target))
            .iter()
            .any(|node| node.is_live_leaf() && !Arc::ptr_eq(node, target))
}

/// `t`, detached if its graph leads to nothing that anyone can still
/// differentiate with respect to: only to arguments of finished transforms.
pub(crate) fn settle(t: Tensor) -> Tensor {
    let is_live = |root: &Arc<Node>| {
        let order = topological_order(Arc::clone(root), None);
        order.iter().any(|node| node.is_live_leaf())
    };
    match t.node() {
        Some(root) if !is_live(root) => t.detach(),
        _ => t,
    }
}

/// What one walk found: the cotangent of every leaf, or that of the one target.
#[derive(Default)]
struct Gradients {
    leaves: HashMap<GradKey, Accumulated>,
    target: Option<Accumulated>,
}

/// The reverse walk from `t`, starting with `seed` or ones; `options` supplies
/// everything but the seed. `None` when `t` leads to nothing differentiable.
///
/// With a `target` the walk ends there and ignores every other leaf.
///
/// The graph is not mutated. The walk is iterative and can be repeated on the
/// same graph; contributions to a leaf reached by several paths are summed.
///
/// The walk owns `t` and releases each node once it has been differentiated.
/// When `t` was the last handle, that frees the graph, and the values its
/// closures captured, progressively; a caller that kept a clone keeps it all.
fn walk(
    op: &'static str,
    t: Tensor,
    seed: Option<&Tensor>,
    target: Option<&Arc<Node>>,
    options: &BackwardOptions,
) -> Result<Option<Gradients>> {
    let &BackwardOptions {
        detect_anomaly,
        create_graph,
        ..
    } = options;
    let Some(root) = t.node().cloned() else {
        return Ok(None);
    };
    // A deferred root can outlive the guard that created it. Realize and
    // synchronize only when this root is still pending; ordinary eager or
    // already-materialized paths remain asynchronous.
    crate::lazy::flush_tensors(&[&t])?;
    let anomaly = |node: &Node, msg: String| Error::NonFiniteGrad {
        op,
        node: node.op,
        msg,
    };
    let seed = match seed {
        Some(cotangent) => {
            if detect_anomaly && !is_finite(cotangent)? {
                return Err(anomaly(
                    &root,
                    "the cotangent the walk starts from".to_string(),
                ));
            }
            if create_graph {
                cotangent.clone()
            } else {
                cotangent.untraced()
            }
        }
        None => Tensor::ones(t.dims(), t.dtype(), &t.device())?,
    };
    // If the root is invalid then so is every gradient, including those that
    // never read the value that made it so. Only the pending checks are taken,
    // not the root.
    let seed = seed.inheriting_checks(&t)?;

    let mut cotangents: HashMap<usize, Accumulated> = HashMap::new();
    let seed = Accumulated::from_tensor(seed);
    accumulate(op, &mut cotangents, node_id(&root), seed)?;
    drop(t);
    let order = topological_order(Arc::clone(&root), target);
    let wanted = wanted_nodes(&order, target);
    if !is_wanted(wanted.as_ref(), &root) {
        return Ok(None);
    }
    drop(root);
    let mut gradients = Gradients::default();

    // `order` is a reverse topological order rooted at `t`: every consumer of
    // a node precedes it, so a node's cotangent is complete the moment it is
    // popped and can be handed to the closure once. Consuming the vector drops
    // the walk's hold on each node, and so its captures, as soon as it is done.
    for node in order {
        let Some(cotangent) = cotangents.remove(&node_id(&node)) else {
            // This node feeds nothing that reached the root along a
            // gradient-carrying path.
            continue;
        };
        if target.is_some_and(|target| Arc::ptr_eq(target, &node)) {
            gradients.target = Some(cotangent);
            continue;
        }
        if let Some(key) = node.key() {
            // Leaves have no parents and no backward closure. Two of them
            // share a key when a parameter was `set` between two reads.
            let summed = accumulate(op, &mut gradients.leaves, key, cotangent)?;
            if let Some(sum) = summed
                && detect_anomaly
                && !is_finite(sum)?
            {
                return Err(anomaly(
                    &node,
                    format!(
                        "the sum of the gradients of two reads, shape {}",
                        sum.shape()
                    ),
                ));
            }
            continue;
        }
        let Some(backward) = node.backward.as_ref() else {
            continue;
        };
        let narrows = cotangent.value.dtype() != cotangent.dtype;
        let cotangent = cotangent.finish()?;
        // The wide sum was checked as it grew; only narrowing it can still
        // overflow.
        if detect_anomaly && narrows && !is_finite(&cotangent)? {
            return Err(anomaly(
                &node,
                format!(
                    "the accumulated gradient of its output, as {}",
                    cotangent.dtype()
                ),
            ));
        }
        let ctx = BackwardCtx {
            parents: &node.inputs,
            wanted: wanted.as_ref(),
            recording: create_graph.then_some(&node),
        };
        let contributions = backward(&ctx, &cotangent)?;
        debug_assert_eq!(contributions.len(), node.inputs.len(), "{}", node.op);
        for (i, (parent, contribution)) in node.inputs.iter().zip(contributions).enumerate() {
            let (Some(parent), Some(contribution)) = (parent, contribution) else {
                continue;
            };
            if !is_wanted(wanted.as_ref(), parent) {
                continue;
            }
            if detect_anomaly && !is_finite(&contribution)? {
                return Err(anomaly(
                    &node,
                    format!("the gradient it computed for input {i}"),
                ));
            }
            // Unless one was asked for, a cotangent must never carry a graph of
            // its own, whatever a backward closure built it from.
            let contribution = if create_graph {
                contribution
            } else {
                contribution.detach()
            };
            // Nor may it lose the checks on the cotangent it answers, which a
            // rule returning a constant would.
            let contribution = contribution.inheriting_checks(&cotangent)?;
            let contribution = Accumulated::from_tensor(contribution);
            let summed = accumulate(op, &mut cotangents, node_id(parent), contribution)?;
            if let Some(sum) = summed
                && detect_anomaly
                && !is_finite(sum)?
            {
                return Err(anomaly(
                    parent,
                    format!(
                        "the accumulated gradient of its output, shape {}, on adding the one \
                         from `{}`",
                        sum.shape(),
                        node.op
                    ),
                ));
            }
        }
    }
    Ok(Some(gradients))
}

/// The nodes of `order` whose gradient a walk has a use for: those that lead to
/// `target`, or without one, those that lead to a leaf with a key. `None` when
/// that is all of them, which is every walk that no [`fork`] is involved in.
fn wanted_nodes(order: &[Arc<Node>], target: Option<&Arc<Node>>) -> Option<HashSet<usize>> {
    let is_argument = |node: &Arc<Node>| matches!(node.leaf, Some(Leaf::Argument(_)));
    if target.is_none() && !order.iter().any(is_argument) {
        return None;
    }
    let mut wanted = HashSet::new();
    // Producers first, so that a node's parents are settled before it is.
    for node in order.iter().rev() {
        let is_end = match target {
            Some(target) => Arc::ptr_eq(target, node),
            None => node.key().is_some(),
        };
        let mut parents = node.inputs.iter().flatten();
        if is_end || parents.any(|parent| wanted.contains(&node_id(parent))) {
            wanted.insert(node_id(node));
        }
    }
    Some(wanted)
}

/// A rank-0 tensor that is zero when every element of `t` is finite and NaN
/// otherwise: `0 · x` is zero for any finite `x`, and NaN for the rest.
fn finite_marker(t: &Tensor) -> Result<Tensor> {
    t.detach().mul_scalar(0.0)?.sum_all()
}

/// Whether every element of `t` is finite. Reads one scalar from the device.
fn is_finite(t: &Tensor) -> Result<bool> {
    Ok(finite_marker(t)?.item()? == 0.0)
}

/// The nodes reachable from `root`, in reverse topological order (`root`
/// first, every node before its parents).
///
/// An explicit two-phase stack — push-unvisited, then emit-on-second-visit —
/// so depth costs heap rather than stack frames. The search does not go past
/// `end`.
fn topological_order(root: Arc<Node>, end: Option<&Arc<Node>>) -> Vec<Arc<Node>> {
    let mut post_order: Vec<Arc<Node>> = Vec::new();
    let mut visited: HashSet<usize> = HashSet::new();
    let mut stack: Vec<(Arc<Node>, bool)> = vec![(root, false)];
    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            post_order.push(node);
            continue;
        }
        if !visited.insert(node_id(&node)) {
            continue;
        }
        stack.push((Arc::clone(&node), true));
        if end.is_some_and(|end| Arc::ptr_eq(end, &node)) {
            continue;
        }
        for parent in node.inputs.iter().flatten() {
            stack.push((Arc::clone(parent), false));
        }
    }
    // Post-order lists a node after all of its parents; reversing it yields a
    // topological order of the consumer→producer edges.
    post_order.reverse();
    post_order
}

/// One node's fan-in cotangent. The first contribution is kept as it came; a
/// second one makes a sum, which for a reduced dtype is held in F32 until every
/// incoming edge has contributed. Interior-node values narrow once before the
/// backward closure runs; leaf values remain wide inside [`Grads`] until they
/// are observed or consumed. Keeping the original dtype beside the tensor
/// avoids adding dtype metadata to the crate-private graph-node contract.
struct Accumulated {
    value: Tensor,
    dtype: DType,
}

impl Accumulated {
    fn from_tensor(value: Tensor) -> Accumulated {
        Accumulated {
            dtype: value.dtype(),
            value,
        }
    }

    fn ensure_wide(&mut self) -> Result<()> {
        let accumulation_dtype = self.dtype.accumulation_dtype();
        if self.value.dtype() != accumulation_dtype {
            self.value = self.value.to_dtype(accumulation_dtype)?;
        }
        Ok(())
    }

    /// Add `other`, reporting a mismatch as the public method `op`.
    fn merge(&mut self, op: &'static str, mut other: Accumulated) -> Result<()> {
        if other.dtype != self.dtype {
            return Err(Error::DTypeMismatch {
                op,
                expected: self.dtype,
                got: other.dtype,
            });
        }
        self.ensure_wide()?;
        other.ensure_wide()?;
        self.value = self.value.add(&other.value).map_err(|e| e.with_op(op))?;
        Ok(())
    }

    fn scale(&mut self, factor: f64) -> Result<()> {
        self.ensure_wide()?;
        // A factor the gradient's dtype would flush to zero can still have a
        // representable product with a large gradient, so it is applied in
        // steps the dtype holds. The product only ever moves towards the
        // answer, so no step under- or overflows before the answer does.
        let step = match self.value.dtype() {
            crate::DType::F64 => 1e-290,
            _ => 1e-30,
        };
        let mut rest = factor;
        while rest != 0.0 && rest.abs() < step {
            self.value = self.value.mul_scalar(step)?;
            rest /= step;
        }
        self.value = self.value.mul_scalar(rest)?;
        Ok(())
    }

    /// The L2 norm of this gradient alone, whatever its magnitude, reading the
    /// host twice.
    fn norm(&self) -> Result<f64> {
        let wide = self.wide()?;
        if wide.num_elements() == 0 {
            return Ok(0.0);
        }
        let peak = wide.abs()?.max_all()?.item()?;
        if peak == 0.0 || !peak.is_finite() {
            return Ok(peak);
        }
        // Bring the peak near 1 with a power of two, which is exact, in two
        // halves, because the whole factor can leave the dtype's normal range
        // and a device may flush it to zero.
        let exponent = peak.log2().round() as i32;
        let half = exponent / 2;
        let unit = wide
            .mul_scalar(2f64.powi(-half))?
            .mul_scalar(2f64.powi(half - exponent))?;
        let relative = unit.mul(&unit)?.sum_all()?.item()?.sqrt();
        Ok(relative * 2f64.powi(half) * 2f64.powi(exponent - half))
    }

    fn observed(&self) -> Result<Tensor> {
        Accumulated {
            value: self.value.clone(),
            dtype: self.dtype,
        }
        .finish()
    }

    fn wide(&self) -> Result<Tensor> {
        let mut accumulated = Accumulated {
            value: self.value.clone(),
            dtype: self.dtype,
        };
        accumulated.ensure_wide()?;
        Ok(accumulated.value)
    }

    fn finish(self) -> Result<Tensor> {
        if self.value.dtype() == self.dtype {
            Ok(self.value)
        } else {
            self.value.to_dtype(self.dtype)
        }
    }
}

/// Add `value` to the entry for `key`. Returns the new sum when there was one
/// to add to, so that a caller can inspect what only the addition could spoil.
fn accumulate<'m, K: std::hash::Hash + Eq>(
    op: &'static str,
    map: &'m mut HashMap<K, Accumulated>,
    key: K,
    value: Accumulated,
) -> Result<Option<&'m Tensor>> {
    match map.entry(key) {
        Entry::Occupied(entry) => {
            let sum = entry.into_mut();
            sum.merge(op, value)?;
            Ok(Some(&sum.value))
        }
        Entry::Vacant(entry) => {
            entry.insert(value);
            Ok(None)
        }
    }
}

/// The result of [`Tensor::backward`](crate::Tensor::backward): the
/// gradients, as a **linear** value (§5).
///
/// `Grads` is deliberately **not `Clone`** and is `#[must_use]`: the
/// optimizer consumes it by move (`opt.step(&mut model, grads)`), so reusing a
/// moved value is a compile error and forgetting to use it is a warning.
/// Micro-batch accumulation and clipping are explicit linear
/// pipelines (`acc = acc.merge(step)?`, `grads.clip_norm(1.0)?`).
///
/// # Examples
///
/// ```
/// use rstorch::prelude::*;
///
/// let x = Tensor::from_vec(vec![2.0f32], [1], &Device::Cpu)?;
/// let param = Param::new(x);
/// let y = param.get(Mode::TRAIN).mul_scalar(3.0)?;
/// let grads = y.backward()?;
/// assert_eq!(grads.wrt(&param)?.to_vec::<f32>()?, vec![3.0]);
/// # Ok::<(), rstorch::Error>(())
/// ```
#[must_use]
pub struct Grads {
    grads: HashMap<GradKey, Accumulated>,
}

impl Grads {
    /// Remove and return the gradient for `key` in its **accumulation** dtype
    /// (the optimizer drain path).
    ///
    /// The engine accumulates an F16/BF16 parameter's gradient in F32 and only
    /// narrows it on the way out. The optimizer immediately widens it again, so
    /// draining through [`take`](Self::take) would round-trip
    /// F32 → F16 → F32 for no reason: a gradient that legitimately exceeds
    /// F16's range becomes `inf` (and then `NaN` once Adam divides), and one
    /// that merely exceeds F16's *spacing* is silently rounded. Handing over
    /// the value that was already computed avoids both.
    ///
    /// The value is untraced: optimizer state outlives the step, and must not
    /// carry the graph of a traced gradient along.
    ///
    /// [`wrt`](Self::wrt) deliberately keeps narrowing: a gradient a *caller*
    /// inspects matches its parameter's dtype, as in `PyTorch`.
    pub(crate) fn take_wide(&mut self, key: GradKey) -> Result<Option<Tensor>> {
        self.grads
            .remove(&key)
            .map(|accumulated| Ok(accumulated.wide()?.untraced()))
            .transpose()
    }

    /// Validate a gradient's metadata without materializing the public,
    /// parameter-dtype observation returned by [`wrt`](Self::wrt).
    ///
    /// Optimizers use this before draining the already-wide accumulation so
    /// reduced-precision gradients are not narrowed merely for validation.
    pub(crate) fn validate_wrt(
        &self,
        key: GradKey,
        expected: &Tensor,
        op: &'static str,
    ) -> Result<()> {
        let Some(accumulated) = self.grads.get(&key) else {
            return Err(Error::NotTraced { op });
        };
        if accumulated.value.dims() != expected.dims() {
            return Err(Error::ShapeMismatch {
                op,
                lhs: expected.shape().clone(),
                rhs: accumulated.value.shape().clone(),
            });
        }
        if accumulated.dtype != expected.dtype() {
            return Err(Error::DTypeMismatch {
                op,
                expected: expected.dtype(),
                got: accumulated.dtype,
            });
        }
        if accumulated.value.device() != expected.device() {
            return Err(Error::DeviceMismatch {
                op,
                expected: expected.device(),
                got: accumulated.value.device(),
            });
        }
        Ok(())
    }

    /// What is known already to be wrong with a gradient, if there is one.
    pub(crate) fn known_failure(&self, key: GradKey) -> Option<Arc<dyn Deferred>> {
        self.grads.get(&key)?.value.known_failure()
    }

    /// Number of gradient entries.
    pub fn len(&self) -> usize {
        self.grads.len()
    }

    /// Whether there are no gradients.
    pub fn is_empty(&self) -> bool {
        self.grads.is_empty()
    }

    /// Accumulate `other` into `self` (element-wise add on matching keys,
    /// union of keys), consuming both — the explicit micro-batch
    /// accumulation `acc = acc.merge(step)?`.
    ///
    /// # Errors
    ///
    /// A shape, dtype or device mismatch (`op: "merge"`) for a key both sides
    /// hold with incompatible values, such as one parameter's gradients from
    /// before and after it moved to another device.
    pub fn merge(self, other: Grads) -> Result<Grads> {
        let mut grads = self.grads;
        for (key, value) in other.grads {
            accumulate("merge", &mut grads, key, value)?;
        }
        Ok(Grads { grads })
    }

    /// Scale every gradient by `factor`, consuming `self` — the second half of
    /// micro-batch accumulation (`acc.scale(1.0 / steps as f64)?`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] (`op: "scale"`) if `factor` is not finite, and
    /// whatever the scalar multiply reports.
    pub fn scale(self, factor: f64) -> Result<Grads> {
        if !factor.is_finite() {
            return Err(Error::InvalidArg {
                op: "scale",
                msg: format!("scale factor must be finite, got {factor}"),
            });
        }
        let mut grads = self.grads;
        for value in grads.values_mut() {
            value.scale(factor)?;
        }
        Ok(Grads { grads })
    }

    /// The **global** L2 norm over every gradient at once (`√Σ‖gₖ‖²`): the
    /// number to log for a step, and exactly the value
    /// [`clip_norm`](Self::clip_norm) compares its budget against. Read it
    /// *before* clipping — that is the pre-clipping norm a training log wants,
    /// and `clip_norm` consumes the `Grads`:
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::prelude::*;
    ///
    /// let param = Param::new(Tensor::from_vec(vec![1.0f32], [1], &Device::Cpu)?);
    /// let grads = param.get(Mode::TRAIN).mul_scalar(3.0)?.backward()?;
    /// let grad_norm = grads.norm()?; // log this, before clipping
    /// assert!((grad_norm - 3.0).abs() < 1e-6);
    /// let grads = grads.clip_norm(1.0)?;
    /// // Scaling by `1/3` in f32 lands near 1.0, not exactly on it — which
    /// // is why the sibling unit test compares with a tolerance too.
    /// assert!((grads.norm()? - 1.0).abs() < 1e-6);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    ///
    /// The norm is a number, and so a constant to any loss it is added to, even
    /// when the gradients are traced. To penalize a gradient norm, compute it
    /// from the tensors [`wrt`](Self::wrt) returns (see
    /// [`BackwardOptions::with_create_graph`]).
    ///
    /// An empty `Grads` has norm `0.0`. Unlike `clip_norm`, a non-finite norm
    /// is returned rather than rejected: a diverged step is precisely what a
    /// log is for.
    ///
    /// # Errors
    ///
    /// Whatever the widen/square/sum ops report.
    pub fn norm(&self) -> Result<f64> {
        self.global_norm()
    }

    /// Whether every gradient is free of NaNs and infinities, for skipping a
    /// diverged step. Reads one value per device and accumulation dtype the
    /// gradients span, however many parameters there are, and does not overflow
    /// on gradients that are large but finite.
    ///
    /// A reduced-precision gradient is judged in the wider dtype it was
    /// accumulated in, which is what the optimizer consumes.
    /// [`BackwardOptions::with_anomaly_detection`] says which op is to blame.
    ///
    /// # Errors
    ///
    /// Whatever the multiply and sum report.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::prelude::*;
    ///
    /// let x = Tensor::from_vec(vec![0.0f32, 1.0], [2], &Device::Cpu)?.traced()?;
    /// assert!(x.mul_scalar(2.0)?.backward()?.all_finite()?);
    /// assert!(!x.ln()?.backward()?.all_finite()?); // 1/0
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn all_finite(&self) -> Result<bool> {
        Ok(self.sum_over_grads(finite_marker)? == 0.0)
    }

    /// Clip by **global** L2 norm to `max_norm`, consuming `self`: the norm is
    /// taken over every gradient at once (`√Σ‖gₖ‖²`), and if it exceeds
    /// `max_norm` all of them are scaled by `max_norm / norm`. A norm already
    /// within budget leaves the gradients untouched. The norm itself is
    /// [`norm`](Self::norm).
    ///
    /// The norm adds up the parameters and [traced](crate::Tensor::traced)
    /// inputs in the order they were created, so a run gives the same bits again
    /// if it creates them in the same order. Building
    /// layers on several threads at once, or replacing a
    /// [`Param`](crate::nn::Param) by a new one, changes that order.
    ///
    /// Traced gradients (see [`BackwardOptions::with_create_graph`]) stay
    /// differentiable, through the norm they were divided by as well.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] (`op: "clip_norm"`) if `max_norm` is not finite
    /// and positive, or if the global norm is not finite (a `NaN`/infinite
    /// gradient cannot be clipped into a meaningful one — the loud answer to a
    /// diverged step). Also whatever the square/sum/scale ops report.
    pub fn clip_norm(self, max_norm: f64) -> Result<Grads> {
        if !max_norm.is_finite() || max_norm <= 0.0 {
            return Err(Error::InvalidArg {
                op: "clip_norm",
                msg: format!("max_norm must be finite and positive, got {max_norm}"),
            });
        }
        let norm = self.global_norm()?;
        if !norm.is_finite() {
            return Err(Error::InvalidArg {
                op: "clip_norm",
                msg: format!("global gradient norm is not finite ({norm})"),
            });
        }
        if norm <= max_norm {
            return Ok(self);
        }
        if self.grads.values().any(|grad| grad.value.node().is_some()) {
            return self.clip_traced(norm, max_norm);
        }
        let factor = max_norm / norm;
        if factor.is_normal() {
            self.scale(factor)
        } else {
            self.scale(1.0 / norm)?.scale(max_norm)
        }
    }

    /// [`clip_norm`](Self::clip_norm) of traced gradients whose `norm` is above
    /// `max_norm`, as recorded ops: every clipped gradient depends on every
    /// other one through the norm.
    fn clip_traced(self, norm: f64, max_norm: f64) -> Result<Grads> {
        // Dividing by a constant near the norm keeps the squares in range, and
        // cancels, so that it leaves no trace in the derivative.
        let mut unit = self.scale(1.0 / norm)?;
        // One dtype and device to sum in, wide enough for all of them.
        let values = || unit.in_key_order().map(|grad| &grad.value);
        let Some(home) = values().max_by_key(|value| value.dtype() == DType::F64) else {
            return Ok(unit);
        };
        let (dtype, device) = (home.dtype(), home.device());
        let mut total = Tensor::zeros((), dtype, &device)?;
        for value in values() {
            let squares = value.mul(value)?.sum_all()?;
            total = total.add(&squares.to_device(&device)?.to_dtype(dtype)?)?;
        }
        let relative = total.sqrt()?;
        for grad in unit.grads.values_mut() {
            let value = &grad.value;
            let relative = relative.to_dtype(value.dtype())?;
            let relative = relative.to_device(&value.device())?;
            grad.value = value.div(&relative)?.mul_scalar(max_norm)?;
        }
        Ok(unit)
    }

    /// The global L2 norm, shared by [`norm`](Self::norm) and
    /// [`clip_norm`](Self::clip_norm) so the value that is logged and the value
    /// that is clipped against cannot drift apart.
    fn global_norm(&self) -> Result<f64> {
        let total = self.sum_over_grads(|g| g.mul(g)?.sum_all())?;
        // Squaring doubles the exponent, so an ordinary `f32` gradient of 1e20
        // has an infinite square, and one of 1e-25 none at all. Outside the
        // range where the squares are trustworthy, measure each gradient on
        // its own scale; `hypot` combines them without squaring either.
        if (1e-20..=f64::MAX).contains(&total) {
            return Ok(total.sqrt());
        }
        self.in_key_order()
            .try_fold(0.0f64, |norm, value| Ok(norm.hypot(value.norm()?)))
    }

    /// Every gradient, ordered by key: for a sum over all of them, whose last
    /// bits depend on the order. The order of the map is another one in every
    /// `Grads`. Keys are minted in the order parameters are created, so a model
    /// built again by the same code sums in the same order.
    fn in_key_order(&self) -> impl Iterator<Item = &Accumulated> {
        let mut entries: Vec<_> = self.grads.iter().collect();
        entries.sort_unstable_by_key(|&(key, _)| key);
        entries.into_iter().map(|(_, value)| value)
    }

    /// `Σ term(gₖ)` over every gradient in its accumulation dtype, where
    /// `term` reduces one gradient to a scalar.
    fn sum_over_grads(&self, term: impl Fn(&Tensor) -> Result<Tensor>) -> Result<f64> {
        // Accumulate the per-gradient terms **on the device**, then read once.
        // Calling `item()` per gradient made the global norm cost one full
        // accelerator round trip per parameter — the single largest source of
        // host synchronization left in a training step, and pure overhead,
        // since none of the intermediate values are wanted on the host.
        //
        // Partials are grouped by accumulation dtype and device because a
        // mixed-precision model yields both `f32` (from `f16`/`bf16`/`f32`
        // gradients) and `f64` partials, and a model split over devices yields
        // some on each, which cannot be added to each other. In practice that
        // is one group, hence one read; a mixed model reads once per group,
        // still a constant rather than a per-parameter cost.
        let mut partials: Vec<Tensor> = Vec::new();
        for value in self.in_key_order() {
            let partial = term(&value.wide()?)?;
            match partials
                .iter_mut()
                .find(|acc| acc.dtype() == partial.dtype() && acc.device() == partial.device())
            {
                Some(acc) => *acc = acc.add(&partial)?,
                None => partials.push(partial),
            }
        }
        let mut total = 0.0f64;
        for partial in &partials {
            total += partial.item()?;
        }
        Ok(total)
    }

    /// The gradient with respect to `param` (a clone of the stored handle;
    /// gradients are cheap `Arc`-backed tensors).
    ///
    /// It is a plain value, a constant to any loss built from it, unless the
    /// backward pass ran
    /// [`with_create_graph`](BackwardOptions::with_create_graph).
    ///
    /// # Errors
    ///
    /// [`Error::NotTraced`] (`op: "wrt"`) when this `Grads` holds nothing for
    /// the parameter: it was frozen, or it was read under a non-recording
    /// [`Mode`](crate::nn::Mode), or its value never reached the tensor
    /// `backward()` was called on.
    pub fn wrt(&self, param: &crate::nn::Param) -> Result<Tensor> {
        self.grads
            .get(&param.grad_key())
            .map(Accumulated::observed)
            .transpose()?
            .ok_or(Error::NotTraced { op: "wrt" })
    }

    /// The gradient with respect to a traced input.
    /// `input` must be the tensor returned by
    /// [`Tensor::traced`](crate::Tensor::traced) **and** the one used in the
    /// computation.
    ///
    /// It is a plain value, a constant to any loss built from it, unless the
    /// backward pass ran
    /// [`with_create_graph`](BackwardOptions::with_create_graph).
    ///
    /// # Errors
    ///
    /// - [`Error::NotTraced`] (`op: "wrt_input"`) if `input` carries no graph
    ///   at all — the classic slip of looking the *original* tensor up instead
    ///   of the binding [`traced`](crate::Tensor::traced) returned.
    /// - [`Error::InvalidArg`] (`op: "wrt_input"`) if `input` is an interior
    ///   value (the output of an op) rather than a traced leaf, or if it is a
    ///   traced leaf that never reached the differentiated tensor.
    pub fn wrt_input(&self, input: &Tensor) -> Result<Tensor> {
        let node = input.node().ok_or(Error::NotTraced { op: "wrt_input" })?;
        let key = node.key().ok_or_else(|| Error::InvalidArg {
            op: "wrt_input",
            msg: format!(
                "expected the leaf returned by traced(), got the output of `{}`",
                node.op
            ),
        })?;
        self.grads
            .get(&key)
            .map(Accumulated::observed)
            .transpose()?
            .ok_or_else(|| Error::InvalidArg {
                op: "wrt_input",
                msg: "no gradient for this traced input: the tensor traced() \
                  returned must be the one used in the computation"
                    .to_string(),
            })
    }
}

/// Reaching inside `Grads` from the test suites.
///
/// These are `#[cfg(test)]` and live in their own block so the production
/// `impl Grads` above reads as the API a caller actually has: the engine builds
/// `Grads` from its own accumulated map and the optimizer drains it through
/// [`Grads::take_wide`], so none of these three exist outside tests.
#[cfg(test)]
impl Grads {
    /// Build from a key→gradient map.
    pub(crate) fn from_pairs(grads: HashMap<GradKey, Tensor>) -> Grads {
        Grads {
            grads: grads
                .into_iter()
                .map(|(key, value)| (key, Accumulated::from_tensor(value)))
                .collect(),
        }
    }

    /// Remove and return the gradient for `key` in the parameter's own dtype.
    pub(crate) fn take(&mut self, key: GradKey) -> Result<Option<Tensor>> {
        self.grads.remove(&key).map(Accumulated::finish).transpose()
    }

    /// Whether a gradient is present for `key`.
    pub(crate) fn contains(&self, key: GradKey) -> bool {
        self.grads.contains_key(&key)
    }
}

#[cfg(test)]
mod tests;
