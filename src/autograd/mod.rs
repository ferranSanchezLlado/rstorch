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
//! # Gradients are first-order
//!
//! Closures work on detached captures and the engine detaches what they
//! return, so a gradient never carries a graph.
//!
//! Differentiable gradients would need the walk itself to record. The closure
//! contract leaves room for it: [`BackwardCtx`] can grow a way to re-attach a
//! detached capture during such a walk, an operand to its parent node and the
//! output to the node being differentiated, while the captures themselves stay
//! detached so the no-cycle rule above still holds. That is enough only for a
//! rule made of recording ops over captured operands and outputs (`mul`,
//! `matmul`, `exp`, the fused softmax). It is not enough for:
//!
//! - **Rules that call a kernel directly**, whose result records nothing:
//!   `conv2d`, `max_pool2d`, `avg_pool2d`, the fused `LayerNorm` input
//!   gradient, `prod`, the `index_add`/`scatter_add` helpers behind
//!   `index_select` and `gather`, and `Tensor::sum_to`, which nearly every
//!   broadcasting rule ends in. Each needs a recorded counterpart with a
//!   backward rule of its own.
//! - **Rules that capture a derived value**, which is neither an operand nor
//!   the output: `mse_loss` (`diff`), `cross_entropy` (`logp`, and what it
//!   builds from the labels) and `LayerNorm` (`xhat`, `inv_std`). Re-attaching
//!   has no node to offer for these; they must be recomputed from operands.
//! - **[`with_gradient`] rules**, which the engine cannot see into. One with
//!   detached captures would record a graph through the cotangent alone and
//!   yield second-order gradients that are silently incomplete, so such a rule
//!   must opt in, or a differentiable walk must refuse it.
//!
//! A rule that has not been converted has to fail loudly in that mode, never
//! contribute a constant.

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::shape::Shape;
use crate::tensor::Tensor;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// A stable identity for one gradient slot: either a
/// [`Param`](crate::nn::Param) leaf or a [`traced`]-created input leaf.
///
/// Minted from a single process-wide atomic counter. This is *identity*,
/// not ambient grad state — nothing about tracing is decided by a global;
/// recording happens iff an input actually carries a [`Node`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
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
/// Handed to the closure of [`Tensor::with_gradient`] alongside the cotangent.
pub struct BackwardCtx<'a> {
    /// The node's parent slots: `None` marks an untraced input.
    parents: &'a [Option<Arc<Node>>],
}

impl BackwardCtx<'_> {
    /// Whether input number `input` takes part in the graph, so that its
    /// gradient will be used. A gradient returned for any other input is
    /// discarded, and a rule can skip computing it.
    ///
    /// # Panics
    ///
    /// If `input` is not the position of one of the op's inputs.
    pub fn needs(&self, input: usize) -> bool {
        self.parents[input].is_some()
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
    /// Set on **leaf** nodes (from [`make_leaf`]); `None` on interior nodes.
    key: Option<GradKey>,
    /// Parent nodes, one slot per input (`None` = a non-traced input).
    inputs: Vec<Option<Arc<Node>>>,
    /// The backward closure; `None` on leaves.
    backward: Option<BackwardFn>,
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
    let parents: Vec<Option<Arc<Node>>> = inputs.iter().map(|t| t.node().cloned()).collect();
    let backward = build(&BackwardCtx { parents: &parents });
    let node = Arc::new(Node {
        op,
        key: None,
        inputs: parents,
        backward: Some(Box::new(backward)),
    });
    Tensor::from_parts_traced(output.storage().clone(), output.layout().clone(), node)
}

/// The engine half of [`Tensor::with_gradient`]: [`record`] around a rule this
/// crate did not write, whose every answer is therefore checked against the
/// input it is for before the engine accumulates it.
pub(crate) fn with_gradient<F>(
    op: &'static str,
    value: &Tensor,
    inputs: &[&Tensor],
    backward: F,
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
    Ok(record(op, value.detach(), inputs, |_| {
        // Metadata only: retaining an input is the rule's own choice.
        let expected: Vec<_> = inputs
            .iter()
            .map(|t| (t.shape().clone(), t.dtype(), t.device()))
            .collect();
        move |ctx, g| {
            let grads = backward(ctx, g)?;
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
            Ok(grads)
        }
    }))
}

/// Check that a caller-supplied cotangent has exactly the metadata of the
/// value it belongs to.
fn require_like(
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
        key: Some(key),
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
}

impl BackwardOptions {
    /// The defaults: start from a cotangent of ones, without anomaly detection.
    pub fn new() -> BackwardOptions {
        BackwardOptions::default()
    }

    /// Start the walk from `cotangent` instead of ones, so that it computes
    /// the gradient of `sum(output · cotangent)`.
    ///
    /// It must have the shape, dtype and device of the tensor `backward_with`
    /// is called on. Only its value is kept, not a graph it carries.
    pub fn with_cotangent(mut self, cotangent: Tensor) -> BackwardOptions {
        self.cotangent = Some(cotangent.detach());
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
}

/// Run reverse-mode autodiff from `t`, returning a fresh [`Grads`].
///
/// Unless `options` supplies one, the walk starts with a cotangent of ones
/// shaped like `t`, so `t.backward()` differentiates `sum(t)` with respect to
/// every leaf. For a scalar loss this is the usual gradient used by an
/// optimizer.
///
/// The graph is not mutated. The walk is iterative and can be repeated on the
/// same graph; contributions to a leaf reached by several paths are summed.
///
/// The walk owns `t` and releases each node once it has been differentiated.
/// When `t` was the last handle, that frees the graph, and the values its
/// closures captured, progressively; a caller that kept a clone keeps it all.
///
/// # Errors
///
/// Returns [`Error::NotTraced`] naming `op` when `t` carries no graph, and a
/// mismatch naming it when the supplied cotangent does not fit `t`. With
/// anomaly detection on, [`Error::NonFiniteGrad`] at the first non-finite
/// gradient. Errors from backward closures propagate unchanged.
pub(crate) fn backward(op: &'static str, t: Tensor, options: &BackwardOptions) -> Result<Grads> {
    let root = t.node().cloned().ok_or(Error::NotTraced { op })?;
    if let Some(cotangent) = &options.cotangent {
        require_like(op, cotangent, t.shape(), t.dtype(), t.device())?;
    }
    // A deferred root can outlive the guard that created it. Realize and
    // synchronize only when this root is still pending; ordinary eager or
    // already-materialized paths remain asynchronous.
    crate::lazy::flush_tensors(&[&t])?;
    let anomaly = |node: &Node, msg: String| Error::NonFiniteGrad {
        op,
        node: node.op,
        msg,
    };
    let seed = match &options.cotangent {
        Some(cotangent) => {
            if options.detect_anomaly && !is_finite(cotangent)? {
                return Err(anomaly(
                    &root,
                    "the cotangent the walk starts from".to_string(),
                ));
            }
            cotangent.clone()
        }
        None => Tensor::ones(t.dims(), t.dtype(), &t.device())?,
    };
    // If the root is invalid then so is every gradient, including those that
    // never read the value that made it so. Only the pending checks are taken,
    // not the root.
    let seed = seed.inheriting_checks(&t)?;

    let mut cotangents: HashMap<usize, Accumulated> = HashMap::new();
    accumulate(op, &mut cotangents, node_id(&root), Accumulated::new(seed)?)?;
    drop(t);
    let order = topological_order(root);
    let mut grads: HashMap<GradKey, Accumulated> = HashMap::new();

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
        if let Some(key) = node.key {
            // Leaves have no parents and no backward closure. Two of them
            // share a key when a parameter was `set` between two reads.
            let summed = accumulate(op, &mut grads, key, cotangent)?;
            if let Some(sum) = summed
                && options.detect_anomaly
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
        if options.detect_anomaly && narrows && !is_finite(&cotangent)? {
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
        };
        let contributions = backward(&ctx, &cotangent)?;
        debug_assert_eq!(contributions.len(), node.inputs.len(), "{}", node.op);
        for (i, (parent, contribution)) in node.inputs.iter().zip(contributions).enumerate() {
            let (Some(parent), Some(contribution)) = (parent, contribution) else {
                continue;
            };
            if options.detect_anomaly && !is_finite(&contribution)? {
                return Err(anomaly(
                    &node,
                    format!("the gradient it computed for input {i}"),
                ));
            }
            // Detach defensively: a cotangent must never carry a graph of its
            // own, whatever a backward closure built it from.
            // Nor may it lose the checks on the cotangent it answers, which a
            // rule returning a constant would.
            let contribution = contribution.detach().inheriting_checks(&cotangent)?;
            let contribution = Accumulated::new(contribution)?;
            let summed = accumulate(op, &mut cotangents, node_id(parent), contribution)?;
            if let Some(sum) = summed
                && options.detect_anomaly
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
    let result = Grads { grads };
    let has_pending = result
        .grads
        .values()
        .any(|accumulated| accumulated.value.storage().is_pending());
    if has_pending {
        let values: Vec<&Tensor> = result
            .grads
            .values()
            .map(|accumulated| &accumulated.value)
            .collect();
        crate::lazy::flush_tensors(&values)?;
    }
    Ok(result)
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
/// so depth costs heap rather than stack frames.
fn topological_order(root: Arc<Node>) -> Vec<Arc<Node>> {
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
        for parent in node.inputs.iter().flatten() {
            stack.push((Arc::clone(parent), false));
        }
    }
    // Post-order lists a node after all of its parents; reversing it yields a
    // topological order of the consumer→producer edges.
    post_order.reverse();
    post_order
}

/// One node's fan-in cotangent. Reduced values are held in F32 until every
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

    fn new(value: Tensor) -> Result<Accumulated> {
        let mut accumulated = Accumulated::from_tensor(value);
        accumulated.ensure_wide()?;
        Ok(accumulated)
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
    /// [`wrt`](Self::wrt) deliberately keeps narrowing: a gradient a *caller*
    /// inspects matches its parameter's dtype, as in `PyTorch`.
    pub(crate) fn take_wide(&mut self, key: GradKey) -> Result<Option<Tensor>> {
        self.grads
            .remove(&key)
            .map(|accumulated| accumulated.wide())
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
        let factor = max_norm / norm;
        if factor.is_normal() {
            self.scale(factor)
        } else {
            self.scale(1.0 / norm)?.scale(max_norm)
        }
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
        self.grads
            .values()
            .try_fold(0.0f64, |norm, value| Ok(norm.hypot(value.norm()?)))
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
        for value in self.grads.values() {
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
    /// It carries no graph: a loss term built from it adds no second-order
    /// gradient (see [`Tensor::backward`](crate::Tensor::backward)).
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
    /// It carries no graph: a loss term built from it adds no second-order
    /// gradient (see [`Tensor::backward`](crate::Tensor::backward)).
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
        let key = node.key.ok_or_else(|| Error::InvalidArg {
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
