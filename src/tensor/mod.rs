//! The [`Tensor`] type and its op surface: one concrete tensor, one spelling
//! per operation.
//!
//! This file holds [`Tensor`]/[`Inner`], the accessors, the crate-internal
//! plumbing (`from_parts`, `view`), the autograd delegation
//! ([`traced`](Tensor::traced)/[`backward`](Tensor::backward)), the
//! constructors and host-transfer/movement bodies, and the crate-internal
//! broadcast-gradient reducer `Tensor::sum_to`, which every
//! binary/broadcast/reduction backward funnels through. The op families add
//! their methods in `tensor/ops/*` behind the
//! [`record`](crate::autograd) seam.

mod fmt;
pub(crate) mod ops;

use crate::autograd::{self, BackwardCtx, BackwardOptions, Grads, Saved};
use crate::backend::cpu::host::try_from_fn;
use crate::backend::{ReduceOp, View, dispatch};
use crate::device::Device;
use crate::dtype::{DType, Element, HostConv};
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::rng::Rng;
use crate::shape::Shape;
use crate::storage::{CpuStorage, Storage};
use std::sync::Arc;

/// The reference-counted body of a [`Tensor`]: a storage buffer, a strided
/// [`Layout`] over it, and an optional autograd [`Node`](crate::autograd).
///
/// Immutable after construction at the tensor API: a pending storage may
/// fill its private write-once computation cache, but no logical value or
/// backing buffer is mutated. This is what makes [`Tensor::clone`] an `Arc`
/// bump and lets views and detached captures share storage safely.
pub(crate) struct Inner {
    storage: Storage,
    layout: Layout,
    node: Option<Arc<crate::autograd::Node>>,
}

/// The one and only tensor type: an immutable value with **zero generic
/// parameters**. `Clone` is an `Arc` bump; `Send + Sync` because its `Inner`
/// body has no observable mutation and its parts are `Send + Sync`.
///
/// Shapes, dtype, and device are runtime data. Rank assumptions are made
/// explicit and loud through [`dims2`](Tensor::dims2)/[`dims3`](Tensor::dims3)/
/// [`dims4`](Tensor::dims4).
#[derive(Clone)]
pub struct Tensor(Arc<Inner>);

impl Tensor {
    // ---- crate-internal construction / views -----------------------------

    /// Build an **untraced** tensor from a storage buffer and a layout over
    /// it. The entry point every kernel result flows through before autograd
    /// wrapping.
    pub(crate) fn from_parts(storage: Storage, layout: Layout) -> Tensor {
        Tensor(Arc::new(Inner {
            storage,
            layout,
            node: None,
        }))
    }

    /// This value, reporting `source`'s deferred failures as its own when read
    /// (see `BackendOps::inherit_checks`). It keeps its place in the graph.
    ///
    /// A device cannot carry what another one has still to find out, so if they
    /// are on different ones this waits for `source`, and is its error if it
    /// failed.
    pub(crate) fn inheriting_checks(self, source: &Tensor) -> Result<Tensor> {
        let backend = dispatch::backend(self.device());
        if source.device() != self.device() {
            dispatch::backend(source.device()).settle(source.storage().ready()?)?;
            return Ok(self);
        }
        Ok(
            match backend.inherit_checks(self.storage(), source.storage())? {
                Some(storage) => Tensor(Arc::new(Inner {
                    storage,
                    layout: self.layout().clone(),
                    node: self.node().cloned(),
                })),
                None => self,
            },
        )
    }

    /// [`inheriting_checks`](Self::inheriting_checks) of every one of `sources`.
    /// If several of them failed, the first one's failure is reported.
    pub(crate) fn inheriting_all_checks(self, sources: &[&Tensor]) -> Result<Tensor> {
        // A source comes before what the value has inherited so far.
        let mut sources = sources.iter().rev();
        sources.try_fold(self, |value, source| value.inheriting_checks(source))
    }

    /// Build a tensor from parts **with** an autograd node (used by the
    /// [`record`](crate::autograd::record) engine).
    pub(crate) fn from_parts_traced(
        storage: Storage,
        layout: Layout,
        node: Arc<crate::autograd::Node>,
    ) -> Tensor {
        Tensor(Arc::new(Inner {
            storage,
            layout,
            node: Some(node),
        }))
    }

    /// A borrowed view over storage that is known to be ready for a backend.
    #[allow(dead_code)]
    pub(crate) fn view(&self) -> View<'_> {
        View::new(&self.0.storage, &self.0.layout)
    }

    /// Resolve a pending value before constructing a backend view.
    pub(crate) fn ready_view(&self) -> Result<View<'_>> {
        let storage = self.0.storage.ready()?;
        Ok(View::new(storage, &self.0.layout))
    }

    /// The storage buffer (crate-internal).
    pub(crate) fn storage(&self) -> &Storage {
        &self.0.storage
    }

    /// The layout (crate-internal).
    pub(crate) fn layout(&self) -> &Layout {
        &self.0.layout
    }

    /// The autograd node, if this tensor is traced (crate-internal).
    pub(crate) fn node(&self) -> Option<&Arc<crate::autograd::Node>> {
        self.0.node.as_ref()
    }

    /// Whether two handles name the same storage/layout/autograd body. Used by
    /// the typed wrappers' tests to assert that erasing/refining a marker is a
    /// zero-copy handle reuse.
    #[cfg(all(test, feature = "typed"))]
    pub(crate) fn ptr_eq(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    // ---- accessors -------------------------------------------------------

    /// The logical shape.
    pub fn shape(&self) -> &Shape {
        self.0.layout.shape()
    }

    /// Dimension sizes, outermost first.
    pub fn dims(&self) -> &[usize] {
        self.0.layout.dims()
    }

    /// Number of axes (0 for a scalar).
    pub fn rank(&self) -> usize {
        self.0.layout.rank()
    }

    /// Total number of elements.
    pub fn num_elements(&self) -> usize {
        self.0.layout.num_elements()
    }

    /// The element dtype.
    pub fn dtype(&self) -> DType {
        self.0.storage.dtype()
    }

    /// The device the tensor lives on.
    pub fn device(&self) -> Device {
        self.0.storage.device()
    }

    /// Whether the recorded layout is canonical row-major at offset 0
    /// (crate-internal).
    ///
    /// Deliberately not public: an infallible layout predicate would let
    /// callers branch on how a tensor is stored, which commits every tensor to
    /// a decided physical layout before execution and forecloses a fusion pass
    /// picking one (NCHW↔NHWC, a transposed operand folded into a GEMM). What
    /// this reports is the logical layout as recorded, not a promise about
    /// physical storage — so the only place it surfaces outside the crate is
    /// the `contiguous` field of [`Debug`](std::fmt::Debug), as a debugging
    /// aid rather than a contract.
    pub(crate) fn is_contiguous(&self) -> bool {
        self.0.layout.is_contiguous()
    }

    /// Assert rank 1, returning the single dimension.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RankMismatch`] if `self` is not rank 1.
    pub fn dims1(&self) -> Result<usize> {
        match self.dims() {
            &[a] => Ok(a),
            d => Err(Error::rank_mismatch("dims1", 1, d.len())),
        }
    }

    /// Assert rank 2, returning `(d0, d1)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RankMismatch`] if `self` is not rank 2.
    pub fn dims2(&self) -> Result<(usize, usize)> {
        match self.dims() {
            &[a, b] => Ok((a, b)),
            d => Err(Error::rank_mismatch("dims2", 2, d.len())),
        }
    }

    /// Assert rank 3, returning `(d0, d1, d2)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RankMismatch`] if `self` is not rank 3.
    pub fn dims3(&self) -> Result<(usize, usize, usize)> {
        match self.dims() {
            &[a, b, c] => Ok((a, b, c)),
            d => Err(Error::rank_mismatch("dims3", 3, d.len())),
        }
    }

    /// Assert rank 4, returning `(d0, d1, d2, d3)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RankMismatch`] if `self` is not rank 4.
    pub fn dims4(&self) -> Result<(usize, usize, usize, usize)> {
        match self.dims() {
            &[a, b, c, d] => Ok((a, b, c, d)),
            d => Err(Error::rank_mismatch("dims4", 4, d.len())),
        }
    }

    // ---- autograd (delegated to the engine) ------------------------------

    /// Turn this tensor into a traced leaf for grad-wrt-input (exploration
    /// §4.3). The **returned** binding must be used in both the computation
    /// and the [`Grads::wrt_input`](crate::Grads::wrt_input) lookup.
    /// Errors with [`Error::InvalidArg`](crate::Error::InvalidArg)
    /// (`op: "traced"`) if `self` already carries a graph — double-tracing is
    /// a bug. (`NotTraced` is reserved for the opposite condition: a
    /// `backward()`/lookup on a tensor with *no* graph.)
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArg`](crate::Error::InvalidArg) if `self`
    /// already carries a graph.
    pub fn traced(&self) -> Result<Tensor> {
        autograd::traced(self)
    }

    /// Reverse-mode autodiff from this tensor, returning a fresh, linear
    /// [`Grads`]. [`Error::NotTraced`](crate::Error::NotTraced) if this
    /// tensor carries no autograd graph.
    ///
    /// The graph stays usable, and with it every activation the forward pass
    /// saved, for as long as this tensor lives. A training step that is done
    /// with its loss should call [`into_backward`](Tensor::into_backward).
    ///
    /// # Differentiating a gradient
    ///
    /// The returned gradients are plain values that carry no graph. A loss term
    /// built from one, such as a gradient penalty, is a constant to a later
    /// `backward` and contributes nothing to any parameter's gradient. To
    /// differentiate through a gradient, ask for a traced one with
    /// [`BackwardOptions::with_create_graph`], or use a transform from
    /// [`func`](crate::func).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotTraced`](crate::Error::NotTraced) if `self`
    /// carries no autograd graph.
    pub fn backward(&self) -> Result<Grads> {
        autograd::backward("backward", self.clone(), &BackwardOptions::new())
    }

    /// [`backward`](Tensor::backward), consuming the tensor so that its graph
    /// is freed during the walk.
    ///
    /// Each op's saved activations are released as soon as that op has been
    /// differentiated, so they make room for the gradients instead of staying
    /// alive next to them and through the optimizer step that follows. Read a
    /// loss value you want to log before this call.
    ///
    /// Any other handle into the graph (a clone of this tensor, or an
    /// intermediate result still in scope) keeps the part it reaches alive;
    /// the gradients are the same either way.
    ///
    /// # Errors
    ///
    /// As [`backward`](Tensor::backward).
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::prelude::*;
    ///
    /// let mut rng = Rng::seed(0);
    /// let mut model = Linear::new(4, 1, &Device::Cpu, &mut rng)?;
    /// let mut optimizer = Sgd::new(0.1);
    /// let x = Tensor::ones([8, 4], DType::F32, &Device::Cpu)?;
    ///
    /// let loss = model.forward(&x, Mode::TRAIN)?.mean_all()?;
    /// println!("loss {}", loss.item()?);
    /// optimizer.step(&mut model, loss.into_backward()?)?;
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn into_backward(self) -> Result<Grads> {
        autograd::backward("into_backward", self, &BackwardOptions::new())
    }

    /// [`backward`](Tensor::backward) with explicit [`BackwardOptions`]: a
    /// starting cotangent other than ones, anomaly detection, or gradients that
    /// can be differentiated again.
    ///
    /// # Errors
    ///
    /// As [`backward`](Tensor::backward), plus
    /// [`Error::ShapeMismatch`](crate::Error::ShapeMismatch),
    /// [`Error::DTypeMismatch`](crate::Error::DTypeMismatch) or
    /// [`Error::DeviceMismatch`](crate::Error::DeviceMismatch) if the
    /// cotangent does not match this tensor, and
    /// [`Error::NonFiniteGrad`](crate::Error::NonFiniteGrad) if anomaly
    /// detection is on and finds one.
    pub fn backward_with(&self, options: &BackwardOptions) -> Result<Grads> {
        autograd::backward("backward_with", self.clone(), options)
    }

    /// [`backward_with`](Tensor::backward_with), consuming the tensor as
    /// [`into_backward`](Tensor::into_backward) does.
    ///
    /// Under [`with_create_graph`](BackwardOptions::with_create_graph) the
    /// traced gradients still refer to the graph, so it is freed when they are
    /// dropped and not during the walk.
    ///
    /// # Errors
    ///
    /// As [`backward_with`](Tensor::backward_with).
    pub fn into_backward_with(self, options: &BackwardOptions) -> Result<Grads> {
        autograd::backward("into_backward_with", self, options)
    }

    /// Give `value` a hand-written gradient with respect to `inputs`.
    ///
    /// The result holds `value`'s elements, and backward calls `backward` in
    /// place of whatever produced them; a graph `value` already carries is
    /// dropped. `op` names the operation in errors.
    ///
    /// `backward` receives a [`BackwardCtx`] and the cotangent `g`, which has
    /// `value`'s shape, dtype and device. It returns one entry per input, in
    /// order: the gradient, with exactly that input's shape, dtype and device,
    /// or `None` for an input that receives none. Not every input needs its
    /// gradient, one that carries no graph for example:
    /// [`ctx.needs(i)`](BackwardCtx::needs) is false for it, and whatever the
    /// rule returns in its place is ignored without being looked at. When no
    /// input carries a graph, neither does the result, and `backward` is
    /// dropped.
    ///
    /// # What the rule may depend on
    ///
    /// List every tensor that the *value* depends on differentiably in
    /// `inputs`. One that is left out gets no gradient from this op, and
    /// nothing can notice.
    ///
    /// Capture [`detach`](Tensor::detach)ed copies of the tensors the rule
    /// reads. A traced capture yields the same first-order gradients, but it
    /// keeps the graph behind that tensor alive for as long as this op is, and
    /// makes the rule's own arithmetic record a graph that is then discarded.
    ///
    /// # Second derivatives
    ///
    /// The gradient this defines is first-order. A backward pass that
    /// [creates a graph](BackwardOptions::with_create_graph), and the transforms
    /// in [`func`](crate::func), can compute and use it. But the engine cannot
    /// tell how the rule computes it, so *differentiating* that gradient with
    /// respect to anything that `inputs` or the cotangent depend on is an
    /// [`Error::NotDifferentiable`](crate::Error::NotDifferentiable) naming
    /// `op`, and not a second derivative that misses a term. In such a pass
    /// `None` counts as a gradient of zero, and is guarded like any other.
    ///
    /// The guarantee does not reach further than `inputs`: how the gradient
    /// depends on a tensor that was only captured goes unnoticed. Use
    /// [`with_differentiable_gradient`](Tensor::with_differentiable_gradient)
    /// where second derivatives matter.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) if `value` is not a
    /// float tensor. The backward pass reports an error of `backward` itself
    /// unchanged, and otherwise fails naming `op`:
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) on a wrong number of
    /// gradients, [`Error::ShapeMismatch`](crate::Error::ShapeMismatch),
    /// [`Error::DTypeMismatch`](crate::Error::DTypeMismatch) or
    /// [`Error::DeviceMismatch`](crate::Error::DeviceMismatch) on one that
    /// does not match an input that needs it.
    ///
    /// # Examples
    ///
    /// The straight-through estimator: round in the forward pass, and pretend
    /// it was the identity in the backward pass (the gradient of
    /// [`round`](Tensor::round) itself is zero everywhere).
    ///
    /// ```
    /// use rstorch::prelude::*;
    ///
    /// fn round_ste(x: &Tensor) -> Result<Tensor> {
    ///     let rounded = x.detach().round()?;
    ///     Tensor::with_gradient("round_ste", &rounded, &[x], |_, g| {
    ///         Ok(vec![Some(g.clone())])
    ///     })
    /// }
    ///
    /// let x = Tensor::from_vec(vec![0.2f32, 1.7], [2], &Device::Cpu)?.traced()?;
    /// let y = round_ste(&x)?;
    /// assert_eq!(y.to_vec::<f32>()?, vec![0.0, 2.0]);
    /// assert_eq!(y.backward()?.wrt_input(&x)?.to_vec::<f32>()?, vec![1.0, 1.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    ///
    /// Gradient reversal, for adversarial training: the identity forward, a
    /// negated and scaled gradient backward.
    ///
    /// ```
    /// use rstorch::prelude::*;
    ///
    /// fn reverse_gradient(x: &Tensor, lambda: f64) -> Result<Tensor> {
    ///     Tensor::with_gradient("reverse_gradient", x, &[x], move |_, g| {
    ///         Ok(vec![Some(g.mul_scalar(-lambda)?)])
    ///     })
    /// }
    ///
    /// let x = Tensor::from_vec(vec![1.0f32, 2.0], [2], &Device::Cpu)?.traced()?;
    /// let y = reverse_gradient(&x, 0.5)?.mul_scalar(4.0)?;
    /// assert_eq!(y.to_vec::<f32>()?, vec![4.0, 8.0]);
    /// assert_eq!(y.backward()?.wrt_input(&x)?.to_vec::<f32>()?, vec![-2.0, -2.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn with_gradient<F>(
        op: &'static str,
        value: &Tensor,
        inputs: &[&Tensor],
        backward: F,
    ) -> Result<Tensor>
    where
        F: Fn(&BackwardCtx<'_>, &Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
    {
        autograd::with_custom_rule(op, value, inputs, true, |_| backward)
    }

    /// [`with_gradient`](Tensor::with_gradient) for a gradient that can itself
    /// be differentiated, by a backward pass that ran
    /// [`with_create_graph`](BackwardOptions::with_create_graph).
    ///
    /// `backward` additionally receives the inputs, in order. It must compute
    /// the gradients from *those* tensors and `g`, with operations of this
    /// crate: when a graph is being created they are traced, and the
    /// computation is what gets differentiated. The op keeps all of its inputs
    /// alive to be able to pass them.
    ///
    /// The engine relies on the rule for the rest:
    ///
    /// - Every tensor the gradients depend on differentiably must be one of
    ///   `inputs`, and be read from there. A captured copy of an input, or a
    ///   value computed from one in advance, silently drops its second-order
    ///   term.
    /// - Any other tensor the closure captures must be
    ///   [`detach`](Tensor::detach)ed. A traced one is neither an input nor a
    ///   constant: whether the result depends on it would vary with what else
    ///   is being differentiated.
    /// - The gradients must be linear in `g`, without a shortcut for special
    ///   values of it. `None`, or a tensor that was not computed from `g` and
    ///   the inputs, is a constant to the next backward pass, and
    ///   [`func::jvp`](crate::func::jvp) differentiates with respect to `g`.
    ///
    /// Everything else, errors included, is as for
    /// [`with_gradient`](Tensor::with_gradient).
    ///
    /// # Errors
    ///
    /// As [`with_gradient`](Tensor::with_gradient).
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::BackwardOptions;
    /// use rstorch::prelude::*;
    ///
    /// fn cube(x: &Tensor) -> Result<Tensor> {
    ///     let value = x.detach().pow(3.0)?;
    ///     Tensor::with_differentiable_gradient("cube", &value, &[x], |_, inputs, g| {
    ///         let x = &inputs[0];
    ///         Ok(vec![Some(x.mul(x)?.mul_scalar(3.0)?.mul(g)?)])
    ///     })
    /// }
    ///
    /// let x = Tensor::from_vec(vec![2.0f32], [1], &Device::Cpu)?.traced()?;
    /// let traced = BackwardOptions::new().with_create_graph(true);
    /// let slope = cube(&x)?.backward_with(&traced)?.wrt_input(&x)?;
    /// assert_eq!(slope.to_vec::<f32>()?, vec![12.0]); // 3x²
    /// let curvature = slope.backward()?.wrt_input(&x)?;
    /// assert_eq!(curvature.to_vec::<f32>()?, vec![12.0]); // 6x
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn with_differentiable_gradient<F>(
        op: &'static str,
        value: &Tensor,
        inputs: &[&Tensor],
        backward: F,
    ) -> Result<Tensor>
    where
        F: Fn(&BackwardCtx<'_>, &[Tensor], &Tensor) -> Result<Vec<Option<Tensor>>>
            + Send
            + Sync
            + 'static,
    {
        autograd::with_custom_rule(op, value, inputs, false, |_| {
            let saved: Vec<Saved> = inputs
                .iter()
                .enumerate()
                .map(|(i, input)| Saved::input(i, input))
                .collect();
            move |ctx, g| {
                let inputs: Vec<Tensor> = saved.iter().map(|saved| saved.get(ctx)).collect();
                backward(ctx, &inputs, g)
            }
        })
    }

    /// A detached copy: shares this tensor's storage and layout but carries
    /// no autograd node. Differentiable ops treat it as a constant.
    ///
    /// The returned tensor is a fresh `Inner` with `node: None`; its storage
    /// and layout are cloned (both are `Arc`/cheap, so this is a refcount
    /// bump, not an element copy). It is the public spelling of the
    /// crate-internal `detach_shallow`; the two are identical because `Inner`
    /// already keeps storage and layout out of the autograd node.
    #[must_use]
    pub fn detach(&self) -> Tensor {
        self.detach_shallow()
    }

    /// [`detach`](Tensor::detach) that reuses this handle when it carries no
    /// graph in the first place.
    pub(crate) fn untraced(&self) -> Tensor {
        match self.node() {
            Some(_) => self.detach(),
            None => self.clone(),
        }
    }

    /// Internal shallow detach used by the detached-output capture rule:
    /// a fresh `Inner` sharing storage, `node: None`,
    /// built before the traced output is assembled. A backward closure that
    /// needs the op's output value (sigmoid/tanh/softmax) captures *this* form
    /// so the closure never holds an `Arc` back to its own output node.
    pub(crate) fn detach_shallow(&self) -> Tensor {
        Tensor::from_parts(self.0.storage.clone(), self.0.layout.clone())
    }

    // ---- constructors ----------------------------------------------------

    /// A tensor of zeros.
    ///
    /// # Errors
    ///
    /// As [`full`](Self::full).
    pub fn zeros(shape: impl Into<Shape>, dtype: DType, device: &Device) -> Result<Tensor> {
        Tensor::full(shape, 0.0, dtype, device)
    }

    /// A tensor of ones.
    ///
    /// # Errors
    ///
    /// As [`full`](Self::full).
    pub fn ones(shape: impl Into<Shape>, dtype: DType, device: &Device) -> Result<Tensor> {
        Tensor::full(shape, 1.0, dtype, device)
    }

    /// A tensor filled with `value` (narrowed to `dtype`).
    ///
    /// For [`I64`](crate::DType::I64) a fraction is truncated toward zero and
    /// an infinity becomes the nearest limit, as in
    /// [`masked_fill`](Self::masked_fill).
    ///
    /// The single overflow-validation point for constructed tensors is the
    /// contiguous layout, which errors with
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) (`op: "layout"`) if the
    /// element count overflows `usize`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArg`](crate::Error::InvalidArg) if `shape`'s
    /// element count overflows `usize` or `value` is NaN and `dtype` is
    /// [`I64`](crate::DType::I64), or
    /// [`Error::Backend`](crate::Error::Backend) if the host cannot allocate
    /// that many elements.
    pub fn full(
        shape: impl Into<Shape>,
        value: f64,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        ops::require_fillable("full", dtype, value)?;
        let layout = Layout::contiguous(shape)?;
        let storage = if crate::lazy::enabled() {
            crate::lazy::constant("full", value, dtype, *device, layout.dims().to_vec())?
        } else {
            dispatch::backend(*device).full(layout.num_elements(), dtype, value)?
        };
        Ok(Tensor::from_parts(storage, layout))
    }

    /// A tensor of zeros shaped, typed and placed like `self`.
    ///
    /// # Errors
    ///
    /// As [`full`](Self::full).
    pub fn zeros_like(&self) -> Result<Tensor> {
        self.full_like(0.0)
    }

    /// A tensor of ones shaped, typed and placed like `self`.
    ///
    /// # Errors
    ///
    /// As [`full`](Self::full).
    pub fn ones_like(&self) -> Result<Tensor> {
        self.full_like(1.0)
    }

    /// A tensor filled with `value`, inheriting `self`'s shape, dtype **and**
    /// device — the three things a companion tensor otherwise respells at
    /// every call site.
    ///
    /// Like [`full`](Self::full) this is an untraced constructor: the result
    /// is a fresh constant with `node: None`, so `self`'s autograd graph is
    /// never propagated into it. Calling it on a traced tensor is how the
    /// crate's own backwards spell "no gradient here"; the result is
    /// deliberately not differentiable with respect to `self`.
    ///
    /// # Errors
    ///
    /// As [`full`](Self::full).
    pub fn full_like(&self, value: f64) -> Result<Tensor> {
        Tensor::full(self.dims(), value, self.dtype(), &self.device())
    }

    /// A tensor from a host vector; the dtype is `T`'s. `data.len()` must
    /// equal the shape's element count
    /// ([`Error::ShapeMismatch`](crate::Error::ShapeMismatch)).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ShapeMismatch`](crate::Error::ShapeMismatch) if
    /// `data.len()` does not equal `shape`'s element count, or
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) if `shape`'s element
    /// count overflows `usize`.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::{Device, Tensor};
    ///
    /// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2], &Device::Cpu)?;
    /// assert_eq!(x.dims(), &[2, 2]);
    /// assert_eq!(x.to_vec::<f32>()?, vec![1.0, 2.0, 3.0, 4.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn from_vec<T: Element>(
        data: Vec<T>,
        shape: impl Into<Shape>,
        device: &Device,
    ) -> Result<Tensor> {
        let layout = Layout::contiguous(shape)?;
        let expected = layout.num_elements();
        if data.len() != expected {
            return Err(Error::ShapeMismatch {
                op: "from_vec",
                lhs: Shape::from(vec![data.len()]),
                rhs: layout.shape().clone(),
            });
        }
        let host = <T as HostConv>::into_cpu_storage(data);
        let storage = dispatch::backend(*device).transfer_in(host)?;
        Ok(Tensor::from_parts(storage, layout))
    }

    /// Uniform samples in `[0, 1)` (float `dtype` only). Consumes randomness
    /// from `rng`.
    ///
    /// A non-float `dtype` is [`Error::InvalidArg`](crate::Error::InvalidArg):
    /// only floating-point tensors participate in autograd, and a "random
    /// integer tensor" has no single obvious meaning here.
    ///
    /// A given seed reproduces a given tensor for a fixed shape, dtype,
    /// backend, feature set and build. Reproducibility is scoped to that
    /// tuple: values are not promised to match across backends or across
    /// versions, because whether samples are drawn on the host and uploaded or
    /// generated on the device is an implementation detail.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArg`](crate::Error::InvalidArg) if `dtype` is
    /// not a float dtype, or if `shape`'s element count overflows `usize`, and
    /// [`Error::Backend`](crate::Error::Backend) if the host cannot allocate
    /// that many elements. `rng` is not advanced in any of these cases.
    pub fn rand(
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Rng,
    ) -> Result<Tensor> {
        // Narrowing rounds, and would take the topmost draws up to 1.0. The
        // cap touches no other draw: anything else above it rounds down to it.
        let cap = below_one(dtype);
        Tensor::sampled("rand", shape, dtype, device, rng, |r| {
            r.uniform(0.0, 1.0).min(cap)
        })
    }

    /// Standard-normal samples (float `dtype` only). Consumes randomness from
    /// `rng`.
    ///
    /// A non-float `dtype` is [`Error::InvalidArg`](crate::Error::InvalidArg)
    /// (see [`rand`](Tensor::rand)).
    ///
    /// # Errors
    ///
    /// As [`rand`](Self::rand).
    pub fn randn(
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Rng,
    ) -> Result<Tensor> {
        Tensor::sampled("randn", shape, dtype, device, rng, |r| r.normal(0.0, 1.0))
    }

    /// Shared body of [`rand`](Tensor::rand)/[`randn`](Tensor::randn) and
    /// [`nn::init::trunc_normal`](crate::nn::init::trunc_normal): draw
    /// `num_elements` host samples as `f64` (each via `draw`), narrow them into
    /// the float `dtype`'s host buffer, and upload. Samples are drawn in
    /// row-major order, so a given `rng` state reproduces a given tensor for a
    /// fixed (seed, shape, dtype, backend, build) — that tuple, and no wider.
    /// Reproducibility across backends is deliberately **not** promised: it
    /// would freeze host-draw-then-upload as the only legal strategy and
    /// foreclose a counter-based on-device generator, which is what makes
    /// sampling fusible into a surrounding elementwise chain.
    pub(crate) fn sampled(
        op: &'static str,
        shape: impl Into<Shape>,
        dtype: DType,
        device: &Device,
        rng: &mut Rng,
        mut draw: impl FnMut(&mut Rng) -> f64,
    ) -> Result<Tensor> {
        if !dtype.is_float() {
            return Err(Error::InvalidArg {
                op,
                msg: format!("{op} requires a float dtype, got {dtype}"),
            });
        }
        let layout = Layout::contiguous(shape)?;
        let len = layout.num_elements();
        let host = match dtype {
            DType::F16 => HostConv::into_cpu_storage(try_from_fn(op, len, |_| {
                half::f16::from_f64(draw(rng))
            })?),
            DType::BF16 => HostConv::into_cpu_storage(try_from_fn(op, len, |_| {
                half::bf16::from_f64(draw(rng))
            })?),
            DType::F32 => HostConv::into_cpu_storage(try_from_fn(op, len, |_| draw(rng) as f32)?),
            DType::F64 => HostConv::into_cpu_storage(try_from_fn(op, len, |_| draw(rng))?),
            // Guarded by the `is_float` check above; the two integer/bool
            // dtypes never reach here.
            DType::I64 | DType::Bool => unreachable!("non-float dtype passed is_float check"),
        };
        let storage = dispatch::backend(*device).transfer_in(host)?;
        Ok(Tensor::from_parts(storage, layout))
    }

    /// A 1-D range `[start, end)` stepped by `step` (the sole owner of
    /// `arange`; the indexing set builds on it).
    ///
    /// `step` must be non-zero and every bound finite
    /// ([`Error::InvalidArg`](crate::Error::InvalidArg) otherwise). The value
    /// count is `ceil((end - start) / step)`, or zero when `step` points away
    /// from `end` (an empty range, matching `PyTorch` rather than erroring).
    /// Values are generated as `f64` (`start + i * step`) and narrowed to
    /// `dtype`; a [`Bool`](crate::DType::Bool) `dtype` is
    /// [`Error::InvalidArg`](crate::Error::InvalidArg) since a stepped range is
    /// not a boolean sequence, and so is a range whose element count would not
    /// fit in `usize`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArg`](crate::Error::InvalidArg) if any of
    /// `start`/`end`/`step` is not finite, if `step` is zero, if `dtype` is
    /// [`Bool`](crate::DType::Bool), or if the resulting element count would
    /// not fit in `usize`. Returns [`Error::Backend`](crate::Error::Backend) if
    /// the host cannot allocate that many elements.
    pub fn arange(
        start: f64,
        end: f64,
        step: f64,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        // Non-finite bounds first: a NaN `step` is not caught by `== 0.0`, and
        // an infinite span would silently saturate the `as usize` cast below
        // into a nonsense element count.
        if !start.is_finite() || !end.is_finite() || !step.is_finite() {
            return Err(Error::InvalidArg {
                op: "arange",
                msg: format!("start, end and step must be finite (got {start}, {end}, {step})"),
            });
        }
        if step == 0.0 {
            return Err(Error::InvalidArg {
                op: "arange",
                msg: "step must be non-zero".to_string(),
            });
        }
        if matches!(dtype, DType::Bool) {
            return Err(Error::InvalidArg {
                op: "arange",
                msg: "arange does not support the bool dtype".to_string(),
            });
        }
        // Count = ceil((end - start) / step), clamped at 0 for an empty range
        // (wrong-direction step yields a negative quotient -> no elements,
        // matching PyTorch).
        let span = (end - start) / step;
        let count = if span > 0.0 {
            // `span` can still be infinite here (a tiny `step` over a huge
            // range); `>=` against `usize::MAX` catches that as well.
            let ceil = span.ceil();
            if ceil >= usize::MAX as f64 {
                return Err(Error::InvalidArg {
                    op: "arange",
                    msg: format!("range {start}..{end} by {step} has too many elements"),
                });
            }
            ceil as usize
        } else {
            0
        };
        let value = |i: usize| start + (i as f64) * step;
        let host = match dtype {
            DType::F16 => HostConv::into_cpu_storage(try_from_fn("arange", count, |i| {
                half::f16::from_f64(value(i))
            })?),
            DType::BF16 => HostConv::into_cpu_storage(try_from_fn("arange", count, |i| {
                half::bf16::from_f64(value(i))
            })?),
            DType::F32 => {
                HostConv::into_cpu_storage(try_from_fn("arange", count, |i| value(i) as f32)?)
            }
            DType::F64 => HostConv::into_cpu_storage(try_from_fn("arange", count, value)?),
            DType::I64 => {
                HostConv::into_cpu_storage(try_from_fn("arange", count, |i| value(i) as i64)?)
            }
            DType::Bool => unreachable!("bool rejected above"),
        };
        let layout = Layout::contiguous([count])?;
        let storage = dispatch::backend(*device).transfer_in(host)?;
        Ok(Tensor::from_parts(storage, layout))
    }

    // ---- host transfer / movement ----------------------------------------

    /// Copy the tensor's elements to a host `Vec` in row-major order (a host
    /// boundary: synchronizes the backend). Dtype must be `T`, else
    /// [`Error::DTypeMismatch`](crate::Error::DTypeMismatch).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DTypeMismatch`](crate::Error::DTypeMismatch) if
    /// `self`'s dtype is not `T`.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        if self.dtype() != T::DTYPE {
            return Err(Error::DTypeMismatch {
                op: "to_vec",
                expected: T::DTYPE,
                got: self.dtype(),
            });
        }
        let host = dispatch::backend(self.device()).transfer_out(self.ready_view()?)?;
        <T as HostConv>::try_from_cpu_storage(&host, "to_vec")
    }

    /// Read a single-element tensor as a scalar of type `T`. The tensor must
    /// have exactly one element ([`Error::InvalidArg`](crate::Error::InvalidArg))
    /// and dtype `T` ([`Error::DTypeMismatch`](crate::Error::DTypeMismatch)).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArg`](crate::Error::InvalidArg) if `self` does
    /// not have exactly one element, or
    /// [`Error::DTypeMismatch`](crate::Error::DTypeMismatch) if its dtype is
    /// not `T`.
    pub fn to_scalar<T: Element>(&self) -> Result<T> {
        if self.num_elements() != 1 {
            return Err(Error::InvalidArg {
                op: "to_scalar",
                msg: format!(
                    "to_scalar requires a single-element tensor, got shape {}",
                    self.shape()
                ),
            });
        }
        Ok(self.to_vec::<T>()?[0])
    }

    /// Read a single-element tensor as `f64` regardless of dtype (the
    /// dtype-agnostic convenience behind loss/accuracy reads). The tensor must
    /// have exactly one element ([`Error::InvalidArg`](crate::Error::InvalidArg)).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArg`](crate::Error::InvalidArg) if `self` does
    /// not have exactly one element.
    pub fn item(&self) -> Result<f64> {
        if self.num_elements() != 1 {
            return Err(Error::InvalidArg {
                op: "item",
                msg: format!(
                    "item requires a single-element tensor, got shape {}",
                    self.shape()
                ),
            });
        }
        let host = dispatch::backend(self.device()).transfer_out(self.ready_view()?)?;
        let v = match &host {
            CpuStorage::F16(a) => a[0].to_f64(),
            CpuStorage::BF16(a) => a[0].to_f64(),
            CpuStorage::F32(a) => a[0] as f64,
            CpuStorage::F64(a) => a[0],
            CpuStorage::I64(a) => a[0] as f64,
            CpuStorage::Bool(a) => {
                if a[0] {
                    1.0
                } else {
                    0.0
                }
            }
        };
        Ok(v)
    }

    /// Force this tensor's value to be materialized, then flush its device.
    ///
    /// Deferred element-wise expressions are realized up to this tensor before
    /// the backend-wide synchronization. With eager execution the first step
    /// is already complete, so this retains the existing device flush.
    ///
    /// The backend synchronization remains **device-wide**: it waits for every
    /// operation already submitted on this device, not only work this tensor
    /// depends on. CPU kernels are synchronous and therefore have no queued
    /// work to wait for.
    ///
    /// Nothing is returned — reading values is [`to_vec`](Tensor::to_vec),
    /// [`to_scalar`](Tensor::to_scalar) or [`item`](Tensor::item), each of
    /// which is a host boundary that synchronizes on its own.
    ///
    /// # Errors
    ///
    /// What reading this tensor would report:
    /// [`Error::Backend`](crate::Error::Backend) if the device could not compute
    /// it, or [`Error::IndexOutOfBounds`](crate::Error::IndexOutOfBounds) for an
    /// index out of range in anything it was computed from, which the
    /// accelerators only find out while running.
    ///
    /// Because the wait is device-wide, an error on Metal and CUDA need not come
    /// from this tensor's own dependencies: if there is nothing wrong with those,
    /// it is the first one on the device that no call has returned yet. See
    /// [`Device::synchronize`](crate::Device::synchronize), which reports that on
    /// every device.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::{DType, Device, Tensor};
    ///
    /// let device = Device::best_available();
    /// let x = Tensor::ones([128, 128], DType::F32, &device)?;
    /// let y = x.matmul(&x)?;
    /// y.realize()?; // the matmul has run, and nothing was copied to the host
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn realize(&self) -> Result<()> {
        let storage = self.storage().ready()?;
        dispatch::backend(self.device()).settle(storage)
    }

    /// What reading this tensor would report, as far as that is known already.
    /// Never waits for the device, nor realizes a deferred expression.
    pub(crate) fn known_failure(&self) -> Option<Arc<dyn crate::backend::deferred::Deferred>> {
        crate::lazy::known_failure(self.storage())
    }

    /// Move to `device`. A differentiable op: the backward pass moves the
    /// cotangent back to the source device. Equal devices are returned without
    /// a copy; different devices use the explicit host transfer path.
    ///
    /// # Errors
    ///
    pub fn to_device(&self, device: &Device) -> Result<Tensor> {
        if self.device() == *device {
            return Ok(self.clone());
        }
        let host = dispatch::backend(self.device()).transfer_out(self.ready_view()?)?;
        let storage = dispatch::backend(*device).transfer_in(host)?;
        let layout = Layout::contiguous(self.shape().clone())?;
        let out = Tensor::from_parts(storage, layout);
        Ok(autograd::record("to_device", out, &[self], |_| {
            let src = self.device();
            move |_, g| Ok(vec![Some(g.to_device(&src)?)])
        }))
    }

    /// Cast to `dtype` via the backend Cast kernel. A differentiable op: the
    /// backward pass casts the cotangent back to the input dtype (meaningful
    /// for float↔float; the engine drops gradients for integer/bool inputs).
    ///
    /// The CPU casts between every pair of dtypes; an accelerator only between
    /// the ones it stores (none of them has [`F64`](crate::DType::F64)).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`](crate::Error::Unsupported) if this tensor's
    /// dtype cannot be cast to `dtype` on the current backend.
    pub fn to_dtype(&self, dtype: DType) -> Result<Tensor> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        let storage = if crate::lazy::enabled() {
            crate::lazy::cast(
                "to_dtype",
                self.storage(),
                self.layout(),
                dtype,
                self.device(),
            )?
        } else {
            dispatch::backend(self.device()).cast(self.ready_view()?, dtype)?
        };
        let layout = Layout::contiguous(self.shape().clone())?;
        let out = Tensor::from_parts(storage, layout);
        Ok(autograd::record("to_dtype", out, &[self], |_| {
            let src = self.dtype();
            move |_, g| Ok(vec![Some(g.to_dtype(src)?)])
        }))
    }

    /// A copy whose recorded layout is canonical row-major, or `self` unchanged
    /// when its layout already is. Value-identity, so it is transparent to
    /// autograd (the cotangent flows straight through).
    ///
    /// That is a statement about the logical layout as recorded, not a promise
    /// about physical storage: a backend stays free to hold the elements
    /// however it likes, so long as they read back in row-major logical order.
    /// Call this when an op wants a dense operand, not to reason about bytes.
    ///
    /// # Errors
    /// Propagates any backend copy error from `self`'s device.
    pub fn contiguous(&self) -> Result<Tensor> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        let storage = if crate::lazy::enabled() {
            crate::lazy::copy(
                "contiguous",
                self.storage(),
                self.layout(),
                self.dtype(),
                self.device(),
            )?
        } else {
            dispatch::backend(self.device()).copy_strided(self.ready_view()?)?
        };
        let layout = Layout::contiguous(self.shape().clone())?;
        let out = Tensor::from_parts(storage, layout);
        Ok(autograd::record("contiguous", out, &[self], |_| {
            move |_, g| Ok(vec![Some(g.clone())])
        }))
    }

    // ---- broadcast-gradient reduction ------------------------------------

    /// Sum this tensor — the *broadcast* side of some op — back down to
    /// `target_dims`, the shape of the operand it was broadcast from. Every
    /// binary, broadcasting, and reduction backward in the op layer ends in a
    /// call to this.
    ///
    /// # Contract
    ///
    /// `self.dims()` must be a shape that `target_dims` broadcasts *to* under
    /// the NumPy/PyTorch rules: align the two to the right, leaving
    /// `pad = self.rank() - target_dims.len()` leading source axes unmatched,
    /// and require of every aligned pair `(t, s)` that `t == s` or `t == 1`.
    /// The reduction is then exactly the transpose of that broadcast:
    ///
    /// - each of the `pad` unmatched **leading** axes is summed away and
    ///   dropped (it was created by right-alignment), and
    /// - each aligned axis with `t == 1 < s` is summed away and re-inserted
    ///   at size 1 (it was expanded from a size-1 axis).
    ///
    /// Aligned axes with `t == s` are left untouched, including `t == s == 1`.
    ///
    /// The result has **exactly** `target_dims` — not merely a
    /// broadcast-compatible shape — is contiguous, and keeps `self`'s dtype
    /// and device. When `self.dims()` already equals `target_dims` this is the
    /// identity and `self` is returned unchanged (an `Arc` bump, no kernel
    /// call), which is the common case for the non-broadcast operand of a
    /// binary op.
    ///
    /// Summation goes through the backend `reduce` entry point with
    /// `ReduceOp::Sum`, one axis per call, highest axis index first so the
    /// indices of the axes still to be reduced stay valid as each reduction
    /// drops one. F16/BF16 inputs are widened before the first reduction and
    /// remain F32 across every reduced axis, then narrow once at the final
    /// requested shape.
    ///
    /// # Errors
    ///
    /// - [`Error::ShapeMismatch`](crate::Error::ShapeMismatch) with
    ///   `op: "sum_to"`, `lhs` = `self.shape()` and `rhs` = `target_dims`,
    ///   when `target_dims` has a higher rank than `self` or an aligned axis
    ///   pair is neither equal nor `1` on the target side. That is the "these
    ///   two shapes never broadcast" case, i.e. a bug in the calling backward
    ///   rather than bad user input.
    /// - Whatever the backend reduce reports — notably
    ///   [`Error::Unsupported`](crate::Error::Unsupported) on a
    ///   [`Bool`](crate::DType::Bool) tensor, which has no sum.
    ///
    /// # Gradient
    ///
    /// Recorded as one op, whose backward is the broadcast it is the transpose
    /// of. That only matters inside a backward pass that creates a graph.
    pub(crate) fn sum_to(&self, target_dims: &[usize]) -> Result<Tensor> {
        let src = self.dims();
        let mismatch = || Error::ShapeMismatch {
            op: "sum_to",
            lhs: self.shape().clone(),
            rhs: Shape::from(target_dims.to_vec()),
        };
        if target_dims.len() > src.len() {
            return Err(mismatch());
        }
        let pad = src.len() - target_dims.len();

        // Which source axes vanish into the sum: every unmatched leading axis,
        // plus every aligned axis the target holds at 1 while the source
        // expanded it. Ascending by construction.
        let mut reduce_axes: Vec<usize> = (0..pad).collect();
        for (i, &t) in target_dims.iter().enumerate() {
            let s = src[pad + i];
            if t == s {
                continue;
            }
            if t != 1 {
                return Err(mismatch());
            }
            reduce_axes.push(pad + i);
        }

        if reduce_axes.is_empty() {
            // Nothing was broadcast: the shapes are already identical.
            debug_assert_eq!(src, target_dims);
            return Ok(self.clone());
        }

        let recorded = |out: Tensor| {
            autograd::record("sum_to", out, &[self], |_| {
                let src = src.to_vec();
                move |_, g| Ok(vec![Some(g.broadcast_to(src.clone())?)])
            })
        };

        if target_dims.iter().all(|&t| t == 1) {
            // Everything collapses, so there is one total to round. Errors are
            // named after the kernel, as on the axis-by-axis path.
            let total = ops::reduce::total_all("reduce", &self.detach(), false)?;
            let layout = Layout::contiguous(target_dims)?;
            return Ok(recorded(Tensor::from_parts(
                total.storage().clone(),
                layout,
            )));
        }

        let dtype = self.dtype();
        let accumulation_dtype = dtype.accumulation_dtype();
        let mut cur = self.untraced();
        if accumulation_dtype != dtype {
            cur = cur.to_dtype(accumulation_dtype)?;
        }
        // Highest axis first: dropping axis `k` leaves every axis below `k`
        // at its original index.
        let backend = dispatch::backend(self.device());
        for &axis in reduce_axes.iter().rev() {
            let storage = backend.reduce(ReduceOp::Sum, cur.ready_view()?, axis)?;
            let dims: Vec<usize> = cur
                .dims()
                .iter()
                .enumerate()
                .filter(|&(a, _)| a != axis)
                .map(|(_, &d)| d)
                .collect();
            cur = Tensor::from_parts(storage, Layout::contiguous(dims)?);
        }
        if cur.dtype() != dtype {
            cur = cur.to_dtype(dtype)?;
        }

        // What survives is `target_dims` with its summed-away size-1 axes
        // deleted, so the element counts agree and re-viewing the (contiguous)
        // reduction output as `target_dims` simply puts them back.
        let layout = Layout::contiguous(target_dims)?;
        debug_assert_eq!(layout.num_elements(), cur.num_elements());
        Ok(recorded(Tensor::from_parts(cur.storage().clone(), layout)))
    }
}

/// The largest value below `1.0` that the float `dtype` holds: `1 − 2⁻ᵖ` for a
/// `p`-bit significand.
fn below_one(dtype: DType) -> f64 {
    let bits = match dtype {
        DType::F16 => half::f16::MANTISSA_DIGITS,
        DType::BF16 => half::bf16::MANTISSA_DIGITS,
        DType::F32 => f32::MANTISSA_DIGITS,
        _ => f64::MANTISSA_DIGITS,
    };
    1.0 - 1.0 / (1u64 << bits) as f64
}

// `Tensor` must be `Send + Sync`. This fails to compile if
// any field of `Inner` ever loses those bounds.
const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}

    fn check() {
        assert_send_sync::<Tensor>();
    }
    let _ = check;
};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod extraction_regression_tests {
    use super::*;

    #[test]
    fn host_extraction_checks_dtype_before_conversion_and_preserves_scalar_precedence() {
        let values = Tensor::from_vec(vec![1.0f32, 2.0], [2], &Device::Cpu).unwrap();
        assert!(matches!(
            values.to_vec::<i64>(),
            Err(Error::DTypeMismatch {
                op: "to_vec",
                expected: DType::I64,
                got: DType::F32,
            })
        ));
        assert!(matches!(
            values.to_scalar::<i64>(),
            Err(Error::InvalidArg {
                op: "to_scalar",
                ..
            })
        ));
    }
}
