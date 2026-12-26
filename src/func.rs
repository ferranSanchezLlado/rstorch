//! Derivatives of functions: [`grad`], [`vjp`], [`jvp`], [`hvp`], [`jacobian`]
//! and [`hessian`].
//!
//! [`Tensor::backward`](crate::Tensor::backward) differentiates a loss with
//! respect to every parameter it was computed from, for an optimizer. The
//! functions here take a closure over one tensor and differentiate it with
//! respect to that tensor alone, which is what gradient penalties,
//! physics-informed losses, saliency and second-order methods need. The closure
//! is called once, and may use parameters, `&mut` models, and other tensors.
//!
//! # Results are differentiable
//!
//! A result is traced exactly when the closure used something traced, or the
//! tensors passed in were traced. It then takes part in a surrounding loss
//! with all of its higher-order terms, and the functions nest to any order. The
//! critic of a Wasserstein GAN with its gradient penalty, where the parameters
//! are the traced part:
//!
//! ```
//! use rstorch::func;
//! use rstorch::prelude::*;
//!
//! let device = Device::Cpu;
//! let mut rng = Rng::seed(0);
//! let mut critic = Linear::new(4, 1, &device, &mut rng)?;
//! let mut optimizer = Adam::new(1e-2);
//! let real = Tensor::randn([8, 4], DType::F32, &device, &mut rng)?;
//! let fake = Tensor::zeros([8, 4], DType::F32, &device)?;
//!
//! // The slope of the critic should have norm 1 between the two.
//! let between = real.add(&fake)?.mul_scalar(0.5)?;
//! let slope = func::grad(|x| critic.forward(x, Mode::TRAIN)?.sum_all(), &between)?;
//! let penalty = slope.norm(1, 2.0)?.sub_scalar(1.0)?.pow(2.0)?.mean_all()?;
//!
//! let real_score = critic.forward(&real, Mode::TRAIN)?.mean_all()?;
//! let fake_score = critic.forward(&fake, Mode::TRAIN)?.mean_all()?;
//! let loss = fake_score.sub(&real_score)?.add(&penalty.mul_scalar(10.0)?)?;
//! optimizer.step(&mut critic, loss.into_backward()?)?;
//! # Ok::<(), rstorch::Error>(())
//! ```
//!
//! A bias that only shifts the output does not influence the slope. A loss made
//! of the penalty alone therefore has no gradient for it, and an optimizer step
//! reports that parameter as missing.
//!
//! When nothing else was traced the result is a plain tensor, and the graph is
//! gone. [`hvp`] in a Newton or conjugate-gradient step, for `f(x) = Σ x⁴`:
//!
//! ```
//! use rstorch::func;
//! use rstorch::prelude::*;
//!
//! let x = Tensor::from_vec(vec![1.0f64, 2.0], [2], &Device::Cpu)?;
//! let v = Tensor::from_vec(vec![1.0f64, 10.0], [2], &Device::Cpu)?;
//! let product = func::hvp(|x| x.pow(4.0)?.sum_all(), &x, &v)?;
//! assert_eq!(product.to_vec::<f64>()?, vec![12.0, 480.0]); // 12x² · v
//! # Ok::<(), rstorch::Error>(())
//! ```
//!
//! # Zero derivatives
//!
//! An output that does not depend on the input has a derivative of zero, and
//! that is what is returned, untraced. The same goes for the second derivative
//! of a linear function. Note that detaching the input inside the closure is
//! one way to stop depending on it.
//!
//! # Errors
//!
//! Every function reports an [`Error::InvalidArg`] if the input or the output of
//! the closure is not a float tensor, mismatches of the vector `v` as
//! [`Error::ShapeMismatch`],
//! [`Error::DTypeMismatch`] or
//! [`Error::DeviceMismatch`], and passes on the
//! errors of the closure and of the backward pass.
//!
//! An operation defined with
//! [`Tensor::with_gradient`](crate::Tensor::with_gradient), a straight-through
//! estimator for example, has a first derivative only. [`grad`], [`vjp`] and
//! [`jacobian`] work with it, whether or not their result is traced. The other
//! functions, and differentiating a result, are an
//! [`Error::NotDifferentiable`] if they involve its second derivative.
//!
//! [`Tensor::prod`](crate::Tensor::prod) has a differentiable gradient on the
//! CPU only. On another device it is an [`Error::Unsupported`] wherever the
//! gradient has to be traced: in [`jvp`], [`hvp`] and [`hessian`] always, and
//! in [`grad`], [`vjp`] and [`jacobian`] when the closure uses trainable
//! parameters. Moving that operand to the CPU inside the closure avoids it.

use crate::autograd::{depends_beyond, fork, pull, require_like, settle};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::tensor::Tensor;
use std::sync::Arc;

/// The gradient of the single-element output of `f` at `x`, with `x`'s shape.
///
/// # Errors
///
/// [`Error::InvalidArg`] if `f` returns more or fewer than one element, and as
/// described in the [module docs](self).
///
/// ```
/// use rstorch::func;
/// use rstorch::prelude::*;
///
/// // d³/dx³ x⁵ = 60x²
/// let x = Tensor::from_vec(vec![2.0f64], [1], &Device::Cpu)?;
/// let third = func::grad(
///     |x| func::grad(|x| func::grad(|x| x.pow(5.0), x), x),
///     &x,
/// )?;
/// assert_eq!(third.to_vec::<f64>()?, vec![240.0]);
/// # Ok::<(), rstorch::Error>(())
/// ```
pub fn grad<F>(f: F, x: &Tensor) -> Result<Tensor>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    const OP: &str = "func::grad";
    let applied = Applied::scalar(OP, f, x)?;
    let gradient = applied.pull(&applied.y, None, applied.keep)?;
    Ok(applied.finish(gradient))
}

/// The value `f(x)` and the vector-Jacobian product `vᵀ·J`, where `J` is the
/// Jacobian of `f` at `x`.
///
/// `v` has the shape of the output and the product that of `x`. It costs one
/// backward pass, whatever the size of the output.
///
/// # Errors
///
/// As described in the [module docs](self).
///
/// ```
/// use rstorch::func;
/// use rstorch::prelude::*;
///
/// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &Device::Cpu)?;
/// let v = Tensor::from_vec(vec![1.0f32, 0.0, -1.0], [3], &Device::Cpu)?;
/// let (y, product) = func::vjp(|x| x.mul(x), &x, &v)?;
/// assert_eq!(y.to_vec::<f32>()?, vec![1.0, 4.0, 9.0]);
/// assert_eq!(product.to_vec::<f32>()?, vec![2.0, 0.0, -6.0]);
/// # Ok::<(), rstorch::Error>(())
/// ```
pub fn vjp<F>(f: F, x: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    const OP: &str = "func::vjp";
    let applied = Applied::new(OP, f, x)?;
    let y = &applied.y;
    require_like(OP, v, y.shape(), y.dtype(), y.device())?;
    let keep = applied.keep || v.node().is_some();
    let product = applied.pull(y, Some(v), keep)?;
    let y = applied.y.clone();
    drop(applied);
    Ok((settle(y), settle(product)))
}

/// The value `f(x)` and the Jacobian-vector product `J·v`, where `J` is the
/// Jacobian of `f` at `x`: the derivative of `f` in the direction `v`.
///
/// `v` has the shape of `x` and the product that of the output. The product is
/// computed by differentiating a [`vjp`] with respect to its vector, which it is
/// linear in, so it costs two backward passes and needs every op in `f` to be
/// differentiable twice, though the result is a first derivative.
///
/// # Errors
///
/// As described in the [module docs](self).
///
/// ```
/// use rstorch::func;
/// use rstorch::prelude::*;
///
/// let x = Tensor::from_vec(vec![1.0f32, 2.0], [2], &Device::Cpu)?;
/// let v = Tensor::from_vec(vec![1.0f32, 10.0], [2], &Device::Cpu)?;
/// // f(x) = [x₀², x₁², x₀² + x₁²]
/// let f = |x: &Tensor| {
///     let squares = x.mul(x)?;
///     Tensor::cat(&[&squares, &squares.sum_keepdim(0)?], 0)
/// };
/// let (_, product) = func::jvp(f, &x, &v)?;
/// assert_eq!(product.to_vec::<f32>()?, vec![2.0, 40.0, 42.0]);
/// # Ok::<(), rstorch::Error>(())
/// ```
pub fn jvp<F>(f: F, x: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    const OP: &str = "func::jvp";
    require_like(OP, v, x.shape(), x.dtype(), x.device())?;
    let applied = Applied::new(OP, f, x)?;
    let y = &applied.y;
    let keep = applied.keep || v.node().is_some();
    // vjp(u) = uᵀ·J is linear in u, so its derivative does not depend on where
    // it is taken, and pulling v back through it gives J·v. Zero would do, but
    // invites a custom rule to take a shortcut.
    let u = fork(&y.ones_like()?, &applied.running);
    let product = match pull(OP, y, &applied.input, Some(&u), true)? {
        Some(vjp) => pull(OP, &vjp, &u, Some(v), keep)?,
        None => None,
    };
    let product = match product {
        Some(product) => product,
        None => y
            .zeros_like()?
            .inheriting_all_checks(&[&applied.input, y, v])?,
    };
    let y = applied.y.clone();
    drop(applied);
    Ok((settle(y), settle(product)))
}

/// The Hessian-vector product `H·v`, where `H` is the matrix of second
/// derivatives at `x` of `f`, whose output has a single element.
///
/// `v` and the product have `x`'s shape. The Hessian is never formed: the cost
/// is two backward passes, whatever the size of `x`.
///
/// # Errors
///
/// [`Error::InvalidArg`] if `f` returns more or fewer than one element, and as
/// described in the [module docs](self), which also have an example.
pub fn hvp<F>(f: F, x: &Tensor, v: &Tensor) -> Result<Tensor>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    const OP: &str = "func::hvp";
    require_like(OP, v, x.shape(), x.dtype(), x.device())?;
    let applied = Applied::scalar(OP, f, x)?;
    let slope = applied.pull(&applied.y, None, true)?;
    let product = applied.pull(&slope, Some(v), applied.keep || v.node().is_some())?;
    Ok(applied.finish(product))
}

/// The full Jacobian of `f` at `x`, shaped as the output's dimensions followed
/// by `x`'s: `jacobian[i.., j..] = ∂f(x)[i..] / ∂x[j..]`.
///
/// It takes one backward pass per element of the *output*. For a product with
/// one vector use [`vjp`] or [`jvp`], which take one or two.
///
/// # Errors
///
/// As described in the [module docs](self).
///
/// ```
/// use rstorch::func;
/// use rstorch::prelude::*;
///
/// let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], &Device::Cpu)?;
/// let x = Tensor::ones([3, 1], DType::F32, &Device::Cpu)?;
/// let jacobian = func::jacobian(|x| a.matmul(x)?.squeeze(1), &x)?;
/// assert_eq!(jacobian.dims(), &[2, 3, 1]);
/// assert_eq!(jacobian.to_vec::<f32>()?, a.to_vec::<f32>()?);
/// # Ok::<(), rstorch::Error>(())
/// ```
pub fn jacobian<F>(f: F, x: &Tensor) -> Result<Tensor>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let applied = Applied::new("func::jacobian", f, x)?;
    let jacobian = applied.jacobian_of(&applied.y)?;
    Ok(applied.finish(jacobian))
}

/// The full Hessian at `x` of `f`, whose output has a single element, shaped as
/// `x`'s dimensions twice: `hessian[i.., j..] = ∂²f(x) / ∂x[i..] ∂x[j..]`.
///
/// It takes one backward pass per element of `x` on top of the gradient, and
/// `n²` memory for the result. For a product with one vector use [`hvp`].
///
/// # Errors
///
/// [`Error::InvalidArg`] if `f` returns more or fewer than one element, and as
/// described in the [module docs](self).
///
/// ```
/// use rstorch::func;
/// use rstorch::prelude::*;
///
/// // f(x) = x₀² · x₁
/// let x = Tensor::from_vec(vec![3.0f32, 5.0], [2], &Device::Cpu)?;
/// let f = |x: &Tensor| x.narrow(0, 0, 1)?.pow(2.0)?.mul(&x.narrow(0, 1, 1)?);
/// let hessian = func::hessian(f, &x)?;
/// assert_eq!(hessian.dims(), &[2, 2]);
/// assert_eq!(hessian.to_vec::<f32>()?, vec![10.0, 6.0, 6.0, 0.0]);
/// # Ok::<(), rstorch::Error>(())
/// ```
pub fn hessian<F>(f: F, x: &Tensor) -> Result<Tensor>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let applied = Applied::scalar("func::hessian", f, x)?;
    let slope = applied.pull(&applied.y, None, true)?;
    let hessian = applied.jacobian_of(&slope)?;
    Ok(applied.finish(hessian))
}

/// `f` applied to a fork of its argument.
struct Applied {
    op: &'static str,
    /// Held while the transform runs, which is how long `input` is of use.
    running: Arc<()>,
    /// What to differentiate with respect to.
    input: Tensor,
    y: Tensor,
    /// Whether `y` depends on anything traced besides `input`, so that results
    /// may have to stay differentiable.
    keep: bool,
}

impl Applied {
    fn new(
        op: &'static str,
        f: impl FnOnce(&Tensor) -> Result<Tensor>,
        x: &Tensor,
    ) -> Result<Applied> {
        let require_float = |what: &str, dtype: DType| {
            if dtype.is_float() {
                return Ok(());
            }
            Err(Error::InvalidArg {
                op,
                msg: format!("the {what} must be a float tensor, got {dtype}"),
            })
        };
        require_float("input", x.dtype())?;
        let running = Arc::new(());
        let input = fork(x, &running);
        let y = f(&input)?;
        require_float("output of the function", y.dtype())?;
        let keep = depends_beyond(&y, &input);
        Ok(Applied {
            op,
            running,
            input,
            y,
            keep,
        })
    }

    fn scalar(
        op: &'static str,
        f: impl FnOnce(&Tensor) -> Result<Tensor>,
        x: &Tensor,
    ) -> Result<Applied> {
        let applied = Applied::new(op, f, x)?;
        if applied.y.num_elements() != 1 {
            return Err(Error::InvalidArg {
                op,
                msg: format!(
                    "the function must return a single element, got shape {}",
                    applied.y.shape()
                ),
            });
        }
        Ok(applied)
    }

    /// End the transform and hand out its `result`, without a graph if that
    /// only led to `input`.
    fn finish(self, result: Tensor) -> Tensor {
        drop(self);
        settle(result)
    }

    /// The gradient of `sum(y · seed)` in the input, zero if there is none.
    fn pull(&self, y: &Tensor, seed: Option<&Tensor>, create_graph: bool) -> Result<Tensor> {
        match pull(self.op, y, &self.input, seed, create_graph)? {
            Some(gradient) => Ok(gradient),
            // As zero as it is, it is not valid if what it is a product of is not.
            None => {
                let operands: Vec<&Tensor> = [&self.input, y].into_iter().chain(seed).collect();
                self.input.zeros_like()?.inheriting_all_checks(&operands)
            }
        }
    }

    /// The Jacobian of `y`, computed from the input, one row per element.
    fn jacobian_of(&self, y: &Tensor) -> Result<Tensor> {
        let dims = [y.dims(), self.input.dims()].concat();
        let rows = y.num_elements();
        if rows == 0 || y.node().is_none() {
            let (dtype, device) = (self.input.dtype(), self.input.device());
            return Tensor::zeros(dims, dtype, &device)?.inheriting_all_checks(&[&self.input, y]);
        }
        let device = y.device();
        let positions = Tensor::index_range(rows, &device)?;
        let gradients = (0..rows)
            .map(|row| {
                let row = Tensor::index_vec(&[row], &device)?;
                let seed = positions.eq(&row)?.to_dtype(y.dtype())?.reshape(y.dims())?;
                self.pull(y, Some(&seed), self.keep)
            })
            .collect::<Result<Vec<Tensor>>>()?;
        Tensor::stack(&gradients.iter().collect::<Vec<_>>(), 0)?.reshape(dims)
    }
}
