//! Write your own optimizer, from public items only.
//!
//! This is RMSprop for any [`Module`], built on
//!
//! - [`ModuleExt::for_each_param`] and [`ModuleExt::for_each_param_mut`], which
//!   reach every parameter together with its dotted path,
//! - [`Grads::wrt`], which reads one parameter's gradient,
//! - [`Param::is_frozen`] and [`Param::set`].
//!
//! Its state is saved in the same checkpoint file as the model, and a resumed
//! run continues exactly where the first one stopped.
//!
//! What `Sgd` and `Adam` do beyond this: they use the gradient of an `F16` or
//! `BF16` parameter before it is rounded to that dtype, which `Grads::wrt`
//! does, never hold two copies of the model, and take hyperparameters per group
//! of paths. The path is right there in `step`, so groups are one `if` away.
//!
//! Run it with `cargo run --example custom_optimizer`.

use std::collections::BTreeMap;

use rstorch::persist::{Envelope, HostTensor, Limits};
use rstorch::prelude::*;

/// The prefix that keeps the optimizer's tensors apart from the model's.
const PREFIX: &str = "rmsprop.";

/// The dtype to compute an update of a `dtype` parameter in. In 16 bits a small
/// `g²` and the `ε` that guards the division both round to zero.
fn wide(dtype: DType) -> DType {
    match dtype {
        DType::F16 | DType::BF16 => DType::F32,
        other => other,
    }
}

/// `v ← α·v + (1−α)·g²`, `w ← w − lr·g/(√v + ε)`.
struct Rmsprop {
    lr: f64,
    alpha: f64,
    eps: f64,
    /// The running average of the squared gradient, by parameter path.
    squares: BTreeMap<String, Tensor>,
}

impl Rmsprop {
    fn new(lr: f64) -> Rmsprop {
        Rmsprop {
            lr,
            alpha: 0.9,
            eps: 1e-8,
            squares: BTreeMap::new(),
        }
    }

    /// One update. Everything that can fail is computed before the first
    /// parameter changes, so a rejected step leaves the model as it was.
    fn step(&mut self, model: &mut dyn Module, grads: Grads) -> Result<()> {
        let mut updates = BTreeMap::new();
        model.for_each_param(&mut |path, param| {
            if param.is_frozen() {
                return Ok(());
            }
            // Skipping a parameter without a gradient would hide a layer that
            // never trains, so name it instead.
            let grad = grads.wrt(param).map_err(|error| match error {
                Error::NotTraced { .. } => Error::missing_grad("Rmsprop::step", path),
                error => error,
            })?;
            let dtype = param.value().dtype();
            let value = param.value().to_dtype(wide(dtype))?;
            let grad = grad.to_dtype(wide(dtype))?;
            let fresh = grad.mul(&grad)?.mul_scalar(1.0 - self.alpha)?;
            let square = match self.squares.get(path) {
                Some(square) => square.mul_scalar(self.alpha)?.add(&fresh)?,
                None => fresh,
            };
            let step = grad
                .div(&square.sqrt()?.add_scalar(self.eps)?)?
                .mul_scalar(self.lr)?;
            // Narrowed once, at the very end.
            let next = value.sub(&step)?.to_dtype(dtype)?;
            updates.insert(path.to_owned(), (next, square));
            Ok(())
        })?;
        model.for_each_param_mut(&mut |path, param| {
            if let Some((value, square)) = updates.remove(path) {
                param.set(value)?;
                self.squares.insert(path.to_owned(), square);
            }
            Ok(())
        })
    }
}

fn save(model: &dyn Module, optimizer: &Rmsprop) -> Result<Envelope> {
    let mut envelope = Envelope::new();
    for (path, value) in model.state_dict()?.iter() {
        envelope.insert_tensor(path, HostTensor::from_tensor(value)?);
    }
    for (path, square) in &optimizer.squares {
        envelope.insert_tensor(format!("{PREFIX}{path}"), HostTensor::from_tensor(square)?);
    }
    Ok(envelope)
}

fn load(
    envelope: &Envelope,
    model: &mut dyn Module,
    optimizer: &mut Rmsprop,
    device: &Device,
) -> Result<()> {
    let mut state = StateDict::new();
    let mut squares = BTreeMap::new();
    for (path, tensor) in envelope.tensors() {
        let tensor = tensor.to_tensor(device)?;
        match path.strip_prefix(PREFIX) {
            Some(path) => {
                squares.insert(path.to_owned(), tensor);
            }
            None => {
                state.insert(path, tensor)?;
            }
        }
    }
    model.load_state_dict(&state)?;
    optimizer.squares = squares;
    Ok(())
}

fn train(
    model: &mut Linear,
    optimizer: &mut Rmsprop,
    (x, y): (&Tensor, &Tensor),
    steps: usize,
) -> Result<f64> {
    let mut last = f64::INFINITY;
    for _ in 0..steps {
        let loss = model.forward(x, Mode::TRAIN)?.mse_loss(y)?;
        last = loss.item()?;
        optimizer.step(model, loss.into_backward()?)?;
    }
    Ok(last)
}

fn main() -> Result<()> {
    let device = Device::Cpu;
    let mut rng = Rng::seed(0);

    // y = 3x - 1, so the fitted weight and bias can be checked by eye.
    let xs: Vec<f32> = (0..64).map(|i| i as f32 / 16.0 - 2.0).collect();
    let ys: Vec<f32> = xs.iter().map(|x| 3.0 * x - 1.0).collect();
    let x = Tensor::from_vec(xs, [64, 1], &device)?;
    let y = Tensor::from_vec(ys, [64, 1], &device)?;

    let mut model = Linear::new(1, 1, &device, &mut rng)?;
    let mut optimizer = Rmsprop::new(0.02);
    let first = train(&mut model, &mut optimizer, (&x, &y), 1)?;
    let last = train(&mut model, &mut optimizer, (&x, &y), 300)?;
    println!("loss {first:.4} -> {last:.6}");
    model.for_each_param(&mut |path, param| {
        println!("  {path} = {:?}", param.value().to_vec::<f32>()?);
        Ok(())
    })?;
    assert!(last < first * 0.01, "RMSprop did not converge");

    let path = std::env::temp_dir().join(format!(
        "rstorch-custom-optimizer-{}.rstorch",
        std::process::id()
    ));
    save(&model, &optimizer)?.save(&path, &Limits::default())?;
    let envelope = Envelope::load(&path, &Limits::default());
    std::fs::remove_file(&path).ok();

    let mut resumed = Linear::new(1, 1, &device, &mut rng)?;
    let mut resumed_optimizer = Rmsprop::new(0.02);
    load(&envelope?, &mut resumed, &mut resumed_optimizer, &device)?;
    let expected = train(&mut model, &mut optimizer, (&x, &y), 10)?;
    let got = train(&mut resumed, &mut resumed_optimizer, (&x, &y), 10)?;
    assert_eq!(expected, got, "the resumed run diverged");
    println!("a run resumed from the checkpoint continues identically");

    // The step respects freezing like the built-in optimizers do.
    model.freeze(&mut |path| path == "bias");
    let bias = model.bias().unwrap().value().to_vec::<f32>()?;
    train(&mut model, &mut optimizer, (&x, &y), 10)?;
    assert_eq!(model.bias().unwrap().value().to_vec::<f32>()?, bias);

    // Small gradients train a half-precision model too. The first step moves
    // every weight by lr/√(1−α), whatever the size of its gradient.
    let mut half = Linear::new(2, 2, &device, &mut rng)?;
    half.to_dtype(DType::F16)?;
    let before = half.weight().value().to_dtype(DType::F32)?;
    let x = Tensor::full([1, 2], 1e-4, DType::F16, &device)?;
    let loss = half.forward(&x, Mode::TRAIN)?.sum_all()?;
    Rmsprop::new(0.02).step(&mut half, loss.into_backward()?)?;
    let after = half.weight().value().to_dtype(DType::F32)?;
    for moved in before.sub(&after)?.to_vec::<f32>()? {
        assert!((moved - 0.0632).abs() < 1e-3, "moved by {moved}");
    }
    println!("an F16 model takes a finite step for gradients of 1e-4");
    Ok(())
}
