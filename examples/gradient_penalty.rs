//! A critic trained with a gradient penalty, the loss of WGAN-GP: a term of the
//! loss is itself a derivative, so its gradient needs second-order terms.
//!
//! The critic scores points of a "real" and a "fake" distribution as far apart
//! as it can, while the penalty holds the slope of the score at 1. Without the
//! penalty the scores drift apart without bound; with it, their difference
//! settles near the distance between the two distributions.
//!
//! Run with `cargo run --example gradient_penalty`.

use rstorch::func;
use rstorch::prelude::*;

const BATCH: usize = 64;
const STEPS: usize = 300;
const PENALTY_WEIGHT: f64 = 10.0;

#[derive(Module)]
struct Critic {
    fc1: Linear,
    fc2: Linear,
}

impl Forward for Critic {
    type Output = Tensor;

    fn forward(&mut self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let hidden = self.fc1.forward(x, mode)?.silu()?;
        self.fc2.forward(&hidden, mode)
    }
}

/// `mean((‖∂critic/∂x‖ − 1)²)` over the points `x`.
///
/// `func::grad` differentiates the summed score, which is each point's own
/// score as far as that point is concerned. The slope it returns is traced
/// through the critic's parameters, because the closure used them.
fn gradient_penalty(critic: &mut Critic, x: &Tensor) -> Result<Tensor> {
    let slope = func::grad(|x| critic.forward(x, Mode::TRAIN)?.sum_all(), x)?;
    slope.norm(1, 2.0)?.sub_scalar(1.0)?.pow(2.0)?.mean_all()
}

fn main() -> Result<()> {
    let device = Device::Cpu;
    let mut rng = Rng::seed(0);
    let mut critic = Critic {
        fc1: Linear::new(2, 32, &device, &mut rng)?,
        fc2: Linear::new(32, 1, &device, &mut rng)?,
    };
    let mut optimizer = Adam::new(5e-3);
    let mut cloud = |center: f64| {
        Tensor::randn([BATCH, 2], DType::F32, &device, &mut rng)?
            .mul_scalar(0.2)?
            .add_scalar(center)
    };

    for step in 0..=STEPS {
        // The centers are 2·√2 ≈ 2.83 apart.
        let (real, fake) = (cloud(1.0)?, cloud(-1.0)?);
        let t = (step % 10) as f64 / 9.0;
        let between = real.mul_scalar(t)?.add(&fake.mul_scalar(1.0 - t)?)?;

        let real_score = critic.forward(&real, Mode::TRAIN)?.mean_all()?;
        let fake_score = critic.forward(&fake, Mode::TRAIN)?.mean_all()?;
        let distance = real_score.sub(&fake_score)?;
        let penalty = gradient_penalty(&mut critic, &between)?;
        if step % 60 == 0 {
            println!(
                "step {step:>3}: score difference {:.3}, penalty {:.4}",
                distance.item()?,
                penalty.item()?
            );
        }
        let loss = penalty.mul_scalar(PENALTY_WEIGHT)?.sub(&distance)?;
        optimizer.step(&mut critic, loss.into_backward()?)?;
    }
    Ok(())
}
