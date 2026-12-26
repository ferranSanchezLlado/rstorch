//! Stop a training run anywhere and continue it as if nothing had happened.
//!
//! The model has dropout, the data is shuffled and augmented on background
//! threads, and the run is killed in the middle of an epoch. Started again, it
//! prints the losses the uninterrupted run did, digit for digit, because
//! [`TrainState`] saves the random streams along with the weights and the
//! optimizer, and [`PrefetchLoader::batches_from`] continues inside an epoch.
//!
//! Run it with `cargo run --example resume`.
//!
//! [`PrefetchLoader::batches_from`]: rstorch::data::PrefetchLoader::batches_from

use std::path::Path;

use rstorch::data::transforms::Transformed;
use rstorch::persist::{Limits, TrainState};
use rstorch::prelude::*;

const EPOCHS: u64 = 4;
const SAVE_EVERY: usize = 5;

#[derive(Module)]
struct Classifier {
    first: Linear,
    dropout: Dropout,
    second: Linear,
}

impl Classifier {
    fn new(device: &Device, rng: &mut Rng) -> Result<Classifier> {
        Ok(Classifier {
            first: Linear::new(2, 32, device, rng)?,
            dropout: Dropout::new(0.2, rng)?,
            second: Linear::new(32, 2, device, rng)?,
        })
    }

    fn forward(&mut self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let hidden = self.first.forward(x, mode)?.relu()?;
        self.second
            .forward(&self.dropout.forward(&hidden, mode)?, mode)
    }
}

/// Points in a square; the class says whether they lie in a disc inside it.
fn dataset() -> Result<TensorDataset> {
    let mut rng = Rng::seed(1);
    let points: Vec<f32> = (0..2 * 256)
        .map(|_| rng.uniform(-1.0, 1.0) as f32)
        .collect();
    let labels = points
        .chunks(2)
        .map(|p| i64::from(p[0] * p[0] + p[1] * p[1] < 0.6))
        .collect::<Vec<_>>();
    TensorDataset::new(
        Tensor::from_vec(points, [256, 2], &Device::Cpu)?,
        Tensor::from_vec(labels, [256], &Device::Cpu)?,
    )
}

/// Train to the end, or until `crash_after` steps, and return the loss of every
/// step. If there is a checkpoint, continue from it.
fn train(checkpoint: &Path, crash_after: Option<usize>) -> Result<Vec<f64>> {
    let mut rng = Rng::seed(0);
    let mut model = Classifier::new(&Device::Cpu, &mut rng)?;
    let mut optimizer = Adam::new(1e-2);
    // The seeds are constants, so a restarted program builds the same loader.
    let data = Transformed::new(dataset()?, 2)
        .with(|x: &Tensor, rng: &mut Rng| x.add_scalar(rng.normal(0.0, 0.02)));
    let loader = DataLoader::new(data, 32).shuffle(3).prefetch(2, 4);

    let (mut epoch, mut batch) = (0, 0);
    if checkpoint.exists() {
        let state = TrainState::load(checkpoint, &Limits::default())?;
        state.restore(&mut model, &mut optimizer)?;
        epoch = state.counter("epoch")?;
        batch = state.counter("batch")? as usize;
        println!("resumed at epoch {epoch}, batch {batch}");
    }

    let mut losses = Vec::new();
    while epoch < EPOCHS {
        for item in loader.batches_from(epoch, batch) {
            let (x, y) = item?;
            let loss = model.forward(&x, Mode::TRAIN)?.cross_entropy(&y)?;
            losses.push(loss.item()?);
            optimizer.step(&mut model, loss.into_backward()?)?;
            batch += 1;
            if batch % SAVE_EVERY == 0 {
                TrainState::new(&model, &optimizer)?
                    .with_counter("epoch", epoch)?
                    .with_counter("batch", batch as u64)?
                    .save(checkpoint, &Limits::default())?;
            }
            if crash_after == Some(losses.len()) {
                return Ok(losses);
            }
        }
        (epoch, batch) = (epoch + 1, 0);
    }
    Ok(losses)
}

fn main() -> Result<()> {
    let checkpoint =
        std::env::temp_dir().join(format!("rstorch-resume-{}.rstorch", std::process::id()));

    let expected = train(&checkpoint, None)?;
    std::fs::remove_file(&checkpoint)?;
    println!(
        "uninterrupted: {} steps, loss {:.4} -> {:.4}",
        expected.len(),
        expected[0],
        expected[expected.len() - 1]
    );

    // Step 15 is the seventh of the second epoch. The last checkpoint is two
    // steps older, so those two are repeated.
    let before = train(&checkpoint, Some(15))?;
    println!("stopped after {} steps", before.len());
    let after = train(&checkpoint, None)?;
    std::fs::remove_file(&checkpoint)?;

    assert_eq!(before, expected[..15]);
    assert_eq!(after, expected[13..], "the resumed run diverged");
    println!("the resumed run computed the same {} losses", after.len());
    Ok(())
}
