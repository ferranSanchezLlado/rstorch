//! Train a small convolutional network on CIFAR-10 with the usual
//! augmentation (shifts and mirroring), built on background threads while the
//! model trains.
//!
//! The first run downloads the 170 MB archive into rstorch's dataset cache.
//! Without a network it trains on generated images instead. Release mode is
//! strongly recommended:
//!
//! ```text
//! cargo run --release --example cifar10 --features hub
//! ```
//!
//! `RSTORCH_CIFAR_EPOCHS` (default 3), `RSTORCH_CIFAR_BATCH` (default 128) and
//! `RSTORCH_CIFAR_WORKERS` (default 4) change the training budget, and
//! `RSTORCH_CIFAR_SYNTHETIC=1` skips the download.

use rstorch::data::hub::{Cifar10, Cifar10Dataset, Cifar10Split, DatasetHub};
use rstorch::data::transforms::{Normalize, RandomCrop, RandomHorizontalFlip, Transformed};
use rstorch::prelude::*;
use std::time::{Duration, Instant};

const LEARNING_RATE: f64 = 2e-3;
/// The training split's per-channel statistics, on the `[0, 1]` scale.
const MEAN: [f64; 3] = [0.4914, 0.4822, 0.4465];
const STD: [f64; 3] = [0.2470, 0.2435, 0.2616];

#[derive(Module)]
struct Cnn {
    conv1: Conv2d,
    conv2: Conv2d,
    pool: MaxPool2d,
    flatten: Flatten,
    classifier: Linear,
}

impl Cnn {
    fn new(device: &Device, rng: &mut Rng) -> Result<Cnn> {
        Ok(Cnn {
            conv1: Conv2d::new(3, 16, (3, 3), device, rng)?.with_padding((1, 1)),
            conv2: Conv2d::new(16, 32, (3, 3), device, rng)?.with_padding((1, 1)),
            pool: MaxPool2d::new((2, 2)),
            flatten: Flatten::new(),
            classifier: Linear::new(32 * 8 * 8, 10, device, rng)?,
        })
    }
}

impl Forward for Cnn {
    type Output = Tensor;

    fn forward(&mut self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let x = self.conv1.forward(x, mode)?.relu()?;
        let x = self.pool.forward(&x, mode)?;
        let x = self.conv2.forward(&x, mode)?.relu()?;
        let x = self.pool.forward(&x, mode)?;
        self.classifier
            .forward(&self.flatten.forward(&x, mode)?, mode)
    }
}

/// `count` noisy images whose brightness and hue give their class away.
fn synthetic(count: usize, rng: &mut Rng) -> Result<Cifar10> {
    let mut records = Vec::with_capacity(count * 3073);
    for index in 0..count {
        let label = index % 10;
        records.push(label as u8);
        for channel in 0..3 {
            let level = 40.0 + 20.0 * ((label * (channel + 1)) % 10) as f64;
            records.extend((0..1024).map(|_| rng.normal(level, 25.0).clamp(0.0, 255.0) as u8));
        }
    }
    Cifar10::from_records(&records)
}

/// The train and test splits, real ones if at all possible.
fn splits() -> Result<(Cifar10, Cifar10)> {
    if env_usize("RSTORCH_CIFAR_SYNTHETIC", 0) == 0 {
        println!("loading CIFAR-10 (downloading 170 MB on the first run)...");
        let hub = DatasetHub::default_cache();
        match Cifar10::load(&hub, Cifar10Split::Train) {
            Ok(train) => return Ok((train, Cifar10::load(&hub, Cifar10Split::Test)?)),
            Err(error) => println!("CIFAR-10 is not available: {error}"),
        }
    }
    println!("training on generated images");
    let mut rng = Rng::seed(0);
    Ok((synthetic(2000, &mut rng)?, synthetic(500, &mut rng)?))
}

fn main() -> Result<()> {
    let epochs = env_usize("RSTORCH_CIFAR_EPOCHS", 3).max(1);
    let batch_size = env_usize("RSTORCH_CIFAR_BATCH", 128).max(1);
    let workers = env_usize("RSTORCH_CIFAR_WORKERS", 4).max(1);
    let device = Device::best_available();
    let (train, test) = splits()?;

    // The images stay on the CPU until a batch is complete: augmenting them one
    // by one is many small operations, which a GPU is slow at.
    let train = Transformed::new(Cifar10Dataset::new(train, &Device::Cpu), 42)
        .with(RandomCrop::new((32, 32)).with_padding((4, 4)))
        .with(RandomHorizontalFlip::new(0.5)?)
        .with(Normalize::new(MEAN, STD)?);
    let test = Transformed::new(Cifar10Dataset::new(test, &Device::Cpu), 0)
        .with(Normalize::new(MEAN, STD)?);
    let train = DataLoader::new(train, batch_size)
        .shuffle(7)
        .prefetch(workers, 2 * workers);
    let test = DataLoader::new(test, batch_size).prefetch(workers, 2 * workers);

    let mut model = Cnn::new(&device, &mut Rng::seed(42))?;
    let mut optimizer = Adam::new(LEARNING_RATE);
    println!("training on {device} with {workers} data workers");
    for epoch in 0..epochs {
        let started = Instant::now();
        let mut waiting = Duration::ZERO;
        let mut total_loss = 0.0;
        let mut batches = train.batches_for_epoch(epoch as u64);
        let steps = batches.len();
        loop {
            let asked = Instant::now();
            let Some(batch) = batches.next() else { break };
            waiting += asked.elapsed();
            let (images, labels) = batch?;
            let loss = model
                .forward(&images.to_device(&device)?, Mode::TRAIN)?
                .cross_entropy(&labels.to_device(&device)?)?;
            total_loss += loss.item()?;
            optimizer.step(&mut model, loss.backward()?)?;
        }
        let elapsed = started.elapsed();

        let (mut correct, mut seen) = (0, 0);
        for batch in test.batches() {
            let (images, labels) = batch?;
            let predictions = model
                .forward(&images.to_device(&device)?, Mode::EVAL)?
                .argmax(-1)?
                .to_vec::<i64>()?;
            let labels = labels.to_vec::<i64>()?;
            correct += predictions
                .iter()
                .zip(&labels)
                .filter(|(p, l)| p == l)
                .count();
            seen += labels.len();
        }
        println!(
            "epoch {:>2}/{epochs}  train loss {:.4}  test accuracy {:.2}%  {:.1}s, of which {:.1}s waiting for data",
            epoch + 1,
            total_loss / steps as f64,
            100.0 * correct as f64 / seen as f64,
            elapsed.as_secs_f64(),
            waiting.as_secs_f64(),
        );
    }
    Ok(())
}

fn env_usize(key: &str, default: usize) -> usize {
    match std::env::var(key) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{key} must be a non-negative integer, got {value:?}")),
        Err(_) => default,
    }
}
