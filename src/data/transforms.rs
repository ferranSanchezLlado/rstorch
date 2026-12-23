//! Per-item transforms, including random ones, over any `(input, target)`
//! dataset.
//!
//! [`Transformed`] wraps a dataset and runs each input through a list of
//! [`Transform`]s as its batch is built:
//!
//! ```
//! use rstorch::data::transforms::{Normalize, RandomCrop, RandomHorizontalFlip, Transformed};
//! use rstorch::data::{DataLoader, TensorDataset};
//! # use rstorch::{DType, Device, Result, Tensor};
//! # fn main() -> Result<()> {
//! # let images = Tensor::zeros([8, 3, 32, 32], DType::F32, &Device::Cpu)?;
//! # let labels = Tensor::zeros([8], DType::I64, &Device::Cpu)?;
//! let images = TensorDataset::new(images, labels)?;
//! let augmented = Transformed::new(images, 42)
//!     .with(RandomCrop::new((32, 32)).with_padding((4, 4)))
//!     .with(RandomHorizontalFlip::new(0.5)?)
//!     .with(Normalize::new([0.49, 0.48, 0.45], [0.25, 0.24, 0.26])?);
//!
//! let loader = DataLoader::new(augmented, 4).shuffle(0).prefetch(2, 4);
//! for batch in loader.batches_for_epoch(3) {
//!     assert_eq!(batch?.0.dims(), &[4, 3, 32, 32]);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Reproducibility
//!
//! Every item gets a fresh generator derived from the seed, the epoch and the
//! item's position in the dataset. What happens to an item therefore does not
//! depend on the batch it falls in, on the order batches are built, or on how
//! many [prefetch](crate::data::DataLoader::prefetch) workers build them, and
//! it changes from one epoch to the next.

use crate::data::dataset::Dataset;
use crate::data::sampler::epoch_seed;
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::tensor::Tensor;

/// One step applied to a single input, without its batch axis.
///
/// Take all randomness from `rng`, which is what makes the result
/// reproducible. A closure is a `Transform` too:
///
/// ```
/// # use rstorch::data::transforms::Transformed;
/// # use rstorch::data::{Dataset, TensorDataset};
/// # use rstorch::{DType, Device, Result, Rng, Tensor};
/// # fn main() -> Result<()> {
/// # let x = Tensor::zeros([2, 3], DType::F32, &Device::Cpu)?;
/// # let y = Tensor::zeros([2], DType::I64, &Device::Cpu)?;
/// let jittered = Transformed::new(TensorDataset::new(x, y)?, 0)
///     .with(|x: &Tensor, rng: &mut Rng| x.add_scalar(rng.normal(0.0, 0.1)));
/// assert_ne!(jittered.batch(&[0])?.0.to_vec::<f32>()?, [0.0; 3]);
/// # Ok(())
/// # }
/// ```
pub trait Transform: Send + Sync {
    /// The transformed `item`.
    ///
    /// # Errors
    ///
    /// Implementation-defined. An error fails the whole batch.
    fn apply(&self, item: &Tensor, rng: &mut Rng) -> Result<Tensor>;
}

impl<F> Transform for F
where
    F: Fn(&Tensor, &mut Rng) -> Result<Tensor> + Send + Sync,
{
    fn apply(&self, item: &Tensor, rng: &mut Rng) -> Result<Tensor> {
        self(item, rng)
    }
}

/// A dataset whose inputs pass through [`Transform`]s; targets are unchanged.
///
/// See the [module documentation](self) for an example and for what makes the
/// random transforms reproducible.
///
/// The epoch reaches the transforms through [`Dataset::batch_for_epoch`],
/// which [`DataLoader`](crate::data::DataLoader) calls. A direct
/// [`batch`](Dataset::batch) is epoch 0.
pub struct Transformed<D> {
    dataset: D,
    seed: u64,
    transforms: Vec<Box<dyn Transform>>,
}

impl<D> Transformed<D> {
    /// Wraps `dataset` with no transforms yet; `seed` drives the random ones.
    pub fn new(dataset: D, seed: u64) -> Transformed<D> {
        Transformed {
            dataset,
            seed,
            transforms: Vec::new(),
        }
    }

    /// Appends `transform`, which sees the output of the ones before it.
    #[must_use]
    pub fn with(mut self, transform: impl Transform + 'static) -> Transformed<D> {
        self.transforms.push(Box::new(transform));
        self
    }

    /// The untransformed dataset.
    pub fn dataset(&self) -> &D {
        &self.dataset
    }
}

impl<D: std::fmt::Debug> std::fmt::Debug for Transformed<D> {
    /// The transforms may be closures, so they are reported by count only.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Transformed")
            .field("dataset", &self.dataset)
            .field("seed", &self.seed)
            .field("transforms", &self.transforms.len())
            .finish()
    }
}

impl<D: Dataset<Batch = (Tensor, Tensor)>> Dataset for Transformed<D> {
    type Batch = (Tensor, Tensor);

    fn len(&self) -> usize {
        self.dataset.len()
    }

    fn batch(&self, indices: &[usize]) -> Result<(Tensor, Tensor)> {
        self.batch_for_epoch(0, indices)
    }

    /// The wrapped dataset's batch with every input transformed.
    ///
    /// # Errors
    ///
    /// Anything the wrapped dataset, a transform, or [`Tensor::stack`]
    /// reports; the last one fails if the transforms leave the inputs of one
    /// batch with different shapes.
    fn batch_for_epoch(&self, epoch: u64, indices: &[usize]) -> Result<(Tensor, Tensor)> {
        let (inputs, targets) = self.dataset.batch_for_epoch(epoch, indices)?;
        if self.transforms.is_empty() {
            return Ok((inputs, targets));
        }
        // Hashed once before the position is mixed in, so that items of
        // neighbouring epochs or seeds do not share a generator.
        let epoch_state = Rng::seed(epoch_seed(self.seed, epoch)).state();
        let items = indices
            .iter()
            .enumerate()
            .map(|(row, &index)| {
                let mut rng = Rng::seed(epoch_state ^ index as u64);
                let item = inputs.narrow(0, row, 1)?.reshape(&inputs.dims()[1..])?;
                self.transforms
                    .iter()
                    .try_fold(item, |item, transform| transform.apply(&item, &mut rng))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((
            Tensor::stack(&items.iter().collect::<Vec<_>>(), 0)?,
            targets,
        ))
    }
}

/// Cuts a window of fixed size at a random place out of the last two axes
/// (`[.., height, width]`).
///
/// With [padding](RandomCrop::with_padding), the image is first surrounded by
/// zeros. A 32×32 crop of a 32×32 image padded by 4 is the usual CIFAR
/// augmentation: it shifts the image by up to 4 pixels each way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RandomCrop {
    size: (usize, usize),
    padding: (usize, usize),
}

impl RandomCrop {
    /// A crop of `size` = `(height, width)` with no padding.
    pub fn new(size: (usize, usize)) -> RandomCrop {
        RandomCrop {
            size,
            padding: (0, 0),
        }
    }

    /// Surround the image with zeros first: `padding` = `(rows, columns)`, that
    /// many on each side.
    #[must_use]
    pub fn with_padding(mut self, padding: (usize, usize)) -> RandomCrop {
        self.padding = padding;
        self
    }
}

impl Transform for RandomCrop {
    /// # Errors
    ///
    /// [`Error::InvalidArg`] (`op: "RandomCrop"`) if the padded image is
    /// smaller than the crop, and [`Error::RankMismatch`] below rank 2.
    fn apply(&self, item: &Tensor, rng: &mut Rng) -> Result<Tensor> {
        const OP: &str = "RandomCrop";
        if item.rank() < 2 {
            return Err(Error::RankMismatch {
                op: OP,
                expected: 2,
                got: item.rank(),
            });
        }
        let mut out = item.clone();
        for (axis, size, padding) in [
            (item.rank() - 2, self.size.0, self.padding.0),
            (item.rank() - 1, self.size.1, self.padding.1),
        ] {
            let padded = item.dims()[axis] + 2 * padding;
            let Some(slack) = padded.checked_sub(size) else {
                return Err(Error::InvalidArg {
                    op: OP,
                    msg: format!("cannot cut {size} out of axis {axis} of padded size {padded}"),
                });
            };
            let start = rng.uniform(0.0, (slack + 1) as f64) as usize;
            out = window(&out, axis, start.min(slack), size, padding)?;
        }
        Ok(out)
    }
}

/// `size` elements of `axis` from `start` on, counted as if the axis had
/// `padding` zeros on either side. Only the zeros inside the window are made.
fn window(x: &Tensor, axis: usize, start: usize, size: usize, padding: usize) -> Result<Tensor> {
    let content = padding..padding + x.dims()[axis];
    let from = start.clamp(content.start, content.end);
    let to = (start + size).clamp(content.start, content.end);
    let kept = x.narrow(axis as isize, from - padding, to - from)?;
    let before = padding.saturating_sub(start).min(size);
    let after = size - before - (to - from);
    if before + after == 0 {
        return Ok(kept);
    }
    let zeros = |len| {
        let mut dims = x.dims().to_vec();
        dims[axis] = len;
        Tensor::zeros(dims, x.dtype(), &x.device())
    };
    Tensor::cat(&[&zeros(before)?, &kept, &zeros(after)?], axis as isize)
}

/// Mirrors the last axis (width) with a given probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomHorizontalFlip {
    probability: f64,
}

impl RandomHorizontalFlip {
    /// Flips each item with `probability`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] (`op: "RandomHorizontalFlip::new"`) unless
    /// `probability` is in `[0, 1]`.
    pub fn new(probability: f64) -> Result<RandomHorizontalFlip> {
        if !(0.0..=1.0).contains(&probability) {
            return Err(Error::InvalidArg {
                op: "RandomHorizontalFlip::new",
                msg: format!("probability must be in [0, 1], got {probability}"),
            });
        }
        Ok(RandomHorizontalFlip { probability })
    }
}

impl Transform for RandomHorizontalFlip {
    fn apply(&self, item: &Tensor, rng: &mut Rng) -> Result<Tensor> {
        if rng.uniform(0.0, 1.0) < self.probability {
            item.flip(-1)
        } else {
            Ok(item.clone())
        }
    }
}

/// Subtracts a mean from each channel and divides it by a standard deviation.
/// The channels are the first axis of an item (`[channels, ..]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Normalize {
    /// `(mean, std)` per channel.
    channels: Vec<(f64, f64)>,
}

impl Normalize {
    /// One mean and one standard deviation per channel.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] (`op: "Normalize::new"`) if the two lists are
    /// empty or differ in length, or if a value is not finite or a standard
    /// deviation not positive.
    pub fn new(mean: impl AsRef<[f64]>, std: impl AsRef<[f64]>) -> Result<Normalize> {
        let (mean, std) = (mean.as_ref(), std.as_ref());
        let valid = !mean.is_empty()
            && mean.len() == std.len()
            && mean.iter().all(|m| m.is_finite())
            && std.iter().all(|s| s.is_finite() && *s > 0.0);
        if !valid {
            return Err(Error::InvalidArg {
                op: "Normalize::new",
                msg: format!(
                    "need a finite mean and a positive std for each channel, got {mean:?} and {std:?}"
                ),
            });
        }
        Ok(Normalize {
            channels: mean.iter().copied().zip(std.iter().copied()).collect(),
        })
    }
}

impl Transform for Normalize {
    /// # Errors
    ///
    /// [`Error::InvalidArg`] (`op: "Normalize"`) if the item does not have one
    /// channel per configured mean.
    fn apply(&self, item: &Tensor, _rng: &mut Rng) -> Result<Tensor> {
        if item.dims().first() != Some(&self.channels.len()) {
            return Err(Error::InvalidArg {
                op: "Normalize",
                msg: format!(
                    "configured for {} channels, but the item is {}",
                    self.channels.len(),
                    item.shape()
                ),
            });
        }
        let channels = self
            .channels
            .iter()
            .enumerate()
            .map(|(channel, &(mean, std))| {
                item.narrow(0, channel, 1)?
                    .sub_scalar(mean)?
                    .div_scalar(std)
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&channels.iter().collect::<Vec<_>>(), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{DataLoader, TensorDataset, WeightedSampler};
    use crate::device::Device;
    use crate::dtype::DType;

    const CPU: Device = Device::Cpu;

    /// `n` one-channel 3x4 images of nonzero, distinct pixels, labelled by
    /// position.
    fn images(n: usize) -> TensorDataset {
        let pixels = (1..=n * 12).map(|v| v as f32).collect();
        TensorDataset::new(
            Tensor::from_vec(pixels, [n, 1, 3, 4], &CPU).unwrap(),
            Tensor::from_vec((0..n as i64).collect(), [n], &CPU).unwrap(),
        )
        .unwrap()
    }

    fn augmented(seed: u64) -> Transformed<TensorDataset> {
        Transformed::new(images(24), seed)
            .with(RandomCrop::new((3, 4)).with_padding((2, 1)))
            .with(RandomHorizontalFlip::new(0.5).unwrap())
    }

    /// Each item's augmented pixels by position, whatever order they came in.
    fn by_item(batches: impl Iterator<Item = Result<(Tensor, Tensor)>>) -> Vec<(i64, Vec<f32>)> {
        let mut items = Vec::new();
        for batch in batches {
            let (x, y) = batch.unwrap();
            let pixels = x.to_vec::<f32>().unwrap();
            let labels = y.to_vec::<i64>().unwrap();
            items.extend(
                labels
                    .into_iter()
                    .zip(pixels.chunks(12).map(<[f32]>::to_vec)),
            );
        }
        items.sort_by_key(|(label, _)| *label);
        items
    }

    #[test]
    fn augmentation_depends_on_seed_epoch_and_item_alone() {
        let serial = DataLoader::new(augmented(1), 5).shuffle(0);
        let first = by_item(serial.batches_for_epoch(0));
        assert_eq!(first.len(), 24);

        // Another batch size, another order, and other threads.
        let other = DataLoader::new(augmented(1), 7).shuffle(9).prefetch(4, 6);
        assert_eq!(by_item(other.batches_for_epoch(0)), first);
        // Another epoch, and another seed.
        assert_ne!(by_item(other.batches_for_epoch(1)), first);
        assert_ne!(by_item(DataLoader::new(augmented(2), 5).batches()), first);
        // Items of one epoch are not all treated alike.
        let shifted = first.iter().filter(|(label, pixels)| {
            pixels[..]
                != augmented(1).dataset().inputs().to_vec::<f32>().unwrap()[*label as usize * 12..]
                    [..12]
        });
        assert!((12..24).contains(&shifted.count()));
    }

    #[test]
    fn a_repeated_item_is_transformed_from_its_own_row() {
        let sampler = WeightedSampler::new([0.0, 1.0, 1.0], 6, 0).unwrap();
        let loader = DataLoader::new(augmented(3), 6).with_sampler(sampler);
        let items = by_item(loader.batches());
        for (label, pixels) in items {
            let (alone, _) = augmented(3).batch(&[label as usize]).unwrap();
            assert_eq!(alone.to_vec::<f32>().unwrap(), pixels);
        }
    }

    /// Every window of the padded image, against padding it for real.
    #[test]
    fn a_window_equals_a_slice_of_the_padded_axis() {
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &CPU).unwrap();
        let padded = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0];
        for size in 1..=padded.len() {
            for start in 0..=padded.len() - size {
                let cut = window(&x, 0, start, size, 4).unwrap();
                assert_eq!(
                    cut.to_vec::<f32>().unwrap(),
                    padded[start..start + size],
                    "{size} from {start}"
                );
            }
        }
    }

    #[test]
    fn a_crop_reaches_every_offset_and_rejects_a_window_that_cannot_fit() {
        let image = images(1).inputs().reshape([1, 3, 4]).unwrap();
        let mut rng = Rng::seed(0);
        let mut corners = std::collections::BTreeSet::new();
        for _ in 0..200 {
            let crop = RandomCrop::new((2, 2)).apply(&image, &mut rng).unwrap();
            assert_eq!(crop.dims(), &[1, 2, 2]);
            corners.insert(crop.to_vec::<f32>().unwrap()[0] as usize);
        }
        assert_eq!(corners.into_iter().collect::<Vec<_>>(), [1, 2, 3, 5, 6, 7]);
        assert!(matches!(
            RandomCrop::new((4, 4)).apply(&image, &mut rng),
            Err(Error::InvalidArg {
                op: "RandomCrop",
                ..
            })
        ));
    }

    #[test]
    fn flip_and_normalize_compute_what_they_say() {
        let mut rng = Rng::seed(0);
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 1, 2], &CPU).unwrap();
        let flip = |p, rng: &mut Rng| {
            let flipped = RandomHorizontalFlip::new(p).unwrap().apply(&x, rng);
            flipped.unwrap().to_vec::<f32>().unwrap()
        };
        assert_eq!(flip(1.0, &mut rng), [2.0, 1.0, 4.0, 3.0]);
        assert_eq!(flip(0.0, &mut rng), [1.0, 2.0, 3.0, 4.0]);

        let normalize = Normalize::new([1.0, 2.0], [2.0, 0.5]).unwrap();
        let normalized = normalize.apply(&x, &mut rng).unwrap();
        assert_eq!(normalized.dims(), &[2, 1, 2]);
        assert_eq!(normalized.to_vec::<f32>().unwrap(), [0.0, 0.5, 2.0, 4.0]);

        let gray = Tensor::zeros([1, 1, 2], DType::F32, &CPU).unwrap();
        assert!(normalize.apply(&gray, &mut rng).is_err());
        assert!(Normalize::new([0.0], [0.0]).is_err());
        assert!(Normalize::new([0.0, 0.0], [1.0]).is_err());
        assert!(RandomHorizontalFlip::new(1.5).is_err());
    }
}
