//! The [`Sampler`] hook of [`DataLoader`](crate::data::DataLoader) and the
//! samplers that come with it.

use crate::error::{Error, Result};
use crate::rng::Rng;

/// Chooses which items an epoch visits, and in what order.
///
/// [`DataLoader::with_sampler`](crate::data::DataLoader::with_sampler) takes
/// one, and cuts the positions it returns into batches. An epoch may leave
/// items out or repeat them, so its length is the sampler's to decide.
///
/// A sampler is pure: the same arguments must always give the same positions.
/// That is what keeps an epoch reproducible and lets an interrupted run resume
/// at any epoch. A random sampler therefore owns a seed, not a generator.
///
/// ```
/// use rstorch::data::{DataLoader, Sampler, TensorDataset};
/// # use rstorch::{DType, Device, Result, Tensor};
///
/// /// Every other item, starting one later in odd epochs.
/// #[derive(Debug)]
/// struct Alternating;
///
/// impl Sampler for Alternating {
///     fn positions(&self, dataset_len: usize, epoch: u64) -> Vec<usize> {
///         ((epoch % 2) as usize..dataset_len).step_by(2).collect()
///     }
/// }
///
/// # fn main() -> Result<()> {
/// # let x = Tensor::arange(0.0, 6.0, 1.0, DType::F32, &Device::Cpu)?;
/// # let dataset = TensorDataset::new(x.clone(), x)?;
/// let loader = DataLoader::new(dataset, 3).with_sampler(Alternating);
/// let (x, _) = loader.batches_for_epoch(1).next().unwrap()?;
/// assert_eq!(x.to_vec::<f32>()?, [1.0, 3.0, 5.0]);
/// # Ok(())
/// # }
/// ```
pub trait Sampler: std::fmt::Debug {
    /// The item positions of epoch `epoch` over a dataset of `dataset_len`
    /// items, in visiting order.
    ///
    /// A position at or past `dataset_len` is not an error here. The batch it
    /// lands in fails when the dataset is asked for it.
    fn positions(&self, dataset_len: usize, epoch: u64) -> Vec<usize>;

    /// How many positions an epoch has, which must not depend on the epoch.
    ///
    /// The default counts what [`positions`](Self::positions) returns.
    /// Override it when the count is known without building the list, since
    /// [`DataLoader::num_batches`](crate::data::DataLoader::num_batches) asks
    /// for it on every call.
    fn num_positions(&self, dataset_len: usize) -> usize {
        self.positions(dataset_len, 0).len()
    }
}

/// Visits every item in dataset order. The default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SequentialSampler;

impl Sampler for SequentialSampler {
    fn positions(&self, dataset_len: usize, _epoch: u64) -> Vec<usize> {
        (0..dataset_len).collect()
    }

    fn num_positions(&self, dataset_len: usize) -> usize {
        dataset_len
    }
}

/// Visits every item once, in an order shuffled anew each epoch. What
/// [`DataLoader::shuffle`](crate::data::DataLoader::shuffle) uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShuffledSampler {
    seed: u64,
}

impl ShuffledSampler {
    /// A sampler whose order depends on `seed`, the epoch and the length.
    pub fn new(seed: u64) -> ShuffledSampler {
        ShuffledSampler { seed }
    }
}

impl Sampler for ShuffledSampler {
    fn positions(&self, dataset_len: usize, epoch: u64) -> Vec<usize> {
        shuffled((0..dataset_len).collect(), self.seed, epoch)
    }

    fn num_positions(&self, dataset_len: usize) -> usize {
        dataset_len
    }
}

/// Visits a chosen list of items: one side of a train/validation split, one
/// class, or any explicit order.
///
/// ```
/// use rstorch::data::{DataLoader, SubsetSampler, TensorDataset};
/// # use rstorch::{DType, Device, Result, Tensor};
/// # fn main() -> Result<()> {
/// # let x = Tensor::arange(0.0, 10.0, 1.0, DType::F32, &Device::Cpu)?;
/// # let dataset = TensorDataset::new(x.clone(), x)?;
/// let train = DataLoader::new(&dataset, 4)
///     .with_sampler(SubsetSampler::new(0..8).shuffle(1));
/// let validation = DataLoader::new(&dataset, 4).with_sampler(SubsetSampler::new(8..10));
/// assert_eq!((train.num_batches(), validation.num_batches()), (2, 1));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubsetSampler {
    positions: Vec<usize>,
    seed: Option<u64>,
}

impl SubsetSampler {
    /// Visits exactly `positions`, in the order given. Repeats are allowed.
    pub fn new(positions: impl IntoIterator<Item = usize>) -> SubsetSampler {
        SubsetSampler {
            positions: positions.into_iter().collect(),
            seed: None,
        }
    }

    /// Visits them in an order shuffled anew each epoch, derived from `seed`,
    /// like [`DataLoader::shuffle`](crate::data::DataLoader::shuffle).
    #[must_use]
    pub fn shuffle(mut self, seed: u64) -> SubsetSampler {
        self.seed = Some(seed);
        self
    }
}

impl Sampler for SubsetSampler {
    fn positions(&self, _dataset_len: usize, epoch: u64) -> Vec<usize> {
        match self.seed {
            Some(seed) => shuffled(self.positions.clone(), seed, epoch),
            None => self.positions.clone(),
        }
    }

    fn num_positions(&self, _dataset_len: usize) -> usize {
        self.positions.len()
    }
}

/// Draws items **with replacement**, each with a probability proportional to
/// its weight. The usual remedy for unbalanced classes: weight every item by
/// one over the size of its class.
///
/// ```
/// use rstorch::data::{Sampler, WeightedSampler};
///
/// // Three items of class 0 and one of class 1, evened out.
/// let labels = [0, 0, 1, 0];
/// let counts = [3.0, 1.0];
/// let sampler = WeightedSampler::new(labels.map(|class| 1.0 / counts[class]), 1000, 7)?;
/// let drawn = sampler.positions(4, 0);
/// let rare = drawn.iter().filter(|&&position| position == 2).count();
/// assert!((400..600).contains(&rare));
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedSampler {
    /// Running sums of the weights.
    cumulative: Vec<f64>,
    samples: usize,
    seed: u64,
}

impl WeightedSampler {
    /// Draws `samples` items per epoch, item `i` with weight `weights[i]`.
    ///
    /// Weights need not sum to one. An item of weight zero is never drawn, and
    /// neither is one past the end of `weights`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] (`op: "WeightedSampler::new"`) if a weight is
    /// negative or not finite, or if their sum is zero or not finite.
    pub fn new(
        weights: impl IntoIterator<Item = f64>,
        samples: usize,
        seed: u64,
    ) -> Result<WeightedSampler> {
        let invalid = |msg: String| Error::InvalidArg {
            op: "WeightedSampler::new",
            msg,
        };
        let mut total = 0.0;
        let cumulative = weights
            .into_iter()
            .enumerate()
            .map(|(item, weight)| {
                if !(weight.is_finite() && weight >= 0.0) {
                    return Err(invalid(format!(
                        "weight {weight} of item {item} is not a finite, non-negative number"
                    )));
                }
                total += weight;
                Ok(total)
            })
            .collect::<Result<Vec<f64>>>()?;
        if !(total.is_finite() && total > 0.0) {
            return Err(invalid(format!(
                "the weights sum to {total}, which leaves nothing to draw from"
            )));
        }
        Ok(WeightedSampler {
            cumulative,
            samples,
            seed,
        })
    }
}

impl Sampler for WeightedSampler {
    fn positions(&self, _dataset_len: usize, epoch: u64) -> Vec<usize> {
        let mut rng = Rng::seed(epoch_seed(self.seed, epoch));
        let total = self.cumulative.last().copied().unwrap_or(0.0);
        (0..self.samples)
            .map(|_| {
                // Strictly below the total even when the product rounds up, so
                // the search always ends on an item that adds weight.
                let target = rng.uniform(0.0, total).min(total.next_down());
                self.cumulative.partition_point(|&sum| sum <= target)
            })
            .collect()
    }

    fn num_positions(&self, _dataset_len: usize) -> usize {
        self.samples
    }
}

/// Fisher-Yates, top down: swap each position with a uniform pick from the
/// not-yet-placed prefix.
fn shuffled(mut positions: Vec<usize>, seed: u64, epoch: u64) -> Vec<usize> {
    let mut rng = Rng::seed(epoch_seed(seed, epoch));
    for i in (1..positions.len()).rev() {
        let j = below(&mut rng, i as u64 + 1) as usize;
        positions.swap(i, j);
    }
    positions
}

/// Derive epoch `epoch`'s generator seed from a sampler's seed.
///
/// The golden-ratio multiple decorrelates neighboring epochs before
/// [`Rng::seed`] diffuses the result through splitmix64, so epoch 0 and epoch
/// 1 are unrelated streams rather than one stream a step apart.
pub(super) fn epoch_seed(seed: u64, epoch: u64) -> u64 {
    seed ^ epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// A uniform integer in `0..bound` (`bound > 0`), without the modulo bias of
/// `next_u64() % bound`.
///
/// Lemire's multiply-shift: take the high 64 bits of `word * bound` as the
/// result and reject the leftover low window that would otherwise be counted
/// twice. Rejection is per-draw and vanishingly rare for the small bounds a
/// shuffle uses.
fn below(rng: &mut Rng, bound: u64) -> u64 {
    debug_assert!(bound > 0, "below: bound must be nonzero");
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let product = u128::from(rng.next_u64()) * u128::from(bound);
        if (product as u64) >= threshold {
            return (product >> 64) as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn below_is_in_range_and_covers_it() {
        let mut rng = Rng::seed(5);
        let mut seen = [0usize; 3];
        for _ in 0..3000 {
            let value = below(&mut rng, 3);
            assert!(value < 3);
            seen[value as usize] += 1;
        }
        // A bound of 1 is degenerate but legal.
        assert_eq!(below(&mut rng, 1), 0);
        assert!(seen.iter().all(|count| *count > 800), "{seen:?}");
    }

    #[test]
    fn a_sampler_is_a_pure_function_whose_count_matches_its_positions() {
        let samplers: [Box<dyn Sampler>; 5] = [
            Box::new(SequentialSampler),
            Box::new(ShuffledSampler::new(3)),
            Box::new(SubsetSampler::new([4, 1, 1])),
            Box::new(SubsetSampler::new(2..9).shuffle(3)),
            Box::new(WeightedSampler::new([1.0; 9], 20, 3).unwrap()),
        ];
        for sampler in &samplers {
            for epoch in 0..3 {
                let positions = sampler.positions(9, epoch);
                assert_eq!(positions, sampler.positions(9, epoch), "{sampler:?}");
                assert_eq!(positions.len(), sampler.num_positions(9), "{sampler:?}");
            }
        }
    }

    #[test]
    fn a_shuffled_subset_keeps_its_items_and_changes_order_by_epoch() {
        let sampler = SubsetSampler::new(10..40).shuffle(0);
        let (mut first, second) = (sampler.positions(100, 0), sampler.positions(100, 1));
        assert_ne!(first, second);
        first.sort_unstable();
        assert_eq!(first, (10..40).collect::<Vec<_>>());
    }

    #[test]
    fn weighted_draws_follow_the_weights() {
        let sampler = WeightedSampler::new([0.0, 1.0, 3.0, 0.0], 8000, 11).unwrap();
        let mut counts = [0usize; 4];
        for position in sampler.positions(4, 0) {
            counts[position] += 1;
        }
        assert_eq!((counts[0], counts[3]), (0, 0));
        assert!((1800..2200).contains(&counts[1]), "{counts:?}");
        assert_ne!(sampler.positions(4, 0), sampler.positions(4, 1));
    }

    #[test]
    fn unusable_weights_are_rejected() {
        for weights in [
            vec![],
            vec![0.0, 0.0],
            vec![1.0, -1.0],
            vec![f64::NAN],
            vec![f64::MAX, f64::MAX],
        ] {
            assert!(
                matches!(
                    WeightedSampler::new(weights.clone(), 4, 0),
                    Err(Error::InvalidArg { .. })
                ),
                "{weights:?}"
            );
        }
    }
}
