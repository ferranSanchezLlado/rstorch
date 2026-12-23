//! Collation helpers for custom [`Dataset`](crate::data::Dataset)s.

use crate::data::dataset::check_same_kind;
use crate::error::{Error, Result};
use crate::tensor::Tensor;
use crate::tensor::ops::require_fillable;

/// Stacks sequences of different lengths into one batch, padding the short
/// ones at the end, and returns the batch with its padding mask.
///
/// Each sequence is `[len, rest...]`, with `rest` the same for all of them.
/// The batch is `[sequences, longest, rest...]` and the mask is a
/// [`Bool`](crate::DType::Bool) tensor of `[sequences, longest]`.
///
/// `true` in the mask marks **padding**, the crate-wide polarity in which
/// `true` means blocked (see [`Tensor::causal_mask`]). For
/// [`MultiHeadAttention`](crate::nn::MultiHeadAttention) give it the two axes
/// it broadcasts over, `[batch, 1, 1, longest]`. Pad *targets* with the label
/// that [`Tensor::cross_entropy_ignore_index`] is told to ignore, and padding
/// does not count towards the loss either.
///
/// The recurrent layers take lengths instead of a mask, through
/// [`RecurrentInput::with_lengths`](crate::nn::RecurrentInput::with_lengths).
/// They are read off the same sequences:
/// `sequences.iter().map(|s| s.dims()[0]).collect::<Vec<_>>()`.
///
/// For integer sequences a fractional `pad_value` is narrowed the way
/// [`Tensor::full`] does it.
///
/// Padding is made of ordinary tensor operations on the sequences' own device,
/// so gradients flow back to traced sequences.
///
/// # Errors
///
/// [`Error::InvalidArg`] (`op: "pad_sequences"`) for no sequences or for NaN as
/// the padding of integer ones,
/// [`Error::RankMismatch`] for a scalar, and [`Error::DTypeMismatch`],
/// [`Error::DeviceMismatch`] or [`Error::ShapeMismatch`] if a sequence
/// disagrees with the first on dtype, device, or the axes after the length.
///
/// ```
/// use rstorch::data::pad_sequences;
/// use rstorch::{Device, Tensor};
///
/// let dev = Device::Cpu;
/// let long = Tensor::from_vec(vec![5i64, 6, 7], [3], &dev)?;
/// let short = Tensor::from_vec(vec![8i64], [1], &dev)?;
///
/// let (tokens, padding) = pad_sequences(&[&long, &short], 0.0)?;
/// assert_eq!(tokens.dims(), &[2, 3]);
/// assert_eq!(tokens.to_vec::<i64>()?, [5, 6, 7, 8, 0, 0]);
/// assert_eq!(
///     padding.to_vec::<bool>()?,
///     [false, false, false, false, true, true]
/// );
///
/// // What an attention layer takes: padding, and a causal mask with it.
/// let attention = padding.reshape([2, 1, 1, 3])?;
/// let causal = Tensor::causal_mask(3, &dev)?;
/// let both = attention.where_cond(&attention, &causal)?;
/// assert_eq!(both.dims(), &[2, 1, 3, 3]);
/// # Ok::<(), rstorch::Error>(())
/// ```
pub fn pad_sequences(sequences: &[&Tensor], pad_value: f64) -> Result<(Tensor, Tensor)> {
    const OP: &str = "pad_sequences";
    let Some(&first) = sequences.first() else {
        return Err(Error::InvalidArg {
            op: OP,
            msg: "there are no sequences to stack".to_string(),
        });
    };
    require_fillable(OP, first.dtype(), pad_value)?;
    for sequence in sequences {
        if sequence.rank() == 0 {
            return Err(Error::RankMismatch {
                op: OP,
                expected: 1,
                got: 0,
            });
        }
        check_same_kind(OP, first, sequence)?;
        if first.dims()[1..] != sequence.dims()[1..] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: first.shape().clone(),
                rhs: sequence.shape().clone(),
            });
        }
    }

    let lengths: Vec<usize> = sequences.iter().map(|s| s.dims()[0]).collect();
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let rows = sequences
        .iter()
        .map(|sequence| {
            let mut dims = sequence.dims().to_vec();
            dims[0] = longest - dims[0];
            if dims[0] == 0 {
                return Ok((*sequence).clone());
            }
            let padding = Tensor::full(dims, pad_value, first.dtype(), &first.device())?;
            Tensor::cat(&[sequence, &padding], 0)
        })
        .collect::<Result<Vec<_>>>()?;
    let batch = Tensor::stack(&rows.iter().collect::<Vec<_>>(), 0)?;

    let mask: Vec<bool> = lengths
        .iter()
        .flat_map(|&len| (0..longest).map(move |position| position >= len))
        .collect();
    let mask = Tensor::from_vec(mask, [sequences.len(), longest], &first.device())?;
    Ok((batch, mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::dtype::DType;
    use crate::nn::{Mode, MultiHeadAttention};
    use crate::rng::Rng;

    const CPU: Device = Device::Cpu;

    fn sequence(len: usize, from: f32) -> Tensor {
        let values = (0..len * 4).map(|i| from + i as f32 / 7.0).collect();
        Tensor::from_vec(values, [len, 4], &CPU).unwrap()
    }

    /// The polarity test: with the mask, attention over the padded batch gives
    /// each sequence what it gets on its own, whatever the padding holds.
    #[test]
    fn padding_is_invisible_to_masked_attention() {
        let attention = MultiHeadAttention::new(4, 2, &CPU, &mut Rng::seed(3)).unwrap();
        let sequences = [sequence(2, 0.3), sequence(5, -0.8), sequence(1, 0.1)];
        let (batch, mask) = pad_sequences(&sequences.each_ref(), 9.0).unwrap();
        assert_eq!(batch.dims(), &[3, 5, 4]);
        let mask = mask.reshape([3, 1, 1, 5]).unwrap();
        let out = attention.attend(&batch, Some(&mask), Mode::EVAL).unwrap();

        for (row, sequence) in sequences.iter().enumerate() {
            let len = sequence.dims()[0];
            let alone = attention
                .attend(&sequence.unsqueeze(0).unwrap(), None, Mode::EVAL)
                .unwrap();
            let padded = out.narrow(0, row, 1).unwrap().narrow(1, 0, len).unwrap();
            for (a, b) in alone
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .zip(padded.to_vec::<f32>().unwrap())
            {
                assert!((a - b).abs() < 1e-5, "sequence {row}: {a} vs {b}");
            }
        }
    }

    /// Targets padded with the ignored label add nothing to the loss.
    #[test]
    fn padded_targets_are_ignored_by_the_loss() {
        let targets = [vec![1i64, 0, 2], vec![2]]
            .map(|t| Tensor::from_vec(t.clone(), [t.len()], &CPU).unwrap());
        let (padded, _) = pad_sequences(&targets.each_ref(), -100.0).unwrap();
        assert_eq!(padded.dtype(), DType::I64);
        let logits: Vec<f32> = (0..18).map(|i| (i * 5 % 7) as f32).collect();
        let logits = Tensor::from_vec(logits, [6, 3], &CPU).unwrap();
        let loss = logits
            .cross_entropy_ignore_index(&padded.reshape([6]).unwrap(), -100)
            .unwrap();
        // The second sequence's only item is row 3.
        let kept = logits.narrow(0, 0, 4).unwrap();
        let labels = Tensor::from_vec(vec![1i64, 0, 2, 2], [4], &CPU).unwrap();
        let expected = kept.cross_entropy(&labels).unwrap();
        assert!((loss.item().unwrap() - expected.item().unwrap()).abs() < 1e-6);
    }

    #[test]
    fn gradients_reach_the_sequences_and_an_empty_one_is_all_padding() {
        let traced = sequence(2, 1.0).traced().unwrap();
        let (batch, mask) =
            pad_sequences(&[&traced, &sequence(0, 0.0)], f64::NEG_INFINITY).unwrap();
        assert_eq!(mask.to_vec::<bool>().unwrap(), [false, false, true, true]);
        let real = batch.narrow(0, 0, 1).unwrap().sum_all().unwrap();
        let grads = real.backward().unwrap();
        assert_eq!(
            grads.wrt_input(&traced).unwrap().to_vec::<f32>().unwrap(),
            [1.0; 8]
        );
    }

    #[test]
    fn sequences_that_cannot_share_a_batch_are_rejected() {
        let ok = sequence(2, 0.0);
        let error = |other: Tensor| pad_sequences(&[&ok, &other], 0.0).unwrap_err();
        // Refused although nothing here needs padding.
        let ints = Tensor::zeros([2], DType::I64, &CPU).unwrap();
        assert!(matches!(
            pad_sequences(&[&ints, &ints], f64::NAN),
            Err(Error::InvalidArg {
                op: "pad_sequences",
                ..
            })
        ));
        assert!(matches!(
            pad_sequences(&[], 0.0),
            Err(Error::InvalidArg { .. })
        ));
        assert!(matches!(
            error(Tensor::zeros([2, 3], DType::F32, &CPU).unwrap()),
            Error::ShapeMismatch { .. }
        ));
        assert!(matches!(
            error(Tensor::zeros([2, 4], DType::F64, &CPU).unwrap()),
            Error::DTypeMismatch { .. }
        ));
        assert!(matches!(
            error(Tensor::zeros([], DType::F32, &CPU).unwrap()),
            Error::RankMismatch { .. }
        ));
    }
}
