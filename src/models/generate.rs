//! Choosing tokens from logits: [`GenerateOptions`] and [`sample`].
//!
//! Nothing here knows about a particular model. A sampler reads the logits on
//! the host, so it behaves the same on every device.

use std::cmp::Ordering;
use std::collections::HashSet;

use crate::dtype::{DType, Element};
use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::tensor::Tensor;

/// How many tokens to generate, how to pick each one, and when to stop.
///
/// [`new`](GenerateOptions::new) samples from the model's own distribution.
/// The other settings apply in a fixed order, the one Hugging Face `generate`
/// uses: repetition penalty, temperature, top-k, top-p.
///
/// The setters accept any value. An option outside its range is an
/// [`Error::InvalidArg`] from the call that uses it.
///
/// # Examples
///
/// ```
/// use rstorch::models::GenerateOptions;
///
/// let options = GenerateOptions::new(64)
///     .with_temperature(0.8)
///     .with_top_k(40)
///     .with_top_p(0.95)
///     .with_repetition_penalty(1.1)
///     .with_stop_tokens(&[0]);
/// assert_eq!(options.max_new_tokens(), 64);
/// ```
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct GenerateOptions {
    max_new_tokens: usize,
    temperature: f64,
    top_k: Option<usize>,
    top_p: f64,
    repetition_penalty: f64,
    stop_tokens: Vec<i64>,
}

impl GenerateOptions {
    /// Generate at most `max_new_tokens` tokens per sequence, at temperature 1,
    /// with no filtering, no penalty and no stop token.
    pub fn new(max_new_tokens: usize) -> GenerateOptions {
        GenerateOptions {
            max_new_tokens,
            temperature: 1.0,
            top_k: None,
            top_p: 1.0,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
        }
    }

    /// Divide the logits by `temperature`: below 1 favours likely tokens, above
    /// 1 flattens the distribution. Zero always picks the most likely token.
    ///
    /// Must be finite and not negative.
    pub fn with_temperature(mut self, temperature: f64) -> GenerateOptions {
        self.temperature = temperature;
        self
    }

    /// Consider only the `top_k` highest logits, or all of them if the
    /// vocabulary is smaller. Exactly `top_k` survive: among equal logits the
    /// lower token id wins.
    ///
    /// Must be at least 1, which always picks the most likely token.
    pub fn with_top_k(mut self, top_k: usize) -> GenerateOptions {
        self.top_k = Some(top_k);
        self
    }

    /// Consider only the smallest set of most likely tokens whose probabilities
    /// add up to at least `top_p`, which is never empty. Probabilities are taken
    /// after the temperature and top-k. Among equal ones the lower token id is
    /// taken first.
    ///
    /// Must be above 0 and at most 1, which keeps every token.
    pub fn with_top_p(mut self, top_p: f64) -> GenerateOptions {
        self.top_p = top_p;
        self
    }

    /// Make tokens that already occur in the sequence, prompt included, less
    /// likely: a positive logit is divided by `penalty` and a negative one
    /// multiplied by it, once however often the token occurs. Below 1 this
    /// encourages repetition instead.
    ///
    /// Must be finite and above 0.
    pub fn with_repetition_penalty(mut self, penalty: f64) -> GenerateOptions {
        self.repetition_penalty = penalty;
        self
    }

    /// End a sequence once it produces any of `stop_tokens`. The stop token
    /// itself is part of the output.
    pub fn with_stop_tokens(mut self, stop_tokens: &[i64]) -> GenerateOptions {
        self.stop_tokens = stop_tokens.to_vec();
        self
    }

    /// The most tokens generated per sequence.
    #[must_use]
    pub fn max_new_tokens(&self) -> usize {
        self.max_new_tokens
    }

    fn validate(&self, op: &'static str) -> Result<()> {
        let invalid = |msg: String| Err(Error::InvalidArg { op, msg });
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return invalid(format!(
                "temperature must be finite and not negative, got {}",
                self.temperature
            ));
        }
        if self.top_k == Some(0) {
            return invalid("top_k must be at least 1".to_string());
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return invalid(format!("top_p must be in (0, 1], got {}", self.top_p));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return invalid(format!(
                "repetition_penalty must be finite and above 0, got {}",
                self.repetition_penalty
            ));
        }
        Ok(())
    }
}

/// Pick one token id per row of `logits`, which is `[vocab]` (one row) or
/// `[batch, vocab]`, of any float dtype and on any device.
///
/// `history` holds the ids each row has produced so far, one entry per row, for
/// the repetition penalty. It may be empty when there is none to consider.
/// Token limits and stop tokens in `options` play no part here.
///
/// The choice depends only on the logits, the options and `rng`. A temperature
/// of 0 or a top-k of 1 returns the highest logit, the lowest id on a tie, and
/// leaves `rng` untouched. Otherwise each row takes one draw, in row order.
///
/// # Errors
///
/// [`Error::InvalidArg`] if an option is out of range, `logits` has another
/// rank, an empty vocabulary or a non-float dtype, `history` does not match the
/// rows or holds an id outside the vocabulary, or a logit is NaN or infinite.
///
/// # Examples
///
/// ```
/// use rstorch::models::{GenerateOptions, sample};
/// use rstorch::{Device, Rng, Tensor};
///
/// let logits = Tensor::from_vec(vec![0.1f32, 2.0, -1.0], [3], &Device::Cpu)?;
/// let mut rng = Rng::seed(0);
///
/// let greedy = GenerateOptions::new(1).with_temperature(0.0);
/// assert_eq!(sample(&logits, &[], &greedy, &mut rng)?, [1]);
///
/// // Token 1 was already used, so its logit drops from 2.0 to 0.05.
/// let penalized = greedy.with_repetition_penalty(40.0);
/// assert_eq!(sample(&logits, &[vec![1]], &penalized, &mut rng)?, [0]);
/// # Ok::<(), rstorch::Error>(())
/// ```
pub fn sample(
    logits: &Tensor,
    history: &[Vec<i64>],
    options: &GenerateOptions,
    rng: &mut Rng,
) -> Result<Vec<i64>> {
    const OP: &str = "sample";
    options.validate(OP)?;
    let (rows, vocab) = match *logits.dims() {
        [vocab] => (1, vocab),
        [rows, vocab] => (rows, vocab),
        _ => {
            return Err(Error::InvalidArg {
                op: OP,
                msg: format!(
                    "logits must be [vocab] or [batch, vocab], got {}",
                    logits.shape()
                ),
            });
        }
    };
    if vocab == 0 || !(history.is_empty() || history.len() == rows) {
        return Err(Error::InvalidArg {
            op: OP,
            msg: format!(
                "expected a non-empty vocabulary and one history per row, got logits {} and {} \
                 histories",
                logits.shape(),
                history.len()
            ),
        });
    }
    let mut values = host_values(logits)?;
    values
        .chunks_exact_mut(vocab)
        .enumerate()
        .map(|(row, logits)| {
            let seen = history.get(row).map_or(&[][..], Vec::as_slice);
            sample_row(OP, logits, seen, options, rng)
        })
        .collect()
}

/// The float tensor `logits` on the host, widened to `f64`.
fn host_values(logits: &Tensor) -> Result<Vec<f64>> {
    fn read<T: Element + Into<f64>>(logits: &Tensor) -> Result<Vec<f64>> {
        Ok(logits.to_vec::<T>()?.into_iter().map(Into::into).collect())
    }
    match logits.dtype() {
        DType::F16 => read::<half::f16>(logits),
        DType::BF16 => read::<half::bf16>(logits),
        DType::F32 => read::<f32>(logits),
        DType::F64 => logits.to_vec::<f64>(),
        other => Err(Error::InvalidArg {
            op: "sample",
            msg: format!("logits must have a float dtype, got {other}"),
        }),
    }
}

fn sample_row(
    op: &'static str,
    logits: &mut [f64],
    seen: &[i64],
    options: &GenerateOptions,
    rng: &mut Rng,
) -> Result<i64> {
    if options.repetition_penalty != 1.0 {
        for id in seen.iter().copied().collect::<HashSet<i64>>() {
            let vocab = logits.len();
            let logit = usize::try_from(id)
                .ok()
                .and_then(|id| logits.get_mut(id))
                .ok_or_else(|| Error::InvalidArg {
                    op,
                    msg: format!("history holds token {id}, outside a vocabulary of {vocab}"),
                })?;
            if *logit > 0.0 {
                *logit /= options.repetition_penalty;
            } else {
                *logit *= options.repetition_penalty;
            }
        }
    }
    if let Some(id) = logits.iter().position(|logit| !logit.is_finite()) {
        return Err(Error::InvalidArg {
            op,
            msg: format!(
                "the logit of token {id} is {}, not a finite number",
                logits[id]
            ),
        });
    }

    // Most likely first. The id breaks ties, which makes the order total and
    // every sort below reproducible.
    let rank = |a: &usize, b: &usize| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(b))
    };
    let mut kept: Vec<usize> = (0..logits.len()).collect();
    let best = *kept
        .iter()
        .min_by(|a, b| rank(a, b))
        .expect("the caller rejects an empty vocabulary");
    if options.temperature == 0.0 || options.top_k == Some(1) {
        return Ok(best as i64);
    }
    if let Some(top_k) = options.top_k.filter(|&top_k| top_k < kept.len()) {
        kept.select_nth_unstable_by(top_k, rank);
        kept.truncate(top_k);
    }
    if options.top_k.is_some() || options.top_p < 1.0 {
        kept.sort_unstable_by(rank);
    }

    // Unnormalized probabilities. Measuring from the highest logit keeps the
    // largest weight at 1 whatever the temperature.
    let mut weights: Vec<f64> = kept
        .iter()
        .map(|&id| ((logits[id] - logits[best]) / options.temperature).exp())
        .collect();
    if options.top_p < 1.0 {
        let target = options.top_p * weights.iter().sum::<f64>();
        if let Some(last) = first_reaching(&weights, |sum| sum >= target) {
            weights.truncate(last + 1);
        }
    }
    let draw = rng.uniform(0.0, 1.0) * weights.iter().sum::<f64>();
    // Rounding can put the draw on the total itself, past every token. The
    // most likely one is then as good as any.
    let picked = first_reaching(&weights, |sum| sum > draw);
    Ok(picked.map_or(best, |index| kept[index]) as i64)
}

/// The first index at which the running sum of `weights` satisfies `reached`.
fn first_reaching(weights: &[f64], reached: impl Fn(f64) -> bool) -> Option<usize> {
    let mut sum = 0.0;
    weights.iter().position(|weight| {
        sum += weight;
        reached(sum)
    })
}

#[cfg(test)]
mod tests;
