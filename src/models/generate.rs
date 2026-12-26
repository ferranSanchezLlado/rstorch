//! Choosing tokens from logits: [`GenerateOptions`], [`sample`], and the
//! [`generate_tokens`] loop around them.
//!
//! Nothing here knows about a particular model: the loop asks a closure for
//! logits. Sampling reads them on the host, so it behaves the same on every
//! device.
//!
//! Token ids on the host are `usize`, as in [`Tokenizer`](crate::text::Tokenizer);
//! only tensors hold them as `I64`. [`Tensor::index_vec`] turns the first into
//! the second.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::ops::ControlFlow;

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
    stop_tokens: Vec<usize>,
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
    ///
    /// A tokenizer's end-of-text id goes in as it is:
    /// `with_stop_tokens(tokenizer.eos_id().as_slice())`.
    pub fn with_stop_tokens(mut self, stop_tokens: &[usize]) -> GenerateOptions {
        self.stop_tokens = stop_tokens.to_vec();
        self
    }

    /// The most tokens generated per sequence.
    #[must_use]
    pub fn max_new_tokens(&self) -> usize {
        self.max_new_tokens
    }

    /// Whether every choice is the most likely token, which takes no randomness.
    fn is_greedy(&self) -> bool {
        self.temperature == 0.0 || self.top_k == Some(1)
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
/// A logit of negative infinity bans its token: it is never picked, whatever the
/// options, and does not count towards top-k. So
/// [`masked_fill`](Tensor::masked_fill) with `f64::NEG_INFINITY` restricts the
/// choice to the tokens left unmasked.
///
/// The choice depends only on the logits, the options and `rng`. A temperature
/// of 0 or a top-k of 1 returns the highest logit, the lowest id on a tie, and
/// leaves `rng` untouched. Otherwise each row takes one draw, in row order.
///
/// # Errors
///
/// [`Error::InvalidArg`] if an option is out of range, `logits` has another
/// rank, an empty vocabulary or a non-float dtype, `history` does not match the
/// rows or holds an id outside the vocabulary, a logit is NaN or positive
/// infinity, or every logit of a row is negative infinity.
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
    history: &[Vec<usize>],
    options: &GenerateOptions,
    rng: &mut Rng,
) -> Result<Vec<usize>> {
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
    let mut values = host_values(OP, logits)?;
    values
        .chunks_exact_mut(vocab)
        .enumerate()
        .map(|(row, logits)| {
            let seen = history.get(row).map_or(&[][..], Vec::as_slice);
            sample_row(OP, logits, seen, options, rng)
        })
        .collect()
}

/// Extend each row of `prompt` with sampled tokens, for any model that can turn
/// token ids into logits.
///
/// `prompt` is a non-empty `I64` tensor `[batch, sequence]`. `next_logits`
/// receives the ids the model has not seen yet, first the whole prompt and then
/// one `[batch, 1]` tensor per step, and returns `[batch, sequence, vocab]`
/// logits, of which only the last position is read. A model with a key/value
/// cache keeps it in the closure. Keeping the sequence within the model's
/// context length is also up to the caller.
///
/// `on_token` sees every token as it is chosen, with the row it belongs to,
/// which is how a caller streams output. A row ends when it produces a stop
/// token, when `on_token` returns [`ControlFlow::Break`] for it, or after
/// [`max_new_tokens`](GenerateOptions::max_new_tokens). The token that ends a
/// row is kept, so a last token that is a stop token tells why it ended.
///
/// The result holds the new ids of each row, without the prompt. Rows may differ
/// in length: one that has ended is no longer reported, while the others
/// continue.
///
/// Each row samples from a stream of its own, [split](Rng::split) off `rng` in
/// row order before the first token. What a row draws therefore depends on the
/// seed and the row's position, not on the size of the batch or on when other
/// rows end. It also means that a [`sample`] loop drawing from the same `rng`
/// directly picks other tokens. Greedy options leave `rng` untouched.
///
/// # Errors
///
/// As [`sample`], plus [`Error::RankMismatch`] or [`Error::InvalidArg`] for a
/// prompt or logits of the wrong shape, and whatever `next_logits` returns.
/// The prompt is the history `sample` checks, so every prompt id must be
/// inside the vocabulary the logits cover, whatever the repetition penalty.
///
/// # Examples
///
/// ```
/// use std::ops::ControlFlow;
///
/// use rstorch::models::{GenerateOptions, generate_tokens};
/// use rstorch::{Device, Rng, Tensor};
///
/// // A "model" over five tokens that always continues n with n + 1.
/// let model = |ids: &Tensor| ids.add_scalar(1.0)?.one_hot(5);
/// let prompt = Tensor::from_vec(vec![0i64, 1], [1, 2], &Device::Cpu)?;
/// let options = GenerateOptions::new(10).with_top_k(1).with_stop_tokens(&[4]);
///
/// let mut streamed = Vec::new();
/// let mut on_token = |_row: usize, id: usize| {
///     streamed.push(id);
///     ControlFlow::Continue(())
/// };
/// let rows = generate_tokens(&prompt, &options, &mut Rng::seed(0), Some(&mut on_token), model)?;
/// assert_eq!(rows, [[2, 3, 4]]);
/// assert_eq!(streamed, [2, 3, 4]);
/// # Ok::<(), rstorch::Error>(())
/// ```
pub fn generate_tokens(
    prompt: &Tensor,
    options: &GenerateOptions,
    rng: &mut Rng,
    mut on_token: Option<&mut dyn FnMut(usize, usize) -> ControlFlow<()>>,
    mut next_logits: impl FnMut(&Tensor) -> Result<Tensor>,
) -> Result<Vec<Vec<usize>>> {
    const OP: &str = "generate_tokens";
    options.validate(OP)?;
    let (batch, prompt_len) = prompt.dims2()?;
    if batch == 0 || prompt_len == 0 {
        return Err(Error::InvalidArg {
            op: OP,
            msg: format!("the prompt must not be empty, got {}", prompt.shape()),
        });
    }

    let ids = prompt
        .to_vec::<i64>()?
        .into_iter()
        .map(|id| {
            usize::try_from(id).map_err(|_| Error::InvalidArg {
                op: OP,
                msg: format!("the prompt holds {id}, which is not a token id"),
            })
        })
        .collect::<Result<Vec<usize>>>()?;
    let mut rows: Vec<Vec<usize>> = ids
        .chunks_exact(prompt_len)
        .map(<[usize]>::to_vec)
        .collect();
    let mut streams: Vec<Rng> = (0..batch)
        .map(|_| {
            if options.is_greedy() {
                rng.clone() // never drawn from
            } else {
                rng.split()
            }
        })
        .collect();
    let mut ended = vec![false; batch];
    let mut input = prompt.clone();
    for _ in 0..options.max_new_tokens {
        let logits = next_logits(&input)?;
        let (got, positions, vocab) = logits.dims3()?;
        if got != batch || positions == 0 || vocab == 0 {
            return Err(Error::InvalidArg {
                op: OP,
                msg: format!(
                    "expected non-empty [{batch}, sequence, vocab] logits, got {}",
                    logits.shape()
                ),
            });
        }
        let mut logits = host_values(OP, &logits.narrow(1, positions - 1, 1)?)?;
        for (row, logits) in logits.chunks_exact_mut(vocab).enumerate() {
            if ended[row] {
                continue;
            }
            let id = sample_row(OP, logits, &rows[row], options, &mut streams[row])?;
            rows[row].push(id);
            let quit = on_token
                .as_mut()
                .is_some_and(|on_token| on_token(row, id).is_break());
            ended[row] = quit || options.stop_tokens.contains(&id);
        }
        if ended.iter().all(|&ended| ended) {
            break;
        }
        // An ended row repeats its last token, only to keep the batch
        // rectangular.
        let last: Vec<usize> = rows.iter().map(|row| row[row.len() - 1]).collect();
        input = Tensor::index_vec(&last, &prompt.device())?.reshape([batch, 1])?;
    }
    Ok(rows
        .into_iter()
        .map(|mut row| row.split_off(prompt_len))
        .collect())
}

/// The float tensor `logits` on the host, widened to `f64`.
fn host_values(op: &'static str, logits: &Tensor) -> Result<Vec<f64>> {
    fn read<T: Element + Into<f64>>(logits: &Tensor) -> Result<Vec<f64>> {
        Ok(logits.to_vec::<T>()?.into_iter().map(Into::into).collect())
    }
    match logits.dtype() {
        DType::F16 => read::<half::f16>(logits),
        DType::BF16 => read::<half::bf16>(logits),
        DType::F32 => read::<f32>(logits),
        DType::F64 => logits.to_vec::<f64>(),
        other => Err(Error::InvalidArg {
            op,
            msg: format!("logits must have a float dtype, got {other}"),
        }),
    }
}

fn sample_row(
    op: &'static str,
    logits: &mut [f64],
    seen: &[usize],
    options: &GenerateOptions,
    rng: &mut Rng,
) -> Result<usize> {
    let vocab = logits.len();
    for id in seen.iter().copied().collect::<HashSet<usize>>() {
        let logit = logits.get_mut(id).ok_or_else(|| Error::InvalidArg {
            op,
            msg: format!("history holds token {id}, outside a vocabulary of {vocab}"),
        })?;
        if *logit > 0.0 {
            *logit /= options.repetition_penalty;
        } else {
            *logit *= options.repetition_penalty;
        }
    }
    let bad = |logit: &f64| logit.is_nan() || *logit == f64::INFINITY;
    if let Some(id) = logits.iter().position(bad) {
        return Err(Error::InvalidArg {
            op,
            msg: format!("the logit of token {id} is {}", logits[id]),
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
    // Banned tokens are out before any filter counts what is left.
    let mut kept: Vec<usize> = (0..vocab).filter(|&id| logits[id].is_finite()).collect();
    let Some(&best) = kept.iter().min_by(|a, b| rank(a, b)) else {
        return Err(Error::InvalidArg {
            op,
            msg: "every logit is negative infinity, which leaves no token to pick".to_string(),
        });
    };
    if options.is_greedy() {
        return Ok(best);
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
    Ok(picked.map_or(best, |index| kept[index]))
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
