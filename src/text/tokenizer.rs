//! Character-level and byte-pair-encoding tokenizers.
//!
//! Tokenization is strict by default, with one explicit exception: the
//! character tokenizer maps out-of-vocabulary characters to its `unk` token.
//! BPE encoding/decoding and invalid token ids remain **loud rather than
//! lossy** — unsupported input is an [`Error::Tokenizer`] instead of an
//! accidental substitution:
//!
//! - [`encode`](Tokenizer::encode) and [`decode`](Tokenizer::decode) return
//!   [`Result`]. An id that maps to nothing is an error; see
//!   [`CharTokenizer::encode`] for its documented `unk` exception.
//! - Decoding is **strict UTF-8**: a byte sequence that is not valid UTF-8 is
//!   an error, never a `U+FFFD` replacement.
//! - [`BpeTokenizer::train`] **validates** the requested vocabulary size
//!   rather than silently clamping it up to the byte-plus-specials floor.
//!
//! A tokenizer is part of a trained model: save it next to the checkpoint
//! ([`CharTokenizer::save`], [`BpeTokenizer::save`]), since retraining it needs
//! the original corpus.
//!
//! Token ids are plain `usize` values.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::merge::{self, Merges};
use crate::persist::atomic::write_atomic;
use crate::persist::safetensors_io::read_capped;
use crate::{Error, Result};

/// Number of reserved special-token ids (`pad`, `unk`, `bos`, `eos`).
const SPECIALS: usize = 4;
/// Number of single-byte base tokens the BPE vocabulary always contains.
const BYTE_BASE: usize = 256;
/// Most bytes the merged tokens of a restored tokenizer may expand to.
const MAX_MERGED_BYTES: usize = 256 << 20;
/// Largest tokenizer file read or written. Published `tokenizer.json` files with
/// 250,000 tokens and more stay below 40 MB.
const MAX_FILE_BYTES: usize = 128 << 20;
/// Most entries, over all its collections, a tokenizer file may have, with a
/// JSON object counting as [`OBJECT_COST`]. The same published files have about
/// 2 million.
const MAX_FILE_ENTRIES: usize = 8_000_000;
/// Entries a JSON object counts as: parsed, even one with a single field takes
/// over 500 bytes.
const OBJECT_COST: usize = 16;

/// Identifies this crate's tokenizer files.
const FILE_FORMAT: &str = "rstorch-tokenizer";
/// The tokenizer file version this crate reads and writes.
const FILE_VERSION: u64 = 1;

/// A reversible mapping between text and integer token ids.
///
/// [`encode`](Self::encode) and [`decode`](Self::decode) are fallible: an id
/// that maps to nothing, or a byte sequence that is not valid UTF-8, is
/// reported through the crate [`Error`] rather than being silently skipped.
/// Implementations may define an explicit unknown-token policy; for example,
/// [`CharTokenizer`] maps out-of-vocabulary characters to `unk` and decodes
/// that token as `?`.
///
/// # Examples
///
/// ```
/// use rstorch::text::{CharTokenizer, Tokenizer};
///
/// let tok = CharTokenizer::from_text("abc");
/// let ids = tok.encode("cab", false)?;
/// assert_eq!(tok.decode(&ids)?, "cab");
/// # Ok::<(), rstorch::Error>(())
/// ```
pub trait Tokenizer {
    /// Encodes text into token ids.
    ///
    /// When `add_special_tokens` is set the implementation may wrap the
    /// output in its boundary tokens (typically `bos`/`eos`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Tokenizer`] when the input
    /// cannot be represented in this tokenizer's vocabulary.
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<usize>>;

    /// Decodes token ids back into text.
    ///
    /// How special tokens decode is up to the implementation: [`CharTokenizer`]
    /// and [`BpeTokenizer`] drop `pad`, `bos` and `eos`, while
    /// [`ByteLevelBpe`](super::ByteLevelBpe) keeps them as text. Generic
    /// generation code should stop at [`eos_id`](Self::eos_id) rather than rely
    /// on decoding to hide it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Tokenizer`] when an id does
    /// not map to any piece, or when the decoded bytes are not valid UTF-8.
    fn decode(&self, ids: &[usize]) -> Result<String>;

    /// The number of distinct token ids this tokenizer can produce.
    fn vocab_size(&self) -> usize;

    /// The padding token id, if this tokenizer defines one.
    fn pad_id(&self) -> Option<usize> {
        None
    }

    /// The unknown-token id, if this tokenizer defines one.
    fn unk_id(&self) -> Option<usize> {
        None
    }

    /// The beginning-of-sequence token id, if this tokenizer defines one.
    fn bos_id(&self) -> Option<usize> {
        None
    }

    /// The end-of-sequence token id, if this tokenizer defines one.
    fn eos_id(&self) -> Option<usize> {
        None
    }
}

/// A character-level tokenizer built from the distinct characters of a corpus.
///
/// Ids `0..4` are reserved for the `pad`, `unk`, `bos`, and `eos` special
/// tokens; corpus characters occupy ids `4..4 + n` in sorted order.
/// Characters not present in the corpus are encoded as `unk` and therefore do
/// not round-trip losslessly: decoding them yields `?`.
///
/// # Examples
///
/// ```
/// use rstorch::text::{CharTokenizer, Tokenizer};
///
/// let tok = CharTokenizer::from_text("hello");
/// let ids = tok.encode("hello", true)?;
/// assert_eq!(ids.first(), tok.bos_id().as_ref());
/// assert_eq!(tok.decode(&ids)?, "hello"); // bos/eos are dropped on decode
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct CharTokenizer {
    /// Distinct characters; index `i` maps to id `i + SPECIALS`.
    chars: Vec<char>,
    /// Reverse map from character to token id.
    ids: HashMap<char, usize>,
    pad_id: usize,
    unk_id: usize,
    bos_id: usize,
    eos_id: usize,
}

impl CharTokenizer {
    /// Builds a tokenizer from the distinct characters appearing in `text`.
    ///
    /// Characters are assigned ids in sorted order starting after the four
    /// reserved special-token ids (`pad`, `unk`, `bos`, `eos`).
    #[must_use]
    pub fn from_text(text: &str) -> Self {
        // Not `collect`, which buffers the whole corpus before deduplicating.
        let mut distinct = BTreeSet::new();
        for ch in text.chars() {
            distinct.insert(ch);
        }
        Self::with_distinct_chars(distinct.into_iter().collect())
    }

    /// Rebuilds a tokenizer from the [`chars`](Self::chars) of another one,
    /// without its corpus.
    ///
    /// Characters are assigned ids in the order given, starting after the four
    /// reserved special-token ids.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Tokenizer`] if a character is listed twice.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::text::CharTokenizer;
    ///
    /// let original = CharTokenizer::from_text("hello");
    /// let restored = CharTokenizer::from_chars(original.chars().to_vec())?;
    /// assert_eq!(restored.encode("hole", false)?, original.encode("hole", false)?);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn from_chars(chars: Vec<char>) -> Result<Self> {
        let mut seen = HashSet::new();
        if let Some(repeated) = chars.iter().find(|&&ch| !seen.insert(ch)) {
            return Err(Error::tokenizer(format!(
                "the vocabulary lists {repeated:?} twice"
            )));
        }
        Ok(Self::with_distinct_chars(chars))
    }

    fn with_distinct_chars(chars: Vec<char>) -> Self {
        let ids = chars
            .iter()
            .enumerate()
            .map(|(idx, &ch)| (ch, idx + SPECIALS))
            .collect();
        Self {
            chars,
            ids,
            pad_id: 0,
            unk_id: 1,
            bos_id: 2,
            eos_id: 3,
        }
    }

    /// Saves the tokenizer to a small versioned JSON file, replacing `path`
    /// atomically.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if the file cannot be written.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let chars: String = self.chars.iter().collect();
        save_vocabulary(path.as_ref(), "char", self.vocab_size(), json!(chars))
    }

    /// Loads a tokenizer written by [`save`](Self::save).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if the file cannot be read, and
    /// [`Error::Tokenizer`] if it exceeds 128 MiB, if it is not a character
    /// tokenizer file of a supported version, if a character repeats, or if the
    /// characters disagree with its recorded vocabulary size.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        load_vocabulary(
            path.as_ref(),
            "char",
            |chars: String| Self::from_chars(chars.chars().collect()),
            Self::vocab_size,
        )
    }

    /// The vocabulary in id order, without the special tokens.
    ///
    /// [`from_chars`](Self::from_chars) turns it back into a tokenizer.
    #[must_use]
    pub fn chars(&self) -> &[char] {
        &self.chars
    }

    /// The number of distinct token ids, including the four special tokens.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.chars.len() + SPECIALS
    }

    /// The padding token id.
    #[must_use]
    pub fn pad_id(&self) -> Option<usize> {
        Some(self.pad_id)
    }

    /// The unknown-token id.
    #[must_use]
    pub fn unk_id(&self) -> Option<usize> {
        Some(self.unk_id)
    }

    /// The beginning-of-sequence token id.
    #[must_use]
    pub fn bos_id(&self) -> Option<usize> {
        Some(self.bos_id)
    }

    /// The end-of-sequence token id.
    #[must_use]
    pub fn eos_id(&self) -> Option<usize> {
        Some(self.eos_id)
    }

    /// Encodes `text`, mapping unknown characters to the `unk` token.
    ///
    /// This encoder is total over Unicode text: characters absent from the
    /// vocabulary become [`unk_id`](Self::unk_id) rather than an error, so a
    /// [`Result`] is returned only for signature parity with the fallible
    /// [`Tokenizer`] trait.
    ///
    /// # Errors
    ///
    /// This inherent method never fails; it returns [`Result`] to match the
    /// [`Tokenizer`] trait surface.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<usize>> {
        let mut out =
            Vec::with_capacity(text.chars().count() + usize::from(add_special_tokens) * 2);
        if add_special_tokens {
            out.push(self.bos_id);
        }
        out.extend(
            text.chars()
                .map(|ch| self.ids.get(&ch).copied().unwrap_or(self.unk_id)),
        );
        if add_special_tokens {
            out.push(self.eos_id);
        }
        Ok(out)
    }

    /// Decodes token ids back into text.
    ///
    /// The `pad`, `bos`, and `eos` special tokens are dropped; the `unk`
    /// token decodes to `?`. Any other id must correspond to a known
    /// character.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Tokenizer`] if an id is not a
    /// special token and does not map to a character in the vocabulary. This
    /// is an error rather than a silently skipped token.
    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            if id == self.pad_id || id == self.bos_id || id == self.eos_id {
                continue;
            }
            if id == self.unk_id {
                out.push('?');
            } else if let Some(&ch) = self.chars.get(id.saturating_sub(SPECIALS)) {
                out.push(ch);
            } else {
                return Err(unknown_id(id, self.vocab_size()));
            }
        }
        Ok(out)
    }
}

impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<usize>> {
        CharTokenizer::encode(self, text, add_special_tokens)
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        CharTokenizer::decode(self, ids)
    }

    fn vocab_size(&self) -> usize {
        CharTokenizer::vocab_size(self)
    }

    fn pad_id(&self) -> Option<usize> {
        CharTokenizer::pad_id(self)
    }

    fn unk_id(&self) -> Option<usize> {
        CharTokenizer::unk_id(self)
    }

    fn bos_id(&self) -> Option<usize> {
        CharTokenizer::bos_id(self)
    }

    fn eos_id(&self) -> Option<usize> {
        CharTokenizer::eos_id(self)
    }
}

/// A byte-level byte-pair-encoding tokenizer.
///
/// The vocabulary always contains the four special tokens and the 256
/// single-byte tokens; learned merges extend it up to the requested target
/// size.
///
/// # Examples
///
/// ```
/// use rstorch::text::{BpeTokenizer, Tokenizer};
///
/// let tok = BpeTokenizer::train("hello hello hello", 260)?;
/// let ids = tok.encode("hello", false)?;
/// assert_eq!(tok.decode(&ids)?, "hello");
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// Learned merges in rank order; entry `r` merges its pair into id
    /// `SPECIALS + BYTE_BASE + r`.
    merges: Vec<(usize, usize)>,
    /// Byte content of every token, indexed by id.
    token_bytes: Vec<Vec<u8>>,
    /// The same merges, indexed for encoding.
    rules: Merges,
}

impl BpeTokenizer {
    /// Trains a BPE tokenizer over `corpus`, learning merges until the
    /// vocabulary reaches `target_vocab` or no frequent pair remains.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Tokenizer`] if `target_vocab` is smaller than the
    /// mandatory floor of 260 tokens (4 special tokens + 256 byte tokens) —
    /// a request the vocabulary cannot honor is rejected, not clamped.
    pub fn train(corpus: &str, target_vocab: usize) -> Result<Self> {
        let floor = SPECIALS + BYTE_BASE;
        if target_vocab < floor {
            return Err(Error::tokenizer(format!(
                "target vocabulary size {target_vocab} is below the minimum of {floor} \
                 ({SPECIALS} special tokens + {BYTE_BASE} byte tokens)"
            )));
        }

        let mut token_len: Vec<usize> = initial_token_bytes().iter().map(Vec::len).collect();
        let symbols = corpus.bytes().map(byte_id).collect();
        let merges = merge::learn(symbols, &mut token_len, target_vocab);
        Ok(Self::with_valid_merges(merges))
    }

    /// Rebuilds a tokenizer from the [`merges`](Self::merges) of another one,
    /// without its training corpus.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Tokenizer`] if a merge names a special token or a token
    /// that does not exist before it, if a pair is listed twice, or if the
    /// tokens would expand to more than 256 MiB of text (each merge can double
    /// the longest token, so a short malformed list could exhaust memory).
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::text::{BpeTokenizer, Tokenizer};
    ///
    /// let trained = BpeTokenizer::train("hello hello hello", 264)?;
    /// let restored = BpeTokenizer::from_merges(trained.merges().to_vec())?;
    /// assert_eq!(restored.encode("hello", true)?, trained.encode("hello", true)?);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn from_merges(merges: Vec<(usize, usize)>) -> Result<Self> {
        check_merges(&merges, MAX_MERGED_BYTES)?;
        Ok(Self::with_valid_merges(merges))
    }

    /// Builds the lookup tables for merges known to be well formed.
    fn with_valid_merges(merges: Vec<(usize, usize)>) -> Self {
        let mut token_bytes = initial_token_bytes();
        let mut rules = Merges::default();
        for &pair in &merges {
            rules.push(pair, token_bytes.len());
            token_bytes.push([&token_bytes[pair.0][..], &token_bytes[pair.1]].concat());
        }
        Self {
            merges,
            token_bytes,
            rules,
        }
    }

    /// Saves the tokenizer to a small versioned JSON file, replacing `path`
    /// atomically.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if the file cannot be written, and
    /// [`Error::Tokenizer`], leaving `path` untouched, if the tokenizer exceeds
    /// the limits of [`load`](Self::load) or [`from_merges`](Self::from_merges).
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::text::{BpeTokenizer, Tokenizer};
    ///
    /// let path = std::env::temp_dir().join(format!("bpe-{}.json", std::process::id()));
    /// let trained = BpeTokenizer::train("hello hello hello", 264)?;
    /// trained.save(&path)?;
    ///
    /// let restored = BpeTokenizer::load(&path)?;
    /// assert_eq!(restored.encode("hello", true)?, trained.encode("hello", true)?);
    /// # std::fs::remove_file(path)?;
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_within(path.as_ref(), MAX_MERGED_BYTES)
    }

    fn save_within(&self, path: &Path, max_bytes: usize) -> Result<()> {
        // Whatever `load` would reject must not replace a usable file.
        check_merges(&self.merges, max_bytes)?;
        save_vocabulary(path, "bpe", self.token_bytes.len(), json!(self.merges))
    }

    /// Loads a tokenizer written by [`save`](Self::save).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if the file cannot be read, and
    /// [`Error::Tokenizer`] if it exceeds 128 MiB or 8 million JSON entries, if
    /// it is not a BPE tokenizer file of a supported version, if its merges are
    /// rejected by [`from_merges`](Self::from_merges), or if they disagree with
    /// its recorded vocabulary size.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        load_vocabulary(path.as_ref(), "bpe", Self::from_merges, |tokenizer| {
            tokenizer.token_bytes.len()
        })
    }

    /// The learned merges in rank order.
    ///
    /// [`from_merges`](Self::from_merges) turns them back into a tokenizer.
    #[must_use]
    pub fn merges(&self) -> &[(usize, usize)] {
        &self.merges
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<usize>> {
        let mut out =
            merge::apply_learned(text.bytes().map(byte_id).collect(), &self.rules, |id| {
                self.token_bytes[id].len()
            });
        if add_special_tokens {
            out.splice(0..0, self.bos_id());
            out.extend(self.eos_id());
        }
        Ok(out)
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if Some(id) == self.pad_id() || Some(id) == self.bos_id() || Some(id) == self.eos_id() {
                continue;
            }
            let Some(piece) = self.token_bytes.get(id) else {
                return Err(unknown_id(id, self.vocab_size()));
            };
            bytes.extend_from_slice(piece);
        }
        utf8(bytes)
    }

    fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    fn pad_id(&self) -> Option<usize> {
        Some(0)
    }

    fn unk_id(&self) -> Option<usize> {
        Some(1)
    }

    fn bos_id(&self) -> Option<usize> {
        Some(2)
    }

    fn eos_id(&self) -> Option<usize> {
        Some(3)
    }
}

/// The initial per-id byte content: four specials followed by all 256 bytes.
fn initial_token_bytes() -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new(), b"?".to_vec(), Vec::new(), Vec::new()];
    out.extend((0u8..=255).map(|byte| vec![byte]));
    out
}

/// Maps a raw byte to its base token id.
fn byte_id(byte: u8) -> usize {
    SPECIALS + byte as usize
}

/// Checks that every merge joins two earlier non-special tokens, that no pair
/// repeats, and that the merged tokens hold at most `max_bytes` bytes.
fn check_merges(merges: &[(usize, usize)], max_bytes: usize) -> Result<()> {
    let mut token_len: Vec<usize> = initial_token_bytes().iter().map(Vec::len).collect();
    let mut seen = HashSet::new();
    let mut total = 0;
    for (rank, &pair) in merges.iter().enumerate() {
        let known = SPECIALS..token_len.len();
        if !known.contains(&pair.0) || !known.contains(&pair.1) {
            return Err(Error::tokenizer(format!(
                "merge {rank} joins {pair:?}, but only ids {known:?} can be merged there"
            )));
        }
        if !seen.insert(pair) {
            return Err(Error::tokenizer(format!(
                "merge {rank} repeats the pair {pair:?}"
            )));
        }
        // Each length is at most `max_bytes`, so the sums cannot overflow.
        let merged = token_len[pair.0] + token_len[pair.1];
        total += merged;
        if total > max_bytes {
            return Err(Error::tokenizer(format!(
                "merges expand to more than {max_bytes} bytes of tokens at merge {rank}"
            )));
        }
        token_len.push(merged);
    }
    Ok(())
}

/// The error for an id outside the vocabulary.
pub(super) fn unknown_id(id: usize, vocab_size: usize) -> Error {
    Error::tokenizer(format!("unknown token id {id} (vocab size {vocab_size})"))
}

/// Strict UTF-8: an invalid byte sequence is an error, never a `U+FFFD`
/// replacement.
pub(super) fn utf8(bytes: Vec<u8>) -> Result<String> {
    String::from_utf8(bytes).map_err(|err| {
        Error::tokenizer_with(
            format!(
                "decoded bytes are not valid UTF-8 at offset {}",
                err.utf8_error().valid_up_to()
            ),
            err,
        )
    })
}

/// Writes a tokenizer file: `vocab` is all the state the `kind` needs.
fn save_vocabulary(path: &Path, kind: &str, vocab_size: usize, vocab: Value) -> Result<()> {
    let file = json!({
        "format": FILE_FORMAT,
        "version": FILE_VERSION,
        "type": kind,
        "vocab_size": vocab_size,
        "vocab": vocab,
    });
    let bytes = file.to_string().into_bytes();
    check_size(path, &bytes, json_cost, MAX_FILE_BYTES, MAX_FILE_ENTRIES)?;
    write_atomic(path, &bytes)
}

/// Reads a tokenizer file written by [`save_vocabulary`] for the same `kind`.
fn load_vocabulary<V: DeserializeOwned, T>(
    path: &Path,
    kind: &str,
    build: impl FnOnce(V) -> Result<T>,
    vocab_size: impl FnOnce(&T) -> usize,
) -> Result<T> {
    let mut file = read_json(path)?;
    let invalid = |what: String| Error::tokenizer(format!("{}: {what}", path.display()));
    if file["format"] != FILE_FORMAT {
        return Err(invalid(format!("not an {FILE_FORMAT} file")));
    }
    if file["version"] != FILE_VERSION {
        return Err(invalid(format!(
            "file version {} is not supported (expected {FILE_VERSION})",
            file["version"]
        )));
    }
    if file["type"] != kind {
        return Err(invalid(format!(
            "holds a {} tokenizer, not \"{kind}\"",
            file["type"]
        )));
    }
    let vocab = serde_json::from_value(file["vocab"].take()).map_err(|err| {
        Error::tokenizer_with(format!("{}: malformed vocabulary", path.display()), err)
    })?;
    let tokenizer = build(vocab)?;
    let size = vocab_size(&tokenizer);
    if file["vocab_size"] != size {
        return Err(invalid(format!(
            "records vocabulary size {}, but its vocabulary has {size} tokens",
            file["vocab_size"]
        )));
    }
    Ok(tokenizer)
}

/// Reads a tokenizer file within the limits on its size and entries. `cost` is
/// the number of entries each byte of the file stands for.
pub(super) fn read_file(path: &Path, cost: fn(u8) -> usize) -> Result<Vec<u8>> {
    let bytes = read_capped(path, MAX_FILE_BYTES as u64).map_err(|err| match err {
        Error::Persistence { msg, .. } => {
            Error::tokenizer(format!("cannot read {}: {msg}", path.display()))
        }
        err => err,
    })?;
    check_size(path, &bytes, cost, MAX_FILE_BYTES, MAX_FILE_ENTRIES)?;
    Ok(bytes)
}

/// Every array element and object field follows a comma or the opening bracket
/// of its collection, so summing this over a file bounds what parsing it
/// allocates, however it is nested. Brackets inside strings only add to it.
fn json_cost(byte: u8) -> usize {
    match byte {
        b',' | b'[' => 1,
        b'{' => OBJECT_COST,
        _ => 0,
    }
}

/// Rejects oversized files before they are parsed.
fn check_size(
    path: &Path,
    bytes: &[u8],
    cost: fn(u8) -> usize,
    max_bytes: usize,
    max_entries: usize,
) -> Result<()> {
    let too_large = |limit: usize, unit: &str| {
        Err(Error::tokenizer(format!(
            "{}: tokenizer files are limited to {limit} {unit}",
            path.display()
        )))
    };
    if bytes.len() > max_bytes {
        return too_large(max_bytes, "bytes");
    }
    if bytes.iter().map(|&byte| cost(byte)).sum::<usize>() > max_entries {
        return too_large(max_entries, "entries");
    }
    Ok(())
}

/// Parses the JSON object in `path`.
pub(super) fn read_json(path: &Path) -> Result<Value> {
    let value: Value = serde_json::from_slice(&read_file(path, json_cost)?)
        .map_err(|err| Error::tokenizer_with(format!("{}: not valid JSON", path.display()), err))?;
    if !value.is_object() {
        return Err(Error::tokenizer(format!(
            "{}: expected a JSON object",
            path.display()
        )));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_tokenizer_round_trips_with_special_tokens() {
        let tokenizer = CharTokenizer::from_text("hello");
        let ids = tokenizer.encode("hello", true).unwrap();

        assert_eq!(tokenizer.vocab_size(), 8);
        assert_eq!(tokenizer.pad_id(), Some(0));
        assert_eq!(tokenizer.unk_id(), Some(1));
        assert_eq!(tokenizer.bos_id(), Some(2));
        assert_eq!(tokenizer.eos_id(), Some(3));
        assert_eq!(tokenizer.decode(&ids).unwrap(), "hello");
    }

    #[test]
    fn bpe_tokenizer_is_deterministic_and_round_trips_bytes() {
        let tokenizer = BpeTokenizer::train("abababab", 256 + 4 + 2).unwrap();

        assert_eq!(tokenizer.vocab_size(), 262);
        assert_eq!(
            tokenizer
                .decode(&tokenizer.encode("abab", true).unwrap())
                .unwrap(),
            "abab"
        );

        let again = BpeTokenizer::train("abababab", 256 + 4 + 2).unwrap();
        assert_eq!(tokenizer.merges(), again.merges());
    }

    #[test]
    fn tokenizer_special_tokens_default_to_none() {
        struct NoSpecials;

        impl Tokenizer for NoSpecials {
            fn encode(&self, _text: &str, _add_special_tokens: bool) -> Result<Vec<usize>> {
                Ok(Vec::new())
            }

            fn decode(&self, _ids: &[usize]) -> Result<String> {
                Ok(String::new())
            }

            fn vocab_size(&self) -> usize {
                0
            }
        }

        let tokenizer = NoSpecials;
        assert_eq!(tokenizer.pad_id(), None);
        assert_eq!(tokenizer.unk_id(), None);
        assert_eq!(tokenizer.bos_id(), None);
        assert_eq!(tokenizer.eos_id(), None);
    }

    #[test]
    fn char_unknown_char_encodes_to_unk_and_decodes_to_question_mark() {
        // Vocabulary built without 'z'; encoding 'z' yields the unk token.
        let tokenizer = CharTokenizer::from_text("abc");
        let ids = tokenizer.encode("z", false).unwrap();
        assert_eq!(ids, vec![tokenizer.unk_id]);
        assert_eq!(tokenizer.decode(&ids).unwrap(), "?");
    }

    #[test]
    fn char_decode_rejects_unknown_token_id() {
        let tokenizer = CharTokenizer::from_text("abc");
        // vocab_size is 7 (3 chars + 4 specials); id 100 is out of range.
        let err = tokenizer.decode(&[100]).unwrap_err();
        assert!(matches!(err, Error::Tokenizer { .. }));
        assert!(err.to_string().contains("unknown token id 100"));
    }

    #[test]
    fn bpe_decode_rejects_unknown_token_id() {
        let tokenizer = BpeTokenizer::train("hello world", 260).unwrap();
        let bad = tokenizer.vocab_size() + 5;
        let err = tokenizer.decode(&[bad]).unwrap_err();
        assert!(matches!(err, Error::Tokenizer { .. }));
        assert!(err.to_string().contains("unknown token id"));
    }

    #[test]
    fn bpe_decode_rejects_invalid_utf8() {
        // Train with no merges, so single-byte tokens map 1:1 to their bytes.
        let tokenizer = BpeTokenizer::train("", 260).unwrap();
        // 0xFF is never a valid standalone UTF-8 byte.
        let lone_continuation = byte_id(0xFF);
        let err = tokenizer.decode(&[lone_continuation]).unwrap_err();
        assert!(matches!(err, Error::Tokenizer { .. }));
        assert!(err.to_string().contains("not valid UTF-8"));
    }

    #[test]
    fn bpe_decode_accepts_valid_multibyte_utf8() {
        // A round trip through the byte tokenizer must preserve non-ASCII text.
        let tokenizer = BpeTokenizer::train("", 260).unwrap();
        let ids = tokenizer.encode("héllo — 世界", false).unwrap();
        assert_eq!(tokenizer.decode(&ids).unwrap(), "héllo — 世界");
    }

    #[test]
    fn bpe_train_rejects_target_vocab_below_floor() {
        let err = BpeTokenizer::train("abababab", 100).unwrap_err();
        assert!(matches!(err, Error::Tokenizer { .. }));
        let msg = err.to_string();
        assert!(msg.contains("below the minimum of 260"));
    }

    #[test]
    fn what_could_not_be_loaded_again_is_not_saved() {
        let name = format!("rstorch-unrestorable-{}.json", std::process::id());
        let path = std::env::temp_dir().join(name);
        // Merged tokens of 2 and 4 bytes.
        let tokenizer = BpeTokenizer::train("abababab", 262).unwrap();
        tokenizer.save_within(&path, 6).unwrap();
        let saved = std::fs::read(&path).unwrap();

        let error = tokenizer.save_within(&path, 5).unwrap_err();
        assert!(error.to_string().contains("more than 5 bytes"), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), saved);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn file_limits_count_every_entry_and_are_named() {
        let check = |json: &str, max_bytes, max_entries| {
            let path = Path::new("t.json");
            check_size(path, json.as_bytes(), json_cost, max_bytes, max_entries)
        };
        check("[1,2,3]", 7, 3).unwrap();
        let error = check("[1,2,3]", 6, 3).unwrap_err().to_string();
        assert!(error.contains("t.json: tokenizer files are limited to 6 bytes"));
        let error = check("[1,2,3]", 7, 2).unwrap_err().to_string();
        assert!(error.contains("limited to 2 entries"));

        // Nested single-element collections have no commas.
        check("[[[[1]]]]", 99, 4).unwrap();
        check("[[[[1]]]]", 99, 3).unwrap_err();
        let nested = r#"{"":{"":{"":1}}}"#;
        check(nested, 99, 3 * OBJECT_COST).unwrap();
        check(nested, 99, 3 * OBJECT_COST - 1).unwrap_err();
    }

    /// Endless, but of length 0 to a check of its size.
    #[cfg(unix)]
    #[test]
    fn device_files_are_refused_unread() {
        let error = CharTokenizer::load("/dev/zero").unwrap_err();
        assert!(matches!(error, Error::Tokenizer { .. }), "{error:?}");
        assert!(error.to_string().contains("not a regular file"), "{error}");
    }

    #[test]
    fn an_oversized_file_is_refused_with_the_limit() {
        let name = format!("rstorch-oversized-{}.json", std::process::id());
        let path = std::env::temp_dir().join(name);
        // Sparse, and refused by its length alone.
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(MAX_FILE_BYTES as u64 + 1).unwrap();
        let error = CharTokenizer::load(&path).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(error, Error::Tokenizer { .. }), "{error:?}");
        let error = error.to_string();
        assert!(error.contains(&MAX_FILE_BYTES.to_string()), "{error}");
        assert!(error.contains(&path.display().to_string()), "{error}");
    }

    #[test]
    fn bpe_train_accepts_exact_floor() {
        // The floor itself is valid and learns no merges.
        let tokenizer = BpeTokenizer::train("abababab", 260).unwrap();
        assert_eq!(tokenizer.vocab_size(), 260);
        assert!(tokenizer.merges().is_empty());
    }
}
