//! Byte-level BPE as used by GPT-2, read from its published files.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use serde_json::{Map, Value};
use unicode_general_category::{GeneralCategory, get_general_category};

use super::Tokenizer;
use super::merge::{self, Merges};
use super::tokenizer::{read_json, unknown_id, utf8};
use crate::{Error, Result};

/// The token GPT-2 separates documents with: its only special token, and both
/// its beginning and its end of sequence.
const END_OF_TEXT: &str = "<|endoftext|>";

/// A pretrained byte-level BPE tokenizer: GPT-2 and tokenizers built like it.
///
/// Text is split into words with GPT-2's pattern, and each word's UTF-8 bytes
/// are merged by rank. Ids come from the vocabulary file and match Hugging Face
/// `tokenizers` exactly. Every string is representable, so there is no `unk`
/// token.
///
/// Special tokens such as `<|endoftext|>` are matched whole wherever they occur
/// in the text. Strip them from untrusted input if it must not be able to end a
/// document.
///
/// Like GPT-2 itself, this tokenizer has no boundary tokens to add: `encode`
/// ignores `add_special_tokens`. [`bos_id`](Tokenizer::bos_id) and
/// [`eos_id`](Tokenizer::eos_id) both report `<|endoftext|>` when the
/// vocabulary has it as a special token.
///
/// Since `encode` never adds tokens, `decode` never drops any: special tokens
/// decode to their own text.
///
/// # Examples
///
/// ```no_run
/// use rstorch::text::{ByteLevelBpe, Tokenizer};
///
/// let tok = ByteLevelBpe::load_gpt2("gpt2/vocab.json", "gpt2/merges.txt")?;
/// let ids = tok.encode("Hello world", false)?;
/// assert_eq!(ids, [15496, 995]);
/// assert_eq!(tok.decode(&ids)?, "Hello world");
/// assert_eq!(tok.eos_id(), Some(50256));
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct ByteLevelBpe {
    /// Byte content of every token, indexed by id.
    token_bytes: Vec<Vec<u8>>,
    /// The token of each single byte, where the vocabulary has one.
    byte_ids: Vec<Option<usize>>,
    merges: Merges,
    /// Tokens matched whole in the text. Those of the first group are matched
    /// before those of the second.
    added: [Vec<(String, usize)>; 2],
    add_prefix_space: bool,
}

/// A token outside the merge vocabulary, as `tokenizer.json` declares it.
struct AddedToken {
    content: String,
    id: usize,
    /// Matched in the normalized text, after all tokens that are not.
    normalized: bool,
}

/// Text between added tokens, or the id of an added token.
enum Section<'t> {
    Text(Cow<'t, str>),
    Token(usize),
}

impl ByteLevelBpe {
    /// Loads the `vocab.json` and `merges.txt` pair published with GPT-2.
    ///
    /// `<|endoftext|>` is treated as a special token if the vocabulary has it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if a file cannot be read, and
    /// [`Error::Tokenizer`] if the vocabulary is not a dense `token -> id` map
    /// or a merge is malformed or produces a token outside the vocabulary.
    pub fn load_gpt2(vocab: impl AsRef<Path>, merges: impl AsRef<Path>) -> Result<Self> {
        let vocab = read_json(vocab.as_ref())?;
        let vocab = parse_vocab(&vocab)?;
        let merges = std::fs::read_to_string(merges)?;
        let merges = merges
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with("#version"))
            .map(parse_merge_line)
            .collect::<Result<Vec<_>>>()?;
        let special = vocab.get(END_OF_TEXT).map(|&id| AddedToken {
            content: END_OF_TEXT.to_owned(),
            id,
            normalized: true,
        });
        Self::from_parts(&vocab, &merges, special.into_iter().collect(), false)
    }

    /// Loads a Hugging Face `tokenizer.json` that describes a byte-level BPE.
    ///
    /// The supported subset is a `BPE` model with a `ByteLevel` pre-tokenizer
    /// and decoder and any number of added tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if the file cannot be read, and
    /// [`Error::Tokenizer`] if its vocabulary or merges are malformed, or if it
    /// uses a component outside that subset. Such a component would change the
    /// ids, so the error names it instead of ignoring it.
    pub fn load_tokenizer_json(path: impl AsRef<Path>) -> Result<Self> {
        let file = read_json(path.as_ref())?;
        check_keys(
            &file,
            "tokenizer.json",
            &[
                "version",
                "truncation",
                "padding",
                "added_tokens",
                "normalizer",
                "pre_tokenizer",
                "post_processor",
                "decoder",
                "model",
            ],
        )?;
        for absent in ["truncation", "padding", "normalizer"] {
            if !file[absent].is_null() {
                return Err(unsupported(absent, &file[absent]));
            }
        }

        let pre_tokenizer = &file["pre_tokenizer"];
        if pre_tokenizer["type"] != "ByteLevel" {
            return Err(unsupported("pre_tokenizer", pre_tokenizer));
        }
        check_keys(
            pre_tokenizer,
            "pre_tokenizer",
            &["type", "add_prefix_space", "trim_offsets", "use_regex"],
        )?;
        if !flag(pre_tokenizer, "use_regex", true)? {
            return Err(Error::tokenizer(
                "unsupported pre_tokenizer: ByteLevel with use_regex = false",
            ));
        }
        // A `ByteLevel` post-processor adjusts offsets, never ids.
        let post_processor = &file["post_processor"];
        if !post_processor.is_null() && post_processor["type"] != "ByteLevel" {
            return Err(unsupported("post_processor", post_processor));
        }
        if file["decoder"]["type"] != "ByteLevel" {
            return Err(unsupported("decoder", &file["decoder"]));
        }

        let model = &file["model"];
        // Files older than the `type` tag are recognized by their merges.
        if model["type"] != "BPE" && !(model["type"].is_null() && model["merges"].is_array()) {
            return Err(unsupported("model", model));
        }
        check_bpe_options(model)?;
        let vocab = parse_vocab(&model["vocab"])?;
        let merges = array(model, "merges")?
            .iter()
            .map(parse_merge)
            .collect::<Result<Vec<_>>>()?;
        let added = match &file["added_tokens"] {
            Value::Null => Vec::new(),
            _ => array(&file, "added_tokens")?
                .iter()
                .map(parse_added_token)
                .collect::<Result<Vec<_>>>()?,
        };
        let add_prefix_space = flag(pre_tokenizer, "add_prefix_space", true)?;
        let tokenizer = Self::from_parts(&vocab, &merges, added, add_prefix_space)?;
        // `unk_token` stands in for bytes without a token, so it can only be
        // ignored when there are none.
        if !model["unk_token"].is_null() && tokenizer.byte_ids.contains(&None) {
            return Err(Error::tokenizer(format!(
                "unsupported model: unk_token {} with a vocabulary that lacks some bytes",
                model["unk_token"]
            )));
        }
        Ok(tokenizer)
    }

    fn from_parts(
        vocab: &HashMap<&str, usize>,
        merge_list: &[(&str, &str)],
        added: Vec<AddedToken>,
        add_prefix_space: bool,
    ) -> Result<Self> {
        let byte_chars = byte_chars();
        let char_bytes: HashMap<char, u8> = byte_chars.iter().copied().zip(0..=255).collect();
        let bytes_of = |token: &str| -> Vec<u8> {
            token
                .chars()
                .map(|ch| char_bytes.get(&ch).copied())
                .collect::<Option<_>>()
                .unwrap_or_else(|| token.as_bytes().to_vec())
        };

        let mut by_id: HashMap<usize, Vec<u8>> = HashMap::with_capacity(vocab.len());
        for (&token, &id) in vocab {
            if by_id.insert(id, bytes_of(token)).is_some() {
                return Err(Error::tokenizer(format!(
                    "the vocabulary gives id {id} to two tokens, one of them {token:?}"
                )));
            }
        }
        let mut groups = [Vec::new(), Vec::new()];
        for AddedToken {
            content,
            id,
            normalized,
        } in added
        {
            if content.is_empty() {
                return Err(Error::tokenizer(format!("added token {id} is empty")));
            }
            let existing = vocab.get(content.as_str());
            if existing.is_some_and(|&known| known != id)
                || existing.is_none() && by_id.contains_key(&id)
            {
                return Err(Error::tokenizer(format!(
                    "added token {content:?} has id {id}, which disagrees with the vocabulary"
                )));
            }
            // In the vocabulary `é` spells the byte 0xE9, not the letter.
            if existing.is_some() && by_id[&id] != content.as_bytes() {
                return Err(Error::tokenizer(format!(
                    "added token {content:?} is also the vocabulary's spelling of other bytes"
                )));
            }
            by_id.insert(id, content.clone().into_bytes());
            groups[usize::from(normalized)].push((content, id));
        }
        // Where several tokens match at one position the longest wins.
        for group in &mut groups {
            group.sort_by_key(|(content, _)| std::cmp::Reverse(content.len()));
        }

        let token_bytes = (0..by_id.len())
            .map(|id| {
                by_id.remove(&id).ok_or_else(|| {
                    Error::tokenizer(format!("token ids are not contiguous: {id} is missing"))
                })
            })
            .collect::<Result<_>>()?;

        let mut merges = Merges::default();
        for (rank, &(left, right)) in merge_list.iter().enumerate() {
            let id_of = |token: &str| {
                vocab.get(token).copied().ok_or_else(|| {
                    Error::tokenizer(format!(
                        "merge {rank} ({left:?}, {right:?}) needs {token:?}, which is not in the \
                         vocabulary"
                    ))
                })
            };
            let merged = id_of(&format!("{left}{right}"))?;
            if !merges.push((id_of(left)?, id_of(right)?), merged) {
                return Err(Error::tokenizer(format!(
                    "merge {rank} repeats the pair ({left:?}, {right:?})"
                )));
            }
        }

        Ok(Self {
            token_bytes,
            byte_ids: byte_chars
                .iter()
                .map(|ch| vocab.get(ch.encode_utf8(&mut [0; 4]) as &str).copied())
                .collect(),
            merges,
            added: groups,
            add_prefix_space,
        })
    }

    /// The id of a special (or otherwise added) token such as `<|endoftext|>`.
    #[must_use]
    pub fn special_token_id(&self, token: &str) -> Option<usize> {
        self.added
            .iter()
            .flatten()
            .find(|(content, _)| content == token)
            .map(|&(_, id)| id)
    }

    /// Decodes token ids into the bytes they stand for.
    ///
    /// A character can span several tokens, so ids cut off mid-sequence, as a
    /// model generates them, need not be valid UTF-8. This is the lossless form
    /// to accumulate or to display with [`String::from_utf8_lossy`];
    /// [`decode`](Tokenizer::decode) rejects such ids.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Tokenizer`] if an id is outside the vocabulary.
    pub fn decode_bytes(&self, ids: &[usize]) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for &id in ids {
            let piece = self.token_bytes.get(id);
            let piece = piece.ok_or_else(|| unknown_id(id, self.vocab_size()))?;
            bytes.extend_from_slice(piece);
        }
        Ok(bytes)
    }

    /// Splits `text` around the added tokens.
    fn sections<'t>(&self, text: &'t str) -> Vec<Section<'t>> {
        let [first, second] = &self.added;
        let mut sections = Vec::new();
        split_tokens(text, first, &mut sections, |text, sections| {
            split_tokens(text, second, sections, |text, sections| {
                let text = if self.add_prefix_space && !text.starts_with(' ') {
                    Cow::Owned(format!(" {text}"))
                } else {
                    Cow::Borrowed(text)
                };
                sections.push(Section::Text(text));
            });
        });
        sections
    }

    fn encode_word(&self, word: &str) -> Result<Vec<usize>> {
        let symbols = word
            .bytes()
            .map(|byte| {
                self.byte_ids[usize::from(byte)].ok_or_else(|| {
                    Error::tokenizer(format!(
                        "the vocabulary has no token for byte {byte:#04x} of {word:?}"
                    ))
                })
            })
            .collect::<Result<_>>()?;
        Ok(merge::apply(symbols, &self.merges, |id| {
            self.token_bytes[id].len()
        }))
    }
}

impl Tokenizer for ByteLevelBpe {
    fn encode(&self, text: &str, _add_special_tokens: bool) -> Result<Vec<usize>> {
        let sections = self.sections(text);
        let mut ids = Vec::new();
        // Words repeat, so remember where in `ids` each was first encoded.
        let mut encoded: HashMap<&str, Range<usize>> = HashMap::new();
        for section in &sections {
            let mut rest = match section {
                Section::Text(text) => text.as_ref(),
                Section::Token(id) => {
                    ids.push(*id);
                    continue;
                }
            };
            while !rest.is_empty() {
                let (word, tail) = rest.split_at(word_len(rest));
                rest = tail;
                if let Some(range) = encoded.get(word) {
                    ids.extend_from_within(range.clone());
                } else {
                    let start = ids.len();
                    ids.extend(self.encode_word(word)?);
                    encoded.insert(word, start..ids.len());
                }
            }
        }
        Ok(ids)
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        utf8(self.decode_bytes(ids)?)
    }

    fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    fn bos_id(&self) -> Option<usize> {
        self.special_token_id(END_OF_TEXT)
    }

    fn eos_id(&self) -> Option<usize> {
        self.special_token_id(END_OF_TEXT)
    }
}

/// Splits `text` at every match of `tokens` (longest first), handing the
/// non-empty text between matches to `between`.
fn split_tokens<'t>(
    text: &'t str,
    tokens: &[(String, usize)],
    out: &mut Vec<Section<'t>>,
    between: impl Fn(&'t str, &mut Vec<Section<'t>>),
) {
    let mut starts = [false; 256];
    for (content, _) in tokens {
        starts[usize::from(content.as_bytes()[0])] = true;
    }
    let mut pending = 0;
    let mut at = 0;
    while at < text.len() {
        // A token starts with a whole character, so a byte match is one too.
        let found = starts[usize::from(text.as_bytes()[at])]
            .then(|| {
                tokens
                    .iter()
                    .find(|(content, _)| text.as_bytes()[at..].starts_with(content.as_bytes()))
            })
            .flatten();
        let Some((content, id)) = found else {
            at += 1;
            continue;
        };
        if pending < at {
            between(&text[pending..at], out);
        }
        out.push(Section::Token(*id));
        at += content.len();
        pending = at;
    }
    if pending < text.len() {
        between(&text[pending..], out);
    }
}

/// The character classes of GPT-2's split pattern.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    /// `\p{L}`. Narrower than [`char::is_alphabetic`], which also accepts
    /// combining marks and letter-like numbers.
    Letter,
    /// `\p{N}`.
    Number,
    /// `\s`.
    Space,
    Other,
}

impl Class {
    fn of(ch: char) -> Self {
        use GeneralCategory as C;
        if ch.is_whitespace() {
            return Self::Space;
        }
        match get_general_category(ch) {
            C::UppercaseLetter
            | C::LowercaseLetter
            | C::TitlecaseLetter
            | C::ModifierLetter
            | C::OtherLetter => Self::Letter,
            C::DecimalNumber | C::LetterNumber | C::OtherNumber => Self::Number,
            _ => Self::Other,
        }
    }
}

/// Byte length of the first match of GPT-2's split pattern in non-empty `text`:
///
/// ```text
/// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
/// ```
///
/// Alternatives are tried in order, and every character falls in one of them,
/// so successive matches cover the text without gaps.
fn word_len(text: &str) -> usize {
    for contraction in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
        if text.starts_with(contraction) {
            return contraction.len();
        }
    }

    let run_len = |text: &str, class| text.find(|ch| Class::of(ch) != class).unwrap_or(text.len());
    let word = text.strip_prefix(' ').unwrap_or(text);
    let class = word.chars().next().map_or(Class::Space, Class::of);
    if class != Class::Space {
        return text.len() - word.len() + run_len(word, class);
    }

    // `\s+(?!\S)`: whitespace before a word leaves its last character to that
    // word, unless it is the only one.
    let run = run_len(text, Class::Space);
    let last = text[..run].chars().next_back().map_or(0, char::len_utf8);
    if run == text.len() || run == last {
        run
    } else {
        run - last
    }
}

/// The printable character GPT-2's vocabulary spells each byte with.
///
/// Printable Latin-1 bytes stand for themselves; the rest take the code points
/// from U+0100 up, in order.
fn byte_chars() -> Vec<char> {
    let mut substitutes = '\u{100}'..;
    (0..=255u8)
        .map(|byte| match byte {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => Some(char::from(byte)),
            _ => substitutes.next(),
        })
        .map(|ch| ch.expect("the range outlasts 256 bytes"))
        .collect()
}

fn parse_vocab(vocab: &Value) -> Result<HashMap<&str, usize>> {
    let entries = vocab
        .as_object()
        .ok_or_else(|| Error::tokenizer("the vocabulary is not a JSON object"))?;
    entries
        .iter()
        .map(|(token, id)| Ok((token.as_str(), parse_id(token, id)?)))
        .collect()
}

fn parse_id(token: &str, id: &Value) -> Result<usize> {
    id.as_u64()
        .and_then(|id| usize::try_from(id).ok())
        .ok_or_else(|| Error::tokenizer(format!("token {token:?} has the invalid id {id}")))
}

/// Parses one merge of `tokenizer.json`: `["a", "b"]`, or `"a b"` in old files.
fn parse_merge(merge: &Value) -> Result<(&str, &str)> {
    if let Some(line) = merge.as_str() {
        return parse_merge_line(line);
    }
    match merge.as_array().map(Vec::as_slice) {
        Some([Value::String(left), Value::String(right)]) => Ok((left, right)),
        _ => Err(Error::tokenizer(format!("malformed merge {merge}"))),
    }
}

fn parse_merge_line(line: &str) -> Result<(&str, &str)> {
    line.split_once(' ')
        .filter(|(left, right)| !left.is_empty() && !right.is_empty() && !right.contains(' '))
        .ok_or_else(|| Error::tokenizer(format!("malformed merge {line:?}")))
}

fn parse_added_token(token: &Value) -> Result<AddedToken> {
    check_keys(
        token,
        "added token",
        &[
            "id",
            "content",
            "single_word",
            "lstrip",
            "rstrip",
            "normalized",
            "special",
        ],
    )?;
    let content = token["content"]
        .as_str()
        .ok_or_else(|| Error::tokenizer(format!("added token {token} has no content")))?;
    for option in ["single_word", "lstrip", "rstrip"] {
        if flag(token, option, false)? {
            return Err(Error::tokenizer(format!(
                "unsupported added token {content:?}: {option} = true"
            )));
        }
    }
    Ok(AddedToken {
        content: content.to_owned(),
        id: parse_id(content, &token["id"])?,
        normalized: flag(token, "normalized", true)?,
    })
}

/// Rejects BPE options that would change the ids.
fn check_bpe_options(model: &Value) -> Result<()> {
    check_keys(
        model,
        "model",
        &[
            "type",
            "dropout",
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "fuse_unk",
            "byte_fallback",
            "ignore_merges",
            "vocab",
            "merges",
        ],
    )?;
    let inert = |option: &str| match &model[option] {
        Value::Null | Value::Bool(false) => true,
        Value::String(affix) => affix.is_empty(),
        Value::Number(dropout) => dropout.as_f64() == Some(0.0),
        _ => false,
    };
    for option in [
        "dropout",
        "continuing_subword_prefix",
        "end_of_word_suffix",
        "byte_fallback",
        "ignore_merges",
    ] {
        if !inert(option) {
            return Err(Error::tokenizer(format!(
                "unsupported model: BPE with {option} = {}",
                model[option]
            )));
        }
    }
    Ok(())
}

/// Rejects fields this reader does not know, since they may change the ids.
fn check_keys(object: &Value, what: &str, known: &[&str]) -> Result<()> {
    let unknown = object
        .as_object()
        .and_then(|fields: &Map<_, _>| fields.keys().find(|key| !known.contains(&key.as_str())));
    match unknown {
        Some(key) => Err(Error::tokenizer(format!(
            "unsupported {what} field `{key}`"
        ))),
        None => Ok(()),
    }
}

fn array<'v>(object: &'v Value, key: &str) -> Result<&'v Vec<Value>> {
    object[key]
        .as_array()
        .ok_or_else(|| Error::tokenizer(format!("`{key}` is not a list")))
}

fn flag(object: &Value, key: &str, default: bool) -> Result<bool> {
    match &object[key] {
        Value::Null => Ok(default),
        Value::Bool(value) => Ok(*value),
        other => Err(Error::tokenizer(format!(
            "`{key}` is not a boolean: {other}"
        ))),
    }
}

fn unsupported(component: &str, found: &Value) -> Error {
    let kind = match &found["type"] {
        Value::String(kind) => kind.clone(),
        _ if found.is_null() => "none".to_owned(),
        _ => found.to_string(),
    };
    Error::tokenizer(format!(
        "unsupported {component}: {kind} (only byte-level BPE tokenizers can be loaded)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The split pattern is defined over one Unicode version's categories, and
    /// a code point changing class changes ids. These totals are Unicode 16,
    /// as in Hugging Face `tokenizers` 0.23; a dependency update that moves
    /// them must be checked against the reference again.
    #[test]
    fn character_classes_are_those_of_unicode_16() {
        let mut counts = [0; 4];
        for ch in '\0'..=char::MAX {
            counts[Class::of(ch) as usize] += 1;
        }
        // Letters, numbers, whitespace, everything else.
        assert_eq!(counts, [141_028, 1_911, 25, 969_100]);
    }

    #[test]
    fn words_follow_the_gpt2_pattern() {
        let words = |mut text: &str| {
            let mut words = Vec::new();
            while !text.is_empty() {
                let (word, rest) = text.split_at(word_len(text));
                words.push(word.to_owned());
                text = rest;
            }
            words.join("|")
        };
        for (text, expected) in [
            ("I'll don't 'tis CAN'T", "I|'ll| don|'t| '|tis| CAN|'|T"),
            ("  two   spaces  ", " | two|  | spaces|  "),
            ("a\n\n b\t c", "a|\n\n| b|\t| c"),
            ("x\n\ny", "x|\n|\n|y"),
            // The optional leading space is U+0020 only.
            ("a\u{a0}b \u{a0} c", "a|\u{a0}|b| \u{a0}| c"),
            // Marks are not letters; Roman numerals and superscripts are numbers.
            ("e\u{301}a Ⅻx² 3१", "e|\u{301}|a| Ⅻ|x|²| 3१"),
            ("hi👩‍👩‍👧!? ok", "hi|👩‍👩‍👧!?| ok"),
        ] {
            assert_eq!(words(text), expected, "{text:?}");
        }
    }
}
