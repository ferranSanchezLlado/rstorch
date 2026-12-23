//! Public API tests for the character and byte-pair tokenizers.

use rstorch::prelude::*;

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
    let ids = tokenizer.encode("abab", true).unwrap();
    assert_eq!(tokenizer.decode(&ids).unwrap(), "abab");

    let again = BpeTokenizer::train("abababab", 256 + 4 + 2).unwrap();
    assert_eq!(tokenizer.merges(), again.merges());
}

#[test]
fn tokenizer_trait_is_object_safe_and_dispatches() {
    let boxed: Box<dyn Tokenizer> = Box::new(CharTokenizer::from_text("abc"));
    let ids = boxed.encode("abc", false).unwrap();
    assert_eq!(boxed.decode(&ids).unwrap(), "abc");
    assert_eq!(boxed.vocab_size(), 7);
}

#[test]
fn tokenizer_errors_are_structured() {
    let chars = CharTokenizer::from_text("abc");
    let bpe = BpeTokenizer::train("", 260).unwrap();
    let errors = [
        chars.decode(&[100]).unwrap_err(),
        bpe.decode(&[4 + 0xFF]).unwrap_err(),
        BpeTokenizer::train("abababab", 10).unwrap_err(),
    ];

    for error in errors {
        assert!(matches!(error, Error::Tokenizer { .. }));
    }
}

/// Text mixing the cases that make pair counting subtle: overlapping runs,
/// repeated pairs, multi-byte characters, and no word boundaries at all.
fn awkward_text(rng: &mut Rng, pieces: usize) -> String {
    const PIECES: [&str; 14] = [
        "a", "aa", "aaaaa", "ab", "abab", "the ", "then", " there", "\n", "  ", "é", "日本", "🙂",
        "0101",
    ];
    (0..pieces)
        .map(|_| PIECES[rng.uniform(0.0, PIECES.len() as f64) as usize])
        .collect()
}

/// Byte-pair encoding as defined, one full scan per merge. The tokenizer must
/// produce exactly these merges and ids, however it gets there: ids are baked
/// into every model trained on them.
mod by_definition {
    use std::collections::HashMap;

    type Pair = (usize, usize);

    pub fn train(corpus: &str, target_vocab: usize) -> Vec<Pair> {
        let mut symbols: Vec<usize> = corpus.bytes().map(|b| 4 + b as usize).collect();
        let mut merges = Vec::new();
        while 260 + merges.len() < target_vocab {
            let mut counts: HashMap<Pair, usize> = HashMap::new();
            for pair in symbols.windows(2) {
                *counts.entry((pair[0], pair[1])).or_default() += 1;
            }
            // Most frequent first, then the smaller pair.
            let best = counts.into_iter().filter(|&(_, count)| count >= 2);
            let Some((pair, _)) = best.min_by_key(|&(pair, n)| (std::cmp::Reverse(n), pair)) else {
                break;
            };
            symbols = merge(&symbols, pair, 260 + merges.len());
            merges.push(pair);
        }
        merges
    }

    pub fn encode(merges: &[Pair], text: &str) -> Vec<usize> {
        let mut symbols: Vec<usize> = text.bytes().map(|b| 4 + b as usize).collect();
        for (rank, &pair) in merges.iter().enumerate() {
            symbols = merge(&symbols, pair, 260 + rank);
        }
        symbols
    }

    fn merge(symbols: &[usize], pair: Pair, merged: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < symbols.len() {
            if symbols[at..].starts_with(&[pair.0, pair.1]) {
                out.push(merged);
                at += 2;
            } else {
                out.push(symbols[at]);
                at += 1;
            }
        }
        out
    }
}

#[test]
fn bpe_merges_and_ids_are_pinned() {
    let tokenizer = BpeTokenizer::train("aaaa aaa abab the then there 日本日本", 268).unwrap();
    assert_eq!(
        tokenizer.merges(),
        [
            (101, 101),
            (36, 120),
            (108, 105),
            (261, 262),
            (101, 102),
            (155, 169),
            (160, 176),
            (234, 265),
        ]
    );
    assert_eq!(
        tokenizer.encode("aaaaa the ab 日", true).unwrap(),
        [2, 260, 260, 101, 263, 36, 264, 36, 267, 3]
    );
}

#[test]
fn bpe_matches_its_definition() {
    let mut rng = Rng::seed(7);
    for round in 0..40 {
        let corpus = awkward_text(&mut rng, 8 * round);
        let tokenizer = BpeTokenizer::train(&corpus, 260 + 4 * round).unwrap();
        let merges = by_definition::train(&corpus, 260 + 4 * round);
        assert_eq!(tokenizer.merges(), merges, "merges of {corpus:?}");

        // Few rules, many rules, and more rules than text take different paths.
        let (long, short) = (awkward_text(&mut rng, 80), awkward_text(&mut rng, 6));
        for text in [corpus, long, short] {
            assert_eq!(
                tokenizer.encode(&text, false).unwrap(),
                by_definition::encode(&merges, &text),
                "ids of {text:?}"
            );
        }
    }
}

/// A fresh path in the temp directory, removed when dropped.
struct TempFile(std::path::PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        let name = format!("rstorch-t14-{}-{name}.json", std::process::id());
        Self(std::env::temp_dir().join(name))
    }

    fn containing(name: &str, contents: &str) -> Self {
        let file = Self::new(name);
        std::fs::write(&file.0, contents).unwrap();
        file
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn saved_tokenizers_encode_and_decode_identically_without_the_corpus() {
    let mut rng = Rng::seed(3);
    let corpus = awkward_text(&mut rng, 300);
    // Characters JSON must escape, and one outside the basic plane.
    let chars = CharTokenizer::from_text(&format!("{corpus}\"\\\0\u{7f}\u{1F600}"));
    let bpe = BpeTokenizer::train(&corpus, 320).unwrap();

    let (chars_file, bpe_file) = (TempFile::new("chars"), TempFile::new("bpe"));
    chars.save(&chars_file.0).unwrap();
    bpe.save(&bpe_file.0).unwrap();
    let restored_chars = CharTokenizer::load(&chars_file.0).unwrap();
    let restored_bpe = BpeTokenizer::load(&bpe_file.0).unwrap();
    assert_eq!(restored_chars.chars(), chars.chars());
    assert_eq!(restored_bpe.merges(), bpe.merges());

    let pairs: [(&dyn Tokenizer, &dyn Tokenizer); 2] =
        [(&chars, &restored_chars), (&bpe, &restored_bpe)];
    for (original, restored) in pairs {
        assert_eq!(original.vocab_size(), restored.vocab_size());
        for text in [corpus.as_str(), "", "\"\\\0", "unseen ẞ 中"] {
            let ids = original.encode(text, true).unwrap();
            assert_eq!(restored.encode(text, true).unwrap(), ids);
            assert_eq!(
                restored.decode(&ids).unwrap(),
                original.decode(&ids).unwrap()
            );
        }
    }
}

#[test]
fn malformed_vocabularies_are_rejected() {
    let doubling = (0..80).map(|n| if n == 0 { (4, 4) } else { (259 + n, 259 + n) });
    for (merges, reason) in [
        (vec![(4, 260)], "only ids 4..260"),
        (vec![(4, 5), (260, 262)], "only ids 4..261"),
        (vec![(3, 5)], "only ids 4..260"),
        (vec![(4, usize::MAX)], "only ids 4..260"),
        (vec![(4, 5), (6, 7), (4, 5)], "merge 2 repeats"),
        (doubling.collect(), "expand to more than"),
    ] {
        let error = BpeTokenizer::from_merges(merges).unwrap_err();
        assert!(matches!(error, Error::Tokenizer { .. }));
        assert!(error.to_string().contains(reason), "{error}");
    }

    let error = CharTokenizer::from_chars(vec!['a', 'b', 'a']).unwrap_err();
    assert!(error.to_string().contains("lists 'a' twice"), "{error}");
}

#[test]
fn malformed_tokenizer_files_are_rejected() {
    let valid = r#"{"format":"rstorch-tokenizer","version":1,"type":"bpe","vocab_size":261,"vocab":[[4,5]]}"#;
    let file = TempFile::containing("valid", valid);
    assert_eq!(BpeTokenizer::load(&file.0).unwrap().merges(), [(4, 5)]);
    let error = CharTokenizer::load(&file.0).unwrap_err();
    assert!(error.to_string().contains("holds a \"bpe\" tokenizer"));

    for (from, to, reason) in [
        ("}", "", "not valid JSON"),
        (valid, "[]", "expected a JSON object"),
        (valid, "{}", "not an rstorch-tokenizer file"),
        ("\"version\":1", "\"version\":2", "file version 2"),
        ("[[4,5]]", "[[4,-5]]", "malformed vocabulary"),
        ("[[4,5]]", "[[4]]", "malformed vocabulary"),
        ("[[4,5]]", "[[4,999]]", "only ids"),
        (
            "261",
            "300",
            "records vocabulary size 300, but its vocabulary has 261",
        ),
    ] {
        let file = TempFile::containing("malformed", &valid.replace(from, to));
        let error = BpeTokenizer::load(&file.0).unwrap_err();
        assert!(matches!(error, Error::Tokenizer { .. }));
        assert!(error.to_string().contains(reason), "{error}");
    }
    let missing = BpeTokenizer::load(&TempFile::new("missing").0).unwrap_err();
    assert!(matches!(missing, Error::Io(_)));
}
