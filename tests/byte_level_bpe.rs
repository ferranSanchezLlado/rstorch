//! [`ByteLevelBpe`] against ids produced by Hugging Face `tokenizers`.
//!
//! `fixtures/byte_level_bpe` holds a tiny tokenizer and its golden ids. The
//! ignored test checks the published GPT-2 files instead; `generate.py` in that
//! directory explains how to prepare them.

use std::path::{Path, PathBuf};

use rstorch::text::{ByteLevelBpe, Tokenizer};
use rstorch::{Error, Result};
use serde_json::{Value, json};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/byte_level_bpe")
        .join(name)
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Checks every `[text, ids]` entry of a golden file, and that decoding the ids
/// gives the text back.
fn assert_matches_golden(tokenizer: &ByteLevelBpe, golden: &Path) {
    let golden: Vec<(String, Vec<usize>)> = serde_json::from_value(read_json(golden)).unwrap();
    assert!(golden.len() > 100);
    for (text, ids) in golden {
        assert_eq!(tokenizer.encode(&text, true).unwrap(), ids, "{text:?}");
        assert_eq!(tokenizer.decode(&ids).unwrap(), text);
    }
}

/// Loads `contents` through a temporary `tokenizer.json`.
fn load(name: &str, contents: &Value) -> Result<ByteLevelBpe> {
    let name = format!("rstorch-byte-level-{}-{name}", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, contents.to_string()).unwrap();
    let loaded = ByteLevelBpe::load_tokenizer_json(&path);
    std::fs::remove_file(path).unwrap();
    loaded
}

#[test]
fn ids_match_hugging_face() {
    let tokenizer = ByteLevelBpe::load_tokenizer_json(fixture("tokenizer.json")).unwrap();
    assert_matches_golden(&tokenizer, &fixture("golden.json"));

    let end = tokenizer.special_token_id("<|endoftext|>");
    assert!(end.is_some());
    assert_eq!(tokenizer.eos_id(), end);
    assert_eq!(tokenizer.bos_id(), end);
    assert_eq!(tokenizer.special_token_id("the"), None);
}

#[test]
fn a_character_cut_between_tokens_decodes_only_as_bytes() {
    let tokenizer = ByteLevelBpe::load_tokenizer_json(fixture("tokenizer.json")).unwrap();
    let mut ids = tokenizer.encode("ok 🦀", false).unwrap();
    ids.pop();
    assert!(tokenizer.decode(&ids).is_err());
    let bytes = tokenizer.decode_bytes(&ids).unwrap();
    assert_eq!(String::from_utf8_lossy(&bytes), "ok \u{fffd}");

    let unknown = tokenizer.decode(&[tokenizer.vocab_size()]).unwrap_err();
    assert!(unknown.to_string().contains("unknown token id"));
}

#[test]
fn prefix_space_applies_to_each_text_between_special_tokens() {
    let mut json = read_json(&fixture("tokenizer.json"));
    let plain = load("plain", &json).unwrap();
    json["pre_tokenizer"]["add_prefix_space"] = json!(true);
    let prefixed = load("prefixed", &json).unwrap();
    for (text, spaced) in [
        ("the", " the"),
        (" the", " the"),
        ("\nthe", " \nthe"),
        (
            "the<|endoftext|>the<|endoftext|>",
            " the<|endoftext|> the<|endoftext|>",
        ),
        ("", ""),
    ] {
        assert_eq!(
            prefixed.encode(text, false).unwrap(),
            plain.encode(spaced, false).unwrap(),
            "{text:?}"
        );
    }
}

#[test]
fn what_would_change_the_ids_is_rejected_by_name() {
    let valid = read_json(&fixture("tokenizer.json"));
    load("valid", &valid).unwrap();

    for (pointer, value, reason) in [
        ("/normalizer", json!({"type": "NFC"}), "normalizer: NFC"),
        ("/truncation", json!({"max_length": 8}), "truncation"),
        ("/pre_tokenizer", Value::Null, "pre_tokenizer: none"),
        (
            "/pre_tokenizer",
            json!({"type": "Sequence", "pretokenizers": []}),
            "pre_tokenizer: Sequence",
        ),
        ("/pre_tokenizer/use_regex", json!(false), "use_regex"),
        (
            "/post_processor",
            json!({"type": "TemplateProcessing"}),
            "post_processor: TemplateProcessing",
        ),
        (
            "/decoder",
            json!({"type": "WordPiece"}),
            "decoder: WordPiece",
        ),
        ("/model/type", json!("Unigram"), "model: Unigram"),
        ("/model/dropout", json!(0.1), "dropout = 0.1"),
        ("/model/end_of_word_suffix", json!("</w>"), "</w>"),
        ("/model/ignore_merges", json!(true), "ignore_merges"),
        ("/model/merges/0", json!(["a"]), "malformed merge"),
        ("/model/merges/0", json!(["a", "世"]), "\"a世\""),
        (
            "/model/merges/1",
            valid["model"]["merges"][0].clone(),
            "merge 1 repeats",
        ),
        ("/model/vocab/a", json!(-1), "invalid id -1"),
        ("/model/vocab/a", json!(1_u64 << 60), "not contiguous"),
        (
            "/model/vocab/a",
            valid["model"]["vocab"]["b"].clone(),
            "to two tokens",
        ),
        ("/added_tokens/0/lstrip", json!(true), "lstrip = true"),
        (
            "/added_tokens/0/id",
            json!(5),
            "disagrees with the vocabulary",
        ),
        ("/added_tokens/0/content", json!(""), "is empty"),
    ] {
        let mut changed = valid.clone();
        match changed.pointer_mut(pointer) {
            Some(slot) => *slot = value,
            None => {
                let (parent, key) = pointer.rsplit_once('/').unwrap();
                changed.pointer_mut(parent).unwrap()[key] = value;
            }
        }
        let error = load("changed", &changed).unwrap_err();
        assert!(matches!(error, Error::Tokenizer { .. }));
        assert!(error.to_string().contains(reason), "{pointer}: {error}");
    }

    let mut unknown_field = valid.clone();
    unknown_field["model"]["novelty"] = json!(1);
    let error = load("unknown", &unknown_field).unwrap_err();
    assert!(
        error.to_string().contains("model field `novelty`"),
        "{error}"
    );
}

#[test]
#[ignore = "needs the published GPT-2 files in RSTORCH_GPT2_DIR"]
fn gpt2_ids_match_hugging_face() {
    let dir = PathBuf::from(std::env::var_os("RSTORCH_GPT2_DIR").expect("RSTORCH_GPT2_DIR"));
    for tokenizer in [
        ByteLevelBpe::load_gpt2(dir.join("vocab.json"), dir.join("merges.txt")).unwrap(),
        ByteLevelBpe::load_tokenizer_json(dir.join("tokenizer.json")).unwrap(),
    ] {
        assert_eq!(tokenizer.vocab_size(), 50257);
        assert_eq!(tokenizer.eos_id(), Some(50256));
        assert_eq!(
            tokenizer.encode("Hello world", false).unwrap(),
            [15496, 995]
        );
        assert_matches_golden(&tokenizer, &dir.join("golden.json"));
    }
}
