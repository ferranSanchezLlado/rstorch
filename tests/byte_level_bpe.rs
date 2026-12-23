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
}

#[test]
fn only_special_tokens_are_reported_as_special() {
    let mut json = read_json(&fixture("tokenizer.json"));
    let tokenizer = load("special", &json).unwrap();
    let end = tokenizer.token_to_id("<|endoftext|>");
    assert!(end.is_some());
    assert_eq!(tokenizer.special_token_id("<|endoftext|>"), end);
    assert_eq!((tokenizer.bos_id(), tokenizer.eos_id()), (end, end));

    // An ordinary added token, a vocabulary token, and neither.
    let ordinary = tokenizer.token_to_id("<|a|b|>").unwrap();
    assert_eq!(tokenizer.encode("<|a|b|>", false).unwrap(), [ordinary]);
    assert_eq!(tokenizer.special_token_id("<|a|b|>"), None);
    let dog = tokenizer.token_to_id("Ġdog").unwrap();
    assert_eq!(tokenizer.encode(" dog", false).unwrap(), [dog]);
    assert_eq!(tokenizer.special_token_id("Ġdog"), None);
    assert_eq!(tokenizer.token_to_id(" dog"), None);

    json["added_tokens"][0]["special"] = json!(false);
    let tokenizer = load("ordinary", &json).unwrap();
    assert_eq!(tokenizer.token_to_id("<|endoftext|>"), end);
    assert_eq!((tokenizer.bos_id(), tokenizer.eos_id()), (None, None));
    let ids = tokenizer.encode("<|endoftext|>", false).unwrap();
    assert_eq!(ids, [end.unwrap()]);
}

#[test]
fn gpt2_files_load_like_the_equivalent_tokenizer_json() {
    let mut json = read_json(&fixture("tokenizer.json"));
    json["added_tokens"].as_array_mut().unwrap().truncate(1);
    let expected = load("gpt2", &json).unwrap();

    let pid = std::process::id();
    let path = |name| std::env::temp_dir().join(format!("rstorch-gpt2-{pid}-{name}"));
    let (vocab, merges) = (path("vocab.json"), path("merges.txt"));
    let mut lines = String::from("#version: 0.2\n");
    for merge in json["model"]["merges"].as_array().unwrap() {
        let [left, right] = [0, 1].map(|side| merge[side].as_str().unwrap());
        lines += &format!("{left} {right}\n");
    }
    std::fs::write(&vocab, json["model"]["vocab"].to_string()).unwrap();
    std::fs::write(&merges, lines).unwrap();
    let tokenizer = ByteLevelBpe::load_gpt2(&vocab, &merges).unwrap();
    assert_eq!(tokenizer.vocab_size(), expected.vocab_size());
    assert_eq!(tokenizer.eos_id(), expected.eos_id());
    let text = "The dog's  end<|endoftext|>日本 Ⅻ";
    assert_eq!(
        tokenizer.encode(text, false).unwrap(),
        expected.encode(text, false).unwrap()
    );

    for incomplete in ["{}", r#"{"a":0}"#] {
        std::fs::write(&vocab, incomplete).unwrap();
        let error = ByteLevelBpe::load_gpt2(&vocab, &merges).unwrap_err();
        assert!(error.to_string().contains("no token for byte 0x00"));
    }
    std::fs::remove_file(vocab).unwrap();
    std::fs::remove_file(merges).unwrap();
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
        ("/version", json!("2.0"), "version \"2.0\""),
        ("/version", json!(1), "version 1"),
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
        ("/model/dropout", json!(""), "dropout = \"\""),
        ("/model/unk_token", json!(3), "unk_token = 3"),
        (
            "/model/continuing_subword_prefix",
            json!(false),
            "prefix = false",
        ),
        ("/decoder/trim_offsets", json!("x"), "not a boolean"),
        (
            "/added_tokens/0/special",
            Value::Null,
            "`special` is not a boolean",
        ),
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
            "to both",
        ),
        ("/added_tokens/0/lstrip", json!(true), "lstrip = true"),
        ("/added_tokens/0/id", json!(5), "declares id 5"),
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

    // Hugging Face numbers added tokens by position, whatever they declare.
    let mut swapped = valid.clone();
    swapped["added_tokens"].as_array_mut().unwrap().swap(2, 3);
    let error = load("swapped", &swapped).unwrap_err();
    assert!(
        error.to_string().contains("in the file gives it id"),
        "{error}"
    );
    let mut repeated = valid.clone();
    let tokens = repeated["added_tokens"].as_array_mut().unwrap();
    tokens.push(tokens[0].clone());
    let error = load("repeated", &repeated).unwrap_err();
    assert!(error.to_string().contains("listed twice"), "{error}");
    let mut oversized = valid.clone();
    oversized["added_tokens"][1]["content"] = json!("a".repeat((1 << 20) + 1));
    let error = load("oversized", &oversized).unwrap_err();
    assert!(error.to_string().contains("limited to 1048576 bytes"));
    let mut incomplete = valid.clone();
    incomplete["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("Z");
    let error = load("incomplete", &incomplete).unwrap_err();
    assert!(matches!(error, Error::Tokenizer { .. }));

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
