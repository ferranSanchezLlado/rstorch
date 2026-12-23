//! GPT-2 weights saved by Hugging Face Transformers must give its answers here.
//!
//! `tests/fixtures/gpt2/generate.py` writes a tiny random GPT-2 in the two
//! forms that are published, and what Transformers computes from it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rstorch::persist::{HostTensor, Limits, load_safetensors, save_safetensors};
use rstorch::prelude::*;

#[cfg(all(feature = "metal", target_os = "macos"))]
#[path = "common/metal.rs"]
mod metal;
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[path = "common/wgpu.rs"]
mod wgpu;

const CPU: Device = Device::Cpu;
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gpt2");

fn devices() -> Vec<Device> {
    #[allow(unused_mut)]
    let mut devices = vec![CPU];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if metal::available() {
        devices.push(Device::Metal(0));
    }
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if wgpu::available() {
        devices.push(Device::Wgpu(0));
    }
    devices
}

fn read(path: impl AsRef<Path>) -> BTreeMap<String, HostTensor> {
    load_safetensors(path, &Limits::default()).unwrap().0
}

fn load(dir: impl AsRef<Path>, device: &Device) -> Result<DecoderTransformer> {
    DecoderTransformer::load_gpt2(dir, device, &Limits::default())
}

fn assert_close(got: &Tensor, want: &Tensor, tolerance: f32, context: &str) {
    assert_eq!(got.dims(), want.dims(), "{context}");
    let (got, want) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= tolerance,
            "{context}, element {i}: {g} vs {w}"
        );
    }
}

/// A directory in the shape `load_gpt2` reads, removed at the end of the test.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let name = format!("rstorch-gpt2-{tag}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(
            format!("{FIXTURES}/base/config.json"),
            dir.join("config.json"),
        )
        .unwrap();
        Scratch(dir)
    }

    fn write(&self, name: &str, tensors: &BTreeMap<String, HostTensor>) {
        save_safetensors(self.0.join(name), tensors, &Limits::default()).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn both_published_forms_match_transformers() {
    let expected = read(format!("{FIXTURES}/expected.safetensors"));
    for device in devices() {
        let expected = |name: &str| expected[name].to_tensor(&device).unwrap();
        let (tokens, logits) = (expected("tokens"), expected("logits"));
        let greedy = expected("greedy");
        for form in ["base", "lm_head"] {
            let context = format!("{form} on {device}");
            let mut model = load(format!("{FIXTURES}/{form}"), &device).unwrap();
            let full = model.logits(&tokens, Mode::EVAL).unwrap();
            assert_close(&full, &logits, 1e-5, &context);

            // The same through the cache: a prompt, then one token at a time.
            let mut cache = model.empty_cache();
            let prompt = tokens.narrow(1, 0, 5).unwrap();
            let mut step = model.prefill(&prompt, &mut cache, Mode::EVAL).unwrap();
            for position in 5..=tokens.dims()[1] {
                let want = logits.narrow(1, position - 1, 1).unwrap();
                assert_close(&step, &want, 1e-5, &format!("{context}, cached"));
                if position < tokens.dims()[1] {
                    let token = tokens.narrow(1, position, 1).unwrap();
                    step = model.logits_cached(&token, &mut cache, Mode::EVAL).unwrap();
                }
            }

            let new = greedy.dims()[1] - tokens.dims()[1];
            let generated = model.generate(&tokens, new).unwrap();
            assert_eq!(
                generated.to_vec::<i64>().unwrap(),
                greedy.to_vec::<i64>().unwrap(),
                "{context}"
            );
        }
    }
}

/// The table is used at both ends of the model, and PyTorch adds up the two
/// gradients.
#[test]
fn the_gradient_of_the_tied_table_matches_transformers() {
    let expected = read(format!("{FIXTURES}/expected.safetensors"));
    let expected = |name: &str| expected[name].to_tensor(&CPU).unwrap();
    let mut model = load(format!("{FIXTURES}/base"), &CPU).unwrap();
    let tokens = expected("tokens");
    let logits = model.logits(&tokens, Mode::EVAL.recorded()).unwrap();
    let (batch, length, vocab) = logits.dims3().unwrap();
    let count = batch * (length - 1);
    let predictions = logits.narrow(1, 0, length - 1).unwrap();
    let targets = tokens.narrow(1, 1, length - 1).unwrap();
    let loss = predictions
        .reshape([count, vocab])
        .unwrap()
        .cross_entropy(&targets.reshape([count]).unwrap())
        .unwrap();
    let grads = loss.backward().unwrap();
    let mut checked = false;
    model
        .for_each_param(&mut |path, param| {
            if path == "token_embedding.weight" {
                let want = expected("token_embedding_grad");
                assert_close(&grads.wrt(param)?, &want, 1e-6, path);
                checked = true;
            }
            Ok(())
        })
        .unwrap();
    assert!(checked);
}

#[test]
fn every_tensor_must_be_accounted_for() {
    let scratch = Scratch::new("strict");
    let complete = read(format!("{FIXTURES}/base/model.safetensors"));
    let load = || load(&scratch.0, &CPU);
    let error = || load().err().expect("the file must be refused").to_string();

    let mut tensors = complete.clone();
    let bias = tensors.remove("h.1.attn.c_attn.bias").unwrap();
    scratch.write("model.safetensors", &tensors);
    assert!(
        error().contains("missing tensor `blocks.1.attention.q_proj.bias`"),
        "{}",
        error()
    );

    tensors = complete.clone();
    tensors.insert("h.1.attn.extra".to_string(), bias);
    scratch.write("model.safetensors", &tensors);
    assert!(
        error().contains("unexpected tensor `blocks.1.attention.extra`"),
        "{}",
        error()
    );

    scratch.write("model.safetensors", &complete);
    load().unwrap();

    // The config disagrees with the file.
    let config = std::fs::read_to_string(scratch.0.join("config.json")).unwrap();
    for (field, other, mention) in [
        (
            r#""n_layer": 2"#,
            r#""n_layer": 1"#,
            "unexpected tensor `blocks.1.",
        ),
        (
            r#""n_layer": 2"#,
            r#""n_layer": 3"#,
            "missing tensor `blocks.2.",
        ),
        (
            r#""n_positions": 32"#,
            r#""n_positions": 64"#,
            "`position_embedding.weight` shape mismatch",
        ),
        (r#""n_embd": 16"#, r#""n_embd": 8"#, "cannot import tensor"),
        ("gelu_new", "relu", "config.json: `activation_function`"),
        (
            r#""n_head": 2"#,
            r#""n_head": 3"#,
            "config.json: `n_head` is 3",
        ),
    ] {
        let changed = config.replace(field, other);
        assert_ne!(changed, config);
        std::fs::write(scratch.0.join("config.json"), changed).unwrap();
        assert!(error().contains(mention), "{other}: {}", error());
    }
}

/// Transformers ties the output to the embedding only if the file has no output
/// weight or an equal one, whatever the config says.
#[test]
fn an_output_weight_of_its_own_is_not_tied() {
    let scratch = Scratch::new("untied");
    let complete = read(format!("{FIXTURES}/lm_head/model.safetensors"));
    let expected = read(format!("{FIXTURES}/expected.safetensors"));
    let expected = |name: &str| expected[name].to_tensor(&CPU).unwrap();
    let (tokens, logits) = (expected("tokens"), expected("logits"));
    let table = &complete["transformer.wte.weight"];
    let doubled = table.to_tensor(&CPU).unwrap().mul_scalar(2.0).unwrap();
    let doubled = HostTensor::from_tensor(&doubled).unwrap();
    let config = std::fs::read_to_string(scratch.0.join("config.json")).unwrap();
    let load = || load(&scratch.0, &CPU);

    for (says_tied, output, tied, scale) in [
        (true, table, true, 1.0),
        (true, &doubled, false, 2.0),
        (false, table, false, 1.0),
        (false, &doubled, false, 2.0),
    ] {
        let context = format!("config says {says_tied}, scale {scale}");
        let field = format!(r#""tie_word_embeddings": {says_tied}"#);
        let config = config.replace(r#""tie_word_embeddings": true"#, &field);
        assert!(config.contains(&field));
        std::fs::write(scratch.0.join("config.json"), config).unwrap();
        let mut tensors = complete.clone();
        tensors.insert("lm_head.weight".to_string(), output.clone());
        scratch.write("model.safetensors", &tensors);

        let model = load().unwrap();
        assert_eq!(model.config().tied_output(), tied, "{context}");
        let state = model.state_dict().unwrap();
        assert_eq!(state.contains_key("output.weight"), !tied, "{context}");
        assert!(!state.contains_key("output.bias"), "{context}");
        // The checkpoint keeps the output layer too.
        let path = scratch.0.join("checkpoint.safetensors");
        model.save_checkpoint(&path, &Limits::default()).unwrap();
        let restored = DecoderTransformer::load_checkpoint(&path, &CPU, &Limits::default());
        let want = logits.mul_scalar(scale).unwrap();
        for mut model in [model, restored.unwrap()] {
            let got = model.logits(&tokens, Mode::EVAL).unwrap();
            assert_close(&got, &want, 2e-5, &context);
        }
    }

    // A config that says untied needs the weight.
    scratch.write("model.safetensors", &complete);
    let error = load().err().unwrap().to_string();
    assert!(error.contains("missing tensor `output.weight`"), "{error}");
}

#[test]
fn half_precision_and_sharded_files_load() {
    let scratch = Scratch::new("forms");
    let half = |tensor: &HostTensor| {
        let tensor = tensor.to_tensor(&CPU).unwrap();
        HostTensor::from_tensor(&tensor.to_dtype(DType::F16).unwrap()).unwrap()
    };
    let tensors: BTreeMap<_, _> = read(format!("{FIXTURES}/lm_head/model.safetensors"))
        .into_iter()
        .map(|(name, tensor)| (name, half(&tensor)))
        .collect();
    scratch.write("model-00001-of-00001.safetensors", &tensors);
    let entries: Vec<_> = tensors
        .keys()
        .map(|name| format!(r#""{name}": "model-00001-of-00001.safetensors""#))
        .collect();
    let index = format!(r#"{{"weight_map": {{{}}}}}"#, entries.join(","));
    std::fs::write(scratch.0.join("model.safetensors.index.json"), index).unwrap();

    let expected = read(format!("{FIXTURES}/expected.safetensors"));
    let mut model = load(&scratch.0, &CPU).unwrap();
    let tokens = expected["tokens"].to_tensor(&CPU).unwrap();
    let logits = model.logits(&tokens, Mode::EVAL).unwrap();
    assert_eq!(logits.dtype(), DType::F32);
    let want = expected["logits"].to_tensor(&CPU).unwrap();
    assert_close(&logits, &want, 1e-2, "F16 file");
}

#[test]
fn a_missing_file_is_named() {
    let scratch = Scratch::new("missing");
    let error = load(&scratch.0, &CPU).err().unwrap().to_string();
    assert!(error.contains("model.safetensors"), "{error}");
    std::fs::remove_file(scratch.0.join("config.json")).unwrap();
    let error = load(&scratch.0, &CPU).err().unwrap().to_string();
    assert!(error.contains("config.json"), "{error}");
}

/// A checkpoint of this crate takes the place of the original files.
#[test]
fn a_loaded_model_round_trips_through_a_checkpoint() {
    let scratch = Scratch::new("checkpoint");
    let path = scratch.0.join("checkpoint.safetensors");
    let limits = Limits::default();
    let model = load(format!("{FIXTURES}/base"), &CPU).unwrap();
    assert_eq!(model.config().residual_dropout(), 0.1);
    model.save_checkpoint(&path, &limits).unwrap();

    let mut restored = DecoderTransformer::load_checkpoint(&path, &CPU, &limits).unwrap();
    assert_eq!(restored.config(), model.config());
    let expected = read(format!("{FIXTURES}/expected.safetensors"));
    let expected = |name: &str| expected[name].to_tensor(&CPU).unwrap();
    let logits = restored.logits(&expected("tokens"), Mode::EVAL).unwrap();
    assert_close(&logits, &expected("logits"), 1e-5, "restored");
}

/// The published 124M model, against what `generate.py --real` prints. It needs
/// 548 MB in the cache of `HfRepo`, and somewhat more than that in memory:
/// `cargo test --test gpt2 --features hub -- --ignored`.
#[cfg(feature = "hub")]
#[test]
#[ignore = "downloads 548 MB"]
fn the_published_gpt2_matches_transformers() {
    let repo = rstorch::data::hub::HfRepo::new("openai-community/gpt2").with_token("");
    let [vocab, merges] = ["vocab.json", "merges.txt"].map(|file| repo.get(file).unwrap());
    let tokenizer = ByteLevelBpe::load_gpt2(vocab, merges).unwrap();
    let limits = Limits::default();
    let mut model = DecoderTransformer::load_gpt2_from_hub(&repo, &CPU, &limits).unwrap();

    let prompt = tokenizer.encode("The capital of France is", false).unwrap();
    assert_eq!(prompt, [464, 3139, 286, 4881, 318]);
    let prompt = Tensor::index_vec(&prompt, &CPU).unwrap();
    let prompt = prompt.unsqueeze(0).unwrap();

    let logits = model.logits(&prompt, Mode::EVAL).unwrap();
    let logits = logits.to_vec::<f32>().unwrap();
    let first = [
        -36.2871f32,
        -35.0111,
        -38.0791,
        -37.7826,
        -36.6935,
        -37.7654,
        -35.6284,
        -36.0342,
    ];
    let last = [
        -108.9542f32,
        -108.9326,
        -112.5793,
        -114.4232,
        -112.6651,
        -113.343,
        -109.2276,
        -111.1745,
    ];
    let vocab = tokenizer.vocab_size();
    let last_row = &logits[4 * vocab..];
    for (got, want) in logits.iter().zip(first).chain(last_row.iter().zip(last)) {
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
    }
    let sum: f64 = last_row.iter().map(|&x| f64::from(x)).sum();
    let mean_error = (sum + 5_758_041.850_029) / vocab as f64;
    assert!(mean_error.abs() < 1e-3, "{mean_error}");

    let options = GenerateOptions::new(20).with_top_k(1);
    let rows = model.generate_with(&prompt, &options, &mut Rng::seed(0), None);
    assert_eq!(
        tokenizer.decode(&rows.unwrap()[0]).unwrap(),
        " the capital of the French Republic, and the capital of the French Republic is the \
         capital of the French"
    );
}
