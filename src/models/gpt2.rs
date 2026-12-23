//! Loading GPT-2 as Hugging Face Transformers publishes it.

use std::path::Path;

use serde::de::DeserializeOwned;
use serde_json::Value;

#[cfg(feature = "hub")]
use crate::data::hub::HfRepo;
use crate::device::Device;
use crate::error::{Error, Result};
use crate::models::transformer::{Activation, DecoderTransformer, TransformerConfig};
use crate::nn::LayerNorm;
use crate::persist::safetensors_io::read_capped;
use crate::persist::{Limits, LoadOptions, WeightImporter};

impl DecoderTransformer {
    /// Load a GPT-2 model that Hugging Face Transformers saved: the original
    /// ones (`openai-community/gpt2` to `gpt2-xl`), `distilbert/distilgpt2`, or
    /// a fine-tuned `GPT2LMHeadModel`.
    ///
    /// `dir` holds a `config.json` and either a `model.safetensors` or the
    /// `model.safetensors.index.json` of a sharded set. The tokenizer next to
    /// them loads with
    /// [`ByteLevelBpe::load_gpt2`](crate::text::ByteLevelBpe::load_gpt2).
    ///
    /// The model computes in `F32`, whatever float dtype the file has. It
    /// keeps the dropout probabilities of its config, which act under a
    /// training [`Mode`](crate::nn::Mode) only. Save it with
    /// [`save_checkpoint`](Self::save_checkpoint) to load it with
    /// [`load_checkpoint`](Self::load_checkpoint) from then on.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] if a file is missing or malformed, exceeds
    /// `limits`, or the config describes a model this type cannot represent
    /// exactly, such as another `model_type` or an output layer that is not
    /// tied. Every tensor must be accounted for: one that is missing, has
    /// another shape than the config implies, or has no place in the model is
    /// an error too, except for the attention mask some files include and a copy
    /// of the tied output weight. Allocation errors on `device` propagate.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use rstorch::models::{DecoderTransformer, GenerateOptions};
    /// use rstorch::persist::Limits;
    /// use rstorch::text::{ByteLevelBpe, Tokenizer};
    /// use rstorch::{Device, Rng, Tensor};
    ///
    /// let device = Device::best_available();
    /// let mut model = DecoderTransformer::load_gpt2("gpt2", &device, &Limits::default())?;
    /// let tokenizer = ByteLevelBpe::load_gpt2("gpt2/vocab.json", "gpt2/merges.txt")?;
    ///
    /// let prompt = tokenizer.encode("The answer is", false)?;
    /// let prompt = Tensor::index_vec(&prompt, &device)?.unsqueeze(0)?;
    /// let options = GenerateOptions::new(20).with_top_k(50);
    /// let rows = model.generate_with(&prompt, &options, &mut Rng::seed(0), None)?;
    /// let text = tokenizer.decode_bytes(&rows[0])?;
    /// println!("The answer is{}", String::from_utf8_lossy(&text));
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn load_gpt2(dir: impl AsRef<Path>, device: &Device, limits: &Limits) -> Result<Self> {
        let file = |name: &str| {
            let path = dir.as_ref().join(name);
            if path.is_file() {
                return Ok(path);
            }
            Err(Error::persistence(format!(
                "no file {}: loading GPT-2 needs `config.json` and `model.safetensors`",
                path.display()
            )))
        };
        let config = file("config.json")?;
        let weights = file("model.safetensors")
            .or_else(|error| file("model.safetensors.index.json").map_err(|_| error))?;

        let config = read_capped(&config, limits.max_metadata_bytes)
            .and_then(|json| parse_config(&json))
            .and_then(|parsed| check_size(&parsed, limits).map(|()| parsed))
            .map_err(|error| match error {
                Error::Persistence { msg, source } => Error::Persistence {
                    msg: format!("{}: {msg}", config.display()),
                    source,
                },
                error => error,
            })?;
        let mut model = Self::placeholder(config, device)?;
        let width = model.config().embed_dim();
        WeightImporter::new(weights)
            // `GPT2LMHeadModel` saves its tensors under this prefix; the
            // original files are of the `GPT2Model` inside it.
            .strip_prefix("transformer.")
            .ignore(|name| {
                name.ends_with(".attn.bias")
                    || name.ends_with(".attn.masked_bias")
                    || name == "lm_head.weight"
            })
            .transpose(|name| name.contains(".c_") && name.ends_with(".weight"))
            .split(0, |name| {
                let (block, leaf) = name.split_once("c_attn.")?;
                let pieces = ["q_proj", "k_proj", "v_proj"];
                Some(pieces.map(|q| (format!("{block}{q}.{leaf}"), width)).into())
            })
            .rename(parameter_path)
            .cast_floats()
            .load_into(&mut model, &LoadOptions::strict().with_limits(*limits))?;
        Ok(model)
    }

    /// Download `config.json` and `model.safetensors` from `repo` into its
    /// cache, unless they are there already, and load them with
    /// [`load_gpt2`](Self::load_gpt2).
    ///
    /// # Errors
    ///
    /// As [`HfRepo::get`] and [`load_gpt2`](Self::load_gpt2).
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use rstorch::Device;
    /// use rstorch::data::hub::HfRepo;
    /// use rstorch::models::DecoderTransformer;
    /// use rstorch::persist::Limits;
    ///
    /// let repo = HfRepo::new("openai-community/gpt2"); // a 548 MB download
    /// let device = Device::best_available();
    /// let model = DecoderTransformer::load_gpt2_from_hub(&repo, &device, &Limits::default())?;
    /// assert_eq!(model.config().num_layers(), 12);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    #[cfg(feature = "hub")]
    pub fn load_gpt2_from_hub(repo: &HfRepo, device: &Device, limits: &Limits) -> Result<Self> {
        let config = repo.get("config.json")?;
        repo.get("model.safetensors")?;
        Self::load_gpt2(config.parent().unwrap_or(Path::new("")), device, limits)
    }
}

/// This crate's path for the GPT-2 parameter `name`, whose `c_attn` is already
/// split.
fn parameter_path(name: &str) -> String {
    [
        ("wte.", "token_embedding."),
        ("wpe.", "position_embedding."),
        ("ln_f.", "final_norm."),
        ("h.", "blocks."),
    ]
    .iter()
    .find_map(|(from, to)| Some(format!("{to}{}", name.strip_prefix(from)?)))
    .unwrap_or_else(|| name.to_owned())
    .replace(".ln_1.", ".norm1.")
    .replace(".ln_2.", ".norm2.")
    .replace(".attn.c_proj.", ".attention.out_proj.")
    .replace(".attn.", ".attention.")
    .replace(".mlp.c_fc.", ".feed_forward1.")
    .replace(".mlp.c_proj.", ".feed_forward2.")
}

/// Turn a Transformers `GPT2Config` into this crate's, or refuse it.
///
/// Absent options have the defaults of `GPT2Config`. The dimensions have
/// defaults there as well, but a file without them is not a GPT-2 config.
fn parse_config(json: &[u8]) -> Result<TransformerConfig> {
    let json: Value =
        serde_json::from_slice(json).map_err(|e| Error::persistence_with("not JSON", e))?;
    let required = |name: &str, value: Option<usize>| {
        value.ok_or_else(|| Error::persistence(format!("no `{name}`")))
    };
    let unsupported = |name: &str| {
        let value = &json[name];
        Error::persistence(format!(
            "`{name}` is {value}, which DecoderTransformer cannot represent"
        ))
    };

    if field::<String>(&json, "model_type")?.is_some_and(|name| name != "gpt2") {
        return Err(unsupported("model_type"));
    }
    for (name, supported) in [
        ("tie_word_embeddings", true),
        ("scale_attn_weights", true),
        ("scale_attn_by_inverse_layer_idx", false),
        ("add_cross_attention", false),
    ] {
        if field(&json, name)?.is_some_and(|value: bool| value != supported) {
            return Err(unsupported(name));
        }
    }
    const EPSILON: &str = "layer_norm_epsilon";
    if field(&json, EPSILON)?.is_some_and(|eps: f64| eps != LayerNorm::DEFAULT_EPS) {
        return Err(unsupported(EPSILON));
    }
    const ACTIVATION: &str = "activation_function";
    let activation = match field::<String>(&json, ACTIVATION)?.as_deref() {
        None | Some("gelu_new" | "gelu_pytorch_tanh") => Activation::GeluTanh,
        Some("gelu") => Activation::Gelu,
        Some(_) => return Err(unsupported(ACTIVATION)),
    };

    let positions = match field(&json, "n_positions")? {
        Some(positions) => Some(positions),
        None => field(&json, "n_ctx")?,
    };
    let config = TransformerConfig::new(
        required("vocab_size", field(&json, "vocab_size")?)?,
        required("n_positions", positions)?,
        required("n_embd", field(&json, "n_embd")?)?,
        required("n_head", field(&json, "n_head")?)?,
        required("n_layer", field(&json, "n_layer")?)?,
    )
    .with_attention_bias(true)
    .with_tied_output(true)
    .with_activation(activation)
    .with_embedding_dropout(field(&json, "embd_pdrop")?.unwrap_or(0.1))
    .with_attention_dropout(field(&json, "attn_pdrop")?.unwrap_or(0.1))
    .with_residual_dropout(field(&json, "resid_pdrop")?.unwrap_or(0.1));
    Ok(match field(&json, "n_inner")? {
        Some(hidden) => config.with_feed_forward_dim(hidden),
        None => config,
    })
}

/// The value of `name`, or `None` if it is absent or `null`.
fn field<T: DeserializeOwned>(json: &Value, name: &str) -> Result<Option<T>> {
    serde_json::from_value(json[name].clone())
        .map_err(|e| Error::persistence_with(format!("`{name}` is {}", json[name]), e))
}

/// Refuse a config that no file within `limits` can hold the weights of.
///
/// The importer compares every shape with the file, but it needs a model to
/// compare with, and this is what bounds the size of that one.
fn check_size(config: &TransformerConfig, limits: &Limits) -> Result<()> {
    let [width, hidden, layers, rows] = [
        config.embed_dim(),
        config.feed_forward_dim(),
        config.num_layers(),
        config.vocab_size().saturating_add(config.max_seq_len()),
    ]
    .map(|n| n as u64);
    let per_layer = width
        .saturating_mul(4)
        .saturating_add(hidden.saturating_mul(2))
        .saturating_mul(width);
    let elements = layers
        .saturating_mul(per_layer)
        .saturating_add(rows.saturating_mul(width));
    // Two bytes is the smallest float.
    if layers > limits.max_records || elements > limits.max_total_bytes / 2 {
        return Err(Error::persistence(format!(
            "a model of {layers} layers and {elements} weights does not fit in the reader limits"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `config.json` of `openai-community/gpt2`, less the fields that do
    /// not describe the architecture.
    const GPT2: &str = r#"{
        "activation_function": "gelu_new", "architectures": ["GPT2LMHeadModel"],
        "attn_pdrop": 0.1, "embd_pdrop": 0.1, "initializer_range": 0.02,
        "layer_norm_epsilon": 1e-05, "model_type": "gpt2", "n_ctx": 1024,
        "n_embd": 768, "n_head": 12, "n_layer": 12, "n_positions": 1024,
        "resid_pdrop": 0.1, "vocab_size": 50257
    }"#;

    fn parse(json: &str) -> Result<TransformerConfig> {
        parse_config(json.as_bytes())
    }

    #[test]
    fn the_config_of_gpt2_is_understood() {
        let expected = TransformerConfig::new(50257, 1024, 768, 12, 12)
            .with_attention_bias(true)
            .with_tied_output(true)
            .with_activation(Activation::GeluTanh)
            .with_embedding_dropout(0.1)
            .with_attention_dropout(0.1)
            .with_residual_dropout(0.1);
        assert_eq!(parse(GPT2).unwrap(), expected);
        check_size(&expected, &Limits::default()).unwrap();

        // Fields a variant may leave out or change.
        let variant = GPT2
            .replace(r#""n_positions": 1024,"#, r#""n_inner": 100,"#)
            .replace("gelu_new", "gelu")
            .replace(r#""attn_pdrop": 0.1"#, r#""attn_pdrop": 0"#);
        let variant = parse(&variant).unwrap();
        let expected = expected
            .with_feed_forward_dim(100)
            .with_activation(Activation::Gelu)
            .with_attention_dropout(0.0);
        assert_eq!(variant, expected);
        let null = GPT2.replace(r#""n_ctx": 1024"#, r#""n_inner": null"#);
        assert_eq!(parse(&null).unwrap().feed_forward_dim(), 4 * 768);
    }

    #[test]
    fn a_config_that_cannot_be_represented_is_refused() {
        for (from, to, mention) in [
            (r#""gpt2""#, r#""llama""#, "model_type"),
            ("gelu_new", "relu", "activation_function"),
            ("1e-05", "1e-06", "layer_norm_epsilon"),
            (r#""n_layer": 12,"#, "", "n_layer"),
            (r#""n_layer": 12"#, r#""n_layer": -1"#, "n_layer"),
            (
                r#""n_ctx""#,
                r#""tie_word_embeddings": false, "n_ctx""#,
                "tie_word",
            ),
            (
                r#""n_ctx""#,
                r#""scale_attn_weights": false, "n_ctx""#,
                "scale_attn_weights",
            ),
            (
                r#""n_ctx""#,
                r#""scale_attn_by_inverse_layer_idx": true, "n_ctx""#,
                "inverse_layer",
            ),
            (
                r#""n_ctx""#,
                r#""add_cross_attention": true, "n_ctx""#,
                "cross_attention",
            ),
            ("{", "", "JSON"),
        ] {
            let json = GPT2.replacen(from, to, 1);
            assert_ne!(json, GPT2);
            let error = parse(&json).unwrap_err();
            assert!(matches!(error, Error::Persistence { .. }), "{error}");
            assert!(error.to_string().contains(mention), "{mention}: {error}");
        }
    }

    #[test]
    fn a_config_no_file_could_back_is_refused_before_construction() {
        const HUGE: usize = usize::MAX;
        let config = parse(GPT2).unwrap();
        for config in [
            config.clone().with_vocab_size(HUGE),
            config.clone().with_max_seq_len(HUGE),
            config.clone().with_feed_forward_dim(1 << 40),
            config.clone().with_embed_dim(HUGE),
            config.clone().with_num_layers(HUGE),
            TransformerConfig::new(1, 1, 1, 1, 2_000_000),
        ] {
            assert!(
                check_size(&config, &Limits::default()).is_err(),
                "{config:?}"
            );
        }
    }
}
