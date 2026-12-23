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
    /// The model computes in `F32`, whatever float dtype the file has. Its
    /// output layer is tied to the token embedding, unless the config says
    /// otherwise or the file has an `lm_head.weight` that differs from the
    /// embedding, which is what Transformers does too.
    ///
    /// The dropout probabilities are those of the config, 0.1 in the original
    /// models, and act under a training [`Mode`](crate::nn::Mode) only. A loaded
    /// model always starts the same sequence of dropout masks. Before
    /// fine-tuning, or resuming it, start another with
    /// [`reseed_dropout`](Self::reseed_dropout).
    ///
    /// Save the model with
    /// [`save_checkpoint`](Self::save_checkpoint) to load it with
    /// [`load_checkpoint`](Self::load_checkpoint) from then on.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] if a file is missing or malformed, exceeds
    /// `limits`, or the config describes a model this type cannot represent
    /// exactly, such as another `model_type`. Every tensor must be accounted
    /// for: one that is missing, has another shape than the config implies, or
    /// has no place in the model is an error too, except for the attention mask
    /// some files include. All of that is checked before the model is built, so
    /// a config cannot ask for more memory than the file backs. Allocation
    /// errors on `device` propagate.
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

        let mut config = read_capped(&config, limits.max_metadata_bytes)
            .and_then(|json| parse_config(&json))
            .map_err(|error| in_file(&config, error))?;
        let importer = importer(&weights, &config);
        // Transformers ties only what is equal: a model may have been given
        // another output layer without its config saying so.
        if config.tied_output()
            && let Some(output) = importer.read("output.weight", limits)?
            && importer.read("token_embedding.weight", limits)? != Some(output)
        {
            config = config.with_tied_output(false);
        }
        let tied = config.tied_output();
        let importer = importer.ignore(move |path| tied && path == "output.weight");

        // Only now is it known that the file backs the sizes in the config.
        let shapes = importer.shapes(limits)?;
        let shapes = shapes.iter().map(|(path, dims)| (path.as_str(), &dims[..]));
        config
            .check_shapes(&shapes.collect())
            .map_err(|error| in_file(&weights, error))?;
        let mut model = Self::placeholder(config, device)?;
        importer.load_into(&mut model, &LoadOptions::strict().with_limits(*limits))?;
        Ok(model)
    }

    /// Download `config.json` and `model.safetensors` from `repo` into its
    /// cache, unless they are there already, and load them with
    /// [`load_gpt2`](Self::load_gpt2).
    ///
    /// The original GPT-2 is a 548 MB download, and nothing reports its
    /// progress. For that, fetch the files with
    /// [`HfRepo::get_with_progress`] and call `load_gpt2` on their directory,
    /// as `examples/gpt2.rs` does.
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

/// Say which file `error` is about.
fn in_file(path: &Path, error: Error) -> Error {
    match error {
        Error::Persistence { msg, source } => Error::Persistence {
            msg: format!("{}: {msg}", path.display()),
            source,
        },
        error => error,
    }
}

/// The rules that turn the tensors of a GPT-2 file into this crate's.
fn importer(weights: &Path, config: &TransformerConfig) -> WeightImporter<'static> {
    let width = config.embed_dim();
    WeightImporter::new(weights)
        // `GPT2LMHeadModel` saves its tensors under this prefix; the original
        // files are of the `GPT2Model` inside it.
        .strip_prefix("transformer.")
        // The causal mask.
        .ignore(|name| name.ends_with(".attn.bias") || name.ends_with(".attn.masked_bias"))
        .transpose(|name| name.contains(".c_") && name.ends_with(".weight"))
        .split(0, move |name| {
            let (block, leaf) = name.split_once("c_attn.")?;
            let pieces = ["q_proj", "k_proj", "v_proj"];
            Some(pieces.map(|q| (format!("{block}{q}.{leaf}"), width)).into())
        })
        .rename(parameter_path)
        .cast_floats()
}

/// This crate's path for the GPT-2 parameter `name`, whose `c_attn` is already
/// split.
fn parameter_path(name: &str) -> String {
    [
        ("wte.", "token_embedding."),
        ("wpe.", "position_embedding."),
        ("ln_f.", "final_norm."),
        ("lm_head.", "output."),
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
    let unsupported = |name: &str| {
        let value = &json[name];
        Error::persistence(format!(
            "`{name}` is {value}, which DecoderTransformer cannot represent"
        ))
    };
    let size = |name: &str| match field::<usize>(&json, name)? {
        Some(0) => Err(unsupported(name)),
        size => Ok(size),
    };
    let required =
        |name: &str| size(name)?.ok_or_else(|| Error::persistence(format!("no `{name}`")));
    let dropout = |name: &str| {
        let p = field(&json, name)?.unwrap_or(0.1);
        if (0.0..1.0).contains(&p) {
            Ok(p)
        } else {
            Err(unsupported(name))
        }
    };

    if field::<String>(&json, "model_type")?.is_some_and(|name| name != "gpt2") {
        return Err(unsupported("model_type"));
    }
    for (name, supported) in [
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

    let (width, heads) = (required("n_embd")?, required("n_head")?);
    if !width.is_multiple_of(heads) {
        return Err(Error::persistence(format!(
            "`n_head` is {heads}, which does not divide `n_embd`, {width}"
        )));
    }
    let positions = match size("n_ctx")? {
        Some(positions) if json["n_positions"].is_null() => positions,
        _ => required("n_positions")?,
    };
    let config = TransformerConfig::new(
        required("vocab_size")?,
        positions,
        width,
        heads,
        required("n_layer")?,
    )
    .with_attention_bias(true)
    .with_tied_output(field(&json, "tie_word_embeddings")?.unwrap_or(true))
    .with_output_bias(false)
    .with_activation(activation)
    .with_embedding_dropout(dropout("embd_pdrop")?)
    .with_attention_dropout(dropout("attn_pdrop")?)
    .with_residual_dropout(dropout("resid_pdrop")?);
    Ok(match size("n_inner")? {
        Some(hidden) => config.with_feed_forward_dim(hidden),
        None => config,
    })
}

/// The value of `name`, or `None` if it is absent or `null`.
fn field<T: DeserializeOwned>(json: &Value, name: &str) -> Result<Option<T>> {
    serde_json::from_value(json[name].clone())
        .map_err(|e| Error::persistence_with(format!("`{name}` is {}", json[name]), e))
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
            .with_output_bias(false)
            .with_activation(Activation::GeluTanh)
            .with_embedding_dropout(0.1)
            .with_attention_dropout(0.1)
            .with_residual_dropout(0.1);
        assert_eq!(parse(GPT2).unwrap(), expected);

        // Fields a variant may leave out or change.
        let variant = GPT2
            .replace(r#""n_positions": 1024,"#, r#""n_inner": 100,"#)
            .replace("gelu_new", "gelu")
            .replace(r#""n_ctx""#, r#""tie_word_embeddings": false, "n_ctx""#)
            .replace(r#""attn_pdrop": 0.1"#, r#""attn_pdrop": 0"#);
        let variant = parse(&variant).unwrap();
        let expected = expected
            .with_feed_forward_dim(100)
            .with_tied_output(false)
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
            (r#""n_embd": 768"#, r#""n_embd": 0"#, "`n_embd` is 0"),
            (r#""n_head": 12"#, r#""n_head": 5"#, "`n_head` is 5"),
            (r#""n_ctx""#, r#""n_inner": 0, "n_ctx""#, "`n_inner` is 0"),
            (
                r#""resid_pdrop": 0.1"#,
                r#""resid_pdrop": 1.0"#,
                "`resid_pdrop` is 1.0",
            ),
            (
                r#""attn_pdrop": 0.1"#,
                r#""attn_pdrop": -1"#,
                "`attn_pdrop` is -1",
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
}
