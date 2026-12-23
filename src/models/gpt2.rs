//! Loading GPT-2 as Hugging Face Transformers publishes it.

use std::collections::BTreeMap;
use std::path::Path;

use serde::de::DeserializeOwned;
use serde_json::Value;

#[cfg(feature = "hub")]
use crate::data::hub::HfRepo;
use crate::device::Device;
use crate::dtype::DType;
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
    /// otherwise or the file has an `lm_head.weight` with other values than the
    /// embedding, which is what Transformers does too.
    ///
    /// The dropout probabilities are those of the config, 0.1 in the original
    /// models, and act under a training [`Mode`](crate::nn::Mode) only. A loaded
    /// model always starts the same sequence of dropout masks. Before
    /// fine-tuning, start another with
    /// [`reseed_dropout`](Self::reseed_dropout). To stop and resume the
    /// fine-tuning, save a [`TrainState`](crate::persist::TrainState), which
    /// keeps the masks going.
    ///
    /// Save the model with
    /// [`save_checkpoint`](Self::save_checkpoint) to load it with
    /// [`load_checkpoint`](Self::load_checkpoint) from then on.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] if a file is missing or malformed, exceeds
    /// `limits`, or the config describes a model this type cannot represent
    /// exactly, such as another `model_type` or attention that is not causal.
    /// Every tensor must be accounted for: one that is missing, has another
    /// shape than the config implies, is not a float, or has no place in the
    /// model is an error too, except for the causal masks some files include.
    /// All of that is checked before any tensor is read or the model is built.
    /// Allocation errors on `device` propagate.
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

        // The header has to account for the whole model before any tensor is
        // read or allocated: until then, neither the sizes in the config nor
        // the tensors in the file mean anything.
        let schema = importer.schema(limits)?;
        // The file of a tied model may have the output weight all the same.
        let has_output = schema.contains_key("output.weight");
        let stored = config
            .clone()
            .with_tied_output(config.tied_output() && !has_output);
        check_schema(&stored, &schema).map_err(|error| in_file(&weights, error))?;

        // Transformers ties only what is equal: a model may have been given
        // another output layer without its config saying so.
        if config.tied_output()
            && has_output
            && !importer.same_f32_values("output.weight", "token_embedding.weight", limits)?
        {
            config = stored;
        }
        let tied = config.tied_output();
        let importer = importer.ignore(move |path| tied && path == "output.weight");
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

/// Check that a file with these tensors holds exactly the model of `config`, in
/// any float dtypes.
fn check_schema(
    config: &TransformerConfig,
    schema: &BTreeMap<String, (DType, Vec<usize>)>,
) -> Result<()> {
    let shapes = schema
        .iter()
        .map(|(path, (_, dims))| (path.as_str(), &dims[..]));
    config.check_shapes(&shapes.collect())?;
    match schema.iter().find(|(_, (dtype, _))| !dtype.is_float()) {
        Some((path, (dtype, _))) => Err(Error::persistence(format!(
            "tensor `{path}` has dtype {dtype}, which is not a float"
        ))),
        None => Ok(()),
    }
}

/// The rules that turn the tensors of a GPT-2 file into this crate's.
fn importer(weights: &Path, config: &TransformerConfig) -> WeightImporter<'static> {
    let (width, layers) = (config.embed_dim(), config.num_layers());
    WeightImporter::new(weights)
        // `GPT2LMHeadModel` saves its tensors under this prefix; the original
        // files are of the `GPT2Model` inside it.
        .strip_prefix("transformer.")
        .ignore(move |name| is_mask(name, layers))
        .transpose(|name| name.contains(".c_") && name.ends_with(".weight"))
        .split(0, move |name| {
            let (block, leaf) = name.split_once("c_attn.")?;
            let pieces = ["q_proj", "k_proj", "v_proj"];
            Some(pieces.map(|q| (format!("{block}{q}.{leaf}"), width)).into())
        })
        .rename(parameter_path)
        .cast_floats()
}

/// Whether `name` is the causal mask of one of the `layers` layers, or the value
/// it fills with. Old versions of Transformers saved these constants.
fn is_mask(name: &str, layers: usize) -> bool {
    name.strip_prefix("h.")
        .and_then(|name| name.split_once('.'))
        .filter(|(_, leaf)| ["attn.bias", "attn.masked_bias"].contains(leaf))
        .and_then(|(layer, _)| Some((layer, layer.parse::<usize>().ok()?)))
        .is_some_and(|(text, layer)| layer < layers && text == layer.to_string())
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
///
/// Every field that changes what `GPT2LMHeadModel` computes is either
/// represented or refused here. The others are not looked at: most describe the
/// tokenizer, generation or other heads (`summary_*`), and
/// `reorder_and_upcast_attn` only changes the rounding of low precisions.
fn parse_config(json: &[u8]) -> Result<TransformerConfig> {
    let json: Value =
        serde_json::from_slice(json).map_err(|e| Error::persistence_with("not JSON", e))?;
    let unsupported = |name: &str| {
        let value = &json[name];
        Error::persistence(format!(
            "`{name}` is {value}, which DecoderTransformer cannot represent"
        ))
    };
    let required = |name: &str| match field::<usize>(&json, name)? {
        Some(0) => Err(unsupported(name)),
        Some(size) => Ok(size),
        None => Err(Error::persistence(format!("no `{name}`"))),
    };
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
        ("is_causal", true),
        ("scale_attn_weights", true),
        ("scale_attn_by_inverse_layer_idx", false),
        ("add_cross_attention", false),
    ] {
        if field(&json, name)?.is_some_and(|value: bool| value != supported) {
            return Err(unsupported(name));
        }
    }
    // Each of these changes some layers or how the weights are stored. Some
    // versions of Transformers write them empty.
    for name in ["per_layer_config", "pruned_heads", "quantization_config"] {
        let empty = match &json[name] {
            Value::Null => true,
            Value::Object(entries) => entries.is_empty(),
            _ => false,
        };
        if !empty {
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

    // `GPT2Config` has a second name for four dimensions. It assigns them after
    // the first ones, so where a file has both, the second wins.
    let present =
        |names: [&'static str; 2]| names.into_iter().find(|name| json.get(name).is_some());
    let [width_name, heads_name, layers_name] = [
        ["hidden_size", "n_embd"],
        ["num_attention_heads", "n_head"],
        ["num_hidden_layers", "n_layer"],
    ]
    .map(|names| present(names).unwrap_or(names[1]));
    // `n_ctx` was once the length of the causal mask, always the same number.
    let positions = present(["max_position_embeddings", "n_positions"]).unwrap_or("n_ctx");
    let (width, heads) = (required(width_name)?, required(heads_name)?);
    if !width.is_multiple_of(heads) {
        return Err(Error::persistence(format!(
            "`{heads_name}` is {heads}, which does not divide `{width_name}`, {width}"
        )));
    }
    let config = TransformerConfig::new(
        required("vocab_size")?,
        required(positions)?,
        width,
        heads,
        required(layers_name)?,
    )
    .with_attention_bias(true)
    .with_tied_output(field(&json, "tie_word_embeddings")?.unwrap_or(true))
    .with_output_bias(false)
    .with_activation(activation)
    .with_embedding_dropout(dropout("embd_pdrop")?)
    .with_attention_dropout(dropout("attn_pdrop")?)
    .with_residual_dropout(dropout("resid_pdrop")?);
    // The one field for which `GPT2Config` has `null` as a value.
    if json["n_inner"].is_null() {
        return Ok(config);
    }
    Ok(config.with_feed_forward_dim(required("n_inner")?))
}

/// The value of `name`, or `None` if it is absent. A `null` is a value: what
/// Transformers makes of one depends on the field and the version.
fn field<T: DeserializeOwned>(json: &Value, name: &str) -> Result<Option<T>> {
    let Some(value) = json.get(name) else {
        return Ok(None);
    };
    serde_json::from_value(value.clone())
        .map(Some)
        .map_err(|e| Error::persistence_with(format!("`{name}` is {value}"), e))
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

    /// `GPT2Config` reads these after the names they stand for.
    #[test]
    fn the_second_name_of_a_dimension_wins() {
        let both = GPT2.replace(
            r#""n_ctx": 1024"#,
            r#""hidden_size": 64, "num_attention_heads": 8, "num_hidden_layers": 3,
               "max_position_embeddings": 100"#,
        );
        let only = ["n_embd", "n_head", "n_layer", "n_positions"]
            .iter()
            .fold(both.clone(), |json, name| {
                json.replace(&format!("\"{name}\""), "\"unrelated\"")
            });
        for json in [both, only] {
            let config = parse(&json).unwrap();
            let expected = TransformerConfig::new(50257, 100, 64, 8, 3);
            assert_eq!(config.max_seq_len(), expected.max_seq_len());
            assert_eq!(config.embed_dim(), expected.embed_dim());
            assert_eq!(config.num_heads(), expected.num_heads());
            assert_eq!(config.num_layers(), expected.num_layers());
            assert_eq!(config.feed_forward_dim(), 4 * 64);
        }
    }

    #[test]
    fn only_the_masks_of_real_layers_are_ignored() {
        for (name, expected) in [
            ("h.0.attn.bias", true),
            ("h.11.attn.masked_bias", true),
            ("h.12.attn.bias", false),
            ("h.01.attn.bias", false),
            ("h.+1.attn.bias", false),
            ("h.x.attn.bias", false),
            ("h.0.attn.c_attn.bias", false),
            ("h.0.other.attn.bias", false),
            ("unexpected.attn.bias", false),
            ("attn.bias", false),
        ] {
            assert_eq!(is_mask(name, 12), expected, "{name}");
        }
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
            (r#""n_ctx""#, r#""is_causal": false, "n_ctx""#, "is_causal"),
            (r#""n_ctx""#, r#""is_causal": null, "n_ctx""#, "is_causal"),
            (
                r#""n_ctx""#,
                r#""scale_attn_weights": null, "n_ctx""#,
                "scale_attn_weights",
            ),
            (
                r#""n_ctx""#,
                r#""hidden_size": null, "n_ctx""#,
                "hidden_size",
            ),
            (
                r#""n_ctx""#,
                r#""num_attention_heads": 5, "n_ctx""#,
                "`num_attention_heads` is 5",
            ),
            (
                r#""n_ctx""#,
                r#""per_layer_config": {"0": {"n_head": 4}}, "n_ctx""#,
                "per_layer_config",
            ),
            (
                r#""n_ctx""#,
                r#""pruned_heads": {"0": [1]}, "n_ctx""#,
                "pruned_heads",
            ),
            (
                r#""n_ctx""#,
                r#""quantization_config": {"load_in_8bit": true}, "n_ctx""#,
                "quantization_config",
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
