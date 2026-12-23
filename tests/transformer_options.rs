//! The options of `TransformerConfig`: each changes the model as described, and
//! none changes what a default model computes or saves.

use rstorch::models::Activation;
use rstorch::persist::{Envelope, Limits};
use rstorch::prelude::*;

const CPU: Device = Device::Cpu;

fn config() -> TransformerConfig {
    TransformerConfig::new(7, 6, 8, 2, 2)
}

fn model(config: TransformerConfig) -> DecoderTransformer {
    DecoderTransformer::new(config, &CPU, &mut Rng::seed(3)).unwrap()
}

fn ids() -> Tensor {
    Tensor::from_vec(vec![1i64, 2, 3, 4, 5, 6, 0, 1], [2, 4], &CPU).unwrap()
}

fn loss(model: &mut DecoderTransformer, mode: Mode) -> Tensor {
    let logits = model.logits(&ids(), mode).unwrap();
    let targets = ids().reshape([8]).unwrap();
    logits
        .reshape([8, 7])
        .unwrap()
        .cross_entropy(&targets)
        .unwrap()
}

/// `transformer_v1.safetensors` was saved before the options existed.
#[test]
fn a_version_1_checkpoint_is_rewritten_byte_for_byte() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/transformer_v1.safetensors"
    );
    let limits = Limits::default();
    let model = DecoderTransformer::load_checkpoint(path, &CPU, &limits).unwrap();
    let expected = TransformerConfig::new(5, 4, 4, 2, 2).with_feed_forward_dim(6);
    assert_eq!(model.config(), &expected);

    let name = format!("rstorch-transformer-v1-{}.safetensors", std::process::id());
    let copy = std::env::temp_dir().join(name);
    model.save_checkpoint(&copy, &limits).unwrap();
    let saved = std::fs::read(&copy).unwrap();
    std::fs::remove_file(&copy).unwrap();
    assert!(saved == std::fs::read(path).unwrap());
    assert!(
        Envelope::load(path, &limits)
            .unwrap()
            .section("config")
            .unwrap()
            .starts_with("version=1;")
    );
}

/// Setting an option back to its default, or dropout to zero, must not take
/// anything from the generator that the parameters are drawn from.
#[test]
fn a_model_without_dropout_leaves_the_generator_where_it_was() {
    let draw = |config| {
        let mut rng = Rng::seed(3);
        let model = DecoderTransformer::new(config, &CPU, &mut rng).unwrap();
        let weights = model.state_dict().unwrap()["output.weight"].clone();
        (weights.to_vec::<f32>().unwrap(), rng.state())
    };
    let (weights, state) = draw(config());
    assert_eq!(
        draw(config().with_residual_dropout(0.0)),
        (weights.clone(), state)
    );
    // The parameters are drawn before the dropout stream is split off.
    let with_dropout = draw(config().with_residual_dropout(0.1));
    assert_eq!(with_dropout.0, weights);
    assert_ne!(with_dropout.1, state);
}

/// One parameter serves both uses, so the optimizer sees it once and its
/// gradient is the sum of the two.
#[test]
fn a_tied_output_trains_the_embedding_through_both_uses() {
    let mut tied = model(config().with_tied_output(true));
    let state = tied.state_dict().unwrap();
    assert!(!state.keys().any(|path| path.starts_with("output")));

    // An untied model with the same weights has the two gradients apart.
    let mut untied = model(config());
    let table = state["token_embedding.weight"].clone();
    rstorch::nn::init::apply(&mut untied, |path, current| {
        Ok(match path {
            "output.weight" => table.clone(),
            "output.bias" => current.zeros_like()?,
            _ => state[path].clone(),
        })
    })
    .unwrap();
    let gradients = |model: &mut DecoderTransformer| {
        let loss = loss(model, Mode::TRAIN);
        let grads = loss.backward().unwrap();
        let mut found = std::collections::BTreeMap::new();
        model
            .for_each_param(&mut |path, param| {
                found.insert(path.to_string(), grads.wrt(param)?);
                Ok(())
            })
            .unwrap();
        (loss.item().unwrap(), found)
    };
    let (tied_loss, tied_grads) = gradients(&mut tied);
    let (untied_loss, untied_grads) = gradients(&mut untied);
    assert!((tied_loss - untied_loss).abs() < 1e-6);
    // The first loss is that of a guess, not of logits scaled by the table.
    assert!((tied_loss - 7f64.ln()).abs() < 0.5, "{tied_loss}");
    let sum = untied_grads["token_embedding.weight"]
        .add(&untied_grads["output.weight"])
        .unwrap();
    let (got, want) = (
        tied_grads["token_embedding.weight"]
            .to_vec::<f32>()
            .unwrap(),
        sum.to_vec::<f32>().unwrap(),
    );
    for (got, want) in got.iter().zip(&want) {
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }

    let mut optimizer = AdamW::new(1e-2, 0.0);
    for _ in 0..30 {
        let grads = loss(&mut tied, Mode::TRAIN).into_backward().unwrap();
        optimizer.step(&mut tied, grads).unwrap();
    }
    let trained = loss(&mut tied, Mode::EVAL).item().unwrap();
    assert!(trained < tied_loss / 2.0, "{tied_loss} -> {trained}");
}

#[test]
fn options_have_their_own_parameter_paths() {
    let mut model = model(config().with_attention_bias(true).with_tied_output(true));
    let is_bias = |path: &str| path.contains("attention.") && path.ends_with(".bias");
    assert_eq!(model.freeze(&mut { is_bias }), 2 * 4);
    let grads = loss(&mut model, Mode::TRAIN).into_backward().unwrap();
    let before = model.state_dict().unwrap();
    let mut optimizer = AdamW::new(0.1, 0.0).group(
        |path| path == "token_embedding.weight",
        |group| group.lr_scale(0.0),
    );
    optimizer.step(&mut model, grads).unwrap();
    for (path, after) in model.state_dict().unwrap() {
        let before = before[path.as_str()].to_vec::<f32>().unwrap();
        let moved = after.to_vec::<f32>().unwrap() != before;
        let trainable = !is_bias(&path) && path != "token_embedding.weight";
        assert_eq!(moved, trainable, "{path}");
    }
}

#[test]
fn the_activation_is_the_configured_one() {
    let exact = model(config()).logits(&ids(), Mode::EVAL).unwrap();
    let approximate = model(config().with_activation(Activation::GeluTanh))
        .logits(&ids(), Mode::EVAL)
        .unwrap();
    let largest = exact.sub(&approximate).unwrap().abs().unwrap();
    let largest = largest
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .fold(0.0, f32::max);
    assert!(largest > 1e-5 && largest < 1e-1, "{largest}");
}

/// Each probability drops something on its own, in training only, and the
/// masks follow from the seed.
#[test]
fn each_dropout_acts_in_training_only() {
    let logits = |config: TransformerConfig, mode: Mode| {
        let logits = model(config).logits(&ids(), mode).unwrap();
        logits.to_vec::<f32>().unwrap()
    };
    let plain = logits(config(), Mode::EVAL);
    assert_eq!(logits(config(), Mode::TRAIN), plain);
    for config in [
        config().with_embedding_dropout(0.5),
        config().with_attention_dropout(0.5),
        config().with_residual_dropout(0.5),
    ] {
        assert_eq!(logits(config.clone(), Mode::EVAL), plain, "{config:?}");
        let dropped = logits(config.clone(), Mode::TRAIN);
        assert_ne!(dropped, plain, "{config:?}");
        assert_eq!(logits(config, Mode::TRAIN), dropped);
    }
}
