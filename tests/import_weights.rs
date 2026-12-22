//! Weights saved by `PyTorch` must give `PyTorch`'s answers here.
//!
//! `tests/fixtures/import/generate.py` writes the models, their inputs and the
//! outputs `PyTorch` computed. The models below are independent rstorch
//! versions of the same architectures, so agreement covers both the import
//! rules and the claim that the layers share `PyTorch`'s weight layouts.

use std::path::PathBuf;

use rstorch::persist::{Limits, LoadOptions, WeightImporter, load_safetensors};
use rstorch::prelude::*;

const CPU: Device = Device::Cpu;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/import")
        .join(name)
}

/// What `PyTorch` recorded: an `input`, its `output`, and any other tensors.
fn expected(name: &str) -> impl Fn(&str) -> Tensor {
    let (tensors, _) = load_safetensors(fixture(name), &Limits::defaults()).unwrap();
    move |key| tensors[key].to_tensor(&CPU).unwrap()
}

fn assert_close(got: &Tensor, want: &Tensor) {
    assert_eq!(got.dims(), want.dims());
    let (got, want) = (got.to_vec::<f32>().unwrap(), want.to_vec::<f32>().unwrap());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-5, "element {i}: got {g}, PyTorch {w}");
    }
}

#[derive(Module)]
struct Cnn {
    conv: Conv2d,
    bn: BatchNorm2d,
    fc: Linear,
}

impl Forward for Cnn {
    type Output = Tensor;

    fn forward(&mut self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let x = self.conv.forward(x, mode)?;
        let x = self.bn.forward(&x, mode)?.relu()?;
        let x = MaxPool2d::new((2, 2)).forward(&x, mode)?;
        let batch = x.dims()[0];
        self.fc.forward(&x.reshape([batch, 4 * 3 * 3])?, mode)
    }
}

#[test]
fn a_pytorch_cnn_needs_no_transforms() {
    let mut rng = Rng::seed(0);
    let mut model = Cnn {
        conv: Conv2d::new(2, 4, (3, 3), &CPU, &mut rng)
            .unwrap()
            .with_padding((1, 1)),
        bn: BatchNorm2d::new(4, &CPU).unwrap(),
        fc: Linear::new(4 * 3 * 3, 3, &CPU, &mut rng).unwrap(),
    };
    WeightImporter::new(fixture("cnn.safetensors"))
        .ignore(|name| name.ends_with("num_batches_tracked"))
        .load_into(&mut model, &LoadOptions::strict())
        .unwrap();
    let expected = expected("cnn_expected.safetensors");
    let output = model.forward(&expected("input"), Mode::EVAL).unwrap();
    assert_close(&output, &expected("output"));
}

const WIDTH: usize = 8;

#[derive(Module)]
struct Block {
    norm1: LayerNorm,
    attention: MultiHeadAttention,
    norm2: LayerNorm,
    expand: Linear,
    contract: Linear,
}

#[derive(Module)]
struct Gpt {
    embedding: Embedding,
    blocks: Vec<Block>,
    norm: LayerNorm,
    output: Linear,
}

impl Gpt {
    fn new(rng: &mut Rng) -> Result<Gpt> {
        Ok(Gpt {
            embedding: Embedding::new(11, WIDTH, &CPU, rng)?,
            blocks: vec![Block {
                norm1: LayerNorm::new([WIDTH], &CPU)?,
                attention: MultiHeadAttention::new(WIDTH, 2, &CPU, rng)?,
                norm2: LayerNorm::new([WIDTH], &CPU)?,
                expand: Linear::new(WIDTH, 2 * WIDTH, &CPU, rng)?,
                contract: Linear::new(2 * WIDTH, WIDTH, &CPU, rng)?,
            }],
            norm: LayerNorm::new([WIDTH], &CPU)?,
            output: Linear::new(WIDTH, 11, &CPU, rng)?.without_bias(),
        })
    }
}

impl Forward for Gpt {
    type Output = Tensor;

    fn forward(&mut self, tokens: &Tensor, mode: Mode) -> Result<Tensor> {
        let mask = Tensor::causal_mask(tokens.dims()[1], &CPU)?;
        let mut x = self.embedding.forward(tokens, mode)?;
        for block in &mut self.blocks {
            let normalized = block.norm1.forward(&x, mode)?;
            x = x.add(&block.attention.attend(&normalized, Some(&mask), mode)?)?;
            let normalized = block.norm2.forward(&x, mode)?;
            let hidden = block.expand.forward(&normalized, mode)?.gelu()?;
            x = x.add(&block.contract.forward(&hidden, mode)?)?;
        }
        self.output.forward(&self.norm.forward(&x, mode)?, mode)
    }
}

#[test]
fn a_sharded_bf16_gpt2_style_checkpoint_matches_pytorch() {
    let mut model = Gpt::new(&mut Rng::seed(0)).unwrap();
    WeightImporter::new(fixture("gpt.safetensors.index.json"))
        .strip_prefix("transformer.")
        // The causal mask, stored as U8.
        .ignore(|name| name.ends_with(".attn.bias"))
        .duplicate("wte.weight", "output.weight")
        .transpose(|name| name.contains(".c_") && name.ends_with(".weight"))
        .split(0, |name| {
            let (block, leaf) = name.split_once("c_attn.")?;
            Some(
                ["q_proj", "k_proj", "v_proj"]
                    .map(|part| (format!("{block}{part}.{leaf}"), WIDTH))
                    .to_vec(),
            )
        })
        .rename(|name| {
            [
                ("wte.", "embedding."),
                ("ln_f.", "norm."),
                ("h.", "blocks."),
                ("ln_1.", "norm1."),
                ("ln_2.", "norm2."),
                ("attn.c_proj.", "attention.out_proj."),
                ("attn.", "attention."),
                ("mlp.c_fc.", "expand."),
                ("mlp.c_proj.", "contract."),
            ]
            .iter()
            .fold(name.to_owned(), |name, (from, to)| name.replace(from, to))
        })
        .cast_floats()
        .load_into(&mut model, &LoadOptions::strict())
        .unwrap();
    let expected = expected("gpt_expected.safetensors");
    let output = model.forward(&expected("input"), Mode::EVAL).unwrap();
    assert_close(&output, &expected("output"));

    // The output cannot vouch for every slice: a key bias cancels in the
    // softmax.
    let state = model.state_dict().unwrap();
    for part in ["q_proj", "k_proj", "v_proj"] {
        for leaf in ["weight", "bias"] {
            let got = &state[format!("blocks.0.attention.{part}.{leaf}").as_str()];
            let want = expected(&format!("{part}.{leaf}"));
            assert_eq!(got.dims(), want.dims(), "{part}.{leaf}");
            assert_eq!(
                got.to_vec::<f32>().unwrap(),
                want.to_vec::<f32>().unwrap(),
                "{part}.{leaf}"
            );
        }
    }
}
