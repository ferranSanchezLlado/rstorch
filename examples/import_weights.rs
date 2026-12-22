//! Load weights that `PyTorch` saved, and check the answers match.
//!
//! `cnn.safetensors` is the `state_dict` of a small convolutional network,
//! written by `safetensors.torch.save_file`. The model below declares the same
//! field names, so the only rule needed is to skip a counter that `PyTorch`'s
//! batch norm keeps and this crate does not. See
//! [`WeightImporter`](rstorch::persist::WeightImporter) for renaming,
//! transposing, splitting, and casting. Run it with
//! `cargo run --example import_weights`.

use rstorch::persist::{Limits, LoadOptions, WeightImporter, load_safetensors};
use rstorch::prelude::*;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/import");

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
        let x = self
            .bn
            .forward(&x, mode)?
            .relu()?
            .max_pool2d((2, 2), (2, 2), (0, 0))?;
        let batch = x.dims()[0];
        self.fc.forward(&x.reshape([batch, 4 * 3 * 3])?, mode)
    }
}

fn main() -> Result<()> {
    let device = Device::Cpu;
    let mut rng = Rng::seed(0);
    let mut model = Cnn {
        conv: Conv2d::new(2, 4, (3, 3), &device, &mut rng)?.with_padding((1, 1)),
        bn: BatchNorm2d::new(4, &device)?,
        fc: Linear::new(4 * 3 * 3, 3, &device, &mut rng)?,
    };

    let report = WeightImporter::new(format!("{FIXTURES}/cnn.safetensors"))
        .ignore(|name| name.ends_with("num_batches_tracked"))
        .load_into(&mut model, &LoadOptions::strict())?;
    println!("loaded {:?}", report.loaded);

    let (recorded, _) = load_safetensors(
        format!("{FIXTURES}/cnn_expected.safetensors"),
        &Limits::defaults(),
    )?;
    let input = recorded["input"].to_tensor(&device)?;
    println!(
        "rstorch {:?}",
        model.forward(&input, Mode::EVAL)?.to_vec::<f32>()?
    );
    println!(
        "PyTorch {:?}",
        recorded["output"].to_tensor(&device)?.to_vec::<f32>()?
    );
    Ok(())
}
