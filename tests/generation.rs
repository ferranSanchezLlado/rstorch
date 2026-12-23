//! Text generation through the public API: sampling, stopping, streaming, and
//! the cached model paths, on every device this build can reach.

use rstorch::prelude::*;

fn model(device: &Device) -> DecoderTransformer {
    let config = TransformerConfig::new(29, 12, 16, 4, 2);
    let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut Rng::seed(17)).unwrap();
    model.to_device(device).unwrap();
    model
}

fn ids(values: &[i64], batch: usize, device: &Device) -> Tensor {
    Tensor::from_vec(values.to_vec(), [batch, values.len() / batch], device).unwrap()
}

#[test]
fn greedy_generation_is_pinned() {
    let prompt = ids(&[3, 1, 4, 1, 5, 9, 2, 6], 2, &Device::Cpu);
    let mut model = model(&Device::Cpu);
    let tokens = model.generate(&prompt, 8).unwrap();
    assert_eq!(tokens.dims(), &[2, 12]);
    assert_eq!(
        tokens.to_vec::<i64>().unwrap(),
        [
            3, 1, 4, 1, 19, 17, 25, 19, 1, 15, 21, 15, //
            5, 9, 2, 6, 19, 17, 25, 19, 1, 25, 15, 4,
        ]
    );
}
