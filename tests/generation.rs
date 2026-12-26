//! Text generation through the public API: sampling, stopping, streaming, and
//! the cached model paths, on every device this build can reach.

use std::ops::ControlFlow;

use rstorch::prelude::*;

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[path = "common/cuda.rs"]
mod cuda;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[path = "common/metal.rs"]
mod metal;
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[path = "common/wgpu.rs"]
mod wgpu;

fn devices() -> Vec<Device> {
    #[allow(unused_mut)]
    let mut devices = vec![Device::Cpu];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if metal::available() {
        devices.push(Device::Metal(0));
    }
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    if cuda::available() {
        devices.push(Device::Cuda(0));
    }
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if wgpu::available() {
        devices.push(Device::Wgpu(0));
    }
    devices
}

fn model(device: &Device) -> DecoderTransformer {
    let config = TransformerConfig::new(29, 12, 16, 4, 2);
    let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut Rng::seed(17)).unwrap();
    model.to_device(device).unwrap();
    model
}

fn ids(values: &[i64], batch: usize, device: &Device) -> Tensor {
    Tensor::from_vec(values.to_vec(), [batch, values.len() / batch], device).unwrap()
}

const PROMPT: [i64; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
/// What greedy decoding appends to each row of [`PROMPT`].
const GREEDY: [[usize; 8]; 2] = [
    [19, 17, 25, 19, 1, 15, 21, 15],
    [19, 17, 25, 19, 1, 25, 15, 4],
];

#[test]
fn greedy_generation_is_pinned() {
    for device in devices() {
        let prompt = ids(&PROMPT, 2, &device);
        let mut model = model(&device);
        let expected = {
            let new = GREEDY.map(|row| row.map(|id| id as i64));
            [&PROMPT[..4], &new[0], &PROMPT[4..], &new[1]].concat()
        };

        let tokens = model.generate(&prompt, 8).unwrap();
        assert_eq!(tokens.dims(), &[2, 12]);
        assert_eq!(tokens.to_vec::<i64>().unwrap(), expected, "{device}");
        let (tokens, cache) = model.generate_with_cache(&prompt, 8).unwrap();
        assert_eq!(tokens.to_vec::<i64>().unwrap(), expected, "{device}");
        assert_eq!(cache.len(), 12);

        let greedy = GenerateOptions::new(8).with_temperature(0.0);
        let rows = model
            .generate_with(&prompt, &greedy, &mut Rng::seed(0), None)
            .unwrap();
        assert_eq!(rows, GREEDY, "{device}");
    }
}

#[test]
fn sampling_repeats_with_the_seed_on_every_device() {
    let options = GenerateOptions::new(8)
        .with_temperature(1.5)
        .with_top_k(20)
        .with_top_p(0.95);
    let mut reference = None;
    for device in devices() {
        let mut model = model(&device);
        let prompt = ids(&PROMPT, 2, &device);
        let mut run = |seed| {
            model
                .generate_with(&prompt, &options, &mut Rng::seed(seed), None)
                .unwrap()
        };
        let rows = run(1);
        assert_eq!(rows, run(1), "{device}");
        assert_ne!(rows, run(2), "{device}");
        assert_eq!(&rows, reference.get_or_insert(rows.clone()), "{device}");
    }
}

#[test]
fn generation_stops_at_a_stop_token_or_when_the_callback_says_so() {
    let mut model = model(&Device::Cpu);
    let prompt = ids(&PROMPT[..4], 1, &Device::Cpu);
    let greedy = GenerateOptions::new(8).with_temperature(0.0);
    let mut rng = Rng::seed(0);

    let stopping = greedy.clone().with_stop_tokens(&[15, 25]);
    let rows = model
        .generate_with(&prompt, &stopping, &mut rng, None)
        .unwrap();
    assert_eq!(rows, [&GREEDY[0][..3]]);

    let mut streamed = Vec::new();
    let mut on_token = |row: usize, id: usize| {
        assert_eq!(row, 0);
        streamed.push(id);
        if streamed.len() == 5 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let rows = model
        .generate_with(&prompt, &greedy, &mut rng, Some(&mut on_token))
        .unwrap();
    assert_eq!(rows, [&GREEDY[0][..5]]);
    assert_eq!(streamed, &GREEDY[0][..5]);
}

#[test]
fn generation_never_exceeds_the_context() {
    let mut model = model(&Device::Cpu);
    let mut rng = Rng::seed(0);
    let full = ids(&[1; 12], 1, &Device::Cpu);
    let mut lengths = |prompt: &Tensor, new: usize| {
        let rows = model.generate_with(prompt, &GenerateOptions::new(new), &mut rng, None);
        let tokens = model.generate(prompt, new);
        assert_eq!(rows.is_ok(), tokens.is_ok());
        rows.map(|rows| rows[0].len())
    };
    assert_eq!(lengths(&full, 0).unwrap(), 0);
    assert_eq!(lengths(&full.narrow(1, 0, 4).unwrap(), 8).unwrap(), 8);
    for (prompt, new) in [
        (full.clone(), 1),
        (full.narrow(1, 0, 4).unwrap(), 9),
        (ids(&[1; 13], 1, &Device::Cpu), 0),
        (full, usize::MAX),
    ] {
        assert!(matches!(
            lengths(&prompt, new),
            Err(Error::InvalidArg {
                op: "DecoderTransformer::generate_with",
                ..
            })
        ));
    }
}
