//! The recurrent layers against `PyTorch`: load a `state_dict`, run the same
//! input and initial state, compare every output and final state.
//!
//! `fixtures/rnn/generate.py` writes the reference file.

use rstorch::nn::{Gru, Lstm, LstmState, RecurrentConfig, RecurrentInput, Rnn};
use rstorch::persist::{HostTensor, Limits, load_safetensors};
use rstorch::prelude::*;
use std::collections::BTreeMap;
use std::path::Path;

#[cfg(all(feature = "metal", target_os = "macos"))]
#[path = "common/metal.rs"]
mod metal;

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[path = "common/wgpu.rs"]
mod wgpu;

struct Fixture {
    tensors: BTreeMap<String, HostTensor>,
    device: Device,
}

impl Fixture {
    fn load(device: Device) -> Result<Fixture> {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rnn/torch.safetensors");
        let (tensors, _) = load_safetensors(path, &Limits::default())?;
        Ok(Fixture { tensors, device })
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        let host = &self.tensors[name];
        assert_eq!(host.dtype(), DType::F32, "{name}");
        let values: Vec<f32> = host
            .bytes()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Tensor::from_vec(values, host.dims(), &self.device)
    }

    fn lengths(&self) -> Vec<usize> {
        let bytes = self.tensors["lengths"].bytes().chunks_exact(8);
        bytes
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as usize)
            .collect()
    }

    /// Load `<case>.param.*` into `model` under `PyTorch`'s own names.
    fn load_params(&self, case: &str, model: &mut impl Module) -> Result<()> {
        let prefix = format!("{case}.param.");
        let mut state = StateDict::new();
        for name in self.tensors.keys() {
            if let Some(path) = name.strip_prefix(&prefix) {
                state.insert(path, self.get(name)?)?;
            }
        }
        model.load_state_dict(&state)
    }

    #[track_caller]
    fn assert_close(&self, name: &str, actual: &Tensor) {
        let expected = self.get(name).unwrap();
        assert_eq!(actual.dims(), expected.dims(), "{name}");
        let actual = actual.to_vec::<f32>().unwrap();
        for (a, e) in actual.iter().zip(expected.to_vec::<f32>().unwrap()) {
            assert!((a - e).abs() < 1e-5, "{name}: {a} vs {e}");
        }
    }
}

fn matches_pytorch(device: Device) -> Result<()> {
    let fixture = Fixture::load(device)?;
    let x = fixture.get("x")?;
    let single = RecurrentConfig::new(3, 4);
    let stacked = single.clone().with_num_layers(2).with_bidirectional(true);
    for (shape, config) in [("single", single), ("stacked", stacked)] {
        for prefix in ["", "short_"] {
            let input = |state| {
                let input = RecurrentInput::new(x.clone(), Some(state));
                match prefix {
                    "" => input,
                    _ => input.with_lengths(fixture.lengths()),
                }
            };
            for layer in ["rnn_tanh", "rnn_relu", "gru"] {
                let case = format!("{layer}.{shape}");
                let input = input(fixture.get(&format!("{case}.h0"))?);
                let mut rng = Rng::seed(0);
                let (output, h) = if layer == "gru" {
                    let mut gru = Gru::from_config(config.clone(), &device, &mut rng)?;
                    fixture.load_params(&case, &mut gru)?;
                    gru.forward(&input, Mode::EVAL)?
                } else {
                    let mut rnn = Rnn::from_config(config.clone(), &device, &mut rng)?;
                    if layer == "rnn_relu" {
                        rnn = rnn.with_relu();
                    }
                    fixture.load_params(&case, &mut rnn)?;
                    rnn.forward(&input, Mode::EVAL)?
                };
                fixture.assert_close(&format!("{case}.{prefix}output"), &output);
                fixture.assert_close(&format!("{case}.{prefix}h"), &h);
            }

            let case = format!("lstm.{shape}");
            let mut lstm = Lstm::from_config(config.clone(), &device, &mut Rng::seed(0))?;
            fixture.load_params(&case, &mut lstm)?;
            let state = LstmState::new(
                fixture.get(&format!("{case}.h0"))?,
                fixture.get(&format!("{case}.c0"))?,
            );
            let mut input = RecurrentInput::new(x.clone(), Some(state));
            if prefix == "short_" {
                input = input.with_lengths(fixture.lengths());
            }
            let (output, state) = lstm.forward(&input, Mode::EVAL)?;
            fixture.assert_close(&format!("{case}.{prefix}output"), &output);
            fixture.assert_close(&format!("{case}.{prefix}h"), &state.h);
            fixture.assert_close(&format!("{case}.{prefix}c"), &state.c);
        }
    }
    Ok(())
}

#[test]
fn matches_pytorch_on_cpu() -> Result<()> {
    matches_pytorch(Device::Cpu)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn matches_pytorch_on_metal() -> Result<()> {
    if !metal::available() {
        return Ok(());
    }
    matches_pytorch(Device::Metal(0))
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[test]
fn matches_pytorch_on_wgpu() -> Result<()> {
    if !wgpu::available() {
        return Ok(());
    }
    matches_pytorch(Device::Wgpu(0))
}

/// Gradients on Metal against the finite-difference-checked CPU ones.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_gradients_match_cpu() -> Result<()> {
    if !metal::available() {
        return Ok(());
    }
    let input_grad = |device| -> Result<Vec<f32>> {
        let fixture = Fixture::load(device)?;
        let config = RecurrentConfig::new(3, 4)
            .with_num_layers(2)
            .with_bidirectional(true);
        let mut lstm = Lstm::from_config(config, &device, &mut Rng::seed(0))?;
        fixture.load_params("lstm.stacked", &mut lstm)?;
        let x = fixture.get("x")?.traced()?;
        let input = RecurrentInput::new(x.clone(), None).with_lengths(fixture.lengths());
        let (output, state) = lstm.forward(&input, Mode::TRAIN)?;
        let loss = output.mul(&output)?.sum_all()?.add(&state.c.sum_all()?)?;
        loss.backward()?.wrt_input(&x)?.to_vec::<f32>()
    };
    let (cpu, gpu) = (input_grad(Device::Cpu)?, input_grad(Device::Metal(0))?);
    assert!(cpu.iter().any(|g| *g != 0.0));
    for (c, g) in cpu.iter().zip(&gpu) {
        assert!((c - g).abs() < 1e-5, "{c} vs {g}");
    }
    Ok(())
}
