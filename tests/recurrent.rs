//! The recurrent layers against `PyTorch`: load a `state_dict`, run the same
//! input and initial state, compare every output and final state.
//!
//! `fixtures/rnn/generate.py` writes the reference file.

use rstorch::nn::{Gru, Lstm, LstmState, RecurrentConfig, RecurrentInput, Rnn};
use rstorch::persist::{HostTensor, Limits, LoadOptions, WeightImporter, load_safetensors};
use rstorch::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[path = "common/cuda.rs"]
mod cuda;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[path = "common/metal.rs"]
mod metal;

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[path = "common/wgpu.rs"]
mod wgpu;

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rnn/torch.safetensors")
}

struct Fixture {
    tensors: BTreeMap<String, HostTensor>,
    device: Device,
}

impl Fixture {
    fn load(device: Device) -> Result<Fixture> {
        let (tensors, _) = load_safetensors(fixture_path(), &Limits::default())?;
        Ok(Fixture { tensors, device })
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        self.tensors[name].to_tensor(&self.device)
    }

    fn lengths(&self) -> Vec<usize> {
        let lengths = self.get("lengths").unwrap().to_vec::<i64>().unwrap();
        lengths.into_iter().map(|len| len as usize).collect()
    }

    /// Load `<case>.param.*` into `model` under `PyTorch`'s own names.
    fn load_params(&self, case: &str, model: &mut impl Module) -> Result<()> {
        let prefix = format!("{case}.param.");
        WeightImporter::new(fixture_path())
            .ignore(|name| !name.starts_with(&prefix))
            .strip_prefix(&prefix)
            .load_into(model, &LoadOptions::strict())?;
        Ok(())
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

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
fn matches_pytorch_on_cuda() -> Result<()> {
    if !cuda::available() {
        return Ok(());
    }
    matches_pytorch(Device::Cuda(0))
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

// ---- half precision, where a finite value is easily pushed to infinity ----

/// Set every parameter: the listed ones to their values, the rest to `rest`.
fn set_params(model: &mut impl Module, rest: f64, values: &[(&str, &[f32])]) -> Result<()> {
    let mut state = model.state_dict()?;
    for (path, old) in model.state_dict()? {
        let new = match values.iter().find(|(name, _)| *name == path) {
            Some((_, new)) => Tensor::from_vec(new.to_vec(), old.dims(), &old.device())?,
            None => Tensor::full(old.dims(), rest, DType::F32, &old.device())?,
        };
        state.insert(path, new.to_dtype(old.dtype())?)?;
    }
    model.load_state_dict(&state)
}

fn half(values: &[f32], shape: impl Into<Shape>, device: &Device) -> Result<Tensor> {
    Tensor::from_vec(values.to_vec(), shape, device)?.to_dtype(DType::F16)
}

fn floats(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).unwrap().to_vec().unwrap()
}

/// One SGD step on the sum of the output, then every parameter.
fn trained<S, M>(model: &mut M, input: &RecurrentInput<S>) -> Result<Vec<(String, Vec<f32>)>>
where
    M: Module + Forward<RecurrentInput<S>, Output = (Tensor, S)>,
{
    let loss = model.forward(input, Mode::TRAIN)?.0.sum_all()?;
    Sgd::new(0.1).step(model, loss.backward()?)?;
    let state = model.state_dict()?;
    Ok(state.iter().map(|(k, v)| (k.clone(), floats(v))).collect())
}

/// The empty second sequence starts from a state large enough to overflow
/// inside any step it took part in.
fn assert_empty_sequence_is_inert<S, M>(
    model: &mut M,
    state: impl Fn(&Tensor) -> S,
    overflowing: &[(&str, &[f32])],
    device: &Device,
) -> Result<()>
where
    M: Module + Forward<RecurrentInput<S>, Output = (Tensor, S)>,
{
    model.to_dtype(DType::F16)?;
    set_params(model, 0.1, overflowing)?;
    let x = half(&[1.0, 2.0, 3.0, 4.0], [2, 2, 1], device)?;
    let h = half(&[0.0, 40000.0], [1, 2, 1], device)?.traced()?;
    let input = RecurrentInput::new(x.clone(), Some(state(&h))).with_lengths([2, 0]);

    let output = model.forward(&input, Mode::TRAIN)?.0;
    assert_eq!(floats(&output)[2..], [0.0, 0.0]);
    let grad = floats(&output.sum_all()?.backward()?.wrt_input(&h)?);
    assert!(grad[0].is_finite() && grad[1] == 0.0, "{grad:?}");

    // The parameters end up where the first sequence alone takes them.
    let together = trained(model, &input)?;
    set_params(model, 0.1, overflowing)?;
    let alone = RecurrentInput::new(x.narrow(0, 0, 1)?, Some(state(&h.narrow(1, 0, 1)?)));
    assert_eq!(together, trained(model, &alone)?);
    Ok(())
}

/// A two-layer model whose first layer holds the empty second sequence's state
/// at 40000, which dropout's factor of 2 would push to infinity on the way into
/// the second layer. Repeated, since dropout may drop that value instead.
fn assert_frozen_state_stays_out_of_dropout<S, M>(
    model: &mut M,
    state: impl Fn(&Tensor) -> S,
    device: &Device,
) -> Result<()>
where
    M: Module + Forward<RecurrentInput<S>, Output = (Tensor, S)>,
{
    model.to_dtype(DType::F16)?;
    set_params(model, 0.1, &[])?;
    let x = half(&[1.0, 2.0, 3.0, 4.0], [2, 2, 1], device)?;
    let h = half(&[0.0, 40000.0, 0.0, 40000.0], [2, 2, 1], device)?.traced()?;
    let input = RecurrentInput::new(x, Some(state(&h))).with_lengths([2, 0]);
    for _ in 0..8 {
        let loss = model.forward(&input, Mode::TRAIN)?.0.sum_all()?;
        assert!(loss.backward()?.all_finite()?);
    }
    Ok(())
}

fn padded_steps_do_not_touch_the_gradients(device: Device) -> Result<()> {
    // Dropout scales by 2, so the first layer's frozen 40000 would overflow on
    // its way into the second.
    let config = RecurrentConfig::new(1, 1)
        .with_num_layers(2)
        .with_dropout(0.5)
        .with_relu();
    let mut rnn = Rnn::from_config(config, &device, &mut Rng::seed(93))?;
    rnn.to_dtype(DType::F16)?;
    let one: &[f32] = &[1.0];
    let ones = [
        ("weight_ih_l0", one),
        ("weight_ih_l1", one),
        ("bias_ih_l1", one),
    ];
    set_params(&mut rnn, 0.0, &ones)?;
    let x = half(&[40000.0, 40000.0], [1, 2, 1], &device)?;
    for (path, value) in trained(&mut rnn, &RecurrentInput::new(x, None).with_lengths([1]))? {
        assert!(value[0].is_finite(), "{path}: {value:?}");
    }

    let mut rng = Rng::seed(0);
    assert_empty_sequence_is_inert(
        &mut Rnn::new(1, 1, &device, &mut rng)?.with_relu(),
        Tensor::clone,
        &[("weight_hh_l0", &[2.0])],
        &device,
    )?;
    assert_empty_sequence_is_inert(
        &mut Gru::new(1, 1, &device, &mut rng)?,
        Tensor::clone,
        &[("weight_hh_l0", &[0.0, 0.0, 2.0])],
        &device,
    )?;
    assert_empty_sequence_is_inert(
        &mut Lstm::new(1, 1, &device, &mut rng)?,
        |h| LstmState::new(h.clone(), h.clone()),
        &[("weight_hh_l0", &[2.0, 2.0, 2.0, 2.0])],
        &device,
    )?;

    let deep = RecurrentConfig::new(1, 1)
        .with_num_layers(2)
        .with_dropout(0.5);
    let mut rnn = Rnn::from_config(deep.clone(), &device, &mut rng)?;
    assert_frozen_state_stays_out_of_dropout(&mut rnn, Tensor::clone, &device)?;
    let mut gru = Gru::from_config(deep.clone(), &device, &mut rng)?;
    assert_frozen_state_stays_out_of_dropout(&mut gru, Tensor::clone, &device)?;
    let mut lstm = Lstm::from_config(deep, &device, &mut rng)?;
    let state = |h: &Tensor| LstmState::new(h.clone(), h.clone());
    assert_frozen_state_stays_out_of_dropout(&mut lstm, state, &device)
}

/// Each step adds `(x + bias_ih) + (h + bias_hh)` = `h + 1/4096`. Adding the
/// biases to each other first rounds the increment away in F16; `PyTorch` ends
/// on 1000/4096 in both dtypes.
fn small_biases_survive_half_precision(device: Device) -> Result<()> {
    let mut rnn = Rnn::new(1, 1, &device, &mut Rng::seed(0))?.with_relu();
    set_params(&mut rnn, 1.0, &[("bias_hh_l0", &[1.0 / 4096.0])])?;
    for dtype in [DType::F32, DType::F16] {
        rnn.to_dtype(dtype)?;
        let x = Tensor::full([1, 1000, 1], -1.0, dtype, &device)?;
        let (_, h) = rnn.forward(&RecurrentInput::new(x, None), Mode::EVAL)?;
        assert_eq!(floats(&h), [1000.0 / 4096.0], "{dtype}");
    }
    Ok(())
}

#[test]
fn padded_steps_do_not_touch_the_gradients_on_cpu() -> Result<()> {
    padded_steps_do_not_touch_the_gradients(Device::Cpu)
}

#[test]
fn small_biases_survive_half_precision_on_cpu() -> Result<()> {
    small_biases_survive_half_precision(Device::Cpu)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn half_precision_on_metal() -> Result<()> {
    if !metal::available() {
        return Ok(());
    }
    padded_steps_do_not_touch_the_gradients(Device::Metal(0))?;
    small_biases_survive_half_precision(Device::Metal(0))
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
fn half_precision_on_cuda() -> Result<()> {
    if !cuda::available() {
        return Ok(());
    }
    padded_steps_do_not_touch_the_gradients(Device::Cuda(0))?;
    small_biases_survive_half_precision(Device::Cuda(0))
}
