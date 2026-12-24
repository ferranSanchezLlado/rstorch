//! The losses against `PyTorch`: every combination of options and reductions,
//! with the gradients of both operands.
//!
//! `fixtures/losses/generate.py` writes the reference file.

use rstorch::persist::{HostTensor, Limits, load_safetensors};
use rstorch::prelude::*;
use rstorch::{BackwardOptions, CrossEntropyOptions, Reduction};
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
    dtype: DType,
    /// The largest error, relative to the largest element of a tensor.
    tolerance: f64,
    checked: usize,
}

impl Fixture {
    fn load(device: Device, dtype: DType, tolerance: f64) -> Result<Fixture> {
        let path = "tests/fixtures/losses/torch.safetensors";
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
        let (tensors, _) = load_safetensors(path, &Limits::default())?;
        Ok(Fixture {
            tensors,
            device,
            dtype,
            tolerance,
            checked: 0,
        })
    }

    fn expected(&self, name: &str) -> Result<Tensor> {
        self.tensors[name].to_tensor(&Device::Cpu)
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        let x = self.expected(name)?;
        let dtype = if x.dtype() == DType::I64 {
            DType::I64
        } else {
            self.dtype
        };
        x.to_dtype(dtype)?.to_device(&self.device)
    }

    fn assert_close(&mut self, name: &str, actual: &Tensor) -> Result<()> {
        let expected = self.expected(name)?;
        assert_eq!(actual.dims(), expected.dims(), "{name}");
        let actual = actual.to_device(&Device::Cpu)?.to_dtype(DType::F64)?;
        let expected = expected.to_vec::<f64>()?;
        let largest = expected.iter().fold(0.0f64, |peak, e| peak.max(e.abs()));
        for (a, e) in actual.to_vec::<f64>()?.iter().zip(expected) {
            let close = (a - e).abs() <= self.tolerance * largest;
            assert!(close, "{name} on {}: {a} vs {e}", self.device);
        }
        self.checked += 1;
        Ok(())
    }

    /// Check `loss` of `x` and `target` in every reduction. `case` is what the
    /// reference file calls it.
    fn check(
        &mut self,
        case: &str,
        x: &Tensor,
        target: &Tensor,
        loss: impl Fn(&Tensor, &Tensor, Reduction) -> Result<Tensor>,
    ) -> Result<()> {
        let x = x.detach().traced()?;
        let has_labels = target.dtype() == DType::I64;
        let target = if has_labels {
            target.clone()
        } else {
            target.traced()?
        };
        for (name, reduction) in [
            ("none", Reduction::None),
            ("mean", Reduction::Mean),
            ("sum", Reduction::Sum),
        ] {
            let y = loss(&x, &target, reduction)?;
            let mut options = BackwardOptions::new();
            if reduction == Reduction::None {
                let g = self.get("cotangent")?.narrow(0, 0, y.num_elements())?;
                options = options.with_cotangent(g.reshape(y.dims())?);
            }
            let grads = y.backward_with(&options)?;
            self.assert_close(&format!("{case}.{name}.loss"), &y)?;
            self.assert_close(&format!("{case}.{name}.grad"), &grads.wrt_input(&x)?)?;
            if !has_labels {
                let grad = grads.wrt_input(&target)?;
                self.assert_close(&format!("{case}.{name}.target_grad"), &grad)?;
            }
        }
        Ok(())
    }
}

fn matches_pytorch(device: Device, dtype: DType, tolerance: f64) -> Result<()> {
    let mut fixture = Fixture::load(device, dtype, tolerance)?;
    let x = fixture.get("x")?;
    let logp = x.log_softmax(1)?;
    let weights = fixture.get("weights")?;
    for name in ["labels", "padded", "soft"] {
        let target = fixture.get(name)?;
        for weighting in ["plain", "weighted"] {
            for smoothing in ["0.0", "0.1"] {
                let mut options =
                    CrossEntropyOptions::new().with_label_smoothing(smoothing.parse().unwrap());
                if name == "padded" {
                    options = options.with_ignore_index(-100);
                }
                if weighting == "weighted" {
                    options = options.with_class_weights(weights.clone());
                }
                let options = |reduction| options.clone().with_reduction(reduction);
                let case = format!("{name}_{weighting}_{smoothing}");
                fixture.check(
                    &format!("cross_entropy.{case}"),
                    &x,
                    &target,
                    |x, target, reduction| x.cross_entropy_with(target, &options(reduction)),
                )?;
                // What PyTorch has of `nll_loss`.
                if name != "soft" && smoothing == "0.0" {
                    fixture.check(
                        &format!("nll_loss.{case}"),
                        &logp,
                        &target,
                        |x, target, reduction| x.nll_loss(target, &options(reduction)),
                    )?;
                }
            }
        }
    }

    let binary = fixture.get("binary")?;
    let pos_weight = fixture.get("pos_weight")?;
    for (name, weight) in [("plain", None), ("weighted", Some(&pos_weight))] {
        let case = format!("bce.{name}");
        fixture.check(&case, &x, &binary, |x, target, reduction| {
            x.binary_cross_entropy_with_logits(target, weight, reduction)
        })?;
    }

    let y = fixture.get("y")?;
    fixture.check("l1.plain", &x, &y, Tensor::l1_loss)?;
    for (name, delta) in [("0.5", 0.5), ("2.0", 2.0)] {
        let huber = |x: &Tensor, y: &Tensor, reduction| x.huber_loss(y, delta, reduction);
        fixture.check(&format!("huber.{name}"), &x, &y, huber)?;
        fixture.check(&format!("smooth_l1.{name}"), &x, &y, |x, y, reduction| {
            huber(x, y, reduction)?.div_scalar(delta)
        })?;
    }
    let soft = fixture.get("soft")?;
    fixture.check("kl_div.plain", &logp, &soft, Tensor::kl_div)?;

    let recorded = fixture.tensors.keys().filter(|name| name.contains('.'));
    assert_eq!(fixture.checked, recorded.count(), "a case was not checked");
    Ok(())
}

#[test]
fn matches_pytorch_on_cpu() -> Result<()> {
    matches_pytorch(Device::Cpu, DType::F64, 1e-14)?;
    matches_pytorch(Device::Cpu, DType::F32, 1e-6)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn matches_pytorch_on_metal() -> Result<()> {
    if !metal::available() {
        return Ok(());
    }
    matches_pytorch(Device::Metal(0), DType::F32, 1e-6)
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[test]
fn matches_pytorch_on_wgpu() -> Result<()> {
    if !wgpu::available() {
        return Ok(());
    }
    matches_pytorch(Device::Wgpu(0), DType::F32, 1e-6)
}
