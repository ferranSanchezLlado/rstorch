//! The contract for what goes wrong on a device, which is the same on all of
//! them: an index out of range belongs to the result it spoiled. The CPU looks at
//! the indices during the call and reports it there; the accelerators find it
//! later, and every read of the result reports it, as often as it is read.
//!
//! Failures of the device itself cannot be caused from here. The backends' own
//! tests inject them.

use std::sync::{Mutex, PoisonError};

use rstorch::nn::Embedding;
use rstorch::persist::{Limits, LoadOptions, load_checkpoint, save_checkpoint};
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

/// Run one contract on the CPU and every accelerator of this build. One at a
/// time, because `Device::synchronize` reports for everyone using the device.
fn on_each_device(contract: impl Fn(&Device) -> Result<()>) -> Result<()> {
    static DEVICES: Mutex<()> = Mutex::new(());
    let _turn = DEVICES.lock().unwrap_or_else(PoisonError::into_inner);
    // An earlier contract may leave failures that nothing has returned.
    let contract = |device: Device| {
        let _ = device.synchronize();
        contract(&device)
    };
    contract(Device::Cpu)?;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if metal::available() {
        contract(Device::Metal(0))?;
    }
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    if cuda::available() {
        contract(Device::Cuda(0))?;
    }
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if wgpu::available() {
        contract(Device::Wgpu(0))?;
    }
    Ok(())
}

/// Everything that lets a value leave the device, or says whether it could.
fn reads(x: &Tensor) -> [(&'static str, Result<()>); 5] {
    [
        ("to_vec", x.to_vec::<f32>().map(drop)),
        ("item", x.sum_all().and_then(|x| x.item()).map(drop)),
        (
            "to_scalar",
            x.sum_all().and_then(|x| x.to_scalar::<f32>()).map(drop),
        ),
        ("realize", x.realize()),
        (
            "to_device",
            x.to_device(&Device::Cpu)
                // Where that is where it is, nothing is read.
                .and_then(|x| x.to_vec::<f32>())
                .map(drop),
        ),
    ]
}

/// The bad index that `result` reports: on the CPU at once, elsewhere on every
/// one of repeated reads and never before.
#[track_caller]
fn bad_index(device: &Device, what: &str, result: Result<Tensor>) -> i64 {
    let index = |error: Error| match error {
        Error::IndexOutOfBounds { index, .. } => index,
        other => panic!("{what} on {device}: {other}"),
    };
    if device.is_cpu() {
        return index(result.expect_err(what));
    }
    let result = result.unwrap_or_else(|error| panic!("{what} on {device} waited: {error}"));
    let mut found = Vec::new();
    for _ in 0..2 {
        for (read, outcome) in reads(&result) {
            let error = outcome.expect_err(read);
            found.push(index(error));
        }
    }
    assert!(
        found.iter().all(|&index| index == found[0]),
        "{what} on {device}: {found:?}"
    );
    found[0]
}

fn ids(values: &[i64], device: &Device) -> Tensor {
    Tensor::from_vec(values.to_vec(), [values.len()], device).unwrap()
}

fn table(device: &Device) -> Tensor {
    Tensor::from_vec((0..12).map(|v| v as f32).collect(), [4, 3], device).unwrap()
}

#[test]
fn every_indexed_operation_reports_its_bad_index_on_every_read() -> Result<()> {
    on_each_device(|device| {
        let x = table(device);
        for bad in [-1i64, 4, 1 << 40] {
            let rows = ids(&[0, bad, 9], device);
            let grid = Tensor::from_vec(vec![0, 1, 2, 0, bad, 9], [2, 3], device)?;
            let labels = ids(&[0, 1, bad, 9], device);
            let wide = Tensor::ones([4, 4], DType::F32, device)?;
            let mut embedding = Embedding::new(4, 2, device, &mut Rng::seed(1))?;
            let results = [
                ("index_select", x.index_select(0, &rows)),
                ("gather", x.gather(0, &grid)),
                ("embedding", embedding.forward(&rows, Mode::EVAL)),
                ("cross_entropy", wide.cross_entropy(&labels)),
                (
                    "ignored labels",
                    wide.cross_entropy_ignore_index(&labels, 1),
                ),
            ];
            for (what, result) in results {
                assert_eq!(bad_index(device, what, result), bad, "{what} on {device}");
            }
        }
        Ok(())
    })
}

/// Down any chain of operations, through as many command buffers as it takes,
/// and past any read of an earlier part of it.
#[test]
fn whatever_is_computed_from_a_failed_result_fails_with_it() -> Result<()> {
    on_each_device(|device| {
        let x = table(device);
        let rows = ids(&[0, 7], device);
        let from_failed =
            |f: &dyn Fn(Tensor) -> Result<Tensor>| x.index_select(0, &rows).and_then(f);
        type Chain<'a> = &'a dyn Fn(Tensor) -> Result<Tensor>;
        let chains: [(&str, Chain<'_>); 9] = [
            ("elementwise", &|y| y.add_scalar(1.0)?.exp()),
            ("zeroed", &|y| y.mul_scalar(0.0)),
            ("the valid row", &|y| y.narrow(0, 0, 1)),
            ("an empty part", &|y| y.narrow(0, 0, 0)),
            ("a view", &|y| y.transpose(0, 1)?.contiguous()),
            ("cat", &|y| Tensor::cat(&[&x, &y], 0)),
            ("matmul", &|y| x.matmul(&y.transpose(0, 1)?)),
            ("a dtype", &|y| y.to_dtype(DType::I64)?.to_dtype(DType::F32)),
            ("a long chain", &|mut y| {
                for step in 0..200 {
                    y = y.add_scalar(1.0)?;
                    if step == 100 {
                        assert!(y.to_vec::<f32>().is_err());
                    }
                }
                Ok(y)
            }),
        ];
        for (what, chain) in chains {
            assert_eq!(bad_index(device, what, from_failed(chain)), 7);
        }
        Ok(())
    })
}

/// Of several failures the first operand's is reported, as if each operand had
/// been checked in turn.
#[test]
fn the_first_failed_operand_is_the_one_reported() -> Result<()> {
    on_each_device(|device| {
        let x = table(device);
        let pick = |bad: i64| x.index_select(0, &ids(&[0, bad], device));
        for (first, second) in [(7, 8), (8, 7)] {
            let sum = pick(first).and_then(|a| a.add(&pick(second)?));
            assert_eq!(bad_index(device, "add", sum), first);
            let nested = pick(first)
                .and_then(|a| a.gather(0, &Tensor::full([1, 1], 9.0, DType::I64, device)?));
            assert_eq!(bad_index(device, "gather", nested), first);
        }
        Ok(())
    })
}

/// No other tensor notices: not one computed before or after, nor from the same
/// operands.
#[test]
fn unrelated_results_are_unaffected() -> Result<()> {
    on_each_device(|device| {
        let x = table(device);
        let before = x.add_scalar(1.0)?;
        let failed = x.index_select(0, &ids(&[5], device));
        let after = x.index_select(0, &ids(&[1], device))?;
        let want: Vec<f32> = (1..13).map(|v| v as f32).collect();
        for _ in 0..2 {
            assert_eq!(before.to_vec::<f32>()?, want);
            assert_eq!(after.to_vec::<f32>()?, [3.0, 4.0, 5.0]);
            after.realize()?;
        }
        assert_eq!(bad_index(device, "index_select", failed), 5);
        // A read has returned it, so it is not news any more.
        device.synchronize()?;
        assert_eq!(x.sum_all()?.item()?, 66.0);
        Ok(())
    })
}

/// `Device::synchronize` returns a failure that nothing has returned yet, once,
/// and even if nothing is left that could be read.
#[test]
fn a_flush_reports_what_no_read_has() -> Result<()> {
    on_each_device(|device| {
        let x = table(device);
        if device.is_cpu() {
            return device.synchronize();
        }
        for keep in [true, false] {
            let failed = x.index_select(0, &ids(&[0, 5], device))?;
            let derived = failed.add_scalar(1.0)?;
            let kept = keep.then_some(derived);
            drop(failed);
            // Of two, the first.
            drop(x.gather(0, &Tensor::full([1, 1], 8.0, DType::I64, device)?)?);
            let flushed = device.synchronize();
            assert!(
                matches!(flushed, Err(Error::IndexOutOfBounds { index: 5, .. })),
                "{device}, kept {keep}: {flushed:?}"
            );
            device.synchronize()?;
            if let Some(kept) = kept {
                assert_eq!(bad_index(device, "index_select", Ok(kept.clone())), 5);
                // Nor is what was computed from it since a new failure.
                drop(kept.neg()?);
            }
            device.synchronize()?;
            assert_eq!(x.sum_all()?.item()?, 66.0);
        }
        // Many of them, on their way for longer than one flush.
        for _ in 0..600 {
            drop(x.index_select(0, &ids(&[5], device))?);
        }
        assert!(device.synchronize().is_err());
        device.synchronize()
    })
}

/// A bad batch in a loop that never reads anything back.
#[test]
fn training_without_reading_stops_after_a_bad_batch() -> Result<()> {
    const BAD_STEP: usize = 5;
    on_each_device(|device| {
        for flush in [true, false] {
            let mut model = Embedding::new(4, 3, device, &mut Rng::seed(1))?;
            let mut optimizer = Adam::new(0.01);
            let labels = ids(&[0, 1, 2], device);
            let (good, bad) = (ids(&[0, 1, 2], device), ids(&[0, 9, 2], device));
            let mut step = |at: usize| -> Result<()> {
                let batch = if at == BAD_STEP { &bad } else { &good };
                let loss = model.forward(batch, Mode::TRAIN)?.cross_entropy(&labels)?;
                optimizer.step(&mut model, loss.into_backward()?)?;
                if flush { device.synchronize() } else { Ok(()) }
            };
            let (stopped, error) = (0..2_000)
                .find_map(|at| step(at).err().map(|error| (at, error)))
                .unwrap_or_else(|| panic!("{device} trained on"));
            assert!(
                matches!(error, Error::IndexOutOfBounds { index: 9, .. }),
                "{device}: {error}"
            );
            assert!(stopped >= BAD_STEP, "{device}: {stopped}");
            if flush || device.is_cpu() {
                assert_eq!(stopped, BAD_STEP, "{device}");
            }
            eprintln!("{device}, flush {flush}: stopped at step {stopped}");
            // Nothing is left over for whoever comes next.
            device.synchronize()?;
        }
        Ok(())
    })
}

/// The step that is refused changes nothing: not the parameters, the moments, or
/// the step count.
#[test]
fn a_step_on_a_known_failure_changes_nothing() -> Result<()> {
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let mut model = Embedding::new(4, 3, device, &mut Rng::seed(1))?;
        let mut optimizer = Adam::new(0.01);
        let start = model.state_dict()?.get("weight").unwrap().to_vec::<f32>()?;
        let loss = model.forward(&ids(&[9], device), Mode::TRAIN)?.sum_all()?;
        let grads = loss.backward()?;
        model.for_each_param(&mut |_, weight| {
            assert!(grads.wrt(weight)?.realize().is_err());
            Ok(())
        })?;
        assert!(optimizer.step(&mut model, grads).is_err());
        assert_eq!(optimizer.steps(), 0);
        assert_eq!(
            model.state_dict()?.get("weight").unwrap().to_vec::<f32>()?,
            start
        );
        Ok(())
    })
}

/// A class label is found by a `gather` the caller knows nothing of.
#[test]
fn a_bad_label_is_reported_as_the_loss_that_was_asked_for() -> Result<()> {
    on_each_device(|device| {
        let logits = Tensor::ones([2, 3], DType::F32, device)?;
        let labels = ids(&[0, 3], device);
        for (result, op) in [
            (logits.cross_entropy(&labels), "cross_entropy"),
            (
                logits.cross_entropy_ignore_index(&labels, -1),
                "cross_entropy_ignore_index",
            ),
            (logits.gather(1, &labels.reshape([2, 1])?), "gather"),
        ] {
            let error = result.and_then(|x| x.realize()).unwrap_err();
            let want = format!("{op}: index 3 out of bounds for axis 1 of size 3");
            assert_eq!(error.to_string(), want, "{device}");
        }
        Ok(())
    })
}

/// The root of a deferred expression is waited for before the backward pass.
#[test]
fn backward_from_a_deferred_root_reports_a_bad_index() -> Result<()> {
    on_each_device(|device| {
        let _fusion = rstorch::lazy::set_fusion(true);
        let x = table(device).traced()?;
        let loss = x
            .index_select(0, &ids(&[7], device))
            .and_then(|y| y.reshape([3])?.narrow(0, 0, 1)?.exp()?.add_scalar(1.0));
        let result = loss.and_then(|loss| loss.backward().map(drop));
        assert!(
            matches!(result, Err(Error::IndexOutOfBounds { index: 7, .. })),
            "{device}: {result:?}"
        );
        Ok(())
    })
}

/// A save reads every tensor before it touches the file.
#[test]
fn a_save_of_a_failed_tensor_leaves_the_file_as_it_was() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("rstorch-failures-{}", std::process::id()));
    std::fs::create_dir_all(&directory)?;
    let path = directory.join("state.safetensors");
    let outcome = on_each_device(|device| {
        let (mut model, limits) = (
            Embedding::new(4, 2, device, &mut Rng::seed(1))?,
            Limits::default(),
        );
        save_checkpoint(&model, &path, &limits)?;
        let saved = std::fs::read(&path)?;
        let spoiled = model
            .forward(&ids(&[0, 1, 2, 6], device), Mode::EVAL)
            .and_then(|rows| {
                model.for_each_param_mut(&mut |_, param| param.set(rows.clone()))?;
                save_checkpoint(&model, &path, &limits)
            });
        assert!(
            matches!(spoiled, Err(Error::IndexOutOfBounds { index: 6, .. })),
            "{device}: {spoiled:?}"
        );
        assert_eq!(std::fs::read(&path)?, saved, "{device}");
        load_checkpoint(&mut model, &path, &LoadOptions::strict())
    });
    std::fs::remove_dir_all(&directory)?;
    outcome
}

/// An optimizer step does not wait for the device, so on an accelerator it may go
/// through. The parameters then carry the failure, and asking for the loss first
/// avoids that.
#[test]
fn a_step_on_a_bad_batch_is_never_mistaken_for_training() -> Result<()> {
    on_each_device(|device| {
        let mut model = Embedding::new(4, 3, device, &mut Rng::seed(1))?;
        let good = model.state_dict()?;
        let weight = |model: &Embedding| -> Result<Vec<f32>> {
            model.state_dict()?.get("weight").unwrap().to_vec::<f32>()
        };
        let start = weight(&model)?;
        let batch = ids(&[0, 1, 9], device);
        let labels = ids(&[0, 1, 2], device);

        let checked = model
            .forward(&batch, Mode::TRAIN)
            .and_then(|rows| rows.cross_entropy(&labels))
            .and_then(|loss| {
                loss.realize()?;
                Sgd::new(0.1).step(&mut model, loss.backward()?)
            });
        assert!(matches!(
            checked,
            Err(Error::IndexOutOfBounds { index: 9, .. })
        ));
        assert_eq!(weight(&model)?, start, "{device}");

        let unchecked = model
            .forward(&batch, Mode::TRAIN)
            .and_then(|rows| rows.cross_entropy(&labels))
            .and_then(|loss| Sgd::new(0.1).step(&mut model, loss.backward()?));
        if device.is_cpu() {
            assert!(unchecked.is_err());
        } else {
            // Unless the device happened to have got that far.
            let applied = unchecked.is_ok();
            for _ in 0..2 {
                assert_eq!(weight(&model).is_err(), applied, "{device}");
            }
            model.load_state_dict(&good)?;
        }
        assert_eq!(weight(&model)?, start, "{device}");
        Ok(())
    })
}

/// One thread's bad index is not another's, although they share the device.
#[test]
fn threads_only_see_their_own_failures() -> Result<()> {
    on_each_device(|device| {
        std::thread::scope(|scope| {
            for thread in 0..4i64 {
                scope.spawn(move || {
                    let x = table(device);
                    for round in 0..50 {
                        let bad = if thread % 2 == 0 { 100 + thread } else { 3 };
                        let picked = x.index_select(0, &ids(&[0, bad], device));
                        if thread % 2 == 0 {
                            assert_eq!(bad_index(device, "index_select", picked), bad, "{round}");
                        } else {
                            let want = [0.0, 1.0, 2.0, 9.0, 10.0, 11.0];
                            assert_eq!(picked.unwrap().to_vec::<f32>().unwrap(), want, "{round}");
                        }
                    }
                });
            }
        });
        Ok(())
    })
}
