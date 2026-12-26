//! The contract for what goes wrong on a device, which is the same on all of
//! them: an index out of range belongs to the result it spoiled. The CPU looks at
//! the indices during the call and reports it there; the accelerators find it
//! later, and every read of the result reports it, as often as it is read.
//!
//! Failures of the device itself cannot be caused from here. The backends' own
//! tests inject them.

use std::sync::{Mutex, PoisonError};

use rstorch::nn::{Embedding, Linear};
use rstorch::persist::{Limits, LoadOptions, load_checkpoint, save_checkpoint};
use rstorch::prelude::*;
use rstorch::{CrossEntropyOptions, func};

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

/// Whether a read that finds nothing wrong with its own tensor reports what else
/// went wrong on the device, like `Device::synchronize`. Version 1 promises it for
/// Metal and CUDA.
fn reads_report_for(device: &Device) -> bool {
    matches!(device.to_string().split(':').next(), Some("metal" | "cuda"))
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

/// No other tensor is affected: not one computed before or after, nor from the
/// same operands. A read of one can be what a bad index is reported by, once.
#[test]
fn unrelated_results_are_unaffected() -> Result<()> {
    on_each_device(|device| {
        type Read = fn(&Tensor) -> Result<()>;
        let fences: [Read; 4] = [
            |x| x.realize(),
            |x| x.to_vec::<f32>().map(drop),
            |x| x.narrow(0, 0, 1)?.sum_all()?.item().map(drop),
            |x| x.to_device(&Device::Cpu)?.to_vec::<f32>().map(drop),
        ];
        for read in fences {
            let x = table(device);
            let before = x.add_scalar(1.0)?;
            let failed = x.index_select(0, &ids(&[5], device));
            let after = x.index_select(0, &ids(&[1], device))?;
            let first = read(&before);
            if reads_report_for(device) {
                assert!(
                    matches!(first, Err(Error::IndexOutOfBounds { index: 5, .. })),
                    "{device}: {first:?}"
                );
            } else {
                first?;
            }
            let want: Vec<f32> = (1..13).map(|v| v as f32).collect();
            for _ in 0..2 {
                assert_eq!(before.to_vec::<f32>()?, want);
                assert_eq!(after.to_vec::<f32>()?, [3.0, 4.0, 5.0]);
                after.realize()?;
            }
            // Reported or not, it stays with its tensor.
            assert_eq!(bad_index(device, "index_select", failed), 5);
            // A read has returned it, so it is not news any more.
            device.synchronize()?;
            assert_eq!(x.sum_all()?.item()?, 66.0);
        }
        Ok(())
    })
}

/// A read returns its own tensor's failure first, and an earlier one of another
/// is still to be reported.
#[test]
fn a_failed_tensor_reports_its_own_failure_before_others() -> Result<()> {
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let x = table(device);
        let (first, second) = (
            x.index_select(0, &ids(&[5], device))?,
            x.index_select(0, &ids(&[6], device))?,
        );
        assert_eq!(bad_index_once(&second), 6);
        let next = match reads_report_for(device) {
            true => x.realize(),
            false => device.synchronize(),
        };
        assert!(
            matches!(next, Err(Error::IndexOutOfBounds { index: 5, .. })),
            "{next:?}"
        );
        device.synchronize()?;
        assert_eq!((bad_index_once(&first), bad_index_once(&second)), (5, 6));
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
                            // It may be this read that another thread's bad
                            // index is reported by, but its values are its own.
                            let picked = picked.unwrap();
                            let values = loop {
                                match picked.to_vec::<f32>() {
                                    Ok(values) => break values,
                                    Err(Error::IndexOutOfBounds { index: 100.., .. })
                                        if reads_report_for(device) => {}
                                    Err(error) => panic!("{device}: {error}"),
                                }
                            };
                            let want = [0.0, 1.0, 2.0, 9.0, 10.0, 11.0];
                            assert_eq!(values, want, "{round}");
                        }
                    }
                });
            }
        });
        Ok(())
    })
}

/// The device is always a few steps behind, wherever in them its command buffers
/// begin and end. What it has found must catch up with the parameters anyway.
#[test]
fn training_without_reading_stops_however_the_steps_are_laid_out() -> Result<()> {
    on_each_device(|device| {
        for negations in 0..3 {
            for before in 0..8 {
                let mut model = Embedding::new(1, 1, device, &mut Rng::seed(1))?;
                let mut optimizer = Sgd::new(0.01);
                let one = Tensor::ones([1], DType::F32, device)?;
                for _ in 0..before {
                    drop(one.neg()?);
                }
                let (bad, good) = (ids(&[8], device), ids(&[0], device));
                let mut step = |at: usize| -> Result<()> {
                    let batch = if at == 0 { &bad } else { &good };
                    let mut loss = model.forward(batch, Mode::TRAIN)?;
                    for _ in 0..negations {
                        loss = loss.neg()?;
                    }
                    optimizer.step(&mut model, loss.reshape(())?.into_backward()?)
                };
                let stopped = (0..512).find_map(|at| step(at).err());
                assert!(
                    matches!(stopped, Some(Error::IndexOutOfBounds { index: 8, .. })),
                    "{device}, {negations} negations after {before}: {stopped:?}"
                );
                let _ = device.synchronize();
            }
        }
        Ok(())
    })
}

/// Results without elements are made without running anything, but still come
/// from their operands.
#[test]
fn an_empty_product_of_a_failed_operand_fails() -> Result<()> {
    on_each_device(|device| {
        let ones = Tensor::ones([1, 1], DType::F32, device)?;
        let empty = |bad: i64| -> Result<Tensor> {
            let x = Tensor::ones([1], DType::F32, device)?;
            let picked = x.index_select(0, &ids(&[bad], device))?;
            picked.reshape([1, 1])?.narrow(0, 0, 0)
        };
        let left = empty(5).and_then(|e| e.matmul(&ones));
        assert_eq!(bad_index(device, "empty @ ones", left), 5);
        let right = empty(6).and_then(|e| ones.matmul(&e.transpose(0, 1)?));
        assert_eq!(bad_index(device, "ones @ empty", right), 6);
        let both = empty(5).and_then(|a| a.matmul(&empty(6)?.transpose(0, 1)?));
        assert_eq!(bad_index(device, "empty @ empty", both), 5);
        for (first, second) in [(11, 12), (12, 11)] {
            let cat = empty(first).and_then(|a| Tensor::cat(&[&a, &empty(second)?], 0));
            assert_eq!(bad_index(device, "cat", cat), first);
        }
        Ok(())
    })
}

/// However many there are, a flush only succeeds once each has been returned.
#[test]
fn no_number_of_failures_makes_a_flush_succeed() -> Result<()> {
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let x = table(device);
        for count in [65, 1_500] {
            let failed = (0..count)
                .map(|i| x.index_select(0, &ids(&[100 + i], device)))
                .collect::<Result<Vec<_>>>()?;
            let last = failed.last().unwrap();
            for (i, one) in failed[..failed.len() - 1].iter().enumerate() {
                assert_eq!(bad_index_once(one), 100 + i as i64, "{device}");
            }
            let flushed = device.synchronize();
            assert!(
                flushed.is_err(),
                "{device}: the last of {count} was forgotten"
            );
            assert_eq!(bad_index_once(last), 99 + count);
            device.synchronize()?;

            // All at once, and none of them comes back.
            let failed = (0..count)
                .map(|i| x.index_select(0, &ids(&[100 + i], device)))
                .collect::<Result<Vec<_>>>()?;
            let flushed = device.synchronize();
            assert!(
                matches!(flushed, Err(Error::IndexOutOfBounds { index: 100, .. })),
                "{device}: {flushed:?}"
            );
            device.synchronize()?;
            drop(failed.last().unwrap().neg()?);
            device.synchronize()?;
        }
        Ok(())
    })
}

fn bad_index_once(x: &Tensor) -> i64 {
    match x.to_vec::<f32>() {
        Err(Error::IndexOutOfBounds { index, .. }) => index,
        other => panic!("{other:?}"),
    }
}

/// A deferred expression keeps its wrapper once it has been realized, and what is
/// known of it with it.
#[test]
fn a_step_refuses_a_realized_expression_that_failed() -> Result<()> {
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let mut model = Embedding::new(4, 3, device, &mut Rng::seed(1))?;
        let mut optimizer = Sgd::new(0.1);
        let loss = model.forward(&ids(&[9], device), Mode::TRAIN)?.sum_all()?;
        let grads = loss.backward()?;
        let scaled = {
            let _fusion = rstorch::lazy::set_fusion(true);
            grads.scale(0.5)?
        };
        model.for_each_param(&mut |_, weight| {
            assert!(scaled.wrt(weight)?.realize().is_err());
            Ok(())
        })?;
        assert!(optimizer.step(&mut model, scaled).is_err(), "{device}");
        assert_eq!(optimizer.steps(), 0);

        let spoiled = {
            let _fusion = rstorch::lazy::set_fusion(true);
            let picked = table(device).index_select(0, &ids(&[9, 0, 0, 0], device))?;
            picked.mul_scalar(2.0)?
        };
        assert!(spoiled.realize().is_err());
        model.for_each_param_mut(&mut |_, weight| weight.set(spoiled.clone()))?;
        let grads = model
            .forward(&ids(&[1], device), Mode::TRAIN)?
            .sum_all()?
            .backward()?;
        assert!(optimizer.step(&mut model, grads).is_err(), "{device}");
        assert_eq!(optimizer.steps(), 0);
        Ok(())
    })
}

/// A step that has something worse to say has not told anyone about the index.
#[test]
fn a_failure_the_step_did_not_return_is_still_to_be_reported() -> Result<()> {
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let mut layer = Linear::new(3, 4, device, &mut Rng::seed(1))?;
        let spoiled = table(device).index_select(0, &ids(&[0, 1, 2, 9], device))?;
        let healthy = layer.state_dict()?.get("weight").unwrap().clone();
        let x = Tensor::ones([1, 3], DType::F32, device)?;
        let grads = layer.forward(&x, Mode::TRAIN)?.sum_all()?.backward()?;
        layer.for_each_param_mut(&mut |path, param| match path {
            "weight" => param.set(spoiled.reshape(healthy.dims().to_vec())?),
            _ => Ok(()),
        })?;
        let mut optimizer =
            Sgd::new(0.1).group(|path| path == "bias", |group| group.lr_scale(-1.0));
        // Settle it without being given it: this read has an error of its own.
        let other = table(device).index_select(0, &ids(&[8], device))?;
        assert_eq!(bad_index_once(&other), 8);
        let refused = optimizer.step(&mut layer, grads);
        assert!(
            matches!(refused, Err(Error::InvalidArg { .. })),
            "{refused:?}"
        );
        let flushed = device.synchronize();
        assert!(
            matches!(flushed, Err(Error::IndexOutOfBounds { index: 9, .. })),
            "{device}: {flushed:?}"
        );
        Ok(())
    })
}

/// Class weights are looked up by label as well, but it is one bad label.
#[test]
fn a_weighted_loss_reports_a_bad_label_once() -> Result<()> {
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let logits = Tensor::ones([2, 2], DType::F32, device)?;
        let weights = Tensor::ones([2], DType::F32, device)?;
        let options = CrossEntropyOptions::new().with_class_weights(weights);
        let loss = logits.cross_entropy_with(&ids(&[0, 7], device), &options)?;
        assert!(matches!(
            loss.item(),
            Err(Error::IndexOutOfBounds { index: 7, .. })
        ));
        device.synchronize()
    })
}

/// Every transform, with a bad index behind its input, the function's value or
/// the vector: the derivative reports it, also where it is a zero that nothing
/// was computed for, and on whichever device it is.
#[test]
fn derivatives_of_failed_operands_fail() -> Result<()> {
    on_each_device(|device| {
        type Function<'a> = &'a dyn Fn(&Tensor) -> Result<Tensor>;
        let one = Tensor::ones([1], DType::F32, device)?;
        let pick = |x: &Tensor, bad: i64| x.index_select(0, &ids(&[bad], &x.device()));
        let functions: [(&str, Function<'_>); 5] = [
            ("linear", &|x| x.mul_scalar(3.0)),
            ("square", &|x| x.mul(x)),
            ("detached", &|x| x.detach().neg()),
            ("constant", &|_| Tensor::ones([1], DType::F32, device)),
            ("sum", &|x| x.sum_keepdim(0)),
        ];
        let transforms = |f: Function<'_>, x: &Tensor, v: &Tensor| {
            let second = |pair: Result<(Tensor, Tensor)>| pair.map(|(_, product)| product);
            [
                ("vjp", second(func::vjp(f, x, v))),
                ("jvp", second(func::jvp(f, x, v))),
                ("hvp", func::hvp(f, x, v)),
                ("grad", func::grad(f, x)),
                ("jacobian", func::jacobian(f, x)),
                ("hessian", func::hessian(f, x)),
            ]
        };
        for (name, f) in functions {
            if device.is_cpu() {
                continue;
            }
            for (transform, result) in transforms(f, &one, &pick(&one, 8)?).into_iter().take(3) {
                let what = format!("{transform} of {name}, failed vector");
                assert_eq!(bad_index(device, &what, result), 8);
            }
            for (transform, result) in transforms(f, &pick(&one, 9)?, &one) {
                let what = format!("{transform} of {name}, failed input");
                assert_eq!(bad_index(device, &what, result), 9);
            }
            let inside: Function<'_> = &|x| f(x)?.add(&pick(&one, 10)?);
            for (transform, result) in transforms(inside, &one, &one) {
                let what = format!("{transform} of {name}, failed inside");
                assert_eq!(bad_index(device, &what, result), 10);
            }
            for (transform, result) in transforms(f, &pick(&one, 9)?, &pick(&one, 8)?)
                .into_iter()
                .take(3)
            {
                let what = format!("{transform} of {name}, both");
                assert_eq!(bad_index(device, &what, result), 9);
            }
        }

        // The derivative is where the input is, and cannot carry over what the
        // device has still to find out.
        let host = Tensor::ones([1], DType::F32, &Device::Cpu)?;
        let detached = |x: &Tensor| pick(&x.to_device(device)?.detach(), 8);
        let lookup = |x: &Tensor| pick(&x.to_device(device)?, 8);
        for f in [&detached as Function<'_>, &lookup] {
            let v = one.to_device(device)?;
            for (transform, result) in [
                ("grad", func::grad(f, &host)),
                ("jacobian", func::jacobian(f, &host)),
                ("vjp", func::vjp(f, &host, &v).map(|(_, product)| product)),
                ("hvp", func::hvp(f, &host, &host)),
            ] {
                let read = result.and_then(|x| x.item());
                assert!(
                    matches!(read, Err(Error::IndexOutOfBounds { index: 8, .. })),
                    "{device}, {transform}: {read:?}"
                );
            }
            let _ = device.synchronize();
        }
        Ok(())
    })
}

/// Past the number of failures that are kept, the flush says that there were
/// more. Nothing that failed later gets ahead of those.
#[test]
fn an_overflow_of_failures_is_reported_in_its_place() -> Result<()> {
    const KEPT: i64 = 1024;
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let x = table(device);
        let fail = |index: i64| x.index_select(0, &ids(&[index], device));
        let is_overflow = |result: &Result<()>| matches!(result, Err(Error::Backend { msg, .. }) if msg.contains("deferred failures"));
        // How many there are, how many are read, and whether another comes after.
        for (count, read, later) in [
            (KEPT, KEPT - 1, false),
            (KEPT + 1, 0, true),
            (KEPT + 1, KEPT, false),
            (KEPT + 1, KEPT, true),
            (KEPT + 1, KEPT + 1, true),
        ] {
            let failed = (0..count)
                .map(|i| fail(100 + i))
                .collect::<Result<Vec<_>>>()?;
            for (i, one) in (0..).zip(&failed[..read as usize]) {
                assert_eq!(bad_index_once(one), 100 + i);
            }
            let later = later.then(|| fail(9999)).transpose()?;
            let flushed = device.synchronize();
            if read < KEPT {
                assert!(
                    matches!(flushed, Err(Error::IndexOutOfBounds { index, .. }) if index == 100 + read),
                    "{device}, {count}, {read}: {flushed:?}"
                );
            } else {
                assert!(
                    is_overflow(&flushed),
                    "{device}, {count}, {read}: {flushed:?}"
                );
            }
            device.synchronize()?;
            assert_eq!(bad_index_once(failed.last().unwrap()), 99 + count);
            if let Some(later) = later {
                assert_eq!(bad_index_once(&later), 9999);
            }
        }
        // One public call is one failure, however many lookups it makes.
        let logits = Tensor::ones([1, 2], DType::F32, device)?;
        let weights = Tensor::ones([2], DType::F32, device)?;
        let options = CrossEntropyOptions::new().with_class_weights(weights);
        let losses = (0..KEPT)
            .map(|i| logits.cross_entropy_with(&ids(&[7 + i], device), &options))
            .collect::<Result<Vec<_>>>()?;
        for (i, loss) in (0..KEPT - 1).zip(&losses) {
            assert_eq!(bad_index_once(loss), 7 + i);
        }
        let flushed = device.synchronize();
        assert!(
            matches!(flushed, Err(Error::IndexOutOfBounds { index, .. }) if index == 6 + KEPT),
            "{device}: {flushed:?}"
        );
        device.synchronize()
    })
}

/// An expression that is yet to be realized is as invalid as what it will be
/// computed from.
#[test]
fn a_step_refuses_an_expression_of_a_known_failure() -> Result<()> {
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let mut model = Embedding::new(4, 3, device, &mut Rng::seed(1))?;
        let mut optimizer = Sgd::new(0.1);
        let loss = model.forward(&ids(&[9], device), Mode::TRAIN)?.sum_all()?;
        let grads = loss.backward()?;
        model.for_each_param(&mut |_, weight| {
            assert!(grads.wrt(weight)?.realize().is_err());
            Ok(())
        })?;
        let scaled = {
            let _fusion = rstorch::lazy::set_fusion(true);
            grads.scale(0.5)?.scale(0.5)?
        };
        let stepped = optimizer.step(&mut model, scaled);
        assert!(
            matches!(stepped, Err(Error::IndexOutOfBounds { index: 9, .. })),
            "{device}: {stepped:?}"
        );
        assert_eq!(optimizer.steps(), 0);
        Ok(())
    })
}

/// A failure that another thread comes across while the step looks at its inputs
/// is known by the time it changes the first of them.
#[test]
fn a_step_sees_what_is_found_out_while_it_looks() -> Result<()> {
    on_each_device(|device| {
        if device.is_cpu() {
            return Ok(());
        }
        let mut layer = Linear::new(3, 4, device, &mut Rng::seed(1))?;
        let x = Tensor::ones([1, 3], DType::F32, device)?;
        let grads = layer.forward(&x, Mode::TRAIN)?.sum_all()?.backward()?;
        let dims = layer.state_dict()?.get("weight").unwrap().dims().to_vec();
        let spoiled = table(device).index_select(0, &ids(&[0, 1, 2, 81], device))?;
        layer.for_each_param_mut(&mut |path, param| match path {
            "weight" => param.set(spoiled.reshape(dims.clone())?),
            _ => Ok(()),
        })?;
        // The bias comes after the weight.
        let there = *device;
        let mut optimizer = Sgd::new(0.1).group(
            move |path| {
                if path == "bias" {
                    let found = std::thread::spawn(move || there.synchronize()).join();
                    assert!(found.unwrap().is_err());
                }
                false
            },
            |group| group,
        );
        let stepped = optimizer.step(&mut layer, grads);
        assert!(
            matches!(stepped, Err(Error::IndexOutOfBounds { index: 81, .. })),
            "{device}: {stepped:?}"
        );
        assert_eq!(optimizer.steps(), 0);
        Ok(())
    })
}
