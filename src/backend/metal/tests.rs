use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, atomic::Ordering};

use super::{COMMIT_THRESHOLD, MTLDevice as _, MTLLibrary as _};
use crate::backend::conformance::{self, Call, generated};
use crate::backend::faults::PRIVATE_ORDINAL;
use crate::backend::{ArgReduceOp, BackendOps as _, FusedOp, ReduceOp, View, dispatch};
use crate::layout::Layout;
use crate::nn::{Forward, Linear, Mode, Module, Param, Visitor, VisitorMut};
use crate::optim::{Adam, AdamW, Sgd};
use crate::rng::Rng;
use crate::storage::{CpuStorage, Storage};
use crate::{DType, Device, Error, Tensor};

const METAL: Device = Device::Metal(0);
static HARDWARE_LANE: Mutex<()> = Mutex::new(());

/// Device 0 with a context for tests that leave a bad index behind. Any read on
/// the same context may report it, and tests elsewhere read [`METAL`] without
/// taking the lane.
pub(crate) const SPOILED: Device = Device::Metal(PRIVATE_ORDINAL + 7);

/// Device 0 with a context for tests that count what it does.
const COUNTED: Device = Device::Metal(PRIVATE_ORDINAL + 8);

fn counted() -> Arc<super::Context> {
    super::context(PRIVATE_ORDINAL + 8).unwrap()
}

/// Serialize hardware tests, but make ordinary no-GPU development runs
/// pass cleanly. A panic in one hardware test does not stop the others: a test
/// that skipped itself for it would be reported as passed.
pub(crate) fn hardware_lane() -> Option<MutexGuard<'static, ()>> {
    if std::env::var_os("RSTORCH_SKIP_METAL_TESTS").is_some() {
        eprintln!("skipping Metal hardware test: RSTORCH_SKIP_METAL_TESTS is set");
        return None;
    }
    let guard = HARDWARE_LANE.lock().unwrap_or_else(PoisonError::into_inner);
    Tensor::zeros([1], DType::F32, &METAL).unwrap_or_else(|error| {
        panic!(
            "Metal is enabled but device initialization failed: {error}. Set \
             RSTORCH_SKIP_METAL_TESTS=1 only when this test environment intentionally has no Metal device"
        )
    });
    Some(guard)
}

#[test]
fn storage_transfer_and_strided_copy_run_on_hardware() {
    let Some(_lane) = hardware_lane() else { return };
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], &METAL)
        .expect("Metal device 0 must exist in the hardware lane");
    assert_eq!(x.device(), METAL);
    assert_eq!(x.dtype(), DType::F32);
    assert_eq!(
        x.transpose(0, 1).unwrap().to_vec::<f32>().unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn cat_and_stack_are_device_side() {
    let Some(_lane) = hardware_lane() else { return };
    let a = Tensor::from_vec(vec![1i64, 2], [2], &METAL).unwrap();
    let b = Tensor::from_vec(vec![3i64, 4], [2], &METAL).unwrap();
    assert_eq!(
        Tensor::cat(&[&a, &b], 0).unwrap().to_vec::<i64>().unwrap(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        Tensor::stack(&[&a, &b], 1)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        vec![1, 3, 2, 4]
    );
}

#[test]
fn invalid_ordinal_is_a_structured_backend_error() {
    let err = Tensor::zeros([1], DType::F32, &Device::Metal(usize::MAX));
    assert!(matches!(
        err,
        Err(Error::Backend {
            op: "metal_device",
            ..
        })
    ));
}

/// `expected` names the backend that was asked for; `got` names the
/// storage that actually turned up. Reporting `view.device()` on both
/// sides printed "expected cpu, got cpu" and never mentioned Metal at
/// all, so the two sides are pinned here to differ.
#[test]
fn device_mismatch_names_the_backend_that_was_asked_for() {
    let Some(_lane) = hardware_lane() else { return };
    let host = Tensor::from_vec(vec![1.0f32, 2.0], [2], &Device::Cpu).unwrap();
    let Err(error) = dispatch::backend(METAL).copy_strided(host.view()) else {
        panic!("the Metal backend must not read CPU storage")
    };
    assert_eq!(
        error.to_string(),
        "copy_strided: device mismatch: expected metal:0, got cpu"
    );
    let Error::DeviceMismatch { op, expected, got } = error else {
        panic!("a CPU view must be refused with a device mismatch")
    };
    assert_eq!(op, "copy_strided");
    assert_eq!(expected, METAL);
    assert_eq!(got, Device::Cpu);
    assert_ne!(expected, got);
}

/// The name of a pipeline taken from the cache, for the coverage gate.
pub(super) fn kernel_name(context: &super::Context, pipeline: &super::MetalPipelineRef) -> String {
    let pipelines = context.pipelines.lock().unwrap();
    let (key, _) = pipelines
        .iter()
        .find(|(_, cached)| std::ptr::eq(&****cached, pipeline))
        .expect("every dispatched pipeline comes from the cache");
    key.shader_name()
}

/// Compile other shaders than the backend's own.
fn compile(source: &str, version: Option<super::MTLLanguageVersion>) -> super::MetalLibrary {
    let options = super::MTLCompileOptions::new();
    if let Some(version) = version {
        options.setLanguageVersion(version);
    }
    let source = super::NSString::from_str(source);
    let device = &super::context(0).unwrap().raw;
    let library = device.newLibraryWithSource_options_error(&source, Some(&options));
    library.unwrap_or_else(|error| panic!("{error}")).into()
}

fn pipeline_from(library: &super::MetalLibrary, kernel: &str) -> Arc<super::MetalPipeline> {
    let function = library
        .newFunctionWithName(&super::NSString::from_str(kernel))
        .unwrap();
    let device = &super::context(0).unwrap().raw;
    let pipeline = device.newComputePipelineStateWithFunction_error(&function);
    Arc::new(pipeline.unwrap().into())
}

/// Every kernel in the compiled shader library.
fn declared_kernels() -> BTreeSet<String> {
    let names = super::context(0).unwrap().library.functionNames();
    names.iter().map(|name| name.to_string()).collect()
}

#[test]
fn required_backend_table_matches_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    let report = conformance::run_device(METAL);
    eprintln!(
        "Metal conformance: {} matched, {} expected unsupported, {} unexpected skips, {} failed",
        report.matched.len(),
        report.expected_unsupported.len(),
        report.skipped.len(),
        report.failures.len()
    );
    assert!(
        report.skipped.is_empty(),
        "unexpected skips: {:?}",
        report.skipped
    );
    report.into_result(METAL).unwrap();
}

/// The seeded cases, and with them every shader. Matmuls also run the kernels
/// a GPU without simdgroup matrices gets, which this one may never pick.
#[test]
fn generated_cases_match_cpu_and_reach_every_kernel() {
    let Some(_lane) = hardware_lane() else { return };
    let metal = super::MetalBackend { ordinal: 0 };
    let excused: &[_] = if super::context(0).unwrap().simdgroup_matrix {
        &[]
    } else {
        &[
            ("gemm_f16", "needs simdgroup matrices"),
            ("gemm_f32", "needs simdgroup matrices"),
            ("conv_gemm_f16", "needs simdgroup matrices"),
            ("conv_gemm_f16_to_f32", "needs simdgroup matrices"),
            ("conv_gemm_f32", "needs simdgroup matrices"),
        ]
    };
    generated::check(METAL, &declared_kernels(), excused, |seeds| {
        let matmuls = seeds
            .clone()
            .filter(|&seed| matches!(generated::generate(seed).call, Call::Matmul));
        let mut failures = generated::run(METAL, matmuls, |_, views| {
            let product = metal.matmul_with(views[0], views[1], false)?;
            Ok(vec![product])
        });
        // Whatever may take several command buffers, forced to.
        let split = seeds.clone().filter(|&seed| {
            matches!(
                generated::generate(seed).call,
                Call::Reduce(..) | Call::ArgReduce(..) | Call::Matmul
            )
        });
        failures.extend(generated::run(METAL, split, |call, views| {
            let stored = views.iter().all(|view| {
                matches!(view.dtype(), DType::F32 | DType::F16 | DType::I64)
                    && view.layout().num_elements() != 0
            });
            let storage = match (call, views) {
                (&Call::Reduce(op, axis), [x]) if stored && super::runs_in_order(op, x.dtype()) => {
                    metal.long_reduce(op, *x, axis, 3)?
                }
                (&Call::ArgReduce(op, axis), [x]) if stored => {
                    metal.arg_reduce_by(op, *x, axis, 3)?
                }
                (Call::Matmul, [lhs, rhs]) if stored => {
                    let gemm = super::context(0)?.simdgroup_matrix;
                    metal.long_matmul(*lhs, *rhs, gemm, 16)?
                }
                _ => return call.apply(&metal, views),
            };
            Ok(vec![storage])
        }));
        for product in [false, true] {
            let convs = seeds
                .clone()
                .filter(|&seed| matches!(generated::generate(seed).call, Call::Conv(..)));
            failures.extend(generated::run(METAL, convs, |call, views| {
                let Call::Conv(op, params) = call else {
                    unreachable!()
                };
                Ok(vec![metal.conv_with(*op, views, params, Some(product))?])
            }));
        }
        failures
    });
}

/// The row kernels again, compiled so that some threads of a group stall after
/// every barrier. A kernel with all the barriers it needs cannot tell; one that
/// reads scratch memory another thread may already be reusing always loses.
#[test]
fn row_kernels_match_cpu_however_they_are_scheduled() {
    const BARRIER: &str = "threadgroup_barrier(mem_flags::mem_threadgroup);";
    const ROW_KERNELS: &str = "#define PARALLEL_WIDTH 256";
    // Two in each of the shared sum, max and min, and one in `layer_norm`.
    const BARRIERS: usize = 7;
    if !generated::stalled_rows_enabled() {
        return;
    }
    let Some(_lane) = hardware_lane() else { return };
    let context = super::context(0).unwrap();
    let (before, row_kernels) = super::SOURCE.split_once(ROW_KERNELS).unwrap();
    assert_eq!(
        row_kernels.matches(BARRIER).count(),
        BARRIERS,
        "a barrier was added, removed, or spelled differently, and would not be stalled"
    );
    let row_kernels = row_kernels.replace(BARRIER, &format!("{BARRIER}stall(tid);"));
    let keys = || {
        let bases = [
            "reduce_parallel",
            "softmax_parallel",
            "layer_norm_parallel",
            "layer_norm_backward_parallel",
        ];
        bases.into_iter().flat_map(|base| {
            [DType::F16, DType::F32].map(|dtype| super::PipelineKey::Typed(base, dtype))
        })
    };
    for stalled in ["tid < 32", "tid >= 32"] {
        let stall = format!(
            "static void stall(uint tid) {{ volatile uint x = tid; \
             if ({stalled}) for (uint i = 0; i < 500; ++i) x = x * 5 + 1; }}"
        );
        let library = compile(
            &format!("{before}{stall}\n{ROW_KERNELS}{row_kernels}"),
            None,
        );
        for key in keys() {
            let pipeline = pipeline_from(&library, &key.shader_name());
            context.pipelines.lock().unwrap().insert(key, pipeline);
        }
        let failures = generated::run_wide_rows(METAL, 8, 3);
        // The next use compiles the real ones again.
        for key in keys() {
            context.pipelines.lock().unwrap().remove(&key);
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

/// A documented divergence from the CPU, here so that a change is noticed.
#[test]
fn subnormals_count_as_zero() {
    let Some(_lane) = hardware_lane() else { return };
    let zero = conformance::treats_subnormals_as_zero(METAL).unwrap();
    assert_eq!(zero, [true, true, true]);
}

/// Parameters that are views of a larger table: its head, its middle, and a
/// transposed part. The dense one before them would be updated already if one of
/// the others failed the step.
struct Views {
    params: [Param; 4],
}

impl Module for Views {
    fn visit(&self, v: &mut Visitor) {
        for (name, param) in ["dense", "head", "middle", "transposed"]
            .iter()
            .zip(&self.params)
        {
            v.param(name, param);
        }
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        for (name, param) in ["dense", "head", "middle", "transposed"]
            .iter()
            .zip(&mut self.params)
        {
            v.param(name, param);
        }
    }
}

#[test]
fn optimizers_step_parameters_that_are_views() {
    type Step = Box<dyn FnMut(&mut Views, crate::Grads) -> crate::Result<()>>;
    let Some(_lane) = hardware_lane() else { return };
    let sgd = |mut opt: Sgd| -> Step { Box::new(move |model, grads| opt.step(model, grads)) };
    let adam = |mut opt: Adam| -> Step { Box::new(move |model, grads| opt.step(model, grads)) };
    let optimizer = |kind| match kind {
        "Sgd" => sgd(Sgd::new(0.1)),
        "Sgd with momentum" => sgd(Sgd::new(0.1).momentum(0.9)),
        "Adam" => adam(Adam::new(0.1)),
        _ => adam(AdamW::new(0.1, 0.01)),
    };
    let run = |kind, dtype, device: &Device| {
        let table = small_integers(dtype, &[6, 5], device);
        let mut model = Views {
            params: [
                table.contiguous().unwrap(),
                table.narrow(0, 0, 2).unwrap(),
                table.narrow(0, 2, 3).unwrap(),
                table.narrow(0, 1, 4).unwrap().transpose(0, 1).unwrap(),
            ]
            .map(Param::new),
        };
        let mut step = optimizer(kind);
        for _ in 0..3 {
            let terms = model.params.each_ref().map(|param| {
                let x = param.get(Mode::TRAIN);
                x.mul(&x).unwrap().sum_all().unwrap()
            });
            let [a, b, c, d] = &terms;
            let loss = a.add(b).unwrap().add(c).unwrap().add(d).unwrap();
            step(&mut model, loss.backward().unwrap()).unwrap();
        }
        (table, model.params.map(|param| param.value().clone()))
    };
    for kind in ["Sgd", "Sgd with momentum", "Adam", "AdamW"] {
        for dtype in [DType::F32, DType::F16] {
            let (cpu_table, cpu) = run(kind, dtype, &Device::Cpu);
            let (metal_table, metal) = run(kind, dtype, &METAL);
            let tol = if dtype == DType::F16 { 2e-3 } else { 1e-5 };
            for (at, (c, m)) in cpu.iter().zip(&metal).enumerate() {
                assert_eq!(c.shape(), m.shape());
                assert_floats_match(&format!("{kind} {dtype} parameter {at}"), c, m, tol);
            }
            assert_floats_match("the table itself", &cpu_table, &metal_table, 0.0);
        }
    }
}

/// A documented divergence from the CPU, which adds F32 values in F64: here they
/// are added in F32, and from 64 on as partial sums.
#[test]
fn sums_overflow_like_f32() {
    let Some(_lane) = hardware_lane() else { return };
    let sum = |data: Vec<f32>, device| {
        let x = Tensor::from_vec(data.clone(), [data.len()], &device).unwrap();
        x.sum(0).unwrap().item().unwrap()
    };
    let alternating = [3e38f32, -3e38].repeat(2);
    let halves = [[3e38f32; 32], [-3e38; 32]].concat();
    assert_eq!(sum(alternating.clone(), Device::Cpu), 0.0);
    assert_eq!(sum(alternating, METAL), 0.0);
    assert_eq!(sum(halves.clone(), Device::Cpu), 0.0);
    assert!(sum(halves, METAL).is_nan());
}

/// A dtype this backend cannot honor must be an `Unsupported`, never any
/// other error.
///
/// The whole "loudly declined vs. actually failed" distinction the
/// conformance runner draws — and the op layer's fallback to a composed
/// form for a fused variant — keys off this one error variant. `binary`
/// used to fall through to the shared `encode_binary` path for `Bool`,
/// where the missing `binary_bool` shader surfaced as a `Backend`
/// shader-lookup error instead; the harness never noticed, because the CPU
/// reference declines the same row first and the runner short-circuits on
/// whichever side reports `Unsupported`.
#[test]
fn declined_dtypes_report_unsupported_and_not_another_error() {
    let Some(_lane) = hardware_lane() else { return };
    let mask = Tensor::from_vec(vec![true, false, true, true], [2, 2], &METAL).unwrap();
    let other = Tensor::from_vec(vec![true, true, false, true], [2, 2], &METAL).unwrap();
    for (label, result) in [
        ("add", mask.add(&other)),
        ("sub", mask.sub(&other)),
        ("mul", mask.mul(&other)),
        ("div", mask.div(&other)),
        ("maximum", mask.maximum(&other)),
        ("minimum", mask.minimum(&other)),
        ("add_scalar", mask.add_scalar(1.0)),
        ("neg", mask.neg()),
        ("matmul", mask.matmul(&other)),
        ("sum", mask.sum(0)),
        ("argmax", mask.argmax(0)),
    ] {
        match result {
            Err(Error::Unsupported { .. }) => {}
            Err(other) => panic!("{label} on Bool must be Unsupported, got {other:?}"),
            Ok(_) => panic!("{label} on Bool must be declined"),
        }
    }
    // …and a dtype the device has no storage for is refused at the door.
    for dtype in [DType::BF16, DType::F64] {
        assert!(matches!(
            Tensor::zeros([2], dtype, &METAL),
            Err(Error::Unsupported { .. })
        ));
    }
}

/// `tanh` saturates to ±1 at the infinities, on both backends.
///
/// MSL evaluates `tanh`'s positive branch as `(exp(2x)-1)/(exp(2x)+1)`,
/// which is `inf/inf` — a NaN — at `+inf`, while `-inf` correctly gives
/// `-1`. The asymmetry is what makes it survive casual testing: a
/// saturated activation turned into a NaN on Metal and into a `1.0` on
/// CPU, so the same model diverged on one backend only. NaN must still
/// propagate.
#[test]
fn saturating_tanh_matches_the_cpu_through_the_overflow_region() {
    let Some(_lane) = hardware_lane() else { return };
    // The finite values matter as much as the infinities: MSL's tanh
    // returned a silently wrong *0* on [43.75, 44.25] and NaN from 44.5 up,
    // both of which an infinity-only test walks straight past. This steps
    // through the whole broken region and across the saturation threshold
    // the kernel now uses.
    let mut data = vec![f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -0.0];
    let mut probe = 9.0f32;
    while probe <= 45.0 {
        data.push(probe);
        data.push(-probe);
        probe += 0.25;
    }
    let n = data.len();
    let run = |device: &Device| {
        Tensor::from_vec(data.clone(), [n], device)
            .unwrap()
            .tanh()
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    };
    let cpu = run(&Device::Cpu);
    let metal = run(&METAL);

    // Metal must agree with the CPU reference bit for bit. Note tanh(9) is
    // 0.99999994 in f32, not 1.0, so "saturates" is only asserted where it
    // is actually true — the differential is what covers the rest.
    for (i, &v) in data.iter().enumerate() {
        if cpu[i].is_nan() && metal[i].is_nan() {
            continue;
        }
        assert_eq!(
            cpu[i].to_bits(),
            metal[i].to_bits(),
            "tanh({v}): cpu {} vs metal {}",
            cpu[i],
            metal[i]
        );
    }
    assert_eq!(cpu[0], 1.0, "tanh(+inf) must saturate to 1");
    assert_eq!(cpu[1], -1.0, "tanh(-inf) must saturate to -1");
    assert!(cpu[2].is_nan(), "tanh(NaN) must stay NaN");
    assert_eq!(cpu[3], 0.0, "tanh(0) must be 0");
    assert_eq!(
        cpu[4].to_bits(),
        (-0.0f32).to_bits(),
        "tanh(-0) keeps its sign"
    );
    // The values that were wrong before: 0 on [43.75, 44.25], NaN above.
    for (i, &v) in data.iter().enumerate().skip(5) {
        if v.abs() >= 10.0 {
            let want = if v > 0.0 { 1.0 } else { -1.0 };
            assert_eq!(metal[i], want, "tanh({v}) must saturate to {want}");
        }
    }
}

#[test]
fn async_submission_batches_defers_waits_and_reaps() {
    const METAL: Device = COUNTED;
    let Some(_lane) = hardware_lane() else { return };
    let counters = &counted().counters;
    let before_dispatch = counters.dispatches.load(Ordering::Relaxed);
    let before_commit = counters.commits.load(Ordering::Relaxed);
    let before_wait = counters.waits.load(Ordering::Relaxed);
    let mut value = Tensor::ones([16], DType::F32, &METAL).unwrap();
    for _ in 0..COMMIT_THRESHOLD + 8 {
        value = value.add_scalar(1.0).unwrap();
    }
    assert_eq!(
        counters.waits.load(Ordering::Relaxed),
        before_wait,
        "device-ordered operations must not wait"
    );
    assert!(
        counters.commits.load(Ordering::Relaxed) > before_commit,
        "the threshold must commit without waiting"
    );
    assert_eq!(
        value.to_vec::<f32>().unwrap(),
        vec![(COMMIT_THRESHOLD + 9) as f32; 16]
    );
    assert!(counters.waits.load(Ordering::Relaxed) > before_wait);
    assert!(counters.dispatches.load(Ordering::Relaxed) - before_dispatch >= COMMIT_THRESHOLD + 8);
    assert!(counters.max_dispatches_per_buffer.load(Ordering::Relaxed) >= COMMIT_THRESHOLD);
    let context = super::context(0).unwrap();
    let submission = context.submission.lock().unwrap();
    assert!(submission.open.is_none());
    assert!(
        submission.pending.is_empty(),
        "host read must reap pending buffers"
    );
    drop(submission);
    eprintln!(
        "async counters: dispatches={}, commits={}, waits={}, max_dispatches_per_buffer={}, max_pending={}",
        counters.dispatches.load(Ordering::Relaxed) - before_dispatch,
        counters.commits.load(Ordering::Relaxed) - before_commit,
        counters.waits.load(Ordering::Relaxed) - before_wait,
        counters.max_dispatches_per_buffer.load(Ordering::Relaxed),
        counters.max_pending.load(Ordering::Relaxed),
    );
}

#[test]
fn cat_and_stack_do_not_cross_the_host_boundary() {
    const METAL: Device = COUNTED;
    let Some(_lane) = hardware_lane() else { return };
    let counters = &counted().counters;
    let input_count = counters.transfer_in.load(Ordering::Relaxed);
    let output_count = counters.transfer_out.load(Ordering::Relaxed);
    let a = Tensor::ones([2, 3], DType::F32, &METAL).unwrap();
    let b = Tensor::full([2, 3], 2.0, DType::F32, &METAL).unwrap();
    let cat = Tensor::cat(&[&a, &b], 0).unwrap();
    let stack = Tensor::stack(&[&a, &b], 1).unwrap();
    assert_eq!(cat.device(), METAL);
    assert_eq!(stack.device(), METAL);
    assert_eq!(counters.transfer_in.load(Ordering::Relaxed), input_count);
    assert_eq!(counters.transfer_out.load(Ordering::Relaxed), output_count);
}

#[test]
fn fused_mixed_layer_norm_and_optimizers_match_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    let metal = dispatch::backend(METAL);
    let cpu = dispatch::backend(Device::Cpu);

    let x = Tensor::from_vec(
        vec![
            half::f16::from_f32(1.0),
            half::f16::from_f32(2.0),
            half::f16::from_f32(4.0),
            half::f16::from_f32(-1.0),
            half::f16::from_f32(0.5),
            half::f16::from_f32(3.0),
        ],
        [2, 3],
        &METAL,
    )
    .unwrap();
    let weight = Tensor::ones([3], DType::F16, &METAL).unwrap();
    let bias = Tensor::zeros([3], DType::F16, &METAL).unwrap();
    let outputs = metal
        .fused(
            FusedOp::LayerNorm,
            &[x.view(), weight.view(), bias.view()],
            &[1e-5, 1.0],
        )
        .unwrap();
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0].dtype(), DType::F16);
    assert_eq!(outputs[1].dtype(), DType::F32);
    assert_eq!(outputs[2].dtype(), DType::F32);

    let layouts = [
        Layout::contiguous([2, 3]).unwrap(),
        Layout::contiguous([2, 3]).unwrap(),
        Layout::contiguous([2, 1]).unwrap(),
    ];
    let y = metal
        .transfer_out(View::new(&outputs[0], &layouts[0]))
        .unwrap();
    let xhat = metal
        .transfer_out(View::new(&outputs[1], &layouts[1]))
        .unwrap();
    let inv = metal
        .transfer_out(View::new(&outputs[2], &layouts[2]))
        .unwrap();
    assert_eq!(y.dtype(), DType::F16);
    assert_eq!(xhat.dtype(), DType::F32);
    assert_eq!(inv.dtype(), DType::F32);

    let host_param = crate::storage::CpuStorage::F16(std::sync::Arc::new(vec![
        half::f16::from_f32(1.0),
        half::f16::from_f32(2.0),
    ]));
    let host_grad = crate::storage::CpuStorage::F16(std::sync::Arc::new(vec![
        half::f16::from_f32(0.5),
        half::f16::from_f32(-0.25),
    ]));
    for backend in [cpu, metal] {
        let p = backend.transfer_in(host_param.clone()).unwrap();
        let g = backend.transfer_in(host_grad.clone()).unwrap();
        let layout = Layout::contiguous([2]).unwrap();
        let next = backend
            .fused(
                FusedOp::SgdStep,
                &[View::new(&p, &layout), View::new(&g, &layout)],
                &[0.1, 0.9, 0.0],
            )
            .unwrap();
        assert_eq!(next.len(), 2);
        let values = backend.transfer_out(View::new(&next[0], &layout)).unwrap();
        let crate::storage::CpuStorage::F16(values) = values else {
            panic!("fused SGD changed parameter dtype")
        };
        assert!((values[0].to_f32() - 0.950_2).abs() < 2e-3);
        assert!((values[1].to_f32() - 2.025).abs() < 2e-3);
    }
}

#[test]
fn conv_and_pool_backward_execute_on_metal() {
    let Some(_lane) = hardware_lane() else { return };
    let x = Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        [1, 1, 3, 3],
        &METAL,
    )
    .unwrap()
    .traced()
    .unwrap();
    let w = Tensor::from_vec(vec![1.0f32, -1.0, 0.5, 2.0], [1, 1, 2, 2], &METAL)
        .unwrap()
        .traced()
        .unwrap();
    let loss = x
        .conv2d(&w, (1, 1), (0, 0), (1, 1))
        .unwrap()
        .sum_all()
        .unwrap();
    let grads = loss.backward().unwrap();
    assert_eq!(
        grads.wrt_input(&x).unwrap().to_vec::<f32>().unwrap(),
        vec![1.0, 0.0, -1.0, 1.5, 2.5, 1.0, 0.5, 2.5, 2.0]
    );
    assert_eq!(
        grads.wrt_input(&w).unwrap().to_vec::<f32>().unwrap(),
        vec![12.0, 16.0, 24.0, 28.0]
    );

    let pooled = x.max_pool2d((2, 2), (1, 1), (0, 0)).unwrap();
    let pool_grads = pooled.sum_all().unwrap().backward().unwrap();
    assert_eq!(
        pool_grads.wrt_input(&x).unwrap().to_vec::<f32>().unwrap(),
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    );

    let avg = x.avg_pool2d((2, 2), (1, 1), (0, 0)).unwrap();
    let avg_grads = avg.sum_all().unwrap().backward().unwrap();
    assert_eq!(
        avg_grads.wrt_input(&x).unwrap().to_vec::<f32>().unwrap(),
        vec![0.25, 0.5, 0.25, 0.5, 1.0, 0.5, 0.25, 0.5, 0.25]
    );
}

/// Bounds checks run on the device, so the indexing call succeeds. Its result
/// reports the bad index when it is read, or if nothing is left of that, the next
/// host boundary does.
#[test]
fn index_family_reports_public_bounds_errors() {
    const METAL: Device = SPOILED;
    let Some(_lane) = hardware_lane() else { return };
    let _ = METAL.synchronize();
    let backend = dispatch::backend(METAL);
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &METAL).unwrap();

    // Read any device tensor back; the pending verdict surfaces here.
    let host_boundary = || x.to_vec::<f32>();

    for index in [-1i64, 3] {
        let indices = Tensor::from_vec(vec![index], [1], &METAL).unwrap();
        // The op itself now succeeds: it has only *encoded* the check.
        let selected = x.index_select(0, &indices).unwrap();
        assert!(matches!(
            selected.to_vec::<f32>(),
            Err(Error::IndexOutOfBounds {
                op: "index_select",
                index: got,
                axis: 0,
                size: 3,
            }) if got == index
        ));

        let base = Tensor::zeros([3], DType::F32, &METAL).unwrap();
        let src = Tensor::ones([1], DType::F32, &METAL).unwrap();
        backend
            .index_add(base.view(), 0, indices.view(), src.view())
            .expect("index_add encodes its check rather than resolving it");
        assert!(matches!(
            host_boundary(),
            Err(Error::IndexOutOfBounds { op: "index_add", index: got, .. }) if got == index
        ));
    }

    let matrix = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2], &METAL).unwrap();
    for index in [-1i64, 2] {
        let bad = Tensor::from_vec(vec![0i64, index], [1, 2], &METAL).unwrap();
        let gathered = matrix.gather(1, &bad).unwrap();
        assert!(matches!(
            gathered.to_vec::<f32>(),
            Err(Error::IndexOutOfBounds { op: "gather", index: got, .. }) if got == index
        ));

        let src = Tensor::ones([1, 2], DType::F32, &METAL).unwrap();
        backend
            .scatter_add(matrix.view(), 1, bad.view(), src.view())
            .expect("scatter_add encodes its check rather than resolving it");
        assert!(matches!(
            host_boundary(),
            Err(Error::IndexOutOfBounds { op: "scatter_add", index: got, .. }) if got == index
        ));
    }

    // The queue is clean once every verdict has been collected, so a valid
    // program that follows is unaffected by the failures above.
    assert_eq!(host_boundary().unwrap(), vec![1.0, 2.0, 3.0]);
}

/// A single host boundary reports the **first** failure in program order that no
/// call has returned, not the last.
#[test]
fn deferred_bounds_checks_batch_and_report_in_program_order() {
    const METAL: Device = SPOILED;
    let Some(_lane) = hardware_lane() else { return };
    let _ = METAL.synchronize();
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &METAL).unwrap();
    let good = Tensor::from_vec(vec![0i64], [1], &METAL).unwrap();
    let first_bad = Tensor::from_vec(vec![7i64], [1], &METAL).unwrap();
    let second_bad = Tensor::from_vec(vec![9i64], [1], &METAL).unwrap();

    // Three indexed ops encoded back to back, none of them synchronizing.
    let _ = x.index_select(0, &good).unwrap();
    let _ = x.index_select(0, &first_bad).unwrap();
    let _ = x.index_select(0, &second_bad).unwrap();

    assert!(matches!(
        x.to_vec::<f32>(),
        Err(Error::IndexOutOfBounds { index: 7, .. })
    ));
    assert_eq!(x.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0]);
}

/// [`Device::synchronize`] and [`Tensor::realize`] exist to surface a deferred
/// verdict *before* a host read, whether or not anything is left that could be
/// read.
///
/// Under `hardware_lane()` because both report for the whole device.
#[test]
fn an_explicit_flush_reports_a_deferred_bounds_verdict() {
    const METAL: Device = SPOILED;
    let Some(_lane) = hardware_lane() else { return };
    let _ = METAL.synchronize();
    let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &METAL).unwrap();
    let bad = Tensor::from_vec(vec![7i64], [1], &METAL).unwrap();
    let _ = x.index_select(0, &bad).unwrap();

    // No host read above: the verdict is encoded but unread, and the
    // flush is what has to produce it.
    assert!(matches!(
        METAL.synchronize(),
        Err(Error::IndexOutOfBounds { index: 7, .. })
    ));
    // Collected, not sticky — the device is usable again.
    METAL.synchronize().unwrap();
    assert_eq!(x.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0]);

    // `Tensor::realize` is the same flush spelled on a tensor.
    let y = Tensor::from_vec(vec![4.0f32, 5.0], [2], &METAL).unwrap();
    let worse = Tensor::from_vec(vec![9i64], [1], &METAL).unwrap();
    let _ = y.index_select(0, &worse).unwrap();
    assert!(matches!(
        y.realize(),
        Err(Error::IndexOutOfBounds { index: 9, .. })
    ));
    y.realize().unwrap();
    assert_eq!(y.to_vec::<f32>().unwrap(), vec![4.0, 5.0]);
}

/// Results without elements add dependencies but no dispatch. They must not pile
/// up, neither until the next one nor behind command buffers that take long.
#[test]
fn a_loop_of_empty_results_keeps_a_bounded_journal() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL + 10);
    let context = super::context(PRIVATE_ORDINAL + 10).unwrap();
    let edges = || {
        let submission = super::lock(&context.submission);
        let open = submission.open.iter().map(|open| &open.journal);
        let pending = submission.pending.iter().map(|pending| &pending.journal);
        let journals: Vec<_> = pending.chain(open).collect();
        let metadata: usize = journals.iter().map(|journal| journal.metadata).sum();
        assert_eq!(metadata, submission.metadata);
        journals.iter().map(|j| j.edges.len()).sum::<usize>()
    };
    for busy in [false, true] {
        let mut empty = Tensor::zeros([0, 3], DType::F32, &device).unwrap();
        let bad = Tensor::from_vec(vec![5i64], [1], &device).unwrap();
        let one = Tensor::ones([1, 3], DType::F32, &device).unwrap();
        device.synchronize().unwrap();
        super::lock(&context.submission).held = busy;
        // Without anything in flight there is no journal to add to.
        let failed = one.index_select(0, &bad).unwrap();
        super::commit_open(&context, &mut super::lock(&context.submission));
        empty = Tensor::cat(&[&empty, &failed.narrow(0, 0, 0).unwrap()], 0).unwrap();
        let mut most = 0;
        for _ in 0..3 * super::MAX_METADATA {
            empty = empty.neg().unwrap();
            most = most.max(edges());
        }
        assert!(
            most <= super::MAX_METADATA + COMMIT_THRESHOLD,
            "{busy}: {most}"
        );
        assert!(!busy || most >= super::MAX_METADATA, "{most}");
        super::lock(&context.submission).held = false;
        // Nothing was lost on the way.
        let read = empty.to_vec::<f32>();
        assert!(
            matches!(read, Err(Error::IndexOutOfBounds { index: 5, .. })),
            "{read:?}"
        );
        assert_eq!(edges(), 0);
    }
}

#[test]
fn a_command_buffer_that_cannot_be_created_is_an_error() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL + 2);
    let context = super::context(PRIVATE_ORDINAL + 2).unwrap();
    let x = Tensor::from_vec(vec![1.0f32, 2.0], [2], &device).unwrap();
    let ids = Tensor::from_vec(vec![1i64], [1], &device).unwrap();
    type Op<'a> = &'a dyn Fn() -> crate::Result<Tensor>;
    let ops: [Op<'_>; 2] = [&|| x.add(&x), &|| x.index_select(0, &ids)];
    for op in ops {
        device.synchronize().unwrap();
        context.creation_fault.arm(0, 1);
        assert!(matches!(
            op(),
            Err(Error::Backend {
                op: "metal_command",
                ..
            })
        ));
        assert!(op().unwrap().to_vec::<f32>().is_ok());
    }
}

#[test]
fn gelu_matches_cpu_on_adversarial_inputs() {
    let Some(_lane) = hardware_lane() else { return };
    let mut values: Vec<f32> = (-12_000..=12_000)
        .map(|value| value as f32 / 1000.0)
        .collect();
    values.extend([
        -12.0f32,
        -8.0,
        -5.0,
        -3.0,
        -1.0,
        -0.1,
        -1e-4,
        -f32::EPSILON,
        0.0,
        f32::EPSILON,
        1e-4,
        0.1,
        1.0,
        3.0,
        5.0,
        8.0,
        12.0,
    ]);
    let cpu = Tensor::from_vec(values.clone(), [values.len()], &Device::Cpu)
        .unwrap()
        .gelu()
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let metal = Tensor::from_vec(values.clone(), [cpu.len()], &METAL)
        .unwrap()
        .gelu()
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let mut max_abs = 0.0f32;
    let mut max_ulp = 0u32;
    for (index, ((&input, &want), &got)) in values.iter().zip(&cpu).zip(&metal).enumerate() {
        max_abs = max_abs.max((want - got).abs());
        if input.abs() <= 5.0
            && want.abs() >= 1e-4
            && want.is_sign_positive() == got.is_sign_positive()
        {
            max_ulp = max_ulp.max(want.to_bits().abs_diff(got.to_bits()));
        }
        assert!(
            (want - got).abs() <= 2.0 * f32::EPSILON * want.abs().max(1.0),
            "GELU element {index}: expected {want:?}, got {got:?}"
        );
    }
    eprintln!("dense GELU sweep: max_abs={max_abs:e}, max_central_ulp={max_ulp}");
}

#[test]
fn float_to_i64_casts_match_rust_saturation() {
    let Some(_lane) = hardware_lane() else { return };
    let values = vec![
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::from_bits(0xdf00_0000),
        f32::from_bits(0x5f00_0000),
        f32::from_bits(0xdeff_ffff),
        f32::from_bits(0x5eff_ffff),
        f32::from_bits(0xdf00_0001),
        f32::from_bits(0x5f00_0001),
        -123.75,
        -0.75,
        0.75,
        123.75,
        16_777_216.0,
    ];
    let expected = Tensor::from_vec(values.clone(), [values.len()], &Device::Cpu)
        .unwrap()
        .to_dtype(DType::I64)
        .unwrap()
        .to_vec::<i64>()
        .unwrap();
    let got = Tensor::from_vec(values, [expected.len()], &METAL)
        .unwrap()
        .to_dtype(DType::I64)
        .unwrap()
        .to_vec::<i64>()
        .unwrap();
    assert_eq!(got, expected);

    let halves = vec![
        half::f16::NAN,
        half::f16::NEG_INFINITY,
        half::f16::INFINITY,
        half::f16::from_f32(-123.75),
        half::f16::from_f32(-0.75),
        half::f16::from_f32(0.75),
        half::f16::from_f32(123.75),
    ];
    let expected = Tensor::from_vec(halves.clone(), [halves.len()], &Device::Cpu)
        .unwrap()
        .to_dtype(DType::I64)
        .unwrap()
        .to_vec::<i64>()
        .unwrap();
    let got = Tensor::from_vec(halves, [expected.len()], &METAL)
        .unwrap()
        .to_dtype(DType::I64)
        .unwrap()
        .to_vec::<i64>()
        .unwrap();
    assert_eq!(got, expected);
}

#[test]
fn checked_output_products_reject_overflow_without_allocating() {
    assert!(matches!(
        super::checked_product("test_grid", [usize::MAX, 2]),
        Err(Error::InvalidArg {
            op: "test_grid",
            ..
        })
    ));
    assert_eq!(
        super::checked_product("test_grid", [3, 0, usize::MAX]).unwrap(),
        0
    );
}

#[test]
fn max_pool_first_tie_and_first_nan_own_gradient() {
    let Some(_lane) = hardware_lane() else { return };
    for values in [
        vec![2.0f32, 2.0, 1.0, 0.0],
        vec![f32::NAN, f32::NAN, 1.0, 0.0],
    ] {
        let run = |device| {
            let x = Tensor::from_vec(values.clone(), [1, 1, 2, 2], &device)
                .unwrap()
                .traced()
                .unwrap();
            let y = x.max_pool2d((2, 2), (1, 1), (0, 0)).unwrap();
            let forward = y.to_vec::<f32>().unwrap();
            let grad = y
                .sum_all()
                .unwrap()
                .backward()
                .unwrap()
                .wrt_input(&x)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            (forward, grad)
        };
        let cpu = run(Device::Cpu);
        let metal = run(METAL);
        assert_eq!(cpu.1, metal.1);
        assert_eq!(metal.1, vec![1.0, 0.0, 0.0, 0.0]);
        assert_eq!(cpu.0[0].is_nan(), metal.0[0].is_nan());
    }
}

#[test]
fn f16_accumulators_remain_wide_on_hardware() {
    let Some(_lane) = hardware_lane() else { return };
    let ones = Tensor::ones([4096], DType::F16, &METAL).unwrap();
    assert_eq!(ones.sum_all().unwrap().item().unwrap(), 4096.0);

    let indices = Tensor::zeros([4096], DType::I64, &METAL).unwrap();
    let base = Param::new(Tensor::zeros([1], DType::F16, &METAL).unwrap());
    let selected = base
        .get(Mode::TRAIN)
        .index_select(0, &indices)
        .unwrap()
        .sum_all()
        .unwrap();
    let grads = selected.backward().unwrap();
    assert_eq!(grads.wrt(&base).unwrap().item().unwrap(), 4096.0);
}

#[test]
fn finite_differences_and_training_step_stay_device_resident() {
    const METAL: Device = COUNTED;
    let Some(_lane) = hardware_lane() else { return };
    let counters = &counted().counters;
    let input = Tensor::from_vec(vec![0.25f32, -0.5, 1.0, 0.75], [2, 2], &METAL).unwrap();
    crate::testing::check_grad(
        |xs| xs[0].matmul(&xs[0].transpose(0, 1)?)?.gelu()?.sum_all(),
        &[input],
        1e-3,
        3e-3,
    )
    .unwrap();

    #[derive(rstorch::Module)]
    struct Tiny {
        linear: Linear,
    }
    impl Forward for Tiny {
        type Output = Tensor;

        fn forward(&mut self, x: &Tensor, mode: Mode) -> crate::Result<Tensor> {
            self.linear.forward(x, mode)
        }
    }
    let mut model = Tiny {
        linear: Linear::new(2, 2, &METAL, &mut Rng::seed(3)).unwrap(),
    };
    let x = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], [2, 2], &METAL).unwrap();
    let labels = Tensor::from_vec(vec![0i64, 1], [2], &METAL).unwrap();
    let transfer_in = counters.transfer_in.load(Ordering::Relaxed);
    let transfer_out = counters.transfer_out.load(Ordering::Relaxed);
    let loss = model
        .forward(&x, Mode::TRAIN)
        .unwrap()
        .cross_entropy(&labels)
        .unwrap();
    AdamW::new(0.01, 0.0)
        .step(&mut model, loss.backward().unwrap())
        .unwrap();
    // The first Adam step allocates its initial moment state on-device.
    // This constructor-side write is not a device-to-host fallback.
    assert_eq!(
        counters.transfer_in.load(Ordering::Relaxed),
        transfer_in + 1
    );
    assert_eq!(counters.transfer_out.load(Ordering::Relaxed), transfer_out);
}

#[test]
fn multithreaded_streams_remain_ordered() {
    let Some(_lane) = hardware_lane() else { return };
    // Collecting first spawns every thread before any join, which is the
    // point of the test: folding this into one iterator (as clippy
    // suggests) would spawn-then-immediately-join threads one at a time.
    #[allow(clippy::needless_collect)]
    let threads: Vec<_> = (0..4)
        .map(|thread| {
            std::thread::spawn(move || {
                let mut value = Tensor::full([32], thread as f64, DType::F32, &METAL).unwrap();
                for _ in 0..16 {
                    value = value.add_scalar(1.0).unwrap();
                }
                value.to_vec::<f32>().unwrap()
            })
        })
        .collect();
    for (thread, handle) in threads.into_iter().enumerate() {
        assert_eq!(handle.join().unwrap(), vec![thread as f32 + 16.0; 32]);
    }
}

/// Small integers, so every sum is exact and the backends must agree bit for
/// bit whatever order the additions land in.
fn small_integers(dtype: DType, dims: &[usize], device: &Device) -> Tensor {
    let values: Vec<i64> = (0..dims.iter().product::<usize>())
        .map(|i| (i * 7 % 13) as i64 - 6)
        .collect();
    Tensor::from_vec(values, dims.to_vec(), device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

fn host_i64s(storage: &crate::storage::Storage, dims: &[usize], device: Device) -> Vec<i64> {
    let layout = Layout::contiguous(dims.to_vec()).unwrap();
    let backend = dispatch::backend(device);
    let wide = backend
        .cast(View::new(storage, &layout), DType::I64)
        .unwrap();
    let crate::storage::CpuStorage::I64(values) =
        backend.transfer_out(View::new(&wide, &layout)).unwrap()
    else {
        panic!("cast to i64 changed dtype")
    };
    values.to_vec()
}

/// Repeated indices on every axis, through strided bases and sources: the
/// conformance table's index rows are 2×3, too small to have threads contend.
#[test]
fn accumulating_scatters_match_cpu_under_contention() {
    let Some(_lane) = hardware_lane() else { return };
    let run = |device: Device, dtype: DType, axis: usize| {
        let backend = dispatch::backend(device);
        let picks = 97usize;
        let dims = [9usize, 6, 5];
        // A transposed base, so its strides are not row-major.
        let x = small_integers(dtype, &[5, 6, 9], &device)
            .transpose(0, 2)
            .unwrap();
        let mut slab = dims;
        slab[axis] = picks;
        let ids: Vec<i64> = (0..picks).map(|i| (i * i % dims[axis]) as i64).collect();
        let ids = Tensor::from_vec(ids, [picks], &device).unwrap();
        let src = small_integers(dtype, &slab, &device);
        let added = backend
            .index_add(x.view(), axis, ids.view(), src.view())
            .unwrap();

        // The index grid is smaller than `src` on every axis but the picks.
        let mut grid = slab;
        for (other, size) in grid.iter_mut().enumerate() {
            *size -= usize::from(other != axis);
        }
        let count: usize = grid.iter().product();
        let ids: Vec<i64> = (0..count).map(|i| (i * 3 % dims[axis]) as i64).collect();
        let ids = Tensor::from_vec(ids, grid.to_vec(), &device).unwrap();
        let scattered = backend
            .scatter_add(x.view(), axis, ids.view(), src.view())
            .unwrap();
        assert_eq!(added.dtype(), dtype);
        assert_eq!(scattered.dtype(), dtype);
        (
            host_i64s(&added, &dims, device),
            host_i64s(&scattered, &dims, device),
        )
    };
    for dtype in [DType::F16, DType::F32, DType::I64] {
        for axis in 0..3 {
            assert_eq!(
                run(Device::Cpu, dtype, axis),
                run(METAL, dtype, axis),
                "{dtype} axis {axis}"
            );
        }
    }
}

/// `i64` accumulation is two 32-bit atomics; every carry between them has to
/// be counted once, including the borrow a negative addend looks like.
#[test]
fn i64_scatter_carries_between_words() {
    let Some(_lane) = hardware_lane() else { return };
    let addends: Vec<i64> = (0..4096i64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15_u64 as i64))
        .collect();
    let want = addends.iter().fold(-5i64, |sum, &v| sum.wrapping_add(v));
    let x = Tensor::from_vec(vec![-5i64], [1], &METAL).unwrap();
    let ids = Tensor::zeros([4096], DType::I64, &METAL).unwrap();
    let src = Tensor::from_vec(addends, [4096], &METAL).unwrap();
    let out = dispatch::backend(METAL)
        .index_add(x.view(), 0, ids.view(), src.view())
        .unwrap();
    assert_eq!(host_i64s(&out, &[1], METAL), vec![want]);
}

/// GPUs outside the Apple7 family compile the shaders as MSL 2.3, the oldest
/// version with `ulong` buffers, so anything newer has to stay behind
/// `__METAL_VERSION__`. The compare-and-swap that replaces the float atomics
/// there is a different kernel, so it is run as well as compiled.
#[test]
fn shaders_compile_and_accumulate_as_msl_2_3() {
    let Some(_lane) = hardware_lane() else { return };
    let context = super::context(0).unwrap();
    let library = compile(super::SOURCE, Some(super::MTLLanguageVersion::Version2_3));
    let fallback = pipeline_from(&library, "scatter_add_f32");

    // Stand in for the native pipeline while 4096 threads contend for one slot.
    let key = super::PipelineKey::Typed("scatter_add", DType::F32);
    let swap = |pipeline| context.pipelines.lock().unwrap().insert(key, pipeline);
    let native = swap(fallback);
    let x = Tensor::ones([2], DType::F32, &METAL).unwrap();
    let ids = Tensor::zeros([4096], DType::I64, &METAL).unwrap();
    let src = Tensor::ones([4096], DType::F32, &METAL).unwrap();
    let out = dispatch::backend(METAL).index_add(x.view(), 0, ids.view(), src.view());
    match native {
        Some(native) => drop(swap(native)),
        None => drop(context.pipelines.lock().unwrap().remove(&key)),
    }
    assert_eq!(host_i64s(&out.unwrap(), &[2], METAL), [4097, 1]);
}

/// Every index is checked by its own thread, yet the report has to name the
/// first bad one in logical order, read through the view it was given.
#[test]
fn bounds_report_names_the_first_bad_index_of_a_strided_view() {
    const METAL: Device = SPOILED;
    let Some(_lane) = hardware_lane() else { return };
    let _ = METAL.synchronize();
    let x = Tensor::zeros([4, 4], DType::F32, &METAL).unwrap();
    let mut ids = vec![1i64; 3 * 5000];
    // Transposed below: logical position is `column * 3 + row`.
    ids[4000] = 77; // row 0, column 4000
    ids[2 * 5000 + 3999] = -9; // row 2, column 3999: the first in logical order
    ids[5000 + 4999] = 88;
    let ids = Tensor::from_vec(ids, [3, 5000], &METAL)
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let base = Tensor::zeros([5000, 4], DType::F32, &METAL).unwrap();
    assert!(matches!(
        base.gather(1, &ids).unwrap().realize(),
        Err(Error::IndexOutOfBounds {
            op: "gather",
            index: -9,
            axis: 1,
            size: 4,
        })
    ));

    // The status buffer goes back to the pool; a stale verdict must not leak
    // into the valid checks that use it next.
    let good = Tensor::from_vec(vec![0i64, 3], [2], &METAL).unwrap();
    for _ in 0..3 {
        x.index_select(0, &good).unwrap().realize().unwrap();
    }
}

/// Results of many command buffers: each reports its own check, whichever slot
/// of whichever status buffer that had, and encoding them waits for nothing.
#[test]
fn checks_of_many_command_buffers_stay_apart() {
    const METAL: Device = SPOILED;
    let Some(_lane) = hardware_lane() else { return };
    let context = super::context(PRIVATE_ORDINAL + 7).unwrap();
    let _ = METAL.synchronize();
    let x = Tensor::zeros([4], DType::F32, &METAL).unwrap();
    let pick = |id: i64| Tensor::from_vec(vec![id], [1], &METAL).unwrap();
    let (good, bad) = (pick(0), pick(5));
    let waits = context.counters.waits.load(Ordering::Relaxed);
    let picked: Vec<Tensor> = (0..5 * COMMIT_THRESHOLD)
        .map(|i| x.index_select(0, if i % 37 == 36 { &bad } else { &good }))
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(context.counters.waits.load(Ordering::Relaxed), waits);
    // From here on every tensor speaks for itself.
    assert!(METAL.synchronize().is_err());
    for (i, picked) in picked.iter().enumerate() {
        let failed = matches!(
            picked.to_vec::<f32>(),
            Err(Error::IndexOutOfBounds { index: 5, .. })
        );
        assert_eq!(failed, i % 37 == 36, "{i}");
    }
}

/// Dense `Bool` inputs take the contiguous kernels, which need a `Bool`
/// instantiation of their own.
#[test]
fn dense_bool_select_and_gather_run_on_metal() {
    let Some(_lane) = hardware_lane() else { return };
    let mask = Tensor::from_vec(vec![true, false, false, true, true, false], [3, 2], &METAL);
    let mask = mask.unwrap();
    let rows = Tensor::from_vec(vec![2i64, 0], [2], &METAL).unwrap();
    assert_eq!(
        mask.index_select(0, &rows)
            .unwrap()
            .to_vec::<bool>()
            .unwrap(),
        [true, false, true, false]
    );
    let picks = Tensor::from_vec(vec![1i64, 1, 0], [3, 1], &METAL).unwrap();
    assert_eq!(
        mask.gather(1, &picks).unwrap().to_vec::<bool>().unwrap(),
        [false, true, true]
    );
}

/// Every way a matmul can miss the 8x8, 16-deep, 32-wide blocking, in both
/// float kernels and through both operand transposes. The inputs are small
/// integers, so the products are exact and the comparison is equality.
#[test]
fn matmul_kernels_match_cpu_around_every_block_edge() {
    let Some(_lane) = hardware_lane() else { return };
    let metal = super::MetalBackend { ordinal: 0 };
    // Outside the Apple7 family only the fallback shaders may run.
    let context = super::context(0).unwrap();
    let operand = |dtype, rows: usize, cols: usize, transposed: bool, device: &Device| {
        if transposed {
            small_integers(dtype, &[cols, rows], device)
                .transpose(0, 1)
                .unwrap()
        } else {
            small_integers(dtype, &[rows, cols], device)
        }
    };
    for dtype in [DType::F32, DType::F16] {
        for m in [1usize, 8, 17, 33] {
            for k in [1usize, 15, 16, 33] {
                for n in [1usize, 9, 32, 40] {
                    let flags = [(false, false), (false, true), (true, false), (true, true)];
                    for (lt, rt) in flags {
                        let cpu = operand(dtype, m, k, lt, &Device::Cpu)
                            .matmul(&operand(dtype, k, n, rt, &Device::Cpu))
                            .unwrap()
                            .to_dtype(DType::I64)
                            .unwrap()
                            .to_vec::<i64>()
                            .unwrap();
                        let lhs = operand(dtype, m, k, lt, &METAL);
                        let rhs = operand(dtype, k, n, rt, &METAL);
                        for simdgroup_matrix in [context.simdgroup_matrix, false] {
                            let out = metal
                                .matmul_with(lhs.view(), rhs.view(), simdgroup_matrix)
                                .unwrap();
                            assert_eq!(
                                host_i64s(&out, &[m, n], METAL),
                                cpu,
                                "{dtype} {m}x{k}x{n} lhs^T={lt} rhs^T={rt} simdgroup={simdgroup_matrix}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Batch strides: which broadcasts fold into one tall product, and which must
/// not (a permuted or offset lhs is not one run of rows).
#[test]
fn batched_matmuls_match_cpu_whether_or_not_they_fold() {
    let Some(_lane) = hardware_lane() else { return };
    let run = |device: &Device| {
        let f = |dims: &[usize]| small_integers(DType::F32, dims, device);
        let weight = f(&[20, 17]).transpose(0, 1).unwrap();
        let cases = [
            // `Linear` over a batch, dense and through awkward views.
            (f(&[3, 5, 17]), weight.clone()),
            (f(&[2, 3, 5, 17]), weight.clone()),
            (f(&[5, 3, 17]).transpose(0, 1).unwrap(), weight.clone()),
            (f(&[4, 9, 17]).narrow(1, 2, 5).unwrap(), weight.clone()),
            (f(&[4, 1, 17]), weight.clone()),
            (f(&[1, 5, 17]).broadcast_to([3, 5, 17]).unwrap(), weight),
            // Batched on both sides, and broadcast from either.
            (f(&[2, 3, 9, 17]), f(&[2, 3, 17, 10])),
            (f(&[2, 1, 9, 17]), f(&[1, 3, 17, 10])),
            (f(&[2, 3, 9, 17]), f(&[2, 1, 17, 10])),
            (f(&[9, 17]), f(&[4, 17, 10])),
        ];
        cases.map(|(lhs, rhs)| {
            let out = lhs.matmul(&rhs).unwrap();
            // The op layer derives the shape itself, so a kernel that sized
            // its output wrongly would be read past the end unnoticed.
            assert_eq!(out.view().storage().len(), out.num_elements());
            out.to_vec::<f32>().unwrap()
        })
    };
    for (case, (cpu, metal)) in run(&Device::Cpu).iter().zip(run(&METAL)).enumerate() {
        assert_eq!(cpu, &metal, "case {case}");
    }
    // An empty inner dimension is a sum over nothing, not garbage.
    let empty = |dims: [usize; 2]| Tensor::zeros(dims, DType::F32, &METAL).unwrap();
    let zeros = empty([3, 0]).matmul(&empty([0, 5])).unwrap();
    assert_eq!(zeros.to_vec::<f32>().unwrap(), vec![0.0; 15]);
}

/// The ragged edge is packed with zeros. Those must never meet an infinity
/// (`0 * inf` is NaN) or spread one row's NaN to the row packed beside it.
#[test]
fn matmul_padding_does_not_spread_non_finite_values() {
    let Some(_lane) = hardware_lane() else { return };
    let run = |device: &Device| {
        let mut lhs = vec![1.0f32; 9 * 9];
        lhs[8 * 9 + 8] = f32::INFINITY;
        lhs[3 * 9 + 2] = f32::NAN;
        let mut rhs = vec![1.0f32; 9 * 9];
        rhs[8 * 9 + 8] = f32::NEG_INFINITY;
        Tensor::from_vec(lhs, [9, 9], device)
            .unwrap()
            .matmul(&Tensor::from_vec(rhs, [9, 9], device).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    };
    for (at, (cpu, metal)) in run(&Device::Cpu).iter().zip(run(&METAL)).enumerate() {
        assert!(
            *cpu == metal || (cpu.is_nan() && metal.is_nan()),
            "element {at}: cpu {cpu} vs metal {metal}"
        );
    }
}

fn host_f64s(tensor: &Tensor) -> Vec<f64> {
    tensor
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect()
}

/// Close enough, NaN for NaN, and the same sign even at zero.
fn assert_floats_match(label: &str, cpu: &Tensor, metal: &Tensor, tol: f64) {
    for (at, (c, m)) in host_f64s(cpu).into_iter().zip(host_f64s(metal)).enumerate() {
        let same = (c.is_nan() && m.is_nan())
            || (c.is_sign_negative() == m.is_sign_negative()
                && (c == m || (c - m).abs() <= tol * c.abs()));
        assert!(same, "{label} element {at}: cpu {c} vs metal {m}");
    }
}

/// `powf` is mostly special cases, and MSL's `pow` leaves nearly all of them
/// undefined: every pairing of the interesting bases and exponents.
#[test]
fn pow_matches_cpu_on_every_special_pair() {
    let Some(_lane) = hardware_lane() else { return };
    let mut values = vec![f32::NAN, 1e-3, 1e4, 16_777_216.0, -16_777_215.0];
    for v in [0.0f32, 0.5, 1.0, 2.0, 2.5, 3.0, 7.0, f32::INFINITY] {
        values.extend([v, -v]);
    }
    let n = values.len();
    for (dtype, tol) in [(DType::F32, 4e-6), (DType::F16, 2e-3)] {
        let run = |device: &Device| {
            let v = Tensor::from_vec(values.clone(), [n], device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let base = v.reshape([n, 1]).unwrap().broadcast_to([n, n]).unwrap();
            let exponent = v.broadcast_to([n, n]).unwrap();
            let pairs = dispatch::backend(*device)
                .binary(crate::backend::BinaryOp::Pow, base.view(), exponent.view())
                .unwrap();
            let layout = Layout::contiguous([n, n]).unwrap();
            let wide = dispatch::backend(*device)
                .cast(View::new(&pairs, &layout), DType::F32)
                .unwrap();
            let host = dispatch::backend(*device)
                .transfer_out(View::new(&wide, &layout))
                .unwrap();
            let crate::storage::CpuStorage::F32(host) = host else {
                panic!("cast to f32 changed dtype")
            };
            let mut all = vec![Tensor::from_vec(host.to_vec(), [n * n], &Device::Cpu).unwrap()];
            for &exponent in &values {
                all.push(v.pow(f64::from(exponent)).unwrap());
            }
            all
        };
        for (case, (cpu, metal)) in run(&Device::Cpu).iter().zip(run(&METAL)).enumerate() {
            assert_floats_match(&format!("{dtype} pow case {case}"), cpu, &metal, tol);
        }
    }
}

/// Rounding ties, signed zeros, and the non-finite values.
#[test]
fn rounding_sign_recip_and_erf_match_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    let mut values: Vec<f32> = (-48..=48).map(|i| i as f32 / 8.0).collect();
    values.extend([
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e-4,
        8_388_609.0,
    ]);
    type Op = fn(&Tensor) -> crate::Result<Tensor>;
    let ops: [(&str, Op, f64); 6] = [
        ("sign", Tensor::sign, 0.0),
        ("floor", Tensor::floor, 0.0),
        ("ceil", Tensor::ceil, 0.0),
        ("round", Tensor::round, 0.0),
        ("recip", Tensor::recip, 3e-7),
        ("erf", Tensor::erf, 6e-7),
    ];
    for dtype in [DType::F32, DType::F16] {
        for (label, op, tol) in ops {
            let run = |device: &Device| {
                let x = Tensor::from_vec(values.clone(), [values.len()], device).unwrap();
                op(&x.to_dtype(dtype).unwrap()).unwrap()
            };
            let tol = if dtype == DType::F16 && tol > 0.0 {
                1e-3
            } else {
                tol
            };
            let label = format!("{dtype} {label}");
            assert_floats_match(&label, &run(&Device::Cpu), &run(&METAL), tol);
        }
    }
}

#[test]
fn prod_matches_cpu_on_every_dtype() {
    let Some(_lane) = hardware_lane() else { return };
    for (len, dtype) in [
        (5usize, DType::F32),
        (300, DType::F32),
        (300, DType::F16),
        (300, DType::I64),
    ] {
        let run = |device: &Device, poison: Option<f32>| {
            // Signs and powers of two: exact, whatever order they multiply in.
            let mut values: Vec<f32> = (0..3 * len)
                .map(|i| [1.0, -1.0, 2.0, 1.0, 0.5, -1.0, 1.0][i % 7])
                .map(|v: f32| {
                    if dtype == DType::I64 {
                        (v * 2.0).trunc()
                    } else {
                        v
                    }
                })
                .collect();
            if let Some(poison) = poison {
                values[len + len / 2] = poison;
            }
            Tensor::from_vec(values, [3, len], device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let mut poisons = vec![None, Some(0.0)];
        if dtype != DType::I64 {
            poisons.extend([Some(f32::NAN), Some(f32::INFINITY)]);
        }
        for poison in poisons {
            for axis in [0isize, 1] {
                let cpu = run(&Device::Cpu, poison).prod(axis).unwrap();
                let metal = run(&METAL, poison).prod(axis).unwrap();
                let label = format!("{dtype} prod {len} axis {axis} with {poison:?}");
                if dtype == DType::I64 {
                    let metal = metal.to_vec::<i64>().unwrap();
                    assert_eq!(cpu.to_vec::<i64>().unwrap(), metal, "{label}");
                } else {
                    assert_floats_match(&label, &cpu, &metal, 0.0);
                }
            }
        }
    }
}

/// A stable sort has exactly one answer, so lengths around every merge width,
/// heavy ties, NaN, and signed zeros all have to agree with the CPU exactly.
#[test]
fn arg_sort_is_the_same_permutation_as_the_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    for dtype in [DType::F32, DType::F16, DType::I64] {
        for len in [1usize, 2, 3, 5, 8, 9, 63, 64, 65, 1000] {
            let values: Vec<f32> = (0..6 * len)
                .map(|i| match (i * 7919) % 23 {
                    0 if dtype != DType::I64 => f32::NAN,
                    1 if dtype != DType::I64 => f32::NEG_INFINITY,
                    2 => -0.0,
                    v => (v % 9) as f32 - 4.0,
                })
                .collect();
            let run = |device: &Device, dims: [usize; 3], axis: usize, permuted: bool, down| {
                let mut x = Tensor::from_vec(values.clone(), dims, device)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                if permuted {
                    x = x.transpose(0, 2).unwrap();
                }
                let order = dispatch::backend(*device)
                    .arg_sort(x.view(), axis, down)
                    .unwrap();
                host_i64s(&order, x.dims(), *device)
            };
            for down in [false, true] {
                for (dims, axis, permuted) in [
                    ([2, 3, len], 2, false),
                    ([2, len, 3], 1, false),
                    ([2, 3, len], 0, true),
                ] {
                    assert_eq!(
                        run(&Device::Cpu, dims, axis, permuted, down),
                        run(&METAL, dims, axis, permuted, down),
                        "{dtype} {dims:?} axis {axis} permuted {permuted} descending {down}"
                    );
                }
            }
        }
    }
}

/// What the kernel is for: `sort`, `topk`, and their gradients on the default
/// macOS device.
#[test]
fn sort_and_topk_run_and_differentiate_on_metal() {
    let Some(_lane) = hardware_lane() else { return };
    let run = |device: &Device| {
        let x = small_integers(DType::F32, &[4, 11], device)
            .traced()
            .unwrap();
        let weights = small_integers(DType::F32, &[4, 11], device);
        let (sorted, _) = x.sort(1, false).unwrap();
        let (top, picks) = x.topk(3, -1, true).unwrap();
        let loss = sorted
            .mul(&weights)
            .unwrap()
            .sum_all()
            .unwrap()
            .add(&top.sum_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        (
            sorted.to_vec::<f32>().unwrap(),
            top.to_vec::<f32>().unwrap(),
            picks.to_vec::<i64>().unwrap(),
            grads.wrt_input(&x).unwrap().to_vec::<f32>().unwrap(),
        )
    };
    assert_eq!(run(&Device::Cpu), run(&METAL));
}

/// Partial products must be taken in the CPU's order: regrouped, these overflow
/// on one side and underflow on the other, and `inf * 0` is NaN.
#[test]
fn prod_stays_finite_where_the_cpu_product_is() {
    let Some(_lane) = hardware_lane() else { return };
    let cases: [(&[f32], usize, DType); 4] = [
        (&[1e20, 1e-20], 512, DType::F32),
        (&[1e20, 1e-20], 1024, DType::F32),
        (&[1e3, 1e-3], 3328, DType::F32),
        (&[1000.0, 0.001], 4096, DType::F16),
    ];
    for (pattern, len, dtype) in cases {
        for zeroed in [false, true] {
            let mut values: Vec<f32> = pattern.iter().copied().cycle().take(len).collect();
            if zeroed {
                values[len / 2] = 0.0;
            }
            let run = |device: &Device| {
                Tensor::from_vec(values.clone(), [len], device)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .prod(0)
                    .unwrap()
            };
            let label = format!("{dtype} {pattern:?} x{len} zeroed={zeroed}");
            assert_floats_match(&label, &run(&Device::Cpu), &run(&METAL), 1e-3);
        }
    }
}

/// Splitting an in-order loop over command buffers changes no bit of what it
/// computes. The factors make every regrouping of a product round differently.
#[test]
fn long_loops_are_split_without_changing_them() {
    const METAL: Device = COUNTED;
    const N: usize = 100_000;
    let Some(_lane) = hardware_lane() else { return };
    let counters = &counted().counters;
    let metal = super::MetalBackend {
        ordinal: PRIVATE_ORDINAL + 8,
    };
    let mut rng = Rng::seed(11);
    let factors: Vec<f32> = (0..2 * N)
        .map(|_| rng.uniform(0.99, 1.0101) as f32)
        .collect();
    let noise: Vec<f32> = (0..4 * N).map(|_| rng.normal(0.0, 1.0) as f32).collect();
    let odd: Vec<i64> = (0..4 * N as i64)
        .map(|i| (2 * i + 1).wrapping_mul(0x1234_5678_9abc_def1))
        .collect();
    let on = |values: &[f32], dims: [usize; 2], dtype: DType| {
        let x = if dtype == DType::I64 {
            Tensor::from_vec(odd[..values.len()].to_vec(), dims, &METAL)
        } else {
            Tensor::from_vec(values.to_vec(), dims, &METAL).and_then(|x| x.to_dtype(dtype))
        };
        x.unwrap()
    };
    let bits = |result: crate::Result<Storage>| -> Vec<i64> {
        let result = result.unwrap();
        let layout = Layout::contiguous([result.len()]).unwrap();
        match metal.transfer_out(View::new(&result, &layout)).unwrap() {
            CpuStorage::F32(v) => v.iter().map(|v| i64::from(v.to_bits())).collect(),
            CpuStorage::F16(v) => v.iter().map(|v| i64::from(v.to_bits())).collect(),
            CpuStorage::I64(v) => v.to_vec(),
            _ => unreachable!(),
        }
    };
    for dtype in [DType::F32, DType::F16, DType::I64] {
        for (dims, axis) in [([2, N], 1), ([N, 2], 0)] {
            let x = on(&factors, dims, dtype);
            for op in [
                ReduceOp::Prod,
                ReduceOp::Sum,
                ReduceOp::Mean,
                ReduceOp::Max,
                ReduceOp::Min,
            ] {
                if !super::runs_in_order(op, dtype) {
                    continue;
                }
                let whole = bits(metal.reduce(op, x.view(), axis));
                for segment in [N, N - 1, N / 2, 30_011] {
                    let split = bits(metal.long_reduce(op, x.view(), axis, segment));
                    assert_eq!(split, whole, "{op:?} {dtype} {dims:?} by {segment}");
                }
            }
            // Ties, so that the first of them has to win across segments.
            let ties = on(&noise[..2 * N], dims, dtype).mul_scalar(4.0).unwrap();
            let ties = if dtype == DType::I64 {
                ties
            } else {
                ties.round().unwrap()
            };
            for op in [ArgReduceOp::ArgMax, ArgReduceOp::ArgMin] {
                let by = |segment| bits(metal.arg_reduce_by(op, ties.view(), axis, segment));
                for segment in [N - 1, N / 2, 30_011, 100] {
                    assert_eq!(by(segment), by(N), "{op:?} {dtype} {dims:?} by {segment}");
                }
            }
        }
        // Either side of a 32-wide block, and small enough for no block at all.
        for (rows, columns) in [(1, 1), (3, 40), (17, 17)] {
            let depth = 4 * N / 50 / 16 * 16 + 5;
            let lhs = on(&noise[..rows * depth], [rows, depth], dtype);
            let rhs = on(&noise[..depth * columns], [depth, columns], dtype);
            for simdgroup_matrix in [counted().simdgroup_matrix, false] {
                let whole = bits(metal.matmul_with(lhs.view(), rhs.view(), simdgroup_matrix));
                for segment in [16, 1600, depth / 2 / 16 * 16] {
                    let split =
                        metal.long_matmul(lhs.view(), rhs.view(), simdgroup_matrix, segment);
                    assert_eq!(bits(split), whole, "{dtype} {rows}x{columns} by {segment}");
                }
            }
        }
    }
    // The public path, one element past the real segment.
    let commits = || counters.commits.load(Ordering::Relaxed);
    let line = Tensor::full([1, super::LINE_SEGMENT + 1], 1.0, DType::F32, &METAL).unwrap();
    let before = commits();
    assert_eq!(line.prod(1).unwrap().to_vec::<f32>().unwrap(), [1.0]);
    assert!(commits() - before >= 2);
    let before = commits();
    assert_eq!(line.argmax(1).unwrap().to_vec::<i64>().unwrap(), [0]);
    assert!(commits() - before >= 2);
    let column = line.transpose(0, 1).unwrap();
    let before = commits();
    let product = line.matmul(&column).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(product, [super::LINE_SEGMENT as f32 + 1.0]);
    assert!(commits() - before >= 2);
    // Shallow, but with enough outputs for it to take long all the same.
    let wide = Tensor::full([1500, 1500], 2.0, DType::I64, &METAL).unwrap();
    let before = commits();
    let product = wide.matmul(&wide).unwrap().narrow(1, 1499, 1).unwrap();
    assert_eq!(product.to_vec::<i64>().unwrap(), [6000; 1500]);
    assert!(commits() - before >= 2);
    let before = commits();
    let whole = line.to_dtype(DType::I64).unwrap().sum(1).unwrap();
    assert_eq!(
        whole.to_vec::<i64>().unwrap(),
        [super::LINE_SEGMENT as i64 + 1]
    );
    assert!(commits() - before >= 2);
}

/// `gather` lets the index be smaller than `x` on the other axes. A dense index
/// grid then steps through `x`'s rows differently than through its own.
#[test]
fn dense_gather_with_a_smaller_index_grid_matches_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    let run = |device: &Device, dims: &[usize], grid: &[usize]| {
        let x = small_integers(DType::F32, dims, device).traced().unwrap();
        let classes = dims[dims.len() - 1];
        let ids: Vec<i64> = (0..grid.iter().product::<usize>())
            .map(|i| (i * 5 % classes) as i64)
            .collect();
        let ids = Tensor::from_vec(ids, grid.to_vec(), device).unwrap();
        let picked = x.gather(-1, &ids).unwrap();
        let weights = small_integers(DType::F32, grid, device);
        let loss = picked.mul(&weights).unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        (
            picked.to_vec::<f32>().unwrap(),
            grads.wrt_input(&x).unwrap().to_vec::<f32>().unwrap(),
        )
    };
    let cases: [(&[usize], &[usize]); 6] = [
        (&[2, 2, 2], &[2, 1, 1]),
        (&[3, 4, 5], &[2, 3, 7]),
        (&[3, 4, 5], &[2, 4, 2]),
        (&[2, 3, 2, 4], &[2, 3, 1, 4]),
        (&[2, 2], &[1, 1]),
        (&[6], &[9]),
    ];
    for (dims, grid) in cases {
        assert_eq!(
            run(&Device::Cpu, dims, grid),
            run(&METAL, dims, grid),
            "x {dims:?} index {grid:?}"
        );
    }
}

/// Every index is out of range on an empty axis. That has to be the ordinary
/// bounds error, not a panic.
#[test]
fn selecting_from_an_empty_axis_is_a_bounds_error() {
    const METAL: Device = SPOILED;
    let Some(_lane) = hardware_lane() else { return };
    let _ = METAL.synchronize();
    let ids = Tensor::zeros([1], DType::I64, &METAL).unwrap();
    for (dims, axis) in [([0usize, 4], 0isize), ([4, 0], 1)] {
        let x = Tensor::zeros(dims, DType::F32, &METAL).unwrap();
        assert!(matches!(
            x.index_select(axis, &ids).unwrap().realize(),
            Err(Error::IndexOutOfBounds {
                index: 0,
                size: 0,
                ..
            })
        ));
    }
    let after = Tensor::ones([2], DType::F32, &METAL).unwrap();
    assert_eq!(after.to_vec::<f32>().unwrap(), [1.0, 1.0]);
}

/// Metal compares F32 subnormals as zero, which would make them ties.
#[test]
fn sorting_orders_subnormals_like_the_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    let values = vec![
        3e-41f32,
        1e-41,
        -1e-41,
        2e-41,
        0.0,
        -0.0,
        1e-45,
        -1e-45,
        f32::NAN,
        -f32::NAN,
        1e-38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
    ];
    let halves: Vec<half::f16> = (0..40u16)
        .map(|i| half::f16::from_bits((i * 13 % 40) | ((i & 1) << 15)))
        .collect();
    for down in [false, true] {
        let run = |device: &Device| {
            let x = Tensor::from_vec(values.clone(), [values.len()], device).unwrap();
            let h = Tensor::from_vec(halves.clone(), [halves.len()], device).unwrap();
            [x, h].map(|x| x.sort(0, down).unwrap().1.to_vec::<i64>().unwrap())
        };
        assert_eq!(run(&Device::Cpu), run(&METAL), "descending {down}");
    }
}

/// Embedding, cross-entropy, backward and `AdamW`, and a step that gathers
/// repeatedly: a deferred check must not cost a wait.
#[test]
fn a_training_step_waits_for_nothing() {
    const METAL: Device = COUNTED;
    let Some(_lane) = hardware_lane() else { return };
    let counters = &counted().counters;
    let waits = || counters.waits.load(Ordering::Relaxed);
    let dispatches = || counters.dispatches.load(Ordering::Relaxed);
    let mut rng = Rng::seed(3);
    let mut table = crate::nn::Embedding::new(32, 32, &METAL, &mut rng).unwrap();
    let ids = Tensor::from_vec((0..16i64).collect::<Vec<_>>(), [16], &METAL).unwrap();
    let mut optimizer = AdamW::new(0.01, 0.0);
    let mut step = || {
        let logits = table.forward(&ids, Mode::TRAIN).unwrap();
        let loss = logits.cross_entropy(&ids).unwrap();
        optimizer
            .step(&mut table, loss.backward().unwrap())
            .unwrap();
    };
    step();
    METAL.synchronize().unwrap();
    let before = (dispatches(), waits());
    step();
    let training = (dispatches() - before.0, waits() - before.1);
    let x = Tensor::ones([16, 32], DType::F32, &METAL)
        .unwrap()
        .traced()
        .unwrap();
    let picks = Tensor::zeros([16, 4], DType::I64, &METAL).unwrap();
    let before = (dispatches(), waits());
    let mut sum = x.gather(1, &picks).unwrap();
    for _ in 0..15 {
        sum = sum.add(&x.gather(1, &picks).unwrap()).unwrap();
    }
    let _ = sum
        .sum_all()
        .unwrap()
        .backward()
        .unwrap()
        .wrt_input(&x)
        .unwrap();
    let gathers = (dispatches() - before.0, waits() - before.1);
    eprintln!(
        "dispatches: {} to train, {} to gather",
        training.0, gathers.0
    );
    assert_eq!((training.1, gathers.1), (0, 0));
}

/// A failure to allocate is an error of the call that needed the buffer, and the
/// next one works.
#[test]
fn a_failed_allocation_is_an_error_and_leaves_the_device_usable() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL);
    let context = super::context(PRIVATE_ORDINAL).unwrap();
    let x = Tensor::from_vec(vec![1.0f32, 2.0], [2], &device).unwrap();
    let cached = || -> usize {
        super::lock(&context.pool)
            .by_size
            .values()
            .map(Vec::len)
            .sum()
    };
    // Leaves an idle buffer behind, which is given up before giving up.
    drop(Tensor::zeros([5000], DType::F32, &device).unwrap());
    assert_eq!(cached(), 2);
    context.allocation_fault.arm(0, 1);
    let big = Tensor::zeros([9000], DType::F32, &device).unwrap();
    assert_eq!(cached(), 2);

    // Without anything to give up, for every buffer that an op can need: its
    // output, the status of its bounds check, and what a transfer fills.
    let ids = Tensor::from_vec(vec![1i64], [1], &device).unwrap();
    type Op<'a> = &'a dyn Fn() -> crate::Result<Tensor>;
    let ops: [(&str, Op<'_>); 4] = [
        ("add", &|| big.add(&big)),
        ("index_select", &|| big.index_select(0, &ids)),
        ("full", &|| Tensor::zeros([20_000], DType::F32, &device)),
        ("from_vec", &|| {
            Tensor::from_vec(vec![0.0f32; 30_000], [30_000], &device)
        }),
    ];
    for (name, op) in ops {
        // Any one of its buffers may fail to come the first time, and what is
        // cached or in flight is given up for it.
        for buffer in 0..5 {
            let _in_flight = big.add(&big).unwrap();
            context.allocation_fault.arm(buffer, 1);
            op().unwrap_or_else(|error| panic!("{name}, buffer {buffer}: {error}"));
        }
        context.allocation_fault.disarm();
        for buffer in 0.. {
            super::lock(&context.pool).by_size.clear();
            // Both the first attempt and the one after giving up idle buffers.
            context.allocation_fault.arm(buffer, 2);
            let result = op();
            let struck = !context.allocation_fault.disarm();
            match result {
                Err(Error::Backend {
                    op: "metal_allocate",
                    ..
                }) => assert!(struck, "{name}"),
                Err(other) => panic!("{name}: {other}"),
                Ok(_) => {
                    assert!(!struck && buffer > 0, "{name}, buffer {buffer}");
                    break;
                }
            }
            assert_eq!(x.add(&x).unwrap().to_vec::<f32>().unwrap(), [2.0, 4.0]);
        }
    }
    device.synchronize().unwrap();
}

#[test]
fn a_tensor_above_the_buffer_limit_is_refused_by_name() {
    let Some(_lane) = hardware_lane() else { return };
    let limit = super::context(0).unwrap().raw.maxBufferLength();
    for len in [limit + 1, usize::MAX / 2] {
        let error = Tensor::zeros([len], DType::Bool, &METAL).unwrap_err();
        assert!(matches!(error, Error::InvalidArg { .. }), "{error}");
        let text = error.to_string();
        assert!(text.contains("maxBufferLength"), "{text}");
    }
}

/// A command buffer that fails takes its results with it, and what is computed
/// from them in later ones. Everything else goes on.
#[test]
fn a_failed_command_buffer_invalidates_only_what_depends_on_it() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL + 1);
    let context = super::context(PRIVATE_ORDINAL + 1).unwrap();
    let x = Tensor::from_vec(vec![1.0f32, 2.0], [2], &device).unwrap();
    let before = x.add_scalar(1.0).unwrap();
    device.synchronize().unwrap();

    context.command_fault.arm(0, 1);
    let lost = x.add_scalar(2.0).unwrap();
    super::commit_open(&context, &mut super::lock(&context.submission));
    let mut derived = lost.clone();
    let mut unrelated = x.clone();
    for _ in 0..COMMIT_THRESHOLD {
        derived = derived.add(&before).unwrap();
        unrelated = unrelated.add_scalar(1.0).unwrap();
    }
    let late = lost.mul(&x).unwrap();
    // Reported for the device once, and by its tensors every time.
    assert!(matches!(device.synchronize(), Err(Error::Backend { .. })));
    device.synchronize().unwrap();
    for _ in 0..2 {
        for tensor in [&lost, &derived, &late] {
            for error in [
                tensor.to_vec::<f32>().unwrap_err(),
                tensor.realize().unwrap_err(),
                tensor.to_device(&Device::Cpu).unwrap_err(),
            ] {
                let text = error.to_string();
                assert_eq!(text, "metal_command: backend error: injected");
            }
        }
        assert_eq!(unrelated.to_vec::<f32>().unwrap(), [65.0, 66.0]);
        assert_eq!(before.to_vec::<f32>().unwrap(), [2.0, 3.0]);
    }
    // Known by now to have failed, so this has nothing left to wait for.
    assert!(lost.neg().unwrap().to_vec::<f32>().is_err());

    assert_eq!(x.neg().unwrap().to_vec::<f32>().unwrap(), [-1.0, -2.0]);
    let submission = super::lock(&context.submission);
    assert!(submission.open.is_none() && submission.pending.is_empty());
    drop(submission);
    drop((lost, derived, unrelated, late));
    let pool = super::lock(&context.pool);
    let used = pool
        .by_size
        .values()
        .flatten()
        .filter(|b| Arc::strong_count(b) > 1);
    assert_eq!(used.count(), 2, "only `x` and `before` are left");
}

/// The check and the lookup it is for can be in different command buffers. If
/// the check never ran, nothing says that the lookup is valid.
#[test]
fn a_check_that_never_ran_invalidates_what_it_guards() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL + 3);
    let context = super::context(PRIVATE_ORDINAL + 3).unwrap();
    let one = Tensor::ones([1], DType::F32, &device).unwrap();
    for (index, before) in [
        (5i64, COMMIT_THRESHOLD - 1),
        (0, COMMIT_THRESHOLD - 1),
        (5, 3),
    ] {
        let index = Tensor::from_vec(vec![index], [1], &device).unwrap();
        let _ = device.synchronize();
        for _ in 0..before {
            let _ = one.neg().unwrap();
        }
        context.command_fault.arm(0, 1);
        let unchecked = one.index_select(0, &index).unwrap();
        let derived = unchecked.add_scalar(2.0).unwrap();
        for _ in 0..2 {
            for tensor in [&unchecked, &derived] {
                let error = tensor.item().unwrap_err().to_string();
                assert_eq!(error, "metal_command: backend error: injected");
                assert!(tensor.realize().is_err());
            }
        }
        assert_eq!(one.neg().unwrap().item().unwrap(), -1.0);
    }
}

/// A gradient that is only made to depend on its loss was not computed by the
/// command buffer that happens to be the newest.
#[test]
fn a_failed_command_buffer_spares_what_it_did_not_compute() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL + 4);
    let context = super::context(PRIVATE_ORDINAL + 4).unwrap();
    let mut layer = Param::new(Tensor::ones([1], DType::F32, &device).unwrap());
    let loss = layer.get(Mode::TRAIN).sum_all().unwrap();
    loss.realize().unwrap();
    context.command_fault.arm(0, 1);
    let unrelated = Tensor::ones([1], DType::F32, &device).unwrap().neg();
    let before = context.counters.dispatches.load(Ordering::Relaxed);
    let grads = loss.backward().unwrap();
    assert_eq!(context.counters.dispatches.load(Ordering::Relaxed), before);
    assert!(unrelated.unwrap().item().is_err());
    assert_eq!(grads.wrt(&layer).unwrap().to_vec::<f32>().unwrap(), [1.0]);
    layer.set(grads.wrt(&layer).unwrap()).unwrap();
}

/// The status buffer of a bounds check is taken like any other: by waiting for
/// what is in flight, if there is no other way.
#[test]
fn a_status_buffer_can_be_reclaimed_from_work_in_flight() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL + 5);
    let context = super::context(PRIVATE_ORDINAL + 5).unwrap();
    let x = Tensor::ones([2], DType::F32, &device).unwrap();
    let ids = Tensor::from_vec(vec![1i64], [1], &device).unwrap();
    drop(x.neg().unwrap());
    let waits = || context.counters.waits.load(Ordering::Relaxed);
    let before = waits();
    // It is the first allocation of a lookup, before the output.
    super::lock(&context.pool).by_size.clear();
    context.allocation_fault.arm(0, 1);
    let picked = x.index_select(0, &ids).unwrap();
    assert!(!context.allocation_fault.disarm(), "nothing failed");
    assert!(waits() > before);
    assert_eq!(picked.item().unwrap(), 1.0);
}

/// A later segment of an arg-reduction, or pass of a sort, takes positions from
/// what the one before has written. If that never ran, they are anything.
#[test]
fn positions_left_by_a_pass_that_never_ran_stay_on_the_axis() {
    let Some(_lane) = hardware_lane() else { return };
    let metal = super::MetalBackend { ordinal: 0 };
    let negative = Tensor::full([2, 40], -1.0, DType::F32, &METAL).unwrap();
    for garbage in [i64::MAX, -1, 1 << 40, 40] {
        let output = Tensor::full([2], garbage as f64, DType::I64, &METAL).unwrap();
        let Storage::Metal(output) = output.storage() else {
            unreachable!()
        };
        // Zero, as memory past the end tends to read, would win.
        let context = super::context(0).unwrap();
        metal
            .arg_reduce_part(
                &context,
                ArgReduceOp::ArgMax,
                negative.view(),
                1,
                output,
                10..20,
            )
            .unwrap();
        let layout = Layout::contiguous([2]).unwrap();
        let storage = Storage::Metal(output.clone());
        let CpuStorage::I64(best) = metal.transfer_out(View::new(&storage, &layout)).unwrap()
        else {
            unreachable!()
        };
        assert!(best.iter().all(|best| (0..20).contains(best)), "{best:?}");
    }
}

/// Losing any one command buffer of an operation that takes several loses its
/// result, also if the last ones succeed.
#[test]
fn a_result_of_several_command_buffers_needs_all_of_them() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL + 6);
    let context = super::context(PRIVATE_ORDINAL + 6).unwrap();
    let metal = super::MetalBackend {
        ordinal: PRIVATE_ORDINAL + 6,
    };
    let x = Tensor::ones([2, 48], DType::F32, &device).unwrap();
    let whole = Tensor::ones([2, 48], DType::I64, &device).unwrap();
    let column = Tensor::ones([48, 2], DType::F32, &device).unwrap();
    let gemm = context.simdgroup_matrix;
    type Op<'a> = &'a dyn Fn() -> crate::Result<Storage>;
    let ops: [(&str, Op<'_>); 4] = [
        ("argmax", &|| {
            metal.arg_reduce_by(ArgReduceOp::ArgMax, x.view(), 1, 16)
        }),
        ("prod", &|| {
            metal.long_reduce(ReduceOp::Prod, x.view(), 1, 16)
        }),
        ("sum", &|| {
            metal.long_reduce(ReduceOp::Sum, whole.view(), 1, 16)
        }),
        ("matmul", &|| {
            metal.long_matmul(x.view(), column.view(), gemm, 16)
        }),
    ];
    for (name, op) in ops {
        for lost in 0..3 {
            let _ = device.synchronize();
            context.command_fault.arm(lost, 1);
            let result = op().unwrap();
            let _ = device.synchronize();
            assert!(!context.command_fault.disarm());
            let layout = Layout::contiguous([result.len()]).unwrap();
            let read = metal.transfer_out(View::new(&result, &layout));
            assert!(read.is_err(), "{name} without segment {lost}");
        }
    }
}

/// An operand that was invalid already is what a result reports, whichever it is
/// and whatever becomes of the command buffer. That it failed is still reported
/// for the device.
#[test]
fn an_operand_that_failed_comes_before_the_command_buffer() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Metal(PRIVATE_ORDINAL + 9);
    let context = super::context(PRIVATE_ORDINAL + 9).unwrap();
    let healthy = Tensor::ones([1], DType::F32, &device).unwrap();
    let ids = Tensor::from_vec(vec![76i64], [1], &device).unwrap();
    let bad = healthy.index_select(0, &ids).unwrap();
    assert!(device.synchronize().is_err());
    type Op<'a> = &'a dyn Fn() -> crate::Result<Tensor>;
    let ops: [(&str, Op<'_>, bool); 6] = [
        ("bad.neg()", &|| bad.neg(), true),
        ("healthy + bad", &|| healthy.add(&bad), true),
        ("bad + healthy", &|| bad.add(&healthy), true),
        ("cat", &|| Tensor::cat(&[&healthy, &bad], 0), true),
        // Its first operand is lost with the command buffer, before `bad` counts.
        ("(-healthy) + bad", &|| healthy.neg()?.add(&bad), false),
        ("healthy.neg()", &|| healthy.neg(), false),
    ];
    for (name, op, operand) in ops {
        context.command_fault.arm(0, 1);
        let result = op().unwrap();
        let flushed = device.synchronize().unwrap_err().to_string();
        assert!(flushed.contains("injected"), "{name}: {flushed}");
        device.synchronize().unwrap();
        let read = result.sum_all().unwrap().item().unwrap_err().to_string();
        let want = if operand { "index 76" } else { "injected" };
        assert!(read.contains(want), "{name}: {read}");
    }
}

/// The kernels divide by the width of a row; the layers refuse one of nothing
/// before that.
#[test]
fn rows_without_a_width_are_refused() {
    let Some(_lane) = hardware_lane() else { return };
    let x = Tensor::zeros([2, 0], DType::F32, &METAL).unwrap();
    let affine = Tensor::zeros([0], DType::F32, &METAL).unwrap();
    let backend = dispatch::backend(METAL);
    let norm = [x.view(), affine.view(), affine.view()];
    let backward = [x.view(), x.view(), x.view(), affine.view()];
    for (op, inputs, scalars) in [
        (FusedOp::Softmax, &norm[..1], &[][..]),
        (FusedOp::LayerNorm, &norm[..], &[1e-5][..]),
        (FusedOp::LayerNorm, &backward[..], &[][..]),
    ] {
        let result = backend.fused(op, inputs, scalars).map(drop);
        assert!(
            matches!(result, Err(Error::InvalidArg { .. })),
            "{op:?}: {result:?}"
        );
    }
}
