use std::collections::BTreeSet;

use super::*;
use crate::backend::conformance::{self, Call, coverage, generated};
use crate::backend::faults::PRIVATE_ORDINAL;
use crate::backend::validation::MAX_PENDING_VALIDATIONS;

pub(crate) fn adapter_available() -> bool {
    if std::env::var_os("RSTORCH_SKIP_WGPU_TESTS").is_some() {
        eprintln!("skipping WGPU hardware test: RSTORCH_SKIP_WGPU_TESTS is set");
        return false;
    }
    context(0).unwrap_or_else(|error| {
        panic!(
            "WGPU feature enabled but adapter initialization failed: {error}. Set \
             RSTORCH_SKIP_WGPU_TESTS=1 only when this test environment intentionally has no WGPU adapter"
        )
    });
    let info = adapters()[0].get_info();
    eprintln!("WGPU adapter: {} ({:?})", info.name, info.backend);
    true
}

#[test]
fn transfer_and_compute_if_adapter_exists() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(0);
    let x = crate::Tensor::from_vec(vec![1.0f32, -2.0, 3.0], [3], &device).unwrap();
    assert_eq!(
        x.relu().unwrap().to_vec::<f32>().unwrap(),
        vec![1.0, 0.0, 3.0]
    );
    let indices = crate::Tensor::from_vec(vec![2i64, 0], [2], &device).unwrap();
    assert_eq!(
        x.index_select(0, &indices)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        vec![3.0, 1.0]
    );
    assert_eq!(indices.to_vec::<i64>().unwrap(), vec![2, 0]);
    assert_eq!(
        indices
            .index_select(
                0,
                &crate::Tensor::from_vec(vec![1i64, 0], [2], &device).unwrap(),
            )
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        vec![0, 2]
    );
    let wide = crate::Tensor::from_vec(
        vec![i64::MIN, -1, i64::MAX, i64::from(u32::MAX) + 1],
        [2, 2],
        &device,
    )?
    .transpose(0, 1)?;
    assert_eq!(
        wide.index_select(0, &crate::Tensor::from_vec(vec![1i64, 0], [2], &device)?,)?
            .to_vec::<i64>()?,
        vec![-1, i64::from(u32::MAX) + 1, i64::MIN, i64::MAX]
    );
    let flags = crate::Tensor::from_vec(vec![true, false, true], [3], &device)?;
    assert_eq!(
        flags.index_select(0, &indices)?.to_vec::<bool>()?,
        vec![true, true]
    );

    let narrowed = crate::Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2], &device)
        .unwrap()
        .narrow(0, 1, 1)
        .unwrap();
    assert_eq!(narrowed.to_vec::<f32>().unwrap(), vec![3.0, 4.0]);
    Ok(())
}

/// Runs `f` on both devices and requires bit-identical host results.
fn assert_same_as_cpu(what: &str, f: impl Fn(&Device) -> Result<crate::Tensor>) {
    let [cpu, gpu] = [Device::Cpu, Device::Wgpu(0)].map(|device| {
        let result = f(&device).unwrap_or_else(|error| panic!("{what} on {device}: {error}"));
        match result.dtype() {
            DType::I64 => result.to_vec::<i64>().unwrap(),
            DType::Bool => {
                let values = result.to_vec::<bool>().unwrap();
                values.into_iter().map(i64::from).collect()
            }
            _ => {
                let values = result.to_vec::<f32>().unwrap();
                values.into_iter().map(|v| i64::from(v.to_bits())).collect()
            }
        }
    });
    assert_eq!(cpu, gpu, "{what}");
}

/// Word carries, sign handling, and rounding only go wrong at particular
/// magnitudes, so every bit width is visited with random low bits.
#[test]
fn i64_arithmetic_and_conversions_are_exact() {
    if !adapter_available() {
        return;
    }
    let mut rng = crate::Rng::seed(5);
    let mut word = || (rng.uniform(0.0, 4_294_967_296.0) as u64) & 0xffff_ffff;
    let mut wide = vec![0, 1, -1, i64::MIN, i64::MAX, i64::MIN + 1];
    for shift in 0..64 {
        let value = (((word() << 32) | word()) >> shift) as i64;
        wide.extend([value, value.wrapping_neg()]);
        // An exact tie at F32 precision and its two neighbours.
        let tie = ((word() | 0x80_0000) & 0xff_ffff) << 1 | 1;
        let tie = (tie << (shift % 39)) as i64;
        wide.extend([tie - 1, tie, tie + 1, -tie]);
    }
    // Each value against an unrelated one, itself, and its neighbours in the
    // high and in the low word alone.
    let n = wide.len();
    let mut partner = wide.clone();
    partner.rotate_left(n / 3 + 1);
    partner.extend(&wide);
    partner.extend(wide.iter().map(|v| v ^ (1 << 32)));
    partner.extend(wide.iter().map(|v| v ^ 1));
    let wide = wide.repeat(4);
    let on = |values: &[i64], device: &Device| {
        crate::Tensor::from_vec(values.to_vec(), [values.len()], device)
    };
    for op in [
        "add", "sub", "mul", "div", "maximum", "minimum", "eq", "ne", "lt", "le", "gt", "ge",
    ] {
        assert_same_as_cpu(op, |device| {
            let (x, y) = (on(&wide, device)?, on(&partner, device)?);
            match op {
                "add" => x.add(&y),
                "sub" => x.sub(&y),
                "mul" => x.mul(&y),
                "div" => x.div(&y),
                "maximum" => x.maximum(&y),
                "minimum" => x.minimum(&y),
                "eq" => x.eq(&y),
                "ne" => x.ne(&y),
                "lt" => x.lt(&y),
                "le" => x.le(&y),
                "gt" => x.gt(&y),
                _ => x.ge(&y),
            }
        });
    }
    assert_same_as_cpu("i64 to f32", |device| {
        on(&wide, device)?.to_dtype(DType::F32)
    });
    assert_same_as_cpu("i64 to bool", |device| {
        on(&wide, device)?.to_dtype(DType::Bool)
    });
    // Every exponent, with both signs and a full mantissa.
    let floats: Vec<f32> = (0..512u32)
        .flat_map(|high| [high << 23, (high << 23) | (word() as u32 & 0x7f_ffff)])
        .map(f32::from_bits)
        .collect();
    for dtype in [DType::I64, DType::Bool] {
        assert_same_as_cpu(&format!("f32 to {dtype}"), |device| {
            crate::Tensor::from_vec(floats.clone(), [floats.len()], device)?.to_dtype(dtype)
        });
    }
    assert_same_as_cpu("bool to i64", |device| {
        crate::Tensor::from_vec(vec![true, false], [2], device)?.to_dtype(DType::I64)
    });
}

/// The shader spells out the special cases WGSL leaves undefined, and `erf` is
/// two fits whose seam and small arguments a few table rows would miss.
#[test]
fn pow_and_erf_match_the_cpu_over_their_domains() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let compare = |what: &str, inputs: &[f32], f: &dyn Fn(&Device) -> Result<crate::Tensor>| {
        let want = f(&Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let got = f(&Device::Wgpu(0)).unwrap().to_vec::<f32>().unwrap();
        for ((x, want), got) in inputs.iter().zip(&want).zip(&got) {
            // GPUs may flush results below the normal range.
            let close = (want - got).abs() <= 2e-5 * want.abs() + f32::MIN_POSITIVE;
            let same = want == got || (want.is_nan() && got.is_nan()) || close;
            let sign = want.is_nan() || want.is_sign_negative() == got.is_sign_negative();
            assert!(same && sign, "{what} at {x}: {got}, {want} on the CPU");
        }
    };
    let bases = [
        0.0f32,
        1e-20,
        0.3,
        0.5,
        1.0,
        1.5,
        2.0,
        3.7,
        1e20,
        f32::INFINITY,
        f32::NAN,
    ]
    .map(|x| [x, -x])
    .concat();
    for exponent in [
        0.0,
        0.5,
        1.0,
        2.0,
        3.0,
        2.5,
        13.0,
        64.0,
        65.0,
        1e9,
        16_777_216.0,
        f32::INFINITY,
        f32::NAN,
    ] {
        for exponent in [exponent, -exponent] {
            compare(&format!("pow {exponent}"), &bases, &|device| {
                crate::Tensor::from_vec(bases.clone(), [bases.len()], device)?
                    .pow(f64::from(exponent))
            });
        }
    }
    // Results that are exact on the CPU, so `floor` or `eq` can depend on them.
    let integers: Vec<f32> = (-12..=12).map(|v| v as f32).collect();
    for exponent in 1..=6 {
        assert_same_as_cpu(&format!("integer pow {exponent}"), |device| {
            crate::Tensor::from_vec(integers.clone(), [integers.len()], device)?
                .pow(f64::from(exponent))
        });
    }
    let arguments: Vec<f32> = (-120..=20)
        .flat_map(|power| {
            [
                10f32.powf(power as f32 / 4.0),
                -(10f32.powf(power as f32 / 4.0)),
            ]
        })
        .chain([0.0, 0.84, 0.8437, 0.8438, 0.85, f32::INFINITY, f32::NAN])
        .collect();
    compare("erf", &arguments, &|device| {
        crate::Tensor::from_vec(arguments.clone(), [arguments.len()], device)?.erf()
    });
    Ok(())
}

#[test]
fn f16_is_native_or_loudly_unsupported() {
    if !adapter_available() {
        return;
    }
    let device = Device::Wgpu(0);
    let result = crate::Tensor::from_vec(
        vec![half::f16::from_f32(1.5), half::f16::from_f32(-2.0)],
        [2],
        &device,
    );
    if supports_f16(device) {
        let values = result
            .unwrap()
            .relu()
            .unwrap()
            .to_vec::<half::f16>()
            .unwrap();
        assert_eq!(values, vec![half::f16::from_f32(1.5), half::f16::ZERO]);
    } else {
        assert!(matches!(
            result,
            Err(Error::Unsupported {
                dtype: DType::F16,
                ..
            })
        ));
    }
}

fn runs_on_metal(device: Device) -> bool {
    let Device::Wgpu(ordinal) = device else {
        return false;
    };
    adapters()[ordinal].get_info().backend == ::wgpu::Backend::Metal
}

/// Every entry point of the modules this adapter compiles.
fn declared_kernels() -> BTreeSet<String> {
    let mut sources = vec![SOURCE];
    if context(0).unwrap().f16_shaders.is_some() {
        let f16 = [
            F16_SOURCE,
            F16_MIXED_SOURCE,
            F16_OUTPUT_SOURCE,
            F16_INPUT_SOURCE,
        ];
        sources.extend(f16);
    }
    coverage::declared(&sources.concat(), "@compute", "fn ")
}

/// The F32 row kernels come in two versions, and an adapter only ever uses one.
/// The software adapter in CI runs the serial pair, as does any other under
/// `RSTORCH_WGPU_SERIAL_ROWS=1`.
fn unused_row_kernels() -> [(&'static str, &'static str); 2] {
    if context(0).unwrap().serial_row_kernels {
        let reason = "this adapter runs the serial version";
        [("softmax", reason), ("layer_norm", reason)]
    } else {
        let reason = "only software adapters run the serial version";
        [("softmax_serial", reason), ("layer_norm_serial", reason)]
    }
}

#[test]
fn conformance_if_adapter_exists() {
    if !adapter_available() {
        return;
    }
    let report = conformance::run_device(Device::Wgpu(0));
    assert!(
        report.skipped.is_empty(),
        "unexpected unsupported rows: {:?}",
        report.skipped
    );
    report.into_result(Device::Wgpu(0)).unwrap();
}

#[test]
fn generated_cases_match_cpu_and_reach_every_kernel() {
    if adapter_available() {
        let device = Device::Wgpu(0);
        generated::check(
            device,
            &declared_kernels(),
            &unused_row_kernels(),
            |seeds| {
                let split = seeds.filter(|&seed| may_split(&generated::generate(seed).call));
                generated::run(device, split, in_segments)
            },
        );
    }
}

fn may_split(call: &Call) -> bool {
    matches!(
        call,
        Call::Reduce(ReduceOp::Prod, _)
            | Call::ArgReduce(..)
            | Call::Matmul
            | Call::IndexAdd(_)
            | Call::ScatterAdd(_)
            | Call::Conv(..)
    )
}

/// A call that may take several dispatches, forced to: three steps of the loop
/// each, or a few output elements.
fn in_segments(call: &Call, views: &[View<'_>]) -> Result<Vec<Storage>> {
    const SEGMENT: usize = 3;
    let wgpu = WgpuBackend { ordinal: 0 };
    let floats = views.iter().all(|view| {
        matches!(view.dtype(), DType::F32 | DType::I64)
            || (view.dtype() == DType::F16 && supports_f16(Device::Wgpu(0)))
    }) && views[0].dtype() != DType::I64;
    let empty = views.iter().any(|view| view.layout().num_elements() == 0);
    let split = match (call, views) {
        _ if !floats || empty => None,
        (Call::Reduce(ReduceOp::Prod, axis), [x]) => Some(wgpu.long_product(*x, *axis, SEGMENT)),
        (Call::ArgReduce(op, axis), [x]) => Some(wgpu.arg_reduce_by(*op, *x, *axis, SEGMENT)),
        (Call::Matmul, [lhs, rhs]) => Some(wgpu.long_matmul(*lhs, *rhs, SEGMENT)),
        (Call::IndexAdd(axis), [x, indices, src]) => {
            Some(wgpu.long_add(true, *x, *axis, *indices, *src, SEGMENT))
        }
        (Call::ScatterAdd(axis), [x, indices, src]) => {
            Some(wgpu.long_add(false, *x, *axis, *indices, *src, SEGMENT))
        }
        (Call::Conv(op, params), _) => Some(wgpu.conv_with(*op, views, params, Some(7))),
        _ => None,
    };
    match split {
        Some(result) => result.map(|storage| vec![storage]),
        None => call.apply(&wgpu, views),
    }
}

/// The row kernels again, compiled so that some invocations of a group stall
/// after every barrier. A kernel with all the barriers it needs cannot tell; one
/// that reads a slot another invocation may already be reusing always loses.
#[test]
fn row_kernels_match_cpu_however_they_are_scheduled() {
    const BARRIER: &str = "workgroupBarrier();";
    if !generated::stalled_rows_enabled() || !adapter_available() {
        return;
    }
    let context = context(0).unwrap();
    // Each kernel, and how many barriers it has.
    let mut modules = vec![(SOURCE, [("reduce", 2), ("softmax", 5), ("layer_norm", 5)])];
    if context.f16_shaders.is_some() {
        let kernels = [("f16_reduce", 2), ("f16_softmax", 5), ("f16_layer_norm", 5)];
        modules.push((F16_SOURCE, kernels));
    }
    for (source, kernels) in &modules {
        for (kernel, barriers) in kernels {
            let (_, body) = source.split_once(&format!("fn {kernel}(")).unwrap();
            let body = body.split("@compute").next().unwrap();
            assert_eq!(
                body.matches(BARRIER).count(),
                *barriers,
                "a barrier of {kernel} was added, removed, or spelled differently, and would \
                 not be stalled"
            );
        }
    }
    for stalled in ["id < 32u", "id >= 32u"] {
        // `status[3]` is unused, and the write to it keeps the loop alive.
        let stall = format!(
            "fn stall(id: u32) {{ var x = id; if ({stalled}) {{ \
             for (var i = 0u; i < 500u; i += 1u) {{ x = x * x + 7u; }} }} \
             if (x == 1u << 31u) {{ atomicStore(&status[3], x); }} }}"
        );
        for (source, kernels) in &modules {
            let source = source.replace(BARRIER, &format!("{BARRIER} stall(local.x);"));
            let source = [&source, MATH_SOURCE, &stall].concat();
            let module = shader_module(&context.device, "stalling kernels", &source);
            for &(kernel, _) in kernels {
                let descriptor = ::wgpu::ComputePipelineDescriptor {
                    label: Some(kernel),
                    layout: Some(&context.pipeline_layout),
                    module: &module,
                    entry_point: Some(kernel),
                    compilation_options: Default::default(),
                    cache: None,
                };
                let pipeline = context.device.create_compute_pipeline(&descriptor);
                lock_cache(&context.pipelines).insert(kernel, pipeline);
            }
        }
        let failures = generated::run_wide_rows(Device::Wgpu(0), 8, 3);
        // The next use compiles the real ones again.
        for (kernel, _) in modules.iter().flat_map(|(_, kernels)| kernels) {
            lock_cache(&context.pipelines).remove(kernel);
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

/// A documented divergence from the CPU, here so that a change is noticed. WGSL
/// leaves the choice to the driver, so only Metal's is pinned.
#[test]
fn subnormals_count_as_zero_except_in_casts() {
    let device = Device::Wgpu(0);
    if adapter_available() && runs_on_metal(device) {
        let zero = conformance::treats_subnormals_as_zero(device).unwrap();
        assert_eq!(zero, [true, true, false]);
    }
}

/// A documented divergence from the CPU, which adds F32 values in F64: here
/// partial sums are added in F32, and one of them can overflow.
#[test]
fn sums_overflow_like_f32() {
    if adapter_available() {
        let x = crate::Tensor::from_vec(vec![3e38f32, -3e38, 3e38, -3e38], [4], &Device::Wgpu(0));
        assert!(x.unwrap().sum(0).unwrap().item().unwrap().is_nan());
    }
}

/// Two selected elements, the second through index `bad`.
fn selected(bad: i64) -> crate::Tensor {
    selected_on(Device::Wgpu(0), bad)
}

fn selected_on(device: Device, bad: i64) -> crate::Tensor {
    let x = crate::Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &device).unwrap();
    let ids = crate::Tensor::from_vec(vec![0, bad], [2], &device).unwrap();
    x.index_select(0, &ids).unwrap()
}

fn bad_index(result: Result<Vec<f32>>) -> i64 {
    match result {
        Err(Error::IndexOutOfBounds { index, .. }) => index,
        other => panic!("expected an out-of-bounds index, got {other:?}"),
    }
}

fn pending(tensor: &crate::Tensor) -> usize {
    match tensor.storage() {
        Storage::Wgpu(storage) => storage.validations.len(),
        other => panic!("expected WGPU storage, got {}", other.device()),
    }
}

#[test]
fn a_bounds_check_is_carried_once_however_often_its_result_is_used() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    // Its own, because a read by anyone settles every check of a device.
    let device = Device::Wgpu(PRIVATE_ORDINAL + 4);
    let mut x = selected_on(device, 1);
    for _ in 0..12 {
        x = x.add(&x)?;
    }
    assert_eq!(pending(&x), 1);
    assert_eq!(x.to_vec::<f32>()?, vec![4096.0, 8192.0]);
    // The verdict is known now, so nothing downstream needs to carry it.
    assert_eq!(pending(&x.add(&selected_on(device, 2))?), 1);
    Ok(())
}

#[test]
fn every_part_of_a_concatenation_keeps_its_bounds_check() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let valid = crate::Tensor::zeros([2], DType::F32, &Device::Wgpu(0))?;
    for parts in [
        [&selected(7), &valid, &valid],
        [&valid, &selected(7), &valid],
        [&selected(0), &selected(7), &selected(1)],
    ] {
        assert_eq!(bad_index(crate::Tensor::cat(&parts, 0)?.to_vec()), 7);
        assert_eq!(bad_index(crate::Tensor::stack(&parts, 0)?.to_vec()), 7);
    }
    Ok(())
}

#[test]
fn an_empty_result_keeps_the_bounds_checks_behind_it() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(0);
    let ids = crate::Tensor::from_vec(vec![0i64, 9], [2], &device)?;
    let gathered = crate::Tensor::zeros([3], DType::F32, &device)?.gather(0, &ids)?;
    for source in [selected(9), gathered] {
        let empty = source.narrow(0, 0, 0)?;
        assert_eq!(bad_index(empty.to_vec()), 9);
        assert_eq!(bad_index(empty.sum(0)?.to_vec()), 9);
        let fine = empty.zeros_like()?;
        for parts in [[&empty, &fine], [&fine, &empty]] {
            assert_eq!(bad_index(crate::Tensor::cat(&parts, 0)?.to_vec()), 9);
            assert_eq!(bad_index(crate::Tensor::stack(&parts, 0)?.to_vec()), 9);
        }
    }
    Ok(())
}

#[test]
fn a_concatenation_stays_within_the_pending_check_limit() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let parts: Vec<_> = (0..2 * MAX_PENDING_VALIDATIONS + 8)
        .map(|i| selected(if i == 300 { 7 } else { 1 }))
        .collect();
    let whole = crate::Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)?;
    assert!(pending(&whole) <= MAX_PENDING_VALIDATIONS);
    assert_eq!(bad_index(whole.to_vec()), 7);
    Ok(())
}

/// As on the CPU: the first operand's failure, and within one index tensor the
/// first position's, whatever order the invocations ran in.
#[test]
fn the_reported_index_does_not_depend_on_dtype_or_scheduling() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(0);
    let read = |x: crate::Tensor| bad_index(x.to_dtype(DType::F32).and_then(|x| x.to_vec()));
    const LEN: usize = 5000;
    let ids: Vec<i64> = (0..LEN as i64)
        .map(|i| if i < 255 { i % 3 } else { 1000 + i })
        .collect();
    let ids = crate::Tensor::from_vec(ids, [LEN], &device)?;
    for dtype in [DType::F32, DType::F16] {
        if dtype == DType::F16 && !supports_f16(device) {
            continue;
        }
        let x = crate::Tensor::zeros([3], dtype, &device)?;
        for _ in 0..16 {
            assert_eq!(read(x.index_select(0, &ids)?), 1255, "{dtype}");
            assert_eq!(read(x.gather(0, &ids)?), 1255, "{dtype}");
            let none = crate::Tensor::zeros([3, 0], dtype, &device)?;
            assert_eq!(read(none.index_select(0, &ids)?.sum(1)?), 1255, "{dtype}");
        }

        let [cond, on_true, on_false] = [7, 8, 9].map(selected);
        let cond = cond.to_dtype(DType::Bool)?;
        let (on_true, on_false) = (on_true.to_dtype(dtype)?, on_false.to_dtype(dtype)?);
        assert_eq!(read(cond.where_cond(&on_true, &on_false)?), 7, "{dtype}");
        let cond = crate::Tensor::zeros([2], DType::Bool, &device)?;
        assert_eq!(read(cond.where_cond(&on_true, &on_false)?), 8, "{dtype}");
    }
    Ok(())
}

#[test]
fn the_first_operand_with_a_bad_index_is_the_one_reported() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let (first, second) = (selected(7), selected(8));
    let sum = second.add(&first)?;
    assert_eq!(bad_index(sum.to_vec()), 8);
    // Reading a failure does not consume it, here or downstream.
    assert_eq!(bad_index(sum.to_vec()), 8);
    assert_eq!(bad_index(first.add(&sum)?.to_vec()), 7);
    assert_eq!(
        bad_index(crate::Tensor::cat(&[&sum, &first], 0)?.to_vec()),
        8
    );
    Ok(())
}

#[test]
fn a_bad_index_is_reported_under_the_operation_name_for_every_dtype() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(0);
    let ids = crate::Tensor::from_vec(vec![5i64], [1], &device)?;
    for dtype in [DType::F32, DType::I64, DType::F16] {
        if dtype == DType::F16 && !supports_f16(device) {
            continue;
        }
        let picked = crate::Tensor::zeros([3], dtype, &device)?.index_select(0, &ids)?;
        let error = picked.to_device(&Device::Cpu).unwrap_err();
        assert!(
            matches!(
                error,
                Error::IndexOutOfBounds {
                    op: "index_select",
                    ..
                }
            ),
            "{dtype}: {error}"
        );
    }
    Ok(())
}

/// A step taken on a bad index leaves the parameters unusable, not merely
/// unread: every read says so, until good values replace them. An optimizer's
/// moments were computed from the same gradient and need replacing too.
#[test]
fn a_failed_check_stays_with_the_state_it_updated() -> Result<()> {
    use crate::nn::{Embedding, Forward as _, Mode, ModuleExt as _};
    use crate::optim::{Adam, Sgd};
    if !adapter_available() {
        return Ok(());
    }
    // Its own, because a read by anyone settles every check of a device.
    let device = Device::Wgpu(PRIVATE_ORDINAL + 3);
    let mut table = Embedding::new(3, 2, &device, &mut crate::Rng::seed(1))?;
    let good = table.state_dict()?;
    let gradient = |table: &mut Embedding, id: i64| {
        let ids = crate::Tensor::from_vec(vec![0, id], [2], &device)?;
        table.forward(&ids, Mode::TRAIN)?.sum_all()?.backward()
    };
    let read = |table: &Embedding| {
        let state = table.state_dict().unwrap();
        state.get("weight").unwrap().to_vec::<f32>()
    };

    let grads = gradient(&mut table, 7)?;
    Sgd::new(0.1).step(&mut table, grads)?;
    for _ in 0..2 {
        let error = read(&table).unwrap_err();
        assert_eq!(
            error.to_string(),
            "index_select: index 7 out of bounds for axis 0 of size 3"
        );
    }
    table.load_state_dict(&good)?;
    assert!(read(&table).is_ok());

    let mut adam = Adam::new(0.1);
    let grads = gradient(&mut table, 7)?;
    adam.step(&mut table, grads)?;
    table.load_state_dict(&good)?;
    let grads = gradient(&mut table, 1)?;
    adam.step(&mut table, grads)?;
    assert_eq!(bad_index(read(&table)), 7);

    // Now that this is known, a step refuses the moments and touches nothing.
    table.load_state_dict(&good)?;
    let grads = gradient(&mut table, 1)?;
    let refused = adam.step(&mut table, grads);
    assert!(matches!(
        refused,
        Err(Error::IndexOutOfBounds { index: 7, .. })
    ));
    assert!(read(&table).is_ok());

    let grads = gradient(&mut table, 1)?;
    Adam::new(0.1).step(&mut table, grads)?;
    assert!(read(&table).is_ok());
    Ok(())
}

/// A loop that never reads its result back must not accumulate checks.
#[test]
fn unread_bounds_checks_stay_bounded() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let mut x = selected(1);
    let ids = crate::Tensor::from_vec(vec![1i64, 0], [2], &Device::Wgpu(0))?;
    for _ in 0..2 * MAX_PENDING_VALIDATIONS + 1 {
        x = x.index_select(0, &ids)?;
        assert!(pending(&x) <= MAX_PENDING_VALIDATIONS);
    }
    assert_eq!(x.to_vec::<f32>()?, vec![2.0, 1.0]);
    Ok(())
}

/// One dispatch dimension holds 65535 workgroups, which a batched attention
/// softmax (a workgroup per row) and any elementwise op above 16.7 million
/// elements exceed.
#[test]
fn grids_larger_than_one_dispatch_dimension_are_covered() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    const ROWS: usize = 65_535 + 300;
    let values: Vec<f32> = (0..ROWS * 2).map(|i| (i % 7) as f32).collect();
    for op in ["softmax", "sum", "max", "layer_norm"] {
        let [cpu, gpu] = [Device::Cpu, Device::Wgpu(0)].map(|device| {
            let x = crate::Tensor::from_vec(values.clone(), [ROWS, 2], &device).unwrap();
            match op {
                "softmax" => x.softmax(1),
                "sum" => x.sum(1),
                "max" => x.max(1),
                _ => {
                    use crate::nn::Forward as _;
                    let mut norm = crate::nn::LayerNorm::new([2], &device).unwrap();
                    norm.forward(&x, crate::nn::Mode::EVAL)
                }
            }
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
        });
        let same = cpu.iter().zip(&gpu).all(|(a, b)| (a - b).abs() < 1e-5);
        assert!(same && cpu.len() == gpu.len(), "{op} differs from the CPU");
    }

    const LEN: usize = 65_535 * 256 + 300;
    let x = crate::Tensor::full([LEN], 1.0, DType::F32, &Device::Wgpu(0))?.add_scalar(1.0)?;
    let tail = x.narrow(0, LEN - 301, 301)?;
    assert_eq!(tail.to_vec::<f32>()?, vec![2.0; 301]);
    Ok(())
}

/// Every dispatch reads its own parameters, although a batch's worth of them
/// shares one buffer that the host rewrites for each submission.
#[test]
fn parameters_survive_batch_boundaries() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let start = crate::Tensor::zeros([3], DType::F32, &Device::Wgpu(0))?;
    let mut kept = vec![start];
    for step in 0..3 * BATCH_DISPATCHES + 5 {
        kept.push(kept[step].add_scalar(step as f64)?);
    }
    // Newest first, so that the first read is the one that flushes.
    for (step, value) in kept.iter().enumerate().rev() {
        let want = (step * step.saturating_sub(1) / 2) as f32;
        assert_eq!(value.to_vec::<f32>()?, vec![want; 3], "after {step} steps");
    }
    Ok(())
}

/// Uploads are host writes and land ahead of the open batch, so they must never
/// reach a buffer that a recorded dispatch still reads, including one whose
/// tensor is gone and whose buffer went back to the pool.
#[test]
fn host_writes_do_not_overtake_recorded_dispatches() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(0);
    let upload = |value: f32| crate::Tensor::from_vec(vec![value; 8], [8], &device);
    let mut sum = upload(0.0)?;
    let mut doubled = Vec::new();
    let mut want = 0.0;
    for step in 0..2 * BATCH_DISPATCHES {
        let value = step as f32;
        let input = upload(value)?;
        let temporary = input.add_scalar(1.0)?;
        doubled.push(temporary.mul_scalar(2.0)?);
        sum = sum.add(&temporary)?;
        want += value + 1.0;
        drop((input, temporary));
        // Same size class as the buffers just released.
        let _reused = upload(-1.0)?.add_scalar(-1.0)?;
        if step % 50 == 49 {
            assert_eq!(sum.to_vec::<f32>()?, vec![want; 8], "read at step {step}");
        }
    }
    assert_eq!(sum.to_vec::<f32>()?, vec![want; 8]);
    for (step, value) in doubled.iter().enumerate() {
        assert_eq!(value.to_vec::<f32>()?, vec![2.0 * (step as f32 + 1.0); 8]);
    }
    Ok(())
}

/// Threads share one open batch; each must still see only its own results.
#[test]
fn threads_share_a_batch_without_mixing_results() {
    if !adapter_available() {
        return;
    }
    std::thread::scope(|scope| {
        for thread in 0..4 {
            scope.spawn(move || {
                let mut x =
                    crate::Tensor::full([5], thread as f64, DType::F32, &Device::Wgpu(0)).unwrap();
                for step in 1..=200 {
                    x = x.add_scalar(1.0).unwrap();
                    if step % 37 == 0 {
                        let want = vec![(thread + step) as f32; 5];
                        assert_eq!(x.to_vec::<f32>().unwrap(), want);
                    }
                }
                assert_eq!(x.to_vec::<f32>().unwrap(), vec![(thread + 200) as f32; 5]);
            });
        }
    });
}

/// A device of its own, so that a test can narrow its limits or break it
/// without disturbing the others.
fn private_context(adjust: impl FnOnce(&mut Context)) -> Arc<Context> {
    let mut context = create_context(0).unwrap();
    adjust(Arc::get_mut(&mut context).unwrap());
    context
}

#[test]
fn a_tensor_larger_than_a_binding_is_an_error() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let context = private_context(|context| context.max_tensor_bytes = (1000, "max_buffer_size"));
    // Rounding the allocation up must not carry it past the limit.
    assert_eq!(context.allocate("add", 250, DType::F32)?.size(), 1000);
    for (len, dtype) in [
        (251, DType::F32),
        (126, DType::I64),
        (usize::MAX, DType::I64),
    ] {
        let result = context.allocate("add", len, dtype);
        assert!(matches!(result, Err(Error::InvalidArg { op: "add", .. })));
    }

    // The real device is opened with all the adapter has, not the minimum.
    let offered = u64::from(adapters()[0].limits().max_storage_buffer_binding_size);
    let granted = private_context(|_| {}).max_tensor_bytes.0;
    assert!(granted / 4 == offered.min(adapters()[0].limits().max_buffer_size) / 4);
    Ok(())
}

#[test]
fn heavy_dispatches_are_submitted_alone() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    const N: usize = 16;
    // One N x N x N matmul is over this budget; an N x N fill is far below it.
    let context = private_context(|context| context.batch_work = (N * N * N) as u64 - 1);
    let state = || {
        let open = context.batch.lock().unwrap();
        let recorded = open.as_ref().map_or(0, |b| b.params.len() / PARAM_WORDS);
        let submitted = context
            .submissions
            .load(std::sync::atomic::Ordering::Relaxed);
        (submitted, recorded)
    };
    let fill = |value: f32| {
        let mut params = [0; PARAM_WORDS];
        params[0] = (N * N) as u32;
        params[2] = 1;
        params[3] = value.to_bits();
        let output = context.allocate("full", N * N, DType::F32)?;
        context.dispatch(
            "full",
            &[],
            output,
            N * N,
            N * N,
            DType::F32,
            &params,
            false,
            None,
        )
    };
    let (a, b) = (fill(2.0)?, fill(0.5)?);
    assert_eq!(state(), (0, 2));

    let mut params = [0; PARAM_WORDS];
    params[0] = (N * N) as u32;
    params[2..5].fill(N as u32);
    let layout = Layout::contiguous([N, N])?;
    descriptor(&mut params, 8, &layout, "matmul")?;
    descriptor(&mut params, 26, &layout, "matmul")?;
    let output = context.allocate("matmul", N * N, DType::F32)?;
    let product = context.dispatch(
        "matmul",
        &[&a, &b],
        output,
        N * N,
        N * N,
        DType::F32,
        &params,
        false,
        None,
    )?;
    // The fills went out first, then the matmul without waiting for company.
    assert_eq!(state(), (2, 0));
    fill(1.0)?;
    assert_eq!(state(), (2, 1));

    let bytes = context.read(&product.buffer, 4)?;
    assert_eq!(f32::from_ne_bytes(bytes.try_into().unwrap()), N as f32);
    Ok(())
}

/// A split product has the bits of a single dispatch, along any axis and with
/// F16 rounded once. The factors make every regrouping round differently.
#[test]
fn a_long_product_is_split_without_changing_it() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    const N: usize = 100_000;
    let wgpu = WgpuBackend { ordinal: 0 };
    let submissions = || {
        let count = &context(0).unwrap().submissions;
        count.load(std::sync::atomic::Ordering::Relaxed)
    };
    let mut rng = crate::Rng::seed(11);
    let factors: Vec<f32> = (0..2 * N)
        .map(|_| rng.uniform(0.99, 1.0101) as f32)
        .collect();
    for dtype in [DType::F32, DType::F16] {
        if dtype == DType::F16 && !supports_f16(Device::Wgpu(0)) {
            continue;
        }
        for (dims, axis) in [([2, N], 1), ([N, 2], 0)] {
            let x = crate::Tensor::from_vec(factors.clone(), dims, &Device::Wgpu(0))?;
            let x = x.to_dtype(dtype)?.contiguous()?;
            let bits = |segment: usize| -> Result<Vec<u8>> {
                let product = wgpu.long_product(x.view(), axis, segment)?;
                let Storage::Wgpu(product) = &product else {
                    unreachable!()
                };
                assert_eq!((product.dtype, product.len), (dtype, 2));
                product
                    .context
                    .read(&product.buffer, 2 * element_bytes(dtype).unwrap())
            };
            let whole = bits(N)?;
            for segment in [N - 1, N / 2, 30_011] {
                assert_eq!(bits(segment)?, whole, "{dtype} {dims:?} by {segment}");
            }
        }
    }
    // Under the real budget, two full segments go out alone and the odd element
    // with the read. One dispatch for the line would make two submissions.
    let line = 2 * (BATCH_WORK / SERIAL_STEP) as usize + 1;
    let x = crate::Tensor::full([1, line], 1.0, DType::F32, &Device::Wgpu(0))?.contiguous()?;
    x.realize()?;
    let before = submissions();
    assert_eq!(x.prod(1)?.to_vec::<f32>()?, [1.0]);
    assert!(submissions() - before >= 3);
    Ok(())
}

/// The bits of `result`, read back.
fn bytes(result: Result<Storage>) -> Vec<u8> {
    let Storage::Wgpu(value) = result.unwrap() else {
        unreachable!()
    };
    let bytes = value.len * element_bytes(value.dtype).unwrap();
    value.context.read(&value.buffer, bytes).unwrap()
}

/// Splitting a loop changes no bit of what it computes, whatever the segment.
#[test]
fn long_loops_are_split_without_changing_them() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    const N: usize = 20_000;
    let device = Device::Wgpu(0);
    let wgpu = WgpuBackend { ordinal: 0 };
    let mut rng = crate::Rng::seed(12);
    let mut values =
        |len: usize| -> Vec<f32> { (0..len).map(|_| rng.normal(0.0, 1.0) as f32).collect() };
    let (rows, columns, table) = (values(3 * N), values(2 * N), values(12));
    let picks: Vec<i64> = (0..N as i64).map(|i| i * i % 4).collect();
    let picks = crate::Tensor::from_vec(picks, [N], &device)?;
    let grid = picks.unsqueeze(1)?.broadcast_to([N, 3])?.contiguous()?;
    for dtype in [DType::F32, DType::F16] {
        if dtype == DType::F16 && !supports_f16(device) {
            continue;
        }
        let on = |values: &[f32], dims: [usize; 2]| {
            crate::Tensor::from_vec(values.to_vec(), dims, &device)?.to_dtype(dtype)
        };
        let (a, b) = (on(&rows, [3, N])?, on(&columns, [N, 2])?);
        let (x, src) = (on(&table, [4, 3])?, on(&rows, [N, 3])?);
        // Ties, so that the first of them has to win across segments.
        let ties = a.mul_scalar(4.0)?.round()?;
        let run = |segment: usize| {
            [
                bytes(wgpu.long_matmul(a.view(), b.view(), segment)),
                bytes(wgpu.arg_reduce_by(ArgReduceOp::ArgMax, ties.view(), 1, segment)),
                bytes(wgpu.arg_reduce_by(ArgReduceOp::ArgMin, a.view(), 1, segment)),
                bytes(wgpu.long_add(true, x.view(), 0, picks.view(), src.view(), segment)),
                bytes(wgpu.long_add(false, x.view(), 0, grid.view(), src.view(), segment)),
            ]
        };
        let whole = [
            bytes(wgpu.matmul(a.view(), b.view())),
            bytes(wgpu.arg_reduce(ArgReduceOp::ArgMax, ties.view(), 1)),
            bytes(wgpu.arg_reduce(ArgReduceOp::ArgMin, a.view(), 1)),
            bytes(wgpu.index_add(x.view(), 0, picks.view(), src.view())),
            bytes(wgpu.scatter_add(x.view(), 0, grid.view(), src.view())),
        ];
        for segment in [N, N - 1, N / 2, 3_001] {
            assert_eq!(run(segment), whole, "{dtype} by {segment}");
        }

        let image = on(&rows[..2 * 36 * 16], [2 * 36, 16])?.reshape([2, 4, 9, 16])?;
        let kernel = on(&columns[..5 * 4 * 9], [5, 36])?.reshape([5, 4, 3, 3])?;
        let params = Conv2dParams {
            kernel: (3, 3),
            stride: (2, 1),
            padding: (1, 1),
            dilation: (1, 1),
        };
        let inputs = [image.view(), kernel.view()];
        let conv = |part| bytes(wgpu.conv_with(ConvOp::Conv2d, &inputs, &params, part));
        for part in [1000, 256, 77] {
            assert_eq!(conv(Some(part)), conv(None), "{dtype} by {part}");
        }
    }
    Ok(())
}

/// The public calls split what would take too long, and no more than that.
#[test]
fn a_long_line_takes_several_submissions() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(0);
    let context = context(0)?;
    let submissions = || {
        let count = &context.submissions;
        count.load(std::sync::atomic::Ordering::Relaxed)
    };
    let line = 2 * context.segment(1) + 1;
    let x = crate::Tensor::full([1, line], 1.0, DType::F32, &device)?;
    let y = x.transpose(0, 1)?.contiguous()?;
    y.realize()?;
    // Two full segments go out alone and the odd element with the read.
    let before = submissions();
    assert_eq!(x.matmul(&y)?.to_vec::<f32>()?, [line as f32]);
    assert!(submissions() - before >= 3);
    let before = submissions();
    assert_eq!(x.argmax(1)?.to_vec::<i64>()?, [0]);
    assert!(submissions() - before >= 3);
    Ok(())
}

/// The loops whose length is not visible in the output size.
#[test]
fn work_estimates_count_the_inner_loop() {
    let mut params = [1; PARAM_WORDS];
    params[0] = 10;
    params[4] = 1000;
    assert_eq!(estimated_work("reduce", &params), 10_000);
    assert_eq!(estimated_work("binary", &params), 10);
    // Few outputs run no faster than one, if each is a loop of its own.
    params[2] = PRODUCT;
    for (outputs, wide) in [(10, SERIAL_STEP), (1 << 20, 1 << 20)] {
        params[0] = outputs;
        for entry in [
            "matmul",
            "f16_matmul",
            "index_add",
            "f16_scatter_add",
            "reduce",
        ] {
            assert_eq!(estimated_work(entry, &params), 1000 * wide, "{entry}");
        }
        params[6] = 400;
        assert_eq!(estimated_work("arg_reduce", &params), 600 * wide);
    }
    params = [1; PARAM_WORDS];
    params[..2].copy_from_slice(&[25, 15]);

    // batch 2, 3 -> 5 channels, 7 x 7 kernel, 11 x 13 output, stride 2 x 3.
    params[3..8].copy_from_slice(&[2, 3, 17, 19, 5]);
    params[14..18].copy_from_slice(&[7, 7, 11, 13]);
    params[22..24].copy_from_slice(&[2, 3]);
    for (op, inner) in [
        (0, 3 * 49),
        (1, 49),
        (3, 5 * 49),
        (4, 2 * 143),
        (5, 49 * 4 * 3),
    ] {
        params[2] = op;
        assert_eq!(estimated_work("conv", &params), 10 * inner, "conv op {op}");
    }
    params = [u32::MAX; PARAM_WORDS];
    assert_eq!(
        estimated_work("matmul", &params),
        u64::from(u32::MAX).pow(2)
    );
}

#[test]
fn staging_buffers_are_shared_and_bounded() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let context = private_context(|_| {});
    let idle = || -> Vec<u64> {
        let pool = context.readbacks.lock().unwrap();
        pool.iter().map(::wgpu::Buffer::size).collect()
    };
    // Outputs just over a mebibyte, as if with a growing number of verdicts.
    for extra in 1..=16 {
        let staging = context.take_staging((1 << 20) + extra * 256)?;
        context.return_staging(staging);
    }
    assert_eq!(idle(), [2 << 20]);
    for mebibytes in [8, 16, 32, 65] {
        let staging = context.take_staging(mebibytes << 20)?;
        context.return_staging(staging);
        assert!(idle().iter().sum::<u64>() <= STAGING_POOL_BYTES);
    }
    Ok(())
}

#[test]
fn reading_an_empty_tensor_flushes_the_batch() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let context = private_context(|_| {});
    let mut params = [0; PARAM_WORDS];
    params[0] = 4;
    params[2] = 1;
    let output = context.allocate("full", 4, DType::F32)?;
    let filled = context.dispatch("full", &[], output, 4, 4, DType::F32, &params, false, None)?;
    assert!(context.batch.lock().unwrap().is_some());
    assert!(context.read(&filled.buffer, 0)?.is_empty());
    assert!(context.batch.lock().unwrap().is_none());
    Ok(())
}

#[test]
fn a_lost_batch_is_reported_as_an_error() {
    if !adapter_available() {
        return;
    }
    let context = private_context(|_| {});
    let output = context.allocate("full", 4, DType::F32).unwrap();
    std::thread::scope(|scope| {
        let recording = scope.spawn(|| {
            let _open = context.batch.lock().unwrap();
            panic!("standing in for a driver error");
        });
        recording.join().unwrap_err();
    });
    let read = context.read(&output, 16);
    assert!(matches!(
        read,
        Err(Error::Backend {
            op: "transfer_out",
            ..
        })
    ));
}

/// Embedding, cross-entropy, backward and `AdamW`, and a step that gathers
/// repeatedly: a deferred check must not cost a wait.
#[test]
fn a_training_step_waits_for_nothing() {
    use crate::nn::{Forward as _, Mode};
    use std::sync::atomic::Ordering::Relaxed;
    if !adapter_available() {
        return;
    }
    let device = Device::Wgpu(PRIVATE_ORDINAL + 2);
    let context = context(PRIVATE_ORDINAL + 2).unwrap();
    let dispatches = || context.dispatches.load(Relaxed);
    let polls = || context.polls.load(Relaxed);
    let mut rng = crate::Rng::seed(3);
    let mut table = crate::nn::Embedding::new(32, 32, &device, &mut rng).unwrap();
    let ids = crate::Tensor::from_vec((0..16i64).collect::<Vec<_>>(), [16], &device).unwrap();
    let mut optimizer = crate::optim::AdamW::new(0.01, 0.0);
    let mut step = || {
        let logits = table.forward(&ids, Mode::TRAIN).unwrap();
        let loss = logits.cross_entropy(&ids).unwrap();
        optimizer
            .step(&mut table, loss.backward().unwrap())
            .unwrap();
    };
    step();
    let before = (dispatches(), polls());
    step();
    eprintln!("training step: {} dispatches", dispatches() - before.0);
    let x = crate::Tensor::ones([16, 32], DType::F32, &device).unwrap();
    let x = x.traced().unwrap();
    let picks = crate::Tensor::zeros([16, 4], DType::I64, &device).unwrap();
    let start = dispatches();
    let mut sum = x.gather(1, &picks).unwrap();
    for _ in 0..15 {
        sum = sum.add(&x.gather(1, &picks).unwrap()).unwrap();
    }
    let grads = sum.sum_all().unwrap().backward().unwrap();
    let _ = grads.wrt_input(&x).unwrap();
    eprintln!("gather step: {} dispatches", dispatches() - start);
    assert_eq!(polls(), before.1);
}

/// As on Metal: an error of the call that needed the buffer, and the next one
/// works.
#[test]
fn a_failed_allocation_is_an_error_and_leaves_the_device_usable() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(PRIVATE_ORDINAL);
    let context = context(PRIVATE_ORDINAL)?;
    let x = crate::Tensor::from_vec(vec![1.0f32, 2.0], [2], &device)?;
    let cached = || -> usize { lock_cache(&context.buffers).values().map(Vec::len).sum() };
    // Leaves an idle buffer behind, which is given up before giving up.
    drop(crate::Tensor::zeros([5000], DType::F32, &device)?);
    assert_eq!(cached(), 1);
    context.allocation_fault.arm(0, 1);
    let big = crate::Tensor::zeros([9000], DType::F32, &device)?;
    assert_eq!(cached(), 1);

    let ids = crate::Tensor::from_vec(vec![1i64], [1], &device)?;
    type Op<'a> = &'a dyn Fn() -> Result<crate::Tensor>;
    let ops: [(&str, Op<'_>); 5] = [
        ("add", &|| big.add(&big)),
        ("index_select", &|| big.index_select(0, &ids)),
        ("full", &|| {
            crate::Tensor::zeros([20_000], DType::F32, &device)
        }),
        ("from_vec", &|| {
            crate::Tensor::from_vec(vec![0.0f32; 30_000], [30_000], &device)
        }),
        ("to_device", &|| big.to_device(&Device::Cpu)),
    ];
    for (name, op) in ops {
        // Any one of its buffers may fail to come the first time, and what is
        // cached or in flight is given up for it.
        for buffer in 0..5 {
            let _in_flight = big.add(&big)?;
            context.allocation_fault.arm(buffer, 1);
            op().unwrap_or_else(|error| panic!("{name}, buffer {buffer}: {error}"));
        }
        context.allocation_fault.disarm();
        for buffer in 0.. {
            lock_cache(&context.buffers).clear();
            lock_cache(&context.readbacks).clear();
            // Both the first attempt and the one after giving up idle buffers.
            context.allocation_fault.arm(buffer, 2);
            let result = op();
            let struck = result.is_err();
            context.allocation_fault.disarm();
            match result {
                Err(Error::Backend { msg, .. }) => {
                    assert!(msg.contains("could not allocate"), "{name}: {msg}");
                }
                Err(other) => panic!("{name}: {other}"),
                Ok(_) => assert!(buffer > 0, "{name} allocates nothing"),
            }
            assert_eq!(x.add(&x)?.to_vec::<f32>()?, [2.0, 4.0]);
            if !struck {
                break;
            }
        }
    }
    device.synchronize()
}

/// The errors of a real device reach the same place without a panic: one that
/// costs a buffer, and one that costs the device.
#[test]
fn driver_errors_are_recorded_instead_of_panicking() {
    if !adapter_available() {
        return;
    }
    let context = private_context(|_| {});
    // Refused before anything is allocated.
    let limit = context.device.limits().max_buffer_size;
    let error = context
        .new_buffer("test", limit + 4, ::wgpu::BufferUsages::STORAGE)
        .unwrap_err();
    assert!(error.to_string().starts_with("wgpu_device: "), "{error}");
    let again = context.allocate("add", 1, DType::F32).unwrap_err();
    assert_eq!(again.to_string(), error.to_string());
}

#[test]
fn a_tensor_above_the_binding_limit_is_refused_by_name() {
    if !adapter_available() {
        return;
    }
    let (limit, name) = context(0).unwrap().max_tensor_bytes;
    let len = limit as usize / 4 + 1;
    let error = crate::Tensor::zeros([len], DType::F32, &Device::Wgpu(0)).unwrap_err();
    assert!(matches!(error, Error::InvalidArg { .. }), "{error}");
    assert!(error.to_string().contains(name), "{error}");
}

#[test]
fn a_missing_adapter_is_an_error() {
    if !adapter_available() {
        return;
    }
    let missing = Device::Wgpu(PRIVATE_ORDINAL - 1);
    for dtype in [DType::F32, DType::F16, DType::I64] {
        assert!(crate::Tensor::zeros([1], dtype, &missing).is_err());
    }
    assert!(matches!(
        crate::Tensor::zeros([1], DType::F32, &missing),
        Err(Error::Backend {
            op: "wgpu_device",
            ..
        })
    ));
    assert!(missing.synchronize().is_err());
    let host = crate::Tensor::zeros([1], DType::F32, &Device::Cpu).unwrap();
    assert!(host.to_device(&missing).is_err());
}

/// Once the device is gone, every call says so: none panics or waits forever.
#[test]
fn a_lost_device_fails_every_call() -> Result<()> {
    use crate::nn::{Forward as _, Linear, Mode, ModuleExt as _};
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(PRIVATE_ORDINAL + 1);
    let context = context(PRIVATE_ORDINAL + 1)?;
    let mut rng = crate::Rng::seed(1);
    let mut layer = Linear::new(2, 2, &device, &mut rng)?;
    let mut optimizer = crate::optim::Adam::new(0.1);
    let x = crate::Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2], &device)?;
    let ids = crate::Tensor::from_vec(vec![1i64, 0], [2], &device)?;
    let grads = layer.forward(&x, Mode::TRAIN)?.sum_all()?.backward()?;
    // Still recorded when the device goes.
    let open = x.add(&x)?;
    let checked = x.index_select(0, &ids)?;

    context.device.destroy();
    let reason = |error: Error| match error {
        Error::Backend { msg, .. } => msg,
        other => panic!("{other}"),
    };
    let first = reason(open.to_vec::<f32>().unwrap_err());
    let state = |layer: &Linear| {
        let state = layer.state_dict()?;
        state.get("weight").unwrap().to_vec::<f32>().map(drop)
    };
    let results: Vec<(&str, Result<()>)> = vec![
        ("to_vec", open.to_vec::<f32>().map(drop)),
        ("checked", checked.to_vec::<f32>().map(drop)),
        ("view", x.narrow(0, 1, 1)?.to_vec::<f32>().map(drop)),
        ("item", x.sum_all().and_then(|x| x.item()).map(drop)),
        ("realize", open.realize()),
        ("realize checked", checked.realize()),
        ("to_device", x.to_device(&Device::Cpu).map(drop)),
        (
            "from_vec",
            crate::Tensor::from_vec(vec![1.0f32], [1], &device).map(drop),
        ),
        (
            "zeros",
            crate::Tensor::zeros([4], DType::F32, &device).map(drop),
        ),
        ("binary", x.add(&x).map(drop)),
        ("unary", x.exp().map(drop)),
        ("compare", x.eq(&x).map(drop)),
        ("cast", x.to_dtype(DType::I64).map(drop)),
        ("reduce", x.sum(1).map(drop)),
        ("argmax", x.argmax(1).map(drop)),
        ("matmul", x.matmul(&x).map(drop)),
        ("softmax", x.softmax(1).map(drop)),
        ("index_select", x.index_select(0, &ids).map(drop)),
        ("cat", crate::Tensor::cat(&[&x, &x], 0).map(drop)),
        ("forward", layer.forward(&x, Mode::TRAIN).map(drop)),
        ("step", optimizer.step(&mut layer, grads)),
        ("state", state(&layer)),
        ("synchronize", device.synchronize()),
    ];
    for (name, result) in results {
        assert_eq!(reason(result.expect_err(name)), first, "{name}");
    }
    // Nor does any of it reach another device.
    let other = crate::Tensor::ones([2], DType::F32, &Device::Wgpu(0))?;
    assert_eq!(other.to_vec::<f32>()?, [1.0, 1.0]);
    Ok(())
}

/// Checks do not add up while there is no memory to read them with, and one that
/// belongs to a call that failed is not reported by another.
#[test]
fn unread_checks_stay_bounded_when_they_cannot_be_read() -> Result<()> {
    if !adapter_available() {
        return Ok(());
    }
    let device = Device::Wgpu(PRIVATE_ORDINAL + 5);
    let context = context(PRIVATE_ORDINAL + 5)?;
    let mut kept = Vec::new();
    while context.ledger.unread().len() < MAX_PENDING_VALIDATIONS - 1 {
        kept.push(selected_on(device, 1));
    }
    let x = crate::Tensor::ones([3], DType::F32, &device)?;
    let bad = crate::Tensor::from_vec(vec![7i64], [1], &device)?;
    let good = crate::Tensor::from_vec(vec![0i64], [1], &device)?;
    for round in 0..8 {
        // An idle output, so that the status buffer is the next to be created.
        drop(crate::Tensor::zeros([1], DType::F32, &device)?);
        lock_cache(&context.readbacks).clear();
        context
            .allocation_fault
            .arm(usize::from(round < 4), usize::MAX);
        let picked = x.index_select(0, &bad);
        context.allocation_fault.disarm();
        assert!(context.ledger.unread().len() <= MAX_PENDING_VALIDATIONS);
        // One that did get through answers for itself.
        if let Ok(picked) = picked {
            assert_eq!(bad_index(picked.to_vec()), 7);
        }
    }
    device.synchronize()?;
    assert_eq!(x.index_select(0, &good)?.to_vec::<f32>()?, [1.0]);
    Ok(())
}
