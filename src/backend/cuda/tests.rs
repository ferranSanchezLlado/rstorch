use std::sync::MutexGuard;

use super::*;
use crate::Tensor;
use crate::backend::conformance::{self, Call, coverage, generated};
use crate::backend::faults::PRIVATE_ORDINAL;
use crate::rng::Rng;

const CUDA: Device = Device::Cuda(0);

/// Device 0 with a context for tests that leave a bad index behind. Any read on
/// the same context may report it, and tests elsewhere read [`CUDA`] without taking
/// the lane.
pub(crate) const SPOILED: Device = Device::Cuda(PRIVATE_ORDINAL + 7);

/// Serialize hardware tests, or `None` where they are switched off. A panic in one
/// of them does not stop the others.
pub(crate) fn hardware_lane() -> Option<MutexGuard<'static, ()>> {
    static HARDWARE_LANE: Mutex<()> = Mutex::new(());
    if std::env::var_os("RSTORCH_SKIP_CUDA_TESTS").is_some() {
        eprintln!("skipping CUDA hardware test: RSTORCH_SKIP_CUDA_TESTS is set");
        return None;
    }
    let guard = HARDWARE_LANE.lock().unwrap_or_else(PoisonError::into_inner);
    assert!(
        is_available(0),
        "CUDA feature enabled but device initialization failed; set \
         RSTORCH_SKIP_CUDA_TESTS=1 only when this test environment intentionally has no CUDA device"
    );
    Some(guard)
}

#[test]
fn invalid_ordinal_is_loud() {
    let error = Tensor::zeros([1], DType::F32, &Device::Cuda(usize::MAX)).unwrap_err();
    assert!(matches!(
        error,
        Error::Backend {
            op: "cuda_device",
            ..
        }
    ));
}

#[test]
fn required_backend_table_matches_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    let report = conformance::run_device(CUDA);
    assert!(
        report.skipped.is_empty(),
        "unexpected unsupported rows: {:?}",
        report.skipped
    );
    report.into_result(CUDA).unwrap();
}

/// The seeded cases, and with them every kernel. Whatever may take several launches
/// runs a second time, forced to.
#[test]
fn generated_cases_match_cpu_and_reach_every_kernel() {
    let Some(_lane) = hardware_lane() else { return };
    let declared = coverage::declared(PTX, ".entry", " ");
    let cuda = CudaBackend { ordinal: 0 };
    generated::check(CUDA, &declared, &[], |seeds| {
        let of = |wanted: fn(&Call) -> bool| {
            seeds
                .clone()
                .filter(move |&seed| wanted(&generated::generate(seed).call))
        };
        // Either way to compute what has two.
        let mut failures = Vec::new();
        for gemm in [false, true] {
            let matmuls = of(|call| matches!(call, Call::Matmul));
            failures.extend(generated::run(CUDA, matmuls, |_, views| {
                Ok(vec![cuda.matmul_with(views[0], views[1], Some(gemm))?])
            }));
        }
        // With at most one block of outputs in a launch, and with some, but not all.
        let ways = [
            (false, GEMM_WORK),
            (true, GEMM_WORK),
            (true, 1),
            (true, 1 << 20),
        ];
        for (product, work) in ways {
            let convs = of(|call| matches!(call, Call::Conv(..)));
            failures.extend(generated::run(CUDA, convs, |call, views| {
                let Call::Conv(op, params) = call else {
                    unreachable!()
                };
                Ok(vec![cuda.conv_with(
                    *op,
                    views,
                    params,
                    Some(product),
                    work,
                )?])
            }));
        }
        let long = of(|call| {
            matches!(
                call,
                Call::Reduce(..) | Call::ArgReduce(..) | Call::Matmul | Call::Conv(..)
            )
        });
        failures.extend(generated::run(CUDA, long, |call, views| {
            let stored = views.iter().all(|view| {
                matches!(view.dtype(), DType::F32 | DType::F16 | DType::I64)
                    && view.layout().num_elements() != 0
            });
            let storage = match (call, views) {
                _ if !stored => return call.apply(&cuda, views),
                (&Call::Reduce(op, axis), [x]) if runs_in_order(op, x.dtype()) => {
                    cuda.long_reduce(op, *x, axis, 3)?
                }
                (&Call::ArgReduce(op, axis), [x]) => cuda.arg_reduce_by(op, *x, axis, 3)?,
                (Call::Matmul, [lhs, rhs]) => cuda.long_matmul(*lhs, *rhs, 16, Some(true))?,
                (Call::Conv(ConvOp::Conv2dWeightGrad, params), views) => {
                    cuda.conv_weight_grad(views, params, 3, None)?
                }
                (Call::Conv(op @ (ConvOp::Conv2d | ConvOp::Conv2dInputGrad), params), views) => {
                    cuda.conv_by(*op, views, params, 300, None)?
                }
                (Call::Conv(op, params), views) => cuda.pool_by(*op, views, params, 300, 2)?,
                _ => return call.apply(&cuda, views),
            };
            Ok(vec![storage])
        }));
        failures
    });
}

/// The row kernels again, with some threads of a block held up after every barrier.
/// A kernel with all the barriers it needs cannot tell; one that reads scratch
/// memory another thread may already be reusing always loses.
#[test]
fn row_kernels_match_cpu_however_they_are_scheduled() {
    // Three in every reduction, of which a kernel has between two and four.
    const BARRIERS: usize = 66;
    if !generated::stalled_rows_enabled() {
        return;
    }
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Cuda(PRIVATE_ORDINAL + 1);
    let context = context(PRIVATE_ORDINAL + 1).unwrap();
    let mut entries = PTX.split(".visible .entry ");
    let header = entries.next().unwrap();
    let row_kernels: Vec<&str> = entries.filter(|k| parallel(name_of(k))).collect();
    let barriers: usize = row_kernels
        .iter()
        .map(|k| k.matches("bar.sync").count())
        .sum();
    assert_eq!(
        barriers, BARRIERS,
        "a barrier was added or removed; count them again and check each is stalled"
    );
    for late in ["lt", "ge"] {
        let mut source = header.to_owned();
        for kernel in &row_kernels {
            source += ".visible .entry ";
            for (at, code) in kernel.split_inclusive("bar.sync \t0;").enumerate() {
                source += code;
                if code.ends_with("bar.sync \t0;") {
                    source += &stall(late, at);
                }
            }
        }
        let module = context.raw.load_module(Ptx::from_src(source)).unwrap();
        for kernel in &row_kernels {
            let function = module.load_function(name_of(kernel)).unwrap();
            lock_cache(&context.functions).insert(name_of(kernel).to_owned(), function);
        }
        let failures = generated::run_wide_rows(device, 8, 3);
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

fn name_of(entry: &str) -> &str {
    entry.split('(').next().unwrap()
}

fn parallel(kernel: &str) -> bool {
    kernel.contains("_parallel_")
}

/// PTX that keeps threads below 32 (`lt`) or from there on (`ge`) waiting for a few
/// microseconds.
fn stall(late: &str, at: usize) -> String {
    format!(
        "\n{{\n.reg .u32 %late, %from, %now;\n.reg .pred %is;\n\
         mov.u32 %late, %tid.x;\nsetp.{late}.u32 %is, %late, 32;\n@!%is bra $go{at};\n\
         mov.u32 %from, %clock;\n$wait{at}:\nmov.u32 %now, %clock;\n\
         sub.u32 %now, %now, %from;\nsetp.lt.u32 %is, %now, 5000;\n@%is bra $wait{at};\n\
         $go{at}:\n}}\n"
    )
}

/// How many representable values apart two results are.
fn ulps(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    let ordered = |v: f32| {
        let bits = v.to_bits() as i32;
        if bits < 0 { i32::MIN - bits } else { bits }
    };
    ordered(a).abs_diff(ordered(b))
}

/// Against known values, because the reference of the test below is wrong for these
/// where Rust uses the GNU runtime of Windows.
#[test]
#[allow(clippy::excessive_precision)]
fn sin_and_cos_are_reduced_exactly() {
    let Some(_lane) = hardware_lane() else { return };
    let cases: [(f32, f32, f32); 8] = [
        (200000.0, -0.0714518949, 0.997444034),
        (16777216.0, -0.779563665, 0.626322985),
        (1.52242074e+10, 8.87635761e-05, 1.0),
        (9.99999987e+14, 0.994434297, 0.105358481),
        (1.00000002e+20, 0.656576693, 0.754259288),
        (1.00000002e+30, -0.791163445, -0.61160481),
        (-1.00000002e+30, 0.791163445, -0.61160481),
        (3.40282347e+38, -0.521876514, 0.853021026),
    ];
    let x = Tensor::from_vec(cases.map(|case| case.0).to_vec(), [cases.len()], &CUDA).unwrap();
    let sin = x.sin().unwrap().to_vec::<f32>().unwrap();
    let cos = x.cos().unwrap().to_vec::<f32>().unwrap();
    for ((x, want_sin, want_cos), (sin, cos)) in cases.into_iter().zip(sin.into_iter().zip(cos)) {
        assert!(
            ulps(want_sin, sin) <= 2,
            "sin({x:e}) is {want_sin:e}, got {sin:e}"
        );
        assert!(
            ulps(want_cos, cos) <= 2,
            "cos({x:e}) is {want_cos:e}, got {cos:e}"
        );
    }
}

/// Every magnitude there is, both signs, and the values with an answer of their own.
#[test]
fn elementary_functions_match_the_cpu_at_every_magnitude() {
    let Some(_lane) = hardware_lane() else { return };
    // `f64::sin` of a large angle is wrong there, so it is no reference.
    let wrong = cfg!(all(windows, target_env = "gnu"));
    let mut values: Vec<f32> = (0x0080_0000..0x7f80_0000)
        .step_by(6143)
        .map(f32::from_bits)
        .collect();
    values.extend((0..100_000).map(|i| i as f32 * 1e-3));
    values.extend([0.0, 1.0, f32::INFINITY, f32::NAN, 1e-40]);
    values.extend(values.clone().iter().map(|v| -v));
    type Op = fn(&Tensor) -> Result<Tensor>;
    let ops: [(&str, Op, u32); 11] = [
        ("sin", Tensor::sin, 2),
        ("cos", Tensor::cos, 2),
        ("expm1", Tensor::expm1, 2),
        ("log1p", Tensor::log1p, 2),
        ("recip", Tensor::recip, 0),
        ("erf", Tensor::erf, 2),
        ("sign", Tensor::sign, 0),
        ("floor", Tensor::floor, 0),
        ("ceil", Tensor::ceil, 0),
        ("round", Tensor::round, 0),
        ("tanh", Tensor::tanh, 2),
    ];
    for dtype in [DType::F32, DType::F16] {
        for (name, op, most) in ops {
            let run = |device: &Device| {
                let x = Tensor::from_vec(values.clone(), [values.len()], device).unwrap();
                let y = op(&x.to_dtype(dtype).unwrap()).unwrap();
                y.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
            };
            // An F16 result is that of F32 rounded, so it is off by one step at most.
            let most = if dtype == DType::F16 { 1 << 13 } else { most };
            let (cpu, cuda) = (run(&Device::Cpu), run(&CUDA));
            let mut worst = (0, 0.0);
            for ((&x, &want), &got) in values.iter().zip(&cpu).zip(&cuda) {
                if wrong && matches!(name, "sin" | "cos") && x.abs() > 1e5 {
                    continue;
                }
                let off = ulps(want, got);
                if off > worst.0 {
                    worst = (off, x);
                }
                assert!(
                    off <= most,
                    "{dtype} {name}({x:e}): {want:e} on the CPU, {got:e}"
                );
                assert!(
                    want != 0.0 || want.is_sign_negative() == got.is_sign_negative(),
                    "{dtype} {name}({x:e}): {want:e} on the CPU, {got:e}"
                );
            }
            eprintln!("{dtype} {name}: {} ULP at {:e}", worst.0, worst.1);
        }
    }
}

#[test]
fn pow_matches_the_cpu_on_every_special_pair() {
    let Some(_lane) = hardware_lane() else { return };
    let mut values = vec![f32::NAN, 1e-3, 1e4, 16_777_216.0, -16_777_215.0];
    for v in [0.0f32, 0.5, 1.0, 2.0, 2.5, 3.0, 7.0, f32::INFINITY] {
        values.extend([v, -v]);
    }
    let n = values.len();
    let run = |device: &Device, exponent: Option<f32>| {
        let v = Tensor::from_vec(values.clone(), [n], device).unwrap();
        let base = v.reshape([n, 1]).unwrap().broadcast_to([n, n]).unwrap();
        let backend = crate::backend::dispatch::backend(*device);
        let result = match exponent {
            Some(exponent) => {
                backend.binary_scalar(BinaryOp::Pow, base.view(), f64::from(exponent))
            }
            None => {
                let exponents = v.broadcast_to([n, n]).unwrap();
                backend.binary(BinaryOp::Pow, base.view(), exponents.view())
            }
        }
        .unwrap();
        let dense = Layout::contiguous([n * n]).unwrap();
        let host = backend.transfer_out(View::new(&result, &dense)).unwrap();
        let CpuStorage::F32(host) = host else {
            panic!("pow changed the dtype")
        };
        host
    };
    for exponent in std::iter::once(None).chain(values.iter().copied().map(Some)) {
        let (cpu, cuda) = (run(&Device::Cpu, exponent), run(&CUDA, exponent));
        for (at, (&want, &got)) in cpu.iter().zip(cuda.iter()).enumerate() {
            let (base, exponent) = (values[at / n], exponent.unwrap_or(values[at % n]));
            assert!(
                ulps(want, got) <= 16,
                "{base}^{exponent}: {want:e} on the CPU, {got:e}"
            );
        }
    }
}

/// Partial products must be taken in the CPU's order: regrouped, these overflow
/// on one side and underflow on the other, and `inf * 0` is NaN.
#[test]
fn prod_stays_finite_where_the_cpu_product_is() {
    let Some(_lane) = hardware_lane() else { return };
    let values: Vec<f32> = [1e20f32, 1e-20].repeat(512);
    let x = Tensor::from_vec(values, [1024], &CUDA).unwrap();
    let product = x.prod(0).unwrap().item().unwrap();
    assert!((product - 1.0).abs() < 1e-3, "{product}");
}

/// What a kernel of `device` computed, as F32.
fn host_f32s(storage: &Storage, device: Device) -> Arc<Vec<f32>> {
    let backend = crate::backend::dispatch::backend(device);
    let dense = Layout::contiguous([storage.len()]).unwrap();
    let wide = backend
        .cast(View::new(storage, &dense), DType::F32)
        .unwrap();
    let CpuStorage::F32(host) = backend.transfer_out(View::new(&wide, &dense)).unwrap() else {
        unreachable!()
    };
    host
}

/// Small integers, whose sums are exact in every dtype and any order.
fn small_integers(dtype: DType, dims: &[usize], device: &Device) -> Tensor {
    let values: Vec<i64> = (0..dims.iter().product::<usize>())
        .map(|i| (i * 7 % 13) as i64 - 6)
        .collect();
    let x = Tensor::from_vec(values, dims.to_vec(), device).unwrap();
    x.to_dtype(dtype).unwrap()
}

/// Repeated indices on every axis, through a permuted base, with an index grid that
/// is smaller than the source. F16 sums pass through values that F16 cannot hold.
#[test]
fn accumulating_scatters_match_cpu_under_contention() {
    let Some(_lane) = hardware_lane() else { return };
    let run = |device: Device, dtype: DType, axis: usize| {
        let backend = crate::backend::dispatch::backend(device);
        let dims = [9usize, 6, 5];
        let x = small_integers(dtype, &[5, 6, 9], &device);
        let x = x.transpose(0, 2).unwrap();
        let mut slab = dims;
        slab[axis] = 970;
        let ids: Vec<i64> = (0..970).map(|i| (i * i % dims[axis]) as i64).collect();
        let ids = Tensor::from_vec(ids, [970], &device).unwrap();
        // The first half goes up to a large sum, the second half back down.
        let up = small_integers(dtype, &slab, &device)
            .add_scalar(2000.0)
            .unwrap();
        let half = up.narrow(axis as isize, 0, 485).unwrap();
        let down = half.neg().unwrap();
        let src = Tensor::cat(&[&half, &down], axis as isize).unwrap();
        let added = backend.index_add(x.view(), axis, ids.view(), src.view());

        let mut grid = slab;
        for (other, size) in grid.iter_mut().enumerate() {
            *size -= usize::from(other != axis);
        }
        let count: usize = grid.iter().product();
        let ids: Vec<i64> = (0..count).map(|i| (i * 3 % dims[axis]) as i64).collect();
        let ids = Tensor::from_vec(ids, grid.to_vec(), &device).unwrap();
        let scattered = backend.scatter_add(x.view(), axis, ids.view(), src.view());
        [added, scattered].map(|sum| {
            let (sum, dense) = (sum.unwrap(), Layout::contiguous(dims).unwrap());
            assert_eq!(sum.dtype(), dtype);
            let sum = backend.cast(View::new(&sum, &dense), DType::F32).unwrap();
            let CpuStorage::F32(sum) = backend.transfer_out(View::new(&sum, &dense)).unwrap()
            else {
                unreachable!()
            };
            sum
        })
    };
    for dtype in [DType::F16, DType::F32, DType::I64] {
        for axis in 0..3 {
            let (cpu, cuda) = (run(Device::Cpu, dtype, axis), run(CUDA, dtype, axis));
            assert_eq!(cpu, cuda, "{dtype} axis {axis}");
        }
    }
}

/// `gather` lets the index be smaller than `x` on the other axes. A dense index
/// grid then steps through `x`'s rows differently than through its own.
#[test]
fn dense_gather_with_a_smaller_index_grid_matches_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    let run = |device: &Device, dtype: DType, dims: &[usize], grid: &[usize]| {
        let x = small_integers(dtype, dims, device).traced().unwrap();
        let classes = dims[dims.len() - 1];
        let ids: Vec<i64> = (0..grid.iter().product::<usize>())
            .map(|i| (i * 5 % classes) as i64)
            .collect();
        let ids = Tensor::from_vec(ids, grid.to_vec(), device).unwrap();
        let picked = x.gather(-1, &ids).unwrap();
        let weights = small_integers(dtype, grid, device);
        let loss = picked.mul(&weights).unwrap().sum_all().unwrap();
        let gradient = loss.backward().unwrap().wrt_input(&x).unwrap();
        [picked, gradient].map(|x| x.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap())
    };
    let cases: [(&[usize], &[usize]); 6] = [
        (&[2, 2, 2], &[2, 1, 1]),
        (&[3, 4, 5], &[2, 3, 7]),
        (&[3, 4, 5], &[2, 4, 2]),
        (&[2, 3, 2, 4], &[2, 3, 1, 4]),
        (&[2, 2], &[1, 1]),
        (&[6], &[9]),
    ];
    for dtype in [DType::F32, DType::F16] {
        for (dims, grid) in cases {
            assert_eq!(
                run(&Device::Cpu, dtype, dims, grid),
                run(&CUDA, dtype, dims, grid),
                "{dtype} x {dims:?} index {grid:?}"
            );
        }
    }
}

/// Splitting a loop over launches changes no bit of what it computes. The factors
/// make every regrouping of a product round differently.
#[test]
fn long_loops_are_split_without_changing_them() {
    const N: usize = 60_000;
    let Some(_lane) = hardware_lane() else { return };
    let cuda = CudaBackend { ordinal: 0 };
    let mut rng = Rng::seed(11);
    let mut random = |dims: [usize; 2], dtype: DType, low: f64, high: f64| {
        if dtype == DType::I64 {
            let odd = (0..(dims[0] * dims[1]) as i64)
                .map(|i| (2 * i + 1).wrapping_mul(0x1234_5678_9abc_def1));
            return Tensor::from_vec(odd.collect::<Vec<i64>>(), dims, &CUDA).unwrap();
        }
        let values: Vec<f32> = (0..dims[0] * dims[1])
            .map(|_| rng.uniform(low, high) as f32)
            .collect();
        let x = Tensor::from_vec(values, dims, &CUDA).unwrap();
        x.to_dtype(dtype).unwrap()
    };
    let bits = |result: Result<Storage>| -> Vec<i64> {
        let result = result.unwrap();
        let dense = Layout::contiguous([result.len()]).unwrap();
        match cuda.transfer_out(View::new(&result, &dense)).unwrap() {
            CpuStorage::F32(v) => v.iter().map(|v| i64::from(v.to_bits())).collect(),
            CpuStorage::F16(v) => v.iter().map(|v| i64::from(v.to_bits())).collect(),
            CpuStorage::I64(v) => v.to_vec(),
            _ => unreachable!(),
        }
    };
    for dtype in [DType::F32, DType::F16, DType::I64] {
        for (dims, axis) in [([2, N], 1), ([N, 2], 0)] {
            let x = random(dims, dtype, 0.99, 1.0101);
            for op in [ReduceOp::Prod, ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max] {
                if !runs_in_order(op, dtype) {
                    continue;
                }
                let whole = bits(cuda.reduce(op, x.view(), axis));
                for segment in [N, N - 1, 20_011] {
                    let split = bits(cuda.long_reduce(op, x.view(), axis, segment));
                    assert_eq!(split, whole, "{op:?} {dtype} {dims:?} by {segment}");
                }
            }
            // Ties, so that the first of them has to win across launches.
            let mut ties = random(dims, dtype, -9.0, 9.0);
            if dtype != DType::I64 {
                ties = ties.round().unwrap();
            }
            for op in [ArgReduceOp::ArgMax, ArgReduceOp::ArgMin] {
                let by = |segment| bits(cuda.arg_reduce_by(op, ties.view(), axis, segment));
                for segment in [N - 1, 20_011, 500] {
                    assert_eq!(by(segment), by(N), "{op:?} {dtype} {dims:?} by {segment}");
                }
            }
        }
        for (rows, columns) in [(1, 1), (3, 40), (17, 17)] {
            let lhs = random([rows, 6405], dtype, -1.0, 1.0);
            let rhs = random([6405, columns], dtype, -1.0, 1.0);
            let whole = bits(cuda.matmul(lhs.view(), rhs.view()));
            for (segment, gemm) in [(16, true), (1600, true), (3200, true), (3200, false)] {
                let gemm = Some(gemm);
                let split = bits(cuda.long_matmul(lhs.view(), rhs.view(), segment, gemm));
                assert_eq!(split, whole, "{dtype} {rows}x{columns} by {segment}");
            }
        }
        let shaped = |x: Tensor, dims: [usize; 4]| x.reshape(dims).unwrap();
        let x = shaped(random([6, 256], dtype, -1.0, 1.0), [2, 3, 16, 16]);
        let w = shaped(random([12, 9], dtype, -1.0, 1.0), [4, 3, 3, 3]);
        let grad = shaped(random([8, 256], dtype, -1.0, 1.0), [2, 4, 16, 16]);
        let params = Conv2dParams {
            kernel: (3, 3),
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
        };
        let inputs = [grad.view(), x.view(), w.view()];
        let by = |segment| bits(cuda.conv_weight_grad(&inputs, &params, segment, None));
        for segment in [1, 5, 16, 31] {
            assert_eq!(by(segment), by(32), "weight gradient {dtype} by {segment}");
        }
    }
    // The public path, one element past the real segment.
    let line = Tensor::ones([1, LINE_SEGMENT + 1], DType::F32, &CUDA).unwrap();
    assert_eq!(line.prod(1).unwrap().to_vec::<f32>().unwrap(), [1.0]);
    assert_eq!(line.argmax(1).unwrap().to_vec::<i64>().unwrap(), [0]);
    let product = line.matmul(&line.transpose(0, 1).unwrap()).unwrap();
    let ones = LINE_SEGMENT as f32 + 1.0;
    assert_eq!(product.to_vec::<f32>().unwrap(), [ones]);
    let whole = line.to_dtype(DType::I64).unwrap().sum(1).unwrap();
    assert_eq!(whole.to_vec::<i64>().unwrap(), [LINE_SEGMENT as i64 + 1]);
}

/// Every index is checked by its own thread, yet the report has to name the
/// first bad one in logical order, read through the view it was given.
#[test]
fn a_bounds_report_names_the_first_bad_index_of_a_strided_view() {
    let Some(_lane) = hardware_lane() else { return };
    let _ = SPOILED.synchronize();
    let mut ids = vec![1i64; 1 + 3 * 5000];
    // Transposed below: logical position is `column * 3 + row`.
    ids[1 + 4000] = 77; // row 0, column 4000
    ids[1 + 2 * 5000 + 3999] = -9; // row 2, column 3999: the first in logical order
    ids[1 + 5000 + 4999] = 88;
    let ids = Tensor::from_vec(ids, [1 + 3 * 5000], &SPOILED).unwrap();
    let ids = ids.narrow(0, 1, 3 * 5000).unwrap();
    let ids = ids.reshape([3, 5000]).unwrap().transpose(0, 1).unwrap();
    let base = Tensor::zeros([5000, 4], DType::F32, &SPOILED).unwrap();
    assert!(matches!(
        base.gather(1, &ids).unwrap().realize(),
        Err(Error::IndexOutOfBounds {
            op: "gather",
            index: -9,
            axis: 1,
            size: 4,
        })
    ));
}

/// More checks than a block of statuses has room for, read in blocks: each result
/// still reports its own, and an empty index is no check that could fail.
#[test]
fn checks_that_share_a_readback_stay_apart() {
    let Some(_lane) = hardware_lane() else { return };
    let _ = SPOILED.synchronize();
    let x = Tensor::zeros([4], DType::F32, &SPOILED).unwrap();
    let pick = |ids: &[i64]| Tensor::from_vec(ids.to_vec(), [ids.len()], &SPOILED).unwrap();
    let (good, bad, none) = (pick(&[0]), pick(&[1, 5]), pick(&[]));
    let kind = |i: usize| match i % 37 {
        36 => &bad,
        35 => &none,
        _ => &good,
    };
    let picked: Vec<Tensor> = (0..3 * MAX_PENDING_VALIDATIONS + 100)
        .map(|i| x.index_select(0, kind(i)))
        .collect::<Result<_>>()
        .unwrap();
    // From here on every tensor speaks for itself.
    assert!(SPOILED.synchronize().is_err());
    for (i, picked) in picked.iter().enumerate() {
        let failed = matches!(
            picked.to_vec::<f32>(),
            Err(Error::IndexOutOfBounds { index: 5, .. })
        );
        assert_eq!(failed, i % 37 == 36, "{i}");
    }
}

#[test]
fn a_failed_allocation_is_an_error_and_leaves_the_device_usable() {
    let Some(_lane) = hardware_lane() else { return };
    let huge = Tensor::zeros([1 << 44], DType::F32, &CUDA);
    assert!(matches!(huge, Err(Error::Backend { .. })), "{huge:?}");
    let after = Tensor::ones([2], DType::F32, &CUDA).unwrap();
    assert_eq!(after.to_vec::<f32>().unwrap(), [1.0, 1.0]);
}

/// A documented divergence from the other accelerators, here so that a change is
/// noticed: subnormals are ordinary numbers, as on the CPU, but for one thing. The
/// atomic additions behind the gradients of indexing take them for zero.
#[test]
fn subnormals_count_as_numbers_but_not_when_gradients_are_scattered() {
    let Some(_lane) = hardware_lane() else { return };
    let zero = conformance::treats_subnormals_as_zero(CUDA).unwrap();
    assert_eq!(zero, [false, false, false]);
    let run = |device: &Device| {
        let tiny = vec![1e-40f32, 2e-39, 1e-3, -1e-40];
        let tiny = Tensor::from_vec(tiny, [4], device).unwrap();
        let sum = tiny.add(&tiny).unwrap().to_vec::<f32>().unwrap();
        let x = Tensor::zeros([4], DType::F32, device).unwrap();
        let x = x.traced().unwrap();
        let ids = Tensor::from_vec(vec![0i64, 1, 2, 3], [4], device).unwrap();
        let picked = x.index_select(0, &ids).unwrap();
        let loss = picked.mul(&tiny).unwrap().sum_all().unwrap();
        let gradient = loss.backward().unwrap().wrt_input(&x).unwrap();
        (sum, gradient.to_vec::<f32>().unwrap())
    };
    let (cpu, cuda) = (run(&Device::Cpu), run(&CUDA));
    assert_eq!(cuda.0, cpu.0);
    assert_eq!(cpu.1, [1e-40, 2e-39, 1e-3, -1e-40]);
    assert_eq!(cuda.1, [0.0, 0.0, 1e-3, 0.0]);
}

/// More axes than the elementwise kernels take, none of which can be merged with the
/// next, and one operand that is broadcast along every other axis.
#[test]
fn operands_of_many_axes_match_the_cpu() {
    const RANK: usize = MAX_AXES + 2;
    let Some(_lane) = hardware_lane() else { return };
    let run = |device: &Device| {
        let x = small_integers(DType::F32, &[2; RANK], device);
        let backwards: Vec<isize> = (0..RANK as isize).rev().collect();
        let x = x.permute(&backwards).unwrap();
        let thin: Vec<usize> = (0..RANK).map(|axis| 1 + axis % 2).collect();
        let y = small_integers(DType::F32, &thin, device);
        let y = y.broadcast_to([2; RANK]).unwrap();
        let sum = x.add(&y).unwrap();
        let picked = x.gt(&y).unwrap().where_cond(&x, &y).unwrap();
        [x.contiguous().unwrap(), sum, picked].map(|x| x.to_vec::<f32>().unwrap())
    };
    assert_eq!(run(&Device::Cpu), run(&CUDA));
}

/// A buffer goes to its next owner while work that reads it is still under way, and
/// no more are kept than may be.
#[test]
fn idle_buffers_are_reused_in_order_and_bounded() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Cuda(PRIVATE_ORDINAL + 2);
    let context = context(PRIVATE_ORDINAL + 2).unwrap();
    let held = || {
        let idle = lock_cache(&context.idle);
        let held: usize = idle.by_size.values().flatten().map(|b| b.len()).sum();
        assert_eq!(held, idle.bytes);
        assert!(held <= idle.limit, "{held} bytes");
        held
    };
    lock_cache(&context.idle).limit = 3 << 20;
    // Every sum is computed in the buffer of the one before the last.
    let n = 1 << 18;
    let mut sum = Tensor::zeros([n], DType::F32, &device).unwrap();
    let one = Tensor::ones([n], DType::F32, &device).unwrap();
    for _ in 0..50 {
        sum = sum.add(&one).unwrap();
        held();
    }
    assert!(sum.to_vec::<f32>().unwrap().iter().all(|&v| v == 50.0));
    let before = held();
    assert_eq!(before, 4 * n);
    let again = Tensor::ones([n], DType::F32, &device).unwrap();
    assert_eq!(held(), 0);
    drop((again, sum, one));
    for size in 1..40 {
        drop(Tensor::ones([size << 14], DType::F32, &device).unwrap());
        held();
    }
    drop(Tensor::ones([1 << 20], DType::F32, &device).unwrap());
    assert_eq!(held(), 0, "larger than all that may be kept");
}

/// Enough products of few rows for blocks of half the height, on both sides of every
/// edge of a block, and as many convolutions.
#[test]
fn short_blocks_match_the_cpu() {
    let Some(_lane) = hardware_lane() else { return };
    const MANY: usize = 40;
    let run = |device: &Device, dtype: DType, [m, k, n]: [usize; 3], turned: bool| {
        assert_eq!(gemm_block(m as u64, n as u64, MANY as u64).1 == 4, m <= 32);
        let lhs = small_integers(dtype, &[MANY, k, m], device).transpose(1, 2);
        let mut rhs = small_integers(dtype, &[k, n], device);
        if turned {
            let turned = small_integers(dtype, &[n, k], device).transpose(0, 1);
            rhs = turned.unwrap();
        }
        let lhs = lhs.unwrap();
        let product = match device {
            Device::Cuda(_) => {
                CudaBackend { ordinal: 0 }.matmul_with(lhs.view(), rhs.view(), Some(true))
            }
            _ => crate::backend::dispatch::backend(*device).matmul(lhs.view(), rhs.view()),
        };
        host_f32s(&product.unwrap(), *device)
    };
    for dtype in [DType::F32, DType::F16] {
        for m in [1, 8, 31, 32, 33] {
            for [k, n] in [[15, 63], [16, 64], [17, 65], [33, 128], [48, 129]] {
                for turned in [false, true] {
                    let size = [m, k, n];
                    assert_eq!(
                        run(&Device::Cpu, dtype, size, turned),
                        run(&CUDA, dtype, size, turned),
                        "{dtype} {size:?} turned {turned}"
                    );
                }
            }
        }
    }
    for filters in [16, 32, 33] {
        let run = |device: &Device| {
            let x = small_integers(DType::F32, &[MANY, 3, 11, 13], device);
            let w = small_integers(DType::F32, &[filters, 3, 3, 3], device);
            let (x, w) = (x.traced().unwrap(), w.traced().unwrap());
            let y = x.conv2d(&w, (1, 1), (1, 1), (1, 1)).unwrap();
            let grads = y.sum_all().unwrap().backward().unwrap();
            [
                y,
                grads.wrt_input(&x).unwrap(),
                grads.wrt_input(&w).unwrap(),
            ]
            .map(|x| x.to_vec::<f32>().unwrap())
        };
        assert_eq!(run(&Device::Cpu), run(&CUDA), "{filters} filters");
    }
}

/// A stable sort has exactly one answer, so lengths around every merge width, heavy
/// ties, NaN, signed zeros and subnormals all have to agree with the CPU exactly.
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
                    3 if dtype == DType::F32 => 1e-40,
                    v => (v % 9) as f32 - 4.0,
                })
                .collect();
            let run = |device: &Device, dims: [usize; 3], axis: usize, turned: bool, down| {
                let x = Tensor::from_vec(values.clone(), dims, device).unwrap();
                let mut x = x.to_dtype(dtype).unwrap();
                if turned {
                    x = x.transpose(0, 2).unwrap();
                }
                x.sort(axis as isize, down)
                    .unwrap()
                    .1
                    .to_vec::<i64>()
                    .unwrap()
            };
            for down in [false, true] {
                for (dims, axis, turned) in [
                    ([2, 3, len], 2, false),
                    ([2, len, 3], 1, false),
                    ([2, 3, len], 0, true),
                ] {
                    assert_eq!(
                        run(&Device::Cpu, dims, axis, turned, down),
                        run(&CUDA, dims, axis, turned, down),
                        "{dtype} {dims:?} axis {axis} turned {turned} descending {down}"
                    );
                }
            }
        }
    }
}

/// Pooling over a whole image, and with a stride of one, where every element is under
/// many windows: a few launches do, and no element takes the square of the window.
#[test]
fn large_windows_take_few_launches() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Cuda(PRIVATE_ORDINAL + 3);
    let context = context(PRIVATE_ORDINAL + 3).unwrap();
    let ops = [
        ConvOp::MaxPool2d,
        ConvOp::AvgPool2d,
        ConvOp::MaxPool2dBackward,
        ConvOp::AvgPool2dBackward,
    ];
    for (side, window) in [(28, 28), (56, 56), (40, 32), (64, 7)] {
        let left = side - window + 1;
        let params = Conv2dParams {
            kernel: (window, window),
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
        };
        for op in ops {
            let run = |device: &Device| {
                let x = small_integers(DType::F32, &[2, 4, side, side], device);
                let grad = small_integers(DType::F32, &[2, 4, left, left], device);
                let backend = crate::backend::dispatch::backend(*device);
                let backward = matches!(op, ConvOp::MaxPool2dBackward | ConvOp::AvgPool2dBackward);
                let inputs = [grad.view(), x.view()];
                let inputs = if backward { &inputs[..] } else { &inputs[1..] };
                backend.conv(op, inputs, &params).unwrap()
            };
            let before = context.launches.load(Ordering::Relaxed);
            let cuda = run(&device);
            // The operands are cast as well.
            let launches = context.launches.load(Ordering::Relaxed) - before;
            assert!(
                launches <= 4,
                "{op:?} of {window} on {side}: {launches} launches"
            );
            let (cpu, cuda) = (
                host_f32s(&run(&Device::Cpu), Device::Cpu),
                host_f32s(&cuda, device),
            );
            for (want, got) in cpu.iter().zip(cuda.iter()) {
                assert!(
                    (want - got).abs() <= 1e-4 * want.abs().max(1.0),
                    "{op:?} {window}: {want} {got}"
                );
            }
        }
    }
}

/// However large the window or small the products, a launch is held to what its GPU
/// blocks compute, not only to what the result has.
#[test]
fn launches_are_bounded_by_what_they_compute() {
    let steps = |len, rows, columns| Steps::new(len, rows, columns, LOOP_WORK, WINDOW_SEGMENT);
    for (len, rows, columns) in [
        (1 << 20, 7, 7),
        (9216, 32, 32),
        (1 << 24, 1, 1),
        (4, 3000, 3000),
    ] {
        let plan = steps(len, rows, columns);
        assert!(plan.segment * columns <= WINDOW_SEGMENT.max(columns));
        assert!(plan.part * plan.segment * columns <= LOOP_WORK);
        let mut seen = 0;
        plan.launches(|count, _, [first, last], _| {
            seen += count as usize * (last - first) as usize;
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, len * rows);
    }
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Cuda(PRIVATE_ORDINAL + 4);
    let context = context(PRIVATE_ORDINAL + 4).unwrap();
    let cuda = CudaBackend {
        ordinal: PRIVATE_ORDINAL + 4,
    };
    // 4096 products with one output each still take 4096 blocks of 2048.
    let lhs = Tensor::ones([4096, 1, 2048], DType::F32, &device).unwrap();
    let rhs = Tensor::ones([4096, 2048, 1], DType::F32, &device).unwrap();
    let before = context.launches.load(Ordering::Relaxed);
    let sums = cuda
        .matmul_with(lhs.view(), rhs.view(), Some(true))
        .unwrap();
    assert!(context.launches.load(Ordering::Relaxed) - before >= 2);
    assert!(host_f32s(&sums, device).iter().all(|&sum| sum == 2048.0));
}

/// Each of the ways to allocate gives up what is kept for later before it fails.
#[test]
fn a_failed_allocation_is_tried_again_without_what_was_kept() {
    let Some(_lane) = hardware_lane() else { return };
    let device = Device::Cuda(PRIVATE_ORDINAL + 5);
    let context = context(PRIVATE_ORDINAL + 5).unwrap();
    let kept = || lock_cache(&context.idle).bytes;
    let tensor = |len: usize| allocate_raw(&context, DType::F32, len).map(drop);
    let shape = |len: u64| upload_u64(&context, [len, 1]).map(drop);
    let status = |_| {
        // As if the block in use were full.
        *lock_cache(&context.statuses) = None;
        let next = context.next_status().map(drop);
        next.map_err(|error| backend_error("status", error))
    };
    type Allocate<'a> = &'a dyn Fn(u64) -> Result<()>;
    let ways: [(&str, Allocate<'_>); 3] = [
        ("cuda_allocate", &|size| tensor(size as usize)),
        ("cuda_metadata", &shape),
        ("status", &status),
    ];
    for (name, allocate) in ways {
        tensor(1 << 16).unwrap();
        assert_eq!(kept(), 1 << 18, "{name}");
        context.allocation_fault.arm(0, 1);
        allocate(10_001).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(
            !context.allocation_fault.disarm(),
            "{name} went another way"
        );
        assert!(kept() < 1 << 18, "{name} kept what it could have used");
        // What was given up does not help if there is still no memory.
        context.allocation_fault.arm(0, 2);
        let error = allocate(20_002).unwrap_err();
        assert!(!context.allocation_fault.disarm(), "{name}");
        assert!(
            matches!(error, Error::Backend { op, .. } if op == name),
            "{name}: {error}"
        );
        lock_cache(&context.idle).clear();
    }
    let after = Tensor::ones([2, 3], DType::F32, &device).unwrap();
    assert_eq!(after.sum_all().unwrap().item().unwrap(), 6.0);
}
