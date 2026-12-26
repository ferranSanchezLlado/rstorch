#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[path = "common/cuda.rs"]
mod cuda;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[path = "common/metal.rs"]
mod gpu;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rstorch::nn::{self, Forward, Linear, Mode, ModuleExt};
use rstorch::optim::{AdamW, Sgd};
use rstorch::persist::{Envelope, Limits};
use rstorch::testing::check_grad;
use rstorch::{BackwardOptions, DType, Device, Result, Rng, Tensor};

static NEXT_PATH: AtomicU64 = AtomicU64::new(0);

fn reduced(values: &[f32], dims: impl Into<rstorch::Shape>, dtype: DType) -> Result<Tensor> {
    match dtype {
        DType::F16 => Tensor::from_vec(
            values.iter().copied().map(half::f16::from_f32).collect(),
            dims,
            &Device::Cpu,
        ),
        DType::BF16 => Tensor::from_vec(
            values.iter().copied().map(half::bf16::from_f32).collect(),
            dims,
            &Device::Cpu,
        ),
        _ => unreachable!("reduced test helper requires F16 or BF16"),
    }
}

fn checkpoint_path(dtype: DType) -> PathBuf {
    let id = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rstorch-t60-{}-{}-{id}.safetensors",
        std::process::id(),
        dtype
    ))
}

fn assert_same_model(lhs: &impl nn::Module, rhs: &impl nn::Module) {
    let lhs = lhs.state_dict().unwrap();
    let rhs = rhs.state_dict().unwrap();
    assert_eq!(
        lhs.keys().collect::<Vec<_>>(),
        rhs.keys().collect::<Vec<_>>()
    );
    for (path, left) in lhs {
        let right = &rhs[&path];
        assert_eq!(left.dtype(), right.dtype(), "{path}");
        match left.dtype() {
            DType::F16 => assert_eq!(
                left.to_vec::<half::f16>().unwrap(),
                right.to_vec::<half::f16>().unwrap(),
                "{path}"
            ),
            DType::BF16 => assert_eq!(
                left.to_vec::<half::bf16>().unwrap(),
                right.to_vec::<half::bf16>().unwrap(),
                "{path}"
            ),
            other => panic!("reduced model has unexpected dtype {other}"),
        }
    }
}

fn assert_wide_state_and_clocks(envelope: &Envelope, clock: u64) {
    assert!(!envelope.tensors().is_empty());
    assert!(
        envelope
            .tensors()
            .values()
            .all(|tensor| tensor.dtype() == DType::F32)
    );
    let clocks: Vec<_> = envelope
        .section("optimizer")
        .unwrap()
        .lines()
        .filter(|line| line.starts_with("clock."))
        .collect();
    assert!(!clocks.is_empty());
    assert!(
        clocks
            .iter()
            .all(|line| line.ends_with(&format!("={clock}"))),
        "{clocks:?}"
    );
}

#[test]
fn reduced_losses_and_autograd_match_finite_differences() {
    for dtype in [DType::F16, DType::BF16] {
        let x = reduced(&[0.5, -1.0, 1.5, 0.25], [2, 2], dtype).unwrap();
        let target = reduced(&[0.25, -0.5, 1.0, -0.25], [2, 2], dtype).unwrap();
        check_grad(
            |inputs| inputs[0].mse_loss(&inputs[1]),
            &[x, target],
            if dtype == DType::F16 { 0.05 } else { 0.25 },
            if dtype == DType::F16 { 0.03 } else { 0.12 },
        )
        .unwrap();

        let weights = reduced(&[0.5, -1.0, 0.25, 0.75], [2, 2], dtype).unwrap();
        check_grad(
            |inputs| inputs[0].softmax(-1)?.mul(&inputs[1])?.sum_all(),
            &[
                reduced(&[1.0, -0.5, 0.25, 2.0], [2, 2], dtype).unwrap(),
                weights,
            ],
            if dtype == DType::F16 { 0.05 } else { 0.25 },
            if dtype == DType::F16 { 0.04 } else { 0.15 },
        )
        .unwrap();

        let logits = reduced(&[0.5, -0.25, 1.0, -1.0, 0.75, 0.25], [2, 3], dtype).unwrap();
        let labels = Tensor::from_vec(vec![2i64, 1], [2], &Device::Cpu).unwrap();
        check_grad(
            |inputs| inputs[0].cross_entropy(&inputs[1]),
            &[logits, labels],
            if dtype == DType::F16 { 0.05 } else { 0.25 },
            if dtype == DType::F16 { 0.04 } else { 0.15 },
        )
        .unwrap();
    }
}

#[test]
fn reduced_loss_means_keep_large_reductions_wide() {
    for dtype in [DType::F16, DType::BF16] {
        let rows = 100_000;
        let prediction = Tensor::ones([rows], dtype, &Device::Cpu).unwrap();
        let target = Tensor::zeros([rows], dtype, &Device::Cpu).unwrap();
        assert_eq!(prediction.mse_loss(&target).unwrap().item().unwrap(), 1.0);

        let logits = Tensor::zeros([rows, 2], dtype, &Device::Cpu).unwrap();
        let labels = Tensor::zeros([rows], DType::I64, &Device::Cpu).unwrap();
        let one_row = Tensor::zeros([1, 2], dtype, &Device::Cpu)
            .unwrap()
            .cross_entropy(&Tensor::zeros([1], DType::I64, &Device::Cpu).unwrap())
            .unwrap()
            .item()
            .unwrap();
        let large = logits.cross_entropy(&labels).unwrap().item().unwrap();
        assert!(large.is_finite());
        assert!(
            (large - one_row).abs() < 0.002,
            "{dtype}: {large} vs {one_row}"
        );
    }
}

#[test]
fn reduced_float_casts_are_differentiable_in_both_directions() {
    for dtype in [DType::F16, DType::BF16] {
        let f32_input = Tensor::from_vec(vec![0.5f32, -1.5, 2.0], [3], &Device::Cpu)
            .unwrap()
            .traced()
            .unwrap();
        let f32_grad = f32_input
            .to_dtype(dtype)
            .unwrap()
            .mul_scalar(2.0)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap()
            .wrt_input(&f32_input)
            .unwrap();
        assert_eq!(f32_grad.dtype(), DType::F32);
        assert_eq!(f32_grad.to_vec::<f32>().unwrap(), vec![2.0; 3]);

        let reduced_input = reduced(&[0.5, -1.5, 2.0], [3], dtype)
            .unwrap()
            .traced()
            .unwrap();
        let reduced_grad = reduced_input
            .to_dtype(DType::F32)
            .unwrap()
            .mul_scalar(3.0)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap()
            .wrt_input(&reduced_input)
            .unwrap();
        assert_eq!(reduced_grad.dtype(), dtype);
        assert!(
            reduced_grad
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|&value| value == 3.0)
        );
    }
}

#[test]
fn reduced_mse_backward_scales_once_in_f32_and_preserves_target_sign() {
    let n = 1000;
    for dtype in [DType::F16, DType::BF16] {
        let prediction = Tensor::full([n], 0.1, dtype, &Device::Cpu)
            .unwrap()
            .traced()
            .unwrap();
        let target = Tensor::zeros([n], dtype, &Device::Cpu)
            .unwrap()
            .traced()
            .unwrap();
        let grads = prediction
            .mse_loss(&target)
            .unwrap()
            .mul_scalar(0.1)
            .unwrap()
            .backward()
            .unwrap();
        let prediction_grad = grads.wrt_input(&prediction).unwrap();
        let target_grad = grads.wrt_input(&target).unwrap();
        match dtype {
            DType::F16 => {
                let input = half::f16::from_f32(0.1).to_f32();
                let upstream = half::f16::from_f32(0.1).to_f32();
                let expected = half::f16::from_f32(input * (2.0 / n as f32) * upstream);
                assert!(
                    prediction_grad
                        .to_vec::<half::f16>()
                        .unwrap()
                        .iter()
                        .all(|&value| value == expected)
                );
                assert!(
                    target_grad
                        .to_vec::<half::f16>()
                        .unwrap()
                        .iter()
                        .all(|&value| value == -expected)
                );
            }
            DType::BF16 => {
                let input = half::bf16::from_f32(0.1).to_f32();
                let upstream = half::bf16::from_f32(0.1).to_f32();
                let expected = half::bf16::from_f32(input * (2.0 / n as f32) * upstream);
                assert!(
                    prediction_grad
                        .to_vec::<half::bf16>()
                        .unwrap()
                        .iter()
                        .all(|&value| value == expected)
                );
                assert!(
                    target_grad
                        .to_vec::<half::bf16>()
                        .unwrap()
                        .iter()
                        .all(|&value| value == -expected)
                );
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn reduced_optimizer_disk_resume_matches_uninterrupted_trajectory() {
    for dtype in [DType::F16, DType::BF16] {
        let mut rng = Rng::seed(600);
        let mut initial = Linear::new(1, 1, &Device::Cpu, &mut rng).unwrap();
        initial.to_dtype(dtype).unwrap();
        let initial_state = initial.state_dict().unwrap();
        let x = reduced(&[-1.0, -0.5, 0.5, 1.0], [4, 1], dtype).unwrap();
        let target = reduced(&[-2.0, -1.0, 1.0, 2.0], [4, 1], dtype).unwrap();

        let make_model = |rng: &mut Rng| {
            let mut model = Linear::new(1, 1, &Device::Cpu, rng).unwrap();
            model.to_dtype(dtype).unwrap();
            model.load_state_dict(&initial_state).unwrap();
            model
        };

        let mut reference = make_model(&mut rng);
        let mut reference_opt = AdamW::new(0.05, 0.01);
        for _ in 0..8 {
            let loss = reference
                .forward(&x, Mode::TRAIN)
                .unwrap()
                .mse_loss(&target)
                .unwrap();
            reference_opt
                .step(&mut reference, loss.backward().unwrap())
                .unwrap();
        }

        let mut staged = make_model(&mut rng);
        let mut staged_opt = AdamW::new(0.05, 0.01);
        for _ in 0..4 {
            let loss = staged
                .forward(&x, Mode::TRAIN)
                .unwrap()
                .mse_loss(&target)
                .unwrap();
            staged_opt
                .step(&mut staged, loss.backward().unwrap())
                .unwrap();
        }
        let staged_model_state = staged.state_dict().unwrap();
        let mut envelope = Envelope::new();
        staged_opt.save_state(&staged, &mut envelope).unwrap();
        assert_wide_state_and_clocks(&envelope, 4);
        let path = checkpoint_path(dtype);
        envelope.save(&path, &Limits::default()).unwrap();
        let loaded = Envelope::load(&path, &Limits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_wide_state_and_clocks(&loaded, 4);

        let mut resumed_model = make_model(&mut rng);
        resumed_model.load_state_dict(&staged_model_state).unwrap();
        let mut resumed_opt = AdamW::new(999.0, 0.01);
        resumed_opt.load_state(&resumed_model, &loaded).unwrap();
        assert_eq!(resumed_opt.steps(), 4);
        for _ in 0..4 {
            let loss = resumed_model
                .forward(&x, Mode::TRAIN)
                .unwrap()
                .mse_loss(&target)
                .unwrap();
            resumed_opt
                .step(&mut resumed_model, loss.backward().unwrap())
                .unwrap();
        }
        assert_same_model(&reference, &resumed_model);
        let mut reference_state = Envelope::new();
        reference_opt
            .save_state(&reference, &mut reference_state)
            .unwrap();
        let mut resumed_state = Envelope::new();
        resumed_opt
            .save_state(&resumed_model, &mut resumed_state)
            .unwrap();
        assert_wide_state_and_clocks(&resumed_state, 8);
        assert_eq!(reference_state.tensors(), resumed_state.tensors());
        assert_eq!(
            reference_state.section("optimizer"),
            resumed_state.section("optimizer")
        );

        let mut reference = make_model(&mut rng);
        let mut reference_opt = Sgd::new(0.05).momentum(0.9).weight_decay(0.01);
        for _ in 0..8 {
            let loss = reference
                .forward(&x, Mode::TRAIN)
                .unwrap()
                .mse_loss(&target)
                .unwrap();
            reference_opt
                .step(&mut reference, loss.backward().unwrap())
                .unwrap();
        }

        let mut staged = make_model(&mut rng);
        let mut staged_opt = Sgd::new(0.05).momentum(0.9).weight_decay(0.01);
        for _ in 0..4 {
            let loss = staged
                .forward(&x, Mode::TRAIN)
                .unwrap()
                .mse_loss(&target)
                .unwrap();
            staged_opt
                .step(&mut staged, loss.backward().unwrap())
                .unwrap();
        }
        let staged_model_state = staged.state_dict().unwrap();
        let mut envelope = Envelope::new();
        staged_opt.save_state(&staged, &mut envelope).unwrap();
        assert_wide_state_and_clocks(&envelope, 4);
        let path = checkpoint_path(dtype);
        envelope.save(&path, &Limits::default()).unwrap();
        let loaded = Envelope::load(&path, &Limits::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_wide_state_and_clocks(&loaded, 4);

        let mut resumed_model = make_model(&mut rng);
        resumed_model.load_state_dict(&staged_model_state).unwrap();
        let mut resumed_opt = Sgd::new(999.0);
        resumed_opt.load_state(&resumed_model, &loaded).unwrap();
        assert_eq!(resumed_opt.steps(), 4);
        for _ in 0..4 {
            let loss = resumed_model
                .forward(&x, Mode::TRAIN)
                .unwrap()
                .mse_loss(&target)
                .unwrap();
            resumed_opt
                .step(&mut resumed_model, loss.backward().unwrap())
                .unwrap();
        }
        assert_same_model(&reference, &resumed_model);
        let mut reference_state = Envelope::new();
        reference_opt
            .save_state(&reference, &mut reference_state)
            .unwrap();
        let mut resumed_state = Envelope::new();
        resumed_opt
            .save_state(&resumed_model, &mut resumed_state)
            .unwrap();
        assert_wide_state_and_clocks(&resumed_state, 8);
        assert_eq!(reference_state.tensors(), resumed_state.tensors());
        assert_eq!(
            reference_state.section("optimizer"),
            resumed_state.section("optimizer")
        );
    }
}

/// A reduced-precision parameter's accumulated gradient must reach the
/// optimizer at full width.
///
/// The engine accumulates in F32 and the optimizer widens back to F32, so
/// narrowing on the way between them is pure loss. Two ways it shows up:
///
/// * **Range** (F16 only — BF16 shares F32's exponent range). A fan-in whose
///   F32 sum exceeds F16's maximum of 65504 becomes `inf` when narrowed; Adam
///   then computes `m/√v = inf/inf = NaN` and destroys the parameter. With the
///   wide value, Adam's first step is `±lr` whatever the gradient's magnitude.
/// * **Spacing** (both). An exact gradient of 2049 is representable in neither
///   F16 (spacing 2 above 2048) nor BF16 (spacing 16), so a narrowed gradient
///   would reach the optimizer as 2048. The replacement *parameter* is narrowed
///   by design, so this is asserted on the F32 velocity buffer, which a first
///   momentum step stores verbatim.
#[test]
fn reduced_gradients_reach_the_optimizer_without_narrowing() {
    use rstorch::nn::Param;
    use rstorch::optim::Adam;

    #[derive(rstorch::Module)]
    struct One {
        w: Param,
    }

    /// `dL/dw = first + second`, exactly, with everything stored in `dtype`.
    fn unit_model_and_loss(dtype: DType, start: f32, first: f32, second: f32) -> (One, Tensor) {
        let model = One {
            w: Param::new(reduced(&[start], [1], dtype).unwrap()),
        };
        let a = reduced(&[first], [1], dtype).unwrap();
        let b = reduced(&[second], [1], dtype).unwrap();
        let w = model.w.get(Mode::TRAIN);
        let loss = w
            .mul(&a)
            .unwrap()
            .add(&w.mul(&b).unwrap())
            .unwrap()
            .sum_all()
            .unwrap();
        (model, loss)
    }

    fn scalar(tensor: &Tensor) -> f32 {
        tensor
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0]
    }

    // --- range: an accumulated gradient beyond F16's maximum ---
    // 40000 + 40000 = 80000 > 65504, while staying far inside F32 (and inside
    // F32 when squared for Adam's second moment).
    let (mut model, loss) = unit_model_and_loss(DType::F16, 1.0, 40000.0, 40000.0);
    let mut opt = Adam::new(0.1);
    opt.step(&mut model, loss.backward().unwrap()).unwrap();
    let after = scalar(model.w.value());
    assert!(
        after.is_finite(),
        "parameter became {after}: the gradient overflowed F16 on the way to the optimizer"
    );
    assert!(
        (after - 0.9).abs() < 0.05,
        "Adam's first step must be ~lr regardless of gradient magnitude, got {after}"
    );

    // --- spacing: an exact gradient neither dtype can represent ---
    for dtype in [DType::F16, DType::BF16] {
        let (mut model, loss) = unit_model_and_loss(dtype, 0.0, 2048.0, 1.0);
        // lr = 0 so the parameter does not move; only the F32 velocity records
        // the gradient, and a first momentum step stores it verbatim.
        let mut opt = Sgd::new(0.0).momentum(0.5);
        opt.step(&mut model, loss.backward().unwrap()).unwrap();

        let mut envelope = Envelope::new();
        opt.save_state(&model, &mut envelope).unwrap();
        let velocity = envelope
            .tensors()
            .iter()
            .find(|(key, _)| key.ends_with("velocity"))
            .map(|(_, tensor)| tensor.clone())
            .expect("a momentum run stores a velocity");
        assert_eq!(velocity.dtype(), DType::F32);
        let stored = f32::from_le_bytes(velocity.bytes()[..4].try_into().unwrap());
        assert_eq!(
            stored, 2049.0,
            "{dtype}: the velocity holds {stored}, so the gradient was narrowed to \
             {dtype} before the optimizer saw it (exact gradient is 2049)"
        );
    }
}

/// Every statistic here squares its input, and 300² does not fit in `F16`.
/// The results do, so each must match the same computation carried out in F32.
/// `BF16` has the range but only eight bits, which the squares must not lose.
fn reduced_statistics_match_f32(device: &Device, reduced: DType) -> Result<()> {
    let loud = [300.0f32, 300.0, -300.0, 400.0];
    // Squared deviations up to 262.5², but a variance `F16` can hold.
    let spread = [-250.0f32, 100.0, 100.0, 100.0];
    let tolerance = if reduced == DType::F16 { 2e-3 } else { 1e-2 };
    let check_on =
        |input: &[f32], what: &str, f: &dyn Fn(&Tensor) -> Result<Tensor>| -> Result<()> {
            let run = |dtype: DType| -> Result<Vec<f32>> {
                let x = Tensor::from_vec(input.to_vec(), [1, 1, 2, 2], device)?
                    .to_dtype(dtype)?
                    .traced()?;
                let out = f(&x)?;
                assert_eq!(out.dtype(), dtype, "{what}");
                // An uneven readout, so a normalization's gradient is not zero.
                let weights = (0..out.num_elements()).map(|i| 0.25 + i as f32);
                let weights = Tensor::from_vec(weights.collect(), out.dims(), device)?;
                let readout = out.mul(&weights.to_dtype(dtype)?)?.sum_all()?;
                let grad = readout.backward()?.wrt_input(&x)?;
                let mut values = out.to_dtype(DType::F32)?.to_vec::<f32>()?;
                values.extend(grad.to_dtype(DType::F32)?.to_vec::<f32>()?);
                Ok(values)
            };
            for (got, want) in run(reduced)?.into_iter().zip(run(DType::F32)?) {
                assert!(
                    (got - want).abs() <= tolerance * want.abs() + 1e-5,
                    "{what} {reduced} on {device}: {got} vs {want}"
                );
            }
            Ok(())
        };

    let check = |what: &str, f: &dyn Fn(&Tensor) -> Result<Tensor>| check_on(&loud, what, f);

    check_on(&spread, "var_all", &|x| x.var_all())?;
    check_on(&spread, "var", &|x| x.reshape([4])?.var(0))?;
    check_on(&spread, "var_keepdim", &|x| {
        x.reshape([4, 1])?.var_keepdim(0)
    })?;
    check("norm", &|x| x.norm(3, 2.0))?;
    check("norm_all", &|x| x.norm_all(2.0))?;
    check("std", &|x| x.std(3))?;
    check("std_keepdim", &|x| x.std_keepdim(3))?;
    check("std_all", &|x| x.std_all())?;
    check("rms_norm", &|x| {
        let mut layer = nn::RMSNorm::new([2, 2], device)?;
        layer.to_dtype(x.dtype())?;
        layer.forward(x, Mode::TRAIN)
    })?;
    check("layer_norm", &|x| {
        let mut layer = nn::LayerNorm::new([2, 2], device)?;
        layer.to_dtype(x.dtype())?;
        layer.forward(x, Mode::TRAIN)
    })?;
    for mode in [Mode::TRAIN, Mode::EVAL.recorded()] {
        check("batch_norm", &|x| {
            let mut layer = nn::BatchNorm2d::new(1, device)?;
            layer.to_dtype(x.dtype())?;
            // Eval needs realistic statistics to divide by.
            layer.forward(x, Mode::TRAIN)?;
            layer.forward(x, mode)
        })?;
    }

    // The running estimate keeps its dtype and holds the finite moving average.
    let mut layer = nn::BatchNorm2d::new(1, device)?;
    layer.to_dtype(reduced)?;
    let x = Tensor::from_vec(vec![300.0f32, 300.0, -300.0, -300.0], [1, 1, 2, 2], device)?;
    layer.forward(&x.to_dtype(reduced)?, Mode::TRAIN)?;
    let var = layer.running_var();
    assert_eq!(var.dtype(), reduced);
    assert!((var.item()? - 12_000.9).abs() < 64.0, "{var:?}");

    // An eps below F16's smallest subnormal still guards a zero row.
    let mut layer = nn::RMSNorm::with_eps([2], 1e-8, device)?;
    layer.to_dtype(reduced)?;
    let out = layer.forward(&Tensor::zeros([1, 2], reduced, device)?, Mode::EVAL)?;
    let out = out.to_dtype(DType::F32)?.to_vec::<f32>()?;
    assert_eq!(out, vec![0.0, 0.0]);

    // One loud residual in a quiet batch: 80 000 itself is past F16, but
    // 80 000² / 100 000 = 64 000 is not, and neither is the gradient.
    let one_loud = |value: f32| {
        let mut data = vec![0.0f32; 100_000];
        data[0] = value;
        Tensor::from_vec(data, [100_000], device)?.to_dtype(reduced)
    };
    let pred = one_loud(4e4)?.traced()?;
    let loss = pred.mse_loss(&one_loud(-4e4)?)?;
    assert_eq!(loss.dtype(), reduced);
    assert!((loss.item()? / 64_000.0 - 1.0).abs() < f64::from(tolerance));
    let grad = loss.backward()?.wrt_input(&pred)?.to_dtype(DType::F32)?;
    assert!((grad.to_vec::<f32>()?[0] / 1.6 - 1.0).abs() < tolerance);

    // A residual that needs more bits than either operand.
    let target = Tensor::full([1], -(2f64.powi(-11)), reduced, device)?;
    let loss = target.ones_like()?.mse_loss(&target)?.item()?;
    let want = if reduced == DType::F16 {
        1.000_976_562_5
    } else {
        1.0
    };
    assert_eq!(loss, want);
    Ok(())
}

#[test]
fn reduced_statistics_do_not_overflow() {
    for dtype in [DType::F16, DType::BF16] {
        reduced_statistics_match_f32(&Device::Cpu, dtype).unwrap();
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn f16_statistics_do_not_overflow_on_metal() {
    if gpu::available() {
        reduced_statistics_match_f32(&Device::Metal(0), DType::F16).unwrap();
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
fn f16_statistics_do_not_overflow_on_cuda() {
    if cuda::available() {
        reduced_statistics_match_f32(&Device::Cuda(0), DType::F16).unwrap();
    }
}

/// Gradients that `F16` can hold, of rules whose steps leave its range or round
/// the answer away. `BF16` has the range but fewer digits.
fn gradients_survive_their_intermediate_steps(device: &Device, dtype: DType) -> Result<()> {
    type Op = fn(&Tensor) -> Result<Tensor>;
    /// A name, the operation, its input, the cotangent, and the gradient.
    type Case = (&'static str, Op, &'static [f64], f64, &'static [f64]);
    let cases: [Case; 13] = [
        ("recip", |x| x.recip(), &[0.003], 1e-3, &[-111.11]),
        ("pow -1", |x| x.pow(-1.0), &[0.003], 1e-3, &[-111.11]),
        ("pow 3", |x| x.pow(3.0), &[300.0], 1e-3, &[270.0]),
        (
            "prod",
            |x| x.prod(0),
            &[-300.0, -40.0, -12.0],
            1.0,
            &[480.0, 3600.0, 12000.0],
        ),
        ("exp", |x| x.exp(), &[-20.0], 1e4, &[2.0612e-5]),
        ("exp", |x| x.exp(), &[12.0], 1e-3, &[162.75]),
        ("sqrt", |x| x.sqrt(), &[0.25], 5e4, &[5e4]),
        ("tanh", |x| x.tanh(), &[-5.0], 1.0, &[1.8158e-4]),
        ("sigmoid", |x| x.sigmoid(), &[9.0], 1.0, &[1.2338e-4]),
        ("gelu", |x| x.gelu(), &[-4.0], 1e3, &[-0.50366]),
        // Both elements round to 0 and 1.
        (
            "softmax",
            |x| x.softmax(-1)?.narrow(-1, 0, 1),
            &[0.0, -9.0],
            64.0,
            &[7.8965e-3, -7.8965e-3],
        ),
        (
            "softmax, outer axis",
            |x| x.unsqueeze(1)?.softmax(0)?.narrow(0, 0, 1),
            &[0.0, -9.0],
            64.0,
            &[7.8965e-3, -7.8965e-3],
        ),
        // The terms of the sum leave the range, but not the sum.
        (
            "mul",
            |x| {
                let factors = Tensor::from_vec(vec![3e4f32, -3e4, 1.0], [3], &x.device())?;
                x.mul(&factors.to_dtype(x.dtype())?)
            },
            &[1.0],
            4.0,
            &[4.0],
        ),
    ];
    let tolerance = if dtype == DType::F16 { 5e-3 } else { 3e-2 };
    for (name, op, x, cotangent, want) in cases {
        let x = Tensor::from_vec(x.iter().map(|&x| x as f32).collect(), [x.len()], device)?;
        let x = x.to_dtype(dtype)?.traced()?;
        let y = op(&x)?;
        let options = BackwardOptions::new().with_cotangent(y.detach().full_like(cotangent)?);
        for create_graph in [false, true] {
            if create_graph && name == "prod" && *device != Device::Cpu {
                continue;
            }
            let options = options.clone().with_create_graph(create_graph);
            let gradient = y.backward_with(&options)?.wrt_input(&x)?;
            assert_eq!(gradient.dtype(), dtype, "{name}");
            let got = gradient.to_dtype(DType::F32)?.to_vec::<f32>()?;
            for (&got, want) in got.iter().zip(want) {
                assert!(
                    (f64::from(got) - want).abs() <= tolerance * want.abs(),
                    "{name}, {dtype} on {device}, create_graph {create_graph}: {got} vs {want}"
                );
            }
        }
    }

    // More tied winners than the dtype can count.
    let x = Tensor::ones([70_000], dtype, device)?.traced()?;
    let gradient = x.max(0)?.mul_scalar(100.0)?.backward()?.wrt_input(&x)?;
    let share = f64::from(gradient.to_dtype(DType::F32)?.to_vec::<f32>()?[0]);
    assert!((share * 700.0 - 1.0).abs() <= tolerance, "{dtype}: {share}");

    // A confident prediction is not a perfect one.
    let logits = Tensor::from_vec(vec![9.0f32, 0.0], [1, 2], device)?;
    let logits = logits.to_dtype(dtype)?.traced()?;
    let loss = logits.cross_entropy(&Tensor::zeros([1], DType::I64, device)?)?;
    assert!((loss.item()? / 1.2340e-4 - 1.0).abs() <= tolerance);
    let gradient = loss.backward()?.wrt_input(&logits)?;
    let gradient = gradient.to_dtype(DType::F32)?.to_vec::<f32>()?;
    assert!((f64::from(gradient[0]) / -1.2339e-4 - 1.0).abs() <= tolerance);
    Ok(())
}

#[test]
fn reduced_gradients_survive_their_intermediate_steps() {
    for dtype in [DType::F16, DType::BF16] {
        gradients_survive_their_intermediate_steps(&Device::Cpu, dtype).unwrap();
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn f16_gradients_survive_their_intermediate_steps_on_metal() {
    if gpu::available() {
        gradients_survive_their_intermediate_steps(&Device::Metal(0), DType::F16).unwrap();
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[test]
fn f16_gradients_survive_their_intermediate_steps_on_cuda() {
    if cuda::available() {
        gradients_survive_their_intermediate_steps(&Device::Cuda(0), DType::F16).unwrap();
    }
}

/// The gradient of a broadcast operand sums thousands of terms. The CPU sums
/// them a few rows at a time in `F32`: every run has to count, the last and
/// shorter one included.
#[test]
fn reduced_gradients_of_broadcast_operands_sum_every_term() {
    type Op = fn(&Tensor, &Tensor) -> Result<Tensor>;
    // Between 0.5 and 1.5, so that no sum cancels and one unit in the last
    // place of each element is a fair bound.
    let positive = |dims: &[usize], seed: u64| -> Result<Tensor> {
        let x = Tensor::rand(
            dims.to_vec(),
            DType::F32,
            &Device::Cpu,
            &mut Rng::seed(seed),
        )?;
        x.add_scalar(0.5)
    };
    // Runs of 31 rows of 67, and of 128 matrices of 16: a dozen or so runs,
    // and a last one that is shorter.
    let cases: [(&str, &[usize], &[usize], Op); 6] = [
        ("mul, a row", &[400, 67], &[67], |a, b| a.mul(b)),
        ("mul, a column", &[400, 67], &[400, 1], |a, b| a.mul(b)),
        ("div, a row", &[400, 67], &[67], |a, b| a.div(b)),
        ("div, a column", &[400, 67], &[400, 1], |a, b| a.div(b)),
        (
            "matmul, a matrix on the left",
            &[300, 4, 4],
            &[4, 4],
            |a, b| b.matmul(a),
        ),
        ("matmul, a weight", &[300, 4, 4], &[4, 4], |a, b| {
            a.matmul(b)
        }),
    ];
    for (name, a_dims, b_dims, op) in cases {
        let (a, b) = (positive(a_dims, 1).unwrap(), positive(b_dims, 2).unwrap());
        let gradients = |dtype: DType| -> Result<Vec<Vec<f64>>> {
            let (a, b) = (a.to_dtype(dtype)?.traced()?, b.to_dtype(dtype)?.traced()?);
            let grads = op(&a, &b)?.backward()?;
            [&a, &b]
                .iter()
                .map(|x| grads.wrt_input(x)?.to_dtype(DType::F64)?.to_vec::<f64>())
                .collect()
        };
        for dtype in [DType::F16, DType::BF16] {
            // The inputs are those of the narrow dtype, in both runs.
            let narrow = |x: &Tensor| x.to_dtype(dtype)?.to_dtype(DType::F32);
            let (a, b) = (narrow(&a).unwrap(), narrow(&b).unwrap());
            let wide = {
                let (a, b) = (a.traced().unwrap(), b.traced().unwrap());
                let grads = op(&a, &b).unwrap().backward().unwrap();
                [&a, &b].map(|x| {
                    let gradient = grads.wrt_input(x).unwrap().to_dtype(dtype).unwrap();
                    gradient
                        .to_dtype(DType::F64)
                        .unwrap()
                        .to_vec::<f64>()
                        .unwrap()
                })
            };
            let got = gradients(dtype).unwrap();
            let spacing = |w: f64| {
                let digits = if dtype == DType::F16 { 10 } else { 7 };
                2f64.powi(w.abs().log2().floor() as i32 - digits)
            };
            for (input, (got, want)) in got.iter().zip(&wide).enumerate() {
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (g - w).abs() <= spacing(*w),
                        "{name}, {dtype}, input {input} element {i}: {g} vs {w}"
                    );
                }
            }
        }
    }
}

/// Widening inside a layer must not turn into an implicit promotion.
#[test]
fn normalization_layers_still_reject_mixed_dtypes() {
    use rstorch::Error::DTypeMismatch;
    let x = Tensor::ones([1, 1, 2, 2], DType::F16, &Device::Cpu).unwrap();
    let mut rms = nn::RMSNorm::new([2], &Device::Cpu).unwrap();
    let mut layer = nn::LayerNorm::new([2, 2], &Device::Cpu).unwrap();
    let mut batch = nn::BatchNorm2d::new(1, &Device::Cpu).unwrap();
    for mode in [Mode::TRAIN, Mode::EVAL] {
        assert!(matches!(rms.forward(&x, mode), Err(DTypeMismatch { .. })));
        assert!(matches!(layer.forward(&x, mode), Err(DTypeMismatch { .. })));
        assert!(matches!(batch.forward(&x, mode), Err(DTypeMismatch { .. })));
    }
}
