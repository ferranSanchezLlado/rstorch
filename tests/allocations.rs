//! Allocation behaviour, measured with the counting allocator.
//!
//! The counters are process-wide, so this binary owns the allocator and every
//! test holds [`SERIAL`] while it measures.

use std::sync::{Mutex, MutexGuard, PoisonError};

use rstorch::lazy::{Fusion, set_fusion};
use rstorch::persist::{HostTensor, Limits, LoadOptions, WeightImporter, save_safetensors};
use rstorch::prelude::*;
use rstorch::testing::{CountingAllocator, allocation_stats, reset_allocation_stats};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

static SERIAL: Mutex<()> = Mutex::new(());

/// How far the live bytes may move without this test's doing: the harness
/// starts, reports and joins the other tests' threads whenever it gets to.
const HARNESS_NOISE: usize = 64 << 10;

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The most bytes `run` had live at once, on top of those live before it.
fn peak_of<T>(run: impl FnOnce() -> T) -> usize {
    let before = allocation_stats().live_bytes;
    reset_allocation_stats();
    let result = run();
    let peak = allocation_stats().peak_bytes;
    drop(result);
    peak.saturating_sub(before)
}

#[test]
fn eager_and_fused_chains_both_report_allocations() {
    let _serial = serial();
    let x = Tensor::from_vec(vec![1.0f32; 1024], [1024], &Device::Cpu).unwrap();
    for fusion in [Fusion::Off, Fusion::On] {
        let _guard = set_fusion(fusion);
        reset_allocation_stats();
        let value = x
            .add_scalar(1.0)
            .and_then(|v| v.mul_scalar(2.0))
            .and_then(|v| v.neg())
            .and_then(|v| v.sub_scalar(0.5))
            .unwrap();
        assert_eq!(value.to_vec::<f32>().unwrap()[0], -4.5);
        let stats = allocation_stats();
        eprintln!("{fusion:?}: {stats:?}");
        assert!(stats.allocations > 0);
    }
}

/// Growing and shrinking blocks on several threads at once must balance: a
/// lost update would leave the live count permanently off. The blocks are small
/// to keep the threads on the counter: they then lose updates by the hundred,
/// far more than [`HARNESS_NOISE`].
#[test]
fn concurrent_reallocations_balance() {
    let _serial = serial();
    let churn = || {
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..10_000 {
                        let mut block = vec![0u8; 1_000];
                        block.reserve_exact(3_000);
                        block.shrink_to_fit();
                    }
                });
            }
        });
    };
    churn();
    let before = allocation_stats().live_bytes;
    churn();
    let after = allocation_stats().live_bytes;
    assert!(
        after.abs_diff(before) < HARNESS_NOISE,
        "live bytes drifted from {before} to {after}"
    );
}

/// Dropping a deferred chain must release every node, including the ones the
/// iterative teardown dismantles by hand.
#[test]
fn dropped_lazy_chains_leave_no_live_bytes() {
    let _serial = serial();
    let _guard = set_fusion(Fusion::On);
    let x = Tensor::from_vec(vec![1.0f32; 8], [8], &Device::Cpu).unwrap();
    let build_and_drop = || {
        let mut chain = x.clone();
        for _ in 0..2_000 {
            chain = chain.add_scalar(1.0).unwrap();
        }
    };
    build_and_drop();
    let before = allocation_stats().live_bytes;
    for _ in 0..10 {
        build_and_drop();
    }
    let after = allocation_stats().live_bytes;
    assert!(
        after.abs_diff(before) < HARNESS_NOISE,
        "live bytes grew from {before} to {after} over 20000 dropped nodes"
    );
}

/// The causal mask of a cached step covers the new positions, not the square of
/// everything cached: a long prompt fed in chunks would pay that every time.
#[test]
fn extending_a_long_cache_allocates_for_the_new_rows_only() {
    let _serial = serial();
    const CONTEXT: usize = 1024;
    let config = TransformerConfig::new(8, CONTEXT, 4, 1, 1).with_feed_forward_dim(4);
    let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut Rng::seed(0)).unwrap();
    let ids = Tensor::zeros([1, CONTEXT], DType::I64, &Device::Cpu).unwrap();
    let mut cache = model.empty_cache();
    let prompt = ids.narrow(1, 0, CONTEXT - 2).unwrap();
    model.prefill(&prompt, &mut cache, Mode::EVAL).unwrap();

    let next = ids.narrow(1, 0, 2).unwrap();
    let peak = peak_of(|| model.prefill(&next, &mut cache, Mode::EVAL).unwrap());
    assert_eq!(cache.len(), CONTEXT);
    assert!(peak < CONTEXT * CONTEXT / 2, "{peak} bytes for two tokens");
}

/// Casting a weight while importing it needs the source and the result, and
/// loading the result into the model a second copy of it. Nothing more, or a
/// large embedding does not fit.
#[test]
fn an_imported_cast_holds_one_copy_of_each_side() {
    #[derive(Module)]
    struct One {
        weight: Param,
    }

    let _serial = serial();
    const ELEMENTS: usize = 1 << 20;
    let zeros = |dtype| Tensor::zeros([ELEMENTS], dtype, &Device::Cpu).unwrap();
    let name = format!("rstorch-import-peak-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(name);
    for (from, to) in [
        (DType::BF16, DType::F32),
        (DType::F32, DType::F16),
        (DType::F64, DType::F32),
    ] {
        let host = HostTensor::from_tensor(&zeros(from)).unwrap();
        let tensors = [("weight".to_string(), host)].into();
        save_safetensors(&path, &tensors, &Limits::default()).unwrap();
        drop(tensors);
        let mut model = One {
            weight: Param::new(zeros(to)),
        };
        let importer = WeightImporter::new(&path).cast_floats();
        let peak = peak_of(|| {
            importer
                .load_into(&mut model, &LoadOptions::strict())
                .unwrap()
        });

        let [source, result] = [from, to].map(|dtype| ELEMENTS * dtype.size_in_bytes());
        let needed = (source + result).max(2 * result);
        assert!(
            peak < needed + HARNESS_NOISE,
            "{from} to {to}: {peak} bytes at peak, {needed} needed"
        );
    }
    std::fs::remove_file(path).unwrap();
}

/// Weights are moved from the file into place: at the peak there is one copy of
/// the file's data, and one more of the largest tensor, or two if a rule had to
/// work on it.
#[test]
fn an_import_holds_little_more_than_the_file() {
    #[derive(Module)]
    struct Weights {
        table: Param,
        turned: Param,
        left: Param,
        right: Param,
    }

    let _serial = serial();
    const SIDE: usize = 512;
    const UNIT: usize = SIDE * SIDE * 4;
    let shape = |rows: usize, columns: usize| {
        // One element that is broadcast, so that the model takes no memory.
        let one = Tensor::zeros([1, 1], DType::F32, &Device::Cpu).unwrap();
        one.broadcast_to([rows, columns]).unwrap()
    };
    let name = format!("rstorch-import-file-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(name);
    // How many units the untouched, the transposed and the split tensor have.
    for (table, turned, split, extra) in [(4, 1, 1, 4), (1, 4, 1, 8), (1, 1, 4, 8)] {
        let tensors = [
            ("table", shape(table * SIDE, SIDE)),
            ("turned", shape(turned * SIDE, SIDE)),
            ("fused", shape(split * SIDE, SIDE)),
        ]
        .map(|(name, t)| (name.to_string(), HostTensor::from_tensor(&t).unwrap()));
        save_safetensors(&path, &tensors.into(), &Limits::default()).unwrap();
        let half = split * SIDE / 2;
        let mut model = Weights {
            table: Param::new(shape(table * SIDE, SIDE)),
            turned: Param::new(shape(SIDE, turned * SIDE)),
            left: Param::new(shape(half, SIDE)),
            right: Param::new(shape(half, SIDE)),
        };
        let importer = WeightImporter::new(&path)
            .transpose(|name| name == "turned")
            .split(0, |name| {
                let halves = ["left", "right"].map(|part| (part.to_string(), half));
                (name == "fused").then(|| halves.to_vec())
            });
        let options = LoadOptions::strict();
        let peak = peak_of(|| importer.load_into(&mut model, &options).unwrap());
        let bound = (table + turned + split + extra) * UNIT;
        eprintln!("{peak} bytes at peak for a bound of {bound}");
        assert!(peak < bound + HARNESS_NOISE, "{peak} bytes at peak");
    }
    std::fs::remove_file(path).unwrap();
}

/// Neither a map nor a chain of them makes an import hold every value a tensor
/// went through.
#[test]
fn a_mapped_import_does_not_hold_what_the_maps_went_through() {
    #[derive(Module)]
    struct One {
        weight: Param,
    }

    let _serial = serial();
    const BYTES: usize = 4 << 20;
    let weight = Tensor::zeros([1024, 1024], DType::F32, &Device::Cpu).unwrap();
    let tensors = [(
        "weight".to_string(),
        HostTensor::from_tensor(&weight).unwrap(),
    )];
    let name = format!("rstorch-import-map-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(name);
    save_safetensors(&path, &tensors.into(), &Limits::default()).unwrap();
    // The first parallel kernel of a process starts the thread pool, whose
    // stacks would otherwise be charged to whichever import ran first.
    drop(weight.add_scalar(1.0).unwrap());
    let mut model = One {
        weight: Param::new(weight),
    };
    for maps in [1, 2, 5] {
        let importer = (0..maps).fold(WeightImporter::new(&path), |importer, _| {
            importer.map(|_, tensor| tensor.add_scalar(1.0))
        });
        let options = LoadOptions::strict();
        let peak = peak_of(|| importer.load_into(&mut model, &options).unwrap());
        // The value and two more copies of it, as for any other rule.
        assert!(
            peak < 3 * BYTES + HARNESS_NOISE,
            "{maps} maps: {peak} bytes"
        );
    }
    std::fs::remove_file(path).unwrap();
}

/// A step that the shape in the header rules out fails before the tensor is
/// read.
#[test]
fn an_impossible_import_step_is_refused_from_the_header() {
    #[derive(Module)]
    struct One {
        weight: Param,
    }

    let _serial = serial();
    const ELEMENTS: usize = 1 << 20;
    let weight = Tensor::zeros([ELEMENTS], DType::F32, &Device::Cpu).unwrap();
    let tensors = [(
        "weight".to_string(),
        HostTensor::from_tensor(&weight).unwrap(),
    )];
    let name = format!("rstorch-import-step-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(name);
    save_safetensors(&path, &tensors.into(), &Limits::default()).unwrap();
    let mut model = One {
        weight: Param::new(weight),
    };
    let split = |first: usize, second: usize| {
        WeightImporter::new(&path)
            .split(0, move |_| {
                Some(vec![
                    ("weight".to_string(), first),
                    ("rest".to_string(), second),
                ])
            })
            .ignore(|name| name == "rest")
    };
    for importer in [
        split(ELEMENTS, 1),
        split(usize::MAX, 1),
        WeightImporter::new(&path).transpose(|_| true),
    ] {
        let options = LoadOptions::strict();
        let peak = peak_of(|| importer.load_into(&mut model, &options).unwrap_err());
        assert!(peak < HARNESS_NOISE, "{peak} bytes");
    }
    std::fs::remove_file(path).unwrap();
}

/// The tensors of a GPT-2 file, all zeros.
fn gpt2_tensors(
    [vocab, positions, width, hidden]: [usize; 4],
    dtype: DType,
) -> std::collections::BTreeMap<String, HostTensor> {
    [
        ("wte.weight", vec![vocab, width]),
        ("wpe.weight", vec![positions, width]),
        ("h.0.ln_1.weight", vec![width]),
        ("h.0.ln_1.bias", vec![width]),
        ("h.0.attn.c_attn.weight", vec![width, 3 * width]),
        ("h.0.attn.c_attn.bias", vec![3 * width]),
        ("h.0.attn.c_proj.weight", vec![width, width]),
        ("h.0.attn.c_proj.bias", vec![width]),
        ("h.0.ln_2.weight", vec![width]),
        ("h.0.ln_2.bias", vec![width]),
        ("h.0.mlp.c_fc.weight", vec![width, hidden]),
        ("h.0.mlp.c_fc.bias", vec![hidden]),
        ("h.0.mlp.c_proj.weight", vec![hidden, width]),
        ("h.0.mlp.c_proj.bias", vec![width]),
        ("ln_f.weight", vec![width]),
        ("ln_f.bias", vec![width]),
    ]
    .into_iter()
    .map(|(name, dims)| {
        let bytes = vec![0; dims.iter().product::<usize>() * dtype.size_in_bytes()];
        let tensor = HostTensor::from_bytes(dtype, dims, bytes).unwrap();
        (name.to_string(), tensor)
    })
    .collect()
}

/// A GPT-2 file that cannot be loaded is refused by its header, before its
/// tables are compared or a model is built for it.
#[test]
fn a_gpt2_file_is_refused_before_its_tensors_are_read() {
    let _serial = serial();
    let name = format!("rstorch-gpt2-refused-{}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    const LARGE: usize = 1 << 20; // 4 MiB of F32

    let small = [16, 4, 4, 8];
    let mut wrong_output = gpt2_tensors(small, DType::F32);
    let output = HostTensor::from_bytes(DType::F32, vec![LARGE], vec![0; 4 * LARGE]).unwrap();
    wrong_output.insert("lm_head.weight".to_string(), output);
    let wide = [LARGE / 4, 4, 4, 8];
    let mut incomplete = gpt2_tensors(wide, DType::F32);
    let table = incomplete["wte.weight"].clone();
    incomplete.insert("lm_head.weight".to_string(), table);
    let mut complete = incomplete.clone();
    incomplete.remove("ln_f.bias").unwrap();
    let boolean = [16, 4, 1, LARGE];

    for (shape, tensors, mention) in [
        (small, wrong_output, "`output.weight` shape mismatch"),
        (wide, incomplete, "missing tensor `final_norm.bias`"),
        (boolean, gpt2_tensors(boolean, DType::Bool), "dtype bool"),
    ] {
        let peak = gpt2_load_peak(&dir, shape, &tensors, Some(mention));
        assert!(peak < 1 << 20, "{mention}: {peak} bytes");
    }

    // Comparing two large tables does not take a copy of either: a file with
    // one needs no more memory than a file without.
    let with_copy = gpt2_load_peak(&dir, wide, &complete, None);
    complete.remove("lm_head.weight");
    let without = gpt2_load_peak(&dir, wide, &complete, None);
    assert!(
        with_copy < without + HARNESS_NOISE,
        "{with_copy} bytes with a copy of the table, {without} without"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// The peak of loading `tensors` as a one-layer GPT-2, which has to fail with
/// an error that mentions `refused`, if given.
fn gpt2_load_peak(
    dir: &std::path::Path,
    [vocab, positions, width, hidden]: [usize; 4],
    tensors: &std::collections::BTreeMap<String, HostTensor>,
    refused: Option<&str>,
) -> usize {
    let config = format!(
        r#"{{"vocab_size": {vocab}, "n_positions": {positions}, "n_embd": {width},
            "n_inner": {hidden}, "n_head": 1, "n_layer": 1}}"#
    );
    std::fs::write(dir.join("config.json"), config).unwrap();
    save_safetensors(dir.join("model.safetensors"), tensors, &Limits::default()).unwrap();
    let mut error = None;
    let peak = peak_of(|| {
        let loaded = DecoderTransformer::load_gpt2(dir, &Device::Cpu, &Limits::default());
        loaded.map_err(|e| error = Some(e.to_string())).ok()
    });
    match (refused, error) {
        (Some(mention), Some(error)) => assert!(error.contains(mention), "{mention}: {error}"),
        (None, None) => {}
        (refused, error) => panic!("expected {refused:?}, got {error:?}"),
    }
    peak
}

/// The sizes in a GPT-2 config are only believed once the file backs them, so
/// a small file cannot make the loader allocate for a large model.
#[test]
fn an_oversized_gpt2_config_is_refused_without_building_the_model() {
    let _serial = serial();
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gpt2/base");
    let name = format!("rstorch-gpt2-oversized-{}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        format!("{fixture}/model.safetensors"),
        dir.join("model.safetensors"),
    )
    .unwrap();
    let honest = std::fs::read_to_string(format!("{fixture}/config.json")).unwrap();
    const MAX: usize = usize::MAX;
    for (name, changes) in [
        ("layers", vec![("n_layer", "2", 20_000)]),
        ("thin", vec![("n_layer", "2", 20_000), ("n_embd", "16", 2)]),
        ("all layers", vec![("n_layer", "2", MAX)]),
        ("feed-forward", vec![("n_inner", "null", 100_000_000)]),
        ("all feed-forward", vec![("n_inner", "null", MAX)]),
        ("vocabulary", vec![("vocab_size", "64", MAX)]),
        ("positions", vec![("n_positions", "32", MAX)]),
        ("width", vec![("n_embd", "16", MAX - 1)]),
        (
            "everything",
            vec![
                ("n_layer", "2", MAX),
                ("n_embd", "16", MAX - 1),
                ("n_inner", "null", MAX),
                ("vocab_size", "64", MAX),
                ("n_positions", "32", MAX),
            ],
        ),
    ] {
        let mut config = honest.clone();
        for (field, from, to) in changes {
            let line = format!("\"{field}\": {from},");
            // The last field has no comma.
            let line = if config.contains(&line) {
                line
            } else {
                line.replace(',', "")
            };
            assert!(config.contains(&line), "{field}");
            config = config.replace(&line, &line.replace(from, &to.to_string()));
        }
        std::fs::write(dir.join("config.json"), config).unwrap();
        let mut refused = false;
        let peak = peak_of(|| {
            let limits = Limits::default();
            refused = DecoderTransformer::load_gpt2(&dir, &Device::Cpu, &limits).is_err();
        });
        assert!(refused, "{name}");
        assert!(peak < 1 << 20, "{name}: {peak} bytes for a 43 KB file");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

// ---------------------------------------------------------------------------
// Ceilings: what an op may allocate, and what a training step may hold
// ---------------------------------------------------------------------------

/// The fewest allocations and the lowest peak (in bytes above what was live
/// before) of a few runs of `run`, whose result is dropped after measuring.
///
/// The test harness allocates on the same counters from its own threads, which
/// can only add to a run, so the least one is the run itself.
fn least<T>(mut run: impl FnMut() -> T) -> (usize, usize) {
    // Tables built on first use are not a cost of the op.
    drop(run());
    let mut least = (usize::MAX, usize::MAX);
    for _ in 0..5 {
        let before = reset_allocation_stats().live_bytes;
        let result = run();
        let stats = allocation_stats();
        drop(result);
        least.0 = least.0.min(stats.allocations);
        least.1 = least.1.min(stats.peak_bytes.saturating_sub(before));
    }
    least
}

fn assert_at_most(what: &str, got: usize, ceiling: usize) {
    eprintln!("{what}: {got} (ceiling {ceiling})");
    assert!(got > 0, "{what}: the counting allocator is not installed");
    assert!(
        got <= ceiling,
        "{what}: {got} is over the ceiling {ceiling}"
    );
}

fn random(dims: &[usize], rng: &mut Rng) -> Tensor {
    Tensor::randn(dims.to_vec(), DType::F32, &Device::Cpu, rng).unwrap()
}

#[test]
fn ops_stay_under_their_allocation_ceilings() {
    let _serial = serial();
    let _guard = set_fusion(Fusion::Off);
    let mut rng = Rng::seed(0);

    let x = random(&[32, 64], &mut rng);
    let traced = x.traced().unwrap();
    let (plain, _) = least(|| x.mul(&x).unwrap());
    assert_at_most("untraced mul", plain, 10);
    let (recorded, _) = least(|| traced.mul(&x).unwrap());
    assert_at_most("traced mul", recorded, 19);

    let mut linear = Linear::new(64, 48, &Device::Cpu, &mut rng).unwrap();
    let (eval, _) = least(|| linear.forward(&x, Mode::EVAL).unwrap());
    assert_at_most("Linear eval", eval, 20);
    let (train, _) = least(|| linear.forward(&x, Mode::TRAIN).unwrap());
    assert_at_most("Linear train", train, 45);

    // One more layer costs exactly one more block.
    let ids = Tensor::from_vec((0..32i64).collect(), [2, 16], &Device::Cpu).unwrap();
    for (name, mode, ceiling) in [
        ("transformer block eval", Mode::EVAL, 285),
        ("transformer block train", Mode::TRAIN, 630),
    ] {
        let mut allocations = |layers| {
            let config = TransformerConfig::new(32, 16, 32, 4, layers);
            let mut model = DecoderTransformer::new(config, &Device::Cpu, &mut rng).unwrap();
            least(|| model.logits(&ids, mode).unwrap()).0
        };
        let block = allocations(2) - allocations(1);
        assert_at_most(name, block, ceiling);
    }
}

/// The peak of one steady-state training step of `model`: the first step also
/// creates the optimizer's state, and [`least`] does not measure it.
fn step_peak<M: Module>(
    model: &mut M,
    mut loss: impl FnMut(&mut M) -> Tensor,
    mut update: impl FnMut(&mut M, Grads),
) -> usize {
    least(|| {
        let grads = loss(model).into_backward().unwrap();
        update(model, grads);
    })
    .1
}

#[test]
fn training_steps_stay_under_their_peak_byte_ceilings() {
    let _serial = serial();
    let _guard = set_fusion(Fusion::Off);
    let mut rng = Rng::seed(0);
    let classes = |n: i64| {
        let targets: Vec<i64> = (0..n).map(|i| i % 10).collect();
        Tensor::from_vec(targets, [n as usize], &Device::Cpu).unwrap()
    };
    const KIB: usize = 1024;

    let mut mlp = Sequential::new()
        .push(Linear::new(784, 128, &Device::Cpu, &mut rng).unwrap())
        .push(Relu)
        .push(Linear::new(128, 10, &Device::Cpu, &mut rng).unwrap());
    let (x, y) = (random(&[64, 784], &mut rng), classes(64));
    let mut adam = Adam::new(1e-3);
    let peak = step_peak(
        &mut mlp,
        |m| {
            m.forward(&x, Mode::TRAIN)
                .unwrap()
                .cross_entropy(&y)
                .unwrap()
        },
        |m, grads| adam.step(m, grads).unwrap(),
    );
    assert_at_most("MLP step peak, KiB", peak / KIB, 1300);

    let conv = |from, to, rng: &mut Rng| {
        Conv2d::new(from, to, (3, 3), &Device::Cpu, rng)
            .unwrap()
            .with_padding((1, 1))
    };
    let norm = |channels| BatchNorm2d::new(channels, &Device::Cpu).unwrap();
    let mut cnn = Sequential::new()
        .push(conv(1, 8, &mut rng))
        .push(norm(8))
        .push(Relu)
        .push(conv(8, 8, &mut rng))
        .push(norm(8))
        .push(Relu)
        .push(conv(8, 8, &mut rng))
        .push(norm(8))
        .push(Relu)
        .push(Flatten::new())
        .push(Linear::new(8 * 14 * 14, 10, &Device::Cpu, &mut rng).unwrap());
    let (x, y) = (random(&[8, 1, 14, 14], &mut rng), classes(8));
    let mut sgd = Sgd::new(1e-2).momentum(0.9);
    let peak = step_peak(
        &mut cnn,
        |m| {
            m.forward(&x, Mode::TRAIN)
                .unwrap()
                .cross_entropy(&y)
                .unwrap()
        },
        |m, grads| sgd.step(m, grads).unwrap(),
    );
    assert_at_most("conv step peak, KiB", peak / KIB, 1050);

    let config = TransformerConfig::new(64, 32, 64, 4, 2);
    let mut decoder = DecoderTransformer::new(config, &Device::Cpu, &mut rng).unwrap();
    let ids: Vec<i64> = (0..4 * 32).map(|i| i * 7 % 64).collect();
    let ids = Tensor::from_vec(ids, [4, 32], &Device::Cpu).unwrap();
    let y = classes(4 * 32);
    let mut adamw = AdamW::new(1e-3, 0.01);
    let peak = step_peak(
        &mut decoder,
        |m| {
            let logits = m.logits(&ids, Mode::TRAIN).unwrap();
            logits
                .reshape([4 * 32, 64])
                .unwrap()
                .cross_entropy(&y)
                .unwrap()
        },
        |m, grads| adamw.step(m, grads).unwrap(),
    );
    assert_at_most("transformer step peak, KiB", peak / KIB, 2550);
}
