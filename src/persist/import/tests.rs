use super::*;
use crate::dtype::DType;
use crate::nn::Param;
use crate::persist::save_safetensors;
use safetensors::Dtype as StDtype;
use safetensors::tensor::TensorView;

const CPU: Device = Device::Cpu;

/// A temporary directory removed on drop.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("rstorch-import-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn save(&self, name: &str, tensors: &[(&str, &Tensor)]) -> PathBuf {
        let path = self.join(name);
        let tensors = tensors
            .iter()
            .map(|(name, t)| ((*name).to_owned(), HostTensor::from_tensor(t).unwrap()))
            .collect();
        save_safetensors(&path, &tensors, &Limits::defaults()).unwrap();
        path
    }

    fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.join(name);
        std::fs::write(&path, contents).unwrap();
        path
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(crate::Module)]
struct Model {
    a: Param,
    b: Param,
    stat: Tensor,
}

fn tensor(values: &[f32], dims: &[usize]) -> Tensor {
    Tensor::from_vec(values.to_vec(), dims.to_vec(), &CPU).unwrap()
}

/// `a: [2, 3]`, `b: [2]`, `stat: [1]`, all zero.
fn model() -> Model {
    Model {
        a: Param::new(tensor(&[0.0; 6], &[2, 3])),
        b: Param::new(tensor(&[0.0; 2], &[2])),
        stat: tensor(&[0.0], &[1]),
    }
}

fn values(model: &Model, path: &str) -> Vec<f32> {
    model.state_dict().unwrap()[path].to_vec().unwrap()
}

fn assert_untouched(model: &Model) {
    for path in ["a", "b", "stat"] {
        assert!(
            values(model, path).iter().all(|&v| v == 0.0),
            "`{path}` changed after a failed load"
        );
    }
}

/// The error text including every cause.
fn chain(e: &Error) -> String {
    let mut text = e.to_string();
    let mut source = std::error::Error::source(e);
    while let Some(cause) = source {
        text.push_str(&format!(": {cause}"));
        source = cause.source();
    }
    text
}

fn fails(importer: &WeightImporter<'_>, options: &LoadOptions, expected: &str) {
    let mut model = model();
    let error = importer.load_into(&mut model, options).unwrap_err();
    let text = chain(&error);
    assert!(text.contains(expected), "`{expected}` not in `{text}`");
    assert_untouched(&model);
}

const A: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

#[test]
fn a_plain_file_loads_parameters_and_buffers() {
    let dir = Dir::new("plain");
    let path = dir.save(
        "m.safetensors",
        &[
            ("a", &tensor(&A, &[2, 3])),
            ("b", &tensor(&[7.0, 8.0], &[2])),
            ("stat", &tensor(&[9.0], &[1])),
        ],
    );
    let mut model = model();
    let report = WeightImporter::new(path)
        .load_into(&mut model, &LoadOptions::strict())
        .unwrap();
    assert_eq!(report.loaded, ["a", "b", "stat"]);
    assert!(report.missing.is_empty() && report.unexpected.is_empty());
    assert_eq!(values(&model, "a"), A);
    assert_eq!(values(&model, "b"), [7.0, 8.0]);
    assert_eq!(values(&model, "stat"), [9.0]);
}

#[test]
fn rules_run_in_order_and_compose() {
    let dir = Dir::new("rules");
    // `fused` is `[3, 4]`: transposed it is `[4, 3]`, whose first two rows are
    // `a` and whose last two rows only the split names.
    let fused: Vec<f32> = (0..12).map(|v| v as f32).collect();
    let path = dir.save(
        "m.safetensors",
        &[
            ("net.fused", &tensor(&fused, &[3, 4])),
            ("net.tied", &tensor(&[7.0], &[1])),
        ],
    );
    let mut model = model();
    let report = WeightImporter::new(path)
        .strip_prefix("net.")
        .transpose(|name| name == "fused")
        .split(-2, |name| {
            (name == "fused").then(|| vec![("a".to_owned(), 2), ("rest".to_owned(), 2)])
        })
        .ignore(|name| name == "rest")
        .rename(|name| name.replace("tied", "stat"))
        .duplicate("stat", "b")
        .map(|name, t| {
            if name == "b" {
                Tensor::cat(&[&t, &t.mul_scalar(2.0)?], 0)
            } else {
                Ok(t)
            }
        })
        .load_into(&mut model, &LoadOptions::strict())
        .unwrap();
    assert_eq!(report.loaded, ["a", "b", "stat"]);
    assert_eq!(values(&model, "a"), [0.0, 4.0, 8.0, 1.0, 5.0, 9.0]);
    assert_eq!(values(&model, "b"), [7.0, 14.0]);
    assert_eq!(values(&model, "stat"), [7.0]);
}

/// Every tensor of `model()` in one file, with `mask` stored as `U8` and `a`
/// stored as `a_dtype`.
fn mixed_file(dir: &Dir, a_dtype: StDtype) -> PathBuf {
    let zeros = [0u8; 64];
    let view = |dtype: StDtype, shape: Vec<usize>| {
        let len = shape.iter().product::<usize>() * dtype.bitsize() / 8;
        TensorView::new(dtype, shape, &zeros[..len]).unwrap()
    };
    let bytes = safetensors::serialize(
        [
            ("a", view(a_dtype, vec![2, 3])),
            ("b", view(StDtype::F32, vec![2])),
            ("mask", view(StDtype::U8, vec![5])),
            ("stat", view(StDtype::F32, vec![1])),
        ],
        None,
    )
    .unwrap();
    dir.write("mixed.safetensors", bytes)
}

#[test]
fn an_unsupported_dtype_fails_only_when_the_tensor_is_needed() {
    let dir = Dir::new("u8");
    let path = mixed_file(&dir, StDtype::F32);
    let strict = LoadOptions::strict();

    let report = WeightImporter::new(&path)
        .ignore(|name| name == "mask")
        .load_into(&mut model(), &strict)
        .unwrap();
    assert!(report.unexpected.is_empty());

    // A map that would see the tensor does not force it to be decoded.
    let report = WeightImporter::new(&path)
        .map(|_, t| Ok(t))
        .load_into(&mut model(), &strict.allow_unexpected())
        .unwrap();
    assert_eq!(report.unexpected, ["mask"]);

    let path = mixed_file(&dir, StDtype::I32);
    let importer = WeightImporter::new(path)
        .ignore(|name| name == "mask")
        .cast_floats();
    fails(&importer, &strict, "unsupported safetensors dtype I32");
}

#[test]
fn float_casts_are_opt_in_and_keep_values() {
    let dir = Dir::new("cast");
    // Exact in every float dtype.
    let exact = [1.5f32, -2.0, 0.25, 8.0, -0.5, 1024.0];
    let b = tensor(&[0.0; 2], &[2]);
    let stat = tensor(&[0.0], &[1]);
    let host = HostTensor::from_tensor(&tensor(&exact, &[2, 3])).unwrap();
    for dtype in [DType::F16, DType::BF16, DType::F64] {
        let a = host.cast_float(dtype).unwrap();
        let a = a.to_tensor(&CPU).unwrap();
        assert_eq!(a.dtype(), dtype);
        let path = dir.save("m.safetensors", &[("a", &a), ("b", &b), ("stat", &stat)]);

        fails(
            &WeightImporter::new(&path),
            &LoadOptions::strict(),
            "dtype mismatch",
        );
        let mut model = model();
        WeightImporter::new(&path)
            .cast_floats()
            .load_into(&mut model, &LoadOptions::strict())
            .unwrap();
        assert_eq!(values(&model, "a"), exact);
        assert_eq!(model.a.value().dtype(), DType::F32);
    }

    let ints = Tensor::from_vec(vec![1i64; 6], [2, 3], &CPU).unwrap();
    let path = dir.save("m.safetensors", &[("a", &ints), ("b", &b), ("stat", &stat)]);
    fails(
        &WeightImporter::new(path).cast_floats(),
        &LoadOptions::strict(),
        "dtype mismatch",
    );
}

/// Ties and their nearest neighbours on both sides: `half`'s own `f64`
/// conversion gets the ones just above a tie wrong.
#[test]
fn float_narrowing_rounds_to_nearest_even() {
    fn cast<T: crate::Element>(value: T, to: DType) -> HostTensor {
        let t = Tensor::from_vec(vec![value], [1], &CPU).unwrap();
        let host = HostTensor::from_tensor(&t).unwrap();
        host.cast_float(to).unwrap()
    }
    let bits = |host: HostTensor| u16::from_le_bytes(host.bytes().try_into().unwrap());

    for (value, want) in [
        (0x3F80_7FFF_u32, 0x3F80_u16),
        (0x3F80_8000, 0x3F80),
        (0x3F80_8001, 0x3F81),
        (0x3F81_7FFF, 0x3F81),
        (0x3F81_8000, 0x3F82),
        (0xBF80_8001, 0xBF81),
        (0x7F7F_FFFF, 0x7F80),
        (0x0000_8001, 0x0001),
    ] {
        assert_eq!(
            bits(cast(f32::from_bits(value), DType::BF16)),
            want,
            "{value:#x}"
        );
    }
    for (value, want) in [
        (0x3F80_1000_u32, 0x3C00_u16),
        (0x3F80_1001, 0x3C01),
        (0x3F80_2FFF, 0x3C01),
        (0x3F80_3000, 0x3C02),
    ] {
        assert_eq!(
            bits(cast(f32::from_bits(value), DType::F16)),
            want,
            "{value:#x}"
        );
    }

    // Offsets far below `f32` precision, so that rounding to `f32` first would
    // land exactly on the tie and lose which side the value was on.
    let ulp = 2f64.powi(-7);
    let tiny = 2f64.powi(-40);
    for (value, want) in [
        (1.0 + ulp * 0.5 + tiny, 0x3F81_u16),
        (1.0 + ulp * 0.5, 0x3F80),
        (1.0 + ulp * 1.5 - tiny, 0x3F81),
        (1.0 + ulp * 1.5, 0x3F82),
        (-1.0 - ulp * 0.5 - tiny, 0xBF81),
        (1e300, 0x7F80),
        (-1e-300, 0x8000),
        (f64::NEG_INFINITY, 0xFF80),
    ] {
        assert_eq!(bits(cast(value, DType::BF16)), want, "{value:e}");
    }
    let ulp = 2f64.powi(-10);
    assert_eq!(bits(cast(1.0 + ulp * 0.5 + tiny, DType::F16)), 0x3C01);
    assert_eq!(bits(cast(1.0 + ulp * 1.5 - tiny, DType::F16)), 0x3C01);

    let to_f32 = |value: f64| {
        let host = cast(value, DType::F32);
        f32::from_le_bytes(host.bytes().try_into().unwrap())
    };
    assert_eq!(
        to_f32(1.0 + f64::from(f32::EPSILON) * 0.75),
        1.0 + f32::EPSILON
    );
    assert_eq!(to_f32(1e300), f32::INFINITY);
    assert!(to_f32(f64::NAN).is_nan());
}

/// The importer's cast and a cast on the CPU backend must not disagree.
#[test]
fn float_narrowing_matches_to_dtype() {
    // Every tie and near-tie of both half formats in [1, 2), and a spread of
    // other exponents and signs.
    let values: Vec<f32> = (0..1u32 << 16)
        .flat_map(|i| [0x3F80_0000 + i * 128, 0x3F80_0001 + i * 128, i * 0x1_0001])
        .map(f32::from_bits)
        .filter(|v| !v.is_nan())
        .collect();
    let t = Tensor::from_vec(values.clone(), [values.len()], &CPU).unwrap();
    let host = HostTensor::from_tensor(&t).unwrap();
    for dtype in [DType::F16, DType::BF16] {
        let want = HostTensor::from_tensor(&t.to_dtype(dtype).unwrap()).unwrap();
        assert!(host.cast_float(dtype).unwrap() == want, "{dtype}");
    }
}

#[test]
fn path_policies_decide_between_an_error_and_a_report() {
    let dir = Dir::new("policy");
    let path = dir.save(
        "m.safetensors",
        &[
            ("a", &tensor(&A, &[2, 3])),
            ("weight", &tensor(&[1.0], &[1])),
        ],
    );
    let importer = WeightImporter::new(path);
    let strict = LoadOptions::strict();
    fails(
        &importer,
        &strict,
        "missing `b`, `stat`; unexpected `weight`",
    );
    fails(&importer, &strict.allow_missing(), "unexpected `weight`");
    fails(&importer, &strict.allow_unexpected(), "missing `b`, `stat`");

    let mut model = model();
    let report = importer
        .load_into(&mut model, &strict.allow_missing().allow_unexpected())
        .unwrap();
    assert_eq!(report.loaded, ["a"]);
    assert_eq!(report.missing, ["b", "stat"]);
    assert_eq!(report.unexpected, ["weight"]);
    assert_eq!(values(&model, "a"), A);
    assert_eq!(values(&model, "b"), [0.0; 2]);
}

/// `a` is valid and read first in every case, so a load that committed as it
/// went would leave it changed.
#[test]
fn a_failing_tensor_leaves_the_model_unchanged() {
    let dir = Dir::new("atomic");
    let path = dir.save(
        "m.safetensors",
        &[
            ("a", &tensor(&A, &[2, 3])),
            ("b", &tensor(&[1.0; 2], &[2])),
            ("stat", &tensor(&[1.0; 4], &[4])),
        ],
    );
    let strict = LoadOptions::strict();
    fails(&WeightImporter::new(&path), &strict, "shape mismatch");
    fails(
        &WeightImporter::new(&path).transpose(|name| name == "stat"),
        &strict,
        "cannot import tensor `stat`",
    );
    fails(
        &WeightImporter::new(&path).split(0, |name| {
            (name == "stat").then(|| vec![(name.to_owned(), 1)])
        }),
        &strict,
        "split sizes sum to 1",
    );
    fails(
        &WeightImporter::new(&path).split(0, |name| (name == "stat").then(Vec::new)),
        &strict,
        "returned no pieces for tensor `stat`",
    );
    fails(
        &WeightImporter::new(&path).rename(|name| name.replace("stat", "a")),
        &strict,
        "tensors `a` and `stat` both import as `a`",
    );
}

#[test]
fn a_damaged_file_is_rejected() {
    let dir = Dir::new("damaged");
    let path = mixed_file(&dir, StDtype::F32);
    let good = std::fs::read(&path).unwrap();
    let options = LoadOptions::strict().allow_unexpected();
    let with = |bytes: &[u8], expected: &str| {
        let path = dir.write("bad.safetensors", bytes);
        fails(&WeightImporter::new(path), &options, expected);
    };
    with(&good[..4], "file too short");
    with(&good[..good.len() - 1], "does not match the file length");
    with(
        &[&good[..], &[0]].concat(),
        "does not match the file length",
    );
    let mut long_header = good.clone();
    long_header[..8].copy_from_slice(&(good.len() as u64).to_le_bytes());
    with(&long_header, "extends past end of file");

    let limits = Limits::defaults().with_max_tensor_bytes(8);
    fails(
        &WeightImporter::new(&path),
        &options.with_limits(limits),
        "tensor bytes 24 exceeds limit 8",
    );
    let mut model = model();
    let error = WeightImporter::new(dir.join("absent.safetensors")).load_into(&mut model, &options);
    assert!(matches!(error, Err(Error::Io(e)) if e.to_string().contains("absent.safetensors")));
}

fn sharded(dir: &Dir) -> PathBuf {
    dir.save("1.safetensors", &[("a", &tensor(&A, &[2, 3]))]);
    dir.save(
        "2.safetensors",
        &[
            ("b", &tensor(&[7.0, 8.0], &[2])),
            ("stat", &tensor(&[9.0], &[1])),
        ],
    );
    dir.write(
        "model.safetensors.index.json",
        r#"{"metadata": {"total_size": 36},
            "weight_map": {"a": "1.safetensors", "b": "2.safetensors", "stat": "2.safetensors"}}"#,
    )
}

#[test]
fn a_sharded_set_loads_as_one_file() {
    let dir = Dir::new("shards");
    let index = sharded(&dir);
    let mut target = model();
    let strict = LoadOptions::strict();
    let report = WeightImporter::new(&index)
        .load_into(&mut target, &strict)
        .unwrap();
    assert_eq!(report.loaded, ["a", "b", "stat"]);
    assert_eq!(values(&target, "a"), A);
    assert_eq!(values(&target, "stat"), [9.0]);

    // 24 bytes in one shard and 12 in the other: each fits, the set does not.
    let limits = Limits::defaults().with_max_total_bytes(30);
    fails(
        &WeightImporter::new(&index),
        &strict.with_limits(limits),
        "total bytes 36 exceeds limit 30",
    );
    let limits = Limits::defaults().with_max_records(2);
    fails(
        &WeightImporter::new(&index),
        &strict.with_limits(limits),
        "record count 3 exceeds limit 2",
    );

    // Only the index says what the set contains. The shard's own `b` is not
    // part of it, whether the index puts `b` elsewhere or leaves it out.
    let stray = [
        ("a", &tensor(&A, &[2, 3])),
        ("b", &tensor(&[42.0; 2], &[2])),
    ];
    dir.save("1.safetensors", &stray);
    let mut target = model();
    WeightImporter::new(&index)
        .load_into(&mut target, &strict)
        .unwrap();
    assert_eq!(values(&target, "b"), [7.0, 8.0]);

    let index = dir.write("a.json", r#"{"weight_map": {"a": "1.safetensors"}}"#);
    let mut target = model();
    let report = WeightImporter::new(index)
        .load_into(&mut target, &strict.allow_missing())
        .unwrap();
    assert_eq!(report.loaded, ["a"]);
    assert_eq!(report.missing, ["b", "stat"]);
    assert!(report.unexpected.is_empty());
    assert_eq!(values(&target, "b"), [0.0; 2]);
}

/// A file with every tensor of `model()`: `a` counts from one, the rest hold
/// ones.
fn complete(dir: &Dir) -> PathBuf {
    dir.save(
        "complete.safetensors",
        &[
            ("a", &tensor(&A, &[2, 3])),
            ("b", &tensor(&[1.0; 2], &[2])),
            ("stat", &tensor(&[1.0], &[1])),
        ],
    )
}

#[test]
fn leaves_the_file_omits_keep_their_graph() {
    let dir = Dir::new("partial");
    let path = dir.save("m.safetensors", &[("a", &tensor(&A, &[2, 3]))]);
    let mut model = model();
    model.stat = model.stat.traced().unwrap();
    WeightImporter::new(path)
        .load_into(&mut model, &LoadOptions::strict().allow_missing())
        .unwrap();
    assert_eq!(values(&model, "a"), A);
    assert!(model.stat.backward().is_ok());
}

#[test]
fn a_map_runs_once_per_tensor_it_sees() {
    let dir = Dir::new("once");
    let path = dir.save(
        "m.safetensors",
        &[
            ("fused", &tensor(&A, &[6])),
            ("one", &tensor(&[1.0], &[1])),
            ("other", &tensor(&[1.0], &[1])),
        ],
    );
    #[derive(crate::Module)]
    struct Pieces {
        x: Tensor,
        y: Tensor,
        z: Tensor,
        one: Tensor,
        tied: Tensor,
    }
    let zeros = |n: usize| tensor(&vec![0.0; n], &[n]);
    let mut model = Pieces {
        x: zeros(2),
        y: zeros(1),
        z: zeros(3),
        one: zeros(1),
        tied: zeros(1),
    };
    let seen = std::sync::Mutex::new(Vec::new());
    WeightImporter::new(path)
        .map(|name, t| {
            let mut seen = seen.lock().unwrap();
            seen.push(name.to_owned());
            t.add_scalar(seen.len() as f64 * 10.0)
        })
        .split(0, |name| {
            let pieces = [("x", 2), ("y", 1), ("z", 3)];
            (name == "fused").then(|| pieces.map(|(p, n)| (p.to_owned(), n)).to_vec())
        })
        .duplicate("one", "tied")
        .load_into(&mut model, &LoadOptions::strict().allow_unexpected())
        .unwrap();
    // `other` matches nothing in the model, so it is never read or mapped.
    let mut seen = seen.into_inner().unwrap();
    seen.sort();
    assert_eq!(seen, ["fused", "one"]);
    let get = |t: &Tensor| t.to_vec::<f32>().unwrap();
    assert_eq!(get(&model.one), get(&model.tied));
    let joined = [get(&model.x), get(&model.y), get(&model.z)].concat();
    let offset = joined[0] - A[0];
    assert_eq!(joined, A.map(|v| v + offset));
}

/// Names are settled before any tensor exists, whatever the order of the rules.
#[test]
fn name_closures_run_before_any_map() {
    let dir = Dir::new("closures");
    let path = dir.save(
        "m.safetensors",
        &[
            ("a", &tensor(&A, &[3, 2])),
            ("b", &tensor(&[1.0, 2.0], &[2])),
            ("stat", &tensor(&[1.0], &[1])),
            ("extra", &tensor(&[1.0], &[1])),
        ],
    );
    let log = std::sync::Mutex::new(Vec::new());
    let note = |what: &str, name: &str| log.lock().unwrap().push(format!("{what} {name}"));
    let note = &note;
    let map = |what: &'static str| {
        move |name: &str, t: Tensor| {
            note(what, name);
            Ok(t)
        }
    };
    // The predicate would not match if it ran after the first map.
    let mapped = || log.lock().unwrap().iter().any(|line| line.contains("map"));
    let mapped = &mapped;
    let mut model = model();
    WeightImporter::new(path)
        .map(map("map1"))
        .transpose(|name| {
            note("transpose", name);
            name == "a" && !mapped()
        })
        .rename(|name| {
            note("rename", name);
            name.to_owned()
        })
        .map(map("map2"))
        .split(0, |name| {
            note("split", name);
            None
        })
        .ignore(|name| {
            note("ignore", name);
            name == "extra"
        })
        .load_into(&mut model, &LoadOptions::strict())
        .unwrap();
    assert_eq!(values(&model, "a"), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);

    let log = log.lock().unwrap();
    let (names, maps) = log.split_at(4 * 4);
    let expected = ["transpose", "rename", "split", "ignore"]
        .map(|rule| ["a", "b", "extra", "stat"].map(|name| format!("{rule} {name}")));
    for (rule, expected) in names.chunks(4).zip(expected) {
        let mut rule = rule.to_vec();
        rule.sort();
        assert_eq!(rule, expected);
    }
    // Once for each needed tensor, in the order of the rules.
    assert_eq!(maps.len(), 2 * 3);
    for name in ["a", "b", "stat"] {
        let maps: Vec<_> = maps.iter().filter(|line| line.ends_with(name)).collect();
        assert_eq!(maps, [&format!("map1 {name}"), &format!("map2 {name}")]);
    }
}

#[test]
fn duplicate_yields_to_a_tensor_the_file_already_has() {
    let dir = Dir::new("duplicate");
    let strict = LoadOptions::strict();
    let a = tensor(&A, &[2, 3]);
    let (b, stat) = (tensor(&[7.0, 8.0], &[2]), tensor(&[9.0], &[1]));
    let tied = |path: PathBuf| {
        WeightImporter::new(path)
            .duplicate("b", "stat")
            .map(|name, t| {
                if name == "stat" {
                    t.narrow(0, 0, 1)
                } else {
                    Ok(t)
                }
            })
    };

    let without = dir.save("without.safetensors", &[("a", &a), ("b", &b)]);
    let mut target = model();
    tied(without).load_into(&mut target, &strict).unwrap();
    assert_eq!(values(&target, "stat"), [7.0]);

    let with = dir.save("with.safetensors", &[("a", &a), ("b", &b), ("stat", &stat)]);
    let mut target = model();
    tied(with).load_into(&mut target, &strict).unwrap();
    assert_eq!(values(&target, "stat"), [9.0]);

    let neither = dir.save("neither.safetensors", &[("a", &a)]);
    fails(&tied(neither), &strict, "missing `b`, `stat`");
}

#[test]
fn colliding_names_fail_even_when_nothing_wants_them() {
    let dir = Dir::new("collide");
    let path = dir.save(
        "m.safetensors",
        &[
            ("extra.1", &tensor(&[1.0], &[1])),
            ("extra.2", &tensor(&[1.0], &[1])),
        ],
    );
    let options = LoadOptions::strict().allow_missing().allow_unexpected();
    let importer = || WeightImporter::new(&path).rename(|_| "extra".to_owned());
    fails(&importer(), &options, "both import as `extra`");
    importer()
        .ignore(|name| name == "extra")
        .load_into(&mut model(), &options)
        .unwrap();
}

#[test]
fn a_mismatch_stops_the_load_early() {
    let dir = Dir::new("early");
    let path = complete(&dir);
    let strict = LoadOptions::strict();

    let wide = HostTensor::from_tensor(&tensor(&[1.0], &[1]))
        .unwrap()
        .cast_float(DType::F64)
        .unwrap()
        .to_tensor(&CPU)
        .unwrap();
    let b = tensor(&[1.0; 2], &[2]);
    let bad = dir.save(
        "bad.safetensors",
        &[("a", &tensor(&A, &[2, 3])), ("b", &b), ("stat", &wide)],
    );
    fails(
        &WeightImporter::new(&bad).transpose(|name| name == "stat"),
        &strict,
        "cannot import tensor `stat`: WeightImporter::transpose",
    );
    let importer = WeightImporter::new(&bad);
    fails(&importer, &strict, "cannot import tensor `stat`");
    fails(&importer, &strict, "convert it with `cast_floats`");
    importer
        .cast_floats()
        .load_into(&mut model(), &strict)
        .unwrap();

    // The shapes that a transpose or a split will give are checked as well, and
    // so is whether they are possible. `tests/allocations.rs` shows that no data
    // is read for that.
    let row = tensor(&[1.0; 2], &[1, 2]);
    let stat = tensor(&[1.0], &[1]);
    let bad = dir.save(
        "derived.safetensors",
        &[("a", &tensor(&A, &[2, 3])), ("b", &row), ("stat", &stat)],
    );
    fails(
        &WeightImporter::new(&bad).transpose(|name| name == "b"),
        &strict,
        "cannot import tensor `b`: persistence: shape mismatch: it is [2, 1]",
    );
    for (axis, lengths, expected) in [
        (-1, [1, 1], "shape mismatch: it is [1, 1]"),
        (-1, [1, 2], "split sizes sum to 3, but axis 1 has length 2"),
        (
            0,
            [usize::MAX, 1],
            "split sizes sum to more than usize::MAX",
        ),
        (2, [1, 1], "invalid axis 2"),
    ] {
        let split = WeightImporter::new(&bad).split(axis, move |name| {
            let names = ["b", "stat2"].into_iter().zip(lengths);
            (name == "b").then(|| names.map(|(name, n)| (name.to_owned(), n)).collect())
        });
        let options = LoadOptions::strict().allow_unexpected();
        fails(&split, &options, "cannot import tensor `b`");
        fails(&split, &options, expected);
    }

    // With a map the shape is only known once a tensor is made, and the first
    // bad one ends the load.
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let importer = WeightImporter::new(path).map(|_, t| {
        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        t.unsqueeze(0)
    });
    fails(&importer, &strict, "shape mismatch: it is [1, ");
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[test]
fn a_hostile_index_is_rejected() {
    let dir = Dir::new("index");
    sharded(&dir);
    // A real file outside the index's directory, so that only the name check
    // can be what rejects it.
    std::fs::create_dir(dir.join("sub")).unwrap();
    let with = |json: &str, expected: &str| {
        let path = dir.write("sub/index.json", json);
        fails(&WeightImporter::new(path), &LoadOptions::strict(), expected);
    };
    let absolute = dir.join("1.safetensors");
    for shard in [
        "../1.safetensors",
        "x/../../1.safetensors",
        "x/1.safetensors",
        "./1.safetensors",
        "..",
        ".",
        "",
        "..\\1.safetensors",
        "C:1.safetensors",
        absolute.to_str().unwrap(),
    ] {
        with(
            &serde_json::json!({ "weight_map": { "a": shard } }).to_string(),
            "is not a plain file name",
        );
    }
    with("[]", "no `weight_map`");
    with("{}", "no `weight_map`");
    with(r#"{"weight_map": {"a": 1}}"#, "does not map tensor names");
    with(r#"{"weight_map": {"a": "x", "a": "y"}}"#, "duplicate");
    with("{", "invalid safetensors JSON header");
    with(&"[".repeat(100_000), "nesting");
    with(r#"{"weight_map": {}}"#, "missing `a`, `b`, `stat`");

    let path = dir.write(
        "index.json",
        r#"{"weight_map": {"a": "1.safetensors", "c": "1.safetensors"}}"#,
    );
    fails(
        &WeightImporter::new(&path),
        &LoadOptions::strict(),
        "the index places tensor `c`",
    );
    let limits = Limits::defaults().with_max_metadata_bytes(16);
    fails(
        &WeightImporter::new(&path),
        &LoadOptions::strict().with_limits(limits),
        "file bytes",
    );
}
