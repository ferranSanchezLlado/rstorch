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
        let a = host.clone().cast_float(dtype).unwrap();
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

#[test]
fn float_narrowing_rounds_to_nearest() {
    let wide = [1.0 + f64::from(f32::EPSILON) * 0.75, 1e300, f64::NAN];
    let host = HostTensor::from_tensor(&Tensor::from_vec(wide.to_vec(), [3], &CPU).unwrap())
        .unwrap()
        .cast_float(DType::F32)
        .unwrap();
    let got = host.to_tensor(&CPU).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(got[..2], [1.0 + f32::EPSILON, f32::INFINITY]);
    assert!(got[2].is_nan());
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
    let mut model = model();
    let strict = LoadOptions::strict();
    let report = WeightImporter::new(&index)
        .load_into(&mut model, &strict)
        .unwrap();
    assert_eq!(report.loaded, ["a", "b", "stat"]);
    assert_eq!(values(&model, "a"), A);
    assert_eq!(values(&model, "stat"), [9.0]);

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

    // The same tensor in two shards has no single right value.
    dir.save(
        "1.safetensors",
        &[("a", &tensor(&A, &[2, 3])), ("b", &tensor(&[0.0; 2], &[2]))],
    );
    fails(&WeightImporter::new(&index), &strict, "both import as `b`");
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
