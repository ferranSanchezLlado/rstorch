//! Loading weights another library wrote into a crate [`Module`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::nn::{Module, ModuleExt};
use crate::persist::host_tensor::HostTensor;
use crate::persist::options::{Limits, LoadOptions, MissingPolicy, UnexpectedPolicy};
use crate::persist::replace_model_state;
use crate::persist::safetensors_io::{TensorFile, read_capped, reject_duplicate_json_keys};
use crate::tensor::Tensor;

/// What [`WeightImporter::load_into`] did, by path.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImportReport {
    /// Model paths that received a value from the file.
    pub loaded: Vec<String>,
    /// Model paths the file did not provide. They keep their current value.
    /// Always empty under [`MissingPolicy::Reject`].
    pub missing: Vec<String>,
    /// Tensors, named as the rules left them, that match no model path. They
    /// were not read. Always empty under [`UnexpectedPolicy::Reject`].
    pub unexpected: Vec<String>,
}

type MapFn<'a> = dyn Fn(&str, Tensor) -> Result<Tensor> + 'a;
type SplitFn<'a> = dyn Fn(&str) -> Option<Vec<(String, usize)>> + 'a;

enum Rule<'a> {
    Rename(Box<dyn Fn(&str) -> String + 'a>),
    Ignore(Box<dyn Fn(&str) -> bool + 'a>),
    Duplicate {
        from: String,
        to: String,
    },
    Map(Box<MapFn<'a>>),
    Split {
        axis: isize,
        pieces: Box<SplitFn<'a>>,
    },
}

/// Loads safetensors weights written by another library, such as `PyTorch` or
/// Hugging Face Transformers, into a [`Module`].
///
/// The importer holds a path and an ordered list of rules that turn the file's
/// tensors into the model's. Rules run in the order they were added, and each
/// one sees names as the rules before it left them. Nothing is read until
/// [`load_into`](WeightImporter::load_into).
///
/// Use [`load_checkpoint`](crate::persist::load_checkpoint) for files this
/// crate wrote.
///
/// # Files
///
/// The path is a `.safetensors` file, or the `.safetensors.index.json` of a
/// sharded set, recognized by its `.json` extension. Shards must sit next to
/// their index.
///
/// Only headers are read up front, and tensor data is then read one tensor at
/// a time. A tensor that is ignored or matches no model path is never decoded,
/// so it may have a dtype this crate does not support.
///
/// # Layouts
///
/// [`Linear`](crate::nn::Linear), [`Conv2d`](crate::nn::Conv2d),
/// [`Embedding`](crate::nn::Embedding) and the normalization layers store
/// their weights the way `PyTorch` does and need no transform.
/// `BatchNorm2d` in `PyTorch` also saves a `num_batches_tracked` counter,
/// which has no counterpart here and should be ignored.
///
/// # Examples
///
/// A GPT-2 style file stores linear weights transposed, fuses the query, key
/// and value projections, and omits the output weight because it is tied to the
/// embedding:
///
/// ```no_run
/// use rstorch::nn::Module;
/// use rstorch::persist::{LoadOptions, WeightImporter};
///
/// # fn load(model: &mut dyn Module, width: usize) -> rstorch::Result<()> {
/// let report = WeightImporter::new("model.safetensors")
///     .strip_prefix("transformer.")
///     .ignore(|name| name.ends_with(".attn.bias"))
///     .duplicate("wte.weight", "lm_head.weight")
///     .transpose(|name| name.contains(".c_") && name.ends_with(".weight"))
///     .split(0, |name| {
///         let (block, leaf) = name.split_once("c_attn.")?;
///         Some(
///             ["q_proj", "k_proj", "v_proj"]
///                 .map(|part| (format!("{block}{part}.{leaf}"), width))
///                 .to_vec(),
///         )
///     })
///     .cast_floats()
///     .load_into(model, &LoadOptions::strict())?;
/// println!("loaded {} tensors", report.loaded.len());
/// # Ok(())
/// # }
/// ```
#[must_use = "an importer does nothing until `load_into` is called"]
pub struct WeightImporter<'a> {
    path: PathBuf,
    rules: Vec<Rule<'a>>,
    cast_floats: bool,
}

impl std::fmt::Debug for WeightImporter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeightImporter")
            .field("path", &self.path)
            .field("rules", &self.rules.len())
            .field("cast_floats", &self.cast_floats)
            .finish()
    }
}

impl<'a> WeightImporter<'a> {
    /// An importer with no rules for the safetensors file or shard index at
    /// `path`. The file is not opened yet.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            rules: Vec::new(),
            cast_floats: false,
        }
    }

    fn rule(mut self, rule: Rule<'a>) -> Self {
        self.rules.push(rule);
        self
    }

    /// Rename every tensor to `rename(name)`. Return the name unchanged to
    /// leave a tensor alone.
    pub fn rename(self, rename: impl Fn(&str) -> String + 'a) -> Self {
        self.rule(Rule::Rename(Box::new(rename)))
    }

    /// Remove `prefix` from the names that start with it.
    pub fn strip_prefix(self, prefix: impl Into<String>) -> Self {
        let prefix = prefix.into();
        self.rename(move |name| name.strip_prefix(&prefix).unwrap_or(name).to_owned())
    }

    /// Drop every tensor whose name matches, without decoding it or reporting
    /// it as unexpected.
    pub fn ignore(self, matches: impl Fn(&str) -> bool + 'a) -> Self {
        self.rule(Rule::Ignore(Box::new(matches)))
    }

    /// Load the tensor named `from` under the name `to` as well, for a weight
    /// that the file stores once because it is tied but the model holds twice.
    ///
    /// The two model parameters are independent afterwards.
    pub fn duplicate(self, from: impl Into<String>, to: impl Into<String>) -> Self {
        self.rule(Rule::Duplicate {
            from: from.into(),
            to: to.into(),
        })
    }

    /// Replace every tensor with `map(name, tensor)`. Return the tensor
    /// unchanged to leave it alone.
    ///
    /// Tensors arrive on the CPU in the file's dtype and are moved to the
    /// model's device afterwards. The function runs once per loaded tensor, or
    /// once per piece when a later [`split`](WeightImporter::split) or
    /// [`duplicate`](WeightImporter::duplicate) produces several.
    pub fn map(self, map: impl Fn(&str, Tensor) -> Result<Tensor> + 'a) -> Self {
        self.rule(Rule::Map(Box::new(map)))
    }

    /// Swap the two axes of every tensor whose name matches. A matching tensor
    /// that is not rank 2 is an error.
    pub fn transpose(self, matches: impl Fn(&str) -> bool + 'a) -> Self {
        self.map(move |name, tensor| {
            if !matches(name) {
                return Ok(tensor);
            }
            if tensor.rank() != 2 {
                return Err(Error::rank_mismatch(
                    "WeightImporter::transpose",
                    2,
                    tensor.rank(),
                ));
            }
            tensor.transpose(0, 1)
        })
    }

    /// Cut tensors into consecutive named pieces along `axis`, which may be
    /// negative to count from the end.
    ///
    /// `pieces` returns the name and length of each piece, or `None` to leave
    /// a tensor whole. The lengths must add up to the axis length.
    pub fn split(
        self,
        axis: isize,
        pieces: impl Fn(&str) -> Option<Vec<(String, usize)>> + 'a,
    ) -> Self {
        self.rule(Rule::Split {
            axis,
            pieces: Box::new(pieces),
        })
    }

    /// Convert float tensors to the float dtype of the parameter or buffer
    /// they load into, after every other rule whatever the call order.
    ///
    /// Without this, a dtype difference is an error. Narrowing rounds to
    /// nearest, and values out of range become infinite. Conversions between
    /// floats and `I64` or `Bool` remain errors.
    pub fn cast_floats(mut self) -> Self {
        self.cast_floats = true;
        self
    }

    /// Read the file, apply the rules, and load the result into `model`.
    ///
    /// Names are resolved for the whole file or shard set first, so a missing
    /// or unexpected tensor is reported before any tensor data is read.
    /// `options.limits` bounds each file, and its record and total-byte limits
    /// also bound a sharded set as a whole.
    ///
    /// # Errors
    ///
    /// [`Error::Persistence`] if a file or index is malformed or exceeds the
    /// limits, a needed tensor has an unsupported dtype, a rule fails, two
    /// tensors end up with the same name, `options` rejects a missing or
    /// unexpected path, or a shape or dtype does not match the model.
    /// [`Error::Io`] if a file cannot be opened. Errors from walking the model or
    /// moving values to its device are returned as they are.
    ///
    /// The model is unchanged on any error.
    pub fn load_into<M: Module + ?Sized>(
        &self,
        model: &mut M,
        options: &LoadOptions,
    ) -> Result<ImportReport> {
        let current = model.state_dict()?;
        let (plan, report) = self.plan(&current.paths().collect(), options)?;

        let mut tensors = BTreeMap::new();
        for (path, routes) in plan {
            let mut file =
                TensorFile::open(&path, &options.limits).map_err(|e| at_path(&path, e))?;
            for (source, outputs) in routes {
                let mut run = || -> Result<()> {
                    let host = file.read(&source)?;
                    for output in &outputs {
                        let mut value = output.apply(&host)?;
                        if self.cast_floats {
                            value = value.cast_float(current[output.name.as_str()].dtype())?;
                        }
                        tensors.insert(output.name.clone(), value);
                    }
                    Ok(())
                };
                run().map_err(|e| {
                    Error::persistence_with(format!("cannot import tensor `{source}`"), e)
                })?;
            }
        }
        replace_model_state(model, &current, tensors, options)?;
        Ok(report)
    }

    /// Decide from names alone which tensors to read from which file and what
    /// to do to them, enforcing the path policies.
    fn plan(
        &self,
        expected: &BTreeSet<&str>,
        options: &LoadOptions,
    ) -> Result<(Plan<'_>, ImportReport)> {
        let limits = &options.limits;
        let mut plan = Vec::new();
        let mut sources = BTreeMap::<String, String>::new();
        let (mut records, mut bytes) = (0u64, 0u64);

        for (path, listed) in self.files(limits)? {
            let file = TensorFile::open(&path, limits).map_err(|e| at_path(&path, e))?;
            let names = file.names();
            let present: BTreeSet<&str> = names.iter().map(String::as_str).collect();
            if let Some(absent) = listed.iter().find(|name| !present.contains(name.as_str())) {
                return Err(Error::persistence(format!(
                    "the index places tensor `{absent}` in {}, which does not contain it",
                    path.display()
                )));
            }
            records += names.len() as u64;
            Limits::check("record count", records, limits.max_records)?;
            bytes = bytes.saturating_add(file.data_len());
            Limits::check("total bytes", bytes, limits.max_total_bytes)?;

            let mut routes = Vec::new();
            for source in names {
                let mut outputs = self.route(&source)?;
                for output in &outputs {
                    if let Some(other) = sources.insert(output.name.clone(), source.clone()) {
                        return Err(Error::persistence(format!(
                            "tensors `{other}` and `{source}` both import as `{}`",
                            output.name
                        )));
                    }
                }
                outputs.retain(|output| expected.contains(output.name.as_str()));
                if !outputs.is_empty() {
                    routes.push((source, outputs));
                }
            }
            if !routes.is_empty() {
                plan.push((path, routes));
            }
        }

        let (loaded, unexpected): (Vec<_>, Vec<_>) = sources
            .into_keys()
            .partition(|name| expected.contains(name.as_str()));
        let missing: Vec<String> = expected
            .iter()
            .filter(|path| {
                loaded
                    .binary_search_by(|name| name.as_str().cmp(path))
                    .is_err()
            })
            .map(|path| (*path).to_owned())
            .collect();

        // Both lists go in one message: a wrong rename shows up as a missing
        // path and an unexpected one, and seeing the pair is what explains it.
        let mut problems = Vec::new();
        match options.missing {
            MissingPolicy::Reject if !missing.is_empty() => {
                problems.push(format!("missing {}", summarize(&missing)));
            }
            MissingPolicy::Reject | MissingPolicy::Allow => {}
        }
        match options.unexpected {
            UnexpectedPolicy::Reject if !unexpected.is_empty() => {
                problems.push(format!("unexpected {}", summarize(&unexpected)));
            }
            UnexpectedPolicy::Reject | UnexpectedPolicy::Allow => {}
        }
        if !problems.is_empty() {
            return Err(Error::persistence(format!(
                "{} does not match the model: {}",
                self.path.display(),
                problems.join("; ")
            )));
        }
        Ok((
            plan,
            ImportReport {
                loaded,
                missing,
                unexpected,
            },
        ))
    }

    /// The files to read, each with the tensors the index says it holds.
    fn files(&self, limits: &Limits) -> Result<BTreeMap<PathBuf, Vec<String>>> {
        if self.path.extension().is_none_or(|ext| ext != "json") {
            return Ok(BTreeMap::from([(self.path.clone(), Vec::new())]));
        }
        let shards = read_index(&self.path, limits).map_err(|e| at_path(&self.path, e))?;
        let dir = self.path.parent().unwrap_or(Path::new(""));
        Ok(shards
            .into_iter()
            .map(|(shard, names)| (dir.join(shard), names))
            .collect())
    }

    /// Run the rules over one tensor name, recording what must happen to the
    /// data so that tensors nothing asks for are never read.
    fn route(&self, source: &str) -> Result<Vec<Output<'_>>> {
        let mut outputs = vec![Output {
            name: source.to_owned(),
            steps: Vec::new(),
        }];
        for rule in &self.rules {
            match rule {
                Rule::Rename(rename) => {
                    for output in &mut outputs {
                        output.name = rename(&output.name);
                    }
                }
                Rule::Ignore(matches) => outputs.retain(|output| !matches(&output.name)),
                Rule::Duplicate { from, to } => {
                    if let Some(output) = outputs.iter().find(|output| output.name == *from) {
                        let steps = output.steps.clone();
                        outputs.push(Output {
                            name: to.clone(),
                            steps,
                        });
                    }
                }
                Rule::Map(map) => {
                    for output in &mut outputs {
                        output.steps.push(Step::Map {
                            map: map.as_ref(),
                            name: output.name.clone(),
                        });
                    }
                }
                Rule::Split { axis, pieces } => {
                    let mut split = Vec::with_capacity(outputs.len());
                    for output in outputs {
                        let Some(pieces) = pieces(&output.name) else {
                            split.push(output);
                            continue;
                        };
                        if pieces.is_empty() {
                            return Err(Error::persistence(format!(
                                "the split rule returned no pieces for tensor `{}`; \
                                 use `ignore` to drop it",
                                output.name
                            )));
                        }
                        let sizes: Vec<usize> = pieces.iter().map(|(_, size)| *size).collect();
                        for (index, (name, _)) in pieces.into_iter().enumerate() {
                            let mut steps = output.steps.clone();
                            steps.push(Step::Piece {
                                axis: *axis,
                                sizes: sizes.clone(),
                                index,
                            });
                            split.push(Output { name, steps });
                        }
                    }
                    outputs = split;
                }
            }
        }
        Ok(outputs)
    }
}

/// The files that hold something the model needs, and what to take from each.
type Plan<'r> = Vec<(PathBuf, Vec<Route<'r>>)>;

/// One tensor in a file and the model values made from it.
type Route<'r> = (String, Vec<Output<'r>>);

/// One value derived from a source tensor: its final name and how to get it.
struct Output<'r> {
    name: String,
    steps: Vec<Step<'r>>,
}

#[derive(Clone)]
enum Step<'r> {
    Map {
        map: &'r MapFn<'r>,
        /// The name at the point in the rule order where the map was added.
        name: String,
    },
    Piece {
        axis: isize,
        sizes: Vec<usize>,
        index: usize,
    },
}

impl Output<'_> {
    fn apply(&self, source: &HostTensor) -> Result<HostTensor> {
        if self.steps.is_empty() {
            return Ok(source.clone());
        }
        let mut tensor = source.to_tensor(&Device::Cpu)?;
        for step in &self.steps {
            tensor = match step {
                Step::Map { map, name } => map(name, tensor)?,
                Step::Piece { axis, sizes, index } => {
                    tensor.split(sizes, *axis)?.swap_remove(*index)
                }
            };
        }
        HostTensor::from_tensor(&tensor)
    }
}

/// Parse a shard index into the tensors listed for each shard file.
fn read_index(path: &Path, limits: &Limits) -> Result<BTreeMap<String, Vec<String>>> {
    let json = read_capped(path, limits.max_metadata_bytes)?;
    reject_duplicate_json_keys(&json)?;
    let mut index: serde_json::Value =
        serde_json::from_slice(&json).map_err(|e| Error::persistence_with("not JSON", e))?;
    let weight_map = index
        .get_mut("weight_map")
        .map(serde_json::Value::take)
        .ok_or_else(|| Error::persistence("no `weight_map` object"))?;
    let weight_map: BTreeMap<String, String> = serde_json::from_value(weight_map).map_err(|e| {
        Error::persistence_with("`weight_map` does not map tensor names to file names", e)
    })?;
    Limits::check("record count", weight_map.len() as u64, limits.max_records)?;

    let mut shards = BTreeMap::<String, Vec<String>>::new();
    for (name, shard) in weight_map {
        // The index is untrusted, so it may only name its own siblings. `\`
        // and `:` are path syntax on Windows only, but a portable file name
        // contains neither.
        let mut components = Path::new(&shard).components();
        let plain = matches!(
            (components.next(), components.next()),
            (Some(Component::Normal(file)), None) if file == shard.as_str()
        );
        if !plain || shard.contains(['\\', ':']) {
            return Err(Error::persistence(format!(
                "shard {shard:?} is not a plain file name"
            )));
        }
        shards.entry(shard).or_default().push(name);
    }
    Ok(shards)
}

/// Say which file `e` is about: a sharded load touches several, and neither
/// an I/O error nor a header error names its own.
fn at_path(path: &Path, e: Error) -> Error {
    match e {
        Error::Io(e) => std::io::Error::new(e.kind(), format!("{}: {e}", path.display())).into(),
        e => Error::persistence_with(format!("cannot read {}", path.display()), e),
    }
}

/// The first few names and the count of the rest, so that pointing an importer at the
/// wrong model does not print thousands of them.
fn summarize(names: &[String]) -> String {
    const SHOWN: usize = 8;
    let mut text = names
        .iter()
        .take(SHOWN)
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>()
        .join(", ");
    if names.len() > SHOWN {
        text.push_str(&format!(" and {} more", names.len() - SHOWN));
    }
    text
}

#[cfg(test)]
mod tests;
