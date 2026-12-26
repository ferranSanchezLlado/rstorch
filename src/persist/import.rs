//! Loading weights another library wrote into a crate [`Module`].

use std::collections::{BTreeMap, BTreeSet};
use std::iter::repeat_n;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};

use safetensors::tensor::TensorInfo;

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::nn::{Module, ModuleExt, StateDict};
use crate::persist::host_tensor::{HostTensor, from_st_dtype};
use crate::persist::options::{Limits, LoadOptions, MissingPolicy, UnexpectedPolicy};
use crate::persist::replace_model_state;
use crate::persist::safetensors_io::{TensorFile, read_capped, reject_duplicate_json_keys};
use crate::shape::Shape;
use crate::tensor::Tensor;
use crate::tensor::ops::shape::split_axis;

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

// `Send + Sync`, like every closure the crate stores, so that an importer can
// move to a loading thread.
type MapFn<'a> = dyn Fn(&str, Tensor) -> Result<Tensor> + Send + Sync + 'a;
type SplitFn<'a> = dyn Fn(&str) -> Option<Vec<(String, usize)>> + Send + Sync + 'a;

enum Rule<'a> {
    Rename(Box<dyn Fn(&str) -> String + Send + Sync + 'a>),
    Ignore(Box<dyn Fn(&str) -> bool + Send + Sync + 'a>),
    Duplicate {
        from: String,
        to: String,
    },
    Map(Box<MapFn<'a>>),
    Transpose(Box<dyn Fn(&str) -> bool + Send + Sync + 'a>),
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
/// one sees names as the rules before it left them. Two tensors that end up
/// with the same name are an error even if the model has no such path; use
/// [`ignore`](WeightImporter::ignore) to drop one. Nothing is read until
/// [`load_into`](WeightImporter::load_into).
///
/// Use [`load_checkpoint`](crate::persist::load_checkpoint) for files this
/// crate wrote.
///
/// # Files
///
/// The path is a `.safetensors` file, or the `.safetensors.index.json` of a
/// sharded set, recognized by its `.json` extension. Shards must sit next to
/// their index. The index decides what the set contains: a tensor that is in a
/// shard but not in the index is skipped and not reported.
///
/// Only headers are read up front, and tensor data is then read one tensor at
/// a time. A tensor that is ignored or matches no model path is never decoded,
/// so it may have a dtype this crate has no [`DType`] for, such as `U8` or
/// `I32`. The dtype must still be one that the `safetensors` library knows,
/// because a header with any other does not parse.
///
/// Until they are moved to the model's device all together, the loaded values
/// are held in memory. The most that is needed on top is one more copy of the
/// largest tensor, or two if a rule transposes, splits or maps it. What a `map`
/// closure allocates besides its result is not counted, and a tensor that
/// [`duplicate`](WeightImporter::duplicate) sends through several different
/// rules is held until the last of them.
///
/// # When closures run
///
/// Everything that decides on names is settled first: the closures of
/// [`rename`](WeightImporter::rename), [`ignore`](WeightImporter::ignore),
/// [`transpose`](WeightImporter::transpose) and
/// [`split`](WeightImporter::split) run in the order of the rules, on the names
/// in the file headers alone, before any tensor data is read. Closures of
/// [`map`](WeightImporter::map) run afterwards, when the tensors they are for
/// are read. So a name closure never sees an effect of a `map` closure, even of
/// one that an earlier rule added.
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

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<WeightImporter<'static>>();
};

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
    pub fn rename(self, rename: impl Fn(&str) -> String + Send + Sync + 'a) -> Self {
        self.rule(Rule::Rename(Box::new(rename)))
    }

    /// Remove `prefix` from the names that start with it.
    pub fn strip_prefix(self, prefix: impl Into<String>) -> Self {
        let prefix = prefix.into();
        self.rename(move |name| name.strip_prefix(&prefix).unwrap_or(name).to_owned())
    }

    /// Drop every tensor whose name matches, without decoding it or reporting
    /// it as unexpected.
    pub fn ignore(self, matches: impl Fn(&str) -> bool + Send + Sync + 'a) -> Self {
        self.rule(Rule::Ignore(Box::new(matches)))
    }

    /// Load the tensor named `from` under the name `to` as well, for a weight
    /// that the file stores once because it is tied but the model holds twice.
    /// The two model parameters are independent afterwards.
    ///
    /// If a tensor named `to` already exists at this point in the rule order,
    /// it wins and this rule does nothing, so one set of rules serves files
    /// with and without the second copy. The rule also does nothing if there is
    /// no `from`; `to` is then reported as missing like any other path.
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
    /// model's device afterwards. The function runs once for each tensor that
    /// exists at this point in the rule order, however many model paths later
    /// rules make from it, and not at all for a tensor nothing in the model
    /// needs. Of the maps of one tensor, that of an earlier rule runs first; the
    /// order between tensors is unspecified. All closures that work on names
    /// have run by then.
    pub fn map(self, map: impl Fn(&str, Tensor) -> Result<Tensor> + Send + Sync + 'a) -> Self {
        self.rule(Rule::Map(Box::new(map)))
    }

    /// Swap the two axes of every tensor whose name matches. A matching tensor
    /// that is not rank 2 is an error.
    pub fn transpose(self, matches: impl Fn(&str) -> bool + Send + Sync + 'a) -> Self {
        self.rule(Rule::Transpose(Box::new(matches)))
    }

    /// Cut tensors into consecutive named pieces along `axis`, which may be
    /// negative to count from the end.
    ///
    /// `pieces` returns the name and length of each piece, or `None` to leave
    /// a tensor whole. The lengths must add up to the axis length.
    pub fn split(
        self,
        axis: isize,
        pieces: impl Fn(&str) -> Option<Vec<(String, usize)>> + Send + Sync + 'a,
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
    /// or unexpected tensor is reported before any tensor data is read, and so
    /// is a shape or dtype that does not match the model, or a shape that a
    /// transpose or a split does not fit. Only what comes out of a
    /// [`map`](WeightImporter::map) is checked as each tensor is made.
    ///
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
        let (plan, report) = self.plan(&current, options)?;

        let mut loader = Loader {
            nodes: &plan.nodes,
            current: &current,
            cast_floats: self.cast_floats,
            tensors: BTreeMap::new(),
        };
        // Everything the headers can rule out, before any data is read.
        for (id, node) in plan.nodes.iter().enumerate() {
            if !node.is_needed() {
                continue;
            }
            let source = &plan.sources[root(&plan.nodes, id)];
            from_st_dtype(source.info.dtype)
                .and_then(|dtype| match plan.dims(id)? {
                    Some(dims) => loader.check_all(&node.outputs, dtype, &dims),
                    None => Ok(()),
                })
                .map_err(|e| source.blame(e))?;
        }
        for (path, ids) in &plan.files {
            let mut needed = ids
                .clone()
                .filter(|&id| plan.nodes[id].is_needed())
                .peekable();
            if needed.peek().is_none() {
                continue;
            }
            let mut file = TensorFile::open(path, &options.limits).map_err(|e| at_path(path, e))?;
            for id in needed {
                let source = &plan.sources[id];
                file.read(&source.name)
                    .and_then(|host| loader.load(id, host))
                    .map_err(|e| source.blame(e))?;
            }
        }
        let tensors = loader.tensors;
        replace_model_state(model, &current, tensors, options)?;
        Ok(report)
    }

    /// The dtype and shape of every tensor the rules make, by name, from the
    /// headers alone. For a caller without `map` rules that has to know them
    /// before it builds a model.
    pub(crate) fn schema(&self, limits: &Limits) -> Result<BTreeMap<String, (DType, Vec<usize>)>> {
        let plan = self.resolve(limits)?;
        let describe = |id: usize| {
            let dtype = from_st_dtype(plan.sources[root(&plan.nodes, id)].info.dtype)?;
            let dims = plan.dims(id)?;
            let dims = dims.ok_or_else(|| Error::persistence("its shape depends on a map"))?;
            Ok((dtype, dims))
        };
        let entry = |(name, &id): (&String, &usize)| match describe(id) {
            Ok(described) => Ok((name.clone(), described)),
            Err(e) => Err(plan.sources[root(&plan.nodes, id)].blame(e)),
        };
        plan.names.iter().map(entry).collect()
    }

    /// Whether the tensors that end up as `a` and `b`, which no rule may do
    /// more to than rename, load into an `F32` model as equal values. They are
    /// compared a piece at a time, so their size does not matter.
    pub(crate) fn same_f32_values(&self, a: &str, b: &str, limits: &Limits) -> Result<bool> {
        const PIECE: usize = 1 << 16;
        let plan = self.resolve(limits)?;
        let open = |name: &str| {
            let id = plan.names.get(name).filter(|id| **id < plan.sources.len());
            let &id = id.ok_or_else(|| {
                Error::persistence(format!("no tensor in the file is `{name}` as it is"))
            })?;
            let mut files = plan.files.iter();
            let (path, _) = files
                .find(|(_, ids)| ids.contains(&id))
                .expect("every source is in a file");
            let file = TensorFile::open(path, limits).map_err(|e| at_path(path, e))?;
            Ok::<_, Error>((file, &plan.sources[id]))
        };
        let ((mut a_file, a), (mut b_file, b)) = (open(a)?, open(b)?);
        if a.info.shape != b.info.shape {
            return Ok(false);
        }
        let read = |file: &mut TensorFile, source: &Source, range| {
            file.read_elements(&source.name, range)
                .and_then(|host| host.cast_float(DType::F32))
                .map_err(|e| source.blame(e))
        };
        fn values(host: &HostTensor) -> impl Iterator<Item = f32> {
            let elements = host.bytes().as_chunks::<4>().0;
            elements.iter().map(|&bytes| f32::from_le_bytes(bytes))
        }
        let count: usize = a.info.shape.iter().product();
        for start in (0..count).step_by(PIECE) {
            let range = start..count.min(start + PIECE);
            let a = read(&mut a_file, a, range.clone())?;
            let b = read(&mut b_file, b, range)?;
            if !values(&a).eq(values(&b)) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Run the rules over the names in the headers.
    fn resolve(&self, limits: &Limits) -> Result<Plan<'_>> {
        let (files, sources) = self.sources(limits)?;
        let mut nodes: Vec<Node<'_>> = sources
            .iter()
            .map(|_| Node::new(None, Step::Source))
            .collect();
        let mut live: Vec<(String, usize)> = sources
            .iter()
            .enumerate()
            .map(|(id, source)| (source.name.clone(), id))
            .collect();
        for rule in &self.rules {
            live = rule.apply(live, &mut nodes)?;
        }

        let mut names = BTreeMap::<String, usize>::new();
        for (name, id) in live {
            if let Some(&other) = names.get(&name) {
                return Err(Error::persistence(format!(
                    "tensors `{}` and `{}` both import as `{name}`",
                    sources[root(&nodes, other)].name,
                    sources[root(&nodes, id)].name,
                )));
            }
            names.insert(name, id);
        }
        Ok(Plan {
            files,
            sources,
            nodes,
            names,
        })
    }

    /// Decide which tensors to read and what to do to them, enforcing the path
    /// policies.
    fn plan(&self, current: &StateDict, options: &LoadOptions) -> Result<(Plan<'_>, ImportReport)> {
        let mut plan = self.resolve(&options.limits)?;
        let missing: Vec<String> = current
            .paths()
            .filter(|path| !plan.names.contains_key(*path))
            .map(str::to_owned)
            .collect();
        let (mut loaded, mut unexpected) = (Vec::new(), Vec::new());
        for (name, &id) in &plan.names {
            if current.contains_key(name) {
                need(&mut plan.nodes, id, name);
                loaded.push(name.clone());
            } else {
                unexpected.push(name.clone());
            }
        }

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

    /// Read every header: the tensors to import, and which file holds which.
    fn sources(&self, limits: &Limits) -> Result<(Files, Vec<Source>)> {
        let mut files = Vec::new();
        let mut sources = Vec::new();
        let (mut records, mut bytes) = (0u64, 0u64);
        for (path, listed) in self.files(limits)? {
            let file = TensorFile::open(&path, limits).map_err(|e| at_path(&path, e))?;
            let mut present = file.tensors();
            records += present.len() as u64;
            Limits::check("record count", records, limits.max_records)?;
            bytes = bytes.saturating_add(file.data_len());
            Limits::check("total bytes", bytes, limits.max_total_bytes)?;

            if let Some(mut listed) = listed {
                present.retain(|(name, _)| listed.remove(name));
                if let Some(absent) = listed.first() {
                    return Err(Error::persistence(format!(
                        "the index places tensor `{absent}` in {}, which does not contain it",
                        path.display()
                    )));
                }
            }
            let start = sources.len();
            sources.extend(
                present
                    .into_iter()
                    .map(|(name, info)| Source { name, info }),
            );
            files.push((path, start..sources.len()));
        }
        Ok((files, sources))
    }

    /// The files to open, each with the tensors the index assigns to it.
    /// Without an index there is one file and everything in it counts.
    fn files(&self, limits: &Limits) -> Result<Vec<(PathBuf, Option<BTreeSet<String>>)>> {
        if self.path.extension().is_none_or(|ext| ext != "json") {
            return Ok(vec![(self.path.clone(), None)]);
        }
        let shards = read_index(&self.path, limits).map_err(|e| at_path(&self.path, e))?;
        let dir = self.path.parent().unwrap_or(Path::new(""));
        Ok(shards
            .into_iter()
            .map(|(shard, names)| (dir.join(shard), Some(names)))
            .collect())
    }
}

/// Each file with the range of [`Plan::sources`] it holds.
type Files = Vec<(PathBuf, Range<usize>)>;

/// Which tensors to read, and the tree of tensors to derive from each.
struct Plan<'r> {
    files: Files,
    sources: Vec<Source>,
    /// The first `sources.len()` nodes are the sources, in the same order.
    nodes: Vec<Node<'r>>,
    /// The nodes that the rules leave, by the names they end up with.
    names: BTreeMap<String, usize>,
}

impl Plan<'_> {
    /// The shape of node `id`, or `None` if only running a [`Step::Map`] tells.
    /// A step that the shape before it does not allow is an error.
    fn dims(&self, id: usize) -> Result<Option<Vec<usize>>> {
        let node = &self.nodes[id];
        let Some(parent) = node.parent else {
            return Ok(Some(self.sources[id].info.shape.clone()));
        };
        let Some(mut dims) = self.dims(parent)? else {
            return Ok(None);
        };
        match &node.step {
            Step::Source => {}
            Step::Map { .. } => return Ok(None),
            Step::Transpose => {
                check_transpose(&dims)?;
                dims.swap(0, 1);
            }
            Step::Piece { axis, sizes, index } => {
                let axis = split_axis("split", &Shape::from(&dims[..]), sizes, *axis)?;
                dims[axis] = sizes[*index];
            }
        }
        Ok(Some(dims))
    }
}

fn check_transpose(dims: &[usize]) -> Result<()> {
    if dims.len() != 2 {
        let op = "WeightImporter::transpose";
        return Err(Error::rank_mismatch(op, 2, dims.len()));
    }
    Ok(())
}

/// A tensor as a file's header describes it.
struct Source {
    name: String,
    info: TensorInfo,
}

impl Source {
    fn blame(&self, e: Error) -> Error {
        Error::persistence_with(format!("cannot import tensor `{}`", self.name), e)
    }
}

/// One distinct tensor: a source, or a parent node put through one step.
struct Node<'r> {
    parent: Option<usize>,
    step: Step<'r>,
    /// Nodes made from this one that lead to a model path.
    children: Vec<usize>,
    /// Model paths that take this tensor as it is.
    outputs: Vec<String>,
}

enum Step<'r> {
    Source,
    Map {
        map: &'r MapFn<'r>,
        /// The name at the point in the rule order where the map was added.
        name: String,
    },
    Transpose,
    Piece {
        axis: isize,
        sizes: Vec<usize>,
        index: usize,
    },
}

impl<'r> Node<'r> {
    fn new(parent: Option<usize>, step: Step<'r>) -> Self {
        Self {
            parent,
            step,
            children: Vec::new(),
            outputs: Vec::new(),
        }
    }

    fn is_needed(&self) -> bool {
        !(self.children.is_empty() && self.outputs.is_empty())
    }
}

/// The source that node `id` derives from.
fn root(nodes: &[Node<'_>], mut id: usize) -> usize {
    while let Some(parent) = nodes[id].parent {
        id = parent;
    }
    id
}

/// Mark node `id` as the value of model path `output`, linking it to its
/// source so that loading walks only what the model needs.
fn need(nodes: &mut [Node<'_>], mut id: usize, output: &str) {
    let mut linked = nodes[id].is_needed();
    nodes[id].outputs.push(output.to_owned());
    while !linked && let Some(parent) = nodes[id].parent {
        linked = nodes[parent].is_needed();
        nodes[parent].children.push(id);
        id = parent;
    }
}

impl Rule<'_> {
    /// Apply the rule to the names of all live tensors, adding a node for each
    /// new tensor it will have to compute.
    fn apply<'r>(
        &'r self,
        mut live: Vec<(String, usize)>,
        nodes: &mut Vec<Node<'r>>,
    ) -> Result<Vec<(String, usize)>> {
        let mut derive = |parent: usize, step| {
            nodes.push(Node::new(Some(parent), step));
            nodes.len() - 1
        };
        match self {
            Rule::Rename(rename) => {
                for (name, _) in &mut live {
                    *name = rename(name);
                }
            }
            Rule::Ignore(matches) => live.retain(|(name, _)| !matches(name)),
            Rule::Duplicate { from, to } => {
                if !live.iter().any(|(name, _)| name == to)
                    && let Some(&(_, id)) = live.iter().find(|(name, _)| name == from)
                {
                    live.push((to.clone(), id));
                }
            }
            Rule::Map(map) => {
                for (name, id) in &mut live {
                    let step = Step::Map {
                        map: map.as_ref(),
                        name: name.clone(),
                    };
                    *id = derive(*id, step);
                }
            }
            Rule::Transpose(matches) => {
                for (name, id) in &mut live {
                    if matches(name) {
                        *id = derive(*id, Step::Transpose);
                    }
                }
            }
            Rule::Split { axis, pieces } => {
                let mut split = Vec::with_capacity(live.len());
                for (name, id) in live {
                    let Some(pieces) = pieces(&name) else {
                        split.push((name, id));
                        continue;
                    };
                    if pieces.is_empty() {
                        return Err(Error::persistence(format!(
                            "the split rule returned no pieces for tensor `{name}`; \
                             use `ignore` to drop it"
                        )));
                    }
                    let sizes: Vec<usize> = pieces.iter().map(|(_, size)| *size).collect();
                    for (index, (name, _)) in pieces.into_iter().enumerate() {
                        let step = Step::Piece {
                            axis: *axis,
                            sizes: sizes.clone(),
                            index,
                        };
                        split.push((name, derive(id, step)));
                    }
                }
                live = split;
            }
        }
        Ok(live)
    }
}

/// Turns source tensors into the values of model paths.
struct Loader<'p, 'r> {
    nodes: &'p [Node<'r>],
    current: &'p StateDict,
    cast_floats: bool,
    tensors: BTreeMap<String, HostTensor>,
}

impl Loader<'_, '_> {
    /// Check a value against all the model paths that take it.
    fn check_all(&self, outputs: &[String], dtype: DType, dims: &[usize]) -> Result<()> {
        outputs
            .iter()
            .try_for_each(|output| self.check(output, dtype, dims))
    }

    fn check(&self, output: &str, dtype: DType, dims: &[usize]) -> Result<()> {
        let target = &self.current[output];
        let expected = target.dtype();
        let floats = dtype.is_float() && expected.is_float();
        if dtype != expected && !(self.cast_floats && floats) {
            let hint = if floats {
                "; convert it with `cast_floats`"
            } else {
                ""
            };
            return Err(Error::persistence(format!(
                "dtype mismatch: it is {dtype}, but `{output}` in the model is {expected}{hint}"
            )));
        }
        if dims != target.dims() {
            return Err(Error::persistence(format!(
                "shape mismatch: it is {dims:?}, but `{output}` in the model is {:?}",
                target.dims()
            )));
        }
        Ok(())
    }

    /// Store every value made from source `id`, whose data is `host`.
    ///
    /// What is held at once matters here, because one weight can be most of a
    /// model: a tensor no rule touches is moved into place without a copy.
    fn load(&mut self, id: usize, host: HostTensor) -> Result<()> {
        if self.nodes[id].children.is_empty() {
            return self.store(id, host);
        }
        let tensor = host.to_tensor(&Device::Cpu)?;
        self.store(id, host)?;
        self.derive_children(id, tensor)
    }

    /// Run the steps that start from node `id`, whose value is `tensor`. The
    /// last of them takes it over, so that a chain of maps does not hold every
    /// value it went through.
    fn derive_children(&mut self, id: usize, tensor: Tensor) -> Result<()> {
        let nodes = self.nodes;
        let children = &nodes[id].children;
        for (&child, tensor) in children.iter().zip(repeat_n(tensor, children.len())) {
            let node = &nodes[child];
            let tensor = match &node.step {
                Step::Source => tensor,
                Step::Map { map, name } => map(name, tensor)?,
                Step::Transpose => {
                    check_transpose(tensor.dims())?;
                    tensor.transpose(0, 1)?
                }
                Step::Piece { axis, sizes, index } => {
                    tensor.split(sizes, *axis)?.swap_remove(*index)
                }
            };
            if !node.outputs.is_empty() {
                self.store(child, HostTensor::from_tensor(&tensor)?)?;
            }
            self.derive_children(child, tensor)?;
        }
        Ok(())
    }

    /// Store `value` for every model path that takes node `id` as it is.
    fn store(&mut self, id: usize, value: HostTensor) -> Result<()> {
        let outputs = &self.nodes[id].outputs;
        self.check_all(outputs, value.dtype(), value.dims())?;
        // The last repetition is `value` itself, not a clone.
        for (output, value) in outputs.iter().zip(repeat_n(value, outputs.len())) {
            // The dtypes can only differ here if `cast_floats` allowed it.
            let dtype = self.current[output.as_str()].dtype();
            let value = if value.dtype() == dtype {
                value
            } else {
                value.cast_float(dtype)?
            };
            self.tensors.insert(output.clone(), value);
        }
        Ok(())
    }
}

/// Parse a shard index into the tensors listed for each shard file.
fn read_index(path: &Path, limits: &Limits) -> Result<BTreeMap<String, BTreeSet<String>>> {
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

    let mut shards = BTreeMap::<String, BTreeSet<String>>::new();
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
        shards.entry(shard).or_default().insert(name);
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

/// The first few names and the count of the rest, so that pointing an importer
/// at the wrong model does not print thousands of them.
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
