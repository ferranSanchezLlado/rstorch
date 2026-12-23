# Changelog

This project is a rewrite of the 0.x crate. The 0.x releases remain available
on [crates.io](https://crates.io/crates/rstorch), but they do not share this API.

## Unreleased

### Added

- `persist::WeightImporter` loads safetensors weights written by PyTorch or
  Hugging Face libraries, from one file or a sharded set, into any `Module`.
  Ordered rules rename, ignore, duplicate, transpose, split, or map tensors,
  and float casting is opt-in. A failed import leaves the model unchanged.
- `HostTensor::from_tensor` and `HostTensor::to_tensor` convert between live
  tensors and their persisted form.
- `Tensor::into_backward` runs backward while consuming the loss, so each saved
  activation is freed as soon as its op is differentiated instead of living
  through the optimizer step.
- `Tensor::with_gradient` attaches a hand-written backward rule to a value, for
  straight-through estimators, gradient reversal and similar. The rule receives
  a `BackwardCtx` that says which inputs need a gradient, and what it returns is
  checked against those inputs.
- `Tensor::backward_with` and `Tensor::into_backward_with` take
  `BackwardOptions`: `with_cotangent` starts the backward pass from a given
  tensor instead of ones, and `with_anomaly_detection` stops at the first NaN or
  infinite gradient with an `Error::NonFiniteGrad` that names the op.
- `Grads::all_finite` reports whether a step diverged, with one device read per
  device and accumulation dtype the gradients span.
- `pow`, `prod`, `sign`, `recip`, `floor`, `ceil`, `round`, `erf`, `sort`, and
  `topk` run on Metal, with the CPU's answers for NaN, signed zeros, rounding
  ties, and equal keys.

### Changed

- Loading a model checkpoint makes one fewer copy of every tensor.
- Backward computes only the gradients that are used. An op with an untraced
  input (the data entering the first layer, a frozen weight) no longer runs the
  kernel for that input's gradient, nor keeps alive an operand only that
  gradient would read. Ops with no traced input build no backward state at all.
- `Grads::norm` and `Grads::clip_norm` accept gradients spread over several
  devices, which used to be a device-mismatch error.
- Metal accumulates `index_select` and `gather` gradients with one atomic add
  per source element instead of scanning every index per output, for every
  dtype and layout. When an index repeats, the last bits of a float sum can now
  differ between runs on Metal, as they already could on CUDA.
- Metal matmul uses `simdgroup` matrices on Apple silicon, about 3x faster than
  before at 1024x1024, and treats `[B, S, D] @ [D, E]` as one product. With the
  other changes here, a small transformer's training step is 8-11x faster on an
  M4 Pro. Other GPUs keep the previous 16x16 tiled kernel.
- Strided and broadcast elementwise kernels on Metal are about 4-6x faster.

### Fixed

- A model load that allows missing paths no longer rewrites the leaves the
  checkpoint omits, and a rolled-back load restores buffers with their autograd
  history. Both used to detach traced buffers.
- `DecoderTransformer::load_checkpoint` checks the stored configuration against
  the tensors in the file before it builds the model. A corrupt or hostile
  configuration is now an `Error::Persistence`; it used to panic or abort the
  process on an oversized allocation. Tensors the configuration does not account
  for are refused at the same point.
- `DecoderTransformer::load_checkpoint` restores a model in the float dtype its
  tensors were saved in instead of accepting only `f32`. A dtype the device
  cannot store is an `Error::Persistence` naming both.
- A shape such as `[usize::MAX, 2, 0]` is refused like `[0, usize::MAX, 2]`
  instead of panicking. Empty shapes whose non-zero axes alone overflow
  `usize`, such as `[usize::MAX, 0, 2]`, were accepted by constructors and are
  now refused as well; reductions over them already panicked.
- `Tensor::zeros`, `ones`, `full`, `arange`, `rand`, and `randn`, and
  `nn::Linear::new`, return `Error::Backend` when the host cannot allocate the
  requested size instead of aborting the process.
- An optimizer step evaluates each group predicate and override once per
  parameter and applies exactly the values it validated. A module whose
  `visit_mut` reports a parameter under a different path than `visit` is
  rejected before anything is updated, and one whose `visit_mut` changes while
  the update runs is an error instead of a silent partial step.
- An `Sgd` momentum too small for the accumulation dtype counts as zero
  everywhere. It used to fail the step with an `Error::Backend` after earlier
  parameters had already been updated.
- The `testing` feature no longer installs a global allocator, so it can be
  enabled in a binary that already has one. Binaries that want allocation
  counts install `testing::CountingAllocator` themselves, and its live-byte
  count is now exact under concurrent reallocation.
- Dropping a deferred (`lazy`) chain releases the layout of every node. It used
  to leak 16 bytes per rank-1 node.
- `index_select` along axis 0 and `gather` along the last axis of a dense
  `Bool` tensor failed on Metal with a missing-shader error.
- `gather` along the last axis with an index smaller than the source on another
  axis read the wrong rows on Metal, and its gradient was added to the wrong
  elements. Neither reported an error.
- `index_select` from an empty axis 0 on Metal is an `Error::IndexOutOfBounds`.
  It used to panic and leave the device unusable for the rest of the process.

## [1.0.0] - 2026-09-07

### Added

- A dynamic `Tensor` API with reverse-mode autograd and one linear `Grads`
  value per backward pass. Gradients are consumed by optimizer steps; there is
  no parameter-side `zero_grad` state.
- Six runtime dtypes (`f16`, `bf16`, `f32`, `f64`, `i64`, and `bool`) with
  operation-specific dtype checks and structured errors.
- Tensor operations including broadcasting, matmul, reductions, indexing,
  convolution, pooling, softmax, losses, and input gradients.
- Neural-network layers, initialization helpers, `Sequential`, parameter
  visitors, and `#[derive(Module)]`.
- `Sgd`, `Adam`, and `AdamW`, parameter groups, schedules, safetensors state,
  and versioned checkpoint envelopes.
- Data loaders and in-memory datasets, optional MNIST and Tiny Shakespeare
  downloads, `CharTokenizer`, `BpeTokenizer`, and a configurable decoder
  transformer with a generation cache.
- Optional compile-time checked tensor wrappers in `typed`, parallel CPU
  kernels in `rayon`, and native Metal, CUDA, and WGPU backends.
- An opt-in deferred executor for dense CPU elementwise chains. It is
  experimental and off by default.

### Changed

- `Forward` accepts an explicit input type, so layers that need more than one
  tensor can carry that data in a small input struct.
- The `typed` and `lazy` namespaces are experimental and are not part of the
  dynamic API compatibility promise.
- Model and optimizer state loading is validated and transactional per state
  type. Transformer configuration sections use a strict versioned schema.
- Reduced-precision optimizer state uses a wider accumulation dtype. Optimizer
  validation is independent of the backend and lazy execution advances its
  step clock only after realization succeeds.
- Hub cache paths and downloaded resources are validated before use. Metadata
  errors retain their operation names, invalid MNIST labels are rejected, and
  automatic Metal selection checks that the device can initialize fully.
- The derive macros work when the runtime dependency is renamed, and the root
  crate requires the matching derive version exactly.
- The public persistence and hub records use constructors, builders, or
  non-exhaustive boundaries so they can gain fields in a minor release.

### Compatibility notes

- This is a complete rewrite from 0.x; there is no migration layer.
- CPU is the reference backend. Metal and WGPU run conformance tests in CI;
  CUDA is compiled and checked locally because CI has no NVIDIA hardware.
- Backend performance and benchmark results are not release guarantees.

## 0.2.0 and earlier

See the git history before the 1.0 rewrite. Those releases remain available on
[crates.io](https://crates.io/crates/rstorch).
