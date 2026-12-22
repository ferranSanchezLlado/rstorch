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

### Changed

- Loading a model checkpoint makes one fewer copy of every tensor.

### Fixed

- Scalar arithmetic on an `I64` tensor (`add_scalar`, `sub_scalar`,
  `mul_scalar`, `div_scalar` and the operators) returns `Error::InvalidArg` for
  a NaN, infinite, or out-of-range scalar, and `masked_fill` does for NaN. NaN
  used to act as `0`, and an infinity as the nearest limit. Finite fractions are
  still truncated toward zero, as before.
- `clamp` on an `I64` tensor rounds fractional bounds inwards, so the result
  stays in the interval: `clamp(2.5, 5.0)` could return `2`.
- A model load that allows missing paths no longer rewrites the leaves the
  checkpoint omits, and a rolled-back load restores buffers with their autograd
  history. Both used to detach traced buffers.
- WGPU `softmax` and `LayerNorm`, and Metal `LayerNorm`, no longer race on the
  workgroup memory their two reduction passes share, which could give a few
  elements of a row the wrong value. The CUDA `softmax` and `LayerNorm` kernels
  have the same race and are **still affected**: their precompiled PTX has to be
  regenerated on a machine with the CUDA toolkit.
- `softplus` and `elu` keep their precision for small results:
  `softplus(-20)` is `2.06e-9` and `elu(-1e-9)` is `-1e-9`, both formerly `0`.
- `Tensor::rand` stays below `1.0` in `F16`, `BF16` and `F32`. A draw that
  rounded up to `1.0` is now the largest value below it; every other seeded
  value is unchanged.
- `cumsum` is a real scan: linear on the CPU and `n log n` elsewhere, instead of
  a product with an `n`-by-`n` matrix. An infinity no longer turns the totals
  before it into NaN, each `F16`/`BF16` total is rounded once, and `I64` is
  supported wherever its addition is.
- `norm`, `var`, `std`, `mse_loss`, `RMSNorm`, `BatchNorm2d` and multi-axis
  `LayerNorm` square `F16`/`BF16` values in `F32` and narrow the result once.
  Inputs above 255 used to overflow to infinity or normalize to zeros. The
  dtypes of parameters, buffers and outputs are unchanged.
- The gradients of `norm` at a line of zeros, `std` at a constant line, and
  `pow(0.0)` at zero are zero instead of NaN. One all-zero row no longer turns
  the weights into NaN behind a finite loss.
- `to_dtype` converts between every pair of dtypes on the CPU, `F64` included,
  so `F64` classification losses can be differentiated and modules converted
  to `F64`. Accelerators have no `F64` and still return `Error::Unsupported`.
- `sum`, `mean` and everything built on them no longer lose precision over long
  `F32` axes on the CPU. The running total is `f64` now, across every axis for
  the whole-tensor forms; in `f32` the sum of 20 million ones stopped at
  16 777 216.
- `Grads::norm` and `clip_norm` handle every finite gradient. Squares that
  overflow or underflow `f32` used to give an infinite or zero norm, and a clip
  factor below the range of `f32` cleared the gradients.
- `tril` and `triu` no longer overflow on diagonals far outside the matrix;
  `tril(isize::MAX)` keeps every element.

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
