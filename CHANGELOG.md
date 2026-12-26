# Changelog

This project is a rewrite of the 0.x crate. The 0.x releases remain available
on [crates.io](https://crates.io/crates/rstorch), but they do not share this API.

## Unreleased

### Added

- An `accelerate` feature, off by default, that sends F32 and F64 CPU matmul and
  convolution to Apple's Accelerate BLAS on macOS. It does nothing on other
  targets. Its results can differ with the thread count, unlike the default
  kernels'.
- Recurrent layers `nn::{Rnn, Lstm, Gru}` and their cells `RnnCell`, `LstmCell`
  and `GruCell`, with stacked layers, both directions, dropout between layers,
  an explicit initial state, and per-sequence lengths for padded batches.
  Parameter names, shapes, gate order and initialization are PyTorch's, so its
  `state_dict`s load unchanged.
- `persist::WeightImporter` loads safetensors weights written by PyTorch or
  Hugging Face libraries, from one file or a sharded set, into any `Module`.
  Ordered rules rename, ignore, duplicate, transpose, split, or map tensors,
  and float casting is opt-in. A failed import leaves the model unchanged.
- `HostTensor::from_tensor` and `HostTensor::to_tensor` convert between live
  tensors and their persisted form.
- `data::hub::HfRepo` (feature `hub`) downloads files of any Hugging Face Hub
  repository into the local cache. Bodies are streamed to disk, checked against
  the published size and hash, and resumed after an interruption.
- `DataLoader::prefetch(workers, depth)` builds batches on background threads,
  in the same order and with the same contents as the plain loader. `Arc<D>` is
  a `Dataset` when `D` is.
- `DataLoader::with_sampler` and the `Sampler` trait choose what an epoch
  visits, with sequential, shuffled, subset, and weighted samplers built in.
- `data::pad_sequences` stacks sequences of different lengths and returns the
  padding mask that attention layers take.
- `data::transforms` wraps any dataset with per-item transforms: `RandomCrop`,
  `RandomHorizontalFlip`, `Normalize`, or a closure. Their randomness depends
  only on the seed, the epoch, and the item, never on batching or threads.
  `Dataset::batch_for_epoch` carries the epoch to them. It is a provided
  method, so a wrapper dataset that only forwards `batch` keeps compiling but
  shows epoch 0 forever to a `Transformed` inside it: forward `batch_for_epoch`
  as well.
- `data::hub::Cifar10Dataset`, `data::CsvDataset` for numeric tables, and
  `data::TextLineDataset`. The last two `load` a file or take its contents with
  `from_text`.
- `Tensor::into_backward` runs backward while consuming the loss, so each saved
  activation is freed as soon as its op is differentiated instead of living
  through the optimizer step. The typed tensors have it too.
- `Tensor::with_gradient` attaches a hand-written backward rule to a value, for
  straight-through estimators, gradient reversal and similar. The rule receives
  a `BackwardCtx` that says which inputs need a gradient, and what it returns is
  checked against those inputs.
- `Tensor::backward_with` and `Tensor::into_backward_with` take
  `BackwardOptions`: `with_cotangent` starts the backward pass from a given
  tensor instead of ones, and `with_anomaly_detection` stops at the first NaN or
  infinite gradient with an `Error::NonFiniteGrad` that names the op. The options
  hold the cotangent as it was given, including the graph of a traced one, until
  they are dropped.
- Gradients can be differentiated, to any order.
  `BackwardOptions::with_create_graph` returns traced gradients, so gradient
  penalties and other losses built from derivatives train with their
  second-order terms. Every built-in operation supports it, except that the
  differentiable gradient of `prod` is `Unsupported` outside the CPU. The
  gradient of a rule attached with `Tensor::with_gradient` can be used but not differentiated:
  that is an `Error::NotDifferentiable` naming the operation.
  `Tensor::with_differentiable_gradient` defines one that can.
- `func::{grad, vjp, jvp, hvp, jacobian, hessian}` differentiate a closure with
  respect to its argument. They nest, and their results stay differentiable in
  whatever else the closure used, such as model parameters.
- `testing::check_second_grad` checks second derivatives against finite
  differences.
- `Grads::all_finite` reports whether a step diverged, with one device read per
  device and accumulation dtype the gradients span.
- `CharTokenizer` and `BpeTokenizer` can be saved to and loaded from a versioned
  JSON file, or rebuilt with `CharTokenizer::from_chars` and
  `BpeTokenizer::from_merges`, so a trained text model can be restored without
  its corpus.
- `ByteLevelBpe` (in `text` and the prelude) loads GPT-2's `vocab.json` and
  `merges.txt`, or a byte-level BPE `tokenizer.json`, and produces the same ids
  as Hugging Face `tokenizers`. Files that would be numbered differently, or use
  an unsupported component, are rejected with the reason. This adds one crate
  without dependencies, `unicode-general-category`.
- `pow`, `prod`, `sign`, `recip`, `floor`, `ceil`, `round`, `erf`, `sort`, and
  `topk` run on Metal, with the CPU's answers for NaN, signed zeros, rounding
  ties, and equal keys.
- WGPU computes exact I64 elementwise arithmetic, comparisons, selection, and
  casts to and from F32 and Bool. `cross_entropy` gradients, `causal_mask`,
  `cumsum`, `one_hot`, and on-device accuracy now run there, so the README
  classifier and `DecoderTransformer` train on WGPU.
- WGPU kernels for `pow` (by multiplication for small whole exponents, so
  `x.pow(2.0)` is exact wherever `x * x` is), `prod`, `sign`, `recip`, `floor`,
  `ceil`, `round`, and `erf`. Sorting is still unsupported there.
- `DecoderTransformer::generate_with` samples text. `GenerateOptions` sets the
  temperature, top-k, top-p, repetition penalty and stop tokens, and an optional
  callback receives each token as it is chosen and can end the output. Ids are
  `usize`, like the tokenizers', so they go to `decode` as they are. Each row
  of a batch draws from its own random stream, so its choices do not depend on
  the other rows.
- `models::sample` and `models::generate_tokens` are the same sampler and
  generation loop for any other model that produces logits. A logit of negative
  infinity bans its token.
- `DecoderTransformer::prefill` runs a whole prompt through the model in one
  pass and fills the key/value cache.
- `ModuleExt::freeze` and `unfreeze` select parameters by dotted path and return
  how many matched, and `num_trainable_params` counts what is left to train.
  Parameters inside the built-in layers could not be frozen before.
- `ModuleExt::for_each_param` and `for_each_param_mut` visit every `Param` with
  its path, for weight averaging, per-layer gradient logging, or an optimizer of
  your own. See `examples/custom_optimizer.rs`.
  Compatibility: a module type with an inherent `&mut self` method named
  `freeze`, `unfreeze`, `for_each_param`, `for_each_param_mut`,
  `num_trainable_params`, `rng_states` or `load_rng_states`, or an extension trait with such a method in scope next
  to the prelude, may need a qualified call such as `MyModel::freeze(&mut model)`.
- `Error::missing_grad` builds `Error::MissingGrad`, for optimizers written
  outside the crate.
- `Tensor::gelu_tanh` and the `nn::GeluTanh` layer: the `tanh` approximation of
  GELU that GPT-2 uses, PyTorch's `gelu(approximate="tanh")`.
- `TransformerConfig` options for attention biases, an output layer that is tied
  to the token embedding or has no bias, the activation (`models::Activation`),
  and dropout on the embeddings, the attention weights and the residual
  branches. The defaults are the model of 1.0.0, and such a model is still saved
  as a file 1.0.0 can load. A checkpoint of any other is refused by 1.0.0 with
  "unsupported transformer config version 2".
- `DecoderTransformer::load_gpt2` loads GPT-2 as Hugging Face Transformers
  publishes it, from a directory with its `config.json` and `model.safetensors`,
  and `load_gpt2_from_hub` (feature `hub`) downloads the two first. Any size of
  GPT-2, distilgpt2 and fine-tuned models load. A config that cannot be
  represented exactly, or a tensor that is missing or left over, is an error.
  An output layer that differs from the embedding is kept, as Transformers does.
  See `examples/gpt2.rs`.
- `DecoderTransformer::reseed_dropout` starts new dropout masks, which a loaded
  model needs for them to differ between runs.
- `Tensor::cross_entropy_with` takes `CrossEntropyOptions`: class weights, label
  smoothing, a label to ignore, and a `Reduction` to the mean, the sum, or one
  loss per row. Its targets are class labels or probabilities. `cross_entropy`
  and `cross_entropy_ignore_index` are shorthands for it and unchanged.
- `Tensor::nll_loss` is the same for a model that returns log-probabilities.
- `Tensor::binary_cross_entropy_with_logits` (with an optional weight for the
  positive class), `l1_loss`, `huber_loss` and `kl_div`, each with a `Reduction`.
  These losses agree with PyTorch 2.16 in value and gradient. Where that returns
  NaN for a mean over nothing, a masked class, or a KL target of zero, they
  return zero; their docs say when.
- `Tensor::sin`, `cos`, `expm1`, `log1p`, `logsumexp` and `logsumexp_keepdim`, on
  every device. The typed tensors have the first four too.
- `pow`, `prod`, `sign`, `recip`, `floor`, `ceil`, `round`, `erf`, `sort` and `topk`
  on CUDA, and with them `norm` for every `p`.
- `nn::init::trunc_normal` and `nn::init::orthogonal`.
- `persist::TrainState` saves a training run and continues it exactly: model,
  optimizer (`Sgd`, `Adam`, or your own through `persist::OptimizerState`),
  random streams, frozen parameters, and named generators, tensors and counters
  of the application. On the CPU a resumed run computes the same losses and
  weights as an uninterrupted one, bit for bit, with the exceptions its
  documentation lists. The configuration of the program is not in the file and
  is not checked: optimizer groups, dropout probabilities, data. A restore that
  fails leaves model and optimizer as they were. The file is a normal
  checkpoint, which `load_checkpoint` can load the model from. 1.0.0 can too,
  unless it contains tensors of the application (`@app.*`) or extra ones of an
  optimizer (`@optim.*`), which it refuses in a strict load. It reads the
  optimizer's state as well, with the exception below under Fixed. See
  `examples/resume.rs`.
- `ModuleExt::rng_states` and `load_rng_states` read and set the random streams
  of a model by path: those of `Dropout`, the recurrent layers and
  `DecoderTransformer`, and of any `Rng` field marked `#[module(rng)]` or passed
  to `Visitor::rng`. State dicts and existing checkpoint files are unchanged.
  If a layer of yours has an `Rng` under `#[module(skip)]`, the only way in
  1.0.0, change that to `#[module(rng)]`, or save the stream yourself with
  `TrainState::with_rng`. Otherwise a resumed run silently differs.
- `DataLoader::batches_from` and `PrefetchLoader::batches_from` start in the
  middle of an epoch without building the batches before it. `nth` on their
  iterators does not build the batches it passes over either, except the few that
  a prefetching loader had started already.

### Changed

- CPU `matmul` on F32 and F64 uses a packed, cache-blocked kernel (the new
  `matrixmultiply` dependency, SIMD picked at runtime), and a separate path for
  products of a few rows, such as a cached decode step. A weight shared by a
  whole batch, as in `Linear` on `[batch, time, features]`, is multiplied once
  with the batch folded into rows. Results differ from 1.0.0 in the last bits.
- CPU `conv2d` and its gradients on F32 and F64 run as matrix products over
  unfolded image patches, on the same kernel.
- CPU elementwise kernels walk broadcast, transposed and narrowed operands a run
  at a time instead of dividing out an index per element: broadcasting a row, a
  column or a mask costs about what a dense operand does (it was 9-50x slower),
  and a transposed copy is 7x faster. A small convolutional network with
  `BatchNorm2d` trains 3-4x faster on one thread. Results are unchanged.
- `gelu` and `erf` on the CPU are about 15x and 25x faster on F32, F16 and BF16.
  F32 results are the same bits, except where `gelu` is more accurate (see
  Fixed).
- `Sgd` and `Adam` steps on the CPU are 4-10x faster, most of all for `Linear`
  weights, whose gradients arrive transposed. Moments are updated in place, so a
  step's peak memory no longer includes a second copy of the largest
  parameter's. Results are unchanged.
- `sum`, `mean`, `max`, `min` and `prod` over an axis other than the last are
  3-10x faster on the CPU, and reductions over an axis use the `rayon` pool.
  Results are unchanged, whatever the thread count.
- `DecoderTransformer::generate` runs the prompt in one pass instead of one
  token at a time.
- Decoding with a `KvCache` writes new keys and values in place. It used to copy
  the whole cached prefix in every layer for each token.
- Loading a model checkpoint makes one fewer copy of every tensor, and
  `DecoderTransformer::load_checkpoint` no longer draws random weights first.
- Backward computes only the gradients that are used. An op with an untraced
  input (the data entering the first layer, a frozen weight) no longer runs the
  kernel for that input's gradient, nor keeps alive an operand only that
  gradient would read. Ops with no traced input build no backward state at all.
- `Grads::norm` and `Grads::clip_norm` accept gradients spread over several
  devices, which used to be a device-mismatch error.
- `BpeTokenizer::train` updates its pair counts per merge instead of recounting
  the corpus: 1000 merges over 200 KB of prose take about 40 ms instead of
  several seconds. `encode` no longer scans the text once per merge when the
  vocabulary has more than 64 of them: on English text it is about 2x faster
  with 65 merges and 5x with 256. Text that is one long run of a character is
  the exception: with a vocabulary trained on such runs it is 2x to 16x slower,
  at up to 40 ns per byte. Merges and ids are unchanged.
- The minimum `serde_json` is 1.0.157. Tokenizer files are parsed into
  `serde_json::Value`, which a crafted file could use to overflow the stack in
  earlier releases (RUSTSEC-2026-0650).
- Metal accumulates `index_select` and `gather` gradients with one atomic add
  per source element instead of scanning every index per output, for every
  dtype and layout. When an index repeats, the last bits of a float sum can now
  differ between runs on Metal, as they already could on CUDA.
- CUDA does the same in every layout and in `F16`, no longer only for dense `F32`
  and `I64` tables. On a GTX 1080 the gradient of selecting 64 columns of a 256x256
  matrix takes 0.2 ms instead of 190. Out-of-range indices are looked for in
  parallel: 262,144 of them take 0.06 ms instead of 146, and the host reads the
  outcome of up to 256 checks in one copy.
- Metal matmul uses `simdgroup` matrices on Apple silicon, about 3x faster than
  before at 1024x1024, and treats `[B, S, D] @ [D, E]` as one product. With the
  other changes here, a small transformer's training step is 8-11x faster on an
  M4 Pro. Other GPUs keep the previous 16x16 tiled kernel.
- `conv2d` and its gradients on F16 and F32 run as `simdgroup` matrix products
  on Apple silicon: 5-60x faster from a few channels up, without a buffer for the
  unfolded image. The training step of a three-layer convolutional network is 10x
  faster on an M4 Pro. Results differ from 1.0.0 in the last bits. Other GPUs
  keep the previous kernels.
- Strided and broadcast elementwise kernels on Metal are about 4-6x faster.
- An operation on CUDA no longer copies its shapes to the device every time, and
  buffers are reused without asking the driver: a small one costs 7 us instead of
  40 on a GTX 1080, of which launching the kernel is 5. For that about an eighth
  of the device's memory stays with the process once it has used that much. Other
  processes cannot use it meanwhile, and it is given up before an allocation
  fails.
- The optimizer steps on CUDA no longer copy parameters, gradients and moments that
  are dense, a third of all launches of a training step. Broadcast and strided
  operands, softmax, `LayerNorm` and its gradient are faster too.
- Matmul on CUDA is about 8x faster at 1024x1024 on a GTX 1080, where it reaches 3.4
  TFLOP/s, and 2x to 10x from 256x256 up and for tall products. Every element is still
  the sum of its terms in order, each added with one rounding.
- `conv2d` and its gradients on CUDA run as the same matrix products, on `F16` and
  `F32`, without a buffer for the unfolded image. For 64 filters of 3x3 over 32
  images of 64x32x32, a forward pass takes 0.91 ms instead of 91, with the
  gradient of the input 1.8 instead of 98, and with that of the weight 2.1 instead
  of 206. Results differ from 1.0.0 in the last bits.
- Together, a training step on CUDA takes 2.0 ms instead of 63 for three
  convolutions, 1.8 instead of 9.1 for a transformer of width 32 with one layer,
  and 16 instead of 66 for one of width 128 with four. These and the other CUDA
  times here were measured on one GTX 1080 under Windows 11 and will differ on
  other cards.
- The gradient of max and average pooling on CUDA takes time in proportion to the
  window, no longer to its square: with a stride of one, 7x7 windows on 28x28
  images take 0.03 to 0.07 ms instead of 1.3, and a 56x56 one 1 ms or less instead
  of 9.
- WGPU records operations into batches and submits them together, instead of
  one submission per operation. A chain of 600 small operations runs about
  thirteen times faster.
- The gradients of `conv2d` with respect to its input and of max and average
  pooling on WGPU visit only the windows over each input element. They used to
  try every output position, so their cost grew with the square of the image: on
  a 56x56 image the convolution's is over 100x faster. Results are unchanged.
- On WGPU, `Device::synchronize` and `Tensor::realize` report an index out of
  range that was found while running, as they do on Metal and CUDA. So far only
  reading the values did.
- An optimizer step on Metal, CUDA or WGPU refuses a gradient, a parameter or a
  moment that is known to come from an index out of range by then, and changes
  nothing. It does not wait to find out. A loop that never reads its loss is
  stopped some steps after the bad batch on Metal, and on CUDA and WGPU once 256
  index checks are waiting to be read.
- What a program can notice on Metal beyond that, compared with 1.0.0. The first
  three hold for CUDA as well:
  - With several unreported failures, reading a tensor that failed returns its own
    error and leaves the others to be reported. It used to return the earliest one
    and forget the rest.
  - A result with several invalid operands reports the first operand's error, not
    the one that happened first.
  - The 257th indexed operation without a read no longer returns an earlier
    error; the next read or `Device::synchronize` does.
  - A command buffer that fails always has the `op` `metal_command`; a read used
    to give its own. It is reported in its turn instead of before any bad index,
    and an unrelated operation that is encoded later no longer returns it.
  - More than 1024 unreported failures end in an `Error::Backend` that says so.

### Fixed

- `Grads::norm` and `Grads::clip_norm` give the same bits in every run that
  creates its parameters and traced inputs in the same order. They added them up in a random
  order, so two identical runs that clip drifted apart.
- F32 `softmax` over the last axis on the CPU gives a transposed or narrowed
  tensor the same bits as a dense copy of it. They could differ in the last one.
- The state of an `Sgd` whose momentum was turned on after steps without it can
  be saved and loaded before the next step. Loading it used to fail, and still
  does in 1.0.0, which does not know the new `unstarted.*` line of such a file.
  In every other state the file is written as before.
- `load_state` of `Sgd` and `Adam` refuses a learning rate or another
  hyperparameter that is out of range also when every parameter is frozen.
- `index_select` on the CPU no longer panics when an empty index is a view that
  starts past the end of its storage.
- With the `rayon` feature, a first CPU kernel call inside a one-thread pool no
  longer keeps every later call in the process sequential.
- CPU `gelu` keeps its digits below -3, at every float dtype. It computed
  `1 + erf(x/√2)`, which cancels there, and returned zero from -8.5 down where
  the F32 result is still representable to about -14 and the F64 one to -38.
- Scalar arithmetic on an `I64` tensor (`add_scalar`, `sub_scalar`,
  `mul_scalar`, `div_scalar`) returns `Error::InvalidArg` for a NaN, infinite,
  or out-of-range scalar; the operator forms panic with the same message, as
  they do for any invalid operand. `masked_fill`, `Tensor::full` and `full_like`
  return it for NaN, and still turn an infinity into the nearest limit. NaN used
  to act as `0`, and an infinity in arithmetic as the nearest limit. Finite
  fractions are still truncated toward zero, as before.
- `clamp` on an `I64` tensor rounds fractional bounds inwards, so the result
  stays in the interval: `clamp(2.5, 5.0)` could return `2`. Bounds with no
  integer between them, as in `clamp(2.2, 2.8)`, are now `Error::InvalidArg`;
  every element used to become `2`.
- A model load that allows missing paths no longer rewrites the leaves the
  checkpoint omits, and a rolled-back load restores buffers with their autograd
  history. Both used to detach traced buffers.
- `LayerNorm` on Metal, WGPU and CUDA, and `softmax` on WGPU and CUDA, could return
  rows with wrong values. Two reductions share workgroup memory without a barrier between
  them, so the second could overwrite the first's result before every thread
  had read it. The race depends on timing: on Metal it hit 9 rows in 23,520
  forwards of 1.0.0, and none with the barrier in place. On CUDA the gradient of
  `LayerNorm` had it too. Rows of 64 or more elements were affected there.
- The CUDA backend has been run on hardware for the first time: a GTX 1080 under
  Windows 11, where all tests pass. It has not been run on Linux, under WSL or on a
  newer GPU.
- The `F16` gradient of `index_select` along axis 0 on CUDA rounded after every
  addition, and overflowed where the sum did not.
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
- `Tensor::split` returns `Error::InvalidArg` for sizes whose sum overflows
  `usize` instead of panicking in debug builds.
- `tril` and `triu` no longer overflow on diagonals far outside the matrix;
  `tril(isize::MAX)` keeps every element.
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
- A parameter whose dtype or device changed after an optimizer step makes the
  next step fail before anything is updated. The mismatch with its moments used
  to surface only after the parameters before it had been updated.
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
- The CUDA backend had the same defect in `gather` and its gradient, and for
  `F16` the gradient kernel could also read past the end of the index buffer.
  Such shapes now take the general kernels.
- `index_select` from an empty axis 0 on Metal is an `Error::IndexOutOfBounds`.
  It used to panic and leave the device unusable for the rest of the process.
- WGPU operations are no longer limited to 65,535 rows (softmax, layer norm,
  reductions) or 16.7 million elements (elementwise). A tensor may be as large
  as the adapter lets one buffer binding be, instead of 128 MiB everywhere, and
  a larger one returns `Error::InvalidArg` instead of panicking.
- On WGPU, `cat` and `stack` report an out-of-range index behind any of their
  parts instead of only the last one, empty results report the ones behind
  them, and a tensor carries each deferred bounds check once, so reusing an
  indexed result no longer multiplies readbacks.
- WGPU reports the first out-of-range index of an index tensor, as the CPU
  does, instead of whichever one the adapter reached first.
- After a driver error on WGPU, later operations return `Error::Backend`
  instead of panicking as well.
- `tanh` on WGPU over Metal is 1 for large positive inputs. It was 0 around 44
  and NaN from 44.5 up, in both F32 and F16. Its gradient and everything built
  on it, such as `Rnn`, `Lstm` and `Gru`, were affected.
- `Sgd`, `Adam` and `AdamW` on Metal can step an `F32` parameter that is the head
  of a larger tensor, such as `Param::new(table.narrow(0, 0, 4)?)`. The step
  failed with an `Error::Backend` after updating the parameters before it, and
  read past the end of the gradient.
- `argmax` and `argmin` of `F16` values on WGPU over Metal select the first NaN,
  as they do in `F32` and on the other devices. They used to ignore every NaN
  after the first element.
- `prod` on WGPU multiplies in order, as the CPU and Metal do. It used to
  multiply halves first, so `[1e30, 1e-30, 1e30, 1e-30]` gave NaN instead of 1.
  A product along one very long axis is slower for it: 65,536 elements take
  10 ms instead of 2 ms on an Apple M4 Pro.
- Loops that run in order along a very long axis are split over several
  submissions of an estimated tenth of a second or less on an Apple M4 Pro: `prod`, `argmax`, `argmin`
  and `matmul` on WGPU and Metal, reductions of I64 on Metal, and the gradients
  of `index_select` and `gather`, and convolutions, on WGPU. A line of 16.7
  million elements was one dispatch of one to five seconds, which a driver may
  kill (Windows does after two). One output of a WGPU convolution over a very
  large image is still a single loop. Results are unchanged to the last bit. `argmax`
  and `argmin` on WGPU are also about three times faster.
- CUDA splits the same loops, reductions of I64, convolutions, pooling and all
  their gradients into launches of up to 0.17 seconds on a GTX 1080. One argmax or
  I64 product could keep the GPU busy for seconds, and so could the gradient of
  pooling with a window of 50x50 and a stride of one. A single output element of a
  convolution, a single row of `softmax` or `LayerNorm`, and a floating-point sum
  along one axis are not split; the README says how long they take.
- On x86 with FMA, F32 and F64 products with at most five rows or columns fuse
  their multiply-adds, as larger ones do. A small product could differ in the last
  bit between a tensor and a dense copy of it, where ARM gives the same bits.
- After an index out of range on Metal or CUDA had been reported once, the
  results computed from it could be read, or saved to a checkpoint, as if they
  were valid. Now every read of them reports it, as on WGPU. As before, any other
  read on the device, and `Device::synchronize`, returns an error that no call has
  returned yet, once.
- A class label out of range is reported as `cross_entropy` on every device, not
  as the `gather` that the accelerators find it in.
- On Metal, running out of memory is an `Error::Backend` instead of a panic that
  left the device unusable, and a tensor above the device's `maxBufferLength` an
  `Error::InvalidArg`. A command buffer that fails invalidates what it computed
  and what depends on that; it used to fail an unrelated later call, once.
- On WGPU, running out of memory, driver errors and a lost device are
  `Error::Backend` instead of a panic. Before either backend reports that a buffer
  could not be allocated, it waits for work in flight and gives up what is cached.
  Other errors that wgpu reports are permanent: the device fails every later call.
- `func::{vjp, jvp, hvp}` of a function whose derivative is zero report an invalid
  vector, and a derivative on another device than the function's value reports what
  went wrong there. Both returned a readable zero on Metal, CUDA and WGPU.
- The gradient of `gather` on WGPU no longer reaches rows outside an index grid
  smaller than the input.
- On WGPU, every gradient reports an out-of-range index or class label behind
  the value it was computed from, whether or not it depends on what was
  selected, so a bad batch cannot update parameters unnoticed.
- `scaled_dot_product_attention` divides the queries by `√head_dim` instead of
  their product with the keys, which could overflow `F16` where the scores do
  not and turn the output into NaN. The backward pass divides the gradient of
  the scores before multiplying it by the keys or the queries, as it did before.
  `F32` results change in the last bits, unless `head_dim` is a power of four.
- `F16` and `BF16` gradients are computed in `F32` and rounded once, for the
  rules that still rounded in between: `recip`, `pow`, `exp`, `sqrt`, `tanh`,
  `sigmoid`, `gelu`, `erf`, `silu`, `prod`, `softmax`, `max` and `min` with
  thousands of ties, `cross_entropy`, and `mul`, `div` and `matmul` with
  broadcast operands. They could be infinite, NaN or zero where the gradient is
  representable: for `x = 0.003` and an upstream gradient of 0.001 that of
  `recip` was `-inf` instead of `-111`, and that of `tanh` at `-5` was `0`.
- `log_softmax`, `cross_entropy`, `silu` and `softmax` over an axis other than
  the last also compute their `F16` and `BF16` values in `F32`. The loss of a
  confident prediction used to round to zero.
- On the CPU those `F32` values exist for a few rows at a time, so an `F16`
  backward pass usually peaks lower than it did. Measured: a two-layer
  transformer of width 64 on a batch of 4 × 32 tokens from 1307 to 1123 KiB
  (1299 KiB with `rayon`), and a 64-128-10 MLP with GELU on a batch of 64 from
  168 to 75 KiB. The peak of a model whose activations have fewer than 512
  elements can be somewhat above the old figure, and stays below that of `F32`.
- The gradient of `prod` on the CPU is right wherever it is representable, at
  every float dtype. It was derived from the product of the whole line, so
  `[1e-25, 1e-25, 1]` had a zero gradient and `[1e25, 1e25, 1]` an infinite one
  in all three places. Other `F32` gradients can change in the last bits, and
  now equal those of a backward pass that creates a graph. Other devices still
  need the product of the line's non-zero elements to fit in `F32`.
- `prod_all` on the CPU multiplies all elements in `F64` instead of reducing one
  axis after the other, so the shape of the tensor no longer decides whether the
  product or its gradient overflows. `prod` of `F16` and `BF16` does the same
  along its axis. Results can change in the last bits.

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
