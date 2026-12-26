# RsTorch

[![crates.io](https://img.shields.io/crates/v/rstorch.svg)](https://crates.io/crates/rstorch)
[![docs.rs](https://img.shields.io/docsrs/rstorch)](https://docs.rs/rstorch)
[![license](https://img.shields.io/crates/l/rstorch.svg)](#license)

A PyTorch-inspired deep-learning library for Rust with one dynamic `Tensor`
type, reverse-mode autograd, and linear gradients.

```toml
[dependencies]
rstorch = "1.0"
```

```rust
use rstorch::prelude::*;

#[derive(Module)]
struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Forward for Mlp {
    type Output = Tensor;

    fn forward(&mut self, x: &Tensor, mode: Mode) -> Result<Tensor> {
        let hidden = self.fc1.forward(x, mode)?.relu()?;
        self.fc2.forward(&hidden, mode)
    }
}

fn train_step(model: &mut Mlp, optimizer: &mut Adam, x: &Tensor, y: &Tensor) -> Result<()> {
    let loss = model.forward(x, Mode::TRAIN)?.cross_entropy(y)?;
    optimizer.step(model, loss.into_backward()?)?;
    Ok(())
}
```

There is no `zero_grad`: gradients are returned by `into_backward` (or
`backward`, which keeps the graph) instead of being stored in parameters. The
complete loop is in [`examples/mlp.rs`](examples/mlp.rs).

## The short version

- `Tensor` has no type parameters. Shape, dtype, and device are runtime values.
- `backward` returns a `Grads` value. It is not `Clone`, and the built-in
  optimizer `step` methods consume it, so one gradient result cannot be
  accidentally stepped twice. `into_backward` does the same while consuming the
  loss, which frees the graph as the gradients are produced.
- Fallible tensor operations have named `Result`-returning methods. Operator
  forms are available when a panic on invalid input is acceptable.
- Dtypes are explicit. Missing backend kernels return an error instead of
  silently promoting or copying through the host.
- A layer that needs extra per-call data can implement `Forward<Input>` with a
  small input struct. `MultiHeadAttention` uses this for its optional mask, and
  the recurrent layers for their initial state.

## What is included

| Area | Contents |
|---|---|
| Tensors | Elementwise operations, broadcasting, matmul, reductions, indexing, convolution, pooling, softmax, and losses: cross-entropy with class weights, label smoothing and soft targets, negative log-likelihood, binary cross-entropy, mean squared, absolute and Huber error, and KL divergence |
| Autograd | Reverse-mode gradients, input gradients, custom backward rules, gradient norms, clipping, scaling, and merging |
| Higher-order derivatives | Differentiable gradients to any order; `grad`, `vjp`, `jvp`, `hvp`, `jacobian`, and `hessian` of a function |
| `nn` | Linear, convolution/pooling, recurrent (`Rnn`, `Lstm`, `Gru`), activations, dropout, embedding, attention, normalization, sequential modules, `#[derive(Module)]`, and visiting or freezing parameters by path |
| `optim` | `Sgd`, `Adam`, `AdamW`, parameter groups, and learning-rate schedules |
| `data` | `Dataset`, `DataLoader` with samplers and background prefetching, augmentation, padding, in-memory, CSV and text-line datasets, MNIST, CIFAR-10, Tiny Shakespeare, and Hugging Face Hub downloads |
| `text` | Trainable `CharTokenizer` and `BpeTokenizer` with save/load, and `ByteLevelBpe` for GPT-2 and compatible Hugging Face `tokenizer.json` files |
| `models` | `DecoderTransformer`, which can also load GPT-2, its key/value cache, and token sampling with streaming output for any language model |
| `persist` | Safetensors state, versioned checkpoint envelopes, exact training resume (`TrainState`), and importing PyTorch / Hugging Face weights |

Model checkpoints contain model state. The transformer convenience checkpoint
contains its config and model tensors, not optimizer, RNG, cache, tokenizer, or
application state. Model and optimizer loads can be restored independently.
`persist::TrainState` saves a whole run instead: model, optimizer, dropout
streams, frozen parameters, and your own generators, tensors and counters. It
restores model and optimizer together or not at all, and with
`DataLoader::batches_from` the resumed run computes the same losses as one that
was never stopped, bit for bit on the CPU. That takes the same program: optimizer
groups, dropout probabilities and data are not in the file. The type's
documentation lists what else can make a difference. See
[`examples/resume.rs`](examples/resume.rs).
Save the tokenizer next to it with `CharTokenizer::save` or `BpeTokenizer::save`.
Checkpoint files have no checksum or authentication; add an integrity check
when loading files from an untrusted or transported source.

`persist::WeightImporter` loads safetensors files that other libraries wrote,
including sharded sets, into any `Module`. It can rename, skip, transpose, split
and cast tensors on the way, and leaves the model unchanged if anything fails:

```rust,ignore
WeightImporter::new("model.safetensors.index.json")
    .strip_prefix("model.")
    .ignore(|name| name.ends_with("num_batches_tracked"))
    .cast_floats() // for example a BF16 file into an F32 model
    .load_into(&mut model, &LoadOptions::strict())?;
```

## Run GPT-2

`DecoderTransformer::load_gpt2` loads the weights Hugging Face publishes, and
gives the logits that Transformers does. With the `hub` feature:

```rust,ignore
let repo = HfRepo::new("openai-community/gpt2"); // 548 MB, downloaded once
let mut model = DecoderTransformer::load_gpt2_from_hub(&repo, &device, &Limits::default())?;
let tokenizer = ByteLevelBpe::load_gpt2(repo.get("vocab.json")?, repo.get("merges.txt")?)?;

let prompt = tokenizer.encode("The meaning of life is", false)?;
let prompt = Tensor::index_vec(&prompt, &device)?.unsqueeze(0)?;
let options = GenerateOptions::new(100).with_temperature(0.8).with_top_k(50);
let rows = model.generate_with(&prompt, &options, &mut Rng::seed(0), None)?;
println!("{}", String::from_utf8_lossy(&tokenizer.decode_bytes(&rows[0])?));
```

[`examples/gpt2.rs`](examples/gpt2.rs) prints the text as it is generated.

## Examples

```sh
cargo run --example tensors
cargo run --example mlp
cargo run --example custom_optimizer
cargo run --example resume
cargo run --release --example lstm
cargo run --example import_weights
cargo run --example typed --features typed
cargo run --release --example mnist --features hub
cargo run --release --example cifar10 --features hub
cargo run --release --example tiny_shakespeare --features hub
cargo run --release --example gpt2 --features hub -- "The meaning of life is"
cargo run --release --example typed_mnist --features typed,hub
```

The examples that download data need network access. The hub cache uses
`RSTORCH_DATA`, then `$HOME/.cache/rstorch`, then `./data`.

## Feature flags

| Feature | Default | What it does |
|---|---|---|
| `typed` | off | Experimental compile-time checked rank, dimensions, dtype, and placement over the same `Tensor` |
| `rayon` | off | Parallel CPU kernels |
| `accelerate` | off | Apple's Accelerate BLAS under F32/F64 CPU matmul and convolution. macOS only, a no-op elsewhere; results can also differ with the thread count |
| `hub` | off | Dataset downloads, and files from any Hugging Face Hub repository |
| `metal` | on | Metal on macOS |
| `cuda` | off | Native NVIDIA CUDA on Linux and Windows, including WSL; F16/F32 compute and lossless I64/Bool storage on supported GPUs |
| `wgpu` | off | Portable WebGPU; F32 compute, optional native F16, exact I64 elementwise operations, and lossless I64/Bool storage |
| `testing` | off | Test helpers: the finite-difference `check_grad`, and a `CountingAllocator` that a test binary can install as its global allocator |
| `bench-resnet` | off | Enables the long `resnet_mnist` benchmark |

Dense elementwise chains can also use the experimental deferred executor:

```rust
let _restore = rstorch::lazy::set_fusion(true);
let y = x.add_scalar(1.0)?.mul_scalar(2.0)?;
y.realize()?;
```

Fusion is off by default and may change independently of the dynamic API.

## Devices and dtypes

CPU is the reference backend. Metal supports F16/F32 arithmetic and
F16/F32/I64/Bool storage; BF16 and F64 are unsupported. CUDA supports F16/F32
compute and lossless I64/Bool storage on compute-capability 6.0 or newer. WGPU
supports F32 compute, optional native F16 when the adapter advertises
`SHADER_F16`, exact I64 elementwise arithmetic and comparisons, and lossless
I64/Bool storage. Individual operations can support fewer dtype combinations
and return `Error::Unsupported` for the rest. WGPU has no kernels for `sort`
and `topk`. Higher-order derivatives work on every device, except through
`prod`, which needs its operand on the CPU for them.

Metal and CUDA accumulate the gradients of repeated indices with unordered atomic
adds, so an embedding gradient can differ in its last bits from one run to the
next. CPU results do not.

Metal treats F32 subnormals (below about `1.2e-38`) as zero, and so does WGPU
where its driver does. `1e-40` equals `0` there, `argmax` of `[0, 1e-40]` is `0`
instead of `1`, and on Metal, but not on WGPU, casting `1e-40` to `Bool` gives
`false`. Sorting on Metal orders them as the CPU does. CUDA keeps them, except
that the gradients of `index_select`, `gather` and embeddings add them up as zero.

The CPU adds F32 values in F64. The accelerators add them in F32, WGPU always and
Metal and CUDA from 64 elements on as partial sums, so a `sum` or `mean` of
values near the F32 limit can overflow there although its result would not.
`[3e38, -3e38, 3e38, -3e38]` sums to `0` on the CPU and to NaN on WGPU.

The accelerators run asynchronously, so an index out of range in
`index_select`, `gather`, an embedding or `cross_entropy` is found after the call
has returned. On all of them the error then belongs to the result: every read of
it, or of anything computed from it, returns the same `Error::IndexOutOfBounds`,
however often it is read. That includes `Tensor::realize`, moving it to another
device, and saving a checkpoint, which leaves the file alone. No other tensor
becomes invalid. On the CPU the call itself fails.

`Device::synchronize` returns, once, the first such error that no call has
returned yet. On Metal and CUDA so does a read of a tensor that is fine, which
makes any host read a fence for the work before it; read it again for its values.
On WGPU a read only speaks for its own tensor. That report goes to whoever asks
first, which can be another thread, or a `format!` of a healthy tensor: to find
out about one result, read or realize that one. Up to 1024 unreported errors are
kept in order, and an `Error::Backend` stands for any beyond that.

Before an optimizer step changes anything, it refuses what is known to be invalid
at that moment, but it does not wait to find out. After a bad batch, a loop that
never reads its loss is stopped some steps later on Metal. On CUDA and WGPU the
host only learns of it from a read, or once 256 index checks are waiting, so a
loop that neither reads nor goes on using indices is not stopped. The parameters
have to be restored then. To keep a bad batch from updating them, call
`loss.realize()?` before the step, which waits. Running statistics that the
forward pass updates, such as `BatchNorm2d`'s, are affected even so.

When a buffer cannot be allocated, the call that needed it returns an
`Error::Backend` and the device can still be used. Before that, CUDA gives up the
memory it keeps for reuse. Metal can also run out of memory while it computes,
which fails the results it was computing. On WGPU a lost device is permanent, and
so is any other error that wgpu reports, including running out of memory anywhere
else: every later call on that device fails. Waiting longer than a minute is an
error that can be retried. wgpu does not report every failed command, so on this
backend one can go unnoticed. With `panic = "abort"`, losing a WGPU device aborts
the process, because wgpu itself panics.

On CUDA about an eighth of the device's memory stays with the process once it has
used that much, so that a training step does not have to ask for it again. Other
processes cannot use it until this one ends or runs out of memory itself, and there is
no setting to turn that off.

Long loops are split into submissions, so that a driver does not kill them
(Windows does after two seconds): of an estimated tenth of a second on an Apple M4
Pro, and of up to 0.17 seconds on a GTX 1080 under CUDA. That is no guarantee on a
slower device. A single output element of a WGPU or CUDA convolution is not split,
however much it sums over: on that GTX 1080 it takes 0.22 seconds for each million
weights. Nor are, on CUDA, a single row of `softmax` or `LayerNorm`, at 4
milliseconds for each million elements, and a floating-point `sum`, `mean`, `max`
or `min` along one axis, at 1 millisecond.

`Device::best_available()` tries Metal, CUDA, the best eligible WGPU adapter,
and CPU, in that order. It skips a backend that cannot initialize. WGPU
ordinals are process-local adapter indices, not stable device identities; do
not persist them. CI builds the CUDA backend but has no NVIDIA hardware, so its
tests run locally: so far on one GTX 1080 under Windows 11, with driver 582.78.
Linux, WSL and newer GPUs have not been tried.

On WSL, the CUDA feature needs a compatible NVIDIA Windows driver. The bundled
PTX means the CUDA toolkit is not needed at runtime, and a Linux display driver
should not be installed inside WSL.

Feature-enabled accelerator tests require the corresponding hardware. On a
machine that intentionally has no accelerator, skip those tests explicitly:

```sh
RSTORCH_SKIP_METAL_TESTS=1 RSTORCH_SKIP_CUDA_TESTS=1 \
RSTORCH_SKIP_WGPU_TESTS=1 cargo test --all-features
```

Do not set these variables on a hardware test lane.

## Compile-time shapes

The optional `typed` API wraps `Tensor` and adds compile-time rank,
dimension, dtype, and placement checks. Use `DYN` for dimensions known only at
runtime:

```rust,ignore
let ctx = DeviceCtx::cpu()?;
let x = Tensor2::<2, 3>::from_vec(vec![1.0f32; 6], [2, 3], &ctx)?;
let w = Tensor2::<3, 4>::from_vec(vec![0.1f32; 12], [3, 4], &ctx)?;
let y: Tensor2<2, 4> = x.matmul(&w)?;
```

## Status and license

This is the `1.0.0` release; the minimum supported Rust version is **1.88**
and the crate uses edition 2024. See [`CHANGELOG.md`](CHANGELOG.md)
for the history of the rewrite from 0.x.

Licensed under either the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option.
