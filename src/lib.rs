#![warn(missing_docs)]

//! A PyTorch-inspired deep-learning library with one dynamic tensor type and
//! linear gradients.
//!
//! ```
//! use rstorch::prelude::*;
//!
//! let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], [3], &Device::Cpu)?;
//! assert_eq!(x.dims(), &[3]);
//! # Ok::<(), rstorch::Error>(())
//! ```
//!
//! # Feature flags
//!
//! Features are additive. `metal` is enabled by default on macOS.
//!
//! | Feature | What it adds |
//! |---|---|
//! | `typed` | Experimental compile-time checked tensor wrappers |
//! | `rayon` | Parallel CPU kernels |
//! | `accelerate` | Apple's Accelerate BLAS under CPU matmul and convolution; a no-op off macOS |
//! | `hub` | Dataset downloads, and files from any Hugging Face Hub repository |
//! | `metal` | The macOS Metal backend |
//! | `cuda` | Native NVIDIA CUDA on Linux and Windows |
//! | `wgpu` | Portable native WebGPU |
//! | `testing` | Test helpers: a finite-difference gradient check, and a `CountingAllocator` a test binary can install |
//!
//! CPU matmul and convolution are designed and tested to give the same bits for
//! any thread count on one machine, with or without `rayon`. This is not part of
//! the compatibility promise: it relies on how the `matrixmultiply` dependency
//! works internally, and results may change in the last bits between machines and
//! between versions of either crate. `accelerate` gives it up altogether, because
//! Apple's library picks its own kernels and threads.
//!
//! The `rstorch::lazy` namespace is an experimental deferred executor and is
//! disabled unless enabled at runtime.
//!
//! The dynamic API follows semantic versioning from 1.0. The `testing`,
//! `typed`, and `lazy` namespaces are outside that compatibility promise.

// `#[derive(Module)]` resolves the runtime crate through this alias when the
// derive is used inside `rstorch`, just as it does in downstream crates.
extern crate self as rstorch;

// ---- public namespaces (types also re-exported flat below) --------------
pub mod device;
pub mod dtype;
pub mod error;
pub mod shape;

// ---- flat vocabulary: private modules, root re-exports ------------------
mod autograd;
mod checkpoint;
mod rng;
mod tensor;

// ---- crate-internal foundations -----------------------------------------
mod backend;
pub(crate) mod layout;
pub(crate) mod storage;

// ---- subsystems ----------------------------------------------------------
pub mod data;
pub mod func;
/// Experimental runtime control for deferred and fused element-wise execution.
pub mod lazy;
pub mod models;
pub mod nn;
pub mod optim;
pub mod persist;
pub mod prelude;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod text;

/// Compile-time checked tensor and neural-network APIs.
#[cfg(feature = "typed")]
pub mod typed;

// ---- root re-exports: the design's flat vocabulary ----------------------
pub use autograd::{BackwardCtx, BackwardOptions, Grads};
pub use device::Device;
pub use dtype::{DType, Element};
pub use error::{Error, Result};
pub use rng::Rng;
pub use shape::Shape;
pub use tensor::Tensor;
pub use tensor::ops::loss::{CrossEntropyOptions, Reduction};

/// Derive an implementation of [`nn::Module`] — see the [`rstorch_derive`]
/// crate docs for the loud-by-default field-classification rule and
/// `#[module(skip)]`.
pub use rstorch_derive::Module;
