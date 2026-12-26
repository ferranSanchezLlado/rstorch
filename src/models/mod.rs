//! Ready-to-train model assemblies built from the neural-network layers, and
//! the token generation they share.

mod cache;
mod generate;
mod gpt2;
mod transformer;

pub use cache::KvCache;
pub use generate::{GenerateOptions, generate_tokens, sample};
pub use transformer::{Activation, DecoderTransformer, TransformerConfig};
