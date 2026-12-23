//! Ready-to-train model assemblies built from the neural-network layers, and
//! the token generation they share.

mod generate;
mod transformer;

pub use generate::{GenerateOptions, generate_tokens, sample};
pub use transformer::{DecoderTransformer, KvCache, TransformerConfig};
