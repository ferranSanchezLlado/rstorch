//! Ready-to-train model assemblies built from the neural-network layers, and
//! the token sampling they share.

mod generate;
mod transformer;

pub use generate::{GenerateOptions, sample};
pub use transformer::{DecoderTransformer, KvCache, TransformerConfig};
