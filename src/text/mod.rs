//! Text utilities: fallible character and BPE tokenizers.

mod merge;
pub mod tokenizer;

pub use tokenizer::{BpeTokenizer, CharTokenizer, Tokenizer};
