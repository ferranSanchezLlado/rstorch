//! Text utilities: trainable character and BPE tokenizers, and the pretrained
//! byte-level BPE of GPT-2.

mod byte_level;
mod merge;
pub mod tokenizer;

pub use byte_level::ByteLevelBpe;
pub use tokenizer::{BpeTokenizer, CharTokenizer, Tokenizer};
