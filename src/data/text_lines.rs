//! [`TextLineDataset`]: one item per line of a text file.

use crate::data::dataset::{Dataset, check_indices};
use crate::error::Result;
use std::path::Path;

/// The lines of a UTF-8 text file, batched as plain `String`s.
///
/// Turning text into tensors needs a tokenizer and a padding value, which are
/// the model's choice, so this stops at the text. Wrap it in a [`Dataset`]
/// that tokenizes and [pads](crate::data::pad_sequences):
///
/// ```
/// use rstorch::data::{Dataset, TextLineDataset, pad_sequences};
/// use rstorch::{Device, Result, Tensor};
///
/// /// `(byte tokens, padding mask)` batches.
/// struct Tokenized(TextLineDataset);
///
/// impl Dataset for Tokenized {
///     type Batch = (Tensor, Tensor);
///
///     fn len(&self) -> usize {
///         self.0.len()
///     }
///
///     fn batch(&self, indices: &[usize]) -> Result<Self::Batch> {
///         let rows = self
///             .0
///             .batch(indices)?
///             .iter()
///             .map(|line| {
///                 let tokens: Vec<i64> = line.bytes().map(i64::from).collect();
///                 let len = tokens.len();
///                 Tensor::from_vec(tokens, [len], &Device::Cpu)
///             })
///             .collect::<Result<Vec<_>>>()?;
///         pad_sequences(&rows.iter().collect::<Vec<_>>(), 0.0)
///     }
/// }
///
/// # fn main() -> Result<()> {
/// let lines = Tokenized(TextLineDataset::from_text("hello\nhi\n"));
/// let (tokens, padding) = lines.batch(&[0, 1])?;
/// assert_eq!(tokens.dims(), &[2, 5]);
/// assert_eq!(padding.to_vec::<bool>()?[5..], [false, false, true, true, true]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct TextLineDataset {
    lines: Vec<String>,
}

impl TextLineDataset {
    /// Reads the whole file at `path` and splits it into lines.
    ///
    /// # Errors
    ///
    /// [`Error::Io`](crate::Error::Io) if the file cannot be read or is not
    /// UTF-8.
    pub fn open(path: impl AsRef<Path>) -> Result<TextLineDataset> {
        Ok(TextLineDataset::from_text(&std::fs::read_to_string(path)?))
    }

    /// Splits `text` into lines as [`str::lines`] does: at `\n` or `\r\n`,
    /// neither of which is part of the item. Blank lines are items too, and a
    /// byte order mark at the start is not text.
    pub fn from_text(text: &str) -> TextLineDataset {
        TextLineDataset {
            lines: text
                .trim_start_matches('\u{feff}')
                .lines()
                .map(str::to_string)
                .collect(),
        }
    }

    /// Every line, in file order.
    pub fn lines(&self) -> &[String] {
        &self.lines
    }
}

impl Dataset for TextLineDataset {
    type Batch = Vec<String>;

    fn len(&self) -> usize {
        self.lines.len()
    }

    /// Copies out the selected lines.
    ///
    /// # Errors
    ///
    /// [`Error::IndexOutOfBounds`](crate::Error::IndexOutOfBounds) /
    /// [`Error::InvalidArg`](crate::Error::InvalidArg)
    /// (`op: "TextLineDataset::batch"`) per the [`Dataset`] contract.
    fn batch(&self, indices: &[usize]) -> Result<Vec<String>> {
        check_indices("TextLineDataset::batch", indices, self.lines.len())?;
        Ok(indices
            .iter()
            .map(|&index| self.lines[index].clone())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_exclude_their_endings_and_a_byte_order_mark() {
        let ds = TextLineDataset::from_text("\u{feff}a\r\n\nb");
        assert_eq!(ds.lines(), ["a", "", "b"]);
        assert_eq!(ds.batch(&[2, 0]).unwrap(), ["b", "a"]);
        assert!(ds.batch(&[3]).is_err());
    }
}
