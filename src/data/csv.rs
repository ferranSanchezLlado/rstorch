//! [`CsvDataset`]: numeric CSV columns as feature and target tensors.

use crate::data::dataset::{Dataset, TensorDataset};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::tensor::Tensor;
use std::path::Path;

/// A numeric CSV table as a [`Dataset`] of `(features, target)` batches.
///
/// The first record names the columns. One of them is the target and every
/// other one, in file order, is a feature, so a batch is an `F32`
/// `[batch, features]` tensor with a `[batch]` target. The table is parsed and
/// uploaded once, and batches are gathered on the device.
///
/// The format is RFC 4180: comma-separated, with `"quoted"` fields that may
/// contain commas, line breaks and doubled quotes. Lines may end in `\n` or
/// `\r\n`, and blank ones are skipped. Spaces around a name or a number do not
/// count. There is no support for missing values
/// or text columns: every cell must be a finite number.
///
/// ```
/// use rstorch::data::{CsvDataset, Dataset};
/// use rstorch::{DType, Device};
///
/// let table = "length,width,species\n5.1,3.5,0\n6.2,2.9,1\n";
/// let flowers = CsvDataset::from_text(table, "species", DType::I64, &Device::Cpu)?;
/// assert_eq!(flowers.feature_names(), ["length", "width"]);
///
/// let (x, y) = flowers.batch(&[1])?;
/// assert_eq!(x.to_vec::<f32>()?, [6.2, 2.9]);
/// assert_eq!(y.to_vec::<i64>()?, [1]);
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct CsvDataset {
    inner: TensorDataset,
    feature_names: Vec<String>,
}

impl CsvDataset {
    /// Reads the CSV file at `path`; see [`from_text`](Self::from_text).
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the file cannot be read or is not UTF-8, and as
    /// [`from_text`](Self::from_text).
    pub fn load(
        path: impl AsRef<Path>,
        target: &str,
        target_dtype: DType,
        device: &Device,
    ) -> Result<CsvDataset> {
        CsvDataset::from_text(
            &std::fs::read_to_string(path)?,
            target,
            target_dtype,
            device,
        )
    }

    /// Parses CSV `text` whose column `target` holds the targets.
    ///
    /// `target_dtype` is [`DType::I64`] for class labels, which must then be
    /// written as integers, or [`DType::F32`] for regression.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArg`] for any other `target_dtype`. [`Error::Data`],
    /// naming the line, for malformed quoting, a record whose length differs
    /// from the header's, or a cell that is not a number of the right kind,
    /// and for a header without `target` or with it twice.
    pub fn from_text(
        text: &str,
        target: &str,
        target_dtype: DType,
        device: &Device,
    ) -> Result<CsvDataset> {
        if !matches!(target_dtype, DType::I64 | DType::F32) {
            return Err(Error::InvalidArg {
                op: "CsvDataset::from_text",
                msg: format!("targets can be read as i64 or f32, not {target_dtype}"),
            });
        }
        let mut records = records(text.trim_start_matches('\u{feff}'))?.into_iter();
        let header: Vec<String> = records
            .next()
            .ok_or_else(|| Error::data("the CSV has no header"))?
            .fields
            .iter()
            .map(|name| name.trim().to_string())
            .collect();
        let mut matches = (0..header.len()).filter(|&column| header[column] == target.trim());
        let (Some(target_column), None) = (matches.next(), matches.next()) else {
            return Err(Error::data(format!(
                "the CSV header must name the target column `{target}` exactly once among its {} \
                 columns",
                header.len()
            )));
        };

        let rows = records.len();
        // Grown as rows prove to be as long as the header, whose length alone
        // says nothing about how much data there is.
        let mut features = Vec::new();
        let mut classes = Vec::new();
        let mut values = Vec::new();
        for Record { line, fields } in records {
            if fields.len() != header.len() {
                return Err(Error::data(format!(
                    "CSV line {line} has {} fields, but the header has {}",
                    fields.len(),
                    header.len()
                )));
            }
            for (column, field) in fields.iter().enumerate() {
                let cell = field.trim();
                let bad = |kind| {
                    Error::data(format!(
                        "CSV line {line}, column `{}`: `{cell:.40}` is not {kind}",
                        header[column]
                    ))
                };
                if column == target_column && target_dtype == DType::I64 {
                    classes.push(cell.parse::<i64>().map_err(|_| bad("an integer"))?);
                    continue;
                }
                let value = cell
                    .parse::<f32>()
                    .ok()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| bad("a finite number"))?;
                if column == target_column {
                    values.push(value);
                } else {
                    features.push(value);
                }
            }
        }

        let features = Tensor::from_vec(features, [rows, header.len() - 1], device)?;
        let targets = if target_dtype == DType::I64 {
            Tensor::from_vec(classes, [rows], device)?
        } else {
            Tensor::from_vec(values, [rows], device)?
        };
        let mut feature_names = header;
        feature_names.remove(target_column);
        Ok(CsvDataset {
            inner: TensorDataset::new(features, targets)?,
            feature_names,
        })
    }

    /// The feature columns' names, in the order of the feature axis.
    pub fn feature_names(&self) -> &[String] {
        &self.feature_names
    }

    /// The whole table: `[rows, features]` inputs and `[rows]` targets.
    pub fn tensors(&self) -> &TensorDataset {
        &self.inner
    }
}

impl Dataset for CsvDataset {
    type Batch = (Tensor, Tensor);

    fn len(&self) -> usize {
        self.inner.len()
    }

    /// One gather per tensor, delegated to [`TensorDataset::batch`], whose
    /// errors it reports.
    fn batch(&self, indices: &[usize]) -> Result<(Tensor, Tensor)> {
        self.inner.batch(indices)
    }
}

struct Record {
    /// The 1-based line the record starts on.
    line: usize,
    fields: Vec<String>,
}

/// Splits RFC 4180 `text` into records, skipping blank lines.
fn records(text: &str) -> Result<Vec<Record>> {
    let mut chars = text.chars().peekable();
    let mut line = 1;
    let mut records = Vec::new();
    while chars.peek().is_some() {
        let start = line;
        let mut fields = Vec::new();
        let mut blank = true;
        loop {
            let mut field = String::new();
            let quoted = chars.next_if_eq(&'"').is_some();
            if quoted {
                loop {
                    match chars.next() {
                        // A doubled quote is a literal one; a single one ends
                        // the field.
                        Some('"') if chars.next_if_eq(&'"').is_none() => break,
                        Some(c) => {
                            line += usize::from(c == '\n');
                            field.push(c);
                        }
                        None => {
                            return Err(Error::data(format!(
                                "CSV record on line {start} has a quote that is never closed"
                            )));
                        }
                    }
                }
                // Part of the line break, if that is what follows.
                let mut ahead = chars.clone();
                if ahead.next() == Some('\r') && matches!(ahead.next(), Some('\n') | None) {
                    chars.next();
                }
            } else {
                while let Some(c) = chars.next_if(|c| !matches!(c, ',' | '\n' | '"')) {
                    field.push(c);
                }
                if matches!(chars.peek(), Some('\n') | None) && field.ends_with('\r') {
                    field.pop();
                }
            }
            blank &= !quoted && field.is_empty();
            fields.push(field);
            match chars.next() {
                Some(',') => blank = false,
                Some('\n') | None => break,
                Some(_) => {
                    return Err(Error::data(format!(
                        "CSV line {line} has a quote inside a field, or text after a quoted one"
                    )));
                }
            }
        }
        line += 1;
        if !blank {
            records.push(Record {
                line: start,
                fields,
            });
        }
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: Device = Device::Cpu;

    fn fields(text: &str) -> Vec<Vec<String>> {
        let records = records(text).unwrap();
        records.into_iter().map(|record| record.fields).collect()
    }

    #[test]
    fn quoting_and_line_endings_follow_rfc_4180() {
        assert_eq!(
            fields("a,\"b,\"\"c\"\"\nd\",\r\n\r\n\"\"\n,\n\"x\"\r\ny"),
            [
                vec!["a", "b,\"c\"\nd", ""],
                vec![""],
                vec!["", ""],
                vec!["x"],
                vec!["y"],
            ]
        );
        for malformed in ["\"open", "a\"b", "\"a\"b", "\"a\"\r,b"] {
            assert!(records(malformed).is_err(), "{malformed}");
        }
    }

    #[test]
    fn the_target_can_be_any_column_and_either_kind() {
        let text = "\u{feff}y,\"a, b\", c \r\n1, 2.5 ,3e1\r\n-4,\"5\",6\r\n";
        let ds = CsvDataset::from_text(text, "y", DType::F32, &CPU).unwrap();
        assert_eq!(ds.feature_names(), ["a, b", "c"]);
        let (x, y) = ds.batch(&[0, 1]).unwrap();
        assert_eq!(x.to_vec::<f32>().unwrap(), [2.5, 30.0, 5.0, 6.0]);
        assert_eq!(y.to_vec::<f32>().unwrap(), [1.0, -4.0]);

        let ds = CsvDataset::from_text(text, "y", DType::I64, &CPU).unwrap();
        assert_eq!(ds.tensors().targets().to_vec::<i64>().unwrap(), [1, -4]);
    }

    #[test]
    fn bad_tables_are_rejected_with_their_line() {
        let error = |text| {
            CsvDataset::from_text(text, "y", DType::I64, &CPU)
                .unwrap_err()
                .to_string()
        };
        // The quoted line break makes the second record start on line 4.
        assert!(error("\"x\nx\",y\n1,2\n1\n").contains("line 4 has 1 fields"));
        assert!(error("x,y\n1,2\nNaN,2\n").contains("line 3, column `x`: `NaN`"));
        assert!(error("x,y\n1,2.0\n").contains("not an integer"));
        assert!(error("x,y\n,2\n").contains("finite number"));
        assert!(error("x,z\n1,2\n").contains("exactly once"));
        assert!(error("y,y\n1,2\n").contains("exactly once"));
        assert!(error("").contains("no header"));
        // A long header promises nothing about the rows.
        let wide = format!("{}y\n{}", ",".repeat(5000), "1\n".repeat(5000));
        assert!(error(&wide).contains("line 2 has 1 fields"));
        assert!(CsvDataset::from_text("y\n1\n", "y", DType::Bool, &CPU).is_err());
    }
}
