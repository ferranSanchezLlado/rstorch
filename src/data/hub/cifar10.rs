//! CIFAR-10: 60 000 color images of 32×32 pixels in ten classes.
//!
//! [`Cifar10`] is the raw split, parsed from the official binary archive, and
//! [`Cifar10Dataset`] turns it into tensor batches.

#[cfg(feature = "hub")]
use super::DatasetHub;
use super::DatasetResource;
use crate::data::dataset::{Dataset, check_indices};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// The CIFAR-10 cache-directory name.
pub const CIFAR10_DATASET: &str = "cifar10";

/// The official archive of the binary version, both splits in one file.
pub const CIFAR10_ARCHIVE: DatasetResource = DatasetResource::new(
    "CIFAR-10 binary archive",
    "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
    "cifar-10-binary.tar.gz",
    Some("c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"),
    Some(170_052_171),
);

/// The names of the ten classes, indexed by label.
pub const CIFAR10_CLASSES: [&str; 10] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
];

const CHANNELS: usize = 3;
const SIDE: usize = 32;
const PIXELS: usize = CHANNELS * SIDE * SIDE;

/// Which part of CIFAR-10 to load.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cifar10Split {
    /// The 50 000-image training split.
    Train,
    /// The 10 000-image test split.
    Test,
}

impl Cifar10Split {
    /// The archive members that make up this split, in order.
    #[cfg(feature = "hub")]
    fn members(self) -> &'static [&'static str] {
        match self {
            Cifar10Split::Train => &[
                "data_batch_1.bin",
                "data_batch_2.bin",
                "data_batch_3.bin",
                "data_batch_4.bin",
                "data_batch_5.bin",
            ],
            Cifar10Split::Test => &["test_batch.bin"],
        }
    }
}

/// A parsed CIFAR-10 split, held as the original bytes (3 KB per image).
#[derive(Clone)]
pub struct Cifar10 {
    /// `PIXELS` bytes per image: the red plane, then green, then blue.
    pixels: Vec<u8>,
    labels: Vec<u8>,
}

impl Cifar10 {
    /// Loads a split, downloading and caching the archive (170 MB) if
    /// necessary.
    ///
    /// Requires the `hub` feature (network access + gzip).
    ///
    /// # Errors
    ///
    /// As [`DatasetHub::ensure_resource`] and
    /// [`from_archive`](Self::from_archive).
    #[cfg(feature = "hub")]
    pub fn load(hub: &DatasetHub, split: Cifar10Split) -> Result<Cifar10> {
        Cifar10::from_archive(
            hub.ensure_resource(CIFAR10_DATASET, &CIFAR10_ARCHIVE)?,
            split,
        )
    }

    /// Parses a split out of a `cifar-10-binary.tar.gz` on disk.
    ///
    /// Requires the `hub` feature (gzip decompression).
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the file cannot be opened. [`Error::Data`] if it is not
    /// a gzipped tar archive holding every file of the split, or as
    /// [`from_records`](Self::from_records).
    #[cfg(feature = "hub")]
    pub fn from_archive(path: impl AsRef<std::path::Path>, split: Cifar10Split) -> Result<Cifar10> {
        let file = std::io::BufReader::new(std::fs::File::open(path)?);
        let records = read_tar_members(flate2::read::GzDecoder::new(file), split.members())?;
        Cifar10::from_records(&records)
    }

    /// Parses a split from the contents of its `.bin` files, one after the
    /// other: records of one label byte and 3072 pixel bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Data`] if `bytes` is not a whole number of records or a label
    /// is not a class.
    pub fn from_records(bytes: &[u8]) -> Result<Cifar10> {
        let (records, rest) = bytes.as_chunks::<{ 1 + PIXELS }>();
        if !rest.is_empty() {
            return Err(Error::data(format!(
                "CIFAR-10 data of {} bytes is not a whole number of {}-byte records",
                bytes.len(),
                1 + PIXELS
            )));
        }
        let mut pixels = Vec::with_capacity(records.len() * PIXELS);
        let mut labels = Vec::with_capacity(records.len());
        for (index, record) in records.iter().enumerate() {
            if usize::from(record[0]) >= CIFAR10_CLASSES.len() {
                return Err(Error::data(format!(
                    "CIFAR-10 label at index {index} is {}, expected a class in 0..=9",
                    record[0]
                )));
            }
            labels.push(record[0]);
            pixels.extend_from_slice(&record[1..]);
        }
        Ok(Cifar10 { pixels, labels })
    }

    /// The number of images.
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    /// Whether the split has no images.
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Every label, in order; [`CIFAR10_CLASSES`] names them.
    pub fn labels(&self) -> &[u8] {
        &self.labels
    }

    /// The pixels of image `index`, or `None` past the end: three 32×32
    /// planes (red, green, blue), each row by row.
    pub fn image(&self, index: usize) -> Option<&[u8]> {
        self.pixels
            .as_chunks::<PIXELS>()
            .0
            .get(index)
            .map(|image| &image[..])
    }
}

impl std::fmt::Debug for Cifar10 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cifar10")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// A CIFAR-10 split as a [`Dataset`] of `(F32 pixels, I64 labels)` batches of
/// shape `[batch, 3, 32, 32]` and `[batch]`.
///
/// Pixels are scaled to `[0.0, 1.0]`. The split stays in host memory as bytes,
/// a quarter of its size as `F32`, and each batch is converted and uploaded
/// when it is asked for.
///
/// ```
/// use rstorch::data::Dataset;
/// use rstorch::data::hub::{Cifar10, Cifar10Dataset};
/// use rstorch::Device;
///
/// // One record: the label, then 3072 pixels.
/// let mut record = vec![9u8];
/// record.resize(3073, 255);
/// let split = Cifar10Dataset::new(Cifar10::from_records(&record)?, &Device::Cpu);
///
/// let (x, y) = split.batch(&[0])?;
/// assert_eq!(x.dims(), &[1, 3, 32, 32]);
/// assert_eq!(x.to_vec::<f32>()?[0], 1.0);
/// assert_eq!(y.to_vec::<i64>()?, [9]);
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Cifar10Dataset {
    raw: Cifar10,
    device: Device,
}

impl Cifar10Dataset {
    /// Batches of `raw` on `device`.
    pub fn new(raw: Cifar10, device: &Device) -> Cifar10Dataset {
        Cifar10Dataset {
            raw,
            device: *device,
        }
    }

    /// Loads a split with [`Cifar10::load`], downloading it on the first run.
    ///
    /// Requires the `hub` feature (network access + gzip).
    ///
    /// # Errors
    ///
    /// As [`Cifar10::load`].
    #[cfg(feature = "hub")]
    pub fn load(hub: &DatasetHub, split: Cifar10Split, device: &Device) -> Result<Cifar10Dataset> {
        Ok(Cifar10Dataset::new(Cifar10::load(hub, split)?, device))
    }

    /// The split as raw bytes.
    pub fn raw(&self) -> &Cifar10 {
        &self.raw
    }
}

impl Dataset for Cifar10Dataset {
    type Batch = (Tensor, Tensor);

    fn len(&self) -> usize {
        self.raw.len()
    }

    /// Converts and uploads the selected images.
    ///
    /// # Errors
    ///
    /// [`Error::IndexOutOfBounds`] / [`Error::InvalidArg`]
    /// (`op: "Cifar10Dataset::batch"`) per the [`Dataset`] contract, plus
    /// anything the upload reports.
    fn batch(&self, indices: &[usize]) -> Result<(Tensor, Tensor)> {
        check_indices("Cifar10Dataset::batch", indices, self.len())?;
        let mut pixels = Vec::with_capacity(indices.len() * PIXELS);
        let mut labels = Vec::with_capacity(indices.len());
        for &index in indices {
            let image = &self.raw.pixels[index * PIXELS..][..PIXELS];
            pixels.extend(image.iter().map(|&pixel| f32::from(pixel) / 255.0));
            labels.push(i64::from(self.raw.labels[index]));
        }
        Ok((
            Tensor::from_vec(pixels, [indices.len(), CHANNELS, SIDE, SIDE], &self.device)?,
            Tensor::from_vec(labels, [indices.len()], &self.device)?,
        ))
    }
}

/// The most bytes [`read_tar_members`] will unpack, against a gzip bomb. The
/// official archive holds 184 MB.
#[cfg(feature = "hub")]
const MAX_UNPACKED_BYTES: u64 = 256 * 1024 * 1024;

/// Concatenates the `wanted` files of a tar stream in the order `wanted` lists
/// them, which need not be the archive's. Members match by file name, in
/// whatever directory they are.
///
/// This reads the plain `ustar` subset that the CIFAR-10 archive uses: no long
/// names, sparse files, or sizes past the octal field.
#[cfg(feature = "hub")]
fn read_tar_members(archive: impl std::io::Read, wanted: &[&str]) -> Result<Vec<u8>> {
    use std::io::Read as _;
    const BLOCK: u64 = 512;

    let unreadable = |source: std::io::Error| {
        let problem = match source.kind() {
            std::io::ErrorKind::UnexpectedEof => "the archive is truncated",
            _ => "the archive cannot be unpacked",
        };
        Error::data_with(format!("{problem}: {source}"), source)
    };
    let mut archive = archive.take(MAX_UNPACKED_BYTES);
    let mut found: Vec<Option<Vec<u8>>> = vec![None; wanted.len()];
    while found.iter().any(Option::is_none) {
        let mut header = [0u8; BLOCK as usize];
        archive.read_exact(&mut header).map_err(unreadable)?;
        // The end of the archive is marked by blocks of zeros.
        if header == [0; BLOCK as usize] {
            break;
        }
        let text = |field: std::ops::Range<usize>| {
            let field = &header[field];
            let end = field.iter().position(|&byte| byte == 0);
            std::str::from_utf8(&field[..end.unwrap_or(field.len())]).unwrap_or_default()
        };
        let size = u64::from_str_radix(text(124..136).trim(), 8)
            .map_err(|source| Error::data_with("the tar archive has a malformed header", source))?;
        let stored = size.next_multiple_of(BLOCK);
        let name = text(0..100).rsplit('/').next().unwrap_or_default();

        let mut member = (&mut archive).take(stored);
        let read = match wanted.iter().position(|&wanted| wanted == name) {
            Some(slot) => {
                let mut bytes = Vec::new();
                let read = member.read_to_end(&mut bytes).map_err(unreadable)? as u64;
                bytes.truncate(size as usize);
                found[slot] = Some(bytes);
                read
            }
            None => std::io::copy(&mut member, &mut std::io::sink()).map_err(unreadable)?,
        };
        if read != stored {
            return Err(Error::data(format!(
                "the tar archive is truncated inside `{name}`"
            )));
        }
    }

    let mut out = Vec::new();
    for (name, bytes) in wanted.iter().zip(found) {
        out.extend(bytes.ok_or_else(|| Error::data(format!("the tar archive has no `{name}`")))?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record of class `label` whose pixels count up from `first`.
    fn record(label: u8, first: u8) -> Vec<u8> {
        let mut record = vec![label];
        record.extend((0..PIXELS).map(|i| first.wrapping_add(i as u8)));
        record
    }

    #[test]
    fn records_become_planar_batches_in_index_order() {
        let raw = Cifar10::from_records(&[record(3, 0), record(9, 51)].concat()).unwrap();
        assert_eq!((raw.len(), raw.labels()), (2, &[3u8, 9][..]));
        assert_eq!(raw.image(1).unwrap()[..2], [51, 52]);
        assert!(raw.image(2).is_none());

        let ds = Cifar10Dataset::new(raw, &Device::Cpu);
        let (x, y) = ds.batch(&[1, 0, 1]).unwrap();
        assert_eq!(x.dims(), &[3, 3, 32, 32]);
        assert_eq!(y.to_vec::<i64>().unwrap(), [9, 3, 9]);
        let x = x.to_vec::<f32>().unwrap();
        assert_eq!((x[0], x[PIXELS], x[PIXELS + 255]), (0.2, 0.0, 1.0));
        assert!(ds.batch(&[2]).is_err());
        assert!(ds.batch(&[]).is_err());
    }

    #[test]
    fn malformed_records_are_rejected() {
        assert!(Cifar10::from_records(&record(10, 0)).is_err());
        assert!(Cifar10::from_records(&record(1, 0)[1..]).is_err());
        assert!(Cifar10::from_records(&[]).unwrap().is_empty());
    }

    #[cfg(feature = "hub")]
    mod archive {
        use super::*;
        use std::io::Write as _;

        fn tar(members: &[(&str, &[u8])]) -> Vec<u8> {
            let mut out = Vec::new();
            for (name, bytes) in members {
                let mut header = [0u8; 512];
                header[..name.len()].copy_from_slice(name.as_bytes());
                header[124..135].copy_from_slice(format!("{:011o}", bytes.len()).as_bytes());
                out.extend(header);
                out.extend(*bytes);
                out.resize(out.len().next_multiple_of(512), 0);
            }
            out.extend([0; 1024]);
            out
        }

        /// Members out of order and among others, as in the real archive.
        #[test]
        fn a_split_is_read_from_a_gzipped_tar_in_its_own_order() {
            let batches: Vec<Vec<u8>> = (0..6).map(|label| record(label, 7)).collect();
            let bytes = tar(&[
                ("cifar-10-batches-bin/", b""),
                ("cifar-10-batches-bin/data_batch_2.bin", &batches[2]),
                ("cifar-10-batches-bin/readme.html", b"<html>"),
                ("cifar-10-batches-bin/data_batch_1.bin", &batches[1]),
                ("cifar-10-batches-bin/test_batch.bin", &batches[0]),
                ("cifar-10-batches-bin/data_batch_5.bin", &batches[5]),
                ("cifar-10-batches-bin/data_batch_4.bin", &batches[4]),
                ("cifar-10-batches-bin/data_batch_3.bin", &batches[3]),
            ]);
            let path = std::env::temp_dir().join(format!("rstorch-cifar-{}", std::process::id()));
            let file = std::fs::File::create(&path).unwrap();
            let mut gzip = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
            gzip.write_all(&bytes).unwrap();
            gzip.finish().unwrap();

            let train = Cifar10::from_archive(&path, Cifar10Split::Train);
            let test = Cifar10::from_archive(&path, Cifar10Split::Test);
            std::fs::remove_file(&path).unwrap();
            assert_eq!(train.unwrap().labels(), [1, 2, 3, 4, 5]);
            assert_eq!(test.unwrap().labels(), [0]);
        }

        #[test]
        fn a_damaged_or_incomplete_archive_is_rejected() {
            let good = tar(&[("a.bin", &[1; 600]), ("b.bin", &[2; 10])]);
            let read = |bytes: &[u8], wanted: &[&str]| read_tar_members(bytes, wanted);
            assert_eq!(
                read(&good, &["b.bin", "a.bin"]).unwrap(),
                [vec![2; 10], vec![1; 600]].concat()
            );
            assert!(read(&good, &["c.bin"]).is_err());
            assert!(read(&good[..900], &["a.bin"]).is_err());
            assert!(read(&good[..900], &["b.bin"]).is_err());
            assert!(read(&good[..100], &["a.bin"]).is_err());
            assert!(read(&[b'x'; 512], &["a.bin"]).is_err());

            let gzip = flate2::read::GzDecoder::new(&b"not gzip, whatever its name"[..]);
            let error = read_tar_members(gzip, &["a.bin"]).unwrap_err();
            assert!(matches!(error, Error::Data { .. }), "{error:?}");
            assert!(error.to_string().contains("gzip"), "{error}");
        }

        /// Downloads 170 MB into the default cache, unless it is there.
        ///
        /// `cargo test --release --features hub -- --ignored cifar`
        #[test]
        #[ignore = "needs network access and downloads 170 MB"]
        fn the_official_cifar10_archive_loads() {
            let hub = DatasetHub::default_cache();
            for (split, per_class) in [(Cifar10Split::Train, 5000), (Cifar10Split::Test, 1000)] {
                let raw = Cifar10::load(&hub, split).unwrap();
                for class in 0..10u8 {
                    let count = raw.labels().iter().filter(|&&label| label == class).count();
                    assert_eq!(count, per_class, "{split:?} {class}");
                }
            }
        }
    }
}
