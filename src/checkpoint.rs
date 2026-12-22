//! The crate-internal `Tensor` ↔ `HostTensor` checkpoint bridge.
//!
//! [`persist`](crate::persist) deliberately speaks only in
//! [`HostTensor`](crate::persist::HostTensor)s: dtype + dims + contiguous
//! little-endian bytes. This neutral runtime module owns conversion for every
//! checkpoint producer and consumer without coupling persistence to live
//! tensors.
//!
//! A `HostTensor` is always canonical row-major, so the outbound direction
//! reads the tensor's *logical* order (a view of a permuted tensor converts
//! correctly) and the inbound direction produces a fresh contiguous tensor with
//! no autograd history. The public spelling is [`HostTensor::from_tensor`] and
//! [`HostTensor::to_tensor`].

use half::{bf16, f16};

use crate::device::Device;
use crate::dtype::DType;
use crate::error::Result;
use crate::persist::HostTensor;
use crate::tensor::Tensor;

/// Flatten host values into little-endian bytes.
fn pack<T, const N: usize>(values: Vec<T>, to_le: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * N);
    for v in values {
        out.extend_from_slice(&to_le(v));
    }
    out
}

/// The inverse of `pack`. `bytes.len()` is a multiple of `N` because
/// `HostTensor` validated it against its dtype at construction.
fn unpack<T, const N: usize>(bytes: &[u8], from_le: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes
        .as_chunks::<N>()
        .0
        .iter()
        .copied()
        .map(from_le)
        .collect()
}

impl HostTensor {
    /// Copy `tensor` to the host in row-major order, whatever its layout or
    /// device. Autograd history is not carried over.
    ///
    /// # Errors
    ///
    /// Whatever the backend reports for the transfer.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::persist::HostTensor;
    /// use rstorch::{Device, Tensor};
    ///
    /// let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2], &Device::Cpu)?;
    /// let host = HostTensor::from_tensor(&x.transpose(0, 1)?)?;
    /// assert_eq!(host.dims(), &[2, 2]);
    ///
    /// let back = host.to_tensor(&Device::Cpu)?;
    /// assert_eq!(back.to_vec::<f32>()?, vec![1.0, 3.0, 2.0, 4.0]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn from_tensor(tensor: &Tensor) -> Result<HostTensor> {
        to_host_tensor(tensor)
    }

    /// Build a new contiguous, untraced [`Tensor`] on `device` holding these
    /// values.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`](crate::Error::Unsupported) if `device` does not
    /// store this dtype, or any other failure the backend reports for the
    /// transfer.
    pub fn to_tensor(&self, device: &Device) -> Result<Tensor> {
        from_host_tensor(self, device)
    }

    /// Convert between float dtypes, rounding to nearest. A no-op unless both
    /// are floats, so a float never becomes an integer (or the reverse) by
    /// accident.
    ///
    /// Done on the host because no backend is guaranteed to cast between every
    /// pair of float dtypes.
    pub(crate) fn cast_float(self, to: DType) -> Result<HostTensor> {
        if self.dtype() == to || !self.dtype().is_float() || !to.is_float() {
            return Ok(self);
        }
        // `f64` represents every value of the narrower floats exactly.
        let bytes = match self.dtype() {
            DType::F16 => cast_bytes(self.bytes(), |b| f16::from_le_bytes(b).to_f64(), to),
            DType::BF16 => cast_bytes(self.bytes(), |b| bf16::from_le_bytes(b).to_f64(), to),
            DType::F32 => cast_bytes(self.bytes(), |b| f64::from(f32::from_le_bytes(b)), to),
            DType::F64 => cast_bytes(self.bytes(), f64::from_le_bytes, to),
            DType::I64 | DType::Bool => unreachable!("checked to be a float dtype"),
        };
        HostTensor::from_bytes(to, self.dims().to_vec(), bytes)
    }
}

/// `v` as an `f32` that still rounds to the right 16-bit float: an inexact
/// value is truncated and its lowest bit set, which records "not a tie" where
/// rounding to nearest could land on one. An `f32` value comes back unchanged.
///
/// `half`'s direct `f64` conversions ignore the low 32 mantissa bits, so they
/// round values just above a tie down.
fn sticky_f32(v: f64) -> f32 {
    let near = v as f32;
    let back = f64::from(near);
    if back == v || v.is_nan() {
        return near;
    }
    let truncated = near.to_bits() - u32::from(back.abs() > v.abs());
    f32::from_bits(truncated | 1)
}

fn cast_bytes<const N: usize>(bytes: &[u8], widen: impl Fn([u8; N]) -> f64, to: DType) -> Vec<u8> {
    fn map<const N: usize, const M: usize>(
        bytes: &[u8],
        f: impl Fn([u8; N]) -> [u8; M],
    ) -> Vec<u8> {
        let elements = bytes.as_chunks::<N>().0;
        let mut out = Vec::with_capacity(elements.len() * M);
        for &element in elements {
            out.extend_from_slice(&f(element));
        }
        out
    }
    match to {
        DType::F16 => map(bytes, |b| f16::from_f32(sticky_f32(widen(b))).to_le_bytes()),
        DType::BF16 => map(bytes, |b| {
            bf16::from_f32(sticky_f32(widen(b))).to_le_bytes()
        }),
        DType::F32 => map(bytes, |b| (widen(b) as f32).to_le_bytes()),
        DType::F64 => map(bytes, |b| widen(b).to_le_bytes()),
        DType::I64 | DType::Bool => unreachable!("checked to be a float dtype"),
    }
}

/// Copy `tensor` to the host as a canonical contiguous [`HostTensor`].
///
/// A host boundary: this synchronizes the backend (it is a `to_vec` underneath)
/// and is only ever on a checkpoint path.
pub(crate) fn to_host_tensor(tensor: &Tensor) -> Result<HostTensor> {
    let dtype = tensor.dtype();
    let bytes = match dtype {
        DType::F16 => pack(tensor.to_vec::<f16>()?, f16::to_le_bytes),
        DType::BF16 => pack(tensor.to_vec::<bf16>()?, bf16::to_le_bytes),
        DType::F32 => pack(tensor.to_vec::<f32>()?, f32::to_le_bytes),
        DType::F64 => pack(tensor.to_vec::<f64>()?, f64::to_le_bytes),
        DType::I64 => pack(tensor.to_vec::<i64>()?, i64::to_le_bytes),
        DType::Bool => pack(tensor.to_vec::<bool>()?, |b| [u8::from(b)]),
    };
    HostTensor::from_bytes(dtype, tensor.dims().to_vec(), bytes)
}

/// Build a fresh, contiguous, untraced tensor on `device` from `host`.
pub(crate) fn from_host_tensor(host: &HostTensor, device: &Device) -> Result<Tensor> {
    let dims = host.dims().to_vec();
    let bytes = host.bytes();
    match host.dtype() {
        DType::F16 => Tensor::from_vec(unpack(bytes, f16::from_le_bytes), dims, device),
        DType::BF16 => Tensor::from_vec(unpack(bytes, bf16::from_le_bytes), dims, device),
        DType::F32 => Tensor::from_vec(unpack(bytes, f32::from_le_bytes), dims, device),
        DType::F64 => Tensor::from_vec(unpack(bytes, f64::from_le_bytes), dims, device),
        DType::I64 => Tensor::from_vec(unpack(bytes, i64::from_le_bytes), dims, device),
        DType::Bool => Tensor::from_vec(unpack(bytes, |[b]| b != 0), dims, device),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPU: Device = Device::Cpu;

    #[test]
    fn f32_round_trips_through_the_host_form() {
        let t = Tensor::from_vec(vec![1.5f32, -2.0, 0.25, 8.0], [2, 2], &CPU).unwrap();
        let host = to_host_tensor(&t).unwrap();
        assert_eq!(host.dtype(), DType::F32);
        assert_eq!(host.dims(), &[2, 2]);
        assert_eq!(host.bytes().len(), 16);

        let back = from_host_tensor(&host, &CPU).unwrap();
        assert_eq!(back.dims(), &[2, 2]);
        assert_eq!(back.to_vec::<f32>().unwrap(), t.to_vec::<f32>().unwrap());
        // No history rides along.
        assert!(back.backward().is_err());
    }

    #[test]
    fn remaining_numeric_dtypes_round_trip() {
        let f16s =
            Tensor::from_vec(vec![f16::from_f32(1.5), f16::from_f32(-2.0)], [2], &CPU).unwrap();
        let host = to_host_tensor(&f16s).unwrap();
        assert_eq!(host.dtype(), DType::F16);
        assert_eq!(
            from_host_tensor(&host, &CPU)
                .unwrap()
                .to_vec::<f16>()
                .unwrap(),
            f16s.to_vec::<f16>().unwrap()
        );

        let bf16s =
            Tensor::from_vec(vec![bf16::from_f32(0.25), bf16::from_f32(8.0)], [2], &CPU).unwrap();
        let host = to_host_tensor(&bf16s).unwrap();
        assert_eq!(host.dtype(), DType::BF16);
        assert_eq!(
            from_host_tensor(&host, &CPU)
                .unwrap()
                .to_vec::<bf16>()
                .unwrap(),
            bf16s.to_vec::<bf16>().unwrap()
        );

        let f64s = Tensor::from_vec(vec![1.5f64, -2.0], [2], &CPU).unwrap();
        let host = to_host_tensor(&f64s).unwrap();
        assert_eq!(host.dtype(), DType::F64);
        assert_eq!(
            from_host_tensor(&host, &CPU)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            f64s.to_vec::<f64>().unwrap()
        );
    }

    #[test]
    fn i64_and_bool_round_trip() {
        let ints = Tensor::from_vec(vec![-1i64, 0, 7], [3], &CPU).unwrap();
        let host = to_host_tensor(&ints).unwrap();
        assert_eq!(
            from_host_tensor(&host, &CPU)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            vec![-1, 0, 7]
        );

        let mask = Tensor::from_vec(vec![true, false, true], [3], &CPU).unwrap();
        let host = to_host_tensor(&mask).unwrap();
        assert_eq!(host.bytes(), &[1u8, 0, 1]);
        assert_eq!(
            from_host_tensor(&host, &CPU)
                .unwrap()
                .to_vec::<bool>()
                .unwrap(),
            vec![true, false, true]
        );
    }

    #[test]
    fn scalar_and_empty_round_trip() {
        let scalar = Tensor::full((), 7.0, DType::F32, &CPU).unwrap();
        let host = to_host_tensor(&scalar).unwrap();
        assert!(host.dims().is_empty());
        assert_eq!(
            from_host_tensor(&host, &CPU)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap(),
            7.0
        );

        let empty = Tensor::zeros([0, 3], DType::F32, &CPU).unwrap();
        let host = to_host_tensor(&empty).unwrap();
        assert_eq!(host.dims(), &[0, 3]);
        assert!(host.bytes().is_empty());
        assert!(
            from_host_tensor(&host, &CPU)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_view_converts_in_logical_order() {
        // The host form is canonical row-major, so a transposed view must be
        // materialized in *its* order, not the source's.
        let t = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], &CPU).unwrap();
        let view = t.transpose(0, 1).unwrap();
        assert!(!view.is_contiguous());
        let host = to_host_tensor(&view).unwrap();
        assert_eq!(host.dims(), &[3, 2]);
        assert_eq!(
            from_host_tensor(&host, &CPU)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn a_traced_tensor_loses_its_graph() {
        let t = Tensor::from_vec(vec![1.0f32], [1], &CPU)
            .unwrap()
            .traced()
            .unwrap();
        let host = to_host_tensor(&t).unwrap();
        assert!(from_host_tensor(&host, &CPU).unwrap().backward().is_err());
    }
}
