//! Host-boundary CPU kernels: transfer, contiguous materialization,
//! fills, and dtype casts.
//!
//! Semantics are
//! specified on [`BackendOps`](crate::backend::BackendOps) — these are the
//! delegation targets of `CpuBackend`.

use std::borrow::Cow;
use std::ops::DerefMut;
use std::sync::Arc;

use super::cpu_storage;
use super::runs::Runs;
use crate::backend::View;
use crate::backend::cpu::dispatch::{CpuElement, dispatch_all};
use crate::dtype::{DType, Element, bf16_from_f64, f16_from_f64};
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::storage::{CpuStorage, Storage};

/// Incremental row-major walk over `dims`, carrying one storage index per lane.
///
/// Each lane starts at its view offset and advances with stride additions and
/// subtractions. The walk is shared by [`Runs`] and the index kernels.
/// A rank-0 walk has one position, and stepping past the end wraps to the
/// start; callers drive exactly `dims.iter().product()` positions.
///
/// The coordinates live in `C`: a `Vec` unless the caller lends a buffer.
pub(super) struct Walk<'a, const L: usize, C = Vec<usize>> {
    dims: &'a [usize],
    strides: [&'a [usize]; L],
    coords: C,
    index: [usize; L],
}

impl<'a, const L: usize> Walk<'a, L> {
    /// Start a walk at the all-zero coordinate, with lane `l` addressing
    /// `strides[l]` from `start[l]`.
    pub(super) fn new(dims: &'a [usize], strides: [&'a [usize]; L], start: [usize; L]) -> Self {
        Walk::with_coords(dims, strides, start, vec![0usize; dims.len()])
    }
}

impl<'a, const L: usize, C: DerefMut<Target = [usize]>> Walk<'a, L, C> {
    /// [`new`](Walk::new), keeping its coordinates in `coords`: one zero per
    /// axis.
    pub(super) fn with_coords(
        dims: &'a [usize],
        strides: [&'a [usize]; L],
        start: [usize; L],
        coords: C,
    ) -> Self {
        debug_assert!(strides.iter().all(|s| s.len() >= dims.len()));
        debug_assert_eq!(coords.len(), dims.len());
        Walk {
            dims,
            strides,
            coords,
            index: start,
        }
    }

    /// Move a walk still at its start to row-major position `position`.
    pub(super) fn seek(&mut self, mut position: usize) {
        for axis in (0..self.dims.len()).rev() {
            let coord = position % self.dims[axis];
            position /= self.dims[axis];
            self.coords[axis] = coord;
            for l in 0..L {
                self.index[l] += coord * self.strides[l][axis];
            }
        }
    }

    /// Lane `lane`'s storage index at the current logical position.
    #[inline]
    pub(super) fn index(&self, lane: usize) -> usize {
        self.index[lane]
    }

    /// The current coordinate on `axis`.
    #[inline]
    pub(super) fn coord(&self, axis: usize) -> usize {
        self.coords[axis]
    }

    /// Advance one logical position (rightmost axis fastest).
    #[inline]
    pub(super) fn step(&mut self) {
        let mut axis = self.coords.len();
        while axis > 0 {
            axis -= 1;
            if self.coords[axis] + 1 < self.dims[axis] {
                self.coords[axis] += 1;
                for l in 0..L {
                    self.index[l] += self.strides[l][axis];
                }
                return;
            }
            // Carry: rewind this axis. Subtracting the contribution already
            // accumulated (rather than adding a step and correcting) keeps
            // every lane's index inside its addressable range at all times.
            for l in 0..L {
                self.index[l] -= self.coords[axis] * self.strides[l][axis];
            }
            self.coords[axis] = 0;
        }
    }
}

/// The storage offset of a view whose row-major logical walk *is* the storage
/// run `offset .. offset + num_elements`, or `None` when it is not.
///
/// This is the `memcpy` predicate for [`copy_view`]: a layout qualifies when
/// every axis of size > 1 carries the canonical row-major stride (computed
/// right-to-left from a unit innermost stride). Size-1 axes are skipped
/// because their only coordinate is 0, so their stride never contributes to an
/// address — which makes this strictly more permissive than
/// `Layout::is_contiguous` (it also accepts any non-zero offset, e.g. a
/// `narrow` of the outermost axis, and an unsqueezed axis carrying a
/// non-canonical stride). Broadcast axes (stride 0 with size > 1) never
/// qualify: they repeat elements and so cannot be a straight run.
///
/// A view of no elements is the empty run at 0: its own offset may lie past the
/// end of the storage, where not even an empty slice can start.
///
/// Shared with the `super::index` kernels, which use it to seed an
/// accumulator from a dense base tensor without a coordinate walk.
pub(super) fn dense_offset(layout: &Layout) -> Option<usize> {
    if layout.num_elements() == 0 {
        return Some(0);
    }
    let mut expected = 1usize;
    for (&dim, &stride) in layout.dims().iter().zip(layout.strides()).rev() {
        if dim == 1 {
            continue;
        }
        if stride != expected {
            return None;
        }
        expected = expected.checked_mul(dim)?;
    }
    Some(layout.offset())
}

/// Copy the logical elements a view addresses out of its full backing buffer
/// `src` into a fresh row-major `Vec`.
///
/// The tiers, in cost order, all produce the same elements in the same order:
///
/// 1. **Whole-view run** ([`dense_offset`]): one `[T]::to_vec`, i.e. one
///    `memcpy`. This is the overwhelmingly common case — every freshly
///    allocated tensor and every `narrow` of the outermost axis.
/// 2. **Runs** ([`Runs`]): one `extend` per run, a `memcpy` where the run is
///    contiguous and a fill where it repeats one element.
/// 3. **Blocks** ([`copy_transposed`]): the runs jump through storage while
///    another axis is contiguous in it, as in any transpose.
fn copy_view<T: Copy>(src: &[T], layout: &Layout) -> Vec<T> {
    let total = layout.num_elements();
    if total == 0 {
        return Vec::new();
    }
    if let Some(start) = dense_offset(layout) {
        return src[start..start + total].to_vec();
    }

    let runs = Runs::new([layout]);
    let [step] = runs.steps();
    if step > 1
        && let Some(axis) = runs.strides(0).iter().position(|&stride| stride == 1)
    {
        let mut out = vec![src[layout.offset()]; total];
        copy_transposed(src, &runs, axis, &mut out);
        return out;
    }
    let mut out = Vec::with_capacity(total);
    runs.for_each(0, total, |at, [from]| match step {
        1 => out.extend_from_slice(&src[from..from + at.len()]),
        0 => out.extend(std::iter::repeat_n(src[from], at.len())),
        _ => out.extend((0..at.len()).map(|i| src[from + i * step])),
    });
    out
}

/// The row-major elements of a view, copied only if the storage does not already
/// hold them in that order.
pub(super) fn dense_elements<'a, T: Copy>(src: &'a [T], layout: &Layout) -> Cow<'a, [T]> {
    match dense_offset(layout) {
        Some(start) => Cow::Borrowed(&src[start..start + layout.num_elements()]),
        None => Cow::Owned(copy_view(src, layout)),
    }
}

/// Side of the square blocks [`copy_transposed`] works in: small enough that the
/// cache lines of a block's sources and destinations all stay resident.
const TRANSPOSE_BLOCK: usize = 16;

/// Fill `out` with the row-major elements of a view that is contiguous in
/// storage along `axis` rather than along its last one.
///
/// Going through the two axes in square blocks reads every source cache line in
/// full while it is resident, where row by row each line is loaded once per
/// element.
fn copy_transposed<T: Copy>(src: &[T], runs: &Runs<1>, axis: usize, out: &mut [T]) {
    let (dims, strides) = (runs.dims(), runs.strides(0));
    let last = dims.len() - 1;
    let (rows, cols, step) = (dims[axis], dims[last], strides[last]);
    let mut scratch = vec![0; 3 * last];
    let (places, rest) = scratch.split_at_mut(last);
    let (outer, coords) = rest.split_at_mut(last);
    let mut place = 1;
    for a in (0..last).rev() {
        place *= dims[a + 1];
        places[a] = place;
    }
    // `axis` belongs to the blocks, so the walk stays at its origin.
    outer.copy_from_slice(&dims[..last]);
    outer[axis] = 1;
    let mut walk = Walk::with_coords(outer, [strides, places], [runs.start(0), 0], coords);
    for _ in 0..out.len() / (rows * cols) {
        let (from, to) = (walk.index(0), walk.index(1));
        for top in (0..rows).step_by(TRANSPOSE_BLOCK) {
            for left in (0..cols).step_by(TRANSPOSE_BLOCK) {
                let width = TRANSPOSE_BLOCK.min(cols - left);
                for row in top..rows.min(top + TRANSPOSE_BLOCK) {
                    let from = from + row + left * step;
                    let to = to + row * places[axis] + left;
                    for (i, slot) in out[to..to + width].iter_mut().enumerate() {
                        *slot = src[from + i * step];
                    }
                }
            }
        }
        walk.step();
    }
}

/// Whether `layout` addresses **the whole of** a buffer of `len` elements, in
/// order — the one case a row-major materialization can skip entirely.
fn is_whole_buffer(layout: &Layout, len: usize) -> bool {
    layout.num_elements() == len && dense_offset(layout) == Some(0)
}

/// How one typed buffer is materialized row-major under a layout.
///
/// A trait rather than a function argument because the two implementations are
/// used at all six element types: a `fn` pointer cannot stay generic, and a
/// closure cannot carry the `for<T>` quantification.
trait Materialize {
    /// Produce the row-major buffer this view addresses.
    fn buffer<T: Copy>(&self, buf: &Arc<Vec<T>>, layout: &Layout) -> Arc<Vec<T>>;
}

/// Row-major materialization of one typed buffer under `layout`, for the
/// *host-interchange* path.
///
/// When the view is the whole buffer in order the buffer is **shared** (an
/// `Arc` bump, no copy at all). That is sound because a shared storage buffer is
/// immutable — whatever writes to a `CpuStorage` payload goes through
/// `Arc::make_mut`, and every host reader clones for itself
/// (`HostConv::try_from_cpu_storage`) — so sharing is indistinguishable from
/// copying apart from the cost. `transfer_out`'s contract is "download as a
/// contiguous `CpuStorage`", which this satisfies; it promises no fresh
/// allocation, unlike [`copy_strided`].
///
/// This is what makes `cat`/`stack` cheap: their host assembly calls
/// `transfer_out` once per part, and for the usual dense part that is now free
/// instead of a per-element gather.
struct ShareOrCopy;

impl Materialize for ShareOrCopy {
    fn buffer<T: Copy>(&self, buf: &Arc<Vec<T>>, layout: &Layout) -> Arc<Vec<T>> {
        if is_whole_buffer(layout, buf.len()) {
            return Arc::clone(buf);
        }
        Arc::new(copy_view(buf, layout))
    }
}

/// Row-major materialization into a **freshly allocated** buffer, for
/// [`copy_strided`], whose contract explicitly promises a fresh buffer.
///
/// The whole-buffer case still copies here, so `contiguous()` and the copying
/// branch of `reshape` keep handing back storage that shares nothing with
/// their input. Everything strided takes the same [`copy_view`] tiers as
/// [`ShareOrCopy`], so the fast paths are not given up — only the zero-copy
/// case is, and that case is unreachable from `copy_strided`'s callers anyway
/// (both test contiguity first).
struct CopyOwned;

impl Materialize for CopyOwned {
    fn buffer<T: Copy>(&self, buf: &Arc<Vec<T>>, layout: &Layout) -> Arc<Vec<T>> {
        if is_whole_buffer(layout, buf.len()) {
            return Arc::new(buf.as_ref().clone());
        }
        Arc::new(copy_view(buf, layout))
    }
}

/// Materialize a view into a contiguous row-major [`CpuStorage`], preserving
/// dtype.
///
/// The two callers differ only in whether the whole-buffer case may share:
/// [`transfer_out`] passes [`ShareOrCopy`], [`copy_strided`] and [`cast`] pass
/// [`CopyOwned`].
fn materialize(x: View<'_>, how: impl Materialize) -> CpuStorage {
    let storage = cpu_storage(x);
    let layout = x.layout();
    dispatch_all!(x.dtype(), E => {
        E::from_buffer(how.buffer(E::buffer(storage), layout))
    })
}

/// See [`BackendOps::transfer_in`](crate::backend::BackendOps::transfer_in).
/// For CPU this wraps the buffer unchanged.
pub(crate) fn transfer_in(host: CpuStorage) -> Storage {
    Storage::Cpu(host)
}

/// See [`BackendOps::transfer_out`](crate::backend::BackendOps::transfer_out).
pub(crate) fn transfer_out(x: View<'_>) -> CpuStorage {
    materialize(x, ShareOrCopy)
}

/// See [`BackendOps::copy_strided`](crate::backend::BackendOps::copy_strided).
pub(crate) fn copy_strided(x: View<'_>) -> Storage {
    Storage::Cpu(materialize(x, CopyOwned))
}

fn copy_into_typed<T: Copy>(src: &[T], src_layout: &Layout, dst: &mut [T], dst_layout: &Layout) {
    let len = src_layout.num_elements();
    if len == 0 {
        return;
    }
    if let (Some(from), Some(to)) = (dense_offset(src_layout), dense_offset(dst_layout)) {
        dst[to..to + len].copy_from_slice(&src[from..from + len]);
        return;
    }
    let mut walk = Walk::new(
        src_layout.dims(),
        [src_layout.strides(), dst_layout.strides()],
        [src_layout.offset(), dst_layout.offset()],
    );
    for _ in 0..len {
        dst[walk.index(1)] = src[walk.index(0)];
        walk.step();
    }
}

/// Device-independent destination-copy contract used by `cat`/`stack`.
#[allow(clippy::infallible_destructuring_match)]
pub(crate) fn copy_into(src: View<'_>, dst: &mut Storage, dst_layout: &Layout) -> Result<()> {
    if src.layout().shape() != dst_layout.shape() {
        // Destination-shaped op, so the destination is the requirement on both
        // this check and the dtype check below.
        return Err(Error::shape_mismatch(
            "copy_into",
            dst_layout.shape(),
            src.layout().shape(),
        ));
    }
    if src.dtype() != dst.dtype() {
        // The destination's dtype is likewise the requirement. Every backend
        // reports this orientation, so the message does not flip with device.
        return Err(Error::dtype_mismatch("copy_into", dst.dtype(), src.dtype()));
    }
    let src_layout = src.layout();
    let src = cpu_storage(src);
    let dst = match dst {
        Storage::Cpu(dst) => dst,
        Storage::Pending(_) => {
            return Err(Error::Backend {
                op: "copy_into",
                msg: "pending destination reached backend copy".to_string(),
            });
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        Storage::Cuda(storage) => {
            return Err(Error::DeviceMismatch {
                op: "copy_into",
                expected: crate::Device::Cpu,
                got: storage.device(),
            });
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Storage::Metal(storage) => {
            return Err(Error::DeviceMismatch {
                op: "copy_into",
                expected: crate::Device::Cpu,
                got: storage.device(),
            });
        }
        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        Storage::Wgpu(storage) => {
            return Err(Error::DeviceMismatch {
                op: "copy_into",
                expected: crate::Device::Cpu,
                got: storage.device(),
            });
        }
    };
    // The dtype guard above proves both sides carry the same variant, so one
    // dispatch addresses the pair.
    dispatch_all!(src.dtype(), E => {
        let to = Arc::make_mut(E::buffer_mut(dst));
        copy_into_typed(E::slice(src), src_layout, to.as_mut_slice(), dst_layout);
    });
    Ok(())
}

/// The error for a host buffer the allocator cannot provide.
fn unallocatable<T: Element>(op: &'static str, len: usize) -> Error {
    Error::Backend {
        op,
        msg: format!("cannot allocate {len} {} elements on the host", T::DTYPE),
    }
}

/// Build a host buffer of `len` elements from `element(index)`, in order.
///
/// The length comes straight from a caller-supplied shape, so the allocation is
/// fallible: `collect` and `vec!` abort the process on a size the allocator
/// refuses. It also happens before the first call to `element`, so a refused
/// draw consumes no randomness.
pub(crate) fn try_from_fn<T: Element>(
    op: &'static str,
    len: usize,
    element: impl FnMut(usize) -> T,
) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| unallocatable::<T>(op, len))?;
    values.extend((0..len).map(element));
    Ok(values)
}

/// `len` zeros straight from the allocator, which hands out large blocks as
/// untouched zero pages. This is what `vec![0.0; len]` does, minus the abort on
/// failure; the standard library has no stable fallible spelling of it.
fn try_zeroed<T: Element>(op: &'static str, len: usize) -> Result<Vec<T>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = std::alloc::Layout::array::<T>(len).map_err(|_| unallocatable::<T>(op, len))?;
    // SAFETY: `len` is non-zero and no `Element` is zero-sized, so `layout` has
    // a non-zero size.
    let data = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<T>();
    if data.is_null() {
        return Err(unallocatable::<T>(op, len));
    }
    // SAFETY: `data` came from the global allocator with exactly the layout of
    // a `Vec<T>` of capacity `len`, and all-zero bytes are a valid value of
    // each of the six sealed `Element` types.
    Ok(unsafe { Vec::from_raw_parts(data, len, len) })
}

/// See [`BackendOps::full`](crate::backend::BackendOps::full).
pub(crate) fn full(len: usize, dtype: DType, value: f64) -> Result<Storage> {
    const OP: &str = "full";
    // Positive zero is the all-zero bit pattern in every dtype; `-0.0` is not.
    if value.to_bits() == 0 {
        return Ok(dispatch_all!(dtype, E => { E::storage(try_zeroed::<E>(OP, len)?) }));
    }
    let storage = match dtype {
        DType::F16 => {
            let value = half::f16::from_f64(value);
            CpuStorage::F16(Arc::new(try_from_fn(OP, len, |_| value)?))
        }
        DType::BF16 => {
            let value = half::bf16::from_f64(value);
            CpuStorage::BF16(Arc::new(try_from_fn(OP, len, |_| value)?))
        }
        DType::F32 => CpuStorage::F32(Arc::new(try_from_fn(OP, len, |_| value as f32)?)),
        DType::F64 => CpuStorage::F64(Arc::new(try_from_fn(OP, len, |_| value)?)),
        DType::I64 => CpuStorage::I64(Arc::new(try_from_fn(OP, len, |_| value as i64)?)),
        DType::Bool => CpuStorage::Bool(Arc::new(try_from_fn(OP, len, |_| value != 0.0)?)),
    };
    Ok(Storage::Cpu(storage))
}

/// See [`BackendOps::cast`](crate::backend::BackendOps::cast). Covers every
/// pair of dtypes.
///
/// The source view is first materialized in row-major order, then each
/// element is converted with familiar Rust/PyTorch semantics:
/// float→int is a saturating truncation toward zero (Rust `as`), numeric→bool
/// is `x != 0`, and bool→numeric is `0`/`1`. An identity cast (`to` equals
/// the source dtype) returns a contiguous copy.
pub(crate) fn cast(x: View<'_>, to: DType) -> Storage {
    let from = x.dtype();

    // Materialize the (possibly strided) source contiguously first so the
    // per-lane conversion is a flat map. `CopyOwned`, not `ShareOrCopy`:
    // the identity lane hands `src` straight back as the result storage, and
    // this function documents that as "a contiguous copy".
    let src = materialize(x, CopyOwned);

    // One line per lane, each naming only its conversion. `convert`
    // supplies the plumbing the lanes used to spell out: borrow the source
    // elements, map, re-tag as the destination dtype.
    let out = match (from, to) {
        // Identity: a contiguous copy, no conversion.
        (DType::F16, DType::F16)
        | (DType::BF16, DType::BF16)
        | (DType::F32, DType::F32)
        | (DType::F64, DType::F64)
        | (DType::I64, DType::I64)
        | (DType::Bool, DType::Bool) => src,

        // Reduced floats <-> F32 and each other.
        (DType::F16, DType::F32) => convert(&src, half::f16::to_f32),
        (DType::F32, DType::F16) => convert(&src, half::f16::from_f32),
        (DType::BF16, DType::F32) => convert(&src, half::bf16::to_f32),
        (DType::F32, DType::BF16) => convert(&src, half::bf16::from_f32),
        (DType::F16, DType::BF16) => convert(&src, |e: half::f16| half::bf16::from_f32(e.to_f32())),
        (DType::BF16, DType::F16) => convert(&src, |e: half::bf16| half::f16::from_f32(e.to_f32())),

        // F64 <-> the narrower floats.
        (DType::F32, DType::F64) => convert(&src, |e: f32| f64::from(e)),
        (DType::F64, DType::F32) => convert(&src, |e: f64| e as f32),
        (DType::F16, DType::F64) => convert(&src, half::f16::to_f64),
        (DType::F64, DType::F16) => convert(&src, f16_from_f64),
        (DType::BF16, DType::F64) => convert(&src, half::bf16::to_f64),
        (DType::F64, DType::BF16) => convert(&src, bf16_from_f64),

        // Float <-> I64.
        (DType::F64, DType::I64) => convert(&src, |e: f64| e as i64),
        (DType::I64, DType::F64) => convert(&src, |e: i64| e as f64),
        (DType::F32, DType::I64) => convert(&src, |e: f32| e as i64),
        (DType::I64, DType::F32) => convert(&src, |e: i64| e as f32),
        (DType::F16, DType::I64) => convert(&src, |e: half::f16| e.to_f32() as i64),
        (DType::I64, DType::F16) => convert(&src, |e: i64| half::f16::from_f32(e as f32)),
        (DType::BF16, DType::I64) => convert(&src, |e: half::bf16| e.to_f32() as i64),
        (DType::I64, DType::BF16) => convert(&src, |e: i64| half::bf16::from_f32(e as f32)),

        // Float <-> Bool.
        (DType::F64, DType::Bool) => convert(&src, |e: f64| e != 0.0),
        (DType::Bool, DType::F64) => convert(&src, |e: bool| if e { 1.0f64 } else { 0.0 }),
        (DType::F32, DType::Bool) => convert(&src, |e: f32| e != 0.0),
        (DType::Bool, DType::F32) => convert(&src, |e: bool| if e { 1.0f32 } else { 0.0 }),
        (DType::F16, DType::Bool) => convert(&src, |e: half::f16| e.to_f32() != 0.0),
        (DType::Bool, DType::F16) => convert(&src, |e: bool| {
            half::f16::from_f32(if e { 1.0 } else { 0.0 })
        }),
        (DType::BF16, DType::Bool) => convert(&src, |e: half::bf16| e.to_f32() != 0.0),
        (DType::Bool, DType::BF16) => convert(&src, |e: bool| {
            half::bf16::from_f32(if e { 1.0 } else { 0.0 })
        }),

        // I64 <-> Bool.
        (DType::I64, DType::Bool) => convert(&src, |e: i64| e != 0),
        (DType::Bool, DType::I64) => convert(&src, |e: bool| i64::from(e)),
    };

    Storage::Cpu(out)
}

/// One cast lane: map every element of a materialized `S` buffer through `f`
/// and re-tag the result as `D` storage.
///
/// `src` is the already-materialized source, so the dtype it carries is `S` by
/// construction — the lane table above selects both type parameters from the
/// same `(from, to)` pair it matched on.
fn convert<S: CpuElement, D: CpuElement>(src: &CpuStorage, f: impl Fn(S) -> D) -> CpuStorage {
    D::cpu_storage(S::slice(src).iter().copied().map(f).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Shape;
    use std::sync::Arc;

    // ------------------------------------------------------------------
    // Helpers: build storage/layout pairs and read results back.
    // ------------------------------------------------------------------

    fn f32_storage(v: Vec<f32>) -> Storage {
        Storage::Cpu(CpuStorage::F32(Arc::new(v)))
    }
    fn i64_storage(v: Vec<i64>) -> Storage {
        Storage::Cpu(CpuStorage::I64(Arc::new(v)))
    }

    fn as_f32(s: &CpuStorage) -> Vec<f32> {
        match s {
            CpuStorage::F32(v) => v.as_ref().clone(),
            other => panic!("expected F32, got {}", other.dtype()),
        }
    }
    fn as_i64(s: &CpuStorage) -> Vec<i64> {
        match s {
            CpuStorage::I64(v) => v.as_ref().clone(),
            other => panic!("expected I64, got {}", other.dtype()),
        }
    }
    fn as_bool(s: &CpuStorage) -> Vec<bool> {
        match s {
            CpuStorage::Bool(v) => v.as_ref().clone(),
            other => panic!("expected Bool, got {}", other.dtype()),
        }
    }

    fn cpu(storage: &Storage) -> &CpuStorage {
        match storage {
            Storage::Cpu(s) => s,
            Storage::Pending(_) => panic!("pending storage in cpu test"),
            #[cfg(any(
                all(feature = "metal", target_os = "macos"),
                all(feature = "cuda", any(target_os = "linux", target_os = "windows")),
                all(feature = "wgpu", not(target_arch = "wasm32"))
            ))]
            _ => panic!("expected CPU storage"),
        }
    }

    // ------------------------------------------------------------------
    // transfer_in / transfer_out round-trip (contiguous)
    // ------------------------------------------------------------------

    #[test]
    fn transfer_in_wraps_unchanged() {
        let host = CpuStorage::F32(Arc::new(vec![1.0, 2.0, 3.0]));
        let dev = transfer_in(host);
        assert_eq!(as_f32(cpu(&dev)), vec![1.0, 2.0, 3.0]);
        assert_eq!(dev.device(), crate::device::Device::Cpu);
    }

    #[test]
    fn round_trip_contiguous() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let storage = f32_storage(data.clone());
        let layout = Layout::contiguous([2, 3]).unwrap();
        let view = View::new(&storage, &layout);
        let out = transfer_out(view);
        assert_eq!(as_f32(&out), data);
    }

    #[test]
    fn round_trip_scalar() {
        let storage = f32_storage(vec![42.0]);
        let layout = Layout::contiguous(()).unwrap();
        let view = View::new(&storage, &layout);
        let out = transfer_out(view);
        assert_eq!(as_f32(&out), vec![42.0]);
    }

    #[test]
    fn round_trip_empty() {
        let storage = f32_storage(vec![]);
        let layout = Layout::contiguous([0, 3]).unwrap();
        let view = View::new(&storage, &layout);
        let out = transfer_out(view);
        assert!(as_f32(&out).is_empty());
    }

    // ------------------------------------------------------------------
    // transfer_out / copy_strided materialize strided/permuted/broadcast
    // views into contiguous row-major order.
    // ------------------------------------------------------------------

    #[test]
    fn materialize_transposed_view() {
        // Row-major [2,3] buffer, transposed to [3,2]: the contiguous
        // materialization must reorder into the transposed row-major walk.
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [[1,2,3],[4,5,6]]
        let storage = f32_storage(data);
        let layout = Layout::contiguous([2, 3]).unwrap().transpose(0, 1).unwrap();
        assert_eq!(layout.dims(), &[3, 2]);
        let view = View::new(&storage, &layout);
        // Row-major walk of the [3,2] transposed view: (0,0)=1 (0,1)=4
        // (1,0)=2 (1,1)=5 (2,0)=3 (2,1)=6.
        let out = transfer_out(view);
        assert_eq!(as_f32(&out), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn materialize_permuted_view() {
        let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
        let storage = f32_storage(data.clone());
        let base = Layout::contiguous([2, 3, 4]).unwrap();
        let perm = base.permute(&[2, 0, 1]).unwrap(); // dims [4,2,3]
        let view = View::new(&storage, &perm);
        let out = copy_strided(view);
        // Reference: enumerate the permuted logical coords and read the base
        // element at the un-permuted coordinate.
        let base_strides = base.strides().to_vec();
        let mut expected = Vec::new();
        for i in 0..4 {
            for j in 0..2 {
                for k in 0..3 {
                    // permuted coord (i,j,k) -> base coord (j,k,i)
                    let idx = j * base_strides[0] + k * base_strides[1] + i * base_strides[2];
                    expected.push(data[idx]);
                }
            }
        }
        assert_eq!(as_f32(cpu(&out)), expected);
    }

    #[test]
    fn materialize_narrowed_view() {
        // [4,5] contiguous, narrow axis 1 to [1,3): a strided, offset view.
        let data: Vec<f32> = (0..20).map(|x| x as f32).collect();
        let storage = f32_storage(data.clone());
        let layout = Layout::contiguous([4, 5]).unwrap().narrow(1, 1, 3).unwrap();
        assert_eq!(layout.dims(), &[4, 3]);
        let view = View::new(&storage, &layout);
        let out = transfer_out(view);
        let mut expected = Vec::new();
        for row in 0..4 {
            for col in 1..4 {
                expected.push(data[row * 5 + col]);
            }
        }
        assert_eq!(as_f32(&out), expected);
    }

    #[test]
    fn materialize_broadcast_view() {
        // [1,3] broadcast to [2,4,3]: stride-0 axes must repeat elements.
        let data = vec![10.0f32, 20.0, 30.0];
        let storage = f32_storage(data.clone());
        let layout = Layout::contiguous([1, 3])
            .unwrap()
            .broadcast_to(&Shape::from([2, 4, 3]))
            .unwrap();
        let view = View::new(&storage, &layout);
        let out = copy_strided(view);
        // Every (leading, expanded) coordinate maps to data[col].
        let mut expected = Vec::new();
        for _ in 0..2 {
            for _ in 0..4 {
                for &e in &data {
                    expected.push(e);
                }
            }
        }
        assert_eq!(as_f32(cpu(&out)), expected);
        assert_eq!(cpu(&out).len(), 24);
    }

    #[test]
    fn copy_strided_result_is_contiguous_reusable() {
        // The materialized copy walked with a fresh contiguous layout must
        // reproduce the same elements: i.e. it is genuinely row-major.
        let data: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let storage = f32_storage(data);
        let src_layout = Layout::contiguous([3, 4]).unwrap().transpose(0, 1).unwrap();
        let view = View::new(&storage, &src_layout);
        let copied = copy_strided(view);

        // Re-view the copy contiguously in the transposed shape and compare
        // element-for-element against a second transfer_out of the source.
        let expected = as_f32(&transfer_out(View::new(&storage, &src_layout)));
        let new_layout = Layout::contiguous([4, 3]).unwrap();
        let got = as_f32(&transfer_out(View::new(&copied, &new_layout)));
        assert_eq!(got, expected);
    }

    // ------------------------------------------------------------------
    // Fast paths: the three copy tiers must all agree with the naive
    // per-element gather they replaced, and the whole-buffer case must not
    // copy at all.
    // ------------------------------------------------------------------

    /// The original implementation: enumerate every logical position and read
    /// `offset + Σ coord[a] * stride[a]`. The reference every tier of
    /// [`copy_view`] is checked against.
    fn naive_gather(src: &[f32], layout: &Layout) -> Vec<f32> {
        let dims = layout.dims();
        let strides = layout.strides();
        let total = layout.num_elements();
        let mut out = Vec::with_capacity(total);
        let mut coords = vec![0usize; dims.len()];
        for _ in 0..total {
            let mut idx = layout.offset();
            for (c, s) in coords.iter().zip(strides.iter()) {
                idx += c * s;
            }
            out.push(src[idx]);
            let mut axis = dims.len();
            while axis > 0 {
                axis -= 1;
                coords[axis] += 1;
                if coords[axis] < dims[axis] {
                    break;
                }
                coords[axis] = 0;
            }
        }
        out
    }

    #[test]
    fn copy_view_matches_the_naive_gather_on_every_layout_shape() {
        let data: Vec<f32> = (0..120).map(|x| x as f32).collect();
        let base3 = Layout::contiguous([2, 3, 4]).unwrap();
        let cases: Vec<(&str, Layout)> = vec![
            ("contiguous", base3.clone()),
            ("scalar", Layout::contiguous(()).unwrap()),
            ("empty", Layout::contiguous([0, 5]).unwrap()),
            // Dense with a non-zero offset: the `memcpy` tier.
            ("outer narrow", base3.narrow(0, 1, 1).unwrap()),
            // Row runs: the trailing axes stay contiguous.
            ("inner narrow", base3.narrow(1, 1, 2).unwrap()),
            ("transposed outer", base3.transpose(0, 1).unwrap()),
            (
                "broadcast leading",
                Layout::contiguous([1, 4])
                    .unwrap()
                    .broadcast_to(&Shape::from([3, 2, 4]))
                    .unwrap(),
            ),
            // Run length 1: the element-at-a-time tier.
            ("transposed inner", base3.transpose(1, 2).unwrap()),
            (
                "broadcast innermost",
                Layout::contiguous([3, 1])
                    .unwrap()
                    .broadcast_to(&Shape::from([3, 4]))
                    .unwrap(),
            ),
            ("permuted", base3.permute(&[2, 0, 1]).unwrap()),
            // A size-1 axis whose stride is not the canonical one still
            // qualifies as dense: its only coordinate is 0.
            (
                "size-1 axis, odd stride",
                Layout::from_parts(Shape::from([1, 6]), vec![99usize, 1].into_boxed_slice(), 3)
                    .unwrap(),
            ),
        ];
        for (name, layout) in cases {
            let got = copy_view(&data, &layout);
            assert_eq!(got, naive_gather(&data, &layout), "{name}");
            assert_eq!(got.len(), layout.num_elements(), "{name}: length");
        }
    }

    #[test]
    fn transfer_out_shares_a_whole_contiguous_buffer_instead_of_copying() {
        let buf = Arc::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let storage = Storage::Cpu(CpuStorage::F32(Arc::clone(&buf)));
        let layout = Layout::contiguous([2, 3]).unwrap();
        let out = transfer_out(View::new(&storage, &layout));
        match &out {
            CpuStorage::F32(v) => assert!(
                Arc::ptr_eq(v, &buf),
                "a whole-buffer contiguous view must be shared, not copied"
            ),
            other => panic!("expected F32, got {}", other.dtype()),
        }

        // A partial view of the same buffer must *not* share it: it has to be
        // the narrowed window's own row-major buffer.
        let part = layout.narrow(0, 1, 1).unwrap();
        let out = transfer_out(View::new(&storage, &part));
        match &out {
            CpuStorage::F32(v) => {
                assert!(!Arc::ptr_eq(v, &buf));
                assert_eq!(v.as_ref(), &vec![4.0, 5.0, 6.0]);
            }
            other => panic!("expected F32, got {}", other.dtype()),
        }
    }

    #[test]
    fn copy_strided_always_allocates_even_for_a_whole_contiguous_buffer() {
        // `BackendOps::copy_strided` documents a *fresh* buffer, so unlike
        // `transfer_out` it must not take the sharing shortcut: `contiguous()`
        // and the copying branch of `reshape` are specified to hand back
        // storage that shares nothing with their input.
        let buf = Arc::new(vec![1.0f32, 2.0, 3.0, 4.0]);
        let storage = Storage::Cpu(CpuStorage::F32(Arc::clone(&buf)));
        let layout = Layout::contiguous([2, 2]).unwrap();
        let out = copy_strided(View::new(&storage, &layout));
        match &out {
            Storage::Cpu(CpuStorage::F32(v)) => {
                assert!(!Arc::ptr_eq(v, &buf), "copy_strided must allocate");
                assert_eq!(v.as_ref(), buf.as_ref(), "…with the same elements");
            }
            other => panic!("expected a CPU F32 storage, got {:?}", other.dtype()),
        }
    }

    #[test]
    fn dense_offset_accepts_offsets_and_rejects_reordering() {
        let base = Layout::contiguous([4, 5]).unwrap();
        assert_eq!(dense_offset(&base), Some(0));
        // Narrowing the outermost axis keeps a single run, at an offset.
        assert_eq!(dense_offset(&base.narrow(0, 2, 2).unwrap()), Some(10));
        // An empty view reads nothing, wherever it starts.
        let past_the_end = base.narrow(0, 4, 0).unwrap().narrow(1, 1, 1).unwrap();
        assert!(past_the_end.offset() > base.num_elements());
        assert_eq!(dense_offset(&past_the_end), Some(0));
        // Narrowing an inner axis leaves gaps.
        assert_eq!(dense_offset(&base.narrow(1, 1, 2).unwrap()), None);
        // Transposing reorders; broadcasting repeats.
        assert_eq!(dense_offset(&base.transpose(0, 1).unwrap()), None);
        assert_eq!(
            dense_offset(
                &Layout::contiguous([1, 5])
                    .unwrap()
                    .broadcast_to(&Shape::from([4, 5]))
                    .unwrap()
            ),
            None
        );
    }

    // ------------------------------------------------------------------
    // full
    // ------------------------------------------------------------------

    #[test]
    fn full_fills_each_dtype() {
        assert_eq!(
            as_f32(cpu(&full(3, DType::F32, 2.5).unwrap())),
            vec![2.5, 2.5, 2.5]
        );
        assert_eq!(as_i64(cpu(&full(2, DType::I64, 7.0).unwrap())), vec![7, 7]);
        // Bool: non-zero is true, zero is false.
        assert_eq!(
            as_bool(cpu(&full(2, DType::Bool, 1.0).unwrap())),
            vec![true, true]
        );
        assert_eq!(
            as_bool(cpu(&full(2, DType::Bool, 0.0).unwrap())),
            vec![false, false]
        );
        // Zero-length fill.
        assert!(as_f32(cpu(&full(0, DType::F32, 1.0).unwrap())).is_empty());
    }

    #[test]
    fn full_narrows_float_to_int_truncating() {
        // f64 -> i64 truncates toward zero.
        assert_eq!(as_i64(cpu(&full(1, DType::I64, 2.9).unwrap())), vec![2]);
        assert_eq!(as_i64(cpu(&full(1, DType::I64, -2.9).unwrap())), vec![-2]);
    }

    // ------------------------------------------------------------------
    // cast: supported lanes
    // ------------------------------------------------------------------

    #[test]
    fn cast_f32_to_i64_truncates_toward_zero() {
        let storage = f32_storage(vec![1.9, -1.9, 0.0, 3.2]);
        let layout = Layout::contiguous([4]).unwrap();
        let out = cast(View::new(&storage, &layout), DType::I64);
        assert_eq!(as_i64(cpu(&out)), vec![1, -1, 0, 3]);
    }

    #[test]
    fn cast_i64_to_f32() {
        let storage = i64_storage(vec![0, -5, 42]);
        let layout = Layout::contiguous([3]).unwrap();
        let out = cast(View::new(&storage, &layout), DType::F32);
        assert_eq!(as_f32(cpu(&out)), vec![0.0, -5.0, 42.0]);
    }

    #[test]
    fn cast_f32_bool_round_trip() {
        let storage = f32_storage(vec![0.0, 1.0, -3.0, 0.0]);
        let layout = Layout::contiguous([4]).unwrap();
        let to_bool = cast(View::new(&storage, &layout), DType::Bool);
        assert_eq!(as_bool(cpu(&to_bool)), vec![false, true, true, false]);
        // Bool -> F32 yields 0.0 / 1.0.
        let back = cast(View::new(&to_bool, &layout), DType::F32);
        assert_eq!(as_f32(cpu(&back)), vec![0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn cast_i64_bool_round_trip() {
        let storage = i64_storage(vec![0, 5, -1, 0]);
        let layout = Layout::contiguous([4]).unwrap();
        let to_bool = cast(View::new(&storage, &layout), DType::Bool);
        assert_eq!(as_bool(cpu(&to_bool)), vec![false, true, true, false]);
        let back = cast(View::new(&to_bool, &layout), DType::I64);
        assert_eq!(as_i64(cpu(&back)), vec![0, 1, 1, 0]);
    }

    #[test]
    fn cast_identity_is_a_copy() {
        let storage = f32_storage(vec![1.0, 2.0, 3.0]);
        let layout = Layout::contiguous([3]).unwrap();
        let out = cast(View::new(&storage, &layout), DType::F32);
        assert_eq!(as_f32(cpu(&out)), vec![1.0, 2.0, 3.0]);

        let buffer = Arc::new(vec![half::bf16::from_f32(1.0); 3]);
        let storage = Storage::Cpu(CpuStorage::BF16(Arc::clone(&buffer)));
        let out = cast(View::new(&storage, &layout), DType::BF16);
        let Storage::Cpu(CpuStorage::BF16(out)) = out else {
            panic!("expected bf16")
        };
        assert!(!Arc::ptr_eq(&buffer, &out));
        assert_eq!(buffer.as_ref(), out.as_ref());
    }

    #[test]
    fn cast_materializes_strided_source() {
        // Casting a transposed view must materialize in row-major order.
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [[1,2,3],[4,5,6]]
        let storage = f32_storage(data);
        let layout = Layout::contiguous([2, 3]).unwrap().transpose(0, 1).unwrap();
        let out = cast(View::new(&storage, &layout), DType::I64);
        // Transposed row-major walk: 1,4,2,5,3,6 truncated to i64.
        assert_eq!(as_i64(cpu(&out)), vec![1, 4, 2, 5, 3, 6]);

        let reduced = cast(View::new(&storage, &layout), DType::BF16);
        let dense = Layout::contiguous([3, 2]).unwrap();
        let back = cast(View::new(&reduced, &dense), DType::F32);
        assert_eq!(as_f32(cpu(&back)), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    // ------------------------------------------------------------------
    // cast: the full dtype matrix
    // ------------------------------------------------------------------

    #[test]
    fn reduced_cast_matrix_covers_float_integer_and_bool_lanes() {
        let layout = Layout::contiguous([4]).unwrap();
        for reduced in [DType::F16, DType::BF16] {
            let source = cast(
                View::new(&f32_storage(vec![0.0, 1.75, -2.25, 3.5]), &layout),
                reduced,
            );
            let f32s = cast(View::new(&source, &layout), DType::F32);
            assert_eq!(as_f32(cpu(&f32s)), vec![0.0, 1.75, -2.25, 3.5]);

            let ints = cast(View::new(&source, &layout), DType::I64);
            assert_eq!(as_i64(cpu(&ints)), vec![0, 1, -2, 3]);
            let from_ints = cast(View::new(&ints, &layout), reduced);
            let ints_back = cast(View::new(&from_ints, &layout), DType::F32);
            assert_eq!(as_f32(cpu(&ints_back)), vec![0.0, 1.0, -2.0, 3.0]);

            let bools = cast(View::new(&source, &layout), DType::Bool);
            assert_eq!(as_bool(cpu(&bools)), vec![false, true, true, true]);
            let from_bools = cast(View::new(&bools, &layout), reduced);
            let bools_back = cast(View::new(&from_bools, &layout), DType::F32);
            assert_eq!(as_f32(cpu(&bools_back)), vec![0.0, 1.0, 1.0, 1.0]);
        }

        let f16 = cast(
            View::new(&f32_storage(vec![0.5, -1.5, 2.0, 4.0]), &layout),
            DType::F16,
        );
        let bf16 = cast(View::new(&f16, &layout), DType::BF16);
        let round_trip = cast(View::new(&bf16, &layout), DType::F16);
        let round_trip_f32 = cast(View::new(&round_trip, &layout), DType::F32);
        assert_eq!(as_f32(cpu(&round_trip_f32)), vec![0.5, -1.5, 2.0, 4.0]);
    }

    #[test]
    fn every_dtype_pair_casts() {
        const DTYPES: [DType; 6] = [
            DType::F16,
            DType::BF16,
            DType::F32,
            DType::F64,
            DType::I64,
            DType::Bool,
        ];
        // Exact in every float dtype, so only the integer and bool lanes
        // change a value.
        let values = [0.0, 1.0, -3.0, 2.75, -0.5];
        let through = |dtype: DType, v: f64| match dtype {
            DType::I64 => v.trunc(),
            DType::Bool => f64::from(u8::from(v != 0.0)),
            _ => v,
        };
        let layout = Layout::contiguous([values.len()]).unwrap();
        let start = Storage::Cpu(CpuStorage::F64(Arc::new(values.to_vec())));
        for from in DTYPES {
            for to in DTYPES {
                let source = cast(View::new(&start, &layout), from);
                let out = cast(View::new(&source, &layout), to);
                assert_eq!((source.dtype(), out.dtype()), (from, to));
                let back = cast(View::new(&out, &layout), DType::F64);
                let CpuStorage::F64(back) = cpu(&back) else {
                    panic!("expected F64")
                };
                let want = values.map(|v| through(to, through(from, v)));
                assert_eq!(back.as_slice(), want, "{from} -> {to}");
            }
        }
    }

    /// Just off a midpoint, by less than `f32` can see: the bits that break the
    /// tie are the ones a careless narrowing drops.
    #[test]
    fn f64_casts_round_correctly_beside_a_midpoint() {
        for (to, half_step) in [(DType::BF16, 2f64.powi(-8)), (DType::F16, 2f64.powi(-11))] {
            let step = 2.0 * half_step;
            let hair = 2f64.powi(-45);
            let above = 1.0 + half_step + hair;
            let values = vec![above, -above, 1.0 + half_step, 1.0 + half_step - hair];
            let layout = Layout::contiguous([4]).unwrap();
            let wide = Storage::Cpu(CpuStorage::F64(Arc::new(values)));
            let narrow = cast(View::new(&wide, &layout), to);
            let back = cast(View::new(&narrow, &layout), DType::F64);
            let CpuStorage::F64(back) = cpu(&back) else {
                panic!("expected F64")
            };
            let want = [1.0 + step, -1.0 - step, 1.0, 1.0];
            assert_eq!(back.as_slice(), want, "{to}");
        }
    }

    #[test]
    fn f64_casts_round_saturate_and_keep_their_width() {
        let layout = Layout::contiguous([3]).unwrap();
        let wide = Storage::Cpu(CpuStorage::F64(Arc::new(vec![0.1, 1e300, f64::NAN])));
        let narrow = cast(View::new(&wide, &layout), DType::F32);
        let narrow = as_f32(cpu(&narrow));
        assert_eq!(narrow[..2], [0.1f32, f32::INFINITY]);
        assert!(narrow[2].is_nan());
        let ints = cast(View::new(&wide, &layout), DType::I64);
        assert_eq!(as_i64(cpu(&ints)), vec![0, i64::MAX, 0]);

        // 2^24 + 1 is where a detour through f32 would lose the last bit.
        let odd = i64_storage(vec![16_777_217, -16_777_217, 0]);
        let odd = cast(View::new(&odd, &layout), DType::F64);
        let odd = cast(View::new(&odd, &layout), DType::I64);
        assert_eq!(as_i64(cpu(&odd)), vec![16_777_217, -16_777_217, 0]);
    }
}
