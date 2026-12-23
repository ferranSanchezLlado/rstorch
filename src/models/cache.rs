//! [`KvCache`]: the keys and values an incremental decoder has already
//! projected.

use std::sync::Arc;

use crate::backend::dispatch;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::nn::Mode;
use crate::storage::Storage;
use crate::tensor::Tensor;

/// The position axis of projected keys and values, which are
/// `[batch, heads, positions, head_dim]`.
const POSITIONS: usize = 2;

/// Per-layer projected keys and values used for incremental decoding.
///
/// Construct a cache with
/// [`DecoderTransformer::empty_cache`](crate::models::DecoderTransformer::empty_cache).
/// Each call to
/// [`prefill`](crate::models::DecoderTransformer::prefill) or
/// [`logits_cached`](crate::models::DecoderTransformer::logits_cached) appends
/// its tokens to every layer; the existing prefix is attended to directly and is
/// never projected again.
///
/// Storage grows geometrically up to the model's context length, so appending a
/// token does not copy the tokens before it. Steps that record gradients are the
/// exception: they build a new prefix each time, because the graph holds on to
/// the old one.
pub struct KvCache {
    layers: Vec<[Option<Rows>; 2]>,
    len: usize,
    capacity: usize,
    max_len: usize,
    model_id: Arc<()>,
}

impl KvCache {
    /// An empty cache of `layers` layers for the model identified by
    /// `model_id`, holding at most `max_len` positions.
    pub(super) fn new(layers: usize, max_len: usize, model_id: Arc<()>) -> KvCache {
        KvCache {
            layers: (0..layers).map(|_| [None, None]).collect(),
            len: 0,
            capacity: 0,
            max_len,
            model_id,
        }
    }

    /// Make the first allocation large enough for `positions` positions.
    pub(super) fn with_capacity(mut self, positions: usize) -> KvCache {
        self.capacity = positions.min(self.max_len);
        self
    }

    /// Number of token positions currently cached in every layer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache contains no token positions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Check that this cache came from the model identified by `model_id` and
    /// has room for `tokens` more positions.
    pub(super) fn check(&self, op: &'static str, model_id: &Arc<()>, tokens: usize) -> Result<()> {
        if !Arc::ptr_eq(&self.model_id, model_id) {
            return Err(Error::InvalidArg {
                op,
                msg: "expected a cache created by this model".to_string(),
            });
        }
        if tokens > self.max_len - self.len {
            return Err(Error::InvalidArg {
                op,
                msg: format!(
                    "{tokens} more tokens after {} cached ones exceed max_seq_len {}",
                    self.len, self.max_len
                ),
            });
        }
        Ok(())
    }

    /// Write the `keys` and `values` of the positions after the cached ones into
    /// `layer`, and return that layer's whole prefix including them.
    ///
    /// The new positions only become part of the cache with
    /// [`commit`](KvCache::commit), once every layer has succeeded. Until then a
    /// failure leaves the cache as it was: what was written lies past `len`, and
    /// the next append overwrites it.
    pub(super) fn append(
        &mut self,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
        mode: Mode,
    ) -> Result<(Tensor, Tensor)> {
        // Doubling keeps the total cost of growing proportional to the final
        // length.
        let capacity = self.capacity.max(2 * self.len).min(self.max_len);
        let slots = &mut self.layers[layer];
        // Attention over traced keys also captures the values, and the other
        // way around, so one traced half makes both of them shared.
        let shared = mode.records()
            || [keys, values].iter().any(|new| new.node().is_some())
            || slots.iter().flatten().any(Rows::is_traced);
        let [key_rows, value_rows] = slots;
        Ok((
            append_rows(key_rows, self.len, keys, capacity, shared)?,
            append_rows(value_rows, self.len, values, capacity, shared)?,
        ))
    }

    /// Count `tokens` appended positions as cached.
    pub(super) fn commit(&mut self, tokens: usize) {
        self.len += tokens;
    }
}

/// The keys or the values of one layer. Only the first [`KvCache::len`]
/// positions are meaningful.
enum Rows {
    /// Written in place. Nothing else refers to the buffer between steps.
    Owned(Buffer),
    /// Possibly held by an autograd graph, so never written to.
    Shared(Tensor),
}

impl Rows {
    /// The first `len` positions.
    fn prefix(&self, len: usize) -> Result<Tensor> {
        match self {
            Rows::Owned(buffer) => buffer.prefix(len),
            Rows::Shared(rows) => rows.narrow(POSITIONS as isize, 0, len),
        }
    }

    fn is_traced(&self) -> bool {
        matches!(self, Rows::Shared(rows) if rows.node().is_some())
    }
}

/// Put `new` after the first `len` positions of `slot` and return them all,
/// `shared` telling whether a graph may hold on to the result. If this takes a
/// new buffer, it gets room for `capacity` positions.
fn append_rows(
    slot: &mut Option<Rows>,
    len: usize,
    new: &Tensor,
    capacity: usize,
    shared: bool,
) -> Result<Tensor> {
    if len == 0 {
        // Anything here was left by a failed first step, perhaps for another
        // batch size.
        *slot = None;
    }
    let end = len + new.dims()[POSITIONS];
    if shared {
        let rows = match slot {
            Some(rows) => Tensor::cat(&[&rows.prefix(len)?, new], POSITIONS as isize)?,
            None => new.clone(),
        };
        *slot = Some(Rows::Shared(rows.clone()));
        return Ok(rows);
    }

    if let Some(Rows::Owned(buffer)) = slot
        && buffer.capacity() >= end
    {
        buffer.write(len, new)?;
        return buffer.prefix(end);
    }
    let mut buffer = Buffer::allocate(new, capacity.max(end))?;
    if let Some(rows) = slot {
        buffer.write(0, &rows.prefix(len)?)?;
    }
    buffer.write(len, new)?;
    let rows = buffer.prefix(end);
    *slot = Some(Rows::Owned(buffer));
    rows
}

/// A `[batch, heads, capacity, head_dim]` buffer that is filled in place.
struct Buffer {
    storage: Storage,
    layout: Layout,
}

impl Buffer {
    /// A buffer for `capacity` positions of rows like `rows`.
    fn allocate(rows: &Tensor, capacity: usize) -> Result<Buffer> {
        let mut dims = rows.dims().to_vec();
        dims[POSITIONS] = capacity;
        let layout = Layout::contiguous(dims)?;
        let storage =
            dispatch::backend(rows.device()).full(layout.num_elements(), rows.dtype(), 0.0)?;
        Ok(Buffer { storage, layout })
    }

    fn capacity(&self) -> usize {
        self.layout.dims()[POSITIONS]
    }

    /// Write `rows` at position `start`. No tensor from [`prefix`](Self::prefix)
    /// may be alive: depending on the backend, the write would copy the whole
    /// buffer or fail.
    fn write(&mut self, start: usize, rows: &Tensor) -> Result<()> {
        const OP: &str = "KvCache";
        let region = self
            .layout
            .narrow(POSITIONS, start, rows.dims()[POSITIONS])?;
        if region.shape() != rows.shape() {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: region.shape().clone(),
                rhs: rows.shape().clone(),
            });
        }
        if self.storage.device() != rows.device() {
            return Err(Error::DeviceMismatch {
                op: OP,
                expected: self.storage.device(),
                got: rows.device(),
            });
        }
        dispatch::backend(rows.device()).copy_into(rows.ready_view()?, &mut self.storage, &region)
    }

    /// A view of the first `len` positions.
    fn prefix(&self, len: usize) -> Result<Tensor> {
        let layout = self.layout.narrow(POSITIONS, 0, len)?;
        Ok(Tensor::from_parts(self.storage.clone(), layout))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::storage::CpuStorage;

    fn rows(batch: usize, positions: usize) -> Tensor {
        let len = batch * 2 * positions * 3;
        let values = (0..len).map(|i| i as f32).collect();
        Tensor::from_vec(values, [batch, 2, positions, 3], &Device::Cpu).unwrap()
    }

    fn address(rows: &Tensor) -> *const f32 {
        match rows.storage() {
            Storage::Cpu(CpuStorage::F32(data)) => data.as_ptr(),
            _ => unreachable!("the test rows are f32 on the CPU"),
        }
    }

    /// The point of the buffer: a step writes its own rows and nothing else.
    #[test]
    fn appending_reuses_the_buffer_until_it_is_full() {
        let all = rows(2, 12);
        let mut cache = KvCache::new(1, 12, Arc::new(())).with_capacity(5);
        let mut addresses = Vec::new();
        for position in 0..12 {
            let new = all.narrow(2, position, 1).unwrap();
            let (keys, values) = cache.append(0, &new, &new, Mode::EVAL).unwrap();
            let expected = all.narrow(2, 0, position + 1).unwrap();
            for prefix in [&keys, &values] {
                assert_eq!(prefix.dims(), expected.dims());
                assert_eq!(
                    prefix.to_vec::<f32>().unwrap(),
                    expected.to_vec::<f32>().unwrap()
                );
            }
            addresses.push(address(&keys));
            drop((keys, values));
            cache.commit(1);
        }
        // Capacities 5, 10, then the maximum of 12.
        addresses.dedup();
        assert_eq!(addresses.len(), 3);
    }

    /// Rows that a graph may refer to are never overwritten, and an unrecorded
    /// step after them goes back to writing in place.
    #[test]
    fn recorded_steps_leave_earlier_prefixes_alone() {
        let mut cache = KvCache::new(1, 8, Arc::new(()));
        let new = rows(1, 2);
        let recorded = Mode::EVAL.recorded();
        let (first, _) = cache.append(0, &new, &new, recorded).unwrap();
        cache.commit(2);
        let (second, _) = cache.append(0, &new, &new, recorded).unwrap();
        cache.commit(2);
        assert_ne!(address(&first), address(&second));
        assert!(matches!(cache.layers[0][0], Some(Rows::Shared(_))));

        cache.append(0, &new, &new, Mode::EVAL).unwrap();
        assert!(matches!(cache.layers[0][0], Some(Rows::Owned(_))));
        assert_eq!(second.to_vec::<f32>().unwrap().len(), 2 * 4 * 3);
    }
}
