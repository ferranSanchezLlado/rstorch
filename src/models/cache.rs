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
/// Storage grows in powers of two up to the model's context length, so appending
/// a token does not copy the tokens before it. Steps that record gradients are the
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

    /// Allocate room for `positions` positions from the start.
    pub(super) fn with_capacity(mut self, positions: usize) -> KvCache {
        self.capacity = positions;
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

    /// Start adding `tokens` positions, after checking that the cache came from
    /// the model identified by `model_id` and has room for them.
    pub(super) fn begin(
        &mut self,
        op: &'static str,
        model_id: &Arc<()>,
        tokens: usize,
    ) -> Result<CacheStep<'_>> {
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
        let end = self.len + tokens;
        Ok(CacheStep {
            // Powers of two, because a backend that pools its buffers by size
            // would otherwise keep one set for every length ever generated.
            capacity: end.max(self.capacity).next_power_of_two().min(self.max_len),
            end,
            shared: Vec::new(),
            cache: self,
        })
    }
}

/// Positions being added to a [`KvCache`], layer by layer.
///
/// They count as cached once [`commit`](CacheStep::commit) runs, after every
/// layer has succeeded. Dropping the step instead leaves the cache as it was.
pub(super) struct CacheStep<'a> {
    cache: &'a mut KvCache,
    /// The number of cached positions after this step.
    end: usize,
    /// How many positions a buffer allocated by this step holds.
    capacity: usize,
    /// New prefixes that a graph may hold on to, with their layer.
    shared: Vec<(usize, [Tensor; 2])>,
}

impl CacheStep<'_> {
    /// Add the `keys` and `values` of the new positions to `layer`, and return
    /// that layer's whole prefix including them.
    pub(super) fn append(
        &mut self,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
        mode: Mode,
    ) -> Result<(Tensor, Tensor)> {
        let len = self.cache.len;
        let [key_rows, value_rows] = &mut self.cache.layers[layer];
        // Attention over traced keys also captures the values, and the other
        // way around, so one traced half makes both of them shared.
        if mode.records()
            || [keys, values].iter().any(|new| new.node().is_some())
            || [&*key_rows, &*value_rows]
                .into_iter()
                .flatten()
                .any(Rows::is_traced)
        {
            let extend = |rows: &Option<Rows>, new: &Tensor| match rows {
                Some(rows) if len > 0 => {
                    Tensor::cat(&[&rows.prefix(len)?, new], POSITIONS as isize)
                }
                _ => Ok(new.clone()),
            };
            let rows = [extend(key_rows, keys)?, extend(value_rows, values)?];
            self.shared.push((layer, rows.clone()));
            let [keys, values] = rows;
            return Ok((keys, values));
        }
        // Written past `len`, where the next step overwrites it if this one
        // fails.
        Ok((
            write_rows(key_rows, len, keys, self.capacity)?,
            write_rows(value_rows, len, values, self.capacity)?,
        ))
    }

    /// Count the new positions as cached.
    pub(super) fn commit(self) {
        for (layer, rows) in self.shared {
            self.cache.layers[layer] = rows.map(|rows| Some(Rows::Shared(rows)));
        }
        self.cache.len = self.end;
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

/// Write `new` after the first `len` positions of `slot` and return them all. If
/// this takes a new buffer, it gets room for `capacity` positions.
fn write_rows(
    slot: &mut Option<Rows>,
    len: usize,
    new: &Tensor,
    capacity: usize,
) -> Result<Tensor> {
    if len == 0 {
        // Anything here was left by a failed first step, perhaps for another
        // batch size.
        *slot = None;
    }
    let end = len + new.dims()[POSITIONS];
    if let Some(Rows::Owned(buffer)) = slot
        && buffer.capacity() >= end
    {
        buffer.write(len, new)?;
        return buffer.prefix(end);
    }
    let mut buffer = Buffer::allocate(new, capacity)?;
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

    /// One committed step of a single-layer cache.
    fn step(cache: &mut KvCache, keys: &Tensor, values: &Tensor, mode: Mode) -> [Tensor; 2] {
        let model_id = Arc::clone(&cache.model_id);
        let mut step = cache.begin("test", &model_id, keys.dims()[2]).unwrap();
        let (keys, values) = step.append(0, keys, values, mode).unwrap();
        step.commit();
        [keys, values]
    }

    fn assert_same(actual: &Tensor, expected: &Tensor) {
        assert_eq!(actual.dims(), expected.dims());
        assert_eq!(
            actual.to_vec::<f32>().unwrap(),
            expected.to_vec::<f32>().unwrap()
        );
    }

    /// The point of the buffer: a step writes its own rows and nothing else.
    #[test]
    fn appending_reuses_the_buffer_until_it_is_full() {
        let all = rows(2, 24);
        // Room for 5 is rounded up to 8, and 32 is more than the cache may hold.
        for (capacity, expected) in [(0, vec![1, 2, 4, 8, 16, 24]), (5, vec![8, 16, 24])] {
            let mut cache = KvCache::new(1, 24, Arc::new(())).with_capacity(capacity);
            let (mut capacities, mut previous) = (Vec::new(), std::ptr::null());
            for position in 0..24 {
                let new = all.narrow(2, position, 1).unwrap();
                let prefixes = step(&mut cache, &new, &new, Mode::EVAL);
                for prefix in &prefixes {
                    assert_same(prefix, &all.narrow(2, 0, position + 1).unwrap());
                }
                if address(&prefixes[0]) != previous {
                    previous = address(&prefixes[0]);
                    capacities.push(prefixes[0].storage().len() / (2 * 2 * 3));
                }
            }
            assert_eq!(capacities, expected);
        }
    }

    /// Rows that a graph may refer to are never overwritten, and an unrecorded
    /// step after them goes back to writing in place.
    #[test]
    fn recorded_steps_leave_earlier_prefixes_alone() {
        let mut cache = KvCache::new(1, 8, Arc::new(()));
        let new = rows(1, 2);
        let recorded = Mode::EVAL.recorded();
        let [first, _] = step(&mut cache, &new, &new, recorded);
        let [second, _] = step(&mut cache, &new, &new, recorded);
        assert_ne!(address(&first), address(&second));
        assert!(matches!(cache.layers[0][0], Some(Rows::Shared(_))));

        let [third, _] = step(&mut cache, &new, &new, Mode::EVAL);
        assert!(matches!(cache.layers[0][0], Some(Rows::Owned(_))));
        assert_same(&third.narrow(2, 0, 4).unwrap(), &second);
    }

    /// A traced prefix keeps both halves in the graph for later steps, even if
    /// those record nothing themselves.
    #[test]
    fn a_traced_half_keeps_the_whole_layer_shared() {
        let mut cache = KvCache::new(1, 8, Arc::new(()));
        let new = rows(1, 2);
        let traced = new.traced().unwrap();
        step(&mut cache, &traced, &new, Mode::EVAL.recorded());
        let [keys, _] = step(&mut cache, &new, &new, Mode::EVAL);
        assert!(keys.node().is_some());
        for slot in &cache.layers[0] {
            assert!(matches!(slot, Some(Rows::Shared(_))));
        }
    }
}
