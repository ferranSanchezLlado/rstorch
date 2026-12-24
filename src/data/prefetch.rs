//! [`PrefetchLoader`]: a [`DataLoader`] whose batches are built ahead of time
//! on background threads.

use crate::data::dataset::Dataset;
use crate::data::loader::{DataLoader, Plan};
use crate::error::{Error, Result};
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

impl<D> DataLoader<D>
where
    D: Dataset + Send + Sync + 'static,
    D::Batch: Send + 'static,
{
    /// Build batches ahead of time on `workers` background threads, keeping at
    /// most `depth` of them finished or in progress.
    ///
    /// Worth it when [`Dataset::batch`] is expensive (decoding, augmentation,
    /// disk reads) and would otherwise stall every training step. An in-memory
    /// [`TensorDataset`](crate::data::TensorDataset) batch costs microseconds,
    /// about as much as the hand-over between threads, so it gains nothing.
    ///
    /// The batches are the ones the plain loader yields, in the same order,
    /// for any `workers` and `depth`: only *when* they are built changes. That
    /// assumes what the [`Dataset`] contract asks for, that `batch` depends on
    /// its arguments alone. `depth` bounds memory, and a `depth` below
    /// `workers` leaves threads idle; twice the worker count is a good start.
    ///
    /// The dataset moves into an [`Arc`] shared with the threads, which is why
    /// it cannot be borrowed here. To keep a handle, pass the loader an
    /// `Arc<D>`, which is a [`Dataset`] too.
    ///
    /// The workers are ordinary threads, not `rayon` tasks, so a `batch` that
    /// blocks on I/O does not take a thread from the `rayon` feature's pool.
    ///
    /// # Panics
    ///
    /// If `workers` or `depth` is `0`.
    ///
    /// ```
    /// use rstorch::data::{DataLoader, TensorDataset};
    /// # use rstorch::{DType, Device, Result, Tensor};
    /// # fn main() -> Result<()> {
    /// # let x = Tensor::zeros([10, 4], DType::F32, &Device::Cpu)?;
    /// # let y = Tensor::zeros([10], DType::I64, &Device::Cpu)?;
    /// let loader = DataLoader::new(TensorDataset::new(x, y)?, 4)
    ///     .shuffle(0)
    ///     .prefetch(2, 4);
    ///
    /// for epoch in 0..2 {
    ///     for batch in loader.batches_for_epoch(epoch) {
    ///         let (inputs, targets) = batch?;
    ///         assert_eq!(inputs.dims()[0], targets.dims()[0]);
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn prefetch(self, workers: usize, depth: usize) -> PrefetchLoader<D> {
        assert!(workers > 0, "DataLoader::prefetch: workers must be nonzero");
        assert!(depth > 0, "DataLoader::prefetch: depth must be nonzero");
        PrefetchLoader {
            loader: self.map_dataset(Arc::new),
            workers,
            depth,
        }
    }
}

/// A [`DataLoader`] that builds its batches on background threads, made by
/// [`DataLoader::prefetch`].
#[derive(Debug, Clone)]
pub struct PrefetchLoader<D> {
    loader: DataLoader<Arc<D>>,
    workers: usize,
    depth: usize,
}

impl<D> PrefetchLoader<D>
where
    D: Dataset + Send + Sync + 'static,
    D::Batch: Send + 'static,
{
    /// The loader being run ahead: its dataset, batch size and batch count,
    /// and the same batches without the threads.
    pub fn loader(&self) -> &DataLoader<Arc<D>> {
        &self.loader
    }

    /// The batches of one epoch, as [`DataLoader::batches`].
    pub fn batches(&self) -> PrefetchBatches<D::Batch> {
        self.batches_for_epoch(0)
    }

    /// The batches of epoch `epoch`, as [`DataLoader::batches_for_epoch`].
    ///
    /// The threads start here, before the first `next`, and live as long as
    /// the returned iterator.
    ///
    /// # Panics
    ///
    /// If the operating system refuses to start a thread.
    pub fn batches_for_epoch(&self, epoch: u64) -> PrefetchBatches<D::Batch> {
        self.batches_from(epoch, 0)
    }

    /// The batches of epoch `epoch` from batch number `batch` on, as
    /// [`DataLoader::batches_from`]. No thread builds the ones before.
    ///
    /// # Panics
    ///
    /// If the operating system refuses to start a thread.
    pub fn batches_from(&self, epoch: u64, batch: usize) -> PrefetchBatches<D::Batch> {
        let plan = Arc::new(self.loader.plan(epoch));
        let total = plan.num_batches();
        let first = batch.min(total);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                claimed: first,
                taken: first,
                skipped: 0,
                stopped: false,
                ready: BTreeMap::new(),
            }),
            finished: Condvar::new(),
            room: Condvar::new(),
        });
        // Built before the threads, so that a failed spawn drops it and stops
        // the ones already running.
        let mut batches = PrefetchBatches {
            shared: Arc::clone(&shared),
            total,
            workers: Vec::new(),
        };
        for worker in 0..self.workers.min(self.depth).min(total - first) {
            let dataset = Arc::clone(self.loader.dataset());
            let (plan, shared, depth) = (Arc::clone(&plan), Arc::clone(&shared), self.depth);
            let handle = std::thread::Builder::new()
                .name(format!("rstorch-data-{worker}"))
                .spawn(move || work(&*dataset, &plan, &shared, depth))
                .expect("failed to start a data loading thread");
            batches.workers.push(handle);
        }
        batches
    }
}

/// What the consumer and the workers of one epoch share.
struct Shared<B> {
    state: Mutex<State<B>>,
    /// Signalled when a batch lands in `ready`.
    finished: Condvar,
    /// Signalled when the consumer takes a batch, or stops the epoch.
    room: Condvar,
}

/// Batches are numbered in delivery order; `taken <= claimed` always. At most
/// `depth` of them are alive here: the `claimed - taken` ones ahead of the
/// consumer, and the `skipped` ones behind it.
struct State<B> {
    /// The next batch a worker will start on.
    claimed: usize,
    /// The next batch the consumer will receive.
    taken: usize,
    /// How many batches the consumer skipped that a worker is still building.
    skipped: usize,
    stopped: bool,
    /// Finished batches not taken yet, which can finish out of order.
    ready: BTreeMap<usize, Result<B>>,
}

impl<B> Shared<B> {
    /// No code that can panic runs under this lock, so a poisoned one still
    /// holds a consistent state.
    fn lock(&self) -> MutexGuard<'_, State<B>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One worker: claim the next batch number, build it, hand it over.
fn work<D: Dataset>(dataset: &D, plan: &Plan, shared: &Shared<D::Batch>, depth: usize) {
    loop {
        let number = {
            let mut state = shared
                .room
                .wait_while(shared.lock(), |state| {
                    !state.stopped
                        && state.claimed < plan.num_batches()
                        && state.claimed - state.taken + state.skipped >= depth
                })
                .unwrap_or_else(PoisonError::into_inner);
            if state.stopped || state.claimed >= plan.num_batches() {
                return;
            }
            state.claimed += 1;
            state.claimed - 1
        };
        // A panic must become an item: a worker that vanished instead would
        // leave the consumer waiting for its batch forever.
        let build = || dataset.batch_for_epoch(plan.epoch, plan.indices(number));
        let batch = catch_unwind(AssertUnwindSafe(build)).unwrap_or_else(|payload| {
            let message = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("no message");
            Err(Error::data(format!(
                "the dataset panicked while building batch {number}: {message}"
            )))
        });
        let mut state = shared.lock();
        if number >= state.taken {
            state.ready.insert(number, batch);
            drop(state);
            shared.finished.notify_one();
        } else {
            // The consumer skipped it. Its place is free once it is gone.
            drop(state);
            drop(batch);
            shared.lock().skipped -= 1;
            shared.room.notify_all();
        }
    }
}

/// The batches of one prefetched epoch: an [`ExactSizeIterator`] over
/// `Result<D::Batch>`, produced by [`PrefetchLoader::batches`].
///
/// A [`Dataset::batch`] that fails gives an `Err` item at its place in the
/// sequence, and iteration continues after it, as in
/// [`Batches`](crate::data::Batches). A `batch` that panics does the same with
/// an [`Error::Data`]. The exception is an error that a GPU only finds while
/// executing: it belongs to the device, not to a thread, so it surfaces at
/// whichever read back to the host comes next (see [`Error`]).
///
/// `nth` drops the batches it passes over, and no thread starts on one of them
/// any more. One that is being built at that moment counts towards the depth
/// until it is finished. To start an epoch late, use [`PrefetchLoader::batches_from`], which
/// never builds them.
///
/// Dropping the iterator stops the threads and waits for them, so an early
/// `break` takes as long as the batches that are being built at that moment.
pub struct PrefetchBatches<B> {
    shared: Arc<Shared<B>>,
    total: usize,
    workers: Vec<JoinHandle<()>>,
}

impl<B> Iterator for PrefetchBatches<B> {
    type Item = Result<B>;

    fn next(&mut self) -> Option<Result<B>> {
        let mut state = self.shared.lock();
        if state.taken == self.total {
            return None;
        }
        loop {
            let number = state.taken;
            if let Some(batch) = state.ready.remove(&number) {
                state.taken += 1;
                drop(state);
                self.shared.room.notify_all();
                return Some(batch);
            }
            state = self
                .shared
                .finished
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn nth(&mut self, n: usize) -> Option<Result<B>> {
        let mut state = self.shared.lock();
        let next = state.taken.saturating_add(n).min(self.total);
        let kept = state.ready.split_off(&next);
        let finished = std::mem::replace(&mut state.ready, kept);
        state.skipped += state.claimed.min(next) - state.taken;
        state.taken = next;
        state.claimed = state.claimed.max(next);
        drop(state);
        // The finished ones go here, outside of the lock. The others go in the
        // worker that is building them.
        let dropped = finished.len();
        drop(finished);
        self.shared.lock().skipped -= dropped;
        self.shared.room.notify_all();
        self.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.total - self.shared.lock().taken;
        (remaining, Some(remaining))
    }
}

impl<B> ExactSizeIterator for PrefetchBatches<B> {}

impl<B> std::iter::FusedIterator for PrefetchBatches<B> {}

impl<B> Drop for PrefetchBatches<B> {
    fn drop(&mut self) {
        self.shared.lock().stopped = true;
        self.shared.room.notify_all();
        for worker in self.workers.drain(..) {
            // `work` catches the dataset's panics, and there is nobody left to
            // report one to.
            let _ = worker.join();
        }
    }
}

impl<B> std::fmt::Debug for PrefetchBatches<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefetchBatches")
            .field("remaining", &self.len())
            .field("workers", &self.workers.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::TensorDataset;
    use crate::device::Device;
    use crate::tensor::Tensor;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// Yields the positions it was asked for, after running `hook` on the
    /// first of them.
    struct Hooked<F>(usize, F);

    impl<F: Fn(usize) -> Result<()>> Dataset for Hooked<F> {
        type Batch = Vec<usize>;

        fn len(&self) -> usize {
            self.0
        }

        fn batch(&self, indices: &[usize]) -> Result<Vec<usize>> {
            (self.1)(indices[0])?;
            Ok(indices.to_vec())
        }
    }

    /// The early batches are the slow ones, so workers finish out of order.
    #[test]
    fn every_worker_count_yields_the_serial_batches_in_order() {
        let slow_start = |first: usize| {
            std::thread::sleep(Duration::from_micros(300 - 3 * first as u64));
            Ok(())
        };
        for drop_last in [false, true] {
            for workers in 1..=8 {
                for depth in [1, 3, 16] {
                    let loader = DataLoader::new(Hooked(67, slow_start), 4)
                        .shuffle(5)
                        .drop_last(drop_last)
                        .prefetch(workers, depth);
                    for epoch in 0..2 {
                        let serial: Vec<_> = loader
                            .loader()
                            .batches_for_epoch(epoch)
                            .map(Result::unwrap)
                            .collect();
                        let ahead: Vec<_> = loader
                            .batches_for_epoch(epoch)
                            .map(Result::unwrap)
                            .collect();
                        assert_eq!(ahead, serial, "{workers} workers, depth {depth}");
                    }
                }
            }
        }
    }

    /// Every start, by `batches_from` and by `nth`, with and without threads.
    #[test]
    fn a_late_start_yields_the_rest_of_the_epoch() {
        for drop_last in [false, true] {
            let loader = DataLoader::new(Hooked(23, |_| Ok(())), 4)
                .shuffle(5)
                .drop_last(drop_last)
                .prefetch(3, 4);
            let serial = loader.loader();
            let whole: Vec<_> = serial.batches_for_epoch(2).map(Result::unwrap).collect();
            for start in 0..=whole.len() + 2 {
                let rest = whole.get(start..).unwrap_or(&[]);
                let ahead = loader.batches_from(2, start);
                assert_eq!(
                    (ahead.len(), ahead.workers.len()),
                    (rest.len(), rest.len().min(3))
                );
                assert_eq!(ahead.map(Result::unwrap).collect::<Vec<_>>(), rest);
                let plain = serial.batches_from(2, start);
                assert_eq!(plain.len(), rest.len());
                assert_eq!(plain.map(Result::unwrap).collect::<Vec<_>>(), rest);

                let mut ahead = loader.batches_for_epoch(2);
                let mut plain = serial.batches_for_epoch(2);
                for _ in 0..2 {
                    let expected = plain.nth(start).map(Result::unwrap);
                    assert_eq!(ahead.nth(start).map(Result::unwrap), expected);
                    assert_eq!(ahead.len(), plain.len());
                }
                assert_eq!(
                    serial
                        .batches_for_epoch(2)
                        .nth(start)
                        .map(Result::unwrap)
                        .as_ref(),
                    rest.first()
                );
            }
            assert!(serial.batches().nth(usize::MAX).is_none());
            assert!(loader.batches().nth(usize::MAX).is_none());
        }
    }

    #[test]
    fn a_late_start_does_not_build_what_it_skips() {
        let built = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&built);
        let dataset = Hooked(50, move |first| {
            log.lock().unwrap().push(first);
            Ok(())
        });
        let loader = DataLoader::new(dataset, 1).prefetch(4, 3);
        assert_eq!(loader.batches_from(0, 40).count(), 10);
        assert_eq!(loader.loader().batches_from(0, 40).count(), 10);
        assert!(loader.loader().batches().nth(45).is_some());
        assert!(built.lock().unwrap().drain(..).all(|first| first >= 40));

        // Threads already run here, but only as far ahead as `depth`.
        let mut batches = loader.batches();
        batches.nth(40).unwrap().unwrap();
        drop(batches);
        assert!(
            built
                .lock()
                .unwrap()
                .iter()
                .all(|&first| !(3..40).contains(&first))
        );
    }

    /// Batch 0 is being built when it is skipped. Every batch is a handle on one
    /// `Arc`, whose count says how many are alive.
    #[test]
    fn a_batch_skipped_while_it_is_built_counts_until_it_is_dropped() {
        struct Handles {
            alive: Arc<()>,
            started: Arc<Barrier>,
            released: Arc<Barrier>,
        }
        impl Dataset for Handles {
            type Batch = Arc<()>;

            fn len(&self) -> usize {
                7
            }

            fn batch(&self, indices: &[usize]) -> Result<Arc<()>> {
                if indices == [0] {
                    self.started.wait();
                    self.released.wait();
                }
                Ok(Arc::clone(&self.alive))
            }
        }
        let alive = Arc::new(());
        let (started, released) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)));
        let dataset = Handles {
            alive: Arc::clone(&alive),
            started: Arc::clone(&started),
            released: Arc::clone(&released),
        };
        let mut batches = DataLoader::new(dataset, 1).prefetch(2, 2).batches();
        started.wait();
        // Batches 0 and 1 are skipped, 2 and 3 taken and dropped.
        batches.nth(2).unwrap().unwrap();
        // The other worker goes on to build batch 3, and has to stop there:
        // with the unfinished batch 0 that makes two.
        while !batches.shared.lock().ready.contains_key(&3) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        let claimed = batches.shared.lock().claimed;
        released.wait();
        assert_eq!(claimed, 4);
        batches.next().unwrap().unwrap();
        assert_eq!(batches.by_ref().map(Result::unwrap).count(), 3);
        while !batches.workers.iter().all(JoinHandle::is_finished) {
            std::thread::yield_now();
        }
        // Finished threads have dropped the dataset, but not what is in `ready`.
        assert_eq!(Arc::strong_count(&alive), 1);
        assert!(batches.next().is_none());
    }

    #[test]
    fn tensor_batches_are_identical_to_the_serial_ones() {
        let x: Vec<f32> = (0..40).map(|v| v as f32).collect();
        let x = Tensor::from_vec(x, [20, 2], &Device::Cpu).unwrap();
        let y = Tensor::from_vec((0..20i64).collect(), [20], &Device::Cpu).unwrap();
        let loader = DataLoader::new(TensorDataset::new(x, y).unwrap(), 3)
            .shuffle(1)
            .prefetch(3, 4);
        assert_eq!(loader.batches().len(), loader.loader().num_batches());
        for (ahead, serial) in loader.batches().zip(loader.loader().batches()) {
            let ((ax, ay), (sx, sy)) = (ahead.unwrap(), serial.unwrap());
            assert_eq!(ax.to_vec::<f32>().unwrap(), sx.to_vec::<f32>().unwrap());
            assert_eq!(ay.to_vec::<i64>().unwrap(), sy.to_vec::<i64>().unwrap());
        }
    }

    /// Each worker holds an `Arc` of the dataset, so a count of one means every
    /// thread is gone and not just told to stop.
    #[test]
    fn dropping_the_iterator_early_joins_every_worker() {
        let dataset = Arc::new(Hooked(1000, |_| Ok(())));
        let loader = DataLoader::new(Arc::clone(&dataset), 1).prefetch(4, 3);
        for taken in [0, 1, 5] {
            let mut batches = loader.batches();
            for _ in 0..taken {
                batches.next().unwrap().unwrap();
            }
            assert_eq!(batches.len(), 1000 - taken);
            drop(batches);
            assert_eq!(Arc::strong_count(loader.loader().dataset()), 1);
        }
        drop(loader);
        assert_eq!(Arc::strong_count(&dataset), 1);
    }

    #[test]
    fn no_more_than_depth_batches_are_started_ahead_of_the_consumer() {
        let started = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&started);
        let dataset = Hooked(50, move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        let loader = DataLoader::new(dataset, 1).prefetch(4, 3);
        let mut batches = loader.batches();
        for taken in 0..50 {
            assert!(started.load(Ordering::SeqCst) <= taken + 3);
            batches.next().unwrap().unwrap();
        }
        assert!(batches.next().is_none());
        assert!(batches.next().is_none());
        assert_eq!(started.load(Ordering::SeqCst), 50);
    }

    #[test]
    fn errors_and_panics_arrive_at_their_place_and_the_epoch_goes_on() {
        let dataset = Hooked(10, |first| match first {
            2 => Err(Error::data("unreadable")),
            5 => panic!("item {first} is broken"),
            _ => Ok(()),
        });
        let loader = DataLoader::new(dataset, 1).prefetch(3, 4);
        let items: Vec<_> = loader.batches().collect();
        assert_eq!(items.len(), 10);
        for (position, item) in items.iter().enumerate() {
            let expected = match position {
                2 => "unreadable",
                5 => "batch 5: item 5 is broken",
                _ => {
                    assert_eq!(item.as_ref().unwrap(), &[position]);
                    continue;
                }
            };
            let error = item.as_ref().unwrap_err();
            assert!(matches!(error, Error::Data { .. }));
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn an_empty_dataset_starts_no_threads() {
        let mut batches = DataLoader::new(Hooked(0, |_| Ok(())), 4)
            .prefetch(2, 2)
            .batches();
        assert!(batches.workers.is_empty());
        assert!(batches.next().is_none());
    }
}
