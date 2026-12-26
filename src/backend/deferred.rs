//! What the accelerators have in common in how they report a failure that is only
//! found once a device has run. See the module docs of [`backend`](super) for the
//! contract.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::error::{Error, Result};

/// Whether some call has returned a failure, which leaves nothing for
/// `Device::synchronize` to say about it. Everything that goes wrong with one
/// public call shares it, because the caller sees one failure.
#[derive(Clone, Default)]
pub(crate) struct Reported(Arc<AtomicBool>);

impl Reported {
    pub(crate) fn get(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    fn set(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Whether both are about the same public call.
    fn is(&self, other: &Reported) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// A failure that belongs to the results it spoiled.
pub(crate) trait Deferred: Send + Sync {
    /// The same error every time. Only looks at it: whoever returns it to the
    /// caller goes through [`report`].
    fn error(&self) -> Error;

    fn reported(&self) -> &Reported;
}

/// The error of `failure`, about to be returned to the caller.
pub(crate) fn report(failure: &(impl Deferred + ?Sized)) -> Error {
    failure.reported().set();
    failure.error()
}

/// How many times a device has begun and finished telling its results that a
/// failure was found. While one is at it, some of them know and others do not yet.
static BEGUN: AtomicU64 = AtomicU64::new(0);
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// Held by whoever passes a new failure on to the results it is behind.
pub(crate) struct Publishing(());

impl Publishing {
    pub(crate) fn begin() -> Publishing {
        BEGUN.fetch_add(1, Ordering::SeqCst);
        Publishing(())
    }
}

impl Drop for Publishing {
    fn drop(&mut self) {
        FINISHED.fetch_add(1, Ordering::SeqCst);
    }
}

/// What `look` finds when no failure is being passed on, by looking again if one
/// was. That only takes as long as marking the results does, during which nobody
/// waits for a device. If new failures keep coming in, the last look has to do.
pub(crate) fn undisturbed<T>(mut look: impl FnMut() -> Option<T>) -> Option<T> {
    const LOOKS: usize = 100;
    for _ in 0..LOOKS {
        let begun = loop {
            // In this order, so that equal numbers mean that nobody was at it.
            let finished = FINISHED.load(Ordering::SeqCst);
            let begun = BEGUN.load(Ordering::SeqCst);
            if begun == finished {
                break begun;
            }
            std::thread::yield_now();
        };
        let found = look();
        if found.is_some() || BEGUN.load(Ordering::SeqCst) == begun {
            return found;
        }
    }
    None
}

/// The failures of a device that no call has returned yet, in the order they were
/// found.
pub(crate) struct Unreported<F> {
    failures: Vec<Arc<F>>,
    /// Whether there were more than are kept. They come after `failures`, and
    /// nothing is added behind them, so that a later failure is not reported as if
    /// it were the first.
    overflowed: bool,
}

/// Most failures kept for [`Unreported`]. More only add up in a program that asks
/// for none of them.
const MOST_KEPT: usize = 1024;

impl<F> Default for Unreported<F> {
    fn default() -> Self {
        Unreported {
            failures: Vec::new(),
            overflowed: false,
        }
    }
}

impl<F: Deferred> Unreported<F> {
    pub(crate) fn push(&mut self, failure: &Arc<F>) {
        let same = |kept: &Arc<F>| kept.reported().is(failure.reported());
        if self.overflowed || failure.reported().get() || self.failures.iter().any(same) {
            return;
        }
        if self.failures.len() == MOST_KEPT {
            self.failures.retain(|failure| !failure.reported().get());
        }
        if self.failures.len() < MOST_KEPT {
            self.failures.push(Arc::clone(failure));
        } else {
            self.overflowed = true;
        }
    }

    /// Report the first of them. The caller has to start over from there, so the
    /// others are regarded as reported with it.
    ///
    /// Of those beyond [`MOST_KEPT`] it can only be said that there were some,
    /// even if all of their tensors have been read since.
    pub(crate) fn report_first(&mut self) -> Result<()> {
        let Unreported {
            failures,
            overflowed,
        } = std::mem::take(self);
        let mut unreported = failures.iter().filter(|failure| !failure.reported().get());
        if let Some(first) = unreported.next() {
            let error = report(&**first);
            unreported.for_each(|failure| failure.reported().set());
            return Err(error);
        }
        if overflowed {
            return Err(Error::Backend {
                op: "synchronize",
                msg: format!(
                    "more than {MOST_KEPT} deferred failures were waiting to be reported, and \
                     those beyond that were not kept; the results they belong to still report them"
                ),
            });
        }
        Ok(())
    }
}

thread_local! {
    static PUBLIC_CALL: RefCell<Option<PublicCall>> = const { RefCell::new(None) };
}

/// A public operation that is composed of others. What the bounds checks among
/// those leave for later is reported in its name, and once for all of them.
#[derive(Clone)]
pub(crate) struct PublicCall {
    op: &'static str,
    /// From the first check on.
    reported: RefCell<Option<Reported>>,
}

impl PublicCall {
    pub(crate) fn new(op: &'static str) -> PublicCall {
        PublicCall {
            op,
            reported: RefCell::new(None),
        }
    }

    /// Run a part of the operation.
    pub(crate) fn run<T>(&self, part: impl FnOnce() -> Result<T>) -> Result<T> {
        let outer = PUBLIC_CALL.replace(Some(self.clone()));
        let result = part();
        if let Some(call) = PUBLIC_CALL.replace(outer) {
            self.reported.swap(&call.reported);
        }
        result.map_err(|error| error.with_op(self.op))
    }

    /// The call on whose behalf the kernel `op` runs, or one of its own.
    #[cfg(any(
        all(feature = "metal", target_os = "macos"),
        all(feature = "cuda", any(target_os = "linux", target_os = "windows")),
        all(feature = "wgpu", not(target_arch = "wasm32"))
    ))]
    pub(super) fn current(op: &'static str) -> (&'static str, Reported) {
        PUBLIC_CALL.with_borrow(|call| match call {
            Some(call) => {
                let mut reported = call.reported.borrow_mut();
                (call.op, reported.get_or_insert_default().clone())
            }
            None => (op, Reported::default()),
        })
    }
}
