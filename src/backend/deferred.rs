//! What the accelerators have in common in how they report a failure that is only
//! found once a device has run. See the module docs of [`backend`](super) for the
//! contract.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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

/// The failures of a device that no call has returned yet, in the order they were
/// found.
pub(crate) struct Unreported<F> {
    failures: Vec<Arc<F>>,
    /// Whether there were more than are kept.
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
        if failure.reported().get() {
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
    pub(crate) fn report_first(&mut self) -> Result<()> {
        let Unreported {
            failures,
            overflowed,
        } = std::mem::take(self);
        let mut unreported = failures.iter().filter(|failure| !failure.reported().get());
        let Some(first) = unreported.next() else {
            if overflowed {
                return Err(Error::Backend {
                    op: "synchronize",
                    msg: format!(
                        "more than {MOST_KEPT} deferred failures were waiting to be reported, \
                         and those beyond that were not kept; the results they belong to still \
                         report them"
                    ),
                });
            }
            return Ok(());
        };
        let error = report(&**first);
        unreported.for_each(|failure| failure.reported().set());
        Err(error)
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
