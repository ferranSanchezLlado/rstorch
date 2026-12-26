//! Bounds checks that a backend cannot read back as they complete, so that every
//! storage has to carry the ones it depends on. See the module docs of
//! [`backend`](super) for the contract they implement.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use super::deferred::{self, Deferred, PublicCall, Reported, Unreported};
use crate::error::{Error, Result};

/// Unread verdicts there may be on a device, and so behind one storage, before
/// they have to be read.
pub(crate) const MAX_PENDING_VALIDATIONS: usize = 256;

/// The bounds check of one indexing dispatch, shared by every storage computed
/// from its result.
pub(crate) struct Validation<S> {
    /// Where the device writes the outcome.
    pub(crate) status: S,
    pub(crate) op: &'static str,
    pub(crate) axis: usize,
    pub(crate) bound: usize,
    /// The offending index, or `None` if there was none; unset until `status`
    /// has been read back.
    pub(crate) verdict: OnceLock<Option<i64>>,
    /// The checks behind the operands, until the verdict is known. If one of
    /// them failed, that is what the result reports, and not this one.
    behind: Mutex<Validations<S>>,
    reported: Reported,
}

/// The checks a storage depends on.
pub(crate) type Validations<S> = Arc<Vec<Arc<Validation<S>>>>;

impl<S> Validation<S> {
    /// The check of an operation on operands that depend on `behind`.
    pub(crate) fn new(
        status: S,
        op: &'static str,
        axis: usize,
        bound: usize,
        behind: &Validations<S>,
    ) -> Arc<Validation<S>> {
        let (op, reported) = PublicCall::current(op);
        Arc::new(Validation {
            status,
            op,
            axis,
            bound,
            verdict: OnceLock::new(),
            behind: Mutex::new(Arc::clone(behind)),
            reported,
        })
    }

    fn failed(&self) -> bool {
        matches!(self.verdict.get(), Some(Some(_)))
    }
}

impl<S: Send + Sync> Deferred for Validation<S> {
    fn error(&self) -> Error {
        // Only a check that failed is ever handed out as a failure.
        let index = self.verdict.get().copied().flatten().unwrap_or_default();
        Error::IndexOutOfBounds {
            op: self.op,
            index,
            axis: self.axis,
            size: self.bound,
        }
    }

    fn reported(&self) -> &Reported {
        &self.reported
    }
}

/// The first of `checks` that is known to have failed.
pub(crate) fn known_failure<S>(checks: &Validations<S>) -> Option<&Arc<Validation<S>>> {
    checks.iter().find(|check| check.failed())
}

/// The checks of one device that `Device::synchronize` has to know about.
pub(crate) struct Ledger<S>(Mutex<Entries<S>>);

/// Room for one more check, given back unless it is used.
pub(crate) struct Slot<'a, S>(&'a Ledger<S>);

impl<S> Slot<'_, S> {
    /// Add the check of a call that has succeeded in everything else.
    pub(crate) fn watch(self, check: &Arc<Validation<S>>) {
        self.0.entries().unread.push(Arc::clone(check));
    }
}

impl<S> Drop for Slot<'_, S> {
    fn drop(&mut self) {
        self.0.entries().reserved -= 1;
    }
}

struct Entries<S> {
    /// [`Slot`]s of calls that are under way.
    reserved: usize,
    /// In program order, whether or not their results are still alive.
    unread: Vec<Arc<Validation<S>>>,
    /// Those that failed and spoiled a result.
    failed: Unreported<Validation<S>>,
}

impl<S> Default for Ledger<S> {
    fn default() -> Self {
        Ledger(Mutex::new(Entries {
            reserved: 0,
            unread: Vec::new(),
            failed: Unreported::default(),
        }))
    }
}

impl<S> Ledger<S> {
    fn entries(&self) -> MutexGuard<'_, Entries<S>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<S: Send + Sync> Ledger<S> {
    /// Room for the check of a call that is about to start, or `None` if the
    /// verdicts have to be read first. Asked before anything runs, so that no more
    /// than [`MAX_PENDING_VALIDATIONS`] add up, however many threads there are and
    /// even if reading them keeps failing.
    pub(crate) fn reserve(&self) -> Option<Slot<'_, S>> {
        let mut entries = self.entries();
        if entries.unread.len() + entries.reserved >= MAX_PENDING_VALIDATIONS {
            return None;
        }
        entries.reserved += 1;
        drop(entries);
        Some(Slot(self))
    }

    /// The checks without a verdict. That includes every such check behind any
    /// storage of the device.
    pub(crate) fn unread(&self) -> Vec<Arc<Validation<S>>> {
        self.entries().unread.clone()
    }

    /// Take note of the verdicts that were read.
    pub(crate) fn settle(&self) {
        let mut entries = self.entries();
        let Entries { unread, failed, .. } = &mut *entries;
        unread.retain(|check| {
            if check.verdict.get().is_none() {
                return true;
            }
            let mut behind = check.behind.lock().unwrap_or_else(PoisonError::into_inner);
            let behind = std::mem::take(&mut *behind);
            let spoils = check.failed() && !behind.iter().any(|check| check.failed());
            if spoils {
                failed.push(check);
            }
            false
        });
    }

    /// Report the first failure that no call has returned yet.
    pub(crate) fn report_first(&self) -> Result<()> {
        self.entries().failed.report_first()
    }
}

/// Report a storage that depends on `checks`, all of which have been read.
pub(crate) fn report<S: Send + Sync>(checks: &Validations<S>) -> Result<()> {
    known_failure(checks).map_or(Ok(()), |failure| Err(deferred::report(&**failure)))
}

/// The checks a result of `sources` depends on, each once, in first-seen
/// order: the host boundary reports the first one that failed. Checks known to
/// have passed are dropped, as are those after a known failure, which could
/// never be the one reported. What is left is unread, and so in the [`Ledger`],
/// which bounds it.
pub(crate) fn merge_validations<S>(sources: &[&Validations<S>]) -> Validations<S> {
    let mut sources = sources.iter().filter(|source| !source.is_empty());
    let Some(&first) = sources.next() else {
        return Arc::default();
    };
    let passed = |validation: &Validation<S>| validation.verdict.get() == Some(&None);
    if sources.clone().all(|source| Arc::ptr_eq(source, first))
        && !first.iter().any(|validation| passed(validation))
    {
        return Arc::clone(first);
    }
    let mut seen = HashSet::new();
    let mut merged = Vec::new();
    for validation in std::iter::once(&first)
        .chain(sources)
        .flat_map(|v| v.iter())
    {
        if passed(validation) || !seen.insert(Arc::as_ptr(validation)) {
            continue;
        }
        merged.push(Arc::clone(validation));
        if validation.failed() {
            break;
        }
    }
    Arc::new(merged)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_is_taken_with_the_question_and_given_back_unused() {
        let ledger = Ledger::<()>::default();
        let mut slots: Vec<_> = (0..MAX_PENDING_VALIDATIONS)
            .map(|_| ledger.reserve().unwrap())
            .collect();
        assert!(ledger.reserve().is_none());
        // One call failed, another went through.
        drop(slots.pop());
        let check = Validation::new((), "gather", 0, 1, &Arc::default());
        ledger.reserve().unwrap().watch(&check);
        assert_eq!(ledger.unread().len(), 1);
        assert!(ledger.reserve().is_none());
        check.verdict.set(Some(5)).unwrap();
        ledger.settle();
        assert!(ledger.reserve().is_some());
        assert!(ledger.report_first().is_err());
        assert!(ledger.report_first().is_ok());
    }
}
