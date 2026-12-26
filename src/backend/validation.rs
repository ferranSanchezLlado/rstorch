//! Bounds checks that a backend cannot read back as they complete, so that every
//! storage has to carry the ones it depends on. See the module docs of
//! [`backend`](super) for the contract they implement.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::error::{Error, Result};

/// Unread verdicts there may be on a device, or behind one storage, before they
/// are read early.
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
    /// Whether a caller has been given the failure, which leaves nothing for
    /// `Device::synchronize` to say.
    reported: AtomicBool,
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
        Arc::new(Validation {
            status,
            op: super::public_op(op),
            axis,
            bound,
            verdict: OnceLock::new(),
            behind: Mutex::new(Arc::clone(behind)),
            reported: AtomicBool::new(false),
        })
    }

    fn failed(&self) -> bool {
        matches!(self.verdict.get(), Some(Some(_)))
    }

    fn is_reported(&self) -> bool {
        self.reported.load(Ordering::Relaxed)
    }

    /// The error this check found, if it is known to have found one, to be
    /// returned to the caller.
    fn report(&self) -> Result<()> {
        let Some(&Some(index)) = self.verdict.get() else {
            return Ok(());
        };
        self.reported.store(true, Ordering::Relaxed);
        Err(Error::IndexOutOfBounds {
            op: self.op,
            index,
            axis: self.axis,
            size: self.bound,
        })
    }
}

/// Report the first of `checks` that is known to have failed.
pub(crate) fn report<S>(checks: &Validations<S>) -> Result<()> {
    checks.iter().try_for_each(|check| check.report())
}

/// The checks of one device that `Device::synchronize` has to know about.
pub(crate) struct Ledger<S>(Mutex<Entries<S>>);

struct Entries<S> {
    /// In program order, whether or not their results are still alive.
    unread: Vec<Arc<Validation<S>>>,
    /// Those that failed and spoiled a result.
    failed: Vec<Arc<Validation<S>>>,
}

/// Unreported failures to remember. More only add up in a program that asks for
/// none of them, and it is told about the first.
const MAX_FAILURES: usize = 64;

impl<S> Default for Ledger<S> {
    fn default() -> Self {
        Ledger(Mutex::new(Entries {
            unread: Vec::new(),
            failed: Vec::new(),
        }))
    }
}

impl<S> Ledger<S> {
    fn entries(&self) -> MutexGuard<'_, Entries<S>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Add a check that is on its way. Returns whether the verdicts are due to be
    /// read, so that no more than [`MAX_PENDING_VALIDATIONS`] add up.
    pub(crate) fn watch(&self, check: &Arc<Validation<S>>) -> bool {
        let mut entries = self.entries();
        entries.unread.push(Arc::clone(check));
        entries.unread.len() >= MAX_PENDING_VALIDATIONS
    }

    /// The checks without a verdict. That includes every such check behind any
    /// storage of the device.
    pub(crate) fn unread(&self) -> Vec<Arc<Validation<S>>> {
        self.entries().unread.clone()
    }

    /// Take note of the verdicts that were read.
    pub(crate) fn settle(&self) {
        let mut entries = self.entries();
        let Entries { unread, failed } = &mut *entries;
        unread.retain(|check| {
            if check.verdict.get().is_none() {
                return true;
            }
            let mut behind = check.behind.lock().unwrap_or_else(PoisonError::into_inner);
            let behind = std::mem::take(&mut *behind);
            let spoils = check.failed() && !behind.iter().any(|check| check.failed());
            if spoils && !check.is_reported() {
                failed.retain(|check| !check.is_reported());
                if failed.len() < MAX_FAILURES {
                    failed.push(Arc::clone(check));
                }
            }
            false
        });
    }

    /// Report the first failure that no caller has been given yet. The caller has
    /// to start over from there, so the others are settled with it.
    pub(crate) fn report(&self) -> Result<()> {
        let failed = std::mem::take(&mut self.entries().failed);
        let mut unreported = failed.iter().filter(|check| !check.is_reported());
        let Some(first) = unreported.next() else {
            return Ok(());
        };
        unreported.for_each(|check| check.reported.store(true, Ordering::Relaxed));
        first.report()
    }
}

/// The checks a result of `sources` depends on, each once, in first-seen
/// order: the host boundary reports the first one that failed. Checks known to
/// have passed are dropped, as are those after a known failure, which could
/// never be the one reported.
///
/// If too many are left, `read` has to settle them first.
pub(crate) fn merge_validations<S>(
    sources: &[&Validations<S>],
    read: impl FnOnce() -> Result<()>,
) -> Result<Validations<S>> {
    let merged = merge(sources);
    if merged.len() <= MAX_PENDING_VALIDATIONS {
        return Ok(merged);
    }
    read()?;
    Ok(merge(&[&merged]))
}

fn merge<S>(sources: &[&Validations<S>]) -> Validations<S> {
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
