//! Bounds checks that a backend cannot read back as they complete, so that every
//! storage has to carry the ones it depends on. See the module docs of
//! [`backend`](super) for the contract they implement.

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use crate::error::{Error, Result};

/// Unread verdicts a storage may depend on before they are read early.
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
}

/// The checks a storage depends on.
pub(crate) type Validations<S> = Arc<Vec<Arc<Validation<S>>>>;

impl<S> Validation<S> {
    pub(crate) fn new(status: S, op: &'static str, axis: usize, bound: usize) -> Validations<S> {
        Arc::new(vec![Arc::new(Validation {
            status,
            op,
            axis,
            bound,
            verdict: OnceLock::new(),
        })])
    }

    /// The error this check found, if it is known to have found one.
    pub(crate) fn check(&self) -> Result<()> {
        match self.verdict.get() {
            Some(&Some(index)) => Err(Error::IndexOutOfBounds {
                op: self.op,
                index,
                axis: self.axis,
                size: self.bound,
            }),
            _ => Ok(()),
        }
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
    read: impl FnOnce(&Validations<S>) -> Result<()>,
) -> Result<Validations<S>> {
    let merged = merge(sources);
    if merged.len() <= MAX_PENDING_VALIDATIONS {
        return Ok(merged);
    }
    read(&merged)?;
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
        if validation.check().is_err() {
            break;
        }
    }
    Arc::new(merged)
}
