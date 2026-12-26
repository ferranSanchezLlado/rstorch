//! The kernel-coverage gate: every kernel a backend declares must be
//! dispatched by the conformance run, or be excused by name with a reason.
//!
//! A backend picks its kernel from the dtype, the layouts, and the sizes of a
//! call, so a kernel can exist for years without any row reaching it. This is
//! the check that notices. The backends call [`note`] where they dispatch, and
//! read their own shader sources for what they declare.

use std::cell::RefCell;
use std::collections::BTreeSet;

thread_local! {
    static DISPATCHED: RefCell<Option<BTreeSet<String>>> = const { RefCell::new(None) };
}

/// Record the dispatch of one kernel. `name` only runs inside [`during`].
pub(crate) fn note(name: impl FnOnce() -> String) {
    DISPATCHED.with_borrow_mut(|dispatched| {
        if let Some(dispatched) = dispatched {
            dispatched.insert(name());
        }
    });
}

/// Run `f`, returning its value and the kernels this thread dispatched in it.
/// Per thread, because other tests use the same device at the same time.
pub(crate) fn during<T>(f: impl FnOnce() -> T) -> (T, BTreeSet<String>) {
    DISPATCHED.set(Some(BTreeSet::new()));
    let value = f();
    (value, DISPATCHED.take().unwrap_or_default())
}

/// The kernels a shader source declares: after each `marker`, the word between
/// `keyword` and the parameter list.
pub(crate) fn declared(source: &str, marker: &str, keyword: &str) -> BTreeSet<String> {
    source
        .split(marker)
        .skip(1)
        .map(|rest| {
            let (_, rest) = rest.split_once(keyword).expect("a kernel has a name");
            rest.split('(').next().unwrap_or(rest).trim().to_owned()
        })
        .collect()
}

/// Compare what a backend declares with what a run dispatched.
///
/// `excused` lists `(kernel, reason)` for kernels this machine cannot reach.
/// An entry that is not needed is an error too, so the list cannot outlive its
/// reasons.
pub(crate) fn check(
    declared: &BTreeSet<String>,
    dispatched: &BTreeSet<String>,
    excused: &[(&str, &str)],
) -> Result<(), String> {
    let excused: BTreeSet<String> = excused.iter().map(|&(name, _)| name.to_owned()).collect();
    let missed: BTreeSet<_> = declared.difference(dispatched).cloned().collect();
    let problems = [
        ("never dispatched", &missed - &excused),
        ("excused for no reason", &excused - &missed),
        ("dispatched but not declared", dispatched - declared),
    ]
    .iter()
    .filter(|(_, kernels)| !kernels.is_empty())
    .map(|(problem, kernels)| format!("{problem}: {kernels:?}"))
    .collect::<Vec<_>>();
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|&name| name.to_owned()).collect()
    }

    #[test]
    fn the_gate_reports_missed_stale_and_undeclared_kernels() {
        let declared = set(&["add", "tiled"]);
        let excused = [("tiled", "needs another GPU")];
        assert_eq!(check(&declared, &set(&["add"]), &excused), Ok(()));
        let missed = check(&declared, &set(&["add"]), &[]).unwrap_err();
        assert!(missed.contains("never dispatched: {\"tiled\"}"), "{missed}");
        let stale = check(&declared, &declared, &excused).unwrap_err();
        assert!(stale.contains("excused for no reason"), "{stale}");
        let unknown = check(&set(&["add"]), &declared, &[]).unwrap_err();
        assert!(unknown.contains("not declared"), "{unknown}");
    }

    #[test]
    fn entry_points_are_read_from_wgsl_and_ptx() {
        let wgsl = "fn helper(x: u32) {}\n@compute @workgroup_size(256)\nfn add(@builtin(x) g: u32) {}\n\
                    @compute @workgroup_size(1)\nfn last() {}";
        assert_eq!(declared(wgsl, "@compute", "fn "), set(&["add", "last"]));
        let ptx = ".func helper()\n.visible .entry add_f16(\n\t.param .u64 x\n)\n.visible .entry last(\n)";
        assert_eq!(declared(ptx, ".entry", " "), set(&["add_f16", "last"]));
    }

    /// The CUDA kernels ship compiled, so an edit of their source alone changes
    /// nothing. `tools/cuda-ptx` says how to rebuild them.
    #[test]
    fn the_ptx_is_built_from_the_kernels() {
        let source = include_bytes!("../cuda/kernels.cu");
        let hash = source
            .iter()
            .filter(|&&byte| byte != b'\r')
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        let built_from = include_str!("../cuda/kernels.ptx").lines().next();
        assert_eq!(built_from, Some(&*format!("// kernels.cu {hash:016x}")));
    }

    #[test]
    fn only_dispatches_inside_the_run_are_recorded() {
        note(|| unreachable!("nothing is recording"));
        let (value, dispatched) = during(|| {
            note(|| "add".to_owned());
            7
        });
        assert_eq!((value, dispatched), (7, set(&["add"])));
    }
}
