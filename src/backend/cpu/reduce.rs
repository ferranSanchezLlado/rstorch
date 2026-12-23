//! Reduction CPU kernels.
//!
//! Semantics on [`BackendOps`](crate::backend::BackendOps).
//!
//! Every reduction walks the source view stride-aware (it never assumes a
//! contiguous buffer), accumulates in a wide type, and casts back to the element
//! type exactly once at output, so a long `f16` sum cannot saturate to
//! infinity on its way to an in-range total. Sums and means run in
//! [`SumElement::Total`], everything else in
//! [`Acc`](crate::dtype::Element::Acc). The reduced axis is dropped from the
//! result shape; the op layer re-inserts it for the `_keepdim` spellings.

use super::cpu_storage;
use crate::backend::cpu::acc::{NumAcc, SumElement};
use crate::backend::cpu::dispatch::{CpuElement, dispatch_numeric};
use crate::backend::cpu::host::dense_offset;
use crate::backend::cpu::runs::Runs;
use crate::backend::parallel::{self, STREAMING_COST};
use crate::backend::{ArgReduceOp, ReduceOp, View};
use crate::dtype::Element;
use crate::error::Result;
use crate::layout::Layout;
use crate::shape::Shape;
use crate::storage::Storage;

/// The storage index where the `axis` line through `x` starts, its other
/// coordinates fixed by `outer` (a row-major index into the shape with `axis`
/// removed).
///
/// This is the stride-aware addressing of the reductions that walk one line at
/// a time: it reads
/// through [`Layout::strides`](crate::layout::Layout::strides) from the view
/// offset and so is correct for permuted, narrowed, and broadcast inputs.
#[inline]
fn line_start(layout: &Layout, axis: usize, outer: usize) -> usize {
    let dims = layout.dims();
    let strides = layout.strides();
    // Decode `outer` into per-axis coordinates for every axis except `axis`,
    // accumulating the base storage index (the axis coordinate is 0 here).
    let mut base = layout.offset();
    let mut rem = outer;
    // Walk axes right-to-left so the rightmost non-reduced axis is fastest,
    // matching the row-major ordering the op layer expects of the output.
    for ax in (0..dims.len()).rev() {
        if ax == axis {
            continue;
        }
        let size = dims[ax];
        let coord = rem % size;
        rem /= size;
        base += coord * strides[ax];
    }
    base
}

/// Apply `f(position, storage index)` along the line [`line_start`] finds, in
/// ascending coordinate order: exactly `dims[axis]` calls.
#[inline]
fn for_each_on_axis(layout: &Layout, axis: usize, outer: usize, mut f: impl FnMut(usize, usize)) {
    let base = line_start(layout, axis, outer);
    let axis_stride = layout.strides()[axis];
    for pos in 0..layout.dims()[axis] {
        f(pos, base + pos * axis_stride);
    }
}

/// The output shape of a reduction over `axis`: the input shape with that
/// axis removed.
fn reduced_shape(layout: &Layout, axis: usize) -> Shape {
    let dims: Vec<usize> = layout
        .dims()
        .iter()
        .enumerate()
        .filter(|&(ax, _)| ax != axis)
        .map(|(_, &d)| d)
        .collect();
    Shape::from(dims)
}

/// How many lines are folded side by side, which bounds their accumulators to
/// what the innermost cache holds.
const ROW_BLOCK: usize = 1024;

/// Fold every line along `axis` into one output: `first` of its first element,
/// then `step` over the others in ascending order, then `finish`. An empty axis
/// gives `finish(empty)`.
///
/// Neighbouring lines are folded together, a row of all of them at a time, where
/// storage holds the rows more tightly than the lines. No line's own order
/// changes, so neither does its result, and threads split the outputs only.
fn fold_lines<E: CpuElement, A: Copy>(
    slice: &[E],
    layout: &Layout,
    axis: usize,
    empty: A,
    first: impl Fn(E) -> A + Sync,
    step: impl Fn(A, E) -> A + Sync,
    finish: impl Fn(A) -> E + Sync,
) -> Result<Vec<E>> {
    let axis_len = layout.dims()[axis];
    if axis_len == 0 {
        let lines = reduced_shape(layout, axis).num_elements();
        return Ok((0..lines).map(|_| finish(empty)).collect());
    }
    let along = layout.strides()[axis];
    // The first element of every line, in output order.
    let starts = layout.narrow(axis, 0, 1)?;
    let runs = Runs::new([&starts]);
    let [across] = runs.steps();
    let cost = axis_len.saturating_mul(STREAMING_COST);
    let len = starts.num_elements();
    Ok(parallel::build(len, E::ZERO, 1, cost, |base, window| {
        let mut row = Vec::new();
        runs.for_each(base, window.len(), |at, [start]| {
            let out = &mut window[at];
            // A row of a few elements is not worth its loop.
            if across >= along || out.len() < 4 {
                for (line, slot) in out.iter_mut().enumerate() {
                    let start = start + line * across;
                    let mut acc = first(slice[start]);
                    for pos in 1..axis_len {
                        acc = step(acc, slice[start + pos * along]);
                    }
                    *slot = finish(acc);
                }
                return;
            }
            for (block, out) in out.chunks_mut(ROW_BLOCK).enumerate() {
                let start = start + block * ROW_BLOCK * across;
                row.clear();
                row.extend((0..out.len()).map(|line| first(slice[start + line * across])));
                for pos in 1..axis_len {
                    let start = start + pos * along;
                    if across == 1 {
                        for (acc, &v) in row.iter_mut().zip(&slice[start..start + out.len()]) {
                            *acc = step(*acc, v);
                        }
                    } else {
                        for (line, acc) in row.iter_mut().enumerate() {
                            *acc = step(*acc, slice[start + line * across]);
                        }
                    }
                }
                for (slot, &acc) in out.iter_mut().zip(&row) {
                    *slot = finish(acc);
                }
            }
        });
    }))
}

/// `Sum`/`Mean` over one axis, totalled in [`SumElement::Total`]. An empty axis
/// sums to zero.
fn sum_generic<E: SumElement + CpuElement>(
    mean: bool,
    slice: &[E],
    layout: &Layout,
    axis: usize,
) -> Result<Vec<E>> {
    let axis_len = layout.dims()[axis];
    fold_lines(
        slice,
        layout,
        axis,
        <E::Total as NumAcc>::ZERO,
        |v| <E::Total as NumAcc>::ZERO.add(v.to_total()),
        |total, v| total.add(v.to_total()),
        |total| {
            E::from_total(if mean {
                total.div_count(axis_len)
            } else {
                total
            })
        },
    )
}

/// `Sum`/`Mean` over every element: one [`SumElement::Total`] from the first to
/// the last, where reducing axis by axis would round between them.
fn total_generic<E: SumElement>(mean: bool, slice: &[E], layout: &Layout) -> E {
    let n = layout.num_elements();
    let mut total = <E::Total as NumAcc>::ZERO;
    if n == 0 {
        return E::from_total(total);
    }
    if let Some(start) = dense_offset(layout) {
        for &v in &slice[start..start + n] {
            total = total.add(v.to_total());
        }
    } else {
        // Only a view with an axis longer than 1 can fail to be dense.
        let axis = layout.rank() - 1;
        for outer in 0..n / layout.dims()[axis] {
            for_each_on_axis(layout, axis, outer, |_pos, idx| {
                total = total.add(slice[idx].to_total());
            });
        }
    }
    if mean {
        total = total.div_count(n);
    }
    E::from_total(total)
}

/// The running total along one axis, from its start or, for `reverse`, from its
/// end. Totals run in [`SumElement::Total`] and each is rounded on its own, so
/// the last one equals [`sum_generic`]'s.
fn cumsum_generic<E: SumElement>(
    slice: &[E],
    layout: &Layout,
    axis: usize,
    reverse: bool,
) -> Result<Vec<E>> {
    let dense = Layout::contiguous(layout.shape().clone())?;
    let mut out = vec![E::from_total(<E::Total as NumAcc>::ZERO); dense.num_elements()];
    if out.is_empty() {
        // The shape without `axis` can still count empty lines by the billion.
        return Ok(out);
    }
    let (from, to) = (layout.strides()[axis], dense.strides()[axis]);
    let axis_len = layout.dims()[axis];
    for outer in 0..reduced_shape(layout, axis).num_elements() {
        let src = line_start(layout, axis, outer);
        let dst = line_start(&dense, axis, outer);
        let mut total = <E::Total as NumAcc>::ZERO;
        for step in 0..axis_len {
            let pos = if reverse { axis_len - 1 - step } else { step };
            total = total.add(slice[src + pos * from].to_total());
            out[dst + pos * to] = E::from_total(total);
        }
    }
    Ok(out)
}

/// `Max`/`Min`/`Prod` over one axis: fold `step` over the line, seeded from its
/// first element. The op layer's empty-reduction policy keeps empty axes out;
/// one that got here would yield zeros.
fn fold_generic<E: CpuElement>(
    slice: &[E],
    layout: &Layout,
    axis: usize,
    step: impl Fn(E::Acc, E::Acc) -> E::Acc + Sync,
) -> Result<Vec<E>>
where
    E::Acc: NumAcc,
{
    fold_lines(
        slice,
        layout,
        axis,
        <E::Acc as NumAcc>::ZERO,
        E::to_acc,
        |acc, v| step(acc, v.to_acc()),
        E::from_acc,
    )
}

/// Generic index-producing reduction (`argmax`/`argmin`) over one axis,
/// returning I64 positions of the winning element (first on ties). Comparison
/// is done in the wide accumulator so `f16`/`bf16` inputs are ordered exactly.
fn arg_reduce_generic<E>(op: ArgReduceOp, slice: &[E], layout: &Layout, axis: usize) -> Vec<i64>
where
    E: Element,
    E::Acc: NumAcc,
{
    use std::cmp::Ordering;
    let out_shape = reduced_shape(layout, axis);
    let out_len = out_shape.num_elements();
    let mut out = Vec::with_capacity(out_len);
    for outer in 0..out_len {
        let mut best_val: Option<E::Acc> = None;
        let mut best_pos: i64 = 0;
        for_each_on_axis(layout, axis, outer, |pos, idx| {
            let v = slice[idx].to_acc();
            let take = match best_val {
                None => true,
                // A NaN already holding the line keeps it: NaN outranks every
                // number in both directions, and the first occurrence wins.
                Some(cur) if cur.is_nan() => false,
                // A NaN candidate takes the line for `argmax` *and* `argmin`,
                // so the selected index always agrees with what `max`/`min`
                // report for that line (both propagate NaN). PyTorch does the
                // same; treating NaN as merely "very small" would make
                // `x.max(axis)` and `x.argmax(axis)` name different elements.
                Some(_) if v.is_nan() => true,
                Some(cur) => match op {
                    // Strictly better only: first occurrence wins on ties.
                    ArgReduceOp::ArgMax => v.order(cur) == Ordering::Greater,
                    ArgReduceOp::ArgMin => v.order(cur) == Ordering::Less,
                },
            };
            if take {
                best_val = Some(v);
                best_pos = pos as i64;
            }
        });
        out.push(best_pos);
    }
    out
}

/// See [`BackendOps::reduce`](crate::backend::BackendOps::reduce).
pub(crate) fn reduce(op: ReduceOp, x: View<'_>, axis: usize) -> Result<Storage> {
    let layout = x.layout();
    debug_assert!(
        axis < layout.rank(),
        "reduce: axis pre-resolved by op layer"
    );
    let cpu = cpu_storage(x);
    dispatch_numeric!(x.dtype(), "reduce", x.device(), E => {
        let data = E::slice(cpu);
        Ok(E::storage(match op {
            ReduceOp::Sum | ReduceOp::Mean => {
                sum_generic(op == ReduceOp::Mean, data, layout, axis)
            }
            ReduceOp::Max => fold_generic(data, layout, axis, NumAcc::max),
            ReduceOp::Min => fold_generic(data, layout, axis, NumAcc::min),
            ReduceOp::Prod => fold_generic(data, layout, axis, NumAcc::mul),
        }?))
    })
}

/// See [`BackendOps::total`](crate::backend::BackendOps::total).
pub(crate) fn total(x: View<'_>, mean: bool) -> Result<Storage> {
    let cpu = cpu_storage(x);
    dispatch_numeric!(x.dtype(), "reduce", x.device(), E => {
        Ok(E::storage(vec![total_generic(mean, E::slice(cpu), x.layout())]))
    })
}

/// See [`BackendOps::cumsum`](crate::backend::BackendOps::cumsum).
pub(crate) fn cumsum(x: View<'_>, axis: usize, reverse: bool) -> Result<Storage> {
    let cpu = cpu_storage(x);
    dispatch_numeric!(x.dtype(), "cumsum", x.device(), E => {
        Ok(E::storage(cumsum_generic(E::slice(cpu), x.layout(), axis, reverse)?))
    })
}

/// See [`BackendOps::arg_reduce`](crate::backend::BackendOps::arg_reduce).
pub(crate) fn arg_reduce(op: ArgReduceOp, x: View<'_>, axis: usize) -> Result<Storage> {
    let layout = x.layout();
    debug_assert!(
        axis < layout.rank(),
        "arg_reduce: axis pre-resolved by op layer"
    );
    let cpu = cpu_storage(x);
    dispatch_numeric!(x.dtype(), "arg_reduce", x.device(), E => {
        // The positions are `I64` whatever the input dtype was.
        Ok(i64::storage(arg_reduce_generic(op, E::slice(cpu), layout, axis)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::View;
    use crate::backend::cpu::testkit::{ExactBits, Prng, fuzzed_layout, in_pools_of};
    use crate::dtype::DType;
    use crate::error::Error;
    use crate::layout::Layout;
    use crate::storage::CpuStorage;
    use std::sync::Arc;

    // ----- helpers ------------------------------------------------------

    fn f32_view<'a>(storage: &'a Storage, layout: &'a Layout) -> View<'a> {
        View::new(storage, layout)
    }

    fn f32_storage(data: Vec<f32>) -> Storage {
        Storage::Cpu(CpuStorage::F32(Arc::new(data)))
    }

    fn as_f32(s: &Storage) -> Vec<f32> {
        match s {
            Storage::Cpu(CpuStorage::F32(v)) => v.as_ref().clone(),
            _ => panic!("expected f32 storage"),
        }
    }

    fn as_i64(s: &Storage) -> Vec<i64> {
        match s {
            Storage::Cpu(CpuStorage::I64(v)) => v.as_ref().clone(),
            _ => panic!("expected i64 storage"),
        }
    }

    // ----- golden values ------------------------------------------------

    #[test]
    fn sum_over_axes_of_2x3() {
        // [[1,2,3],[4,5,6]]
        let s = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let l = Layout::contiguous([2, 3]).unwrap();
        // sum axis 0 -> [5, 7, 9]
        let r = reduce(ReduceOp::Sum, f32_view(&s, &l), 0).unwrap();
        assert_eq!(as_f32(&r), vec![5.0, 7.0, 9.0]);
        // sum axis 1 -> [6, 15]
        let r = reduce(ReduceOp::Sum, f32_view(&s, &l), 1).unwrap();
        assert_eq!(as_f32(&r), vec![6.0, 15.0]);
    }

    #[test]
    fn mean_max_min_over_axis() {
        let s = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let l = Layout::contiguous([2, 3]).unwrap();
        let r = reduce(ReduceOp::Mean, f32_view(&s, &l), 1).unwrap();
        assert_eq!(as_f32(&r), vec![2.0, 5.0]);
        let r = reduce(ReduceOp::Max, f32_view(&s, &l), 0).unwrap();
        assert_eq!(as_f32(&r), vec![4.0, 5.0, 6.0]);
        let r = reduce(ReduceOp::Min, f32_view(&s, &l), 1).unwrap();
        assert_eq!(as_f32(&r), vec![1.0, 4.0]);
    }

    #[test]
    fn reduce_rank1_to_scalar() {
        let s = f32_storage(vec![2.0, 5.0, 1.0, 4.0]);
        let l = Layout::contiguous([4]).unwrap();
        let r = reduce(ReduceOp::Sum, f32_view(&s, &l), 0).unwrap();
        // rank-1 reduction over the only axis -> rank-0 scalar (one element).
        assert_eq!(as_f32(&r), vec![12.0]);
        let r = reduce(ReduceOp::Max, f32_view(&s, &l), 0).unwrap();
        assert_eq!(as_f32(&r), vec![5.0]);
    }

    #[test]
    fn reduce_middle_axis_of_rank3() {
        // shape [2,3,2], sum over axis 1 -> [2,2].
        let data: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let s = f32_storage(data);
        let l = Layout::contiguous([2, 3, 2]).unwrap();
        let r = reduce(ReduceOp::Sum, f32_view(&s, &l), 1).unwrap();
        // out[b,c] = data[b,0,c]+data[b,1,c]+data[b,2,c]
        // b=0: (0+2+4, 1+3+5) = (6,9); b=1: (6+8+10, 7+9+11) = (24,27)
        assert_eq!(as_f32(&r), vec![6.0, 9.0, 24.0, 27.0]);
    }

    // ----- strided / permuted correctness -------------------------------

    #[test]
    fn reduce_over_transposed_view() {
        // Backing [[1,2,3],[4,5,6]] viewed transposed as [3,2]:
        // [[1,4],[2,5],[3,6]]. Sum over axis 1 -> [5,7,9].
        let s = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let base = Layout::contiguous([2, 3]).unwrap();
        let t = base.transpose(0, 1).unwrap();
        let r = reduce(ReduceOp::Sum, f32_view(&s, &t), 1).unwrap();
        assert_eq!(as_f32(&r), vec![5.0, 7.0, 9.0]);
        // Sum over axis 0 of the transposed view -> [6,15].
        let r = reduce(ReduceOp::Sum, f32_view(&s, &t), 0).unwrap();
        assert_eq!(as_f32(&r), vec![6.0, 15.0]);
    }

    #[test]
    fn reduce_over_narrowed_view() {
        // 3x4, narrow axis 1 to [1,3) -> 3x2 view, then sum over axis 1.
        let data: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let s = f32_storage(data);
        let base = Layout::contiguous([3, 4]).unwrap();
        let n = base.narrow(1, 1, 2).unwrap();
        // rows: [1,2],[5,6],[9,10]; sum axis1 -> [3,11,19]
        let r = reduce(ReduceOp::Sum, f32_view(&s, &n), 1).unwrap();
        assert_eq!(as_f32(&r), vec![3.0, 11.0, 19.0]);
    }

    #[test]
    fn reduce_over_broadcast_axis() {
        // A size-1 axis broadcast to 4: summing over it multiplies by 4.
        let s = f32_storage(vec![2.0, 3.0]);
        let base = Layout::contiguous([2, 1]).unwrap();
        let b = base.broadcast_to(&Shape::from([2, 4])).unwrap();
        let r = reduce(ReduceOp::Sum, f32_view(&s, &b), 1).unwrap();
        assert_eq!(as_f32(&r), vec![8.0, 12.0]);
        // Max over a broadcast axis is the single repeated value.
        let r = reduce(ReduceOp::Max, f32_view(&s, &b), 1).unwrap();
        assert_eq!(as_f32(&r), vec![2.0, 3.0]);
    }

    #[test]
    fn reduce_matches_naive_reference_random() {
        // Cross-check against a from-scratch reference over random strided
        // views (permute + narrow), for every axis and op.
        struct Prng(u64);
        impl Prng {
            fn next(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn below(&mut self, n: usize) -> usize {
                (self.next() % n as u64) as usize
            }
            fn f(&mut self) -> f32 {
                (self.next() % 2000) as f32 / 100.0 - 10.0
            }
        }
        let mut rng = Prng(0xDEADBEEF);
        for _ in 0..300 {
            let dims = [2 + rng.below(3), 2 + rng.below(3), 2 + rng.below(3)];
            let numel: usize = dims.iter().product();
            let data: Vec<f32> = (0..numel).map(|_| rng.f()).collect();
            let s = f32_storage(data.clone());
            let base = Layout::contiguous(dims).unwrap();
            // Random view: identity, transpose, or narrow.
            let layout = match rng.below(3) {
                0 => base.clone(),
                1 => base.transpose(0, 2).unwrap(),
                _ => {
                    let a = rng.below(3);
                    let size = base.dims()[a];
                    base.narrow(a, 0, 1 + rng.below(size)).unwrap()
                }
            };
            for axis in 0..3 {
                for op in [
                    ReduceOp::Sum,
                    ReduceOp::Mean,
                    ReduceOp::Max,
                    ReduceOp::Min,
                    ReduceOp::Prod,
                ] {
                    let got = as_f32(&reduce(op, f32_view(&s, &layout), axis).unwrap());
                    let expected = naive_reduce(op, &data, &base, &layout, axis);
                    for (g, e) in got.iter().zip(expected.iter()) {
                        // Relative: a product of up to four values in
                        // [-10, 10) spans decades, so a fixed absolute bound
                        // would be vacuous at the top of the range and
                        // unmeetable at the bottom.
                        assert!(
                            (g - e).abs() <= 1e-4 * e.abs().max(1.0),
                            "mismatch op {op:?} axis {axis}: {g} vs {e}"
                        );
                    }
                }
            }
        }

        // Naive reference: materialize the logical view to a dense Vec, then
        // reduce with straightforward nested loops.
        fn naive_reduce(
            op: ReduceOp,
            backing: &[f32],
            _base: &Layout,
            layout: &Layout,
            axis: usize,
        ) -> Vec<f32> {
            let dims = layout.dims();
            let strides = layout.strides();
            let off = layout.offset();
            let out_dims: Vec<usize> = dims
                .iter()
                .enumerate()
                .filter(|&(a, _)| a != axis)
                .map(|(_, &d)| d)
                .collect();
            let out_len: usize = out_dims.iter().product::<usize>().max(1);
            let mut out = vec![0.0f32; out_len];
            for (oi, slot) in out.iter_mut().enumerate() {
                // Decode oi over out_dims (row-major).
                let mut coords = vec![0usize; dims.len()];
                let mut rem = oi;
                for a in (0..dims.len()).rev() {
                    if a == axis {
                        continue;
                    }
                    coords[a] = rem % dims[a];
                    rem /= dims[a];
                }
                let mut acc = match op {
                    ReduceOp::Sum | ReduceOp::Mean => 0.0,
                    ReduceOp::Max => f32::NEG_INFINITY,
                    ReduceOp::Min => f32::INFINITY,
                    ReduceOp::Prod => 1.0,
                };
                for p in 0..dims[axis] {
                    coords[axis] = p;
                    let idx = off
                        + coords
                            .iter()
                            .zip(strides.iter())
                            .map(|(c, st)| c * st)
                            .sum::<usize>();
                    let v = backing[idx];
                    acc = match op {
                        ReduceOp::Sum | ReduceOp::Mean => acc + v,
                        ReduceOp::Max => acc.max(v),
                        ReduceOp::Min => acc.min(v),
                        ReduceOp::Prod => acc * v,
                    };
                }
                *slot = match op {
                    ReduceOp::Mean => acc / dims[axis] as f32,
                    _ => acc,
                };
            }
            out
        }
    }

    // ----- Acc contract -------------------------------------------------

    #[test]
    fn f16_sum_does_not_saturate() {
        // The whole point of the Acc contract: 4096 copies of 1.0 summed in
        // f16 native arithmetic saturates (f16 cannot represent 2049), but
        // accumulating in f32 and casting once at output yields the exact
        // 4096. 4096 IS representable in f16, so from_acc round-trips.
        let n = 4096usize;
        let data = vec![half::f16::from_f32(1.0); n];
        let s = Storage::Cpu(CpuStorage::F16(Arc::new(data)));
        let l = Layout::contiguous([n]).unwrap();
        let r = reduce(ReduceOp::Sum, View::new(&s, &l), 0).unwrap();
        let out = match &r {
            Storage::Cpu(CpuStorage::F16(v)) => v.as_ref().clone(),
            _ => panic!("expected f16"),
        };
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_f32(), 4096.0);
    }

    #[test]
    fn bf16_sum_does_not_stall_at_256() {
        let n = 4096usize;
        let data = vec![half::bf16::from_f32(1.0); n];
        let s = Storage::Cpu(CpuStorage::BF16(Arc::new(data)));
        let l = Layout::contiguous([n]).unwrap();
        let r = reduce(ReduceOp::Sum, View::new(&s, &l), 0).unwrap();
        let Storage::Cpu(CpuStorage::BF16(out)) = r else {
            panic!("expected bf16")
        };
        assert_eq!(out[0].to_f32(), 4096.0);
    }

    #[test]
    fn reduced_sums_round_correctly_beside_a_midpoint() {
        // 2^-22 lifts the total off the midpoint between 1 and its neighbour.
        let data = [1.0, 2f32.powi(-8), 2f32.powi(-22)].map(half::bf16::from_f32);
        let s = Storage::Cpu(CpuStorage::BF16(Arc::new(data.to_vec())));
        let l = Layout::contiguous([3]).unwrap();
        let r = reduce(ReduceOp::Sum, View::new(&s, &l), 0).unwrap();
        let Storage::Cpu(CpuStorage::BF16(out)) = r else {
            panic!("expected bf16")
        };
        assert_eq!(out[0].to_f32(), 1.007_812_5);
    }

    #[test]
    fn f16_mean_uses_wide_count() {
        // Mean of 3000 copies of 3.0: the sum (9000) overflows f16's exact
        // integer range, but the wide accumulator + wide count divide gives
        // exactly 3.0 back.
        let n = 3000usize;
        let data = vec![half::f16::from_f32(3.0); n];
        let s = Storage::Cpu(CpuStorage::F16(Arc::new(data)));
        let l = Layout::contiguous([n]).unwrap();
        let r = reduce(ReduceOp::Mean, View::new(&s, &l), 0).unwrap();
        let out = match &r {
            Storage::Cpu(CpuStorage::F16(v)) => v.as_ref().clone(),
            _ => panic!("expected f16"),
        };
        assert_eq!(out[0].to_f32(), 3.0);
    }

    #[test]
    fn large_count_f32_sum_exactness() {
        // The running total crosses 2^24, past which f32 cannot count in
        // threes; the f64 total can, and the result is representable.
        let n = 1 << 23;
        let data = vec![3.0f32; n];
        let s = f32_storage(data);
        let l = Layout::contiguous([n]).unwrap();
        let r = reduce(ReduceOp::Sum, View::new(&s, &l), 0).unwrap();
        assert_eq!(as_f32(&r)[0], (3 * n) as f32);
    }

    #[test]
    fn i64_sum_accumulates_in_i64() {
        // Values whose sum exceeds i32 range: accumulation stays in i64.
        let data = vec![1_000_000_000i64; 5];
        let s = Storage::Cpu(CpuStorage::I64(Arc::new(data)));
        let l = Layout::contiguous([5]).unwrap();
        let r = reduce(ReduceOp::Sum, View::new(&s, &l), 0).unwrap();
        assert_eq!(as_i64(&r), vec![5_000_000_000]);
    }

    // ----- arg reductions ----------------------------------------------

    #[test]
    fn argmax_argmin_return_i64_positions() {
        // [[1,5,2],[4,0,6]]
        let s = f32_storage(vec![1.0, 5.0, 2.0, 4.0, 0.0, 6.0]);
        let l = Layout::contiguous([2, 3]).unwrap();
        // argmax axis 1 -> row maxima at positions [1, 2]
        let r = arg_reduce(ArgReduceOp::ArgMax, f32_view(&s, &l), 1).unwrap();
        assert_eq!(as_i64(&r), vec![1, 2]);
        // argmin axis 1 -> [0, 1]
        let r = arg_reduce(ArgReduceOp::ArgMin, f32_view(&s, &l), 1).unwrap();
        assert_eq!(as_i64(&r), vec![0, 1]);
        // argmax axis 0 -> per column: col0 max at row1(4>1), col1 row0(5>0),
        // col2 row1(6>2) -> [1,0,1]
        let r = arg_reduce(ArgReduceOp::ArgMax, f32_view(&s, &l), 0).unwrap();
        assert_eq!(as_i64(&r), vec![1, 0, 1]);
    }

    #[test]
    fn argmax_first_on_ties() {
        // All-equal axis: first index wins for both argmax and argmin.
        let s = f32_storage(vec![7.0, 7.0, 7.0, 7.0]);
        let l = Layout::contiguous([4]).unwrap();
        let r = arg_reduce(ArgReduceOp::ArgMax, f32_view(&s, &l), 0).unwrap();
        assert_eq!(as_i64(&r), vec![0]);
        let r = arg_reduce(ArgReduceOp::ArgMin, f32_view(&s, &l), 0).unwrap();
        assert_eq!(as_i64(&r), vec![0]);
    }

    #[test]
    fn argmax_over_strided_view() {
        // Transposed view: argmax along the (transposed) axis.
        let s = f32_storage(vec![1.0, 5.0, 2.0, 4.0, 0.0, 6.0]); // 2x3
        let base = Layout::contiguous([2, 3]).unwrap();
        let t = base.transpose(0, 1).unwrap(); // 3x2: [[1,4],[5,0],[2,6]]
        // argmax axis 1 -> [1,0,1]
        let r = arg_reduce(ArgReduceOp::ArgMax, f32_view(&s, &t), 1).unwrap();
        assert_eq!(as_i64(&r), vec![1, 0, 1]);
    }

    #[test]
    fn argmax_on_i64_input() {
        let s = Storage::Cpu(CpuStorage::I64(Arc::new(vec![3, 9, 1, 9])));
        let l = Layout::contiguous([4]).unwrap();
        let r = arg_reduce(ArgReduceOp::ArgMax, View::new(&s, &l), 0).unwrap();
        assert_eq!(as_i64(&r), vec![1]); // first 9
    }

    /// `max`/`min` propagate NaN, so `argmax`/`argmin` must select the NaN's
    /// index — otherwise `x.max(axis)` and `x.gather(axis, x.argmax(axis))`
    /// name different elements. Both directions, and the first NaN on ties.
    #[test]
    fn nan_propagates_in_extrema_and_is_selected_by_both_arg_reductions() {
        let s = f32_storage(vec![1.0, f32::NAN, 3.0]);
        let l = Layout::contiguous([3]).unwrap();

        let r = reduce(ReduceOp::Max, f32_view(&s, &l), 0).unwrap();
        assert!(as_f32(&r)[0].is_nan(), "max must propagate NaN");
        let r = reduce(ReduceOp::Min, f32_view(&s, &l), 0).unwrap();
        assert!(as_f32(&r)[0].is_nan(), "min must propagate NaN");

        let r = arg_reduce(ArgReduceOp::ArgMax, f32_view(&s, &l), 0).unwrap();
        assert_eq!(as_i64(&r), vec![1], "argmax must select the NaN");
        let r = arg_reduce(ArgReduceOp::ArgMin, f32_view(&s, &l), 0).unwrap();
        assert_eq!(as_i64(&r), vec![1], "argmin must select the NaN");

        // NaN wins even when it is not first, and the *first* NaN wins a tie.
        let s = f32_storage(vec![5.0, 1.0, f32::NAN, f32::NAN]);
        let l = Layout::contiguous([4]).unwrap();
        for op in [ArgReduceOp::ArgMax, ArgReduceOp::ArgMin] {
            let r = arg_reduce(op, f32_view(&s, &l), 0).unwrap();
            assert_eq!(as_i64(&r), vec![2], "{op:?} must pick the first NaN");
        }

        // A NaN in one line must not affect a clean neighbouring line.
        let s = f32_storage(vec![1.0, f32::NAN, 3.0, 4.0, 5.0, 6.0]);
        let l = Layout::contiguous([2, 3]).unwrap();
        let r = arg_reduce(ArgReduceOp::ArgMax, f32_view(&s, &l), 1).unwrap();
        assert_eq!(as_i64(&r), vec![1, 2], "clean rows keep ordinary argmax");
    }

    #[test]
    fn bool_reduction_is_unsupported() {
        let s = Storage::Cpu(CpuStorage::Bool(Arc::new(vec![true, false])));
        let l = Layout::contiguous([2]).unwrap();
        assert!(matches!(
            reduce(ReduceOp::Sum, View::new(&s, &l), 0),
            Err(Error::Unsupported {
                op: "reduce",
                dtype: DType::Bool,
                ..
            })
        ));
        assert!(matches!(
            arg_reduce(ArgReduceOp::ArgMax, View::new(&s, &l), 0),
            Err(Error::Unsupported {
                op: "arg_reduce",
                dtype: DType::Bool,
                ..
            })
        ));
    }

    // ----- rows of lines == one line at a time --------------------------

    /// `reduce` spelled out line by line, on random layouts of `dims`.
    fn check_against_single_lines<E>(rng: &mut Prng, dims: &[usize], values: &[E])
    where
        E: SumElement + CpuElement + ExactBits,
        E::Acc: NumAcc,
    {
        let (layout, len) = fuzzed_layout(rng, dims);
        let data: Vec<E> = (0..len).map(|_| values[rng.below(values.len())]).collect();
        let storage = E::storage(data.clone());
        for (axis, &axis_len) in dims.iter().enumerate() {
            for op in [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Min] {
                if op == ReduceOp::Mean && axis_len == 0 {
                    continue;
                }
                let line = |outer| {
                    let mut total = <E::Total as NumAcc>::ZERO;
                    let mut best = <E::Acc as NumAcc>::ZERO;
                    for_each_on_axis(&layout, axis, outer, |pos, at| {
                        let v = data[at].to_acc();
                        total = total.add(data[at].to_total());
                        best = match op {
                            _ if pos == 0 => v,
                            ReduceOp::Max => best.max(v),
                            _ => best.min(v),
                        };
                    });
                    match op {
                        ReduceOp::Sum => E::from_total(total),
                        ReduceOp::Mean => E::from_total(total.div_count(axis_len)),
                        _ => E::from_acc(best),
                    }
                };
                let lines = reduced_shape(&layout, axis).num_elements();
                let expected: Vec<u64> = (0..lines).map(|i| line(i).exact_bits()).collect();
                let got = reduce(op, View::new(&storage, &layout), axis).unwrap();
                let Storage::Cpu(got) = &got else {
                    unreachable!("a CPU kernel returns CPU storage")
                };
                let got: Vec<u64> = E::slice(got).iter().map(|v| v.exact_bits()).collect();
                assert_eq!(got, expected, "{op:?} over {axis} of {layout:?}");
            }
        }
    }

    fn check_numeric_dtypes(rng: &mut Prng, dims: &[usize]) {
        // Sums of these depend on the order they are taken in.
        let floats = [
            1.0f32, -0.0, 0.0, 3.3e7, -1.7e-3, 0.1, -2.5, 6.0e-8, 1.0e30, -1.0e30, 65504.0,
        ];
        let special = [1.0f32, -0.0, f32::NAN, f32::INFINITY, -2.0, 5.0, 0.0, 7.0];
        for floats in [&floats[..], &special[..]] {
            let half: Vec<_> = floats.iter().map(|&v| half::f16::from_f32(v)).collect();
            let brain: Vec<_> = floats.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let wide: Vec<_> = floats.iter().map(|&v| f64::from(v) / 3.0).collect();
            check_against_single_lines(rng, dims, floats);
            check_against_single_lines(rng, dims, &half);
            check_against_single_lines(rng, dims, &brain);
            check_against_single_lines(rng, dims, &wide);
        }
        check_against_single_lines(rng, dims, &[1i64, -7, i64::MAX, i64::MIN, 12]);
    }

    #[test]
    fn rows_of_lines_reduce_like_single_lines() {
        let mut rng = Prng(0x0D15_EA5E_0000_0001);
        for round in 0..200 {
            let mut dims: Vec<usize> = (0..1 + round % 5)
                .map(|_| [1, 2, 3, 5, 9, 33][rng.below(6)])
                .collect();
            while dims.iter().product::<usize>() > 4000 {
                dims[rng.below(1 + round % 5)] = 1;
            }
            if rng.below(20) == 0 {
                dims[rng.below(1 + round % 5)] = 0;
            }
            check_numeric_dtypes(&mut rng, &dims);
        }
    }

    #[test]
    fn reductions_do_not_depend_on_the_thread_count() {
        in_pools_of([1, 5], || {
            let mut rng = Prng(0xFACE);
            // Rows longer than a block, and enough work to split.
            for dims in [&[67, 2 * ROW_BLOCK + 77][..], &[5, 211, 149]] {
                check_numeric_dtypes(&mut rng, dims);
            }
        });
    }
}
