//! Walking strided views a run at a time.
//!
//! A row-major walk over a strided view spends its time finding storage
//! indices, unless the innermost axis is handled as one unit: along it every
//! operand advances by a constant stride. [`Runs`] fuses the axes that all
//! operands traverse in step, so that innermost run is as long as the layouts
//! allow, and leaves only the axes outside it to the [`Walk`].

use std::ops::Range;

use super::host::Walk;
use crate::layout::Layout;

/// `L` equally shaped views with their axes fused as far as they go together.
pub(super) struct Runs<const L: usize> {
    /// How many axes are left; none are of size 1.
    axes: usize,
    /// The distance between the rows of `table`.
    rank: usize,
    /// The axis sizes, then one row of strides per view.
    table: Vec<usize>,
    start: [usize; L],
}

impl<const L: usize> Runs<L> {
    /// The runs of `layouts`, which must share one shape.
    pub(super) fn new(layouts: [&Layout; L]) -> Runs<L> {
        Self::fused(layouts, None)
    }

    /// The runs of `layouts` held at the start of `axis`, which must not be
    /// empty: the first element of every line along it.
    pub(super) fn across(layouts: [&Layout; L], axis: usize) -> Runs<L> {
        Self::fused(layouts, Some(axis))
    }

    fn fused(layouts: [&Layout; L], held: Option<usize>) -> Runs<L> {
        debug_assert!(layouts.iter().all(|l| l.dims() == layouts[0].dims()));
        let dims = layouts[0].dims();
        let rank = dims.len();
        let mut table = vec![0; rank * (L + 1)];
        let mut axes = 0;
        // A view of no elements has no runs, and strides nothing vouches for.
        let some = !dims.contains(&0);
        for (axis, &dim) in dims.iter().enumerate() {
            if !some || dim == 1 || held == Some(axis) {
                continue;
            }
            let continues = axes > 0
                && layouts.iter().enumerate().all(|(lane, layout)| {
                    table[(lane + 1) * rank + axes - 1] == layout.strides()[axis] * dim
                });
            if continues {
                table[axes - 1] *= dim;
            } else {
                table[axes] = dim;
                axes += 1;
            }
            for (lane, layout) in layouts.iter().enumerate() {
                table[(lane + 1) * rank + axes - 1] = layout.strides()[axis];
            }
        }
        Runs {
            axes,
            rank,
            table,
            start: layouts.map(Layout::offset),
        }
    }

    /// The fused axis sizes, outermost first. Empty for a single element.
    pub(super) fn dims(&self) -> &[usize] {
        &self.table[..self.axes]
    }

    /// View `lane`'s stride on each of [`dims`](Self::dims).
    pub(super) fn strides(&self, lane: usize) -> &[usize] {
        &self.table[(lane + 1) * self.rank..][..self.axes]
    }

    /// The storage index of view `lane`'s first element.
    pub(super) fn start(&self, lane: usize) -> usize {
        self.start[lane]
    }

    /// How far each view advances per element of a run.
    pub(super) fn steps(&self) -> [usize; L] {
        std::array::from_fn(|lane| self.strides(lane).last().copied().unwrap_or(0))
    }

    /// Call `f(positions, starts)` for each run of the row-major window of `len`
    /// elements at `base`, in order: where the run lies in the window, and the
    /// storage index of its first element in each view.
    #[inline]
    pub(super) fn for_each(
        &self,
        base: usize,
        len: usize,
        mut f: impl FnMut(Range<usize>, [usize; L]),
    ) {
        let run = self.dims().last().copied().unwrap_or(1);
        let steps = self.steps();
        let outer = self.axes.saturating_sub(1);
        // Small tensors take this path too, so only high ranks allocate.
        let (mut few, mut many) = ([0; 4], Vec::new());
        let coords = match few.get_mut(..outer) {
            Some(coords) => coords,
            None => {
                many.resize(outer, 0);
                &mut many[..]
            }
        };
        let mut walk = Walk::with_coords(
            &self.dims()[..outer],
            std::array::from_fn(|lane| self.strides(lane)),
            self.start,
            coords,
        );
        // Only the window's first run can start midway.
        walk.seek(base / run);
        let mut skipped = base % run;
        let mut done = 0;
        while done < len {
            let end = len.min(done + run - skipped);
            f(
                done..end,
                std::array::from_fn(|lane| walk.index(lane) + skipped * steps[lane]),
            );
            done = end;
            skipped = 0;
            walk.step();
        }
    }
}
