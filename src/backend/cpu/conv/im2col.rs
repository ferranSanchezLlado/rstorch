//! f32/f64 `conv2d` and its gradients as matrix products.
//!
//! Unfolding one input image gives a matrix `col` with a row per
//! `(channel, kernel_h, kernel_w)` and a column per output position. With `W`
//! the weight as `[out_channels, in_channels · kernel_h · kernel_w]` and `G`
//! the output cotangent as `[out_channels, out_h · out_w]`:
//!
//! ```text
//! output       = W @ col
//! input_grad   = fold(Wᵀ @ G)      (fold is the adjoint of unfolding: it adds)
//! weight_grad  = Σ_batch G @ colᵀ
//! ```
//!
//! `col` repeats each input element up to `kernel_h · kernel_w` times, so it is
//! built a strip at a time: some output rows, or part of one row when a whole
//! row is too much. A strip holds at most [`STRIP`] elements, or a single
//! column of `col` (one output channel's weights) where that alone is larger,
//! and each thread holds one strip. A 1x1, stride-1, unpadded convolution is its
//! own unfolding and skips the copy.
//!
//! Results are independent of the thread count: strips and batch groups are
//! functions of the shape alone, and [`gemm`] does not let its own split show
//! (Accelerate excepted). The generic loops in the parent module are the
//! reference these are tested against.

use std::ops::Range;

use crate::backend::conv_geometry::Conv2dGeometry;
use crate::backend::cpu::gemm::{BLAS, Dims, Mat, Out, Real, Threads, Write, gemm, splits_across};
use crate::backend::parallel;

/// Elements of `col` a thread holds at once: 1 MiB of f32, which stays in L2.
const STRIP: usize = 1 << 18;

/// Partial weight gradients summed at the end; see [`weight_grad`].
const GROUPS: usize = 32;

/// Elements all partial weight gradients may take together.
const GROUPS_LEN: usize = 1 << 21;

/// `out_channels · out_w` up to which the generic forward loops win; see
/// [`pays_off`].
pub(super) const FORWARD_WIDTH: usize = 12;

/// [`FORWARD_WIDTH`] for the input gradient.
pub(super) const INPUT_GRAD_WIDTH: usize = 8;

/// [`FORWARD_WIDTH`] for the weight gradient.
pub(super) const WEIGHT_GRAD_WIDTH: usize = 4;

/// The output columns for which one kernel column reads inside the image, and
/// the input columns they read: `first`, `first + step`, ….
struct Span {
    inside: Range<usize>,
    first: usize,
    step: usize,
}

impl Span {
    /// The part of the span within the output columns `cols`, counted from
    /// their start.
    fn clip(&self, cols: &Range<usize>) -> Span {
        let start = self.inside.start.max(cols.start);
        let end = self.inside.end.min(cols.end);
        if start >= end {
            return Span {
                inside: 0..0,
                first: 0,
                step: 1,
            };
        }
        Span {
            inside: start - cols.start..end - cols.start,
            first: self.first + (start - self.inside.start) * self.step,
            step: self.step,
        }
    }
}

/// The output positions whose columns of `col` are built together: whole rows,
/// or a piece of a single one, so they are consecutive either way.
struct Strip {
    rows: Range<usize>,
    cols: Range<usize>,
}

impl Strip {
    fn len(&self) -> usize {
        self.rows.len() * self.cols.len()
    }
}

/// How one image unfolds into `col`.
struct Unfold<'g> {
    geo: &'g Conv2dGeometry,
    /// Rows of `col`: one per weight element of one output channel.
    rows: usize,
    /// One entry per kernel column.
    spans: Vec<Span>,
    /// Output rows and columns per strip.
    strip: (usize, usize),
    /// The image already is its unfolding.
    pointwise: bool,
}

impl<'g> Unfold<'g> {
    fn new(geo: &'g Conv2dGeometry) -> Self {
        let rows = geo.in_channels * geo.kernel_h * geo.kernel_w;
        let spans = (0..geo.kernel_w)
            .map(|kw| {
                let mut span = Span {
                    inside: 0..0,
                    first: 0,
                    step: 1,
                };
                for ow in 0..geo.out_w {
                    let Some(iw) = geo.source_w(ow, kw) else {
                        continue;
                    };
                    match span.inside.len() {
                        0 => (span.inside.start, span.first) = (ow, iw),
                        1 => span.step = iw - span.first,
                        _ => {}
                    }
                    span.inside.end = ow + 1;
                }
                span
            })
            .collect();
        let fits = (STRIP / rows.max(1)).max(1);
        Unfold {
            geo,
            rows,
            spans,
            strip: ((fits / geo.out_w).clamp(1, geo.out_h), fits.min(geo.out_w)),
            pointwise: is_pointwise(geo),
        }
    }

    fn strips(&self) -> impl Iterator<Item = Strip> + use<> {
        let ((rows, cols), out_h, out_w) = (self.strip, self.geo.out_h, self.geo.out_w);
        (0..out_h).step_by(rows).flat_map(move |h| {
            (0..out_w).step_by(cols).map(move |w| Strip {
                rows: h..out_h.min(h + rows),
                cols: w..out_w.min(w + cols),
            })
        })
    }

    /// The index of a strip's first position in the `out_h · out_w` map.
    fn start(&self, strip: &Strip) -> usize {
        strip.rows.start * self.geo.out_w + strip.cols.start
    }

    /// The kernel's shape for a strip: `out_channels × rows @ rows × columns`.
    fn dims(&self, strip: &Strip) -> Dims {
        Dims {
            m: self.geo.out_channels,
            k: self.rows,
            n: strip.len(),
        }
    }

    /// Visit a strip of `col` one output row at a time, in storage order:
    /// `visit(line, span)` gets the start of the input row it reads, or `None`
    /// in the vertical padding.
    fn walk(&self, strip: &Strip, mut visit: impl FnMut(Option<usize>, &Span)) {
        let geo = self.geo;
        let spans: Vec<_> = (self.spans.iter())
            .map(|span| span.clip(&strip.cols))
            .collect();
        for ic in 0..geo.in_channels {
            for kh in 0..geo.kernel_h {
                for span in &spans {
                    for oh in strip.rows.clone() {
                        let line = geo.source_h(oh, kh);
                        visit(line.map(|ih| (ic * geo.in_h + ih) * geo.in_w), span);
                    }
                }
            }
        }
    }

    /// A strip of `col` for one image, built in `buffer` unless the image can
    /// be read as it is.
    fn columns<'a, T: Real>(
        &self,
        image: &'a [T],
        strip: &Strip,
        buffer: &'a mut Vec<T>,
    ) -> Mat<'a, T> {
        let geo = self.geo;
        if self.pointwise {
            return Mat::new(&image[self.start(strip)..], geo.in_h * geo.in_w, 1);
        }
        let columns = strip.len();
        buffer.resize(self.rows * columns, T::ZERO);
        let mut out = buffer.chunks_exact_mut(strip.cols.len());
        self.walk(strip, |line, span| {
            let row = out.next().expect("one buffer row per visit");
            let Some(line) = line else {
                row.fill(T::ZERO);
                return;
            };
            row[..span.inside.start].fill(T::ZERO);
            row[span.inside.end..].fill(T::ZERO);
            let inside = &mut row[span.inside.clone()];
            let source = &image[line + span.first..];
            if span.step == 1 {
                inside.copy_from_slice(&source[..inside.len()]);
            } else {
                for (slot, &value) in inside.iter_mut().zip(source.iter().step_by(span.step)) {
                    *slot = value;
                }
            }
        });
        Mat::new(buffer, columns, 1)
    }

    /// The adjoint of [`columns`](Self::columns): add a strip back onto the
    /// input positions it was read from, dropping the padding.
    fn fold<T: Real>(&self, buffer: &[T], strip: &Strip, image: &mut [T]) {
        let mut rows = buffer.chunks_exact(strip.cols.len());
        self.walk(strip, |line, span| {
            let row = rows.next().expect("one buffer row per visit");
            let Some(line) = line else { return };
            let inside = &row[span.inside.clone()];
            let target = &mut image[line + span.first..];
            if span.step == 1 {
                for (slot, &value) in target.iter_mut().zip(inside) {
                    *slot = slot.add(value);
                }
            } else {
                for (slot, &value) in target.iter_mut().step_by(span.step).zip(inside) {
                    *slot = slot.add(value);
                }
            }
        });
    }
}

/// Whether the image already is its own unfolding.
fn is_pointwise(geo: &Conv2dGeometry) -> bool {
    geo.window() == 1
        && (geo.out_h, geo.out_w) == (geo.in_h, geo.in_w)
        && geo.source_h(0, 0) == Some(0)
        && geo.source_w(0, 0) == Some(0)
}

/// Whether a matrix product beats the generic loops.
///
/// Unfolding copies one run of `out_w` elements at a time, for about the price
/// of a handful of the loops' multiply-adds however short the run is, and the
/// loops do `out_channels · out_w` of those per run. The limits are measured
/// break-even points. A pointwise convolution copies nothing and always wins.
pub(super) fn pays_off(geo: &Conv2dGeometry, limit: usize) -> bool {
    is_pointwise(geo) || geo.out_channels * geo.out_w > limit
}

/// Whether any window reaches into the zero padding.
pub(super) fn reads_padding(geo: &Conv2dGeometry) -> bool {
    // Sources grow with the output position, so the edges decide.
    let outside_h = |kh| {
        [0, geo.out_h - 1]
            .map(|oh| geo.source_h(oh, kh))
            .contains(&None)
    };
    let outside_w = |kw| {
        [0, geo.out_w - 1]
            .map(|ow| geo.source_w(ow, kw))
            .contains(&None)
    };
    (0..geo.kernel_h).any(outside_h) || (0..geo.kernel_w).any(outside_w)
}

/// Build a `[batch, len]` output one batch item at a time: `body(n, item,
/// buffer, threads)`. The pool splits the batch if that is enough to keep it
/// busy, and otherwise each item's products.
fn for_each_item<T, F>(batch: usize, len: usize, cost_per_element: usize, body: F) -> Vec<T>
where
    T: Real,
    F: Fn(usize, &mut [T], &mut Vec<T>, Threads) + Send + Sync,
{
    let mut out = vec![T::ZERO; batch * len];
    if out.is_empty() {
        return out;
    }
    let run = |base: usize, window: &mut [T], threads| {
        let mut buffer = Vec::new();
        for (n, item) in (base / len..).zip(window.chunks_exact_mut(len)) {
            body(n, item, &mut buffer, threads);
        }
    };
    if splits_across(batch) {
        parallel::for_each_window_mut(&mut out, len, cost_per_element, |base, window| {
            run(base, window, Threads::Caller);
        });
    } else {
        run(0, &mut out, Threads::Pool);
    }
    out
}

/// `output[n] = W @ col[n]`, over dense NCHW / OIHW buffers.
pub(super) fn forward<T: Real>(input: &[T], weight: &[T], geo: &Conv2dGeometry) -> Vec<T> {
    if input.is_empty() {
        return vec![T::ZERO; geo.output_dims().iter().product()];
    }
    let unfold = Unfold::new(geo);
    let image = geo.in_channels * geo.in_h * geo.in_w;
    let map = geo.out_h * geo.out_w;
    let weight = Mat::new(weight, unfold.rows, 1);
    let len = geo.out_channels * map;
    for_each_item(geo.batch, len, unfold.rows, |n, item, buffer, threads| {
        for strip in unfold.strips() {
            let col = unfold.columns(&input[n * image..][..image], &strip, buffer);
            let out = Out {
                data: &mut item[unfold.start(&strip)..],
                rs: map,
                count: 1,
            };
            gemm(
                unfold.dims(&strip),
                |_| (weight, col),
                Write::Replace,
                threads,
                out,
            );
        }
    })
}

/// `input_grad[n] = fold(Wᵀ @ G[n])`.
pub(super) fn input_grad<T: Real>(grad: &[T], weight: &[T], geo: &Conv2dGeometry) -> Vec<T> {
    if grad.is_empty() {
        return vec![T::ZERO; geo.input_dims().iter().product()];
    }
    let unfold = Unfold::new(geo);
    let map = geo.out_h * geo.out_w;
    let len = geo.in_channels * geo.in_h * geo.in_w;
    let weight_t = Mat::new(weight, 1, unfold.rows);
    let cost = weight.len() * map / len.max(1);
    for_each_item(geo.batch, len, cost, |n, item, buffer, threads| {
        for strip in unfold.strips() {
            let Dims { m, k, n: columns } = unfold.dims(&strip);
            let g = Mat::new(
                &grad[n * geo.out_channels * map + unfold.start(&strip)..],
                map,
                1,
            );
            let transposed = Dims {
                m: k,
                k: m,
                n: columns,
            };
            let (data, rs) = if unfold.pointwise {
                (&mut item[unfold.start(&strip)..], map)
            } else {
                buffer.resize(k * columns, T::ZERO);
                (&mut buffer[..], columns)
            };
            let out = Out { data, rs, count: 1 };
            gemm(transposed, |_| (weight_t, g), Write::Replace, threads, out);
            if !unfold.pointwise {
                unfold.fold(buffer, &strip, item);
            }
        }
    })
}

/// `weight_grad = Σ_n G[n] @ col[n]ᵀ`.
///
/// Every batch item contributes to every weight, so the batch is cut into at
/// most [`GROUPS`] runs that each sum into their own copy, and the copies are
/// added in order. The cut depends on the shape alone — with it the rounding —
/// and a weight too large to copy that often gets one group, whose products are
/// then the thing to split.
pub(super) fn weight_grad<T: Real>(grad: &[T], input: &[T], geo: &Conv2dGeometry) -> Vec<T> {
    let unfold = Unfold::new(geo);
    let map = geo.out_h * geo.out_w;
    let image = geo.in_channels * geo.in_h * geo.in_w;
    let len = geo.out_channels * unfold.rows;
    let mut out = vec![T::ZERO; len];
    if out.is_empty() || input.is_empty() {
        return out;
    }

    let accumulate = |items: Range<usize>, sum: &mut [T], threads| {
        let mut buffer = Vec::new();
        for n in items {
            for strip in unfold.strips() {
                let Dims { m, k, n: columns } = unfold.dims(&strip);
                let col = unfold.columns(&input[n * image..][..image], &strip, &mut buffer);
                let g = Mat::new(
                    &grad[n * geo.out_channels * map + unfold.start(&strip)..],
                    map,
                    1,
                );
                let d = Dims {
                    m,
                    k: columns,
                    n: k,
                };
                let out = Out {
                    data: &mut *sum,
                    rs: k,
                    count: 1,
                };
                gemm(
                    d,
                    |_| (g, col.transposed()),
                    Write::Accumulate,
                    threads,
                    out,
                );
            }
        }
    };

    let per_group = if !BLAS && len * GROUPS <= GROUPS_LEN {
        geo.batch.div_ceil(GROUPS)
    } else {
        geo.batch
    };
    let groups = geo.batch.div_ceil(per_group);
    if groups == 1 {
        accumulate(0..geo.batch, &mut out, Threads::Pool);
        return out;
    }
    let mut partials = vec![T::ZERO; groups * len];
    parallel::for_each_window_mut(&mut partials, len, per_group * map, |base, window| {
        for (group, sum) in (base / len..).zip(window.chunks_exact_mut(len)) {
            let start = group * per_group;
            accumulate(
                start..geo.batch.min(start + per_group),
                sum,
                Threads::Caller,
            );
        }
    });
    parallel::for_each_window_mut(&mut out, 1, groups, |base, window| {
        for partial in partials.chunks_exact(len) {
            for (slot, &value) in window.iter_mut().zip(&partial[base..]) {
                *slot = slot.add(value);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests;
