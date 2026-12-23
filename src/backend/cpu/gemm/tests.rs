//! The gemm kernels against a naive nest, and against themselves under every
//! way of splitting the work.

use super::*;

/// xorshift64: reproducible inputs without pulling in a dependency.
fn noise(seed: u64, len: usize) -> Vec<f64> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// A test element type: narrowed from noise, widened to check, compared by bits.
trait Sample: Real + std::fmt::Debug {
    const EPS: f64;
    fn new(value: f64) -> Self;
    fn wide(self) -> f64;
    fn bits(self) -> u64;
}

impl Sample for f32 {
    const EPS: f64 = f32::EPSILON as f64;
    fn new(value: f64) -> f32 {
        value as f32
    }
    fn wide(self) -> f64 {
        f64::from(self)
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

impl Sample for f64 {
    const EPS: f64 = f64::EPSILON;
    fn new(value: f64) -> f64 {
        value
    }
    fn wide(self) -> f64 {
        self
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

fn samples<T: Sample>(seed: u64, len: usize) -> Vec<T> {
    noise(seed, len).into_iter().map(T::new).collect()
}

fn bits<T: Sample>(values: &[T]) -> Vec<u64> {
    values.iter().map(|v| v.bits()).collect()
}

/// `(rs, cs)` for a `rows × cols` operand: row-major, column-major, with gaps
/// along both axes, and one row broadcast to all.
fn layouts(rows: usize, cols: usize) -> [(usize, usize); 4] {
    [(cols, 1), (1, rows), (2 * cols + 3, 2), (0, 1)]
}

/// A single dense product as the output.
fn one<T>(d: Dims, data: &mut [T]) -> Out<'_, T> {
    Out {
        data,
        rs: d.n,
        count: 1,
    }
}

/// Shapes on both sides of every boundary the kernels have: the direct/packed
/// switch, full and partial micro-tiles, the dot product's 32- and 8-lane
/// steps, and `matrixmultiply`'s 256-deep and 64-tall panels.
const SHAPES: [(usize, usize, usize); 13] = [
    (1, 1, 1),
    (1, 7, 40),
    (1, 300, 33),
    (3, 47, 19),
    (4, 64, 64),
    (5, 1, 5),
    (5, 9, 23),
    (40, 17, 1),
    (33, 70, 4),
    (17, 31, 29),
    (16, 257, 8),
    (70, 40, 65),
    (9, 520, 11),
];

fn for_each_case<T: Sample>(mut check: impl FnMut(Dims, Mat<'_, T>, Mat<'_, T>)) {
    for (m, k, n) in SHAPES {
        for (index, (lhs_rs, lhs_cs)) in layouts(m, k).into_iter().enumerate() {
            // Every layout on each side, against its own kind and one other.
            for other in [index, (index + 1) % 4] {
                let (rhs_rs, rhs_cs) = layouts(k, n)[other];
                let lhs = samples::<T>(11, (m - 1) * lhs_rs + (k - 1) * lhs_cs + 1);
                let rhs = samples::<T>(13, (k - 1) * rhs_rs + (n - 1) * rhs_cs + 1);
                check(
                    Dims { m, k, n },
                    Mat::new(&lhs, lhs_rs, lhs_cs),
                    Mat::new(&rhs, rhs_rs, rhs_cs),
                );
            }
        }
    }
}

/// Any order of `k` additions of rounded products is within
/// `k · eps · Σ|a·b|` of the exact value, to first order; `+ 2` covers the
/// accumulate step and the second-order terms.
fn within_the_summation_bound<T: Sample>() {
    for_each_case::<T>(|d, lhs, rhs| {
        for write in [Write::Replace, Write::Accumulate] {
            let start = samples::<T>(17, d.m * d.n);
            let mut got = start.clone();
            gemm(d, |_| (lhs, rhs), write, Threads::Pool, one(d, &mut got));
            for (index, value) in got.iter().enumerate() {
                let (i, j) = (index / d.n, index % d.n);
                let mut exact = match write {
                    Write::Replace => 0.0,
                    Write::Accumulate => start[index].wide(),
                };
                let mut magnitude = exact.abs();
                for p in 0..d.k {
                    let a = lhs.data[i * lhs.rs + p * lhs.cs].wide();
                    let b = rhs.data[p * rhs.rs + j * rhs.cs].wide();
                    exact += a * b;
                    magnitude += (a * b).abs();
                }
                // The f64 reference is itself rounded, hence the factor of two.
                let bound = 2.0 * (d.k + 2) as f64 * T::EPS * magnitude;
                let error = (value.wide() - exact).abs();
                assert!(
                    error <= bound,
                    "{}x{}x{} at ({i}, {j}): off by {error:e}, bound {bound:e}",
                    d.m,
                    d.k,
                    d.n
                );
            }
        }
    });
}

#[test]
fn results_are_within_the_summation_bound() {
    within_the_summation_bound::<f32>();
    within_the_summation_bound::<f64>();
}

fn partitions_agree<T: Sample>() {
    for_each_case::<T>(|d, lhs, rhs| {
        for write in [Write::Replace, Write::Accumulate] {
            let start = samples::<T>(19, d.m * d.n);
            let run = |block: (usize, usize)| {
                let mut out = start.clone();
                run_blocks(
                    d,
                    |_| (lhs, rhs),
                    write,
                    Threads::Caller,
                    block,
                    one(d, &mut out),
                );
                bits(&out)
            };
            let whole = run((d.m, d.n));
            // One row or column at a time, edges that miss the micro-kernel's
            // tile, and edges that sit on it.
            for (rows, cols) in [(1, d.n), (d.m, 1), (7, 5), (16, 24)] {
                let block = (rows.min(d.m), cols.min(d.n));
                assert_eq!(
                    run(block),
                    whole,
                    "{}x{}x{} in blocks of {block:?}",
                    d.m,
                    d.k,
                    d.n
                );
            }
        }
    });
}

/// What the module docs say about splitting work. If a `matrixmultiply` upgrade
/// fails this, blocks have to become a function of the shape alone.
#[test]
fn every_partition_gives_the_same_bits() {
    partitions_agree::<f32>();
    partitions_agree::<f64>();
}

/// The same claim through the real scheduler, on products large enough to be
/// split: a batch of matrices, one big one, and one too short for packing.
#[cfg(feature = "rayon")]
#[test]
fn every_pool_size_gives_the_same_bits() {
    for (count, m, k, n) in [(5, 64, 70, 90), (1, 70, 300, 130), (1, 2, 300, 2000)] {
        let d = Dims { m, k, n };
        let lhs = samples::<f32>(23, count * m * k);
        let rhs = samples::<f32>(29, count * n * k);
        let run = |threads| {
            let operands = |b: usize| {
                (
                    Mat::new(&lhs[b * m * k..], k, 1),
                    Mat::new(&rhs[b * n * k..], 1, k),
                )
            };
            let mut out = vec![0.0f32; count * m * n];
            let target = Out {
                data: &mut out,
                rs: n,
                count,
            };
            gemm(d, operands, Write::Replace, threads, target);
            bits(&out)
        };
        let sequential = run(Threads::Caller);
        // Largest first: `parallel` keeps the first pool size it sees, and with
        // one thread it would never split anything.
        for size in [12, 3, 2, 1] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(size)
                .build()
                .unwrap();
            assert_eq!(
                pool.install(|| run(Threads::Pool)),
                sequential,
                "{count} x {m}x{k}x{n} on {size} threads"
            );
        }
    }
}

/// A row stride wider than the product leaves the gaps alone: convolution
/// writes strips of a feature map this way.
#[test]
fn a_strided_output_keeps_its_gaps() {
    for m in [2, 9] {
        let d = Dims { m, k: 3, n: 4 };
        let (lhs, rhs) = (vec![1.0f32; m * 3], [1.0f32; 12]);
        let operands = |_| (Mat::new(&lhs[..], 3, 1), Mat::new(&rhs[..], 4, 1));
        let mut data = vec![-1.0f32; m * 6];
        let out = Out {
            data: &mut data,
            rs: 6,
            count: 1,
        };
        gemm(d, operands, Write::Replace, Threads::Pool, out);
        for row in data.chunks(6) {
            assert_eq!(row, [3.0, 3.0, 3.0, 3.0, -1.0, -1.0]);
        }
    }
}

#[test]
fn an_empty_inner_product_is_zero() {
    let d = Dims { m: 2, k: 0, n: 3 };
    let empty = Mat::new(&[], 0, 1);
    let mut out = [7.0f32; 6];
    gemm(
        d,
        |_| (empty, empty),
        Write::Accumulate,
        Threads::Pool,
        one(d, &mut out),
    );
    assert_eq!(out, [7.0; 6]);
    gemm(
        d,
        |_| (empty, empty),
        Write::Replace,
        Threads::Pool,
        one(d, &mut out),
    );
    assert_eq!(out, [0.0; 6]);
}

/// The raw-pointer kernels trust the extents, so a short buffer must be caught
/// before they run.
#[test]
#[should_panic(expected = "gemm operand out of bounds")]
fn a_short_operand_panics() {
    let d = Dims { m: 8, k: 8, n: 8 };
    let (lhs, rhs) = ([1.0f32; 64], [1.0f32; 63]);
    let operands = |_| (Mat::new(&lhs[..], 8, 1), Mat::new(&rhs[..], 8, 1));
    gemm(
        d,
        operands,
        Write::Replace,
        Threads::Pool,
        one(d, &mut [0.0; 64]),
    );
}

#[test]
#[should_panic(expected = "gemm output out of bounds")]
fn a_short_output_panics() {
    let d = Dims { m: 8, k: 8, n: 8 };
    let data = [1.0f32; 64];
    let operands = |_| (Mat::new(&data[..], 8, 1), Mat::new(&data[..], 8, 1));
    gemm(
        d,
        operands,
        Write::Replace,
        Threads::Pool,
        one(d, &mut [0.0; 63]),
    );
}
