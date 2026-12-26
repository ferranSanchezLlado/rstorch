//! Seeded conformance cases: op x dtype x layout x size.
//!
//! The table pins the values and shapes somebody thought of. This generator
//! draws the rest: lengths on both sides of every kernel threshold, permuted,
//! offset and broadcast operands, index grids smaller than their source, and
//! the values each op defines an answer for. A seed always builds the same
//! case, and consecutive seeds walk every recipe and dtype in turn.
//!
//! # Running it
//!
//! The backend tests run a fixed range of seeds. To run others, or to rerun
//! the seed a failure names, give a range:
//!
//! ```text
//! RSTORCH_CONFORMANCE_SEEDS=0..200000 cargo test --features wgpu --lib generated_cases
//! RSTORCH_CONFORMANCE_SEEDS=4711..4712 cargo test --lib generated_cases
//! ```
//!
//! `RSTORCH_SKIP_STALLED_ROW_TESTS=1` skips the tests that stall threads inside
//! the row kernels, and nothing else. It is for adapters whose own workgroup
//! reductions cannot be trusted, such as software ones.
//!
//! The kernel-coverage gate only applies to the fixed range. The module docs of
//! [`conformance`](super) say how to add an op.

use std::collections::BTreeSet;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{
    ARG_REDUCE_OPS, BINARY_OPS, CMP_OPS, Call, Case, Operand, REDUCE_OPS, UNARY_OPS, Verdict,
    coverage, evaluate, evaluate_with, float_host, judge,
};
use crate::backend::conv_geometry::Conv2dGeometry;
use crate::backend::{Conv2dParams, ConvOp, FusedOp, ReduceOp, UnaryOp, View, dispatch};
use crate::device::Device;
use crate::dtype::{DType, HostConv};
use crate::error::Result;
use crate::layout::Layout;
use crate::rng::Rng;
use crate::shape::Shape;
use crate::storage::{CpuStorage, Storage};

/// Lengths of the axis a kernel walks: both sides of the 16-wide tiles, the
/// 32-wide SIMD groups, the switch to a threadgroup per row at 64, and the
/// 256 threads of such a group.
const LENGTHS: [usize; 16] = [
    1, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257,
];
const DTYPES: [DType; 6] = [
    DType::F32,
    DType::F16,
    DType::I64,
    DType::Bool,
    DType::BF16,
    DType::F64,
];

type Recipe = fn(&mut Gen, DType) -> (Call, Vec<Operand>);

/// One function per kernel family, and how many cases it gets per round: more
/// where it has many ops, or the interesting shapes are rare. The docs of
/// [`conformance`](super) say how to add one.
const RECIPES: [(Recipe, usize); 26] = [
    (full, 1),
    (cast, 2),
    (copy_strided, 1),
    (copy_into, 1),
    (binary, 2),
    (binary_scalar, 2),
    (unary, 4),
    (compare, 2),
    (where_cond, 1),
    (masked_fill, 1),
    (reduce, 2),
    (arg_reduce, 1),
    (matmul, 2),
    (index_select, 1),
    (index_add, 1),
    (gather, 3),
    (scatter_add, 3),
    (arg_sort, 1),
    (conv, 1),
    (conv_backward, 2),
    (pool, 1),
    (softmax, 1),
    (layer_norm, 1),
    (layer_norm_backward, 1),
    (sgd_step, 1),
    (adam_step, 1),
];
/// How often the default run goes through all of [`RECIPES`] in each dtype.
const ROUNDS: usize = 24;

fn cases_per_round() -> usize {
    RECIPES.iter().map(|(_, cases)| cases).sum()
}

/// The seeds to run: a fixed range, or the one in the environment.
fn seeds() -> Range<u64> {
    let Some(range) = std::env::var_os("RSTORCH_CONFORMANCE_SEEDS") else {
        return default_seeds();
    };
    range
        .to_str()
        .and_then(|range| range.split_once(".."))
        .and_then(|(start, end)| Some(start.parse().ok()?..end.parse().ok()?))
        .expect("RSTORCH_CONFORMANCE_SEEDS is a range of seeds, such as 0..5000")
}

fn default_seeds() -> Range<u64> {
    0..(cases_per_round() * DTYPES.len() * ROUNDS) as u64
}

/// The case `seed` stands for.
pub(crate) fn generate(seed: u64) -> Case {
    build(seed, &Shrink::default()).0
}

/// What the shrinker has taken out of a case so far.
#[derive(Clone, Default)]
struct Shrink {
    /// How often to halve each length, in the order they are drawn.
    halvings: Vec<u32>,
    /// Whether every operand is dense.
    dense: bool,
}

/// The recipe and dtype of `seed`, and how many earlier seeds had the same.
fn schedule(seed: u64) -> (Recipe, DType, usize) {
    let (pass, mut nth) = (
        seed as usize / cases_per_round(),
        seed as usize % cases_per_round(),
    );
    let (dtype, round) = (DTYPES[pass % DTYPES.len()], pass / DTYPES.len());
    for (recipe, cases) in RECIPES {
        if nth < cases {
            return (recipe, dtype, round * cases + nth);
        }
        nth -= cases;
    }
    unreachable!("`nth` is below the sum of all cases")
}

/// The case for `seed`, and the draws behind it.
fn build(seed: u64, shrink: &Shrink) -> (Case, Gen) {
    let (recipe, dtype, turn) = schedule(seed);
    let mut g = Gen::new(seed, turn, shrink.clone());
    let (call, operands) = recipe(&mut g, dtype);
    (case(call, operands), g)
}

/// A case named after everything needed to write it out by hand.
fn case(call: Call, operands: Vec<Operand>) -> Case {
    let views: Vec<String> = operands
        .iter()
        .map(|Operand { host, layout }| {
            let (dims, strides) = (layout.dims(), layout.strides());
            let (dtype, offset) = (host.dtype(), layout.offset());
            format!("{dtype}{dims:?} strides {strides:?} offset {offset}")
        })
        .collect();
    let name = format!("{call:?} over [{}]", views.join("; "));
    Case::new(name, call, operands)
}

/// Run the chosen seeds on `device`, and the kernel-coverage gate if they are
/// the default ones. `also` is for kernels the backend's dispatch does not pick
/// on this machine: it gets the same seeds and returns its own failures.
///
/// # Panics
/// On any divergence from the CPU, or any kernel that was neither dispatched
/// nor `excused`.
pub(crate) fn check(
    device: Device,
    declared: &BTreeSet<String>,
    excused: &[(&str, &str)],
    also: impl Fn(Range<u64>) -> Vec<String>,
) {
    let seeds = seeds();
    let backend = dispatch::backend(device);
    let (failures, dispatched) = coverage::during(|| {
        let mut failures = run(device, seeds.clone(), |call, views| {
            call.apply(backend, views)
        });
        failures.extend(also(seeds.clone()));
        failures
    });
    assert!(
        failures.is_empty(),
        "generated cases diverged from the cpu on {device}:\n{}",
        failures.join("\n")
    );
    if seeds == default_seeds() {
        coverage::check(declared, &dispatched, excused).unwrap_or_else(|gap| panic!("{gap}"));
    }
}

/// Most failures worth shrinking before a run gives up.
const MAX_FAILURES: usize = 10;

/// Compare the cases of `seeds` with the CPU, computing them with `apply`.
/// Returns one message per failure: the case, and the smallest one like it
/// that still fails.
pub(crate) fn run(
    device: Device,
    seeds: impl Iterator<Item = u64>,
    apply: impl Fn(&Call, &[View<'_>]) -> Result<Vec<Storage>>,
) -> Vec<String> {
    let backend = dispatch::backend(device);
    let failure = |case: &Case| {
        // A panic would otherwise lose the seed.
        let candidate = catch_unwind(AssertUnwindSafe(|| {
            evaluate_with(backend, case, |views| apply(&case.call, views))
        }));
        match candidate {
            Ok(candidate) => divergence(device, case, candidate),
            Err(_) => Some("panicked".to_owned()),
        }
    };
    seeds
        .filter_map(|seed| {
            let case = generate(seed);
            let why = failure(&case)?;
            let shrunk = minimize(seed, failure);
            Some(format!(
                "seed {seed}: {}\n    {why}\n  shrunk: {shrunk}",
                case.name
            ))
        })
        .take(MAX_FAILURES)
        .collect()
}

/// How `candidate` differs from the CPU's answer.
fn divergence(device: Device, case: &Case, candidate: Result<Vec<CpuStorage>>) -> Option<String> {
    match judge(device, case, candidate) {
        Verdict::Matched | Verdict::ExpectedUnsupported => None,
        Verdict::Skipped => Some("unexpectedly unsupported".to_owned()),
        Verdict::RejectionMismatch(why) | Verdict::Failed(why) => Some(why),
    }
}

/// Halve lengths and densify layouts for as long as the case keeps failing.
fn minimize(seed: u64, failure: impl Fn(&Case) -> Option<String>) -> String {
    // A scheduling race does not fail every time.
    let failure = |case: &Case| (0..3).find_map(|_| failure(case));
    let mut shrink = Shrink::default();
    let (mut smallest, g) = build(seed, &shrink);
    let lengths = g.lengths;
    let mut why = failure(&smallest).unwrap_or_else(|| "did not fail again".to_owned());
    shrink.halvings = vec![0; lengths];
    let mut progress = true;
    while progress {
        progress = false;
        for step in 0..=lengths {
            let mut next = shrink.clone();
            match next.halvings.get_mut(step) {
                Some(halvings) => *halvings += 1,
                None => next.dense = true,
            }
            let (case, _) = build(seed, &next);
            if case.name == smallest.name {
                continue;
            }
            if let Some(reason) = failure(&case) {
                (shrink, smallest, why, progress) = (next, case, reason, true);
            }
        }
    }
    format!("{}\n    {why}", smallest.name)
}

/// Whether to run the tests that hold threads up; see the module docs.
#[allow(dead_code)] // A build may have neither backend.
pub(crate) fn stalled_rows_enabled() -> bool {
    let enabled = std::env::var_os("RSTORCH_SKIP_STALLED_ROW_TESTS").is_none();
    if !enabled {
        eprintln!("skipping: RSTORCH_SKIP_STALLED_ROW_TESTS is set");
    }
    enabled
}

/// Run the kernels that share scratch memory between the threads of a group on
/// `rows` rows of each parallel width, `repeats` times with different data.
///
/// A missing barrier there hardly ever shows by itself: a thread has to be late
/// for a read right after the previous barrier. Where shaders are compiled at
/// run time, the backend's test therefore holds some threads up on purpose.
pub(crate) fn run_wide_rows(device: Device, rows: usize, repeats: u64) -> Vec<String> {
    let row_kernels: [Recipe; 4] = [reduce, softmax, layer_norm, layer_norm_backward];
    let backend = dispatch::backend(device);
    let mut failures = Vec::new();
    for recipe in row_kernels {
        for dtype in [DType::F16, DType::F32] {
            for width in [64, 129, 257] {
                failures.extend((0..repeats).find_map(|seed| {
                    let mut g = Gen::new(seed, seed as usize, Shrink::default());
                    g.fixed = Some([rows, width]);
                    g.strided = false;
                    let (call, operands) = recipe(&mut g, dtype);
                    let case = case(call, operands);
                    let why = divergence(device, &case, evaluate(backend, &case))?;
                    Some(format!("{}: run {seed}: {why}", case.name))
                }));
            }
        }
    }
    failures
}

/// What the elements of an operand may be. Results are compared to within a
/// relative tolerance, so the values an op *accumulates* come from grids whose
/// sums and products are exact in F32: the order a kernel adds them in, which
/// is its own business, then makes no difference.
#[derive(Clone, Copy)]
enum Values {
    /// Multiples of 1/4 up to 8.
    Grid,
    /// Multiples of 1/4 up to 2, for the other factor of a product.
    Small,
    /// Multiples of 1/4 from 1/4 to 2.
    Positive,
    /// Multiples of 2048 up to 61440: a few of them overflow F16, but not its
    /// accumulator.
    Large,
    /// Powers of two next to one, for products.
    Factors,
    /// `Grid` with a few NaNs and infinities.
    NonFinite,
    /// Anything: extremes, fractions, and `Grid`. For ops on single elements.
    /// F32 subnormals are left out, as GPUs may flush them.
    Wild,
    /// Positions along an axis of this length.
    Below(usize),
}

/// The draws behind one case.
struct Gen {
    /// Ops, shapes, and layouts. The number of draws never depends on a
    /// length, so a shrunk case keeps its structure.
    shape: Rng,
    /// Elements.
    value: Rng,
    shrink: Shrink,
    lengths: usize,
    /// How many cases of this recipe and dtype came before.
    turn: usize,
    /// Whether operands may be anything but dense.
    strided: bool,
    /// Replaces the shape of [`Gen::shape`], with the second axis chosen.
    fixed: Option<[usize; 2]>,
}

impl Gen {
    fn new(seed: u64, turn: usize, shrink: Shrink) -> Gen {
        let mut shape = Rng::seed(seed);
        let value = shape.split();
        Gen {
            shape,
            value,
            // The fast kernels need every operand dense, so half of the cases are.
            strided: turn % 2 == 1 && !shrink.dense,
            shrink,
            lengths: 0,
            turn,
            fixed: None,
        }
    }

    /// The op of this case. Ops take turns, first with dense operands and then
    /// with any, so that none depends on the draw to be tested at all.
    fn op<T: Copy>(&mut self, ops: &[T]) -> T {
        self.strided = self.turn / ops.len() % 2 == 1 && !self.shrink.dense;
        ops[self.turn % ops.len()]
    }

    fn below(&mut self, n: usize) -> usize {
        (self.shape.next_u64() % n as u64) as usize
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Copy>(&mut self, options: &[T]) -> T {
        options[self.below(options.len())]
    }

    /// A length from `options`, as often halved as the shrinker asks.
    fn dim(&mut self, options: &[usize]) -> usize {
        let length = self.pick(options);
        let halvings = self.shrink.halvings.get(self.lengths).copied();
        self.lengths += 1;
        (length >> halvings.unwrap_or(0)).max(length.min(1))
    }

    /// A shape, and the axis with a length from [`LENGTHS`]. The others are
    /// short, and now and then empty.
    fn shape(&mut self) -> (Vec<usize>, usize) {
        if let Some(dims) = self.fixed {
            return (dims.to_vec(), 1);
        }
        let rank = 1 + self.below(4);
        let axis = self.below(rank);
        let mut dims = Vec::with_capacity(rank);
        for at in 0..rank {
            let empty = self.one_in(32);
            dims.push(self.dim(match (at == axis, empty) {
                (true, _) => &LENGTHS,
                (false, true) => &[0],
                (false, false) => &[1, 2, 3, 4, 5],
            }));
        }
        (dims, axis)
    }

    /// A shape whose last axis is the long one.
    fn rows(&mut self) -> Vec<usize> {
        let (mut dims, axis) = self.shape();
        let last = dims.len() - 1;
        dims.swap(axis, last);
        dims
    }

    /// The grid of positions `gather` and `scatter_add` take: no longer than
    /// `dims` on the axes it does not index, and often shorter.
    fn grid(&mut self, dims: &[usize], axis: usize) -> Vec<usize> {
        let mut grid = dims.to_vec();
        for (at, length) in grid.iter_mut().enumerate() {
            let shorter = self.one_in(2);
            let short = 1 + self.below((*length).max(1));
            if at == axis {
                *length = self.dim(&[1, 2, 5, 16, 65]);
            } else if shorter {
                *length = short.min(*length);
            }
        }
        grid
    }

    /// An operand of shape `dims`, seen through a layout with any mix of
    /// permuted axes, unused elements around the view, and broadcast axes.
    fn view(&mut self, dtype: DType, dims: &[usize], values: Values) -> Operand {
        let [permuted, narrowed, broadcast] = [(); 3].map(|()| self.one_in(2) && self.strided);
        let mut order: Vec<usize> = (0..dims.len()).collect();
        for at in (1..order.len()).rev() {
            let other = self.below(at + 1);
            if permuted {
                order.swap(at, other);
            }
        }
        let mut strides = vec![0; dims.len()];
        let (mut offset, mut len) = (0, 1);
        for &axis in order.iter().rev() {
            let (before, after, repeated) = (self.below(3), self.below(3), self.one_in(2));
            if broadcast && repeated {
                continue; // Stride 0: one element serves the whole axis.
            }
            let (before, after) = if narrowed { (before, after) } else { (0, 0) };
            strides[axis] = len;
            offset += before * len;
            len *= before + dims[axis] + after;
        }
        let layout = Layout::from_parts(Shape::from(dims.to_vec()), strides.into(), offset)
            .expect("a generated layout is valid");
        Operand::strided(self.host(dtype, values, len), layout)
    }

    fn host(&mut self, dtype: DType, values: Values, len: usize) -> CpuStorage {
        match dtype {
            DType::Bool => {
                let bits = (0..len).map(|_| self.value.next_u64() & 1 == 1);
                HostConv::into_cpu_storage(bits.collect::<Vec<bool>>())
            }
            DType::I64 => {
                let ints = (0..len).map(|_| self.int(values));
                HostConv::into_cpu_storage(ints.collect::<Vec<i64>>())
            }
            _ => {
                let floats: Vec<f32> = (0..len).map(|_| self.float(dtype, values, len)).collect();
                float_host(dtype, &floats)
            }
        }
    }

    fn int(&mut self, values: Values) -> i64 {
        // Pairs that agree in one 32-bit word and differ in the other, next to
        // the ends of the range and of its halves.
        const EXTREMES: [i64; 14] = [
            0,
            5,
            (1 << 32) + 5,
            5 - (1 << 32),
            1 << 32,
            1 << 31,
            u32::MAX as i64,
            -1,
            i64::MAX,
            i64::MIN,
            i64::MIN + 1,
            i64::MIN + 5,
            2049,
            -3_000_000_007,
        ];
        let word = self.value.next_u64();
        let small = (word % 19) as i64 - 9;
        match values {
            Values::Below(length) => (word % length as u64) as i64,
            Values::Wild | Values::NonFinite | Values::Large if word >> 63 == 0 => {
                EXTREMES[(word >> 32) as usize % EXTREMES.len()]
            }
            _ => small,
        }
    }

    fn float(&mut self, dtype: DType, values: Values, len: usize) -> f32 {
        const EXTREMES: [f32; 14] = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            1e30,
            -1e30,
            1e-30,
            -1e-30,
            16_777_216.0,
            1e4,
            88.0,
            -88.0,
            44.0,
            -12.5,
        ];
        const F16_EXTREMES: [f32; 14] = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            65504.0,
            -65504.0,
            65472.0,
            -32768.0,
            6.103_515_6e-5,
            -6.103_515_6e-5,
            2049.0,
            256.0,
            11.0,
            -12.5,
        ];
        let word = self.value.next_u64();
        let choice = (word >> 32) as usize;
        let grid = (word % 65) as f32 / 4.0 - 8.0;
        match values {
            Values::Small => (word % 17) as f32 / 4.0 - 2.0,
            Values::Positive => (1 + word % 8) as f32 / 4.0,
            Values::Large => (word % 61) as f32 * 2048.0 - 61440.0,
            Values::Factors => [0.5, 1.0, 2.0, -0.5, -1.0, -2.0][choice % 6],
            Values::NonFinite if choice.is_multiple_of((len / 3).max(16)) => {
                EXTREMES[word as usize % 3]
            }
            Values::Wild if choice.is_multiple_of(3) => {
                let extremes = if dtype == DType::F16 {
                    F16_EXTREMES
                } else {
                    EXTREMES
                };
                extremes[word as usize % extremes.len()]
            }
            Values::Wild if choice % 3 == 1 => self.value.uniform(-8.0, 8.0) as f32,
            _ => grid,
        }
    }

    /// A scalar argument.
    fn scalar(&mut self) -> f64 {
        self.pick(&[0.0, 1.0, -1.0, 0.1, 2.5, -3.0, 1e5, f64::NAN, f64::INFINITY])
    }
}

fn full(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (len, value) = (g.dim(&LENGTHS), g.scalar());
    (Call::Full { len, dtype, value }, vec![])
}

fn cast(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (to, (dims, _)) = (g.op(&DTYPES), g.shape());
    (Call::Cast(to), vec![g.view(dtype, &dims, Values::Wild)])
}

fn copy_strided(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (dims, _) = g.shape();
    (Call::CopyStrided, vec![g.view(dtype, &dims, Values::Wild)])
}

fn copy_into(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (dims, axis) = g.shape();
    let (start, after) = (g.below(3), g.below(3));
    let mut dst_dims = dims.clone();
    dst_dims[axis] += start + after;
    let call = Call::CopyInto {
        dst_dims,
        fill: g.scalar(),
        axis,
        start,
    };
    (call, vec![g.view(dtype, &dims, Values::Wild)])
}

fn binary(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (op, (dims, _)) = (g.op(&BINARY_OPS), g.shape());
    let operands = [(); 2].map(|()| g.view(dtype, &dims, Values::Wild));
    (Call::Binary(op), operands.into())
}

fn binary_scalar(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (op, scalar, (dims, _)) = (g.op(&BINARY_OPS), g.scalar(), g.shape());
    let x = g.view(dtype, &dims, Values::Wild);
    (Call::BinaryScalar(op, scalar), vec![x])
}

fn unary(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (op, (dims, _)) = (g.op(&UNARY_OPS), g.shape());
    // The reference is wrong for large angles where Rust uses the GNU runtime of
    // Windows, whose `sin` does not know enough digits of pi.
    let wrong = cfg!(all(windows, target_env = "gnu")) && matches!(op, UnaryOp::Sin | UnaryOp::Cos);
    let values = if wrong { Values::Grid } else { Values::Wild };
    (Call::Unary(op), vec![g.view(dtype, &dims, values)])
}

fn compare(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (op, (dims, _)) = (g.op(&CMP_OPS), g.shape());
    let operands = [(); 2].map(|()| g.view(dtype, &dims, Values::Wild));
    (Call::Compare(op), operands.into())
}

fn where_cond(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (dims, _) = g.shape();
    let operands = [DType::Bool, dtype, dtype].map(|dtype| g.view(dtype, &dims, Values::Wild));
    (Call::WhereCond, operands.into())
}

fn masked_fill(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (fill, (dims, _)) = (g.scalar(), g.shape());
    let operands = [dtype, DType::Bool].map(|dtype| g.view(dtype, &dims, Values::Wild));
    (Call::MaskedFill(fill), operands.into())
}

fn reduce(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (op, (dims, axis)) = (g.op(&REDUCE_OPS), g.shape());
    let values = match op {
        ReduceOp::Sum | ReduceOp::Mean => g.pick(&[Values::Grid, Values::Large, Values::NonFinite]),
        ReduceOp::Max | ReduceOp::Min => g.pick(&[Values::Wild, Values::Large, Values::NonFinite]),
        ReduceOp::Prod => Values::Factors,
    };
    let x = g.view(dtype, &dims, values);
    (Call::Reduce(op, axis), vec![x])
}

fn arg_reduce(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let op = g.op(&ARG_REDUCE_OPS);
    let ((dims, axis), values) = (g.shape(), g.pick(&[Values::Wild, Values::Grid]));
    let x = g.view(dtype, &dims, values);
    (Call::ArgReduce(op, axis), vec![x])
}

fn matmul(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let long = g.below(3);
    let [m, k, n] = [0, 1, 2].map(|at| {
        g.dim(if at == long {
            &LENGTHS
        } else {
            &[1, 2, 3, 8, 9, 15, 16, 17, 31, 32, 33]
        })
    });
    let batch: Vec<usize> = (0..g.below(3)).map(|_| g.dim(&[1, 2, 3])).collect();
    let operands = [[m, k], [k, n]].map(|matrix| {
        // Either side may lack batch axes, or repeat along some.
        let mut dims: Vec<usize> = Vec::new();
        let unbatched = g.one_in(3);
        for &length in &batch {
            let repeated = g.one_in(4);
            if !unbatched {
                dims.push(if repeated { 1 } else { length });
            }
        }
        dims.extend(matrix);
        let values = g.pick(&[Values::Grid, Values::Large, Values::NonFinite]);
        g.view(dtype, &dims, values)
    });
    (Call::Matmul, operands.into())
}

fn index_select(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let ((dims, axis), count) = (g.shape(), g.dim(&LENGTHS));
    let x = g.view(dtype, &dims, Values::Wild);
    let indices = g.view(DType::I64, &[count], Values::Below(dims[axis]));
    (Call::IndexSelect(axis), vec![x, indices])
}

fn index_add(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let ((dims, axis), count) = (g.shape(), g.dim(&LENGTHS));
    let values = g.pick(&[Values::Grid, Values::Large, Values::NonFinite]);
    let x = g.view(dtype, &dims, values);
    let indices = g.view(DType::I64, &[count], Values::Below(dims[axis]));
    let mut slices = dims;
    slices[axis] = count;
    let src = g.view(dtype, &slices, values);
    (Call::IndexAdd(axis), vec![x, indices, src])
}

fn gather(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (dims, axis) = g.shape();
    let grid = g.grid(&dims, axis);
    let x = g.view(dtype, &dims, Values::Wild);
    let indices = g.view(DType::I64, &grid, Values::Below(dims[axis]));
    (Call::Gather(axis), vec![x, indices])
}

fn scatter_add(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (dims, axis) = g.shape();
    let grid = g.grid(&dims, axis);
    let values = g.pick(&[Values::Grid, Values::Large, Values::NonFinite]);
    let x = g.view(dtype, &dims, values);
    let indices = g.view(DType::I64, &grid, Values::Below(dims[axis]));
    // The source may be larger than the grid that reads it.
    let mut src_dims = grid;
    let larger = g.one_in(3);
    for length in &mut src_dims {
        let more = g.below(3);
        if larger {
            *length += more;
        }
    }
    let src = g.view(dtype, &src_dims, values);
    (Call::ScatterAdd(axis), vec![x, indices, src])
}

fn arg_sort(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (descending, (dims, axis)) = (g.op(&[false, true]), g.shape());
    let values = g.pick(&[Values::Wild, Values::Grid]);
    let x = g.view(dtype, &dims, values);
    (Call::ArgSort { axis, descending }, vec![x])
}

/// Channel counts: few, and either side of a tile that is 32 or 64 wide.
const CHANNELS: [usize; 7] = [1, 2, 3, 5, 32, 33, 65];

/// A window, and an NCHW shape it fits in. Pooling caps the padding at half
/// the window and ignores the dilation.
fn window(g: &mut Gen, pool: bool) -> (Conv2dParams, [usize; 4]) {
    let mut pair = |options: &[usize]| (g.pick(options), g.pick(options));
    let (kernel, stride, dilation) = (pair(&[1, 2, 3]), pair(&[1, 2, 3]), pair(&[1, 2]));
    let mut padding = pair(&[0, 1, 2]);
    if pool {
        padding = (padding.0.min(kernel.0 / 2), padding.1.min(kernel.1 / 2));
    }
    let params = Conv2dParams {
        kernel,
        stride,
        padding,
        dilation,
    };
    let reach = |kernel: usize, dilation: usize, padding: usize| {
        (dilation * (kernel - 1) + 1)
            .saturating_sub(2 * padding)
            .max(1)
    };
    // A third of the images are large enough that a weight gradient is split.
    let [batch, height, width]: [&[usize]; 3] = if g.one_in(3) {
        [&[2, 3, 5], &[15, 16, 17], &[33, 40, 65]]
    } else {
        [&[1, 2, 3], &[1, 2, 4, 5, 7], &[1, 3, 6, 9, 17, 33]]
    };
    let dims = [
        g.dim(batch),
        g.dim(&CHANNELS),
        g.dim(height).max(reach(kernel.0, dilation.0, padding.0)),
        g.dim(width).max(reach(kernel.1, dilation.1, padding.1)),
    ];
    (params, dims)
}

fn conv(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let ((params, dims), channels) = (window(g, false), g.dim(&CHANNELS));
    let weight = [channels, dims[1], params.kernel.0, params.kernel.1];
    let values = g.pick(&[Values::Grid, Values::Large, Values::NonFinite]);
    let x = g.view(dtype, &dims, values);
    // The padding must not meet an infinite weight.
    let weights = g.pick(&[Values::Small, Values::Small, Values::NonFinite]);
    let w = g.view(dtype, &weight, weights);
    (Call::Conv(ConvOp::Conv2d, params), vec![x, w])
}

fn conv_backward(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let op = g.op(&[ConvOp::Conv2dInputGrad, ConvOp::Conv2dWeightGrad]);
    let ((params, dims), channels) = (window(g, false), g.dim(&CHANNELS));
    let weight = [channels, dims[1], params.kernel.0, params.kernel.1];
    let geometry = Conv2dGeometry::conv2d("conv2d", &dims, &weight, &params)
        .expect("a generated window fits its input");
    let values = g.pick(&[Values::Grid, Values::Large, Values::NonFinite]);
    let grad = g.view(dtype, &geometry.output_dims(), values);
    let x = g.view(dtype, &dims, Values::Small);
    let weights = g.pick(&[Values::Small, Values::Small, Values::NonFinite]);
    let w = g.view(dtype, &weight, weights);
    let operands = match op {
        ConvOp::Conv2dInputGrad => vec![grad, w, x],
        _ => vec![grad, x, w],
    };
    (Call::Conv(op, params), operands)
}

fn pool(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let op = g.op(&[
        ConvOp::MaxPool2d,
        ConvOp::AvgPool2d,
        ConvOp::MaxPool2dBackward,
        ConvOp::AvgPool2dBackward,
    ]);
    let (params, dims) = window(g, true);
    let values = g.pick(&[Values::Grid, Values::Large, Values::NonFinite]);
    let mut operands = vec![g.view(dtype, &dims, values)];
    if matches!(op, ConvOp::MaxPool2dBackward | ConvOp::AvgPool2dBackward) {
        let geometry = Conv2dGeometry::pool("pool2d", &dims, &params)
            .expect("a generated window fits its input");
        operands.insert(0, g.view(dtype, &geometry.output_dims(), Values::Grid));
    }
    (Call::Conv(op, params), operands)
}

fn softmax(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let dims = g.rows();
    let values = g.pick(&[Values::Grid, Values::Large, Values::NonFinite]);
    let x = g.view(dtype, &dims, values);
    (Call::Fused(FusedOp::Softmax, vec![]), vec![x])
}

fn layer_norm(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    // Whether to return the saved statistics as well.
    let saved = g.op(&[false, true]);
    let dims = g.rows();
    let width = [dims[dims.len() - 1]];
    let values = g.pick(&[Values::Grid, Values::Large, Values::NonFinite]);
    // A constant row divides the rounding of its mean by sqrt(eps), so eps is
    // large enough for that to stay below the tolerance.
    let mut scalars = vec![if matches!(values, Values::Large) {
        1e6
    } else {
        0.1
    }];
    if saved {
        scalars.push(1.0);
    }
    let x = g.view(dtype, &dims, values);
    let affine = [(); 2].map(|()| g.view(dtype, &width, Values::Small));
    let operands = std::iter::once(x).chain(affine).collect();
    (Call::Fused(FusedOp::LayerNorm, scalars), operands)
}

fn layer_norm_backward(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let dims = g.rows();
    let wide = dtype.accumulation_dtype();
    let width = dims[dims.len() - 1];
    let mut per_row = dims.clone();
    per_row[dims.len() - 1] = 1;
    let grad = g.view(dtype, &dims, Values::Small);
    let xhat = g.view(wide, &dims, Values::Small);
    let inv_std = g.view(wide, &per_row, Values::Positive);
    let weight = g.view(dtype, &[width], Values::Small);
    let operands = vec![grad, xhat, inv_std, weight];
    (Call::Fused(FusedOp::LayerNorm, vec![]), operands)
}

fn sgd_step(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (dims, _) = g.shape();
    let (momentum, decay) = (g.pick(&[0.0, 0.9]), g.pick(&[0.0, 0.01]));
    let mut operands = vec![
        g.view(dtype, &dims, Values::Grid),
        g.view(dtype, &dims, Values::Grid),
    ];
    if g.one_in(2) && momentum != 0.0 {
        operands.push(g.view(dtype.accumulation_dtype(), &dims, Values::Small));
    }
    let scalars = vec![0.1, momentum, decay];
    (Call::Fused(FusedOp::SgdStep, scalars), operands)
}

fn adam_step(g: &mut Gen, dtype: DType) -> (Call, Vec<Operand>) {
    let (dims, _) = g.shape();
    let (decay, decoupled) = (g.pick(&[0.0, 0.01]), g.pick(&[0.0, 1.0]));
    let wide = dtype.accumulation_dtype();
    let operands = vec![
        g.view(dtype, &dims, Values::Grid),
        g.view(dtype, &dims, Values::Grid),
        g.view(wide, &dims, Values::Small),
        g.view(wide, &dims, Values::Positive),
    ];
    let scalars = vec![0.1, 0.9, 0.999, 1e-8, decay, 0.19, 0.002, decoupled];
    (Call::Fused(FusedOp::AdamStep, scalars), operands)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::{CONV_OPS, FUSED_OPS};
    use super::*;

    /// Every default case is well formed: the reference computes it, or
    /// declines it for a reason the capability tables know.
    #[test]
    fn generated_cases_run_on_the_reference() {
        check(Device::Cpu, &BTreeSet::new(), &[], |_| vec![]);
        assert_eq!(run_wide_rows(Device::Cpu, 2, 1), Vec::<String>::new());
    }

    /// The op a call selects within its kernels, which the coverage gate cannot
    /// tell apart.
    fn op(call: &Call) -> String {
        match call {
            Call::Cast(to) => format!("cast to {to}"),
            Call::Binary(op) => format!("binary {op:?}"),
            Call::BinaryScalar(op, _) => format!("binary_scalar {op:?}"),
            Call::Unary(op) => format!("unary {op:?}"),
            Call::Compare(op) => format!("compare {op:?}"),
            Call::Reduce(op, _) => format!("reduce {op:?}"),
            Call::ArgReduce(op, _) => format!("arg_reduce {op:?}"),
            Call::Conv(op, _) => format!("conv {op:?}"),
            Call::Fused(op, _) => format!("fused {op:?}"),
            Call::ArgSort { descending, .. } => format!("arg_sort descending={descending}"),
            Call::Full { .. } => "full".to_owned(),
            Call::CopyStrided => "copy_strided".to_owned(),
            Call::CopyInto { .. } => "copy_into".to_owned(),
            Call::WhereCond => "where_cond".to_owned(),
            Call::MaskedFill(_) => "masked_fill".to_owned(),
            Call::Matmul => "matmul".to_owned(),
            Call::IndexSelect(_) => "index_select".to_owned(),
            Call::IndexAdd(_) => "index_add".to_owned(),
            Call::Gather(_) => "gather".to_owned(),
            Call::ScatterAdd(_) => "scatter_add".to_owned(),
        }
    }

    /// Every op in every dtype, with dense and with other operands. Which of
    /// them a backend may decline is for the capability tables to say.
    #[test]
    fn every_op_has_cases_in_every_dtype() {
        let mut ops: Vec<String> = [
            "arg_sort descending=false",
            "arg_sort descending=true",
            "copy_strided",
            "copy_into",
            "where_cond",
            "masked_fill",
            "matmul",
            "index_select",
            "index_add",
            "gather",
            "scatter_add",
        ]
        .map(str::to_owned)
        .into();
        let square = Conv2dParams {
            kernel: (1, 1),
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
        };
        ops.extend(DTYPES.map(|to| op(&Call::Cast(to))));
        ops.extend(BINARY_OPS.map(|each| op(&Call::Binary(each))));
        ops.extend(BINARY_OPS.map(|each| op(&Call::BinaryScalar(each, 0.0))));
        ops.extend(UNARY_OPS.map(|each| op(&Call::Unary(each))));
        ops.extend(CMP_OPS.map(|each| op(&Call::Compare(each))));
        ops.extend(REDUCE_OPS.map(|each| op(&Call::Reduce(each, 0))));
        ops.extend(ARG_REDUCE_OPS.map(|each| op(&Call::ArgReduce(each, 0))));
        ops.extend(CONV_OPS.map(|each| op(&Call::Conv(each, square))));
        ops.extend(FUSED_OPS.map(|each| op(&Call::Fused(each, vec![]))));

        let mut cases: BTreeMap<_, [usize; 2]> = BTreeMap::new();
        for seed in default_seeds() {
            let (case, g) = build(seed, &Shrink::default());
            let counts = cases.entry((op(&case.call), schedule(seed).1.to_string()));
            counts.or_default()[usize::from(g.strided)] += 1;
        }
        for op in ops {
            for dtype in DTYPES {
                let counts = cases.get(&(op.clone(), dtype.to_string()));
                let [dense, strided] = counts.copied().unwrap_or_default();
                assert!(
                    dense >= 2 && strided >= 2,
                    "{op} in {dtype}: {dense} dense and {strided} other cases"
                );
            }
        }
    }

    #[test]
    fn a_failure_is_shrunk_to_the_smallest_case_that_fails() {
        // Stands in for a kernel that is wrong from 16 elements along an axis.
        let wide = |case: &Case| {
            let dims = case.operands[0].layout.dims();
            (dims.iter().any(|&length| length >= 16)).then(|| "too wide".to_owned())
        };
        let seed = default_seeds()
            .find(|&seed| {
                let case = generate(seed);
                matches!(case.call, Call::CopyStrided) && case.name.contains("257")
            })
            .unwrap();
        let shrunk = minimize(seed, wide);
        assert!(shrunk.contains("16"), "{shrunk}");
        assert!(shrunk.contains("offset 0"), "{shrunk}");
        assert!(!shrunk.contains("257"), "{shrunk}");
    }
}
