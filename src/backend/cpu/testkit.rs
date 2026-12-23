//! Helpers the CPU kernel tests share.

use crate::layout::Layout;
use crate::shape::Shape;

/// A tiny seeded xorshift PRNG (no external crate).
pub(super) struct Prng(pub(super) u64);
impl Prng {
    pub(super) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Exact comparison key for one output element: its bit pattern.
pub(super) trait ExactBits: Copy {
    /// The element's bits, widened to `u64` so one helper covers every dtype.
    fn exact_bits(self) -> u64;
}
impl ExactBits for f32 {
    fn exact_bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl ExactBits for f64 {
    fn exact_bits(self) -> u64 {
        self.to_bits()
    }
}
impl ExactBits for half::f16 {
    fn exact_bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl ExactBits for half::bf16 {
    fn exact_bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl ExactBits for i64 {
    fn exact_bits(self) -> u64 {
        self as u64
    }
}
impl ExactBits for bool {
    fn exact_bits(self) -> u64 {
        u64::from(self)
    }
}

/// A layout of `dims` over a storage of the returned length: its axes laid out
/// in random order, each repeating one element, dense, or cut from a wider one.
pub(super) fn fuzzed_layout(rng: &mut Prng, dims: &[usize]) -> (Layout, usize) {
    let mut order: Vec<usize> = (0..dims.len()).collect();
    if rng.below(3) > 0 {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
    }
    let mut strides = vec![0; dims.len()];
    let (mut offset, mut len) = (0, 1);
    for &axis in order.iter().rev() {
        let (before, after) = match rng.below(6) {
            0 => continue,
            1 => (rng.below(3), rng.below(3)),
            _ => (0, 0),
        };
        strides[axis] = len;
        offset += before * len;
        len *= before + dims[axis].max(1) + after;
    }
    let layout = Layout::from_parts(
        Shape::from(dims.to_vec()),
        strides.into_boxed_slice(),
        offset,
    );
    let mut layout = layout.unwrap();
    // An axis cut to nothing at its end can leave the offset past the storage.
    if dims.contains(&0) && rng.below(2) == 0 {
        let strides = layout.strides().into();
        let offset = layout.offset() + len + 1;
        layout = Layout::from_parts(Shape::from(dims.to_vec()), strides, offset).unwrap();
    }
    (layout, len)
}

/// Run `check` in thread pools of the given sizes, or once without `rayon`.
pub(super) fn in_pools_of(sizes: impl IntoIterator<Item = usize>, check: impl Fn() + Send + Sync) {
    #[cfg(feature = "rayon")]
    for size in sizes {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(size).build();
        pool.unwrap().install(&check);
    }
    #[cfg(not(feature = "rayon"))]
    {
        drop(sizes);
        check();
    }
}
