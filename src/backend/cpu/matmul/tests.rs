//! The matmul kernel across loop orders, batch broadcasting, and stride-aware
//! operand views.

use super::*;
use crate::backend::View;
use crate::dtype::DType;
use crate::layout::Layout;
use crate::shape::Shape;
use crate::storage::CpuStorage;
use std::sync::Arc;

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

/// The resolved output shape of a matmul: broadcast batch dims followed
/// by `[m, n]`.
fn matmul_shape(lhs: &Layout, rhs: &Layout) -> Shape {
    let p = plan(lhs, rhs).unwrap();
    let mut dims = p.batch.clone();
    dims.push(p.m);
    dims.push(p.n);
    Shape::from(dims)
}

/// xorshift64: reproducible inputs without pulling in a dependency.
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
        (self.next() % 400) as f32 / 100.0 - 2.0
    }
}

#[test]
fn zero_sized_output_is_empty_and_does_not_panic() {
    // A zero-extent *batch* axis (the third case) used to panic with a
    // divide-by-zero while decoding batch coords: the batch count was
    // clamped up to 1, so the decode ran anyway and took `rem % 0`.
    for (ad, bd) in [
        (vec![0usize, 3], vec![3usize, 2]),
        (vec![2, 3], vec![3, 0]),
        (vec![0, 2, 3], vec![0, 3, 2]),
    ] {
        let la = Layout::contiguous(ad.clone()).unwrap();
        let lb = Layout::contiguous(bd.clone()).unwrap();
        // Size each buffer to its own view, so this exercises a genuine
        // zero-sized walk rather than an undersized storage.
        let a = f32_storage(vec![1.0; la.shape().num_elements()]);
        let b = f32_storage(vec![1.0; lb.shape().num_elements()]);
        let r = matmul(View::new(&a, &la), View::new(&b, &lb)).unwrap();
        assert!(
            as_f32(&r).is_empty(),
            "expected an empty output for {ad:?} @ {bd:?}"
        );
        assert_eq!(matmul_shape(&la, &lb).num_elements(), 0);
    }
}

// ----- golden 2-D ---------------------------------------------------

#[test]
fn matmul_2x3_by_3x2() {
    // A = [[1,2,3],[4,5,6]]  B = [[7,8],[9,10],[11,12]]
    // AB = [[58,64],[139,154]]
    let a = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = f32_storage(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let la = Layout::contiguous([2, 3]).unwrap();
    let lb = Layout::contiguous([3, 2]).unwrap();
    let r = matmul(View::new(&a, &la), View::new(&b, &lb)).unwrap();
    assert_eq!(as_f32(&r), vec![58.0, 64.0, 139.0, 154.0]);
    assert_eq!(matmul_shape(&la, &lb).dims(), &[2, 2]);
}

#[test]
fn matmul_identity() {
    let a = f32_storage(vec![1.0, 2.0, 3.0, 4.0]);
    let id = f32_storage(vec![1.0, 0.0, 0.0, 1.0]);
    let l = Layout::contiguous([2, 2]).unwrap();
    let r = matmul(View::new(&a, &l), View::new(&id, &l)).unwrap();
    assert_eq!(as_f32(&r), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn matmul_vector_shaped_1xk_kx1() {
    // (1x3) x (3x1) -> (1x1) dot product.
    let a = f32_storage(vec![1.0, 2.0, 3.0]);
    let b = f32_storage(vec![4.0, 5.0, 6.0]);
    let la = Layout::contiguous([1, 3]).unwrap();
    let lb = Layout::contiguous([3, 1]).unwrap();
    let r = matmul(View::new(&a, &la), View::new(&b, &lb)).unwrap();
    assert_eq!(as_f32(&r), vec![32.0]); // 4+10+18
}

// ----- transposed / strided operands --------------------------------

#[test]
fn matmul_with_transposed_rhs() {
    // A (2x3) times B^T where B is (2x3): result (2x2).
    // The classic linear-layer pattern x @ w.T.
    let a = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]); // 2x3
    let w = f32_storage(vec![1.0, 0.0, -1.0, 2.0, 1.0, 0.0]); // 2x3
    let la = Layout::contiguous([2, 3]).unwrap();
    let lw = Layout::contiguous([2, 3]).unwrap();
    let lw_t = lw.transpose(0, 1).unwrap(); // 3x2 view, strided
    let r = matmul(View::new(&a, &la), View::new(&w, &lw_t)).unwrap();
    // row0 . w0 = 1*1+2*0+3*-1 = -2 ; row0 . w1 = 1*2+2*1+3*0 = 4
    // row1 . w0 = 4-6 = -2 ; row1 . w1 = 8+5 = 13
    assert_eq!(as_f32(&r), vec![-2.0, 4.0, -2.0, 13.0]);
}

#[test]
fn matmul_with_transposed_lhs() {
    // Backing A stored as 3x2; use its transpose (2x3) as lhs.
    let a = f32_storage(vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]); // 3x2
    let la = Layout::contiguous([3, 2]).unwrap();
    let la_t = la.transpose(0, 1).unwrap(); // logical 2x3: [[1,2,3],[4,5,6]]
    let b = f32_storage(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let lb = Layout::contiguous([3, 2]).unwrap();
    let r = matmul(View::new(&a, &la_t), View::new(&b, &lb)).unwrap();
    assert_eq!(as_f32(&r), vec![58.0, 64.0, 139.0, 154.0]);
}

// ----- batched ------------------------------------------------------

#[test]
fn matmul_batched_3d() {
    // batch 2 of (2x2) x (2x2).
    let a = f32_storage(vec![
        1.0, 2.0, 3.0, 4.0, // batch 0
        5.0, 6.0, 7.0, 8.0, // batch 1
    ]);
    let b = f32_storage(vec![
        1.0, 0.0, 0.0, 1.0, // identity
        2.0, 0.0, 0.0, 2.0, // 2*identity
    ]);
    let la = Layout::contiguous([2, 2, 2]).unwrap();
    let lb = Layout::contiguous([2, 2, 2]).unwrap();
    let r = matmul(View::new(&a, &la), View::new(&b, &lb)).unwrap();
    // batch0 * I = batch0; batch1 * 2I = 2*batch1
    assert_eq!(as_f32(&r), vec![1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0]);
    assert_eq!(matmul_shape(&la, &lb).dims(), &[2, 2, 2]);
}

#[test]
fn matmul_broadcast_batch_lhs_single() {
    // lhs (1,2,2) broadcast against rhs (3,2,2): output (3,2,2).
    let a = f32_storage(vec![1.0, 0.0, 0.0, 1.0]); // one identity
    let b = f32_storage(vec![
        1.0, 2.0, 3.0, 4.0, //
        5.0, 6.0, 7.0, 8.0, //
        9.0, 10.0, 11.0, 12.0,
    ]);
    let la = Layout::contiguous([1, 2, 2]).unwrap();
    let lb = Layout::contiguous([3, 2, 2]).unwrap();
    let r = matmul(View::new(&a, &la), View::new(&b, &lb)).unwrap();
    // identity * each batch = that batch unchanged.
    assert_eq!(as_f32(&r), as_f32(&b));
    assert_eq!(matmul_shape(&la, &lb).dims(), &[3, 2, 2]);
}

#[test]
fn matmul_broadcast_batch_rank_mismatch() {
    // lhs rank-2 (2x3) broadcasts against rhs (4,3,2): output (4,2,2).
    let a = f32_storage(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]); // 2x3
    let b_data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let b = f32_storage(b_data);
    let la = Layout::contiguous([2, 3]).unwrap();
    let lb = Layout::contiguous([4, 3, 2]).unwrap();
    let r = matmul(View::new(&a, &la), View::new(&b, &lb)).unwrap();
    assert_eq!(matmul_shape(&la, &lb).dims(), &[4, 2, 2]);
    // Cross-check batch 0 by hand: a @ b[0], b[0]=[[0,1],[2,3],[4,5]].
    // row0: 1*0+2*2+3*4=16 ; 1*1+2*3+3*5=22
    let out = as_f32(&r);
    assert_eq!(&out[0..2], &[16.0, 22.0]);
}

// ----- Acc contract -------------------------------------------------

#[test]
fn f16_matmul_accumulates_in_f32() {
    // Inner dim large enough that a dtype-native f16 accumulation would
    // lose precision, but f32 accumulation is exact. (1 x k) . (k x 1)
    // of all-ones = k. k=4096 is exactly representable in f16 output.
    let k = 4096usize;
    let a = vec![half::f16::from_f32(1.0); k];
    let b = vec![half::f16::from_f32(1.0); k];
    let sa = Storage::Cpu(CpuStorage::F16(Arc::new(a)));
    let sb = Storage::Cpu(CpuStorage::F16(Arc::new(b)));
    let la = Layout::contiguous([1, k]).unwrap();
    let lb = Layout::contiguous([k, 1]).unwrap();
    let r = matmul(View::new(&sa, &la), View::new(&sb, &lb)).unwrap();
    let out = match &r {
        Storage::Cpu(CpuStorage::F16(v)) => v.as_ref().clone(),
        _ => panic!("expected f16"),
    };
    assert_eq!(out[0].to_f32(), 4096.0);
}

#[test]
fn bf16_matmul_accumulates_in_f32() {
    let k = 4096usize;
    let one = half::bf16::from_f32(1.0);
    let a = Storage::Cpu(CpuStorage::BF16(Arc::new(vec![one; k])));
    let b = Storage::Cpu(CpuStorage::BF16(Arc::new(vec![one; k * 2])));
    let la = Layout::contiguous([1, k]).unwrap();
    let lb = Layout::contiguous([k, 2]).unwrap();
    let r = matmul(View::new(&a, &la), View::new(&b, &lb)).unwrap();
    let Storage::Cpu(CpuStorage::BF16(out)) = r else {
        panic!("expected bf16")
    };
    assert!(out.iter().all(|value| value.to_f32() == 4096.0));

    let transposed = Storage::Cpu(CpuStorage::BF16(Arc::new(vec![one; k * 2])));
    let transposed_layout = Layout::contiguous([2, k]).unwrap().transpose(0, 1).unwrap();
    let r = matmul(
        View::new(&a, &la),
        View::new(&transposed, &transposed_layout),
    )
    .unwrap();
    let Storage::Cpu(CpuStorage::BF16(out)) = r else {
        panic!("expected bf16")
    };
    assert!(out.iter().all(|value| value.to_f32() == 4096.0));
}

#[test]
fn i64_matmul_accumulates_in_i64() {
    // Values whose products/sum exceed i32 range.
    let a = Storage::Cpu(CpuStorage::I64(Arc::new(vec![100_000, 100_000])));
    let b = Storage::Cpu(CpuStorage::I64(Arc::new(vec![100_000, 100_000])));
    let la = Layout::contiguous([1, 2]).unwrap();
    let lb = Layout::contiguous([2, 1]).unwrap();
    let r = matmul(View::new(&a, &la), View::new(&b, &lb)).unwrap();
    // 100000*100000*2 = 20,000,000,000
    assert_eq!(as_i64(&r), vec![20_000_000_000]);
}

// ----- cross-check vs naive reference on random strided inputs ------

#[test]
fn matmul_matches_naive_reference_random() {
    let mut rng = Prng(0x1234_5678_9ABC_DEF0);
    for _ in 0..200 {
        let batch = 1 + rng.below(2); // 1..2 batch
        let m = 1 + rng.below(3);
        let k = 1 + rng.below(4);
        let n = 1 + rng.below(3);
        let a: Vec<f32> = (0..batch * m * k).map(|_| rng.f()).collect();
        let b: Vec<f32> = (0..batch * k * n).map(|_| rng.f()).collect();
        let sa = f32_storage(a.clone());
        let sb = f32_storage(b.clone());
        let la = Layout::contiguous([batch, m, k]).unwrap();
        let lb = Layout::contiguous([batch, k, n]).unwrap();
        let got = as_f32(&matmul(View::new(&sa, &la), View::new(&sb, &lb)).unwrap());
        // naive
        let mut expected = vec![0.0f32; batch * m * n];
        for bi in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        acc += a[bi * m * k + i * k + p] * b[bi * k * n + p * n + j];
                    }
                    expected[bi * m * n + i * n + j] = acc;
                }
            }
        }
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 1e-3, "matmul mismatch {g} vs {e}");
        }
    }
}

/// F32 and F64 take [`gemm`]; the generic kernel, which the other dtypes run,
/// is the reference. Batched, broadcast and transposed operands, within the
/// `k · eps · Σ|a·b|` either summation order is allowed.
#[test]
fn matmul_agrees_with_the_generic_kernel() {
    let mut rng = Prng(0x0BAD_CAFE_1234_5678);
    let (m, k, n) = (13, 40, 21);
    for (lhs_batch, rhs_batch) in [
        (vec![], vec![]),
        (vec![3], vec![3]),
        (vec![], vec![2]),
        (vec![2, 1], vec![3]),
    ] {
        for transpose_rhs in [false, true] {
            let tail = if transpose_rhs { [n, k] } else { [k, n] };
            let la = Layout::contiguous([&lhs_batch[..], &[m, k]].concat()).unwrap();
            let mut lb = Layout::contiguous([&rhs_batch[..], &tail].concat()).unwrap();
            if transpose_rhs {
                lb = lb.transpose(lb.rank() - 2, lb.rank() - 1).unwrap();
            }
            let a: Vec<f32> = (0..la.shape().num_elements()).map(|_| rng.f()).collect();
            let b: Vec<f32> = (0..lb.shape().num_elements()).map(|_| rng.f()).collect();
            let plan = plan(&la, &lb).unwrap();
            let expected = matmul_generic(&a, &b, &plan);
            // Inputs are below 2 in magnitude, so `Σ|a·b| <= 4k`.
            let bound = (2 * k * 4 * k) as f64;

            let (wide_a, wide_b) = (
                a.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                b.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            );
            let wide_expected = matmul_generic(&wide_a, &wide_b, &plan);

            let got = as_f32(
                &matmul(
                    View::new(&f32_storage(a), &la),
                    View::new(&f32_storage(b), &lb),
                )
                .unwrap(),
            );
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(&expected) {
                let error = f64::from((g - e).abs());
                assert!(error <= bound * f64::from(f32::EPSILON), "{g} vs {e}");
            }

            let f64_storage = |data| Storage::Cpu(CpuStorage::F64(Arc::new(data)));
            let wide = matmul(
                View::new(&f64_storage(wide_a), &la),
                View::new(&f64_storage(wide_b), &lb),
            )
            .unwrap();
            let Storage::Cpu(CpuStorage::F64(wide)) = wide else {
                panic!("expected f64 storage")
            };
            assert_eq!(wide.len(), wide_expected.len());
            for (g, e) in wide.iter().zip(&wide_expected) {
                assert!((g - e).abs() <= bound * f64::EPSILON, "{g} vs {e}");
            }
        }
    }
}

/// One rhs shared by the whole batch is one product over the flattened rows,
/// down to the bits, whichever way the lhs rows can be flattened.
#[test]
fn a_shared_rhs_folds_the_batch_into_rows() {
    let mut rng = Prng(0x51AB_0000_7777_0001);
    let (k, n) = (40, 17);
    let b: Vec<f32> = (0..k * n).map(|_| rng.f()).collect();
    let rhs = f32_storage(b);
    let rhs_flat = Layout::contiguous([n, k]).unwrap().transpose(0, 1).unwrap();
    for dims in [
        vec![6, 5, k],
        vec![2, 3, 5, k],
        vec![30, 1, k],
        vec![1, 30, k],
    ] {
        let a: Vec<f32> = (0..30 * k).map(|_| rng.f()).collect();
        let lhs = f32_storage(a);
        let batched = Layout::contiguous(dims.clone()).unwrap();
        let mut target = dims.clone();
        target.truncate(dims.len() - 2);
        target.extend([k, n]);
        for rhs_layout in [
            rhs_flat.clone(),
            rhs_flat.broadcast_to(&Shape::from(target)).unwrap(),
        ] {
            assert!(shared_rhs_row_stride(&plan(&batched, &rhs_layout).unwrap()).is_some());
            let flat = Layout::contiguous([30, k]).unwrap();
            let got = matmul(View::new(&lhs, &batched), View::new(&rhs, &rhs_layout)).unwrap();
            let expected = matmul(View::new(&lhs, &flat), View::new(&rhs, &rhs_flat)).unwrap();
            assert_eq!(as_f32(&got), as_f32(&expected), "{dims:?}");
        }
    }

    // Rows that are not evenly spaced, or a rhs per item, stay separate.
    let gapped = Layout::contiguous([6, 7, k]).unwrap();
    let gapped = gapped.narrow(1, 0, 5).unwrap();
    assert!(shared_rhs_row_stride(&plan(&gapped, &rhs_flat).unwrap()).is_none());
    let own = Layout::contiguous([6, k, n]).unwrap();
    let batched = Layout::contiguous([6, 5, k]).unwrap();
    assert!(shared_rhs_row_stride(&plan(&batched, &own).unwrap()).is_none());
}

/// The batched paths through the scheduler: a shared rhs, which becomes one
/// large product, and one that cannot be folded.
#[cfg(feature = "rayon")]
#[test]
fn batched_products_give_the_same_bits_on_any_pool() {
    let mut rng = Prng(0x51AB_0000_7777_0002);
    let (batch, m, k, n) = (24, 6, 96, 80);
    let a = f32_storage((0..batch * (m + 1) * k).map(|_| rng.f()).collect());
    let w = f32_storage((0..k * n).map(|_| rng.f()).collect());
    let rhs = Layout::contiguous([n, k]).unwrap().transpose(0, 1).unwrap();
    let gapped = Layout::contiguous([batch, m + 1, k]).unwrap();
    for lhs in [
        Layout::contiguous([batch, m, k]).unwrap(),
        gapped.narrow(1, 0, m).unwrap(),
    ] {
        let on = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let out = pool.install(|| matmul(View::new(&a, &lhs), View::new(&w, &rhs)).unwrap());
            as_f32(&out)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        // Largest first: `parallel` keeps the first pool size it sees, and with
        // one thread it would never split anything.
        let most = on(12);
        for threads in [5, 2, 1] {
            assert!(on(threads) == most, "{threads} threads");
        }
    }
}

// ----- error contracts ---------------------------------------------

#[test]
fn matmul_inner_dim_mismatch_is_shape_error() {
    let a = f32_storage(vec![1.0; 6]); // 2x3
    let b = f32_storage(vec![1.0; 8]); // 4x2
    let la = Layout::contiguous([2, 3]).unwrap();
    let lb = Layout::contiguous([4, 2]).unwrap();
    assert!(matches!(
        matmul(View::new(&a, &la), View::new(&b, &lb)),
        Err(Error::ShapeMismatch { op: "matmul", .. })
    ));
}

#[test]
fn matmul_incompatible_batch_is_shape_error() {
    let a = f32_storage(vec![1.0; 2 * 2 * 2]); // (2,2,2)
    let b = f32_storage(vec![1.0; 3 * 2 * 2]); // (3,2,2)
    let la = Layout::contiguous([2, 2, 2]).unwrap();
    let lb = Layout::contiguous([3, 2, 2]).unwrap();
    assert!(matches!(
        matmul(View::new(&a, &la), View::new(&b, &lb)),
        Err(Error::ShapeMismatch { op: "matmul", .. })
    ));
}

#[test]
fn matmul_rank_too_low_is_invalid_arg() {
    let a = f32_storage(vec![1.0, 2.0, 3.0]);
    let b = f32_storage(vec![1.0, 2.0, 3.0]);
    let l = Layout::contiguous([3]).unwrap();
    assert!(matches!(
        matmul(View::new(&a, &l), View::new(&b, &l)),
        Err(Error::InvalidArg { op: "matmul", .. })
    ));
}

#[test]
fn matmul_dtype_mismatch_is_loud() {
    let a = f32_storage(vec![1.0; 4]);
    let b = Storage::Cpu(CpuStorage::I64(Arc::new(vec![1; 4])));
    let l = Layout::contiguous([2, 2]).unwrap();
    assert!(matches!(
        matmul(View::new(&a, &l), View::new(&b, &l)),
        Err(Error::DTypeMismatch { op: "matmul", .. })
    ));
}

#[test]
fn matmul_bool_is_unsupported() {
    let a = Storage::Cpu(CpuStorage::Bool(Arc::new(vec![true; 4])));
    let l = Layout::contiguous([2, 2]).unwrap();
    assert!(matches!(
        matmul(View::new(&a, &l), View::new(&a, &l)),
        Err(Error::Unsupported {
            op: "matmul",
            dtype: DType::Bool,
            ..
        })
    ));
}
