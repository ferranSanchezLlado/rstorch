//! `rstorch/testing` must leave the global allocator to the binary: a
//! downstream test suite that already owns one still gets `check_grad`.

use std::alloc::System;

use rstorch::testing::check_grad;
use rstorch::{Device, Tensor};

#[global_allocator]
static ALLOCATOR: System = System;

#[test]
fn check_grad_works_under_a_downstream_allocator() {
    let x = Tensor::from_vec(vec![0.5f64, -1.5], [2], &Device::Cpu).unwrap();
    check_grad(
        |inputs| inputs[0].mul(&inputs[0])?.sum_all(),
        &[x],
        1e-6,
        1e-6,
    )
    .unwrap();
}
