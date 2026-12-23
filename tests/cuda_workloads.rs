#![cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]

use rstorch::prelude::*;

#[path = "common/cuda.rs"]
mod gpu;

#[path = "common/workloads.rs"]
mod workloads;

const DEVICE: Device = Device::Cuda(0);

#[test]
fn classifier_matches_cpu() -> Result<()> {
    if !gpu::available() {
        return Ok(());
    }
    workloads::classifier_matches_cpu(&DEVICE)
}

#[test]
fn transformer_matches_cpu() -> Result<()> {
    if !gpu::available() {
        return Ok(());
    }
    workloads::transformer_matches_cpu(&DEVICE)
}

#[test]
fn bad_indices_are_reported() {
    if !gpu::available() {
        return;
    }
    workloads::bad_indices_are_reported(&DEVICE);
}

#[test]
fn second_order_matches_cpu() -> Result<()> {
    if !gpu::available() {
        return Ok(());
    }
    workloads::second_order_matches_cpu(&DEVICE)
}

#[test]
fn transforms_report_bad_indices() -> Result<()> {
    if !gpu::available() {
        return Ok(());
    }
    workloads::transforms_report_bad_indices(&DEVICE)
}
