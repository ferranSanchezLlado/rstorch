//! The reference run itself: the loops learn, and rerunning them is
//! deterministic, which is what lets the accelerator targets compare to it.

use rstorch::prelude::*;

#[path = "common/workloads.rs"]
mod workloads;

const DEVICE: Device = Device::Cpu;

#[test]
fn classifier_matches_cpu() -> Result<()> {
    workloads::classifier_matches_cpu(&DEVICE)
}

#[test]
fn transformer_matches_cpu() -> Result<()> {
    workloads::transformer_matches_cpu(&DEVICE)
}

#[test]
fn bad_indices_are_reported() {
    workloads::bad_indices_are_reported(&DEVICE);
}

#[test]
fn second_order_matches_cpu() -> Result<()> {
    workloads::second_order_matches_cpu(&DEVICE)
}

#[test]
fn transforms_report_bad_indices() -> Result<()> {
    workloads::transforms_report_bad_indices(&DEVICE)
}
