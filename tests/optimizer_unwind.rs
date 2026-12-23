//! An optimizer step that panics because its thread pool cannot start.
//!
//! The global pool of the process never works again afterwards, so this file
//! holds a single test.
#![cfg(feature = "rayon")]

use std::panic::{AssertUnwindSafe, catch_unwind};

use rstorch::prelude::*;

#[derive(Module)]
struct Model {
    w: Param,
}

type Step = Box<dyn FnMut(&mut Model, Grads) -> Result<()> + Send>;

/// Enough elements for the kernel to ask for threads.
const ELEMENTS: usize = 1 << 17;

fn model() -> Model {
    let w = Tensor::full([ELEMENTS], 3.0, DType::F32, &Device::Cpu).unwrap();
    Model { w: Param::new(w) }
}

fn grads(model: &Model) -> Grads {
    let w = model.w.get(Mode::TRAIN);
    w.mul(&w).unwrap().sum_all().unwrap().backward().unwrap()
}

#[test]
fn a_panicking_step_can_be_retried() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build();
    let pool = pool.unwrap();
    let broken = rayon::ThreadPoolBuilder::new()
        .spawn_handler(|_| Err(std::io::Error::other("no threads")))
        .build_global();
    assert!(broken.is_err());

    let optimizers: [fn() -> Step; 2] = [
        || {
            let mut adam = Adam::new(0.01);
            Box::new(move |model, grads| adam.step(model, grads))
        },
        || {
            let mut sgd = Sgd::new(0.01).momentum(0.9);
            Box::new(move |model, grads| sgd.step(model, grads))
        },
    ];
    for optimizer in optimizers {
        let (mut undisturbed, mut disturbed) = (model(), model());
        let (mut step, mut step_disturbed) = (optimizer(), optimizer());
        for _ in 0..3 {
            pool.install(|| {
                let next = grads(&undisturbed);
                step(&mut undisturbed, next).unwrap();
                let next = grads(&disturbed);
                step_disturbed(&mut disturbed, next).unwrap();
            });
            // Outside the pool the step needs the global one.
            let lost = pool.install(|| grads(&disturbed));
            let panicked = catch_unwind(AssertUnwindSafe(|| step_disturbed(&mut disturbed, lost)));
            assert!(panicked.is_err(), "the global pool started after all");
        }
        // Moments, clock and value all came through, or the steps would differ.
        let values = |model: &Model| model.w.value().to_vec::<f32>().unwrap();
        assert_eq!(values(&undisturbed), values(&disturbed));
    }
}
