use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::dtype::DType;
use crate::nn::{Dropout, Forward, Linear, Mode, Param, Visitor, VisitorMut};
use crate::optim::AdamW;

const CPU: Device = Device::Cpu;

#[derive(crate::Module)]
struct Net {
    first: Linear,
    dropout: Dropout,
    head: Linear,
    #[module(rng)]
    noise: Rng,
}

fn net(seed: u64, p: f64) -> Net {
    let mut rng = Rng::seed(seed);
    Net {
        first: Linear::new(3, 4, &CPU, &mut rng).unwrap(),
        dropout: Dropout::new(p, &mut rng).unwrap(),
        head: Linear::new(4, 2, &CPU, &mut rng).unwrap(),
        noise: rng.split(),
    }
}

fn step(model: &mut Net, optimizer: &mut Adam) -> f64 {
    let x = Tensor::rand([5, 3], DType::F32, &CPU, &mut model.noise).unwrap();
    let hidden = model.first.forward(&x, Mode::TRAIN).unwrap();
    let hidden = model.dropout.forward(&hidden, Mode::TRAIN).unwrap();
    let y = model.head.forward(&hidden, Mode::TRAIN).unwrap();
    let loss = y.mul(&y).unwrap().sum_all().unwrap();
    let value = loss.item().unwrap();
    optimizer
        .step(model, loss.into_backward().unwrap())
        .unwrap();
    value
}

fn trained(seed: u64) -> (Net, Adam) {
    let (mut model, mut optimizer) = (net(seed, 0.5), AdamW::new(0.1, 0.01));
    step(&mut model, &mut optimizer);
    (model, optimizer)
}

/// Everything a restore may change.
fn snapshot(model: &dyn Module, optimizer: &dyn OptimizerState) -> Envelope {
    TrainState::new(model, optimizer).unwrap().envelope
}

/// `envelope` as a file.
fn file(envelope: &Envelope) -> Result<TrainState> {
    static FILES: AtomicUsize = AtomicUsize::new(0);
    let number = FILES.fetch_add(1, Ordering::Relaxed);
    let name = format!("rstorch-train-state-{}-{number}", std::process::id());
    let path = std::env::temp_dir().join(name);
    envelope.save(&path, &Limits::defaults())?;
    let loaded = TrainState::load(&path, &Limits::defaults());
    std::fs::remove_file(&path)?;
    loaded
}

/// `state` as a file with some lines of its `section` replaced.
fn edited(state: &TrainState, section: &str, edit: impl Fn(&str) -> String) -> Result<TrainState> {
    let mut envelope = state.envelope.clone();
    let text = edit(envelope.section(section).unwrap());
    envelope.set_section(section, text)?;
    file(&envelope)
}

#[test]
fn a_restored_run_continues_and_keeps_the_extras() {
    let (mut model, mut optimizer) = trained(0);
    model.freeze(&mut |path| path == "first.bias");
    let carried = Tensor::arange(0.0, 4.0, 1.0, DType::F32, &CPU).unwrap();
    let state = TrainState::new(&model, &optimizer)
        .and_then(|s| s.with_rng("data", &Rng::seed(3)))
        .and_then(|s| s.with_tensor("lstm.h", &carried))
        .and_then(|s| s.with_counter("epoch", 1))
        .and_then(|s| s.with_counter("epoch", u64::MAX))
        .unwrap();
    let path = std::env::temp_dir().join(format!("rstorch-train-state-{}", std::process::id()));
    state.save(&path, &Limits::defaults()).unwrap();
    let loaded = TrainState::load(&path, &Limits::defaults());
    // The model alone comes out of the same file.
    let mut only_model = net(5, 0.5);
    crate::persist::load_checkpoint(&mut only_model, &path, &LoadOptions::strict()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let loaded = loaded.unwrap();
    assert_eq!(loaded.envelope, state.envelope);

    // Frozen flags are replaced, not merged.
    let (mut resumed, mut resumed_optimizer) = (net(9, 0.5), AdamW::new(9.0, 9.0));
    resumed.freeze(&mut |path| path == "head.bias");
    loaded
        .restore(&mut resumed, &mut resumed_optimizer)
        .unwrap();
    assert!(resumed.first.bias().unwrap().is_frozen());
    assert!(!resumed.head.bias().unwrap().is_frozen());
    for _ in 0..3 {
        assert_eq!(
            step(&mut resumed, &mut resumed_optimizer),
            step(&mut model, &mut optimizer)
        );
    }
    assert_eq!(
        snapshot(&resumed, &resumed_optimizer),
        snapshot(&model, &optimizer)
    );

    assert_eq!(loaded.rng("data").unwrap().state(), Rng::seed(3).state());
    assert_eq!(loaded.counter("epoch").unwrap(), u64::MAX);
    let tensor = loaded.tensor("lstm.h", &CPU).unwrap();
    assert_eq!(tensor.to_vec::<f32>().unwrap(), [0.0, 1.0, 2.0, 3.0]);
    for error in [
        loaded.rng("epoch").unwrap_err(),
        loaded.counter("data").unwrap_err(),
        loaded.tensor("lstm", &CPU).unwrap_err(),
    ] {
        assert!(matches!(error, Error::Persistence { .. }), "{error}");
    }
}

#[test]
fn a_rejected_restore_changes_nothing() {
    #[derive(crate::Module)]
    struct Wider {
        net: Net,
    }
    let (model, optimizer) = trained(0);
    let good = TrainState::new(&model, &optimizer).unwrap();
    let mut other_shape = good.clone();
    let bias = HostTensor::from_bytes(DType::F32, vec![1], vec![0; 4]).unwrap();
    other_shape.envelope.insert_tensor("head.bias", bias);
    let mut extra_tensor = good.clone();
    let extra = extra_tensor.envelope.tensor("head.bias").unwrap().clone();
    extra_tensor.envelope.insert_tensor("tail.bias", extra);
    let mut bad_moment = good.clone();
    let moment = HostTensor::from_bytes(DType::F32, vec![1], vec![0; 4]).unwrap();
    bad_moment
        .envelope
        .insert_tensor("optim.head.bias.m", moment);
    let broken = [
        ("shape mismatch", other_shape),
        ("tail.bias", extra_tensor),
        ("head.bias.m", bad_moment),
        (
            "missing the state of random stream `noise`",
            edited(&good, SECTION, |text| {
                text.replace("model_rng.noise=", "rng.noise=")
            })
            .unwrap(),
        ),
        (
            "unexpected random stream `other`",
            edited(&good, SECTION, |text| format!("{text}model_rng.other=1\n")).unwrap(),
        ),
        (
            "frozen parameter `gone`",
            edited(&good, SECTION, |text| format!("{text}frozen.gone=1\n")).unwrap(),
        ),
    ];
    let (mut target, mut target_optimizer) = trained(1);
    target.freeze(&mut |path| path == "head.bias");
    let before = snapshot(&target, &target_optimizer);
    for (expected, state) in &broken {
        let error = state
            .restore(&mut target, &mut target_optimizer)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{expected}: {error}");
        assert_eq!(snapshot(&target, &target_optimizer), before, "{expected}");
    }
    // An optimizer of another kind is only found out by its own loader.
    let mut sgd = Sgd::new(0.1);
    let error = good.restore(&mut target, &mut sgd).unwrap_err();
    assert!(error.to_string().contains("`adam`"), "{error}");
    assert_eq!(snapshot(&target, &target_optimizer), before);

    let mut wider = Wider { net: net(0, 0.5) };
    assert!(good.restore(&mut wider, &mut target_optimizer).is_err());
    good.restore(&mut target, &mut target_optimizer).unwrap();
    assert_eq!(snapshot(&target, &target_optimizer), good.envelope);
}

#[test]
fn a_saved_state_always_says_which_parameters_were_frozen() {
    let plain = || Linear::new(2, 2, &CPU, &mut Rng::seed(0)).unwrap();
    let (mut model, mut optimizer) = (plain(), Sgd::new(0.1));
    let state = TrainState::new(&model, &optimizer).unwrap();
    // Built with a frozen prefix that the saved run had thawed.
    model.freeze(&mut |path| path == "bias");
    state.restore(&mut model, &mut optimizer).unwrap();
    assert_eq!(model.num_trainable_params(), model.num_params());

    // The older functions write the same tensors, but not that. Nothing done to
    // the loaded state turns "unknown" into "none".
    let mut envelope = Envelope::new();
    save_model_state(&model, &mut envelope).unwrap();
    optimizer.save_state(&model, &mut envelope).unwrap();
    assert_eq!(state.envelope.tensors(), envelope.tensors());
    let older = file(&envelope).unwrap();
    let extended = older.clone().with_counter("epoch", 3).unwrap();
    for older in [&older, &extended, &file(&extended.envelope).unwrap()] {
        model.unfreeze(&mut |_| true);
        older.restore(&mut model, &mut optimizer).unwrap();
        model.freeze(&mut |path| path == "bias");
        let error = older.restore(&mut model, &mut optimizer).unwrap_err();
        assert!(error.to_string().contains("`bias` is frozen"), "{error}");
        assert!(model.bias().unwrap().is_frozen());
    }
}

#[test]
fn malformed_sections_and_names_are_rejected() {
    let (model, optimizer) = trained(0);
    let state = TrainState::new(&model, &optimizer).unwrap();
    for (expected, text) in [
        ("version None", "counter.epoch=1\n"),
        ("version Some(2)", "version=2\n"),
        ("unknown", "version=1\ncounters.epoch=1\n"),
        ("duplicate", "version=1\ncounter.a=1\ncounter.a=1\n"),
        ("malformed", "version=1\ncounter.a\n"),
        ("malformed", "version=1\ncounter.a=-1\n"),
        ("unknown", "version=1\ncounter.=1\n"),
        ("unknown", "version=1\nrng.=1\n"),
        ("unknown", "version=1\nfrozen.=1\n"),
        ("unknown", "version=1\nfrozen.head.bias=0\n"),
        ("unknown", "version=1\nfrozen_unknown=0\n"),
        (
            "unknown",
            "version=1\nfrozen_unknown=1\nfrozen.head.bias=1\n",
        ),
    ] {
        let error = edited(&state, SECTION, |_| text.to_owned()).unwrap_err();
        assert!(error.to_string().contains(expected), "{text}: {error}");
    }
    for name in ["", "a=b", "a\nb"] {
        assert!(state.clone().with_counter(name, 0).is_err());
        assert!(state.clone().with_rng(name, &Rng::seed(0)).is_err());
        assert!(
            state
                .clone()
                .with_tensor(name, model.head.weight().value())
                .is_err()
        );
    }
}

/// A hand-written module with one parameter of any path.
struct Odd(&'static str, Param);

impl Module for Odd {
    fn visit(&self, v: &mut Visitor) {
        v.param(self.0, &self.1);
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        v.param(self.0, &mut self.1);
    }
}

fn full(value: f64) -> Tensor {
    Tensor::full([1], value, DType::F32, &CPU).unwrap()
}

fn odd(path: &'static str, value: f64) -> Odd {
    Odd(path, Param::new(full(value)))
}

#[test]
fn an_at_sign_is_reserved_in_these_files_and_nowhere_else() {
    let strict = LoadOptions::strict();
    let host = HostTensor::from_tensor(&full(8.0)).unwrap();
    for path in ["@app.w", "@ema"] {
        let error = TrainState::new(&odd(path, 1.0), &Sgd::new(0.1)).unwrap_err();
        assert!(error.to_string().contains(path), "{error}");
        // The model-only functions accept such a model, as they always have.
        let mut envelope = Envelope::new();
        save_model_state(&odd(path, 1.0), &mut envelope).unwrap();
        let mut target = odd(path, 0.0);
        crate::persist::load_model_state(&mut target, &envelope, &strict).unwrap();
        assert_eq!(target.1.value().item().unwrap(), 1.0);
        // As a training file it has an owner for the tensor that nobody named.
        assert!(file(&envelope).is_err());
    }

    let state = TrainState::new(&odd("w", 1.0), &Sgd::new(0.1)).unwrap();
    let state = state.with_tensor("extra", &full(8.0)).unwrap();
    let load = |target: &mut Odd, envelope: &Envelope| {
        crate::persist::load_model_state(target, envelope, &strict)
    };
    load(&mut odd("w", 0.0), &state.envelope).unwrap();
    // An application tensor never becomes a parameter,
    assert!(load(&mut odd("@app.extra", 0.0), &state.envelope).is_err());
    let mut target = odd("@app.extra", 0.0);
    assert!(state.restore(&mut target, &mut Sgd::new(0.1)).is_err());
    // and in another envelope it is as unexpected as any other tensor.
    let mut plain = Envelope::new();
    save_model_state(&odd("w", 1.0), &mut plain).unwrap();
    plain.insert_tensor("@app.extra", host.clone());
    assert!(load(&mut odd("w", 0.0), &plain).is_err());

    for path in ["@app.", "@optim.", "@other.x", "@app.a=b"] {
        let mut envelope = state.envelope.clone();
        envelope.insert_tensor(path, host.clone());
        let error = file(&envelope).unwrap_err();
        assert!(error.to_string().contains(path), "{error}");
    }
}

#[test]
fn an_optimizer_of_another_model_is_refused() {
    let (model, optimizer) = trained(0);
    let error = TrainState::new(&net(0, 0.5), &optimizer).unwrap_err();
    assert!(
        error.to_string().contains("trained another model"),
        "{error}"
    );
    TrainState::new(&model, &optimizer).unwrap();

    // The remedy the message gives for a parameter that was replaced.
    let (mut model, mut optimizer) = (model, optimizer);
    model.head = net(1, 0.5).head;
    assert!(TrainState::new(&model, &optimizer).is_err());
    let mut envelope = Envelope::new();
    optimizer.save_state(&model, &mut envelope).unwrap();
    optimizer.load_state(&model, &envelope).unwrap();
    TrainState::new(&model, &optimizer).unwrap();
    assert_eq!(optimizer.steps(), 1);
}

/// Mixed precision with the F32 half frozen, where an epsilon that only F64 can
/// represent is fine.
#[test]
fn an_optimizer_is_checked_against_the_saved_frozen_set() {
    let build = || {
        let wide = full(1.0).to_dtype(DType::F64).unwrap();
        let model = Pair {
            a: Param::new(wide),
            b: Param::new(full(3.0)),
        };
        (model, Adam::new(0.1).eps(1e-50))
    };
    let (mut model, mut optimizer) = build();
    model.b.freeze();
    let loss = model.a.get(Mode::TRAIN);
    optimizer
        .step(&mut model, loss.backward().unwrap())
        .unwrap();
    let state = TrainState::new(&model, &optimizer).unwrap();
    let (mut resumed, mut resumed_optimizer) = build();
    state.restore(&mut resumed, &mut resumed_optimizer).unwrap();
    assert_eq!(snapshot(&resumed, &resumed_optimizer), state.envelope);

    // The reverse: freezing the target does not hide a bad learning rate.
    let (mut model, mut optimizer) = trained(0);
    let state = TrainState::new(&model, &optimizer).unwrap();
    let bad = edited(&state, "optimizer", |text| {
        text.replace("hyper.lr=0.1\n", "hyper.lr=-1\n")
    })
    .unwrap();
    assert_ne!(bad, state);
    model.freeze(&mut |_| true);
    let before = snapshot(&model, &optimizer);
    assert!(bad.restore(&mut model, &mut optimizer).is_err());
    assert_eq!(snapshot(&model, &optimizer), before);
}

#[derive(crate::Module)]
struct Pair {
    a: Param,
    b: Param,
}

/// Names its parameters by the value of a buffer, which it visits first or last.
struct Switch {
    active: Tensor,
    left: Param,
    right: Param,
    active_first: bool,
}

fn switch(active: f64, active_first: bool) -> Switch {
    Switch {
        active: full(active),
        left: Param::new(full(active + 1.0)),
        right: Param::new(full(active + 2.0)),
        active_first,
    }
}

impl Module for Switch {
    fn visit(&self, v: &mut Visitor) {
        let is_left = self.active.item().unwrap() == 0.0;
        if self.active_first {
            v.buffer("active", &self.active);
        }
        v.param(if is_left { "current" } else { "other" }, &self.left);
        v.param(if is_left { "other" } else { "current" }, &self.right);
        if !self.active_first {
            v.buffer("active", &self.active);
        }
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        if self.active_first {
            v.buffer("active", &mut self.active);
        }
        let is_left = self.active.item().unwrap() == 0.0;
        v.param(if is_left { "current" } else { "other" }, &mut self.left);
        v.param(if is_left { "other" } else { "current" }, &mut self.right);
        if !self.active_first {
            v.buffer("active", &mut self.active);
        }
    }
}

#[test]
fn values_that_rename_leaves_are_refused_with_everything_put_back() {
    for active_first in [true, false] {
        let saved = TrainState::new(&switch(1.0, active_first), &Adam::new(0.2)).unwrap();
        let mut model = switch(0.0, active_first);
        model.right.freeze();
        let mut optimizer = Adam::new(0.8);
        let before = snapshot(&model, &optimizer);
        assert!(saved.restore(&mut model, &mut optimizer).is_err());
        assert_eq!(snapshot(&model, &optimizer), before);
        assert_eq!(model.left.value().item().unwrap(), 1.0);

        // Built the way it was saved, it restores.
        let mut model = switch(1.0, active_first);
        saved.restore(&mut model, &mut optimizer).unwrap();
        assert_eq!(snapshot(&model, &optimizer), saved.envelope);
    }
}

/// An optimizer from outside the crate: one tensor and no `optimizer` section.
struct Custom {
    key: &'static str,
    average: Tensor,
}

impl OptimizerState for Custom {
    fn save_run_state(&self, _: &dyn Module, envelope: &mut Envelope) -> Result<()> {
        envelope.insert_tensor(self.key, HostTensor::from_tensor(&self.average)?);
        Ok(())
    }

    fn load_run_state(&mut self, _: &dyn Module, envelope: &Envelope) -> Result<()> {
        let saved = envelope.tensor(self.key);
        self.average = saved
            .ok_or_else(|| Error::persistence("no average"))?
            .to_tensor(&CPU)?;
        Ok(())
    }
}

#[test]
fn a_custom_optimizer_is_restored_and_kept_to_its_namespace() {
    let custom = |key, value| Custom {
        key,
        average: full(value),
    };
    let mut model = net(0, 0.5);
    for key in ["optim.average", "@optim.average"] {
        let state = TrainState::new(&model, &custom(key, 3.0)).unwrap();
        let mut resumed = custom(key, 0.0);
        let state = file(&state.envelope).unwrap();
        state.restore(&mut model, &mut resumed).unwrap();
        assert_eq!(resumed.average.to_vec::<f32>().unwrap(), [3.0]);
    }
    for key in ["average", "@app.average", "optim", "optim.", "@optim."] {
        let error = TrainState::new(&model, &custom(key, 3.0)).unwrap_err();
        assert!(error.to_string().contains(&format!("`{key}`")), "{error}");
    }

    struct Greedy;
    impl OptimizerState for Greedy {
        fn save_run_state(&self, _: &dyn Module, envelope: &mut Envelope) -> Result<()> {
            envelope.set_section(SECTION, "mine")
        }

        fn load_run_state(&mut self, _: &dyn Module, _: &Envelope) -> Result<()> {
            Ok(())
        }
    }
    assert!(TrainState::new(&model, &Greedy).is_err());
}

/// A built-in optimizer refuses a file with someone else's `optim.*` tensor, so
/// that damage to its own cannot look like one.
#[test]
fn built_in_optimizers_stay_strict_about_their_namespace() {
    let (mut model, mut optimizer) = trained(0);
    let state = TrainState::new(&model, &optimizer).unwrap();
    let host = HostTensor::from_tensor(&full(9.0)).unwrap();
    for (path, accepted) in [("optim.@slow.a", false), ("@optim.slow.a", true)] {
        let mut envelope = state.envelope.clone();
        envelope.insert_tensor(path, host.clone());
        let state = file(&envelope).unwrap();
        let restored = state.restore(&mut model, &mut optimizer);
        assert_eq!(restored.is_ok(), accepted, "{path}: {restored:?}");
    }
}

/// Its mutable walk can forget the second parameter.
struct Forgetful {
    a: Param,
    b: Param,
    forgets: bool,
}

impl Module for Forgetful {
    fn visit(&self, v: &mut Visitor) {
        v.param("a", &self.a);
        v.param("b", &self.b);
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        v.param("a", &mut self.a);
        if !self.forgets {
            v.param("b", &mut self.b);
        }
    }
}

#[test]
fn a_module_whose_walks_disagree_is_refused_before_the_optimizer_changes() {
    let param = |value| Param::new(Tensor::full([1], value, DType::F32, &CPU).unwrap());
    let custom = |value| Custom {
        key: "optim.average",
        average: Tensor::full([1], value, DType::F32, &CPU).unwrap(),
    };
    let mut model = Forgetful {
        a: param(1.0),
        b: param(1.0),
        forgets: false,
    };
    let state = TrainState::new(&model, &custom(3.0)).unwrap();
    (model.a, model.b, model.forgets) = (param(2.0), param(2.0), true);
    let mut optimizer = custom(0.0);
    assert!(state.restore(&mut model, &mut optimizer).is_err());
    assert_eq!(optimizer.average.item().unwrap(), 0.0);
    assert_eq!(model.a.value().item().unwrap(), 2.0);

    model.forgets = false;
    state.restore(&mut model, &mut optimizer).unwrap();
    assert_eq!(optimizer.average.item().unwrap(), 3.0);
    assert_eq!(model.a.value().item().unwrap(), 1.0);
}

/// Visits one of its two parameters, whichever a buffer says.
struct Either {
    params: [Param; 2],
    active: Tensor,
}

impl Module for Either {
    fn visit(&self, v: &mut Visitor) {
        let active = self.active.item().unwrap() as usize;
        v.param("current", &self.params[active]);
        v.buffer("active", &self.active);
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        let active = self.active.item().unwrap() as usize;
        v.param("current", &mut self.params[active]);
        v.buffer("active", &mut self.active);
    }
}

#[test]
fn a_leaf_that_the_saved_values_hide_is_put_back_too() {
    let either = |active| Either {
        params: [1.0, 2.0].map(|value| Param::new(full(value))),
        active: full(active),
    };
    let saved = TrainState::new(&either(1.0), &Sgd::new(0.1)).unwrap();
    let mut model = either(0.0);
    assert!(saved.restore(&mut model, &mut Sgd::new(0.1)).is_err());
    let values = model.params.each_ref().map(|p| p.value().item().unwrap());
    assert_eq!((values, model.active.item().unwrap()), ([1.0, 2.0], 0.0));
}

/// Names two parameters and two streams by whether its first and last parameters
/// agree about being frozen. They do before and after a restore, but not in the
/// middle of one.
struct Swapping {
    first: Param,
    pair: [Param; 2],
    last: Param,
    rngs: [Rng; 2],
}

fn swapping(frozen: bool, seed: u64) -> Swapping {
    let param = |value: f64, frozen| {
        let mut param = Param::new(full(value));
        set_frozen(&mut param, frozen);
        param
    };
    let seeded = seed as f64;
    Swapping {
        first: param(seeded, frozen),
        pair: [param(seeded + 1.0, frozen), param(seeded + 2.0, false)],
        last: param(seeded + 3.0, frozen),
        rngs: [Rng::from_state(seed), Rng::from_state(seed + 1)],
    }
}

fn set_frozen(param: &mut Param, frozen: bool) {
    if frozen {
        param.freeze();
    } else {
        param.unfreeze();
    }
}

impl Swapping {
    fn names(&self) -> [&'static str; 2] {
        if self.first.is_frozen() == self.last.is_frozen() {
            ["a", "b"]
        } else {
            ["b", "a"]
        }
    }
}

impl Module for Swapping {
    fn visit(&self, v: &mut Visitor) {
        v.param("first", &self.first);
        for (i, name) in self.names().into_iter().enumerate() {
            v.param(name, &self.pair[i]);
            v.rng(name, &self.rngs[i]);
        }
        v.param("last", &self.last);
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        v.param("first", &mut self.first);
        for (i, name) in self.names().into_iter().enumerate() {
            v.param(name, &mut self.pair[i]);
            v.rng(name, &mut self.rngs[i]);
        }
        v.param("last", &mut self.last);
    }
}

/// Its streams are named by a buffer and a frozen flag together, which change
/// in different places of a restore.
struct Routed {
    w: Param,
    flag: Tensor,
    rngs: [Rng; 2],
}

fn routed(on: bool, seed: u64) -> Routed {
    let mut w = Param::new(full(seed as f64));
    set_frozen(&mut w, on);
    Routed {
        w,
        flag: full(f64::from(u8::from(on))),
        rngs: [Rng::from_state(seed), Rng::from_state(seed + 1)],
    }
}

impl Routed {
    fn names(&self) -> [&'static str; 2] {
        if (self.flag.item().unwrap() != 0.0) == self.w.is_frozen() {
            ["a", "b"]
        } else {
            ["b", "a"]
        }
    }
}

impl Module for Routed {
    fn visit(&self, v: &mut Visitor) {
        let names = self.names();
        v.param("w", &self.w);
        v.buffer("flag", &self.flag);
        v.rng(names[0], &self.rngs[0]);
        v.rng(names[1], &self.rngs[1]);
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        let names = self.names();
        v.param("w", &mut self.w);
        v.buffer("flag", &mut self.flag);
        v.rng(names[0], &mut self.rngs[0]);
        v.rng(names[1], &mut self.rngs[1]);
    }
}

/// What goes where is decided before the first write, so names that mean
/// something else for a moment do not matter.
#[test]
fn paths_that_change_only_during_a_restore_do_not_misplace_anything() {
    fn check(saved: &dyn Module, model: &mut dyn Module) {
        let state = TrainState::new(saved, &Sgd::new(0.1)).unwrap();
        // Refused by the optimizer, after everything was written.
        let before = snapshot(model, &Sgd::new(0.1));
        assert!(state.restore(model, &mut Adam::new(0.1)).is_err());
        assert_eq!(snapshot(model, &Sgd::new(0.1)), before);

        state.restore(model, &mut Sgd::new(0.1)).unwrap();
        assert_eq!(snapshot(model, &Sgd::new(0.1)), state.envelope);
    }
    for on in [true, false] {
        check(&swapping(on, 10), &mut swapping(!on, 20));
        check(&routed(on, 10), &mut routed(!on, 20));
    }
}

/// A computation may read a parameter before and after a refused restore. Two
/// leaves for one parameter would add up its gradient in another order.
#[test]
fn a_refused_restore_leaves_the_very_same_tensors() {
    let (mut model, mut optimizer) = trained(0);
    let state = TrainState::new(&trained(1).0, &Sgd::new(0.1)).unwrap();
    let leaf = |model: &Net| {
        let read = model.head.weight().get(Mode::TRAIN);
        Arc::clone(read.node().unwrap())
    };
    let before = leaf(&model);
    assert!(state.restore(&mut model, &mut optimizer).is_err());
    assert!(Arc::ptr_eq(&before, &leaf(&model)));
}

#[test]
fn an_optimizer_that_the_model_outgrew_is_refused_when_saving() {
    let (mut model, mut optimizer) = trained(0);
    model.to_dtype(DType::F64).unwrap();
    let error = TrainState::new(&model, &optimizer).unwrap_err();
    assert!(error.to_string().contains("converted"), "{error}");
    // Restoring the optimizer alone would have failed as well.
    let mut envelope = Envelope::new();
    optimizer.save_state(&model, &mut envelope).unwrap();
    assert!(optimizer.load_state(&model, &envelope).is_err());
}

/// Every function that puts a model's tensors into an envelope or takes them
/// out, for every kind of envelope and of path.
#[test]
fn who_may_use_which_tensor_names() {
    type Access = fn(&mut Odd, &mut Envelope) -> Result<()>;
    let access: [(&str, Access); 3] = [
        ("save_model_state", |m, e| save_model_state(m, e)),
        ("load_model_state", |m, e| {
            e.insert_tensor(m.0, HostTensor::from_tensor(&full(5.0))?);
            crate::persist::load_model_state(m, e, &LoadOptions::strict())
        }),
        ("TrainState", |m, e| {
            TrainState::new(m, &Sgd::new(0.1))?;
            e.insert_tensor(m.0, HostTensor::from_tensor(&full(5.0))?);
            file(e)?.restore(m, &mut Sgd::new(0.1))
        }),
    ];
    let train_state = TrainState::new(&odd("w", 1.0), &Sgd::new(0.1)).unwrap();
    let mut training = Envelope::new();
    training
        .set_section(SECTION, train_state.envelope.section(SECTION).unwrap())
        .unwrap();
    let mut opaque = Envelope::new();
    opaque
        .set_section(SECTION, "notes on the training")
        .unwrap();
    let mut plain = Envelope::new();
    for envelope in [&mut training, &mut opaque, &mut plain] {
        Sgd::new(0.1).save_state(&odd("w", 1.0), envelope).unwrap();
    }

    let envelopes = [("training", training), ("opaque", opaque), ("plain", plain)];
    for (function, access) in access {
        for (kind, envelope) in &envelopes {
            for path in ["w", "@app.w", "@optim.w", "@w", "optim.w"] {
                let expected = match path {
                    "w" => function != "TrainState" || *kind != "opaque",
                    "optim.w" => false,
                    _ => function != "TrainState" && *kind != "training",
                };
                let mut model = odd(path, 1.0);
                let result = access(&mut model, &mut envelope.clone());
                let case = format!("{function}, {kind} envelope, `{path}`: {result:?}");
                assert_eq!(result.is_ok(), expected, "{case}");
            }
        }
        // Nor do an application's tensors get in the way of a model's.
        let mut envelope = envelopes[0].1.clone();
        envelope.insert_tensor("@app.x", HostTensor::from_tensor(&full(1.0)).unwrap());
        access(&mut odd("w", 1.0), &mut envelope).unwrap();
    }
}

/// Visits its parameters in an order that depends on which are frozen. For a
/// module nobody is writing to, every order is complete.
struct Ordered {
    a: Param,
    b: Param,
    c: Param,
}

macro_rules! visit_ordered {
    ($module:ident, $visitor:ident $(, $mut:tt)?) => {{
        if !$module.a.is_frozen() {
            $visitor.param("c", &$($mut)? $module.c);
            $visitor.param("b", &$($mut)? $module.b);
            $visitor.param("a", &$($mut)? $module.a);
            return;
        }
        if !$module.b.is_frozen() {
            $visitor.param("a", &$($mut)? $module.a);
        }
        if !$module.c.is_frozen() {
            $visitor.param("b", &$($mut)? $module.b);
        }
        if $module.b.is_frozen() && !$module.c.is_frozen() {
            $visitor.param("a", &$($mut)? $module.a);
        }
        $visitor.param("c", &$($mut)? $module.c);
        if $module.c.is_frozen() {
            $visitor.param("b", &$($mut)? $module.b);
        }
        if $module.b.is_frozen() && $module.c.is_frozen() {
            $visitor.param("a", &$($mut)? $module.a);
        }
    }};
}

impl Module for Ordered {
    fn visit(&self, v: &mut Visitor) {
        visit_ordered!(self, v);
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        visit_ordered!(self, v, mut);
    }
}

/// Its walk shows `b` only until `a` changes for the first time.
struct Vanishing {
    a: Param,
    b: Param,
    gone: bool,
}

impl Module for Vanishing {
    fn visit(&self, v: &mut Visitor) {
        v.param("a", &self.a);
        v.param("b", &self.b);
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        let before = self.a.value().item().unwrap();
        if !self.gone {
            v.param("b", &mut self.b);
        }
        v.param("a", &mut self.a);
        self.gone |= self.a.value().item().unwrap() != before;
    }
}

#[test]
fn a_refused_restore_reaches_every_field_or_says_which_it_did_not() {
    let param = |value| Param::new(full(value));
    let ordered = |value| Ordered {
        a: param(value),
        b: param(value),
        c: param(value),
    };
    let mut saved = ordered(9.0);
    saved.freeze(&mut |_| true);
    let saved = TrainState::new(&saved, &Sgd::new(0.1)).unwrap();
    let (mut model, mut optimizer) = (ordered(1.0), Adam::new(0.7));
    let before = snapshot(&model, &optimizer);
    let error = saved.restore(&mut model, &mut optimizer).unwrap_err();
    assert!(error.to_string().contains("saved by `sgd`"), "{error}");
    assert_eq!(snapshot(&model, &optimizer), before);
    saved.restore(&mut model, &mut Sgd::new(0.1)).unwrap();
    assert_eq!(snapshot(&model, &Sgd::new(0.1)), saved.envelope);

    let vanishing = |value| Vanishing {
        a: param(value),
        b: param(value),
        gone: false,
    };
    let saved = TrainState::new(&vanishing(9.0), &Sgd::new(0.1)).unwrap();
    let mut model = vanishing(1.0);
    let error = saved.restore(&mut model, &mut optimizer).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("`b` still hold what was loaded"), "{text}");
    assert!(text.contains("saved by `sgd`"), "{text}");
    assert!(std::error::Error::source(&error).is_some());
    assert_eq!(model.a.value().item().unwrap(), 1.0);
    assert_eq!(model.b.value().item().unwrap(), 9.0);
}

/// Neither saving nor a restore that is refused for a damaged tensor asks the
/// closures of an `Adam`, which may count how often they are asked.
#[test]
fn closures_of_groups_are_only_asked_where_they_decide() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut optimizer = Adam::new(0.1).group(
        move |_| {
            counter.fetch_add(1, Ordering::Relaxed);
            false
        },
        |group| group,
    );
    let mut model = net(0, 0.5);
    step(&mut model, &mut optimizer);
    let asked = calls.load(Ordering::Relaxed);
    optimizer.save_state(&model, &mut Envelope::new()).unwrap();
    let mut damaged = TrainState::new(&model, &optimizer).unwrap();
    let moment = HostTensor::from_tensor(&full(0.0)).unwrap();
    damaged.envelope.insert_tensor("optim.head.bias.v", moment);
    assert!(damaged.restore(&mut model, &mut optimizer).is_err());
    assert_eq!(calls.load(Ordering::Relaxed), asked);

    // Plain SGD keeps no velocity, and nothing has changed about that.
    let counter = Arc::clone(&calls);
    let mut sgd = Sgd::new(0.1).group(
        move |_| {
            counter.fetch_add(1, Ordering::Relaxed);
            false
        },
        |group| group,
    );
    let grads = model.head.bias().unwrap().get(Mode::TRAIN);
    model.freeze(&mut |path| path != "head.bias");
    let grads = grads.sum_all().unwrap().backward().unwrap();
    sgd.step(&mut model, grads).unwrap();
    let asked = calls.load(Ordering::Relaxed);
    TrainState::new(&model, &sgd).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), asked);
    // Now each save has to find out who starts one.
    TrainState::new(&model, &sgd.momentum(0.9)).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), asked + 1);
}

#[test]
fn clocks_and_scalars_that_no_run_can_have_are_refused() {
    let (mut model, mut adam) = trained(0);
    let state = TrainState::new(&model, &adam).unwrap();
    for (from, to) in [
        ("clock.head.bias=1", "clock.head.bias=0"),
        ("clock.head.bias=1", "clock.head.bias=2"),
        ("steps=1", "steps=0"),
    ] {
        let bad = edited(&state, "optimizer", |text| text.replace(from, to)).unwrap();
        assert!(bad.restore(&mut model, &mut adam).is_err(), "{to}");
        // The optimizer alone still loads, as it did.
        adam.load_state(&model, &bad.envelope).unwrap();
        state.restore(&mut model, &mut adam).unwrap();
    }

    let mut sgd = Sgd::new(0.1);
    let x = model.head.bias().unwrap().get(Mode::TRAIN);
    model.freeze(&mut |path| path != "head.bias");
    let grads = x.sum_all().unwrap().backward().unwrap();
    sgd.step(&mut model, grads).unwrap();
    let sgd = sgd.momentum(0.9);
    let state = TrainState::new(&model, &sgd).unwrap();
    for (from, to) in [("steps=1", "steps=0"), ("bias=1", "bias=5")] {
        let bad = edited(&state, "optimizer", |text| text.replace(from, to)).unwrap();
        assert!(bad.restore(&mut model, &mut Sgd::new(0.1)).is_err(), "{to}");
    }

    model.freeze(&mut |_| true);
    let states: [(TrainState, Box<dyn OptimizerState>); 2] = [
        (
            TrainState::new(&model, &Sgd::new(0.1)).unwrap(),
            Box::new(Sgd::new(0.1)),
        ),
        (
            TrainState::new(&model, &Adam::new(0.1)).unwrap(),
            Box::new(Adam::new(0.1)),
        ),
    ];
    for (state, mut optimizer) in states {
        for lr in ["-1", "inf", "NaN"] {
            let line = format!("hyper.lr={lr}\n");
            let bad = edited(&state, "optimizer", |text| {
                text.replace("hyper.lr=0.1\n", &line)
            })
            .unwrap();
            assert_ne!(bad, state);
            assert!(bad.restore(&mut model, &mut *optimizer).is_err(), "{lr}");
        }
        state.restore(&mut model, &mut *optimizer).unwrap();
    }
    // Nor is one written.
    assert!(TrainState::new(&model, &Adam::new(-1.0)).is_err());
}

#[test]
fn a_tensor_that_nobody_would_claim_is_refused() {
    let state = TrainState::new(&net(0, 0.5), &Sgd::new(0.1)).unwrap();
    let mut envelope = state.envelope;
    envelope.insert_tensor("optim", HostTensor::from_tensor(&full(1.0)).unwrap());
    let error = file(&envelope).unwrap_err();
    assert!(error.to_string().contains("`optim`"), "{error}");
    // The model alone has always been loaded next to one.
    let mut model = net(1, 0.5);
    crate::persist::load_model_state(&mut model, &envelope, &LoadOptions::strict()).unwrap();
}
