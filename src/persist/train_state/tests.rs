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

/// `state` as a file with some lines of its section replaced.
fn edited(state: &TrainState, edit: impl Fn(&str) -> String) -> Result<TrainState> {
    let mut envelope = state.envelope.clone();
    let text = edit(envelope.section(SECTION).unwrap());
    let entries = parse(&text)?;
    envelope.set_section(SECTION, text)?;
    Ok(TrainState { envelope, entries })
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
            edited(&good, |text| text.replace("model_rng.noise=", "rng.noise=")).unwrap(),
        ),
        (
            "unexpected random stream `other`",
            edited(&good, |text| format!("{text}model_rng.other=1\n")).unwrap(),
        ),
        (
            "frozen parameter `gone`",
            edited(&good, |text| format!("{text}frozen.gone=1\n")).unwrap(),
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

    // The older functions write the same tensors, but not that.
    let mut envelope = Envelope::new();
    save_model_state(&model, &mut envelope).unwrap();
    optimizer.save_state(&model, &mut envelope).unwrap();
    assert_eq!(state.envelope.tensors(), envelope.tensors());
    let older = TrainState {
        envelope,
        entries: BTreeMap::new(),
    };
    older.restore(&mut model, &mut optimizer).unwrap();
    model.freeze(&mut |path| path == "bias");
    let error = older.restore(&mut model, &mut optimizer).unwrap_err();
    assert!(error.to_string().contains("`bias` is frozen"), "{error}");
    assert!(model.bias().unwrap().is_frozen());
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
    ] {
        let error = edited(&state, |_| text.to_owned()).unwrap_err();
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

/// A hand-written module that uses a path of the application tensors.
struct Odd(Param);

impl Module for Odd {
    fn visit(&self, v: &mut Visitor) {
        v.param("@app.w", &self.0);
    }

    fn visit_mut(&mut self, v: &mut VisitorMut) {
        v.param("@app.w", &mut self.0);
    }
}

#[test]
fn a_model_path_among_the_application_tensors_is_refused_here_only() {
    let odd = |value| {
        Odd(Param::new(
            Tensor::full([1], value, DType::F32, &CPU).unwrap(),
        ))
    };
    let error = TrainState::new(&odd(1.0), &Sgd::new(0.1)).unwrap_err();
    assert!(error.to_string().contains("@app.w"), "{error}");
    // The model-only functions accept it, as they always have.
    let mut envelope = Envelope::new();
    save_model_state(&odd(1.0), &mut envelope).unwrap();
    let mut target = odd(0.0);
    crate::persist::load_model_state(&mut target, &envelope, &LoadOptions::strict()).unwrap();
    assert_eq!(target.0.value().to_vec::<f32>().unwrap(), [1.0]);
}

/// An optimizer from outside the crate: one tensor and no `optimizer` section.
struct Custom {
    key: &'static str,
    average: Tensor,
}

impl OptimizerState for Custom {
    fn save_state(&self, _: &dyn Module, envelope: &mut Envelope) -> Result<()> {
        envelope.insert_tensor(self.key, HostTensor::from_tensor(&self.average)?);
        Ok(())
    }

    fn load_state(&mut self, _: &dyn Module, envelope: &Envelope) -> Result<()> {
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
        average: Tensor::full([1], value, DType::F32, &CPU).unwrap(),
    };
    let mut model = net(0, 0.5);
    let state = TrainState::new(&model, &custom("optim.average", 3.0)).unwrap();
    let mut resumed = custom("optim.average", 0.0);
    state.restore(&mut model, &mut resumed).unwrap();
    assert_eq!(resumed.average.to_vec::<f32>().unwrap(), [3.0]);

    let error = TrainState::new(&model, &custom("average", 3.0)).unwrap_err();
    assert!(error.to_string().contains("`average`"), "{error}");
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
