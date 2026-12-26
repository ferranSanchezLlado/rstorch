//! Visiting and freezing parameters by path, through the public API only: what
//! a crate that cannot reach a built-in layer's `Param`s depends on.

use rstorch::nn::{Conv2d, GruCell, LstmCell, RnnCell};
use rstorch::persist::Envelope;
use rstorch::prelude::*;

const CPU: Device = Device::Cpu;

/// Every shape a parameter can sit in: a derived child, `Vec`, `Option`, a
/// `Param` field, a hand-written walk (`Sequential`, `Lstm`), and buffers.
#[derive(Module)]
struct Net {
    embed: Embedding,
    blocks: Vec<Sequential>,
    rnn: Lstm,
    norm: BatchNorm2d,
    extra: Option<Linear>,
    absent: Option<Linear>,
    scale: Param,
}

fn net() -> Result<Net> {
    let mut rng = Rng::seed(0);
    let mut block = || -> Result<Sequential> {
        Ok(Sequential::new()
            .push(Linear::new(2, 2, &CPU, &mut rng)?)
            .push(Relu))
    };
    let blocks = vec![block()?, block()?];
    Ok(Net {
        embed: Embedding::new(3, 2, &CPU, &mut rng)?,
        blocks,
        rnn: Lstm::new(2, 2, &CPU, &mut rng)?,
        norm: BatchNorm2d::new(2, &CPU)?,
        extra: Some(Linear::new(2, 1, &CPU, &mut rng)?),
        absent: None,
        scale: Param::new(Tensor::ones([1], DType::F32, &CPU)?),
    })
}

fn paths(model: &dyn Module) -> Vec<String> {
    let mut paths = Vec::new();
    model
        .for_each_param(&mut |path, _| {
            paths.push(path.to_owned());
            Ok(())
        })
        .unwrap();
    paths
}

fn frozen_paths(model: &dyn Module) -> Vec<String> {
    let mut paths = Vec::new();
    model
        .for_each_param(&mut |path, param| {
            if param.is_frozen() {
                paths.push(path.to_owned());
            }
            Ok(())
        })
        .unwrap();
    paths
}

fn state(model: &dyn Module) -> Vec<(String, Vec<f32>)> {
    let state = model.state_dict().unwrap();
    state
        .iter()
        .map(|(path, value)| {
            let value = value.to_dtype(DType::F32).unwrap();
            (path.clone(), value.to_vec().unwrap())
        })
        .collect()
}

#[test]
fn both_walks_visit_every_parameter_in_order_under_its_state_dict_path() -> Result<()> {
    let mut net = net()?;
    let read = paths(&net);
    assert_eq!(
        read,
        [
            "embed.weight",
            "blocks.0.0.weight",
            "blocks.0.0.bias",
            "blocks.1.0.weight",
            "blocks.1.0.bias",
            "rnn.weight_ih_l0",
            "rnn.weight_hh_l0",
            "rnn.bias_ih_l0",
            "rnn.bias_hh_l0",
            "norm.weight",
            "norm.bias",
            "extra.weight",
            "extra.bias",
            "scale",
        ]
    );
    let mut written = Vec::new();
    net.for_each_param_mut(&mut |path, _| {
        written.push(path.to_owned());
        Ok(())
    })?;
    assert_eq!(read, written);

    // The state dict has the same paths, and the buffers besides.
    let state = net.state_dict()?;
    assert!(read.iter().all(|path| state.contains_key(path)));
    assert_eq!(state.len(), read.len() + 2);
    Ok(())
}

#[test]
fn the_first_error_stops_the_walk_and_is_returned() -> Result<()> {
    let mut net = net()?;
    let mut calls = 0;
    let mut fail = |path: &str| {
        calls += 1;
        match path {
            "blocks.0.0.weight" => Err(Error::invalid_arg("test", "stop")),
            _ => Ok(()),
        }
    };
    let read = net.for_each_param(&mut |path, _| fail(path));
    let written = net.for_each_param_mut(&mut |path, _| fail(path));
    for result in [read, written] {
        assert_eq!(
            result.unwrap_err().to_string(),
            "test: invalid argument: stop"
        );
    }
    assert_eq!(calls, 4);
    Ok(())
}

/// Assigning a new `Param` keeps the path but not the identity gradients and
/// moments are kept under, so the next step would treat it as a new parameter.
#[test]
fn replacing_a_param_instead_of_its_value_is_an_error() -> Result<()> {
    let mut net = net()?;
    let error = net
        .for_each_param_mut(&mut |path, param| {
            if path == "extra.bias" {
                *param = Param::new(param.value().clone());
            }
            Ok(())
        })
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("`extra.bias` was replaced") && error.contains("Param::set"),
        "{error}"
    );
    // Setting the value is fine, and a wrong shape is refused as ever.
    net.for_each_param_mut(&mut |_, param| param.set(param.value().mul_scalar(2.0)?))?;
    let wrong =
        net.for_each_param_mut(&mut |_, param| param.set(Tensor::zeros([9], DType::F32, &CPU)?));
    assert!(matches!(wrong, Err(Error::ShapeMismatch { .. })));
    Ok(())
}

#[test]
fn freezing_reports_matches_and_works_on_an_erased_module() -> Result<()> {
    let mut net = net()?;
    let model: &mut dyn Module = &mut net;
    let all = model.num_params();
    assert_eq!(model.num_trainable_params(), all);

    assert_eq!(model.freeze(&mut |path| path.starts_with("block.")), 0);
    assert_eq!(model.freeze(&mut |path| path.starts_with("blocks.")), 4);
    // Matches are counted whether or not the flag changes.
    assert_eq!(model.freeze(&mut |path| path.ends_with("0.bias")), 2);
    assert_eq!(model.num_trainable_params(), all - 2 * (4 + 2));
    assert_eq!(model.num_params(), all);
    assert_eq!(model.unfreeze(&mut |path| path.starts_with("blocks.1.")), 2);
    assert_eq!(
        frozen_paths(model),
        ["blocks.0.0.weight", "blocks.0.0.bias"]
    );

    // `ModuleExt` itself stays usable as a trait object.
    let extended: &mut dyn ModuleExt = &mut net;
    assert_eq!(extended.unfreeze(&mut |_| true), 14);
    Ok(())
}

/// A model may already have methods of the same names. Method lookup tries
/// `&model` before `&mut model`, so on an owned model an inherent `&mut self`
/// method loses to a `&self` one of the trait, and only to that.
#[test]
fn an_inherent_method_with_the_same_receiver_takes_precedence() -> Result<()> {
    #[derive(Module)]
    struct Mine {
        w: Param,
    }
    impl Mine {
        fn freeze(&mut self) -> &'static str {
            "mine"
        }
        fn num_params(&self) -> &'static str {
            "mine"
        }
        fn num_trainable_params(&mut self) -> &'static str {
            "mine"
        }
        fn for_each_param(&mut self) -> &'static str {
            "mine"
        }
    }
    let mut mine = Mine {
        w: Param::new(Tensor::ones([3], DType::F32, &CPU)?),
    };
    assert_eq!(mine.freeze(), "mine");
    assert_eq!(mine.num_params(), "mine");
    assert_eq!(mine.num_trainable_params(), 3);
    mine.for_each_param(&mut |_, _| Ok(()))?;

    // Through a `&mut` binding the inherent ones win, as do qualified calls.
    let borrowed = &mut mine;
    assert_eq!(borrowed.num_trainable_params(), "mine");
    assert_eq!(borrowed.for_each_param(), "mine");
    assert_eq!(Mine::num_trainable_params(&mut mine), "mine");
    assert_eq!(ModuleExt::freeze(&mut mine, &mut |_| true), 1);
    assert_eq!(ModuleExt::num_trainable_params(&mine), 0);
    Ok(())
}

#[test]
fn a_fully_frozen_layer_of_any_kind_records_no_graph() -> Result<()> {
    fn check<M: Module>(mut layer: M, run: impl Fn(&mut M, Mode) -> Result<Tensor>) -> Result<()> {
        let name = std::any::type_name::<M>();
        let grads = run(&mut layer, Mode::TRAIN)?.sum_all()?.backward()?;
        let count = paths(&layer).len();
        assert!(count > 0 && !grads.is_empty(), "{name}");
        assert_eq!(layer.freeze(&mut |_| true), count, "{name}");
        assert_eq!(layer.num_trainable_params(), 0, "{name}");
        let frozen = run(&mut layer, Mode::TRAIN)?.sum_all()?.backward();
        assert!(matches!(frozen, Err(Error::NotTraced { .. })), "{name}");
        Ok(())
    }
    let rng = &mut Rng::seed(1);
    let row = Tensor::randn([3, 4], DType::F32, &CPU, rng)?;
    let seq = Tensor::randn([2, 3, 4], DType::F32, &CPU, rng)?;
    let image = Tensor::randn([2, 4, 3, 3], DType::F32, &CPU, rng)?;
    let ids = Tensor::from_vec(vec![0i64, 2, 1, 1], [2, 2], &CPU)?;

    check(Linear::new(4, 2, &CPU, rng)?, |l, m| l.forward(&row, m))?;
    check(Conv2d::new(4, 2, (2, 2), &CPU, rng)?, |l, m| {
        l.forward(&image, m)
    })?;
    check(LayerNorm::new([4], &CPU)?, |l, m| l.forward(&row, m))?;
    check(RMSNorm::new([4], &CPU)?, |l, m| l.forward(&row, m))?;
    check(BatchNorm2d::new(4, &CPU)?, |l, m| l.forward(&image, m))?;
    check(Embedding::new(3, 4, &CPU, rng)?, |l, m| l.forward(&ids, m))?;
    let chain = Sequential::new()
        .push(Linear::new(4, 4, &CPU, rng)?)
        .push(Gelu);
    check(chain, |l, m| l.forward(&row, m))?;
    check(MultiHeadAttention::new(4, 2, &CPU, rng)?, |l, m| {
        l.attend(&seq, None, m)
    })?;
    let config = TransformerConfig::new(3, 2, 4, 2, 1);
    check(DecoderTransformer::new(config, &CPU, rng)?, |l, m| {
        l.logits(&ids, m)
    })?;

    let config = || RecurrentConfig::new(4, 2).with_num_layers(2);
    check(Rnn::from_config(config(), &CPU, rng)?, |l, m| {
        Ok(l.forward(&RecurrentInput::new(seq.clone(), None), m)?.0)
    })?;
    check(Gru::from_config(config(), &CPU, rng)?, |l, m| {
        Ok(l.forward(&RecurrentInput::new(seq.clone(), None), m)?.0)
    })?;
    check(Lstm::from_config(config(), &CPU, rng)?, |l, m| {
        Ok(l.forward(&RecurrentInput::new(seq.clone(), None), m)?.0)
    })?;
    check(RnnCell::new(4, 2, &CPU, rng)?, |l, m| l.step(&row, None, m))?;
    check(GruCell::new(4, 2, &CPU, rng)?, |l, m| l.step(&row, None, m))?;
    check(LstmCell::new(4, 2, &CPU, rng)?, |l, m| {
        Ok(l.step(&row, None, m)?.h)
    })
}

// ---- training ------------------------------------------------------------

/// Two parameters that do not influence each other's gradient, so the path one
/// takes depends only on its own updates.
#[derive(Module)]
struct Pair {
    backbone: Linear,
    head: Linear,
}

fn pair() -> Result<Pair> {
    let mut rng = Rng::seed(3);
    Ok(Pair {
        backbone: Linear::new(2, 2, &CPU, &mut rng)?,
        head: Linear::new(2, 2, &CPU, &mut rng)?,
    })
}

impl Pair {
    fn grads(&mut self) -> Result<Grads> {
        let x = Tensor::from_vec(vec![1.0f32, -2.0], [1, 2], &CPU)?;
        let square = |y: Tensor| y.mul(&y)?.sum_all();
        let backbone = square(self.backbone.forward(&x, Mode::TRAIN)?)?;
        let head = square(self.head.forward(&x, Mode::TRAIN)?)?;
        backbone.add(&head)?.backward()
    }
}

fn in_backbone(path: &str) -> bool {
    path.starts_with("backbone.")
}

fn part(model: &Pair, prefix: &str) -> Vec<(String, Vec<f32>)> {
    let mut state = state(model);
    state.retain(|(path, _)| path.starts_with(prefix));
    state
}

/// Freeze the backbone after two steps, train the head for three, then train
/// both again: in place, and in a new model and optimizer restored from a
/// checkpoint taken during the pause.
macro_rules! assert_a_pause_leaves_no_trace {
    ($build:expr) => {{
        // The model after each of seven uninterrupted steps.
        let mut reference = Vec::new();
        let (mut model, mut optimizer) = (pair()?, $build);
        for _ in 0..7 {
            let grads = model.grads()?;
            optimizer.step(&mut model, grads)?;
            reference.push((part(&model, "backbone."), part(&model, "head.")));
        }

        let (mut model, mut optimizer) = (pair()?, $build);
        for _ in 0..2 {
            let grads = model.grads()?;
            optimizer.step(&mut model, grads)?;
        }
        assert_eq!(model.freeze(&mut in_backbone), 2);
        for step in 2..5 {
            let grads = model.grads()?;
            assert_eq!(grads.len(), 2);
            assert!(grads.wrt(model.backbone.weight()).is_err());
            optimizer.step(&mut model, grads)?;
            assert_eq!(part(&model, "backbone."), reference[1].0);
            assert_eq!(part(&model, "head."), reference[step].1);
        }
        assert_eq!(optimizer.param_steps(model.backbone.weight()), 2);

        let mut envelope = Envelope::new();
        optimizer.save_state(&model, &mut envelope)?;
        let (mut restored, mut restored_optimizer) = (pair()?, $build);
        restored.load_state_dict(&model.state_dict()?)?;
        restored_optimizer.load_state(&restored, &envelope)?;
        // The flag is not part of the state, so the new model trains it again.
        assert!(frozen_paths(&restored).is_empty());

        assert_eq!(model.unfreeze(&mut in_backbone), 2);
        for (mut model, mut optimizer) in [(model, optimizer), (restored, restored_optimizer)] {
            for step in 2..4 {
                let grads = model.grads()?;
                optimizer.step(&mut model, grads)?;
                assert_eq!(part(&model, "backbone."), reference[step].0);
                assert_eq!(part(&model, "head."), reference[step + 3].1);
            }
            assert_eq!(optimizer.param_steps(model.backbone.weight()), 4);
            assert_eq!(optimizer.param_steps(model.head.weight()), 7);
        }
        // Every step moves the backbone, so equal values above mean something.
        assert_ne!(reference[1].0, reference[2].0);
    }};
}

#[test]
fn a_frozen_parameter_is_untouched_and_resumes_where_it_stopped() -> Result<()> {
    assert_a_pause_leaves_no_trace!(Sgd::new(0.01).momentum(0.9).weight_decay(0.1));
    assert_a_pause_leaves_no_trace!(Adam::new(0.01).weight_decay(0.1));
    assert_a_pause_leaves_no_trace!(AdamW::new(0.01, 0.1));
    // Groups see the same paths whether or not some of them are frozen.
    assert_a_pause_leaves_no_trace!(
        AdamW::new(0.01, 0.1)
            .group(in_backbone, |g| g.lr_scale(0.5))
            .group(|path| path == "head.bias", |g| g.weight_decay(0.0))
    );
    Ok(())
}

#[test]
fn freezing_survives_conversion_and_loading_but_is_not_saved() -> Result<()> {
    let mut model = pair()?;
    model.freeze(&mut in_backbone);
    let frozen = frozen_paths(&model);
    let saved = model.state_dict()?;
    assert_eq!(saved.len(), 4);

    model.to_dtype(DType::F64)?;
    model.to_device(&CPU)?;
    model.to_dtype(DType::F32)?;
    assert_eq!(frozen_paths(&model), frozen);
    // A frozen parameter still loads.
    let mut other = pair()?;
    other.for_each_param_mut(&mut |_, p| p.set(p.value().zeros_like()?))?;
    model.load_state_dict(&other.state_dict()?)?;
    assert_eq!(state(&model), state(&other));
    assert_eq!(frozen_paths(&model), frozen);

    other.load_state_dict(&saved)?;
    assert!(frozen_paths(&other).is_empty());
    Ok(())
}

/// `Mode::TRAIN.frozen()` turns recording off for one pass; it does not excuse
/// a parameter from training. Freezing does.
#[test]
fn a_backbone_run_without_recording_has_to_be_frozen() -> Result<()> {
    let x = Tensor::ones([1, 2], DType::F32, &CPU)?;
    let backward = |model: &mut Pair| {
        let features = model.backbone.forward(&x, Mode::TRAIN.frozen())?;
        model
            .head
            .forward(&features, Mode::TRAIN)?
            .sum_all()?
            .backward()
    };
    let mut model = pair()?;
    let mut optimizer = Sgd::new(0.1);
    let grads = backward(&mut model)?;
    assert!(frozen_paths(&model).is_empty());
    assert!(matches!(
        optimizer.step(&mut model, grads),
        Err(Error::MissingGrad { path, .. }) if path == "backbone.weight"
    ));

    model.freeze(&mut in_backbone);
    let before = state(&model);
    let grads = backward(&mut model)?;
    optimizer.step(&mut model, grads)?;
    for (old, new) in before.iter().zip(state(&model)) {
        assert_eq!(*old == new, in_backbone(&old.0), "{}", old.0);
    }
    Ok(())
}
