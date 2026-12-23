use super::*;
use crate::dtype::DType;
use crate::nn::{Linear, ModuleExt, StateDict};
use crate::optim::Adam;
use crate::shape::Shape;
use crate::testing::check_grad;

const CPU: Device = Device::Cpu;

fn randn(shape: impl Into<Shape>, seed: u64) -> Tensor {
    Tensor::randn(shape, DType::F32, &CPU, &mut Rng::seed(seed)).unwrap()
}

#[track_caller]
fn assert_close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.dims(), b.dims());
    let (a, b) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap());
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        assert!((a - b).abs() < 1e-6, "element {i}: {a} vs {b}");
    }
}

/// A scalar readout whose cotangent differs per element, so a gradient routed
/// to the wrong step or gate is a wrong number.
fn readout(x: &Tensor) -> Result<Tensor> {
    let weights: Vec<f64> = (0..x.num_elements())
        .map(|i| 0.3 + 0.1 * (i % 7) as f64)
        .collect();
    x.mul(&Tensor::from_vec(weights, x.shape(), &CPU)?)?
        .sum_all()
}

/// Check every gradient of one direction of one layer: the four parameters, the
/// input sequence and the initial state.
fn differentiate(kind: Kind, seq: usize, reverse: bool, padding: Option<&Padding>) {
    const BATCH: usize = 2;
    let (input, hidden, rows) = (3, 2, kind.gates() * 2);
    let parts = if kind == Kind::Lstm { 2 } else { 1 };
    let mut shapes = vec![
        vec![rows, input],
        vec![rows, hidden],
        vec![rows],
        vec![rows],
        vec![seq * BATCH, input],
    ];
    shapes.extend(vec![vec![BATCH, hidden]; parts]);
    let inputs: Vec<Tensor> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, dims)| {
            Tensor::randn(dims, DType::F64, &CPU, &mut Rng::seed(40 + i as u64)).unwrap()
        })
        .collect();
    let f = |t: &[Tensor]| {
        let projected = t[4].matmul(&t[0].transpose(0, 1)?)?.add(&t[2])?;
        let step = Step {
            kind,
            weight_hh: t[1].transpose(0, 1)?,
            bias_hh: Some(t[3].clone()),
        };
        let (output, state) = step.run(&projected, seq, t[5..].to_vec(), reverse, padding)?;
        let mut loss = readout(&output)?;
        for part in &state {
            loss = loss.add(&readout(part)?)?;
        }
        Ok(loss)
    };
    check_grad(f, &inputs, 1e-5, 1e-6).unwrap();
}

#[test]
fn gradients_match_finite_differences() {
    for kind in [Kind::Tanh, Kind::Relu, Kind::Lstm, Kind::Gru] {
        differentiate(kind, 1, false, None);
        differentiate(kind, 5, false, None);
        let padding = Padding::new("test", &[2, 4], (2, 5), &CPU).unwrap();
        differentiate(kind, 5, true, padding.as_ref());
    }
}

/// `layer` over a sequence equals `cell`, holding the same parameters, stepped
/// by hand.
macro_rules! assert_layer_matches_cell {
    ($layer:expr, $cell:expr) => {{
        let (mut layer, mut cell) = ($layer, $cell);
        let mut state = StateDict::new();
        for (path, value) in layer.state_dict().unwrap() {
            state.insert(path.trim_end_matches("_l0"), value).unwrap();
        }
        cell.load_state_dict(&state).unwrap();

        let x = randn([2, 4, 3], 9);
        let input = RecurrentInput::new(x.clone(), None);
        let (output, last) = layer.forward(&input, Mode::EVAL).unwrap();
        let mut state = None;
        for t in 0..4 {
            let x = x.narrow(1, t, 1).unwrap().squeeze(1).unwrap();
            let next = cell.step(&x, state.as_ref(), Mode::EVAL).unwrap();
            let row = output.narrow(1, t, 1).unwrap().squeeze(1).unwrap();
            assert_close(&row, &next.parts()[0]);
            state = Some(next);
        }
        for (last, stepped) in last.parts().iter().zip(state.unwrap().parts()) {
            assert_close(&last.squeeze(0).unwrap(), &stepped);
        }
    }};
}

#[test]
fn a_layer_is_its_cell_stepped_by_hand() {
    let mut rng = Rng::seed(1);
    assert_layer_matches_cell!(
        Rnn::new(3, 4, &CPU, &mut rng).unwrap(),
        RnnCell::new(3, 4, &CPU, &mut rng).unwrap()
    );
    assert_layer_matches_cell!(
        Rnn::new(3, 4, &CPU, &mut rng).unwrap().with_relu(),
        RnnCell::new(3, 4, &CPU, &mut rng).unwrap().with_relu()
    );
    assert_layer_matches_cell!(
        Lstm::new(3, 4, &CPU, &mut rng).unwrap(),
        LstmCell::new(3, 4, &CPU, &mut rng).unwrap()
    );
    assert_layer_matches_cell!(
        Gru::from_config(RecurrentConfig::new(3, 4).without_bias(), &CPU, &mut rng).unwrap(),
        GruCell::new(3, 4, &CPU, &mut rng).unwrap().without_bias()
    );
}

#[test]
fn bidirectional_is_forward_plus_reversed_input() {
    let mut rng = Rng::seed(2);
    let config = RecurrentConfig::new(3, 4).with_bidirectional(true);
    let mut both = Gru::from_config(config, &CPU, &mut rng).unwrap();
    let x = randn([2, 5, 3], 3);
    let run = |gru: &mut Gru, x: &Tensor| {
        gru.forward(&RecurrentInput::new(x.clone(), None), Mode::EVAL)
            .unwrap()
    };
    let (output, h) = run(&mut both, &x);

    let state = both.state_dict().unwrap();
    for (direction, suffix) in ["_l0", "_l0_reverse"].into_iter().enumerate() {
        let mut one = Gru::new(3, 4, &CPU, &mut rng).unwrap();
        let mut one_state = one.state_dict().unwrap();
        for path in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"] {
            let value = state.get(&format!("{path}{suffix}")).unwrap().clone();
            one_state.insert(format!("{path}_l0"), value).unwrap();
        }
        one.load_state_dict(&one_state).unwrap();

        let reversed = direction == 1;
        let flip = |t: &Tensor| {
            if reversed {
                t.flip(1).unwrap()
            } else {
                t.clone()
            }
        };
        let (expected, expected_h) = run(&mut one, &flip(&x));
        assert_close(
            &output.narrow(2, 4 * direction, 4).unwrap(),
            &flip(&expected),
        );
        assert_close(&h.narrow(0, direction, 1).unwrap(), &expected_h);
    }
}

#[test]
fn padding_values_do_not_reach_the_result_or_the_gradient() {
    let config = RecurrentConfig::new(3, 4)
        .with_num_layers(2)
        .with_bidirectional(true);
    let mut lstm = Lstm::from_config(config, &CPU, &mut Rng::seed(4)).unwrap();
    let x = randn([2, 5, 3], 5);
    // The second sequence ends after two steps.
    let padding: Vec<bool> = (0..10).map(|i| i >= 5 + 2).collect();
    let padding = Tensor::from_vec(padding, [2, 5, 1], &CPU).unwrap();
    let garbage = x.masked_fill(&padding, f64::NAN).unwrap();
    let mut run = |x: &Tensor| {
        let input = RecurrentInput::new(x.clone(), None).with_lengths([5, 2]);
        let (output, state) = lstm.forward(&input, Mode::TRAIN).unwrap();
        let loss = output.mul(&output).unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        let weight = &lstm.stack.weights[0].weight_ih;
        (output, state, grads.wrt(weight).unwrap())
    };
    let (output, state, grad) = run(&x);
    let (other_output, other_state, other_grad) = run(&garbage);
    assert_close(&output, &other_output);
    assert_close(&state.h, &other_state.h);
    assert_close(&state.c, &other_state.c);
    assert_close(&grad, &other_grad);
}

#[test]
fn dropout_acts_between_layers_in_training_only() {
    let mut rng = Rng::seed(6);
    let build = |layers, dropout, rng: &mut Rng| {
        let config = RecurrentConfig::new(3, 8)
            .with_num_layers(layers)
            .with_dropout(dropout);
        Rnn::from_config(config, &CPU, rng).unwrap()
    };
    let input = RecurrentInput::new(randn([2, 5, 3], 7), None);
    for layers in [1, 2] {
        let mut dropped = build(layers, 0.5, &mut rng);
        let mut plain = build(layers, 0.0, &mut rng);
        plain
            .load_state_dict(&dropped.state_dict().unwrap())
            .unwrap();
        let expected = plain.forward(&input, Mode::TRAIN).unwrap().0;
        let eval = dropped.forward(&input, Mode::EVAL).unwrap().0;
        assert_close(&eval, &expected);

        let train = dropped.forward(&input, Mode::TRAIN).unwrap().0;
        let same = train.to_vec::<f32>().unwrap() == expected.to_vec::<f32>().unwrap();
        assert_eq!(same, layers == 1, "{layers} layers");
    }
}

#[test]
fn state_dict_paths_are_pytorchs_and_round_trip() {
    let config = RecurrentConfig::new(3, 4)
        .with_num_layers(2)
        .with_bidirectional(true);
    let lstm = Lstm::from_config(config.clone(), &CPU, &mut Rng::seed(8)).unwrap();
    let state = lstm.state_dict().unwrap();
    assert_eq!(state.len(), 16);
    for (path, dims) in [
        ("weight_ih_l0", vec![16, 3]),
        ("weight_hh_l0_reverse", vec![16, 4]),
        ("weight_ih_l1", vec![16, 8]),
        ("bias_ih_l1", vec![16]),
        ("bias_hh_l1_reverse", vec![16]),
    ] {
        assert_eq!(state.get(path).expect(path).dims(), dims);
    }

    let mut copy = Lstm::from_config(config, &CPU, &mut Rng::seed(9)).unwrap();
    copy.load_state_dict(&state).unwrap();
    for (path, value) in copy.state_dict().unwrap() {
        assert_close(&value, state.get(&path).unwrap());
    }
}

#[test]
fn invalid_arguments_are_rejected() {
    let mut rng = Rng::seed(10);
    let invalid = |r: Result<Gru>| assert!(matches!(r, Err(Error::InvalidArg { .. })));
    invalid(Gru::new(0, 4, &CPU, &mut rng));
    invalid(Gru::new(3, 0, &CPU, &mut rng));
    let config = RecurrentConfig::new(3, 4);
    for config in [config.clone().with_num_layers(0), config.with_dropout(1.0)] {
        invalid(Gru::from_config(config, &CPU, &mut rng));
    }

    let mut gru = Gru::new(3, 4, &CPU, &mut rng).unwrap();
    let mut run = |input: RecurrentInput| gru.forward(&input, Mode::EVAL).map(|_| ()).unwrap_err();
    let x = randn([2, 5, 3], 11);
    // Wrong rank, wrong feature width, wrong state shape, empty sequence.
    let unbatched = x.narrow(0, 0, 1).unwrap().squeeze(0).unwrap();
    assert!(matches!(
        run(RecurrentInput::new(unbatched, None)),
        Error::RankMismatch { expected: 3, .. }
    ));
    assert!(matches!(
        run(RecurrentInput::new(randn([2, 5, 4], 0), None)),
        Error::ShapeMismatch { .. }
    ));
    assert!(matches!(
        run(RecurrentInput::new(x.clone(), Some(randn([2, 4], 0)))),
        Error::ShapeMismatch { .. }
    ));
    assert!(matches!(
        run(RecurrentInput::new(x.narrow(1, 0, 0).unwrap(), None)),
        Error::InvalidArg { .. }
    ));
    // One length per sequence, none past the end.
    for lengths in [vec![5], vec![5, 6]] {
        let input = RecurrentInput::new(x.clone(), None).with_lengths(lengths);
        assert!(matches!(run(input), Error::InvalidArg { .. }));
    }

    // A state that disagrees with the input is named as the layer's own error.
    let state = Tensor::zeros([1, 2, 4], DType::F64, &CPU).unwrap();
    assert!(matches!(
        run(RecurrentInput::new(x, Some(state))),
        Error::DTypeMismatch {
            op: "Gru::forward",
            expected: DType::F32,
            got: DType::F64,
        }
    ));

    // Only an Rnn has a choice of nonlinearity.
    let config = RecurrentConfig::new(3, 4).with_relu();
    invalid(Gru::from_config(config.clone(), &CPU, &mut rng));
    assert!(Lstm::from_config(config, &CPU, &mut rng).is_err());
}

#[test]
fn a_rejected_construction_draws_nothing() {
    let mut rng = Rng::seed(18);
    let before = rng.state();
    let config = RecurrentConfig::new(3, 4);
    for p in [-1.0, 1.0, 1.5, f64::INFINITY, f64::NAN] {
        let config = config.clone().with_dropout(p);
        assert!(Lstm::from_config(config, &CPU, &mut rng).is_err());
    }
    // Sizes whose element count fits a `usize` but whose bytes do not; every
    // weight is sized before the first one is drawn.
    assert!(Rnn::new(usize::MAX, 1, &CPU, &mut rng).is_err());
    assert!(GruCell::new(usize::MAX / 3, 1, &CPU, &mut rng).is_err());
    assert!(RnnCell::new(1 << 31, 1 << 31, &CPU, &mut rng).is_err());
    assert!(RnnCell::new(1, 1 << 31, &CPU, &mut rng).is_err());
    for layers in [usize::MAX, usize::MAX / 2] {
        let config = config
            .clone()
            .with_num_layers(layers)
            .with_bidirectional(true);
        assert!(Gru::from_config(config, &CPU, &mut rng).is_err());
    }
    // A device that does not exist is only discovered once the weights have
    // been drawn on the host, so this is the case that needs the draws undone.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    assert!(Lstm::new(3, 4, &Device::Metal(usize::MAX), &mut rng).is_err());
    assert_eq!(rng.state(), before);
}

#[test]
fn a_relu_rnn_is_rebuilt_from_its_config() {
    let mut rng = Rng::seed(13);
    let config = RecurrentConfig::new(3, 4).with_num_layers(2);
    let mut rnn = Rnn::from_config(config, &CPU, &mut rng)
        .unwrap()
        .with_relu();
    assert_eq!(format!("{rnn:?}"), "Rnn(3 -> 4, layers=2, relu)");

    let mut copy = Rnn::from_config(rnn.config().clone(), &CPU, &mut rng).unwrap();
    copy.load_state_dict(&rnn.state_dict().unwrap()).unwrap();
    let input = RecurrentInput::new(randn([2, 5, 3], 14), None);
    let expected = rnn.forward(&input, Mode::EVAL).unwrap().0;
    assert_close(&copy.forward(&input, Mode::EVAL).unwrap().0, &expected);
}

#[test]
fn an_empty_sequence_keeps_its_initial_state() {
    let config = RecurrentConfig::new(3, 4).with_bidirectional(true);
    let mut gru = Gru::from_config(config, &CPU, &mut Rng::seed(15)).unwrap();
    let initial = randn([2, 2, 4], 16);
    let input =
        RecurrentInput::new(randn([2, 5, 3], 17), Some(initial.clone())).with_lengths([5, 0]);
    let (output, state) = gru.forward(&input, Mode::EVAL).unwrap();
    let second = |t: &Tensor, axis| t.narrow(axis, 1, 1).unwrap();
    assert_close(&second(&state, 1), &second(&initial, 1));
    let output = second(&output, 0);
    assert_close(&output, &output.zeros_like().unwrap());
}

#[test]
fn an_lstm_learns_running_parity() {
    #[derive(rstorch::Module)]
    struct Parity {
        lstm: Lstm,
        head: Linear,
    }
    const BITS: usize = 4;
    const HIDDEN: usize = 8;
    let mut rng = Rng::seed(12);
    let mut model = Parity {
        lstm: Lstm::new(1, HIDDEN, &CPU, &mut rng).unwrap(),
        head: Linear::new(HIDDEN, 2, &CPU, &mut rng).unwrap(),
    };
    // Every 4-bit string, labelled at each step with the parity so far.
    let count = 1 << BITS;
    let bit = |i: usize, t: usize| (i >> t) & 1;
    let x: Vec<f32> = (0..count)
        .flat_map(|i| (0..BITS).map(move |t| bit(i, t) as f32))
        .collect();
    let y: Vec<i64> = (0..count)
        .flat_map(|i| (0..BITS).map(move |t| (0..=t).map(|s| bit(i, s)).sum::<usize>() as i64 % 2))
        .collect();
    let input = RecurrentInput::new(Tensor::from_vec(x, [count, BITS, 1], &CPU).unwrap(), None);
    let targets = Tensor::from_vec(y.clone(), [count * BITS], &CPU).unwrap();

    let mut adam = Adam::new(0.05);
    let logits = |model: &mut Parity, mode| {
        let (output, _) = model.lstm.forward(&input, mode)?;
        model
            .head
            .forward(&output.reshape([count * BITS, HIDDEN])?, mode)
    };
    for _ in 0..100 {
        let loss = logits(&mut model, Mode::TRAIN)
            .unwrap()
            .cross_entropy(&targets)
            .unwrap();
        adam.step(&mut model, loss.backward().unwrap()).unwrap();
    }
    let predicted = logits(&mut model, Mode::EVAL).unwrap().argmax(1).unwrap();
    assert_eq!(predicted.to_vec::<i64>().unwrap(), y);
}
