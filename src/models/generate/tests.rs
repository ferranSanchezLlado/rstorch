use super::*;
use crate::device::Device;

fn row(values: &[f32]) -> Tensor {
    Tensor::from_vec(values.to_vec(), [values.len()], &Device::Cpu).unwrap()
}

fn options() -> GenerateOptions {
    GenerateOptions::new(1)
}

/// How often each token is picked, as a fraction of `draws`.
fn frequencies(logits: &Tensor, options: &GenerateOptions, draws: usize) -> Vec<f64> {
    let mut rng = Rng::seed(11);
    let mut counts = vec![0.0; logits.num_elements()];
    for _ in 0..draws {
        counts[sample(logits, &[], options, &mut rng).unwrap()[0] as usize] += 1.0;
    }
    counts.iter().map(|count| count / draws as f64).collect()
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 0.015, "{actual:?} vs {expected:?}");
    }
}

/// The distribution over `logits` divided by `temperature`.
fn softmax(logits: &[f64], temperature: f64) -> Vec<f64> {
    let weights: Vec<f64> = logits.iter().map(|l| (l / temperature).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.iter().map(|w| w / total).collect()
}

#[test]
fn greedy_settings_take_the_first_highest_logit_without_randomness() {
    let logits = Tensor::from_vec(
        vec![0.0f32, 3.0, 3.0, -1.0, 9.0, 1.0, 2.0, 8.0],
        [2, 4],
        &Device::Cpu,
    )
    .unwrap();
    let mut rng = Rng::seed(5);
    for greedy in [options().with_temperature(0.0), options().with_top_k(1)] {
        assert_eq!(sample(&logits, &[], &greedy, &mut rng).unwrap(), [1, 0]);
    }
    assert_eq!(rng.state(), Rng::seed(5).state());
    // Anything else takes one draw per row.
    sample(&logits, &[], &options(), &mut rng).unwrap();
    let mut expected = Rng::seed(5);
    expected.uniform(0.0, 1.0);
    expected.uniform(0.0, 1.0);
    assert_eq!(rng.state(), expected.state());
}

#[test]
fn frequencies_follow_the_tempered_softmax() {
    let values = [1.0, 0.0, 2.0, -1.0, 0.5];
    let logits = row(&values.map(|v| v as f32));
    for temperature in [0.5, 1.0, 2.0] {
        let options = options().with_temperature(temperature);
        assert_close(
            &frequencies(&logits, &options, 40_000),
            &softmax(&values, temperature),
        );
    }
}

#[test]
fn top_k_renormalizes_over_exactly_k_tokens() {
    // Three logits tie for second place: the two lowest ids survive.
    let logits = row(&[1.0, 2.0, 1.0, 1.0, 0.0]);
    let kept = softmax(&[1.0, 2.0, 1.0], 1.0);
    let expected = [kept[0], kept[1], kept[2], 0.0, 0.0];
    assert_close(
        &frequencies(&logits, &options().with_top_k(3), 40_000),
        &expected,
    );
    // More than the vocabulary holds is no filter.
    let all = frequencies(&logits, &options().with_top_k(99), 40_000);
    assert_close(&all, &softmax(&[1.0, 2.0, 1.0, 1.0, 0.0], 1.0));
}

#[test]
fn top_p_keeps_the_smallest_set_that_reaches_p() {
    // Four equal tokens have probability 0.25 each, exactly.
    let even = row(&[1.0; 4]);
    for (top_p, kept) in [
        (1e-9, 1),
        (0.25, 1),
        (0.2501, 2),
        (0.5, 2),
        (0.75, 3),
        (0.76, 4),
        (1.0, 4),
    ] {
        let seen = frequencies(&even, &options().with_top_p(top_p), 2_000);
        let support: Vec<bool> = seen.iter().map(|&f| f > 0.0).collect();
        let expected: Vec<bool> = (0..4).map(|id| id < kept).collect();
        assert_eq!(support, expected, "top_p {top_p}");
    }
    // The likeliest token alone already covers p.
    let peaked = row(&[0.0, 5.0, 0.0]);
    assert_close(
        &frequencies(&peaked, &options().with_top_p(0.9), 1_000),
        &[0.0, 1.0, 0.0],
    );
}

#[test]
fn top_p_sees_the_distribution_after_temperature_and_top_k() {
    // Probabilities 0.4, 0.3, 0.2, 0.1.
    let logits = row(&[0.4f32, 0.3, 0.2, 0.1].map(f32::ln));
    // Within the top 2 the first token holds 4/7, so 0.5 needs only it.
    let both = options().with_top_k(2).with_top_p(0.5);
    assert_close(&frequencies(&logits, &both, 1_000), &[1.0, 0.0, 0.0, 0.0]);
    // Flattened, the first token no longer reaches 0.38 by itself.
    let top_p = options().with_top_p(0.38);
    assert_eq!(frequencies(&logits, &top_p, 1_000)[1], 0.0);
    assert!(frequencies(&logits, &top_p.with_temperature(10.0), 1_000)[1] > 0.3);
}

#[test]
fn the_repetition_penalty_lowers_logits_of_either_sign_once() {
    let greedy = options().with_temperature(0.0).with_repetition_penalty(2.0);
    let mut rng = Rng::seed(0);
    let mut pick = |values: &[f32], history: &[i64]| {
        sample(&row(values), &[history.to_vec()], &greedy, &mut rng).unwrap()[0]
    };
    // 4 / 2 = 2 drops below 3, and stays above 1.9 however often it occurred.
    assert_eq!(pick(&[4.0, 3.0], &[0]), 1);
    assert_eq!(pick(&[4.0, 1.9], &[0, 0, 0]), 0);
    // -1 * 2 = -2 drops below -1.5. Dividing would have raised it.
    assert_eq!(pick(&[-1.0, -1.5], &[0]), 1);
    assert_eq!(pick(&[4.0, 3.0], &[]), 0);
}

#[test]
fn each_row_uses_its_own_history() {
    let logits = Tensor::from_vec(vec![4.0f32, 3.0, 4.0, 3.0], [2, 2], &Device::Cpu).unwrap();
    let greedy = options().with_temperature(0.0).with_repetition_penalty(2.0);
    let history = [vec![0], vec![1]];
    let picked = sample(&logits, &history, &greedy, &mut Rng::seed(0)).unwrap();
    assert_eq!(picked, [1, 0]);
}

#[test]
fn every_float_dtype_is_read_and_extreme_scales_stay_finite() {
    let mut rng = Rng::seed(0);
    let single = row(&[-4.0, 60.0, 1.0]);
    let double = Tensor::from_vec(vec![-4.0f64, 60.0, 1.0], [3], &Device::Cpu).unwrap();
    let half = [DType::F16, DType::BF16].map(|dtype| single.to_dtype(dtype).unwrap());
    for logits in [&single, &double, &half[0], &half[1]] {
        assert_eq!(sample(logits, &[], &options(), &mut rng).unwrap(), [1]);
    }
    let huge = row(&[-f32::MAX, f32::MAX, 0.0]);
    let cold = options().with_temperature(f64::MIN_POSITIVE);
    assert_eq!(sample(&huge, &[], &cold, &mut rng).unwrap(), [1]);
}

fn assert_invalid(logits: &Tensor, history: &[Vec<i64>], options: &GenerateOptions) {
    let result = sample(logits, history, options, &mut Rng::seed(0));
    assert!(
        matches!(result, Err(Error::InvalidArg { op: "sample", .. })),
        "{options:?}: {result:?}"
    );
}

#[test]
fn non_finite_logits_are_errors() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for options in [options(), options().with_temperature(0.0)] {
            assert_invalid(&row(&[0.0, bad, 1.0]), &[], &options);
        }
    }
}

#[test]
fn options_and_operands_out_of_range_are_errors() {
    let logits = row(&[0.0, 1.0]);
    for bad in [
        options().with_temperature(-0.1),
        options().with_temperature(f64::NAN),
        options().with_temperature(f64::INFINITY),
        options().with_top_k(0),
        options().with_top_p(0.0),
        options().with_top_p(1.1),
        options().with_top_p(f64::NAN),
        options().with_repetition_penalty(0.0),
        options().with_repetition_penalty(-1.0),
        options().with_repetition_penalty(f64::INFINITY),
    ] {
        assert_invalid(&logits, &[], &bad);
    }
    let penalized = options().with_repetition_penalty(1.5);
    for history in [vec![vec![2]], vec![vec![-1]], vec![vec![0], vec![0]]] {
        assert_invalid(&logits, &history, &penalized);
    }
    let ids = Tensor::from_vec(vec![1i64, 2], [2], &Device::Cpu).unwrap();
    assert_invalid(&ids, &[], &options());
    assert_invalid(&row(&[]), &[], &options());
    assert_invalid(&logits.reshape([1, 1, 2]).unwrap(), &[], &options());
}

/// Logits that put all weight on `next(row)`, whatever the input.
fn certain(batch: usize, vocab: usize, next: impl Fn(usize) -> usize) -> Result<Tensor> {
    let mut logits = vec![0.0f32; batch * vocab];
    for row in 0..batch {
        logits[row * vocab + next(row)] = 1e3;
    }
    Tensor::from_vec(logits, [batch, 1, vocab], &Device::Cpu)
}

#[test]
fn rows_end_independently_and_the_model_sees_only_new_ids() {
    let prompt = Tensor::from_vec(vec![5i64, 5, 6, 6], [2, 2], &Device::Cpu).unwrap();
    // Row 0 counts 0, 1, 2, ... and row 1 counts 3, 4, 5, ...
    let (mut step, mut inputs, mut streamed) = (0, Vec::new(), Vec::new());
    let mut on_token = |row: usize, id: i64| {
        streamed.push((row, id));
        if id == 5 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let options = GenerateOptions::new(9).with_stop_tokens(&[1, 8]);
    let mut rng = Rng::seed(3);
    let rows = generate_tokens(&prompt, &options, &mut rng, Some(&mut on_token), |ids| {
        inputs.push(ids.to_vec::<i64>()?);
        step += 1;
        certain(2, 9, |row| step - 1 + 3 * row)
    })
    .unwrap();

    // The stop token ends row 0 and the callback ends row 1; both are kept.
    assert_eq!(rows, [vec![0, 1], vec![3, 4, 5]]);
    assert_eq!(streamed, [(0, 0), (1, 3), (0, 1), (1, 4), (1, 5)]);
    assert_eq!(inputs, [vec![5, 5, 6, 6], vec![0, 3], vec![1, 4]]);
    // One draw per token, none for a row that has ended.
    let mut expected = Rng::seed(3);
    for _ in 0..5 {
        expected.uniform(0.0, 1.0);
    }
    assert_eq!(rng.state(), expected.state());
}

#[test]
fn the_penalty_counts_the_prompt_and_every_new_token() {
    let prompt = Tensor::from_vec(vec![2i64], [1, 1], &Device::Cpu).unwrap();
    let options = GenerateOptions::new(3)
        .with_temperature(0.0)
        .with_repetition_penalty(10.0);
    let logits = Tensor::from_vec(vec![2.0f32, 3.0, 4.0, 1.0], [1, 1, 4], &Device::Cpu).unwrap();
    let rows = generate_tokens(&prompt, &options, &mut Rng::seed(0), None, |_| {
        Ok(logits.clone())
    })
    .unwrap();
    assert_eq!(rows, [[1, 0, 3]]);
}

#[test]
fn the_loop_rejects_bad_prompts_options_and_logits() {
    let run = |prompt: &Tensor, options: &GenerateOptions, logits: Result<Tensor>| {
        let mut logits = Some(logits);
        generate_tokens(prompt, options, &mut Rng::seed(0), None, |_| {
            logits.take().expect("one step at most")
        })
    };
    let prompt = Tensor::from_vec(vec![0i64], [1, 1], &Device::Cpu).unwrap();
    assert!(run(&prompt, &options(), certain(1, 3, |_| 0)).is_ok());
    assert!(run(&prompt, &options(), certain(2, 3, |_| 0)).is_err());
    assert!(run(&prompt, &options().with_top_p(2.0), certain(1, 3, |_| 0)).is_err());
    let empty = prompt.narrow(1, 0, 0).unwrap();
    assert!(run(&empty, &options(), certain(1, 3, |_| 0)).is_err());
}
