//! A character-level LSTM: learn a short text, then generate it back.
//!
//! The text is part of the example, so it needs no download and runs in
//! seconds. Characters go in one-hot and the target is the next one. Generation shows why the state is an
//! explicit value: it goes in with one character and comes out for the next.
//! Run it with `cargo run --release --example lstm`.

use rstorch::prelude::*;

const TEXT: &str = "the quick brown fox jumps over the lazy dog. ";
const HIDDEN: usize = 64;
const STEPS: usize = 120;

#[derive(Module)]
struct CharLstm {
    lstm: Lstm,
    head: Linear,
}

impl CharLstm {
    /// Next-character logits (`[batch, seq, vocab]`) for a batch of ids, and
    /// the state to continue from.
    fn forward(
        &mut self,
        ids: &Tensor,
        state: Option<LstmState>,
        mode: Mode,
    ) -> Result<(Tensor, LstmState)> {
        let x = ids.one_hot(self.lstm.config().input_size())?;
        let input = RecurrentInput::new(x, state);
        let (hidden, state) = self.lstm.forward(&input, mode)?;
        Ok((self.head.forward(&hidden, mode)?, state))
    }
}

fn main() -> Result<()> {
    let device = Device::Cpu;
    let mut rng = Rng::seed(0);

    let tokenizer = CharTokenizer::from_text(TEXT);
    let vocab = tokenizer.vocab_size();
    let ids: Vec<i64> = tokenizer
        .encode(&TEXT.repeat(2), false)?
        .into_iter()
        .map(|id| id as i64)
        .collect();
    let len = ids.len();
    // One sequence, predicting each character from everything before it. The
    // text appears twice so the model also learns how to start over, and its
    // last character is followed by its first.
    let inputs = Tensor::from_vec(ids.clone(), [1, len], &device)?;
    let mut next = ids.clone();
    next.rotate_left(1);
    let targets = Tensor::from_vec(next, [len], &device)?;

    let mut model = CharLstm {
        lstm: Lstm::new(vocab, HIDDEN, &device, &mut rng)?,
        head: Linear::new(HIDDEN, vocab, &device, &mut rng)?,
    };
    let mut optimizer = Adam::new(1e-2);
    for step in 0..STEPS {
        let (logits, _) = model.forward(&inputs, None, Mode::TRAIN)?;
        let loss = logits.reshape([len, vocab])?.cross_entropy(&targets)?;
        if step % 20 == 0 || step == STEPS - 1 {
            println!("step {step:>3}  loss {:.4}", loss.item()?);
        }
        optimizer.step(&mut model, loss.backward()?)?;
    }

    // Generate greedily, one character at a time, carrying the state.
    let mut token = ids[0];
    let mut state = None;
    let mut generated = vec![token as usize];
    for _ in 1..len {
        let input = Tensor::from_vec(vec![token], [1, 1], &device)?;
        let (logits, next_state) = model.forward(&input, state, Mode::EVAL)?;
        token = logits.argmax(-1)?.to_vec::<i64>()?[0];
        state = Some(next_state);
        generated.push(token as usize);
    }
    println!("{}", tokenizer.decode(&generated)?);
    Ok(())
}
