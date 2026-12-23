//! Continue a prompt with GPT-2, printing the text as it is generated.
//!
//! The first run downloads 550 MB from the Hugging Face Hub into rstorch's
//! cache. Release mode is strongly recommended:
//!
//! ```text
//! cargo run --release --example gpt2 --features hub -- "The meaning of life is"
//! ```
//!
//! To run without network access, pass a directory that holds the four
//! [`FILES`] as a second argument. `RSTORCH_LM_SEED` (default 0) picks another
//! continuation.

use std::error::Error as _;
use std::io::Write;
use std::ops::ControlFlow;
use std::path::PathBuf;

use rstorch::Error;
use rstorch::data::hub::HfRepo;
use rstorch::persist::Limits;
use rstorch::prelude::*;

const REPOSITORY: &str = "openai-community/gpt2";
const FILES: [&str; 4] = [
    "config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
];
const NEW_TOKENS: usize = 100;

fn main() {
    let mut args = std::env::args().skip(1);
    let prompt = args.next().unwrap_or("The meaning of life is".to_string());
    if let Err(error) = run(&prompt, args.next().map(PathBuf::from)) {
        eprintln!("error: {error}");
        if let Some(cause) = error.source() {
            eprintln!("  because of {cause}");
        }
        std::process::exit(1);
    }
}

fn run(prompt: &str, directory: Option<PathBuf>) -> Result<()> {
    let directory = match directory {
        Some(directory) => directory,
        None => download()?,
    };
    if let Some(file) = FILES.iter().find(|file| !directory.join(file).is_file()) {
        let place = directory.display();
        return Err(Error::data(format!("{place} has no {file}. {}", needs())));
    }
    let device = Device::best_available();
    let tokenizer =
        ByteLevelBpe::load_gpt2(directory.join("vocab.json"), directory.join("merges.txt"))?;
    let mut model = DecoderTransformer::load_gpt2(&directory, &device, &Limits::default())?;
    eprintln!("GPT-2 on {device}");

    let end = tokenizer.special_token_id("<|endoftext|>");
    let options = GenerateOptions::new(NEW_TOKENS)
        .with_temperature(0.8)
        .with_top_k(50)
        .with_stop_tokens(end.as_slice());
    let seed = std::env::var("RSTORCH_LM_SEED").map_or(Ok(0), |seed| seed.parse());
    let mut rng = Rng::seed(seed.expect("RSTORCH_LM_SEED must be a non-negative integer"));

    let mut out = std::io::stdout().lock();
    let mut stream = |_row: usize, id: usize| {
        // One character can span several tokens, so this writes bytes.
        let text = tokenizer.decode_bytes(&[id]).unwrap_or_default();
        if Some(id) != end && out.write_all(&text).and_then(|()| out.flush()).is_err() {
            return ControlFlow::Break(()); // nobody is reading any more
        }
        ControlFlow::Continue(())
    };
    print!("{prompt}");
    let ids = Tensor::index_vec(&tokenizer.encode(prompt, false)?, &device)?.unsqueeze(0)?;
    model.generate_with(&ids, &options, &mut rng, Some(&mut stream))?;
    println!();
    Ok(())
}

/// The directory of the cached [`FILES`], after downloading what is missing.
fn download() -> Result<PathBuf> {
    // The repository is public: an empty token keeps `HF_TOKEN` out of it.
    let repo = HfRepo::new(REPOSITORY).with_token("");
    for file in FILES {
        let mut shown = None;
        let progress = |done, total: u64| {
            let percent = done * 100 / total.max(1);
            if shown.replace(percent) != Some(percent) {
                eprint!("\r{file}: {percent}%");
            }
        };
        repo.get_with_progress(file, progress)
            .map_err(|error| Error::data_with(format!("no download. {}", needs()), error))?;
    }
    eprintln!();
    Ok(repo.path(FILES[0])?.with_file_name(""))
}

fn needs() -> String {
    format!(
        "This example needs {} from https://huggingface.co/{REPOSITORY}. To run it offline, pass a \
         directory that holds them after the prompt.",
        FILES.join(", ")
    )
}
