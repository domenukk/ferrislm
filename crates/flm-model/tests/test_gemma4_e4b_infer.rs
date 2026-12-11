// verification-level: V5
//! Real end-to-end Gemma 4 E4B (`mlx-community/gemma-4-E4B-it-4bit`) loading, tokenization, and English inference test.
#![cfg(test)]

use std::{path::Path, sync::Arc, time::Instant};

use flm_model::loader::load_model_from_dir_base;
use flm_ops::CpuDevice;
use flm_tokenizer::{
    BpeTokenizer, ChatMessage, ChatRole, ChatTemplate, ThinkingOption, Tokenizer,
    chat_template::ChatTemplateStyle,
};

const GEMMA4_REPO_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/gemma-4-e4b");
const GEMMA4_TMP_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../models/gemma-4-E4B-it-4bit"
);
const TOKEN_EOS: u32 = 1;
const TOKEN_END_OF_TURN: u32 = 106;

#[test]
fn test_gemma4_e4b_real_english_inference() -> Result<(), Box<dyn std::error::Error>> {
    let dir = if Path::new(GEMMA4_REPO_DIR)
        .join("model.safetensors")
        .exists()
    {
        Path::new(GEMMA4_REPO_DIR)
    } else {
        Path::new(GEMMA4_TMP_DIR)
    };
    if !dir.join("model.safetensors").exists() {
        eprintln!("Skipping Gemma 4 E4B test: model.safetensors not present");
        return Ok(());
    }

    let t0 = Instant::now();
    let tokenizer = BpeTokenizer::from_file(dir.join("tokenizer.json"))?;
    let messages = [ChatMessage::new(
        ChatRole::User,
        "What is the capital of France? Answer in one short sentence.",
    )];
    let formatted_prompt = ChatTemplate::new()
        .with_style(ChatTemplateStyle::Gemma4)
        .with_thinking(ThinkingOption::Off)
        .render(&messages, true)?;
    eprintln!("Formatted prompt:\n{formatted_prompt:?}");
    let prompt_tokens = tokenizer.encode(&formatted_prompt, true)?;
    let decoded_prompt = tokenizer.decode(&prompt_tokens, false)?;
    eprintln!(
        "Encoded {} tokens in {:?}: {:?}\nDecoded roundtrip: {:?}",
        prompt_tokens.len(),
        t0.elapsed(),
        prompt_tokens,
        decoded_prompt
    );
    assert!(
        decoded_prompt.contains("What is the capital of France?"),
        "SentencePiece Metaspace BPE roundtrip failed: {decoded_prompt:?}"
    );

    let t_load = Instant::now();
    let device = Arc::new(CpuDevice::new());
    let model = load_model_from_dir_base(device, dir)?;
    eprintln!(
        "Loaded Gemma 4 E4B ({} layers, hidden={}, vocab={}, gemma4_ext={}) in {:?}",
        model.layers.len(),
        model.config.hidden_size,
        model.config.vocab_size,
        model.gemma4_ext.is_some(),
        t_load.elapsed()
    );
    assert_eq!(model.layers.len(), 42);
    assert!(model.gemma4_ext.is_some());

    let mut state = model.create_state();
    let mut logits = vec![0.0f32; model.config.vocab_size];

    let t_prefill = Instant::now();
    model.forward(&prompt_tokens, &mut state, &mut logits)?;
    eprintln!(
        "Prefilled {} tokens in {:?}",
        prompt_tokens.len(),
        t_prefill.elapsed()
    );

    let mut generated_tokens = Vec::new();
    for step in 0..36 {
        let next_token = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| {
                u32::try_from(idx).expect("vocab index fits u32")
            });
        if next_token == TOKEN_EOS || next_token == TOKEN_END_OF_TURN {
            eprintln!("\nStopped at step {step} on stop token {next_token}");
            break;
        }
        generated_tokens.push(next_token);
        let piece = tokenizer.decode(&[next_token], false)?;
        eprint!("{piece}");
        let t_step = Instant::now();
        model.forward(&[next_token], &mut state, &mut logits)?;
        let _elapsed = t_step.elapsed();
    }
    eprintln!();

    let response = tokenizer.decode(&generated_tokens, true)?;
    eprintln!("=== Gemma 4 E4B Response ===\n{response}\n============================");
    assert!(
        response.contains("Paris"),
        "Expected Gemma 4 E4B response to mention 'Paris', got: {response:?}"
    );
    Ok(())
}
