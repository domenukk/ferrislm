// verification-level: V5
//! Greedy continuations of real checkpoints compared with `llama.cpp` (GGUF) or `transformers`
//! (`SafeTensors` directories).
//!
//! Needs `FLM_TEST_REAL_WEIGHTS=1` and `FLM_ARCH_MODEL_DIR` pointing at the directory that holds the
//! checkpoints listed in [`REFERENCE`]; select one with `FLM_ARCH_MODEL_FILE`. GGUF tokens and
//! logits come from a greedy single-token `llama_decode` loop on the CPU over the same file.
//! `SafeTensors` ones come from `PyTorch` on weights rounded to 4 bits by the loader's own rule
//! (`generate_nanbeige_affine4.py`), so they test the engine and not that quantization.
//!
//! The engines round activations to 8 bits differently, so near ties may resolve differently and
//! free-running text drifts apart after the first one. The test therefore feeds the reference
//! tokens and requires each of them to be the engine's own choice or within [`MAX_TOP_GAP`] of it.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, env, fs::File, io::Write, path::Path, sync::Arc};

use flm_common::{Error, Result};
use flm_engine::{SamplingOptions, SessionState, decode::decode_step, prefill};
use flm_model::{
    loader::{load_model_from_dir, load_model_from_gguf_file},
    model::Model,
};
use flm_ops::CpuDevice;
use flm_testkit::gpu::real_weights_enabled;
use flm_tokenizer::{load_tokenizer_from_dir, load_tokenizer_from_gguf_file};
use serde::Deserialize;

const ENV_MODEL_DIR: &str = "FLM_ARCH_MODEL_DIR";
const ENV_MODEL_FILE: &str = "FLM_ARCH_MODEL_FILE";
/// Optional file that receives the raw `f32` logits of every step for offline comparison.
const ENV_LOGITS_OUT: &str = "FLM_ARCH_LOGITS_OUT";
/// Largest logit distance between a reference token and the engine's own top choice.
const MAX_TOP_GAP: f32 = 1.0;

/// Reference greedy continuation of one prompt.
#[derive(Debug, Deserialize)]
struct Continuation {
    prompt: String,
    prompt_tokens: Vec<u32>,
    tokens: Vec<u32>,
    /// Reference logit of each entry of `tokens`.
    logits: Vec<f32>,
}

/// Continuations by checkpoint file or directory name.
const REFERENCE: &str = include_str!("fixtures/arch_reference/greedy_real_weights.json");

/// Agreement with the reference over one continuation.
#[derive(Debug, Default)]
struct Agreement {
    top_matches: usize,
    worst_gap: f32,
    worst_logit_error: f32,
}

fn env_var(name: &str) -> Result<String> {
    env::var(name).map_err(|err| Error::Config(format!("{name}: {err}")))
}

fn compare(
    model: &Model,
    reference: &Continuation,
    mut dump: Option<&mut File>,
) -> Result<Agreement> {
    let mut state = SessionState::for_model(model);
    state.set_sampling_options(SamplingOptions::greedy());
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    prefill(
        model,
        &reference.prompt_tokens,
        &mut state,
        None,
        &mut logits,
    )?;
    let mut agreement = Agreement::default();
    for (&token, &expected) in reference.tokens.iter().zip(&reference.logits) {
        if let Some(file) = dump.as_mut() {
            let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            file.write_all(&bytes)?;
        }
        let index = usize::try_from(token).map_err(|err| Error::Config(err.to_string()))?;
        let value = logits
            .get(index)
            .copied()
            .ok_or_else(|| Error::Config(format!("token {token} is outside the vocabulary")))?;
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let gap = top - value;
        agreement.top_matches += usize::from(gap <= 0.0);
        agreement.worst_gap = agreement.worst_gap.max(gap);
        agreement.worst_logit_error = agreement.worst_logit_error.max((value - expected).abs());
        state.set_cpu_logits_required(true);
        decode_step(model, token, &mut state, &mut logits)?;
    }
    Ok(agreement)
}

#[test]
#[ignore = "loads multi-gigabyte checkpoints; run one file at a time with RAM monitoring"]
fn greedy_tokens_match_reference() -> Result<()> {
    if !real_weights_enabled() {
        return Ok(());
    }
    let file = env_var(ENV_MODEL_FILE)?;
    let mut cases: BTreeMap<String, Vec<Continuation>> =
        serde_json::from_str(REFERENCE).map_err(|err| Error::Config(err.to_string()))?;
    let continuations = cases
        .remove(&file)
        .ok_or_else(|| Error::Config(format!("no reference tokens for '{file}'")))?;
    let path = Path::new(&env_var(ENV_MODEL_DIR)?).join(&file);
    let device = Arc::new(CpuDevice::new());
    let (model, tokenizer) = if path.is_dir() {
        (
            load_model_from_dir(device, &path)?,
            load_tokenizer_from_dir(&path)?,
        )
    } else {
        (
            load_model_from_gguf_file(device, &path, None)?,
            load_tokenizer_from_gguf_file(&path)?,
        )
    };
    let mut dump = env::var_os(ENV_LOGITS_OUT).map(File::create).transpose()?;
    let mut worst_gap = 0.0_f32;
    let mut tokenizer_mismatches = Vec::new();
    for c in &continuations {
        let encoded = tokenizer.encode(&c.prompt, true)?;
        if encoded != c.prompt_tokens {
            tokenizer_mismatches.push((&c.prompt, encoded));
        }
        let agreement = compare(&model, c, dump.as_mut())?;
        writeln!(
            std::io::stderr(),
            "{file} | {} | {} tokens | {agreement:?}",
            c.prompt,
            c.tokens.len()
        )?;
        worst_gap = worst_gap.max(agreement.worst_gap);
    }
    assert!(worst_gap <= MAX_TOP_GAP, "{file}: {worst_gap}");
    assert!(
        tokenizer_mismatches.is_empty(),
        "{file}: {tokenizer_mismatches:?}"
    );
    Ok(())
}
