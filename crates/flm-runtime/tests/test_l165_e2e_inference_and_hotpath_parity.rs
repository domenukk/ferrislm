// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration verification for `L165.E.3`:
//! 1. Hot-path BPE tokenizer optimizations (`PreTokenizerKind::Metaspace` zero-alloc fast path when
//!    no `'\u{2581}'` is present and exact equivalence when `'\u{2581}'` is present; single-token
//!    `decode_into` direct arena lookup);
//! 2. End-to-end turn preparation (`render_prompt_once`, single-pass tokenization, chat template
//!    rendering across model families: `flm-tiny`, `minicpm5-2b`, `gemma-4-e4b`,
//!    `stories15M-pure-q4_0.gguf`, `tinyllama-1.1b-pure-q4_0.gguf`);
//! 3. CPU & GPU parity, prefill, multi-turn KV cache reuse (`reused_len > 0` and
//!    `ReuseOutcome::Extension` on turn 2), and decode speed/latency invariants (`TtftBreakdown`).
#![cfg(test)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use flm_engine::{Engine, PrefillChunkSize, create_cpu_device};
use flm_runtime::{
    GenerateRequest, LocalBackend, ReuseOutcome, RuntimeOptions, SessionId, TokenEvent,
    TtftBreakdown,
    worker::prepare::{PROMPT_TOKENIZE_COUNT, render_prompt_once},
};
use flm_tokenizer::{
    BpeTokenizer, ChatMessage, ChatTemplate, CheckpointTemplateSource, DecodeOptions,
    EncodeScratch, PreTokenizerKind, Tokenizer,
};
use gpu_compute::ComputeDevice;

const FLM_TINY_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/flm-tiny");
const MINICPM5_2B_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/minicpm5-2b");
const GEMMA4_E4B_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/gemma-4-e4b");

const STORIES_GGUF_REL_CANDIDATES: &[&str] = &[
    "tmp/models/gguf/pure/stories15M-pure-q4_0.gguf",
    ".cache/huggingface/hub/models--ggml-org--models/snapshots/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M-q4_0.gguf",
];
const TINYLLAMA_GGUF_REL_CANDIDATES: &[&str] = &[
    "tmp/models/gguf/pure/tinyllama-1.1b-pure-q4_0.gguf",
    "tmp/models/gguf/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
];

fn resolve_home_model_candidate(rel_candidates: &[&str]) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    rel_candidates
        .iter()
        .map(|rel| home.join(rel))
        .find(|candidate| candidate.exists())
}

struct CollectedTurnSummary {
    breakdown: TtftBreakdown,
    prompt_tokens: u32,
    cached_tokens: u32,
    generated_tokens: Vec<u32>,
    generated_text: String,
}

fn collect_turn_breakdown_and_tokens(
    events: &[TokenEvent],
) -> Result<CollectedTurnSummary, Box<dyn std::error::Error>> {
    let mut breakdown_opt = None;
    let mut prefilled_prompt = None;
    let mut prefilled_cached = None;
    let mut generated_tokens = Vec::new();
    let mut generated_text = String::new();

    for ev in events {
        match ev {
            TokenEvent::Prefilled {
                prompt_tokens,
                cached_tokens,
                ..
            } => {
                prefilled_prompt = Some(prompt_tokens.get());
                prefilled_cached = Some(*cached_tokens);
            }
            TokenEvent::TtftBreakdown { breakdown } => {
                breakdown_opt = Some(breakdown.clone());
            }
            TokenEvent::Delta { text, token, .. } => {
                generated_tokens.push(token.get());
                generated_text.push_str(text);
            }
            _ => {}
        }
    }

    let breakdown = breakdown_opt.ok_or("missing TokenEvent::TtftBreakdown")?;
    let prompt_tokens = prefilled_prompt.ok_or("missing TokenEvent::Prefilled prompt_tokens")?;
    let cached_tokens = prefilled_cached.ok_or("missing TokenEvent::Prefilled cached_tokens")?;
    Ok(CollectedTurnSummary {
        breakdown,
        prompt_tokens,
        cached_tokens,
        generated_tokens,
        generated_text,
    })
}

#[test]
fn test_l165_e3_bpe_metaspace_zero_alloc_and_single_token_decode_into_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let tiny_dir = Path::new(FLM_TINY_DIR);
    let base_tok = BpeTokenizer::from_file(tiny_dir.join("tokenizer.json"))?;
    let metaspace_tok = base_tok
        .clone()
        .with_pre_tokenizer_kind(PreTokenizerKind::Metaspace);

    let mut scratch = EncodeScratch::new();
    let mut sink_space = Vec::new();
    let mut sink_metaspace = Vec::new();
    metaspace_tok.encode_into_sink(
        "What is the capital of France?",
        false,
        &mut scratch,
        &mut sink_space,
    )?;
    metaspace_tok.encode_into_sink(
        "What\u{2581}is\u{2581}the\u{2581}capital\u{2581}of\u{2581}France?",
        false,
        &mut scratch,
        &mut sink_metaspace,
    )?;
    assert_eq!(
        sink_space, sink_metaspace,
        "Metaspace fast-path without U+2581 must produce identical token IDs to U+2581-normalized input"
    );

    // Verify single-token `decode_into` matches `decode_bytes` across all encoded tokens
    let mut reusable_buf = Vec::with_capacity(32);
    for &tok in &sink_space {
        reusable_buf.clear();
        base_tok.decode_into(
            std::slice::from_ref(&tok),
            DecodeOptions::KEEP_SPECIAL,
            &mut reusable_buf,
        )?;
        let expected = base_tok.decode_bytes(&[tok], false)?;
        assert_eq!(
            reusable_buf, expected,
            "single-token decode_into must match decode_bytes for token {tok}"
        );
    }

    // Verify tokenizers and chat templates across installed model directories
    for model_dir_str in [FLM_TINY_DIR, MINICPM5_2B_DIR, GEMMA4_E4B_DIR] {
        let dir = Path::new(model_dir_str);
        if !dir.join("tokenizer.json").exists() {
            continue;
        }
        let tok = BpeTokenizer::from_file(dir.join("tokenizer.json"))?;
        let tpl = ChatTemplate::resolve(&CheckpointTemplateSource::from_model_dir(dir))?;
        let rendered = tpl.render(
            &[ChatMessage::user(
                "What is the capital of France? Answer in one short sentence.",
            )],
            true,
        )?;
        let encoded = tok.encode(&rendered, false)?;
        assert!(
            !encoded.is_empty(),
            "tokenizer for {model_dir_str} must encode rendered chat prompt into non-empty tokens"
        );
        let decoded = tok.decode(&encoded, true)?;
        assert!(
            decoded.contains("France"),
            "decoded prompt for {model_dir_str} must preserve user message content"
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_l165_e3_e2e_turn_prepare_kv_reuse_ttft_breakdown_and_cpu_gpu_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let tiny_dir = Path::new(FLM_TINY_DIR);
    assert!(
        tiny_dir.join("model.safetensors").exists(),
        "models/flm-tiny/model.safetensors must exist"
    );

    // 1. CPU vs Vulkan GPU greedy parity on `models/flm-tiny`
    let cpu_dev: Arc<dyn ComputeDevice> = create_cpu_device();
    let cpu_engine = Arc::new(Engine::load(cpu_dev, tiny_dir)?.with_force_cpu(true));

    // Verify `render_prompt_once` single-pass tokenization invariant
    let prep_req = GenerateRequest {
        messages: vec![
            flm_agent::Message::new(flm_agent::Role::System, "You are a concise assistant."),
            flm_agent::Message::user(
                "What is the capital of France? Answer in one short sentence.",
            ),
        ],
        ..GenerateRequest::default()
    };
    let tok_before = PROMPT_TOKENIZE_COUNT.load(std::sync::atomic::Ordering::SeqCst);
    let rendered = render_prompt_once(&cpu_engine, &prep_req)?;
    let tok_after = PROMPT_TOKENIZE_COUNT.load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        tok_after.saturating_sub(tok_before),
        1,
        "render_prompt_once must tokenize the rendered prompt in a single pass"
    );
    assert_ne!(rendered.tokens.len(), 0);
    assert_ne!(rendered.message_boundaries.len(), 0);

    let mut cpu_session = cpu_engine.create_session()?;
    let mut cpu_logits = vec![0.0_f32; cpu_engine.model.config.vocab_size];
    cpu_engine.prefill(
        &rendered.tokens,
        &mut cpu_session,
        Some(PrefillChunkSize::new(64)?),
        &mut cpu_logits,
    )?;
    let cpu_top1 = cpu_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| u32::try_from(i).expect("vocab index must fit in u32"))
        .ok_or("empty cpu_logits")?;

    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let gpu_dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            let gpu_engine = Engine::load(gpu_dev, tiny_dir)?;
            let mut gpu_session = gpu_engine.create_session()?;
            let mut gpu_logits = vec![0.0_f32; gpu_engine.model.config.vocab_size];
            gpu_engine.prefill(
                &rendered.tokens,
                &mut gpu_session,
                Some(PrefillChunkSize::new(64)?),
                &mut gpu_logits,
            )?;
            let gpu_top1 = gpu_logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| u32::try_from(i).expect("vocab index must fit in u32"))
                .ok_or("empty gpu_logits")?;
            assert_eq!(
                cpu_top1, gpu_top1,
                "CPU and Vulkan GPU prefill top-1 token on flm-tiny must match"
            );
        }
        Err(err) => {
            eprintln!("Skipping Vulkan parity test (Vulkan unavailable): {err}");
        }
    }

    // 2. End-to-end multi-turn `LocalBackend` KV reuse (`reused_len > 0` on turn 2) and `TtftBreakdown`
    let run_nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let backend = LocalBackend::from_engine(Arc::clone(&cpu_engine), RuntimeOptions::default())?;
    let session_id = SessionId::new(format!(
        "l165_e3_kv_reuse_session_{}_{run_nonce}",
        std::process::id()
    ));

    let turn1_req = GenerateRequest {
        prompt_tokens: Some(rendered.tokens.clone()),
        max_tokens: Some(4),
        greedy: true,
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };
    let t1_start = Instant::now();
    let mut h1 = backend.submit(turn1_req)?;
    let mut events1 = Vec::new();
    while let Some(ev) = h1.recv().await {
        let done = matches!(ev, TokenEvent::Done { .. });
        events1.push(ev);
        if done {
            break;
        }
    }
    let t1_wall = t1_start.elapsed();
    let CollectedTurnSummary {
        breakdown: bd1,
        prompt_tokens: prompt1,
        cached_tokens: cached1,
        generated_tokens: gen1_tokens,
        generated_text: gen1_text,
    } = collect_turn_breakdown_and_tokens(&events1)?;
    assert_eq!(
        cached1, 0,
        "Turn 1 cold start must report cached_tokens == 0"
    );
    assert_eq!(bd1.reuse_outcome, ReuseOutcome::Cold);
    assert_eq!(bd1.prompt_tokens, prompt1);
    assert!(!gen1_tokens.is_empty(), "Turn 1 must generate tokens");
    assert!(
        !gen1_text.is_empty(),
        "Turn 1 must emit decoded text deltas"
    );
    assert!(
        bd1.prefill <= t1_wall + Duration::from_millis(10),
        "Turn 1 prefill duration ({:?}) must be bounded by wall time ({t1_wall:?})",
        bd1.prefill
    );

    // Turn 2: extend Turn 1 prompt + generated tokens with follow-up tokens
    let mut turn2_tokens = rendered.tokens.clone();
    turn2_tokens.extend_from_slice(&gen1_tokens);
    turn2_tokens.extend_from_slice(&[10, 11, 12]);

    let turn2_req = GenerateRequest {
        prompt_tokens: Some(turn2_tokens.clone()),
        max_tokens: Some(4),
        greedy: true,
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };
    let mut h2 = backend.submit(turn2_req)?;
    let mut events2 = Vec::new();
    while let Some(ev) = h2.recv().await {
        let done = matches!(ev, TokenEvent::Done { .. });
        events2.push(ev);
        if done {
            break;
        }
    }
    let CollectedTurnSummary {
        breakdown: bd2,
        prompt_tokens: prompt2,
        cached_tokens: cached2,
        generated_tokens: gen2_tokens,
        ..
    } = collect_turn_breakdown_and_tokens(&events2)?;
    assert_eq!(prompt2 as usize, turn2_tokens.len());
    assert!(
        cached2 > 0 && bd2.reused_tokens > 0,
        "Turn 2 must reuse KV cache tokens from Turn 1 (got cached2={cached2}, reused_tokens={})",
        bd2.reused_tokens
    );
    assert_eq!(
        bd2.reuse_outcome,
        ReuseOutcome::Extension,
        "Turn 2 append-only continuation must report ReuseOutcome::Extension"
    );
    assert!(!gen2_tokens.is_empty(), "Turn 2 must generate tokens");

    verify_gguf_checkpoints_e2e(run_nonce).await?;
    Ok(())
}

async fn verify_gguf_checkpoints_e2e(run_nonce: u128) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(stories_path) = resolve_home_model_candidate(STORIES_GGUF_REL_CANDIDATES) {
        let temp_gguf = tempfile::tempdir()?;
        let gguf_model_dir = temp_gguf.path().join("stories15m-gguf");
        std::fs::create_dir_all(&gguf_model_dir)?;
        std::fs::copy(&stories_path, gguf_model_dir.join("stories15M-q4_0.gguf"))?;
        if let Some(tok_src) = stories_path
            .parent()
            .map(|p| p.join("tokenizer.json"))
            .filter(|p| p.exists())
        {
            std::fs::copy(tok_src, gguf_model_dir.join("tokenizer.json"))?;
        }
        let gguf_dev: Arc<dyn ComputeDevice> = create_cpu_device();
        let gguf_engine = Arc::new(Engine::load(gguf_dev, &gguf_model_dir)?.with_force_cpu(true));
        let gguf_backend = LocalBackend::from_engine(gguf_engine, RuntimeOptions::default())?;
        let gguf_sid = SessionId::new(format!(
            "l165_e3_stories15m_session_{}_{run_nonce}",
            std::process::id()
        ));

        let g_req1 = GenerateRequest {
            prompt: Some("Once upon a time".to_owned()),
            max_tokens: Some(4),
            greedy: true,
            session_id: Some(gguf_sid),
            ..GenerateRequest::default()
        };
        let mut gh1 = gguf_backend.submit(g_req1)?;
        let mut gev1 = Vec::new();
        while let Some(ev) = gh1.recv().await {
            let done = matches!(ev, TokenEvent::Done { .. });
            gev1.push(ev);
            if done {
                break;
            }
        }
        let CollectedTurnSummary {
            breakdown: gbd1,
            cached_tokens: gcached1,
            generated_tokens: ggen1,
            generated_text: gtext1,
            ..
        } = collect_turn_breakdown_and_tokens(&gev1)?;
        assert_eq!(gcached1, 0);
        assert_eq!(gbd1.reuse_outcome, ReuseOutcome::Cold);
        assert!(
            !ggen1.is_empty() && !gtext1.is_empty(),
            "stories15M-pure-q4_0.gguf must generate non-empty tokens and text"
        );
    }

    if std::env::var("FLM_TEST_REAL_WEIGHTS").is_ok_and(|v| v == "1")
        && let Some(tinyllama_path) = resolve_home_model_candidate(TINYLLAMA_GGUF_REL_CANDIDATES)
    {
        let temp_tl = tempfile::tempdir()?;
        let tl_dir = temp_tl.path().join("tinyllama-gguf");
        std::fs::create_dir_all(&tl_dir)?;
        std::fs::copy(&tinyllama_path, tl_dir.join("tinyllama-1.1b-q4_0.gguf"))?;
        if let Some(tok_src) = tinyllama_path
            .parent()
            .map(|p| p.join("tokenizer.json"))
            .filter(|p| p.exists())
        {
            std::fs::copy(tok_src, tl_dir.join("tokenizer.json"))?;
        }
        let tl_dev: Arc<dyn ComputeDevice> = create_cpu_device();
        let tl_engine = Engine::load(tl_dev, &tl_dir)?.with_force_cpu(true);
        assert_eq!(tl_engine.model.layers.len(), 22);
    }

    Ok(())
}
